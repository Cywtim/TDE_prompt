#!/usr/bin/env python3
"""
classify.py - Classify light curves using LLM via API

Usage:
  python classify.py WFST_J101658
  python classify.py --all-unlabeled
  python classify.py WFST_J101658 --n-shot 3 --mode text
"""

import sys, os, json, random, argparse, base64, re, itertools, threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import httpx
from openai import OpenAI
from openai.types import CompletionUsage

import config
from api_slots import SharedKeySlots
from event_tables import (EVENT_TITLE, HISTORY_TITLE, PRE_EVENT_COUNT, PRE_EVENT_MIN_POINTS, SMOOTHED_BANDS,
                          archived_rows, photometry_tables, read_baseline_annotation, select_photometry)


# CLI batches and web collections acquire a slot before each API attempt.
API_SLOTS = SharedKeySlots(config.API_KEY, config.LLM_CONCURRENCY)
_PRINT_LOCK = threading.Lock()


def _progress(message):
    with _PRINT_LOCK:
        print(message)


def _get_client():
    """Create a fresh OpenAI client per call.

    Historically, reusing a single httpx session across calls caused
    SSLEOFError / SSL session reuse failures with the USTC API proxy.
    Creating a new client each time avoids cached SSL sessions that
    the proxy rejects.  If the upstream API or httpx version changes,
    test with a module-level singleton — revert to this pattern only
    if the SSL errors return.

    """
    # trust_env 默认 False：不读 shell 的 HTTP_PROXY/HTTPS_PROXY/ALL_PROXY。
    # 机器上带 socks:// 全局代理时，httpx 会在构造客户端阶段直接抛
    # "Unknown scheme for proxy URL"，让 CLI 与 TDEweb RLHL 分类全线失败；
    # 需要走代理时在 .env 设 LLM_TRUST_ENV=true。
    return OpenAI(
        base_url=config.API_BASE_URL,
        api_key=config.API_KEY,
        timeout=300,
        http_client=httpx.Client(trust_env=config.TRUST_ENV_PROXY, timeout=300),
    )


# ═══════════════════════════════════════════════════
# Prompt building
# ═══════════════════════════════════════════════════

def _v5_legacy_table(match):
    """Retain measured colors and sampling counts from older generated reports."""
    heading, table = match.groups()
    lines = table.splitlines()
    cells = [line.strip().strip("|").split("|") for line in lines]
    header = [cell.strip() for cell in cells[0]]
    if heading.startswith("### 2.4"):
        if header != ["Feature", "Confidence", "Reason"]:
            return match[0]
        count_only = re.compile(r"^\|\s*(?:Rise phase\s*\|[^|]+\|\s*\d+ pts in 10% window|"
                                r"Decline\s*\|[^|]+\|\s*\d+ post-peak pts)\s*\|$")
        return heading + "\n".join(line for line in lines if not count_only.fullmatch(line))

    if "Cutoff" not in header or "Phase" not in header or "Trend" not in header:
        return match[0]
    if len(cells) < 2 or not all(re.fullmatch(r":?-+:?", cell.strip()) for cell in cells[1]):
        return match[0]
    if any(len(row) != len(header) for row in cells[2:]):
        return match[0]
    # Archived multicolor reports can be missing a separator cell for u-r.
    if len(cells[1]) != len(header):
        cells[1] = ["---"] * len(header)
    drop_columns = {header.index("Phase")}
    trend = header.index("Trend")
    # Older tables use the same column name for a color measurement (Red/Blue).
    if any(row[trend].strip().lower() in {"plat", "fall", "rise"} for row in cells[2:]):
        drop_columns.add(trend)
    return heading + "\n".join(
        "|" + "|".join(cell for i, cell in enumerate(row) if i not in drop_columns) + "|"
        for row in cells
    )


def read_md(source_id, include_raw=False, *, target_tables=False, source_dir=None):
    return _read_report(source_id, include_raw, target_tables=target_tables, source_dir=source_dir)[0]


def _read_report(source_id, include_raw=False, *, target_tables=False, source_dir=None):
    """Read analysis.md. If include_raw=False, strip Section 3 (Raw Light Curve data table) to save tokens.
    
    Keeps: Section 1 (Metadata), Section 2 (Derived Features), Section 4 (Classification Protocol).
    Drops: Section 3 (Raw Light Curve) — the dense per-point data table.
    """
    path = (source_dir or config.SOURCES_DIR) / source_id / "analysis.md"
    if not path.exists():
        return f"[analysis.md not found for {source_id}]", None
    plot_rows = None
    content = path.read_text()
    content, marker, appendix = content.partition("\n\n" + EVENT_TITLE + "\n")
    if target_tables:
        # Recompute the window even for previously generated dual-table files.
        # Their full-history table retains more MJD precision than legacy Day.
        rows = []
        annotation = read_baseline_annotation(path.parent)
        if marker and HISTORY_TITLE in appendix:
            if annotation is None:
                embedded = re.search(r"(?m)^Source baseline annotation: (.*)$", appendix.split(HISTORY_TITLE, 1)[0])
                if embedded:
                    try:
                        value = json.loads(embedded[1])
                        annotation = value if isinstance(value, dict) else {}
                    except ValueError:
                        annotation = {}
            for line in appendix.split(HISTORY_TITLE, 1)[1].splitlines():
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) == 7 and cells[0].isdigit():
                    try:
                        rows.append((int(cells[0]), float(cells[2]), cells[3],
                                     float(cells[4]), float(cells[5])))
                    except ValueError:
                        rows = []
                        break
        rounded = not rows or "MJD reconstructed from rounded Day" in appendix
        rows = rows or archived_rows(content)
        selection = select_photometry(rows)
        tables = photometry_tables(rows, archived=rounded, baseline_annotation=annotation,
                                   selection=selection, include_excluded=False)
        if selection.time_ids or selection.flux_ids:
            from promt import retained_summary
            plot_rows = selection.retained
            content = retained_summary(content, source_id, plot_rows)
            include_raw = False  # Full retained photometry is available in B.
        # The legacy endpoints can belong to different bands. A supplies band-specific slopes.
        content = re.sub(r"(?m)^\| (?:Rise time|Decline rate) \|[^\n]*\n", "", content)
        content = re.sub(r"(?ms)^### 2\.1 Global Morphology[^\n]*\n.*?(?=^#{2,3} |\Z)", "", content)
        content = re.sub(r"(?m)^> Evolution \(secondary\):[^\n]*\n", "", content)
        # Archived reports used the sign of the full-history color change.
        content = re.sub(r"(?im)^(\| \*\*Evolution\*\*[^\n]*?\*\*)(?:Blue to Red \(SN-like\)|Red to Blue \(TDE-like\))(\*\* \|)$",
                         r"\1Full-history change; see post-peak evidence in A\2", content)
    if not include_raw:
        # Keep Sections 1-2 + 4 (drop Section 3 raw data table)
        parts = content.split("## Section 3:")
        if len(parts) >= 2:
            # parts[1] = Section 3 body + Section 4
            after_sec3 = parts[1]
            sec4_start = after_sec3.find("## Section 4:")
            if sec4_start >= 0:
                content = parts[0] + after_sec3[sec4_start:]
            else:
                content = parts[0]
    if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION:
        # A fixed flux floor can label an entire faint, varying light curve as quiet.
        content = re.sub(
            r"(?ms)^### 2\.5 Baseline Detection[^\n]*\n\s*> (?:Quiet =|Threshold:) \|flux\| <"
            r".*?(?=^#{2,3} |\Z)", "", content,
        )
        content = re.sub(
            r"(?m)^(### (?:2\.3 Per-Phase Summary|2\.4 Data Quality Flags)[ \t]*\n(?:[ \t]*\n)*)"
            r"(\|[^\n]*\|(?:\n\|[^\n]*\|)*)", _v5_legacy_table, content,
        )
        # Archived reports and exemplars embed protocols under different section numbers.
        content = re.sub(r"(?ms)^## Section \d+: Classification Protocol[^\n]*\n.*?(?=^## |\Z)", "", content)
        content = re.sub(r"(?m)^> \*\*Interpretation:\*\* Pre-peak baseline[^\n]*\n", "", content)
    return (content.rstrip() + "\n\n" + tables if target_tables else content), plot_rows


def _filtered_plot_b64(source_id, rows):
    if not rows:
        return None
    from plot import draw_lightcurve
    from promt import photometry_array
    arr, bands = photometry_array(rows)
    with BytesIO() as png:
        draw_lightcurve(source_id, arr, png, band_names=bands)
        return base64.b64encode(png.getvalue()).decode()


def read_image_b64(source_id, filename="lightcurve.png", *, source_dir=None):
    path = (source_dir or config.SOURCES_DIR) / source_id / filename
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def has_image(source_id, filename="lightcurve.png"):
    return (config.SOURCES_DIR / source_id / filename).exists()



def _peak_flux(source_id):
    """Extract peak flux (uJy) from analysis.md. Returns None if not found."""
    md_path = config.SOURCES_DIR / source_id / "analysis.md"
    if not md_path.exists():
        return None
    text = md_path.read_text()
    m = re.search(r"Peak flux \| ([\d.]+) uJy", text)
    return float(m.group(1)) if m else None

def _load_fewshot_json(exemplar_set=None):
    """Load curated few-shot exemplars from templates/fewshot{_set}.json.
    Returns dict {class_name: [source_id, ...]} or None if file not found.
    """
    if exemplar_set is None and config.PROMPT_VERSION == config.DUAL_TABLE_VERSION:
        exemplar_set = "v5"
    if exemplar_set:
        path = config.TEMPLATES_DIR / f"fewshot_{exemplar_set}.json"
    else:
        path = config.TEMPLATES_DIR / "fewshot.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def sample_few_shot(idx, n_per_class=None, exclude=None, exemplar_set=None):
    """Sample few-shot examples from labeled sources, excluding certain IDs.

    Priority:
      1. templates/fewshot.json (or fewshot_{exemplar_set}.json) — curated, reproducible
      2. Fall back to random sampling from index.json
    """
    if exclude is None:
        exclude = set()

    # Try curated fewshot.json first
    fs = _load_fewshot_json(exemplar_set)
    if fs:
        selected = []
        for cls_name in config.CLASSES:
            for sid in fs.get(cls_name, []):
                if sid in exclude:
                    continue
                bundle = config.TEMPLATES_DIR / "v5_examples" / sid
                bundled = (config.PROMPT_VERSION == config.DUAL_TABLE_VERSION
                           and (bundle / "analysis.md").is_file() and (bundle / "lightcurve.png").is_file())
                if sid not in idx and not bundled:
                    _progress(f"  [warn] fewshot exemplar '{sid}' not in index.json, skipping")
                    continue
                selected.append((sid, cls_name))
        if selected:
            _progress(f"  [fewshot] using {len(selected)} curated exemplars from "
                  f"fewshot{'_' + exemplar_set if exemplar_set else ''}.json")
            return selected
        _progress(f"  [warn] fewshot{'_' + exemplar_set if exemplar_set else ''}.json "
              f"exists but no valid exemplars, falling back to random")

    # Fallback: random sampling
    if n_per_class is None:
        n_per_class = config.N_SHOT_TEXT
    selected = []
    for cls_name in config.CLASSES:
        pool = [sid for sid, info in idx.items()
                if info["label"] == cls_name and sid not in exclude]
        if not pool:
            continue
        n = min(n_per_class, len(pool))
        chosen = random.sample(pool, n)
        for sid in sorted(chosen):
            selected.append((sid, cls_name))
    return selected


def _make_system_prompt(cot=False, has_cutout=False):
    """Build system prompt from template files in prompts/.

    Args:
        cot: If True, include Chain-of-Thought reasoning instructions.
        has_cutout: If True, include host galaxy cutout guidance.
    """
    classes_str = "|".join(config.CLASSES)
    class_list = ", ".join(config.CLASSES)
    real_classes = [c for c in config.CLASSES if c != "Unsure"]
    real_str = "|".join(real_classes)

    # Load versioned template
    template_path = config.PROMPTS_DIR / f"system_{config.PROMPT_VERSION}.txt"
    if not template_path.exists():
        raise FileNotFoundError(
            f"Prompt template not found: {template_path}\n"
            f"Available versions: {sorted(f.stem for f in config.PROMPTS_DIR.glob('system_*.txt'))}"
        )
    text = template_path.read_text()

    # Replace static placeholders
    text = text.replace("{__CLASS_LIST__}", class_list)
    text = text.replace("{__CLASSES_STR__}", classes_str)
    text = text.replace("{__REAL_STR__}", real_str)

    # Handle host galaxy section (§5)
    if not has_cutout:
        # Remove §5 from "### 5. Host Galaxy" to next "### 6."
        sec5_start = text.find("### 5. Host Galaxy")
        sec6_start = text.find("### 6. Gaia Separation")
        if sec5_start >= 0 and sec6_start > sec5_start:
            text = text[:sec5_start] + text[sec6_start:]

    # Handle CoT section
    if cot:
        cot_template = "cot_v5.txt" if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION else "cot.txt"
        cot_path = config.PROMPTS_DIR / cot_template
        if not cot_path.exists():
            raise FileNotFoundError(f"CoT template not found: {cot_path}")
        cot_text = cot_path.read_text()
        # Replace dynamic step number
        synthesis_step = "Step 7" if has_cutout else "Step 6"
        cot_text = cot_text.replace("{__SYNTHESIS_STEP__}", synthesis_step)
        cot_text = cot_text.replace("{__CLASS_LIST__}", class_list)
        cot_text = cot_text.replace("{__CLASSES_STR__}", classes_str)
        cot_text = cot_text.replace("{__REAL_STR__}", real_str)
        
        # Wrap with Response Format header
        cot_block = (
            "\n## Reasoning Protocol (Chain-of-Thought)\n"
            + cot_text
            + "\n\n## Response Format\n"
        )
    else:
        cot_block = (
            "\n## Response Format\n"
            "Output ONLY a JSON object (no markdown, no thinking process):\n"
        )

    text = text.replace("{__COT_SECTION__}", cot_block)

    return text

_TARGET_HEADING = "## Target: Classify This Source\n\n"
_WISE_AGN_CUTOFF = Decimal("0.5")


def _target_wise_color(report):
    """Read the catalog color from Section 1 of a single target report."""
    section = re.search(r"(?ms)^## Section 1: Source Metadata[ \t]*\n(.*?)(?=^#|\Z)", report)
    if not section:
        return None
    row = re.search(r"(?m)^\|\s*WISE W1/W2/W1-W2\s*\|([^|\n]+)\|[ \t]*$", section[1])
    if not row:
        return None
    cells = [v.strip() for v in row[1].split("/")]
    if len(cells) != 3:
        return None
    # Limits and quality annotations are not measured magnitudes. A dash is
    # the catalog writer's placeholder for a missing band or color.
    if any(v not in ("", "-", "—") and not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", v)
           for v in cells):
        return None
    w1, w2, color = [Decimal(v) if v not in ("", "-", "—") else None for v in cells]
    if color is not None:
        return color
    if w1 is not None and w2 is not None:
        return w1 - w2
    return None


def _target_report(messages):
    if not messages or messages[-1].get("role") != "user":
        return ""
    content = messages[-1]["content"]
    if isinstance(content, str):
        _, heading, report = content.rpartition(_TARGET_HEADING)
        return report if heading else ""
    # In multimodal prompts the target report is the last block, after its
    # images. Never use a WISE measurement from a labeled example.
    if content and content[-1].get("type") == "text":
        return content[-1]["text"]
    return ""


def build_prompt(target_id, few_shot, mode="text", cot=False):
    """Build the API prompt. Returns messages list.
    
    Args:
        target_id: source ID to classify.
        few_shot: list of (source_id, label) tuples (empty → zero-shot).
        mode: "text" or "multimodal".
        cot: if True, include Chain-of-Thought reasoning instructions.
    """
    target_has_cutout = has_image(target_id, "cutout.png")
    system_text = _make_system_prompt(cot=cot, has_cutout=target_has_cutout)

    user_content = []

    # Few-shot examples (skip if zero-shot)
    if few_shot:
        user_content.append({"type": "text", "text":
                             "## Few-Shot Examples\n"
                             "Study these labeled examples using the physical rules above.\n"})

        for fs_id, fs_label in few_shot:
            user_content.append({"type": "text", "text": f"### Example: {fs_label} ({fs_id})\n"})

            source_dir = config.SOURCES_DIR
            curated = config.TEMPLATES_DIR / "v5_examples"
            if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION and (curated / fs_id).is_dir():
                source_dir = curated
            if mode == "multimodal":
                for img_name in config.MULTIMODAL_IMAGES:
                    b64 = read_image_b64(fs_id, img_name, source_dir=source_dir)
                    if b64:
                        user_content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}
                        })

            md_text = read_md(fs_id, source_dir=source_dir)
            user_content.append({"type": "text", "text": md_text + "\n"})

    # Target source
    target_header = "\n---\n\n"
    
    # Flux-scale note: color should use mag (scale-independent). Only decline rate
    # thresholds need scale adjustment since they're still in uJy/d.
    peak = _peak_flux(target_id)
    if config.PROMPT_VERSION != config.DUAL_TABLE_VERSION and peak and (peak > 500 or peak < 100):
        adj_decline = max(round(peak * 0.005), 1)
        adj_slow = max(round(peak * 0.0005), 0.1)
        target_header += (
            f"**Scale Note:** this source has peak={peak:.0f} uJy. "
            f"Color thresholds are in MAG (scale-independent, see system prompt). "
            f"For decline rate: steep > {adj_decline} uJy/d, slow < {adj_slow} uJy/d.\n\n"
        )


    if cot:
        target_header += (
            "## Reasoning Task\n"
            "Reason through each physical discriminator step by step "
            "following the Reasoning Protocol in the system prompt, "
            "then output the classification as JSON.\n\n"
        )

    target_header += _TARGET_HEADING
    user_content.append({"type": "text", "text": target_header})

    target_md, plot_rows = _read_report(target_id, target_tables=config.PROMPT_VERSION == config.DUAL_TABLE_VERSION)
    target_lightcurve_attached = False
    if mode == "multimodal":
        for img_name in config.MULTIMODAL_IMAGES:
            if has_image(target_id, img_name):
                if img_name == "lightcurve.png" and plot_rows is not None:
                    b64 = _filtered_plot_b64(target_id, plot_rows)
                else:
                    b64 = read_image_b64(target_id, img_name)
                if b64:
                    if img_name == "lightcurve.png":
                        target_lightcurve_attached = True
                    label = img_name.replace(".png", "").replace("_", " ")
                    user_content.append({"type": "text", "text": f"[Image: {label}]\n"})
                    user_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}
                    })

    if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION:
        wise_color = _target_wise_color(target_md)
        target_md += (
            "\n\n## Final v5 decision for this target\n"
            "Use the system JSON schema, including Unsure. "
            "In reasoning.primary_signal describe the latest variation in A, then compare it with "
            "the full observed history in B, including data after A. Cite nights, bands, fluxes and errors "
            "for significant changes. Explain how A relates to any activity measured outside it. "
            "Assess baseline stability separately from the search for earlier complete outbursts. "
            "Use only the distinct exposures explicitly marked 'pre-event baseline' in B. "
            "At 20 or fewer, or if unavailable, omit intrinsic baseline variability from the "
            "indicators, preference and confidence; describe baseline coverage as insufficient. "
            "Other pre-window points may sample the rise. Use B's listed smoothed candidate bands and their "
            "dated 14-day levels for sustained irregularity. Raw scatter gives no support. "
            "Cap each of these two indicators at 0.10 in total and tag them as instructed. "
            "Check for same-band drift across comparison nights using the fluxes and errors. Inspect "
            "intermediate post-peak measurements for a resolved rebound, including rows after A. "
            "Cite the measurements and explain how they affect the event interpretation. "
            "Before assigning TDE to a blue event on a variable background, identify measurements "
            "that distinguish it from the historical excursions; use Unsure if attribution is unresolved. "
            "Before using timing, state which of onset, peak and recovery are bracketed in each relevant "
            "band. Report a bound or an unconstrained duration for incomplete phases; apply timing cuts "
            "only if supported over the allowed interval. "
            "Judge amplitude by relative changes in the same band. For documented total flux, give "
            "the fractional change from a named, well-detected positive reference. For difference "
            "flux or an unspecified flux zero, use the ratio of two measured net changes when the "
            "reference change is resolved. Quote the dates and uncertainty. The absolute flux in "
            "uJy and its sign have zero class weight. When only fading is seen, distinguish the later "
            "low state from a pre-event baseline, and use Unsure if the classes are indistinguishable. "
            "A single return to baseline, or incomplete recovery, carries zero weight between SN and TDE. "
            "Describe the episode count and phase order in primary_signal. Exclude a single rise and fall, absence of recurrence, timing coverage and unconstrained trends from directional indicators. "
            "Cite measured event colors with errors before considering their evolution. "
            "In every morphology description, compare dated, same-band levels supported by multiple "
            "observing nights, with uncertainties. Describe the observed change separately in each "
            "covered interval. A high-to-low difference across a gap leaves the intervening path open. "
            "An unresolved local reversal or zero significant adjacent steps establishes neither "
            "smoothness nor irregularity. Use a shape adjective only when the data resolve it. "
            "For SN versus TDE, use resolved curvature or symmetry only to corroborate independent evidence. "
            "Do not use curvature or symmetry alone to choose a label or an Unsure preference; "
            "count related descriptions of the same flare only once. "
            "Distinguish photometric precision from coverage of onset, baseline and color. "
            "Check whether post-window measurements in B continue the event and compare late colors "
            "with measured earlier colors, reporting errors and any inter-band lag. Indicate which "
            "colors are measured and which rely on interpolation. For SN require significant reddening "
            "out of the TDE color zone. If timing limits the inference, keep the label Unsure and "
            "set unsure_preference to one allowed physical class. Explain the weak preference and "
            "its limitations in primary_signal; disclose a tie when the data cannot rank the leaders. "
            "Boundary-overlapping colors "
            "and a single smooth event do not establish a TDE preference. "
            "For an eligible AGN label or preference, compare the event across the full optical history "
            "with a possible superposed SN or TDE. A single sustained change may support AGN when other "
            "measurements connect it to nuclear activity. A second peak is optional. "
            "If citing a local dip and rebound, check both same-band nightly contrasts with their combined "
            "errors. Give scatter or an unconfirmed dip zero AGN weight. Count repeated evidence only once. "
            "If A and B coincide, compare the latest variation with earlier measurements within the shared span. "
            "Gaia counterpart separation does not locate the galaxy center, and WISE color describes the host. "
            "Before describing recurrent brightenings for ANY class, check the chronological sequence "
            "in each claimed band: first low, first high, intervening return to a measured low state, "
            "then a new rise. Compare the two net increases in flux and their errors, not peak heights. "
            "A low after the second high cannot separate the two highs. A small rebound within the "
            "broad trend can be reported in primary_signal; without an independently supported second "
            "episode it gives no recurrence weight to any class. If only generic variability remains, "
            "use Unsure; Others requires positive evidence for another source type."
        )
        if target_lightcurve_attached:
            target_md += (
                " Cross-check the target lightcurve.png against Table B: align the broad envelope "
                "and seasonal gaps with dated same-band fluxes and uncertainties. For a candidate "
                "second rise check its supporting nights in the table; report an unresolved rise or "
                "a disagreement between the plot and measurements in primary_signal when relevant. "
                "The plotted points and error bars represent the same exposures as the table and "
                "supply no additional independent evidence."
            )
        if wise_color is not None and wise_color < _WISE_AGN_CUTOFF:
            target_md += (
                f"\nThe target's measured W1−W2 = {wise_color} mag excludes AGN under the "
                "project's W1−W2 < 0.5 rule for both label and unsure_preference. "
                "Compare TDE, SN and Others using independent evidence. Keep Unsure if unresolved."
            )
    user_content.append({"type": "text", "text": target_md})

    if mode == "text":
        # Flatten to single string for text-only API
        flat = "\n".join(
            item["text"] for item in user_content if item["type"] == "text"
        )
        return [{"role": "system", "content": system_text},
                {"role": "user", "content": flat}]

    return [{"role": "system", "content": system_text},
            {"role": "user", "content": user_content}]


# ═══════════════════════════════════════════════════
# API call
# ═══════════════════════════════════════════════════

MAX_RETRIES = 3

def call_api(messages, model=None, max_tokens=None):
    """Call the LLM API and return response text.

    max_tokens: completion budget. None → config.MAX_TOKENS, which reads
    LLM_MAX_TOKENS from .env (default 12000).
    """
    if model is None:
        model = config.MODEL
    if max_tokens is None:
        max_tokens = config.MAX_TOKENS
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            extra_body = {}
            if not config.SERVER_COT:
                # 关服务端思考链：让模型直接输出 JSON，跳过 reasoning_content 噪音。
                # USTC 网关(LiteLLM)只认这两个姿势之一，think_budget 类参数被过滤。
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            with API_SLOTS.acquire(), _get_client() as client:
                response = client.chat.completions.create(
                    model=model,
                    temperature=config.TEMPERATURE,
                    messages=messages,
                    max_tokens=max_tokens,
                    extra_body=extra_body or None,
                )
            msg = response.choices[0].message
            # Handle USTC API proxy: content may be None, fall back to reasoning_content
            text = msg.content or getattr(msg, "reasoning_content", None) or ""
            return text, response.usage
        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                _progress(f"  [retry {attempt + 1}/{MAX_RETRIES}] {type(e).__name__}")
                import time
                time.sleep(2 ** attempt)
    raise last_error


# ═══════════════════════════════════════════════════
# Response parsing
# ═══════════════════════════════════════════════════

def parse_response(raw_text):
    """Extract JSON from LLM response. Handles markdown code blocks."""
    text = raw_text.strip()
    # Try to extract from ```json ... ``` block
    if "```json" in text:
        start = text.index("```json") + 7
        try:
            end = text.index("```", start)
            text = text[start:end].strip()
        except ValueError:
            text = text[start:].strip()  # truncated block, try as-is
    elif "```" in text:
        start = text.index("```") + 3
        try:
            end = text.index("```", start)
            text = text[start:end].strip()
        except ValueError:
            # Single ``` → check if it's a trailing closer
            # If text before ``` is valid JSON, use that
            before = text[:text.index("```")].strip()
            if before.endswith("}") or before.endswith("]"):
                text = before
            else:
                text = text[start:].strip()
    # Strip trailing ``` if present (LLM sometimes adds closing backticks without opening)
    if text.endswith("```"):
        text = text[:-3].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to find first { and last }
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        pass
    return {"error": "json_parse_failed", "raw": raw_text}


def _missing_unsure_preference(classification):
    pref = classification.get("unsure_preference")
    return classification.get("label") == "Unsure" and (pref not in config.CLASSES or pref == "Unsure")


def _selects_agn(classification):
    return (classification.get("label") == "AGN"
            or (classification.get("label") == "Unsure" and classification.get("unsure_preference") == "AGN"))


def _variability_error(parsed, report):
    """Check the two evidence budgets using the measurements sent for this target."""
    reasoning = parsed.get("reasoning")
    indicators = reasoning.get("indicators") if isinstance(reasoning, dict) else None
    if not isinstance(indicators, list):
        return None
    totals = {"pre_event_variability": Decimal(0), "smoothed_irregularity": Decimal(0)}
    for item in indicators:
        if not isinstance(item, dict):
            continue
        kind = item.get("agn_evidence")
        if not isinstance(kind, str) or kind not in totals:
            if item.get("direction") == "AGN" and kind not in ("host_context", "independent_nuclear_activity"):
                return "Tag each AGN indicator with the appropriate agn_evidence from the system rules."
            continue
        try:
            weight = Decimal(str(item.get("weight")))
        except InvalidOperation:
            return f"Use a numeric weight for {kind}."
        if not weight.is_finite() or not 0 <= weight <= Decimal("0.10"):
            return f"The weight for {kind} must be in [0, 0.10]."
        totals[kind] += weight
        if totals[kind] > Decimal("0.10"):
            return f"The total weight for {kind} across all entries must not exceed 0.10."
        if not weight:
            continue
        if kind == "pre_event_variability":
            count = re.search(r"(?m)^" + re.escape(PRE_EVENT_COUNT) + r"(\d+)$", report)
            if not count or int(count[1]) < PRE_EVENT_MIN_POINTS:
                return "Omit pre_event_variability: fewer than 21 valid exposures are established in the pre-event baseline."
        else:
            bands = re.search(r"(?m)^" + re.escape(SMOOTHED_BANDS) + r"([^\n]+)$", report)
            if not bands or bands[1] == "none" or item.get("band") not in bands[1].split(", "):
                return "Omit smoothed_irregularity unless its band is a listed smoothed candidate in B."
    return None


def request_classification(messages, model=None):
    """Validate a V5 decision against the target input and allow one correction."""
    raw, usage = call_api(messages, model=model)
    parsed = parse_response(raw)
    if config.PROMPT_VERSION != config.DUAL_TABLE_VERSION:
        return parsed, raw, usage
    if isinstance(parsed, dict) and "error" in parsed:
        return parsed, raw, usage
    classification = parsed.get("classification") if isinstance(parsed, dict) else None
    if not isinstance(classification, dict) or classification.get("label") not in config.CLASSES:
        return {"error": "invalid_classification"}, raw, usage
    report = _target_report(messages)
    wise_color = _target_wise_color(report)
    exclude_agn = wise_color is not None and wise_color < _WISE_AGN_CUTOFF
    evidence_error = _variability_error(parsed, report)
    repair_label = _missing_unsure_preference(classification) or (exclude_agn and _selects_agn(classification))
    if repair_label or evidence_error:
        keep_unsure = repair_label and classification["label"] == "Unsure"
        eligible = [label for label in config.CLASSES if label != "Unsure" and not (exclude_agn and label == "AGN")]
        correction = ""
        if exclude_agn:
            correction = (f"The target has measured W1−W2 = {wise_color} mag, below 0.5. "
                          "Exclude AGN as both label and unsure_preference. ")
        if evidence_error:
            limits = [line for line in report.splitlines() if line.startswith((PRE_EVENT_COUNT, SMOOTHED_BANDS))]
            correction += evidence_error + "\n" + "\n".join(limits) + (
                "\nIf no smoothed band qualifies, omit all irregularity indicators. "
                "Only a pre-event baseline count above 20 allows inspection. For pre-event variability, "
                "cite significant changes between independent marked baseline nights and cap the total at 0.10. "
                "For every remaining AGN-directed indicator include the agn_evidence field with one "
                "applicable value: pre_event_variability, smoothed_irregularity, host_context, "
                "or independent_nuclear_activity. Do not relabel disallowed evidence. "
            )
        correction += ("Keep the original Unsure label. " if keep_unsure else
                       "Reassess the event among the eligible classes. Use Unsure when unresolved. ")
        correction += (
            f"Return the complete corrected JSON. For Unsure, give exactly one unsure_preference "
            f"from {', '.join(eligible)}. Briefly explain the decision and its uncertainty in "
            "reasoning.primary_signal; disclose any tie."
        )
        raw, second_usage = call_api(
            [*messages, {"role": "assistant", "content": raw}, {"role": "user", "content": correction}],
            model=model,
        )
        counts = [u for u in (usage, second_usage) if u is not None]
        if counts:
            usage = CompletionUsage(**{
                field: sum(getattr(u, field) for u in counts)
                for field in ("prompt_tokens", "completion_tokens", "total_tokens")
            })
        parsed = parse_response(raw)
        classification = parsed.get("classification") if isinstance(parsed, dict) else None
        if not isinstance(classification, dict) or classification.get("label") not in config.CLASSES:
            return {"error": "invalid_classification after correction"}, raw, usage
        if exclude_agn and _selects_agn(classification):
            return {"error": "AGN excluded by target WISE W1−W2 < 0.5 after correction"}, raw, usage
        evidence_error = _variability_error(parsed, report)
        if evidence_error:
            return {"error": evidence_error + " Still invalid after correction."}, raw, usage
        if (keep_unsure and classification["label"] != "Unsure") or _missing_unsure_preference(classification):
            return {"error": "Unsure response lacks a valid physical-class preference after correction"}, raw, usage
    if classification["label"] != "Unsure":
        classification["unsure_preference"] = None
    return parsed, raw, usage


def _extract_reasoning(raw_text, parsed):
    """Extract CoT reasoning text by removing the JSON part from raw response."""
    if not raw_text:
        return ""
    # Try to find where the JSON starts and take text before it
    json_str = json.dumps(parsed, ensure_ascii=False)
    # Match by first 60 chars of JSON (robust against whitespace variations)
    json_head = json_str[:min(60, len(json_str))]
    idx = raw_text.find(json_head)
    if idx >= 0:
        return raw_text[:idx].strip()
    # Fallback: everything before the first {
    for i, ch in enumerate(raw_text):
        if ch == '{':
            return raw_text[:i].strip()
    return raw_text.strip()


# ═══════════════════════════════════════════════════
# Result saving
# ═══════════════════════════════════════════════════

def _result_filename(source_id):
    """结果 JSON 文件名：_SN_PRF 源保持原 ID（已含 SN_PRF 后缀），其他源原样。"""
    return f"{source_id}.json"


def _dedupe(items):
    """Order-preserving dedupe."""
    out = []
    for x in items:
        if x not in out:
            out.append(x)
    return out


def _normalise_temp_matched(raw, valid_ids):
    """Coerce the model's temporary_label output into ids that were in effect.

    The model may emit a string instead of a list, repeat ids, omit the
    ``temporary_`` prefix, or hallucinate ids that were never registered.
    Only ids present in `valid_ids` count as matches; the rest are returned
    separately so the caller can record them instead of silently keeping them.

    Returns (matched, unknown) — both order-preserving and de-duplicated.
    """
    if raw is None:
        return [], []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    matched, unknown = [], []
    for it in items:
        if not isinstance(it, str):
            it = str(it)
        it = it.strip()
        if not it:
            continue
        if it in valid_ids:
            matched.append(it)
        elif f"temporary_{it}" in valid_ids:   # model dropped the prefix
            matched.append(f"temporary_{it}")
        else:
            unknown.append(it)
    return _dedupe(matched), _dedupe(unknown)


def _build_temporary_block(collection, raw_matched):
    """Snapshot of the temporary layer as it applied to THIS classification.

    The registry is mutable (labels can be edited or removed, and a label with
    empty `collections` applies globally), so recording the collection name
    alone cannot reproduce why a source was tagged. This block stores the
    effective label definitions used for the prompt, plus what the model
    matched — making each result self-describing and auditable.

    `labels` empty  -> the temporary layer was NOT applied (matched stays None)
    `matched: []`   -> the layer ran but the model matched nothing
    """
    block = {"collection": collection, "labels": [], "matched": None}
    if not collection:
        return block
    try:
        from temporary import list_temporary_labels
        labels = list_temporary_labels(collection)
    except Exception:
        # temporary.py missing/broken must never break classification.
        return block
    block["labels"] = [
        {"id": lb.get("id"), "name": lb.get("name", ""),
         "criteria": lb.get("positive_criteria", "")}
        for lb in labels if lb.get("id")
    ]
    if not block["labels"]:
        return block
    valid_ids = {lb["id"] for lb in block["labels"]}
    matched, unknown = _normalise_temp_matched(raw_matched, valid_ids)
    block["matched"] = matched
    if unknown:
        # Hallucinated / stale ids the model emitted but that are not in effect.
        block["unknown_matched"] = unknown
    return block


def _has_zero_weight(indicator):
    if not isinstance(indicator, dict):
        return False
    weight = indicator.get("weight")
    if isinstance(weight, str):
        try:
            return Decimal(weight).is_zero()
        except InvalidOperation:
            return False
    return type(weight) in (int, float) and weight == 0


def save_result(source_id, parsed, raw_response, usage, mode, model, few_shot, cot=False,
                collection=None, *, messages=None):
    if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION:
        classification = parsed.get("classification", {})
        if _missing_unsure_preference(classification):
            raise ValueError("V5 Unsure requires a physical-class preference")
        report = (_target_report(messages) if messages is not None
                  else read_md(source_id, target_tables=True))
        evidence_error = _variability_error(parsed, report)
        if evidence_error:
            raise ValueError(evidence_error)
        if _selects_agn(classification):
            wise_color = _target_wise_color(report)
            if wise_color is not None and wise_color < _WISE_AGN_CUTOFF:
                raise ValueError("AGN excluded by target WISE W1−W2 < 0.5")
    temp_block = _build_temporary_block(collection, parsed.get("temporary_label"))
    # Backward-compatible top-level key (TDEweb filters on it). Only honoured
    # when the layer was actually applied: otherwise the prompt never asked for
    # temporary labels, so any value the model volunteered is unverified and
    # must NOT be treated as a match (TDEweb would filter on it).
    if temp_block["labels"]:
        top_temp_label = temp_block["matched"]
    else:
        top_temp_label = None
        raw_temp = parsed.get("temporary_label")
        if raw_temp is not None:
            # Audit trail: model emitted a temp field although no layer applied.
            temp_block["ignored_matched"] = raw_temp
    # Cutout morphology (v4+): STAR/GALAXY verdict + nested host-galaxy block. These
    # keys used to be dropped silently from the saved result, so `host_galaxy` always
    # read back as null even when the model filled it. v3 prompts emit no
    # image_morphology -> None; the top-level host_galaxy is mirrored out of
    # image_morphology.host_galaxy when v4 supplies it, else falls back to whatever
    # the model volunteered.
    reasoning = parsed.get("reasoning", {})
    if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION and isinstance(reasoning, dict):
        indicators = reasoning.get("indicators")
        if isinstance(indicators, list):
            reasoning = {**reasoning, "indicators": [x for x in indicators if not _has_zero_weight(x)]}
    img_morph = (reasoning or {}).get("image_morphology")
    result = {
        "source_id": source_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "mode": mode,
        "tokens": {
            "prompt": usage.prompt_tokens if usage else 0,
            "completion": usage.completion_tokens if usage else 0,
            "total": usage.total_tokens if usage else 0,
        },
        "classification": parsed.get("classification", {}),
        "reasoning": reasoning,
        "image_morphology": img_morph,
        "host_galaxy": (img_morph or {}).get("host_galaxy") or parsed.get("host_galaxy"),
        "quality": parsed.get("quality", {}),
        # Temporary layer as it applied to this run: collection + the effective
        # label definitions used for the prompt + normalised matches.
        "temporary": temp_block,
        # Backward-compatible flat key (TDEweb filters on it): [] = layer ran
        # but matched nothing, None = layer not applied.
        "temporary_label": top_temp_label,
        "few_shot": [{"id": fs[0], "label": fs[1]} for fs in few_shot],
        "cot": cot,
        "cot_reasoning": _extract_reasoning(raw_response, parsed),
        "_raw_response": raw_response,
    }
    out_path = config.RESULTS_DIR / _result_filename(source_id)
    temp = out_path.with_name(f".{out_path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as f:
            if out_path.exists():
                temp.chmod(out_path.stat().st_mode & 0o777)
            json.dump(result, f, indent=2, ensure_ascii=False)
        temp.replace(out_path)
    finally:
        temp.unlink(missing_ok=True)
    return result


# ═══════════════════════════════════════════════════
# Classify one source
# ═══════════════════════════════════════════════════

def classify_one(source_id, mode="text", n_shot=None, model=None, force=False, cot=False,
                exemplar_set=None, collection=None):
    """Classify a single source.

    Args:
        cot: if True, enable Chain-of-Thought reasoning.
        exemplar_set: name of curated exemplar set (e.g. "boundary", "textbook").
                      Loads templates/fewshot_{exemplar_set}.json.
        collection: optional remote WFST collection name. If given and that
                    collection has temporary labels registered, a temporary
                    section + temporary few-shot are layered onto the base
                    prompt (same additive behaviour as classify_pipeline). If
                    empty/None, runs exactly as the base version.
    """
    # Check if already done
    result_path = config.RESULTS_DIR / _result_filename(source_id)
    if result_path.exists() and not force:
        _progress(f"  [skip] {source_id} -- result already exists (use --force to redo)")
        return None

    # Check source exists
    md_path = config.SOURCES_DIR / source_id / "analysis.md"
    if not md_path.exists():
        _progress(f"  [error] {source_id} -- analysis.md not found. Run promt.py first.")
        return None

    # Load index
    idx = promt_load_index()

    # Sample few-shot (exclude the target itself)
    if n_shot is None:
        n_shot = config.N_SHOT_MULTIMODAL if mode == "multimodal" else config.N_SHOT_TEXT

    few_shot = sample_few_shot(idx, n_per_class=n_shot, exclude={source_id},
                               exemplar_set=exemplar_set)
    if n_shot > 0 and not few_shot:
        _progress(f"  [error] {source_id} -- no labeled examples available in index.json")
        return None

    # Optional temporary layer: merge temporary few-shot before building prompt.
    temp_section = ""
    if collection:
        try:
            from temporary import build_system_section, build_temporary_few_shot
        except ImportError:
            temp_section, temp_few = "", []
        else:
            temp_section = build_system_section(collection)
            temp_few = build_temporary_few_shot(
                collection, exclude={source_id, *[s for s, _ in few_shot]})
            few_shot = few_shot + temp_few

    # Build prompt
    mode_str = f"{mode}, {len(few_shot)}-shot"
    if cot:
        mode_str += ", CoT"
    if collection:
        mode_str += f", temp({collection})"
    _progress(f"  {source_id}: building prompt ({mode_str})")
    messages = build_prompt(source_id, few_shot, mode, cot=cot)

    # Optional temporary layer: append temporary-classes system section.
    if temp_section and len(messages) == 2:
        messages[0]["content"] = messages[0]["content"] + temp_section

    parsed, raw_text, usage = request_classification(messages, model=model)
    if "error" in parsed:
        _progress(f"  [error] {source_id}: {parsed['error']}")
        return None

    # Save
    result = save_result(source_id, parsed, raw_text, usage, mode,
                         model or config.MODEL, few_shot, cot=cot,
                         collection=collection, messages=messages)

    # Print summary
    cls_info = result.get("classification", {})
    label = cls_info.get("label", "?")
    conf = cls_info.get("confidence", "?")
    score = cls_info.get("score", 0)
    if label == "Unsure" and cls_info.get("unsure_preference"):
        label = f"Unsure → {cls_info['unsure_preference']}"
    _progress(f"  [done] {source_id} -> {label} ({conf}, score={score:.2f}) "
          f"[{result['tokens']['total']} tokens]")

    return result


def classify_all_unlabeled(mode="text", n_shot=None, model=None, force=False, cot=False,
                          exemplar_set=None):
    """Classify all sources labeled 'unknown' in index.json."""
    idx = promt_load_index()
    unlabeled = [sid for sid, info in idx.items() if info["label"] == "unknown"]
    if not unlabeled:
        print("No unlabeled sources found in index.json")
        return
    workers = min(config.LLM_CONCURRENCY, len(unlabeled))
    print(f"Classifying {len(unlabeled)} unlabeled sources with {workers} workers...")
    done = 0
    sources = iter(sorted(unlabeled))

    def run_one(sid):
        return classify_one(sid, mode=mode, n_shot=n_shot, model=model, force=force,
                            cot=cot, exemplar_set=exemplar_set)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(run_one, sid) for sid in itertools.islice(sources, workers)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                done += bool(future.result())
                sid = next(sources, None)
                if sid is not None:
                    pending.add(pool.submit(run_one, sid))
    print(f"\nDone: {done}/{len(unlabeled)} classified")


def show_result(source_id):
    path = config.RESULTS_DIR / _result_filename(source_id)
    if not path.exists():
        print(f"No result found for {source_id}")
        return
    r = json.loads(path.read_text())
    c = r.get("classification", {})
    q = r.get("quality", {})
    reasoning = r.get("reasoning", {})
    print(f"\n{'='*60}")
    print(f"  {source_id}")
    print(f"{'='*60}")
    label = c.get("label", "?")
    if label == "Unsure" and c.get("unsure_preference"):
        label = f"Unsure → {c['unsure_preference']}"
    print(f"  Classification: {label}  ({c.get('confidence', '?')}, score={c.get('score', 0):.2f})")
    print(f"  Model: {r.get('model', '?')}  |  Mode: {r.get('mode', '?')}  |  {r['tokens']['total']} tokens")
    if reasoning.get("summary"):
        print(f"\n  Summary: {reasoning['summary']}")
    if reasoning.get("indicators"):
        print(f"\n  Key Indicators:")
        for ind in reasoning["indicators"]:
            direction_mark = "->TDE" if ind.get("direction") == "TDE" else ("->SN" if ind.get("direction") == "SN" else "")
            print(f"    [{ind.get('weight', 0):.2f}] {ind.get('name', '?')}: {ind.get('value', '?')} {direction_mark}")
    if q.get("flags"):
        print(f"\n  Quality Flags:")
        for f in q["flags"]:
            if isinstance(f, dict):
                print(f"    [{f.get('severity', '?')}] {f.get('flag', '?')}: {f.get('detail', '?')}")
            else:
                print(f"    - {f}")
    print(f"{'='*60}\n")


def promt_load_index():
    if config.INDEX_FILE.exists():
        return json.loads(config.INDEX_FILE.read_text())
    return {}


# ═══════════════════════════════════════════════════
# Pipeline entry point for external callers (TDEweb)
# ═══════════════════════════════════════════════════

def classify_pipeline(source_id, model=None, cot=False, temporary_collection=None):
    """One-shot LLM classification for external callers (TDEweb).

    Assumes analysis.md already exists for the source (caller handles
    promt→generate_md + plot→draw_lightcurve + cutout→download_cutout).

    Args:
        temporary_collection: optional remote WFST collection name. If given
            and that collection has temporary labels registered, a
            temporary-classes section + temporary few-shot are layered onto the
            base prompt and "temporary_label" is preserved in the returned dict
            and written into the saved result. If empty/None, the pipeline
            runs exactly as the base version (no temporary layer).

    Returns dict with keys: label, confidence, score, unsure_preference,
    primary_signal, indicators, flags, tokens, cot_reasoning[, temporary_label].
    """
    if model is None:
        model = config.MODEL
    idx = promt_load_index()
    few_shot = sample_few_shot(idx, n_per_class=1, exclude={source_id})

    # Optional temporary layer: merge temporary few-shot before building prompt.
    temp_section = ""
    temp_few = []
    if temporary_collection:
        from temporary import build_system_section, build_temporary_few_shot
        temp_section = build_system_section(temporary_collection)
        temp_few = build_temporary_few_shot(temporary_collection,
                                            exclude={source_id, *[s for s, _ in few_shot]})
        few_shot = few_shot + temp_few

    messages = build_prompt(source_id, few_shot, mode="multimodal", cot=cot)

    # Optional temporary layer: append temporary-classes system section.
    if temp_section and len(messages) == 2:
        messages[0]["content"] = messages[0]["content"] + temp_section

    parsed, raw_text, usage = request_classification(messages, model=model)
    if "error" in parsed:
        return {"error": parsed["error"]}
    result = save_result(source_id, parsed, raw_text, usage,
                         mode="multimodal", model=model,
                         few_shot=few_shot, cot=cot,
                         collection=temporary_collection, messages=messages)
    out = {
        "label": result["classification"].get("label", "?"),
        "confidence": result["classification"].get("confidence", "?"),
        "score": result["classification"].get("score", 0),
        "unsure_preference": result["classification"].get("unsure_preference"),
        "primary_signal": result["reasoning"].get("primary_signal", ""),
        "indicators": result["reasoning"].get("indicators", []),
        "flags": result["quality"].get("flags", []),
        "tokens": result["tokens"],
        "cot_reasoning": result.get("cot_reasoning", ""),
    }
    # Temporary layer: expose the normalised snapshot (may be absent → None).
    out["temporary"] = result["temporary"]
    if result["temporary_label"] is not None:
        out["temporary_label"] = result["temporary_label"]
    return out


# ═══════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="classify.py - LLM-based light curve classification")
    parser.add_argument("source_id", nargs="?", help="source ID to classify or show results")
    parser.add_argument("--mode", choices=["text", "multimodal"], default="text")
    parser.add_argument("--n-shot", type=int, help="few-shot examples per class")
    parser.add_argument("--model", help="model override")
    parser.add_argument("--all-unlabeled", action="store_true", help="classify all unlabeled")
    parser.add_argument("--results", action="store_true", help="show saved results")
    parser.add_argument("--force", action="store_true", help="reclassify even if result exists")
    parser.add_argument("--cot", action="store_true", help="enable Chain-of-Thought reasoning")
    parser.add_argument("--exemplar-set", help="curated exemplar set name (loads templates/fewshot_NAME.json)")
    parser.add_argument("--collection", help="remote WFST collection name whose temporary labels to layer on (additive; empty = base)")
    args = parser.parse_args()

    if args.all_unlabeled:
        classify_all_unlabeled(mode=args.mode, n_shot=args.n_shot, model=args.model,
                               force=args.force, cot=args.cot,
                               exemplar_set=args.exemplar_set)
    elif args.results and args.source_id:
        show_result(args.source_id)
    elif args.source_id:
        classify_one(args.source_id, mode=args.mode, n_shot=args.n_shot, model=args.model,
                     force=args.force, cot=args.cot,
                     exemplar_set=args.exemplar_set, collection=args.collection)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
