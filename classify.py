#!/usr/bin/env python3
"""
classify.py - Classify light curves using LLM via API

Usage:
  python classify.py WFST_J101658
  python classify.py --all-unlabeled
  python classify.py WFST_J101658 --n-shot 3 --mode text
"""

import sys, os, json, random, argparse, base64, re, itertools, threading
from pathlib import Path
from datetime import datetime, timezone

import httpx
from openai import OpenAI

import config
from event_tables import EVENT_TITLE, HISTORY_TITLE, archived_rows, photometry_tables


_KEY_POOL = itertools.cycle(config.API_KEYS)
_KEY_LOCK = threading.Lock()


def _get_client():
    """Create a fresh OpenAI client per call.

    Historically, reusing a single httpx session across calls caused
    SSLEOFError / SSL session reuse failures with the USTC API proxy.
    Creating a new client each time avoids cached SSL sessions that
    the proxy rejects.  If the upstream API or httpx version changes,
    test with a module-level singleton — revert to this pattern only
    if the SSL errors return.

    Round-robin over config.API_KEYS so concurrent callers (ThreadPoolExecutor
    in TDEweb, or parallel CLI shards) spread load across keys; USTC counts
    concurrency slots per-key, so multiple keys = more parallel slots.
    """
    with _KEY_LOCK:
        key = next(_KEY_POOL)
    # trust_env 默认 False：不读 shell 的 HTTP_PROXY/HTTPS_PROXY/ALL_PROXY。
    # 机器上带 socks:// 全局代理时，httpx 会在构造客户端阶段直接抛
    # "Unknown scheme for proxy URL"，让 CLI 与 TDEweb RLHL 分类全线失败；
    # 需要走代理时在 .env 设 LLM_TRUST_ENV=true。
    return OpenAI(
        base_url=config.API_BASE_URL,
        api_key=key,
        timeout=300,
        http_client=httpx.Client(trust_env=config.TRUST_ENV_PROXY, timeout=300),
    )


# ═══════════════════════════════════════════════════
# Prompt building
# ═══════════════════════════════════════════════════

def read_md(source_id, include_raw=False, *, target_tables=False, source_dir=None):
    """Read analysis.md. If include_raw=False, strip Section 3 (Raw Light Curve data table) to save tokens.
    
    Keeps: Section 1 (Metadata), Section 2 (Derived Features), Section 4 (Classification Protocol).
    Drops: Section 3 (Raw Light Curve) — the dense per-point data table.
    """
    path = (source_dir or config.SOURCES_DIR) / source_id / "analysis.md"
    if not path.exists():
        return f"[analysis.md not found for {source_id}]"
    content = path.read_text()
    content, marker, appendix = content.partition("\n\n" + EVENT_TITLE + "\n")
    if target_tables:
        # Recompute the window even for previously generated dual-table files.
        # Their full-history table retains more MJD precision than legacy Day.
        rows = []
        if marker and HISTORY_TITLE in appendix:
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
        tables = photometry_tables(rows or archived_rows(content), archived=rounded)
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
        # Archived reports and exemplars embed protocols under different section numbers.
        content = re.sub(r"(?ms)^## Section \d+: Classification Protocol[^\n]*\n.*?(?=^## |\Z)", "", content)
        content = re.sub(r"(?m)^> \*\*Interpretation:\*\* Pre-peak baseline[^\n]*\n", "", content)
    return content.rstrip() + "\n\n" + tables if target_tables else content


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
                    print(f"  [warn] fewshot exemplar '{sid}' not in index.json, skipping")
                    continue
                selected.append((sid, cls_name))
        if selected:
            print(f"  [fewshot] using {len(selected)} curated exemplars from "
                  f"fewshot{'_' + exemplar_set if exemplar_set else ''}.json")
            return selected
        print(f"  [warn] fewshot{'_' + exemplar_set if exemplar_set else ''}.json "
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
        cot_path = config.PROMPTS_DIR / "cot.txt"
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

    target_header += "## Target: Classify This Source\n\n"
    user_content.append({"type": "text", "text": target_header})

    if mode == "multimodal":
        for img_name in config.MULTIMODAL_IMAGES:
            if has_image(target_id, img_name):
                b64 = read_image_b64(target_id, img_name)
                if b64:
                    label = img_name.replace(".png", "").replace("_", " ")
                    user_content.append({"type": "text", "text": f"[Image: {label}]\n"})
                    user_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}
                    })

    target_md = read_md(target_id, target_tables=config.PROMPT_VERSION == config.DUAL_TABLE_VERSION)
    if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION:
        target_md += (
            "\n\n## Final v5 decision for this target\n"
            "Use the system JSON schema, including Unsure. "
            "In reasoning.primary_signal describe the latest variation in A, then compare it with "
            "the full observed history in B, including data after A. Cite nights, bands, fluxes and errors "
            "for significant excursions. Explain whether A repeats the global pattern or stands apart. "
            "Assess baseline stability separately from the search for earlier complete outbursts. "
            "Check for same-band drift across comparison nights using the fluxes and errors. Inspect "
            "intermediate post-peak measurements for a resolved rebound, including rows after A. "
            "Cite the measurements and explain how they affect the event interpretation. "
            "Before assigning TDE to a blue event on a variable background, identify measurements "
            "that distinguish it from the historical excursions; use Unsure if attribution is unresolved. "
            "Before using timing, state which of onset, peak and recovery are bracketed in each relevant "
            "band. Report a bound or an unconstrained duration for incomplete phases; apply timing cuts "
            "only if supported over the allowed interval. "
            "Interpret signed flux changes within a band using their uncertainties. Negative flux alone "
            "cannot establish an artifact or Others. When only fading is seen, distinguish the later "
            "low state from a pre-event baseline, and use Unsure if the classes are indistinguishable. "
            "A single return to baseline, or incomplete recovery, carries zero weight between SN and TDE. "
            "Describe the episode count and phase order in primary_signal. Exclude a single rise and fall, absence of recurrence, timing coverage and unconstrained trends from directional indicators. "
            "Cite measured event colors with errors before considering their evolution. "
            "Use resolved light-curve morphology only to corroborate independent evidence. "
            "Do not use curvature or symmetry alone to choose a label or an Unsure preference; "
            "count related descriptions of the same flare only once. "
            "Distinguish photometric precision from coverage of onset, baseline and color. "
            "Check whether post-window measurements in B continue the event and compare late colors "
            "with measured earlier colors, reporting errors and any inter-band lag. Indicate which "
            "colors are measured and which rely on interpolation. For SN require significant reddening "
            "out of the TDE color zone. If timing limits the inference, use Unsure; give a preference "
            "only with positive directional evidence, otherwise null. Boundary-overlapping colors "
            "and a single smooth event do not establish a TDE preference. "
            "If A continues persistent irregular same-band fluctuations resolved above the errors in B, "
            "consider AGN. Use Unsure with an AGN preference when that interpretation is favored weakly. "
            "If A and B coincide, compare the latest variation with earlier measurements within the shared span. "
            "Gaia counterpart separation does not locate the galaxy center, and WISE color describes the host. "
            "For recurrent-variable Others, cite the intervening observations that establish a quiet level "
            "and separate the latest brightening from an earlier comparable episode. A local minimum or "
            "gap alone cannot separate episodes. If the interpretations remain indistinguishable, use Unsure."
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
            response = _get_client().chat.completions.create(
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
                print(f"  [retry {attempt + 1}/{MAX_RETRIES}] {e}")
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


def save_result(source_id, parsed, raw_response, usage, mode, model, few_shot, cot=False,
                collection=None):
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
    img_morph = (parsed.get("reasoning") or {}).get("image_morphology")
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
        "reasoning": parsed.get("reasoning", {}),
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
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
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
        print(f"  [skip] {source_id} -- result already exists (use --force to redo)")
        return None

    # Check source exists
    md_path = config.SOURCES_DIR / source_id / "analysis.md"
    if not md_path.exists():
        print(f"  [error] {source_id} -- analysis.md not found. Run promt.py first.")
        return None

    # Load index
    idx = promt_load_index()

    # Sample few-shot (exclude the target itself)
    if n_shot is None:
        n_shot = config.N_SHOT_MULTIMODAL if mode == "multimodal" else config.N_SHOT_TEXT

    few_shot = sample_few_shot(idx, n_per_class=n_shot, exclude={source_id},
                               exemplar_set=exemplar_set)
    if n_shot > 0 and not few_shot:
        print(f"  [error] {source_id} -- no labeled examples available in index.json")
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
    print(f"  {source_id}: building prompt ({mode_str})")
    messages = build_prompt(source_id, few_shot, mode, cot=cot)

    # Optional temporary layer: append temporary-classes system section.
    if temp_section and len(messages) == 2:
        messages[0]["content"] = messages[0]["content"] + temp_section

    # Call API
    raw_text, usage = call_api(messages, model=model)

    # Parse
    parsed = parse_response(raw_text)

    # Save
    result = save_result(source_id, parsed, raw_text, usage, mode,
                         model or config.MODEL, few_shot, cot=cot,
                         collection=collection)

    # Print summary
    cls_info = result.get("classification", {})
    label = cls_info.get("label", "?")
    conf = cls_info.get("confidence", "?")
    score = cls_info.get("score", 0)
    print(f"  [done] {source_id} -> {label} ({conf}, score={score:.2f}) "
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
    print(f"Classifying {len(unlabeled)} unlabeled sources...")
    done = 0
    for sid in sorted(unlabeled):
        result = classify_one(sid, mode=mode, n_shot=n_shot, model=model, force=force, cot=cot,
                              exemplar_set=exemplar_set)
        if result:
            done += 1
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
    print(f"  Classification: {c.get('label', '?')}  ({c.get('confidence', '?')}, score={c.get('score', 0):.2f})")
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

    raw_text, usage = call_api(
        messages, model=model,
    )
    parsed = parse_response(raw_text)
    if "error" in parsed:
        return {"error": parsed["error"]}
    result = save_result(source_id, parsed, raw_text, usage,
                         mode="multimodal", model=model,
                         few_shot=few_shot, cot=cot,
                         collection=temporary_collection)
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