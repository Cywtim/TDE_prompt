# ZTF_prompt

An LLM-based astronomical light-curve classification tool. It converts `npy`/`csv` light-curve data into a structured Markdown analysis report, then calls a large model via few-shot prompting to classify the source.

---

## Directory Structure

```
ZTF_prompt/
├── .env                 ← API key configuration
├── config.py            ← global configuration
├── promt.py             ← data → MD analysis report
├── plot.py              ← data → light-curve PNG (for multimodal classification)
├── classify.py          ← MD → LLM → classification result
├── eval.py              ← evaluate accuracy (actively calls the API)
├── summary.py           ← aggregate existing results + produce plots (zero API cost)
├── run.sh               ← one-shot full workflow script
├── diag.py              ← network diagnostic tool
├── MAD.py               ← median absolute deviation (MAD) feature computation
├── enrich.py            ← enrich with host-galaxy Gaia/WISE info
├── enrich_analysis.py   ← enrich analysis.md (color ranges/AGN/baseline)
├── cutout.py            ← host-galaxy cutout download (SDSS → China-VO HiPS → DSS)
├── download_cutouts.py  ← batch cutout download
├── extract_radec.py     ← extract ra/dec from metadata
├── eval_cutout.py       ← cutout quality assessment
├── promt_old.py         ← legacy version of promt.py (reference only, do not use)
│
├── prompts/             ← external System Prompt files
│   ├── system_v1.txt        ← Prompt v1
│   ├── system_v2.txt        ← Prompt v2
│   ├── system_v3.txt        ← Prompt v3
│   ├── system_v4.txt        ← Prompt v4 (current default) = v3 + STAR/GALAXY cutout
│   │                           morphology gate (§0.5); records `reasoning.image_morphology`
│   │                           (incl. nested `host_galaxy` block) + closed `quality.flags`
│   │                           vocabulary. Fallback to v3 with PROMPT_VERSION=v3
│   ├── system_v5.txt        ← Prompt v2 + current-event and full-history photometry tables
│   └── cot.txt              ← Chain-of-Thought additional instructions
├── templates/           ← Few-shot exemplar configuration files
│   ├── fewshot.json          ← default exemplars (TDE+SN each ×1)
│   ├── fewshot_text.json     ← text mode 3-shot (TDE+SN each ×3)
│   └── fewshot_boundary.json ← boundary samples (conflicting signals, anchors decision boundary)
│
├── sources/             ← generated files (one subdirectory per source)
│   └── {id}/
│       ├── analysis.md      ← structured analysis report
│       ├── lightcurve.png   ← light-curve plot (u=blue, g=green, r=red)
│       └── cutout.png       ← SDSS host-galaxy cutout (optional)
├── index.json           ← label index of all sources
├── results/             ← classification result JSON
├── results_enriched/    ← enriched result JSON
├── data/                ← downloaded raw data (e.g. AGN flux)
├── WFSTtest/            ← WFST test data
└── summary/             ← summary JSON + confusion-matrix/distribution plot PNG
```

---

## Step 1: Configuration

Edit the `.env` file and fill in the API key:

```
LLM_API_KEY=***
LLM_MODEL=deepseek-v4-pro
LLM_CONCURRENCY=15
```

- `LLM_API_KEY` selects one credential. Configurations that only set `LLM_API_KEY_LIST` use its first nonempty entry.
- `LLM_CONCURRENCY` sets the maximum number of simultaneous classification requests for the configured key (default 15). The CLI batch and the TDEweb pending/repending batch use this worker count by default. POSIX processes running as the same user on one host coordinate using a shared temporary directory. Other platforms enforce the limit within each process.
- `LLM_MODEL`: model name (default `deepseek-v4-pro`)

---

## Step 2: Generate labeled data (few-shot pool)

Classification needs sources with known labels as examples. First generate MD files for TDE and SN:

```bash
# TDE (real sources, no synth mocks)
python promt.py --batch /home/cyan/AppData/VScode/TDeck/ZTF_TDE/data/TS/Flux/TDE/ --label TDE

# SN
python promt.py --batch /home/cyan/AppData/VScode/TDeck/ZTF_TDE/data/TS/Flux/SN/ --label SN
```

> Note: `--batch` processes all `.npy` and `.csv` files in the directory. To process just a few, use single-file mode.

---

## Step 3: Generate light-curve plots (multimodal mode)

```bash
# Single source
python plot.py /path/to/source_flux.npy --source-id WFST_J101658

# Batch
python plot.py --batch /home/.../Flux/TDE/ --max 50

# Generate for all sources in index.json
python plot.py --all
```

Output is written to `sources/{id}/lightcurve.png`: u band in blue, g band in green, r band in red, with error bars and peak annotation.

> Multimodal classification needs the PNG file. `classify.py --mode multimodal` reads it automatically, and degrades to text mode if the PNG is missing.

---

## Few-Shot Exemplar Management

The few-shot examples used during classification can be precisely controlled via `templates/fewshot*.json`, replacing the default random sampling.

### Three presets

| File | Use | TDE examples | SN examples |
|------|-----|-------------|-------------|
| `fewshot.json` | **default** multimodal (1-shot) | `wmx_TDE_2024lhc`<br>Δ=-8.7, 432pts, strong TDE | `ZTF19aaapnxn`<br>Δ=+6.2, 444pts, textbook SN |
| `fewshot_text.json` | text mode (3-shot) | 3: lhc / pvu / uvz | 3: aaapnxn / aagrdcs / aajxwnz |
| `fewshot_boundary.json` | boundary samples | `wmx_TDE_2022arb`<br>Δ=**0.0 Flat** (no color signal) | `ZTF19aagmsrr`<br>Δ=**-176 Red→Blue** (color looks TDE) |

### Principle

- **Textbook exemplars** (default/text): full signal coverage, teaches the model "what it should look like".
- **Boundary exemplars**: conflicting signals — the 2022arb TDE has no color evolution, while the aagmsrr SN has extreme Red→Blue. This forces the model to do **signal-weight reasoning** rather than simple pattern matching, anchoring the decision boundary.

### Loading logic

```
--exemplar-set boundary  →  templates/fewshot_boundary.json
--exemplar-set text      →  templates/fewshot_text.json
(no flag)                →  templates/fewshot.json
(file missing/empty)     →  fallback to random sampling (legacy behavior)
```

### Customization

```bash
# Edit the exemplar list (add/remove/change IDs; list length = n_shot)
vim templates/fewshot.json

# Create a new set
cp templates/fewshot.json templates/fewshot_my_custom.json
python classify.py WFST_J101658 --exemplar-set my_custom

# Fall back to random sampling
mv templates/fewshot.json templates/fewshot.json.bak
```

---

### V5 pre-event baseline

V5 filters the target before calculating optical evidence. A time block of up to three distinct valid exposures is excluded when separated from other observations by two wholly unsampled 14-day bins (all bands combined). Within each remaining block and band, a flux group of up to three exposures is excluded when a comparison group has at least four and the intervening gap exceeds both five combined endpoint errors and five times the median spacing between adjacent ordered flux values. Either rule can exclude a measurement. The archived table preserves its Row ID and reason. The classification tables, derived features and target light-curve image use the retained rows.

For a reviewed baseline, place `pre_event_baseline.json` beside the source's `analysis.md`. Supply either the Row IDs in the source photometry table, for example `{"row_ids": [1, 2, 3]}`, or one inclusive absolute MJD interval, for example `{"mjd_range": [60000.0, 60010.0]}`. An empty Row ID list declares an empty baseline. An unreadable or conflicting annotation disables the indicator.

Without an annotation V5 checks the preceding observing block, separated by at least two empty 14-day bins, or a contiguous run of reference nights before the event in continuous coverage. It requires at least two baseline nights, checks for a possible prior event, and requires two significantly higher event nights in each represented band. Ambiguous coverage yields an unavailable baseline. Table B marks each selected exposure as `pre-event baseline`. Only more than 20 distinct valid marked exposures enable assessment of intrinsic pre-event variability.

## Step 4: Classification

```bash
# Classify a single source (default: 3-shot, no CoT, text mode)
python classify.py WFST_J101658

# Multimodal mode (needs lightcurve.png)
python classify.py WFST_J101658 --mode multimodal --model qwen3.6-chat

# Classify all unknown sources
python classify.py --all-unlabeled

# Force re-classification (overwrite existing result)
python classify.py WFST_J101658 --force

# Adjust few-shot count
python classify.py WFST_J101658 --n-shot 2          # 2-shot
python classify.py WFST_J101658 --n-shot 0           # zero-shot

# Enable Chain-of-Thought (step-by-step reasoning)
python classify.py WFST_J101658 --cot

# CoT + few-shot combination
python classify.py WFST_J101658 --cot --n-shot 2

# Switch model
python classify.py WFST_J101658 --model qwen3.6-reasoner

# Switch exemplar set
python classify.py WFST_J101658 --exemplar-set boundary    # boundary samples
python classify.py WFST_J101658 --exemplar-set text        # text 3-shot
```

### Temporary Labels (CLI)

Temporary labels are **optional additive** extra categories layered on top of the
base classification. Each temporary label uses a **positive criterion**, so a source
may match zero/one/many at once — independently of its base class. Labels are
managed via `temporary.py` and stored in `temporary_registry.json`.

**Global vs collection — who cares about what:**

- **The prompt layer / CLI cares ONLY about global labels.** A temporary label added
  *without* a `collections` binding is **global**: it applies to **every** classification
  run by default, with no flag needed. For plain prompt / CLI usage you just add global
  labels and they take effect everywhere — the CLI does not need to think about
  collections at all.
- **Collections are a web (TDEweb RLHL) concept only.** In the web UI you pick a
  collection (e.g. `wangyb`) and only that collection's temporary labels get layered on,
  letting you scope labels per person / per observing run. The CLI does **not** manage
  collections and normally never needs to pass one from the prompt layer.

```bash
# Global temp labels apply automatically — no flag needed (this is the CLI norm)
python classify.py WFST_J101658

# Optional / advanced: scope to one collection's bound labels (mainly a web concern)
python classify.py WFST_J101658 --collection wangyb
```

When temporary labels apply (globally by default, or scoped via `--collection`):
- a **Temporary Classes** system-prompt section is appended (lists each label's positive criterion),
- their **temporary few-shot** examples are merged into the prompt,
- the LLM is asked to output an extra `temporary_label` field (a list of matched
  `temporary_*` ids; may be empty).

The temporary layer is recorded in the result JSON in a self-describing
`temporary` block, plus the flat `temporary_label` key kept for compatibility:

| field | meaning |
|---|---|
| `temporary.collection` | collection the run was scoped to; `null` = layer not applied |
| `temporary.labels` | **snapshot** of the effective label definitions (id/name/criteria) used for this prompt; empty = layer not applied |
| `temporary.matched` | ids the model matched, validated against `labels` and de-duplicated; `[]` = layer ran but matched nothing; `null` = layer not applied |
| `temporary.unknown_matched` | (only if present) ids the model emitted that are **not** in `labels` — hallucinated or stale |
| `temporary.ignored_matched` | (only if present) model volunteered a temp field although no layer was applied — recorded but NOT honoured |
| `temporary_label` | flat compatibility key (TDEweb filters on it): same list as `matched`, or `null` when the layer was not applied |

The `labels` snapshot exists because the registry is **mutable** (criteria can be
edited, labels removed, and a label with empty `collections` applies globally), so
the collection name alone cannot reproduce why a source was tagged after the fact.
Note the base class (`classification.label`) is unchanged — temporary labels never
replace the main classification.

#### How to write a criterion that actually matches

Write each criterion as a **declarative, checkable predicate about the light curve**,
not as an instruction:

- ✅ `the light curve contains at least one r-band data point`
- ✅ `g-r color is negative at peak and the decline is faster than 15 days`
- ❌ `collect all light curves` (an instruction — nothing to check)
- ❌ `TEST， collect all light curves contains g or r band points` (mixed: the
  instruction dilutes the checkable clause and the model abstains)

Two robustness measures are built in, because both failure modes were observed in
practice: criteria are whitespace-collapsed before injection (a multi-line criterion
would break out of the bullet list and detach from its label id), and the section
ends with an explicit "judge literally; a sparse light curve or an `Others`/`Unsure`
base class is NOT a reason to abstain" instruction — without it the model reliably
returns `temporary_label: []` for sparse sources even when the criterion is trivially
satisfied.

#### Managing temporary labels (CLI)

```bash
# List all labels (or just those effective for a collection)
python temporary.py list
python temporary.py list --collection wangyb

# The CLI norm: add a GLOBAL label (no --collections ⇒ applies to every run)
python temporary.py add --id OVI --criteria "OVI emission line present" \
    --fewshot ZTF20accagnf_SN_PRF

# Collections are scoped per person / observing run in the web UI.
# Only needed if you deliberately bind a label away from global — the CLI normally never does.
python temporary.py add --id OVI --criteria "..." --collections wangyb wumx

# Edit an existing label (id is immutable; only provided fields update).
# NOTE: multiple values use space separation — do NOT quote them as one string.
python temporary.py update --id OVI --criteria "New criterion"

# Remove a label
python temporary.py remove --id OVI
```

> **Few-shot source IDs** must be the full directory name under `sources/` (the
> `source_id`), including any prefix — e.g. `WFST_10644045650985559`,
> `ZTF20accagnf_SN_PRF`, `wmx_ASASSN-14li`. Bare WFST numbers without the `WFST_`
> prefix are NOT auto-completed and would silently fail to load.

---

## Step 5: View results

```bash
# View full result (classification + confidence + each decision indicator)
python classify.py --results WFST_J101658

# Read the JSON directly
cat results/WFST_J101658.json
```

Result JSON structure:

```json
{
  "classification": {
    "label": "SN",
    "confidence": "medium",
    "score": 0.60
  },
  "reasoning": {
    "summary": "...",
    "indicators": [
      {"name": "Color evolution", "weight": 0.4, "direction": "SN"},
      {"name": "Rise time", "weight": 0.2, "direction": "SN"}
    ]
  },
  "quality": {
    "overall": "medium",
    "flags": ["Rise phase sparsely sampled"]
  },
  "temporary": {
    "collection": "wangyb",
    "labels": [
      {"id": "temporary_OVI", "name": "OVI", "criteria": "OVI emission line present"}
    ],
    "matched": ["temporary_OVI"]
  },
  "temporary_label": ["temporary_OVI"],
  "cot": false,
  "cot_reasoning": ""
}
```

> In CoT mode, the `cot_reasoning` field stores the LLM's step-by-step reasoning text (Steps 1-4).

---

## Evaluating accuracy

```bash
# Default: 30 test samples per class, 3-shot
python eval.py

# Custom parameters
python eval.py --test-size 10 --n-shot 2 --classes TDE,SN

# Four Few-Shot × CoT combinations
python eval.py --n-shot 0                   --test-size 10 --classes TDE,SN   # physics rules only
python eval.py --n-shot 2                   --test-size 10 --classes TDE,SN   # physics + exemplars
python eval.py --n-shot 0  --cot            --test-size 10 --classes TDE,SN   # physics + CoT
python eval.py --n-shot 2  --cot            --test-size 10 --classes TDE,SN   # physics + exemplars + CoT

# Detailed output (shows per-source predictions)
python eval.py --verbose
```

Output includes: confusion matrix, per-class Precision/Recall/F1, misclassified cases, and low-confidence cases.

---

## Result summary

`summary.py` reads `results/*.json` directly and does **not** call the API — zero token cost.

```bash
# Full summary (known accuracy + unknown distribution)
python summary.py

# Unknown sources only
python summary.py --unknown-only

# Known sources accuracy only
python summary.py --known-only

# List every entry in detail
python summary.py --verbose

# Low-confidence results only
python summary.py --min-conf low
```

Output has three parts:
- **Overview**: total count, class distribution, confidence distribution
- **Known Sources**: confusion matrix, Precision/Recall/F1, Unsure rate, misclassified cases
- **Unknown Sources**: TDE/SN/Unsure distribution (with bar chart), confidence stratification

Add `--plot` to automatically generate two plots:
- `{name}.png` — Known-source confusion-matrix heatmap (blue scale, academic white background)
- `{name}_unknown.png` — Unknown classification distribution bar chart (stratified by confidence)

```bash
python summary.py --plot                # produce plots
python summary.py --exemplar-set boundary --plot  # boundary-set plots
```

---

## One-shot full workflow

```bash
# Default: multimodal, default exemplar set
bash run.sh

# Switch exemplar set
bash run.sh --set boundary
bash run.sh --set text --mode text

# Only summarize existing results (no classification)
bash run.sh --summary-only

# Skip plotting
bash run.sh --skip-plot
```

Equivalent to running manually:
1. `python plot.py --all`
2. `python classify.py --all-unlabeled --mode multimodal --model qwen3.6-chat`
3. `python summary.py --plot`

---

## Managing labels

```bash
# View statistics
python promt.py --stats

# List all sources of a class
python promt.py --list TDE

# Change a label
python promt.py --relabel WFST_J101658 TDE
```

---

## Complete workflow example

```bash
# 1. Configure
vim .env    # fill in API key

# 2. Generate few-shot pool (only needs to be done once)
python promt.py --batch .../Flux/TDE/ --label TDE
python promt.py --batch .../Flux/SN/  --label SN

# 3. Generate new data
python promt.py data/my_new_source.csv --label unknown

# 4. Classify
python classify.py --all-unlabeled

# 5. View
python classify.py --results my_new_source
```

---

## MD analysis report structure

Each source's analysis report has several sections:

| Section | Content |
|---------|---------|
| §1 Source Metadata | Basic info (point count, bands, peak, etc.) |
| §2 Derived Features | Computed features (morphology, color evolution, per-phase statistics, data quality) |
| §3 Raw Light Curve | Full raw data table |
| §4 Classification Protocol | Classification instructions for the LLM |

> Note: When calling the API, §3 (the raw data table) is dropped by default to save tokens. The System Prompt uses **color evolution** and **rise morphology** (concave = TDE, convex = SN) as the primary discriminators; rise duration and total span are secondary references.
> **Cutout sources & fallback (Nov 2026)**: `cutout.py` tries **SDSS** DR16 ImgCutout first
> (0.4"/px). SDSS covers only ~1/3 of the sky and answers HTTP 404 "outside the SDSS
> footprint" elsewhere, so any failure falls back to **China-VO HiPS `CDS_P_DSS2_color`**
> (`https://hips.china-vo.org/m/CDS_P_DSS2_color`, all sky, tiled) and then to **DSS2**
> (archive.stsci.edu). The HiPS path mosaics `Norder9` tiles (512×512 HEALPix cells at
> order 18, ~0.81"/px) and needs `numpy`, `pillow` and `astropy-healpix`; without them it
> silently degrades to DSS2. Alignment was verified against SDSS on the same field
> (cross-correlation 0.80, zero pixel offset). Use `python cutout.py --selftest` to probe
> all three services, `--survey CHINAVO_DSS2` to force the HiPS path, and `--no-fallback`
> to disable the chain.

> In Prompt v3, a new §0.5 Source Morphology / Stellar-Contamination Gate runs before §1: it uses the cutout to detect foreground/field stars and excludes them (classified as `Others` with `"star_like": true` in `reasoning`).

---

## Output files

| File | Content |
|------|---------|
| `sources/{id}/analysis.md` | Full analysis report |
| `sources/{id}/lightcurve.png` | Light-curve plot (multimodal use) |
| `results/{id}.json` | Classification result (confidence + reasoning chain) |
| `eval_report.json` | Evaluation report (generated after running `eval.py`) |
| `index.json` | Label and metadata index of all sources |
| `templates/fewshot*.json` | Few-shot exemplar configuration files |
| `summary/*.json` | Summary data (Overview + Known + Unknown) |
| `summary/*.png` | Confusion-matrix heatmap + unknown-source distribution plot |
| `run.sh` | One-shot full workflow script |

---

## Notes

1. **API calls are slow**: the USTC proxy takes roughly 25-60 s per call, so classifying one source takes about 1 minute.
2. **Do not run in background**: `classify.py` must run in the foreground (background-process SSL connections have issues).
3. **Mock sources are excluded from few-shot**: `synth_flux_*` are synthetic data and have been removed from `index.json`.
4. **Multimodal mode**: needs `sources/{id}/lightcurve.png` (generated with `plot.py`). The USTC proxy's deepseek model does not support vision, so specify `--model qwen3.6-chat`.
5. **System Prompt physical discriminators**: ① color evolution (g−r) → ② rise morphology (concave/convex) → ③ decline shape → ④ data quality. TDE has concave rise (fallback-driven), SN has convex rise (shock cooling).
6. **Plot colors**: u=blue ▲, g=green ●, r=red ■.
