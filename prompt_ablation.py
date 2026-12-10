"""Frozen, label-blinded MD/PNG prompting experiment, isolated from production results.

python prompt_ablation.py prepare
python prompt_ablation.py run /absolute/run/path --limit 9 --workers 3
python prompt_ablation.py run /absolute/run/path
python prompt_ablation.py summarize /absolute/run/path
"""
import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw

import classify
import config

ROOT = Path(__file__).resolve().parent
MODES = ('md_only', 'png_only', 'md_png')
TRUE_CLASSES = ('TDE', 'SN', 'AGN')
PRED_CLASSES = ('TDE', 'SN', 'AGN', 'Others', 'Unsure')
SEED = 'ztf-modality-ablation-20261117-v1'
PROMPT_TAG = f'{config.PROMPT_VERSION}_lightcurve_ablation_v1'
HEADER_MASK_HEIGHT = 55
stop_event = threading.Event()
request_lock = threading.Lock()
next_request_time = 0.0
request_interval = 1.0


def throttle_request():
    global next_request_time
    with request_lock:
        delay = max(0.0, next_request_time - time.monotonic())
        if stop_event.wait(delay):
            return False
        next_request_time = time.monotonic() + request_interval
    return True

EXEMPLARS = [
    {'id': 'ZTF21aakfqwq', 'label': 'TDE', 'iau': 'AT2021crk',
     'raw': ROOT.parent / 'ZTF_TDE/data/TS/Flux/TDE/ZTF21aakfqwq_difference_photometry_flux.npy',
     'reference': 'https://www.wiserep.org/object/23737'},
    {'id': 'ZTF19aabyheu', 'label': 'SN', 'iau': 'SN2019kf',
     'raw': ROOT.parent / 'ZTF_TDE/data/TS/Flux/SN/ZTF19aabyheu_difference_photometry_flux.npy',
     'reference': 'https://sites.astro.caltech.edu/ztf/bts/explorer.php?endpeakmag=17.0&f=s&purity=y&quality=y&samprcf=y&sort=ztfid&subsample=sn'},
    {'id': 'ZTF18aailsee', 'label': 'AGN', 'iau': 'AT2019ju',
     'raw': ROOT / 'data/downloaded_AGN/flux/ZTF18aailsee_difference_photometry_flux.npy',
     'reference': 'https://www.wis-tns.org/index.php/object/2019ju'},
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def sanitize_md(text, neutral_id):
    """Freeze metadata/derived features only, without IDs, labels or raw tables."""
    text = re.split(r'^## Section [34]:', text, maxsplit=1, flags=re.M)[0]
    lines = []
    identity = re.compile(r'^\|\s*(?:source\s*(?:id|name)?|label|class(?:ification)?|type|name|ground.?truth|known.?class|true.?label)\s*\|', re.I)
    for line in text.splitlines():
        if line.startswith('# ') or identity.match(line):
            continue
        if re.search(r'ground.?truth|known.?class|true.?label|spectroscop|TNS', line, re.I):
            continue
        line = re.sub(r'(?:ZTF\d{2}[a-z]{7})(?:_[A-Za-z0-9_]+)?', neutral_id, line)
        line = re.sub(r'\b(?:AT|SN|TDE)\s*20\d{2}[a-z]{1,8}\b', neutral_id, line)
        lines.append(line)
    clean = '# ' + neutral_id + ' — Light Curve Analysis\n\n' + '\n'.join(lines).strip() + '\n'
    assert not re.search(r'ZTF\d{2}[a-z]{7}|_SN_PRF|^\|\s*Label\s*\|', clean, re.M)
    assert '## Section 3:' not in clean and '## Section 4:' not in clean
    return clean


def neutral_image(original, output):
    """Remove the identifier title from the existing scientific plot header."""
    with Image.open(original) as image:
        image = image.convert('RGB')
        if image.size != (1500, 750):
            raise ValueError(f'Unexpected plot dimensions: {image.size}')
        ImageDraw.Draw(image).rectangle((0, 0, image.width - 1, HEADER_MASK_HEIGHT - 1), fill='white')
        image.save(output)


def common_system_prompt():
    text = classify._make_system_prompt(cot=False, has_cutout=False)
    # All conditions omit host cutouts, so remove the gate and its output schema
    # for every condition, rather than falsely penalizing PNG-only/MD-only inputs.
    text = re.sub(r'^### 0\.5 Source Morphology.*?(?=^### 1\.)', '', text, flags=re.M | re.S)
    text = text.split('## Output Constraints — field names are FIXED')[0]
    # v3 ends with a standalone JSON schema instead of v4's output heading.
    # Replace that schema with the same compact schema used in every condition.
    text = re.sub(r'^\{"classification":.*\}\s*$', '', text, flags=re.M)
    text += '''## Input availability and experiment protocol
Only use the supplied light-curve inputs. The target has no identity or known class.
References above to analysis.md refer to feature fields only when such text is supplied.
When only a plot is provided, assess the light curve visually; do not invent exact
numerical features, host morphology, WISE measurements, Gaia offsets, or spectra.
No host cutout is supplied in this experiment. Skip unavailable indicators.
Known labels on reference examples are training examples only, not target labels.
Give a concise evidence summary, not a step-by-step reasoning transcript.

## Required JSON output
Return ONLY a JSON object. Allowed classification labels: TDE, SN, AGN, Others, Unsure.
Use no more than three indicators and five short quality flags.
'''
    preference = 'null'
    if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION:
        text += ('For Unsure, select exactly one unsure_preference from TDE, SN, AGN or Others. '
                 'Explain this tentative preference and its limitations in primary_signal. '
                 'For every other label return JSON null for unsure_preference.\n')
        preference = '"TDE|SN|AGN|Others"'
    text += ('{"classification":{"label":"TDE|SN|AGN|Others|Unsure","confidence":"high|medium|low",'
             '"score":0.0,"unsure_preference":' + preference + '},"reasoning":{"primary_signal":"brief '
             'evidence summary","indicators":[{"name":"...","value":"...","direction":"TDE|SN|AGN|Others"}]},'
             '"quality":{"flags":[]}}\n')
    assert '### 0.5 Source Morphology' not in text and '### 5. Host Galaxy' not in text
    return text


def input_record(run, directory, neutral_id, original_md=None, original_png=None):
    folder = run / directory
    return {'neutral_id': neutral_id,
            'md': str((folder / 'analysis.md').relative_to(run)),
            'png': str((folder / 'lightcurve.png').relative_to(run)),
            'md_sha256': file_hash(folder / 'analysis.md'), 'png_sha256': file_hash(folder / 'lightcurve.png'),
            'original_md_sha256': file_hash(original_md) if original_md else None,
            'original_png_sha256': file_hash(original_png) if original_png else None}


def prepare(args):
    import numpy as np
    import ztf_adapter as adapter
    dataset = ROOT / 'data/ZTF'
    audit_path = ROOT / 'verification/ZTF_2026-11-17/audit_after_sn_replacement.json'
    audit = read_json(audit_path)
    model = args.model or config.MODEL
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run = Path(args.output).resolve() if args.output else ROOT / 'experiments/prompt_ablation' / f'{stamp}_{model}_{PROMPT_TAG}'
    if run.exists():
        raise FileExistsError(run)
    run.mkdir(parents=True)
    records = audit['sources']
    assert len(records) == 1065
    assert Counter(e['folder_class'] for e in records) == {'SN': 987, 'TDE': 39, 'AGN': 39}
    assert not any(e['status'] in ('unverified', 'physical_class_review') for e in records)
    active = {e['ztf_id'] for e in records}
    assert all(e['id'] not in active for e in EXEMPLARS)
    (run / 'inputs').mkdir()
    (run / 'inputs/system.txt').write_text(common_system_prompt())
    shutil.copy2(ROOT / f'prompts/system_{config.PROMPT_VERSION}.txt', run / 'inputs/system_original.txt')
    shutil.copy2(audit_path, run / 'dataset_audit.json')
    shutil.copy2(Path(__file__), run / 'runner_snapshot.py')
    examples = []
    for i, ex in enumerate(EXEMPLARS, 1):
        eid = f'E{i:02d}'
        folder = run / 'inputs/examples' / eid
        folder.mkdir(parents=True)
        raw = np.load(ex['raw'], allow_pickle=False)
        valid = raw[np.isfinite(raw).all(axis=1) & (raw[:, 3] > 0) & np.isin(raw[:, 1], [1, 2])]
        valid = valid[np.argsort(valid[:, 0])]
        baseline = adapter.detect_baseline(valid)
        arr, trim = adapter.trim_to_burst(valid, baseline)
        features = adapter.compute_features(arr)
        # Generate under neutral names so neither representation contains identity.
        adapter.generate_analysis_md(arr, features, baseline, eid, folder, trim, label='unknown', suffix='')
        adapter.generate_lightcurve_plot(arr, baseline, eid, folder, trim)
        (folder / 'analysis.md').write_text(sanitize_md((folder / 'analysis.md').read_text(), eid))
        neutral_image(folder / 'lightcurve.png', folder / 'lightcurve.png')
        np.save(folder / 'analysis_flux.npy', arr, allow_pickle=False)
        example = input_record(run, folder.relative_to(run), eid)
        example.update(source_id=ex['id'], label=ex['label'], iau_name=ex['iau'], reference_url=ex['reference'],
                       raw_origin=str(ex['raw']), raw_sha256=file_hash(ex['raw']),
                       excluded_nonpositive_uncertainty_rows=int(len(raw) - len(valid)), adapter_trim=trim)
        examples.append(example)
    targets, ground_truth = [], {}
    ordered = sorted(records, key=lambda e: digest((SEED + e['source_id']).encode()))
    for i, e in enumerate(ordered, 1):
        cid = f'C{i:04d}'
        original = dataset / e['folder_class'] / 'data' / e['source_id']
        folder = run / 'inputs/targets' / cid
        folder.mkdir(parents=True)
        md, png = original / 'analysis.md', original / 'lightcurve.png'
        (folder / 'analysis.md').write_text(sanitize_md(md.read_text(), cid))
        neutral_image(png, folder / 'lightcurve.png')
        rec = input_record(run, folder.relative_to(run), cid, md, png)
        rec.update(source_id=e['source_id'], original_directory=str(original),
                   external_name=e['external_name'], verification_status=e['status'])
        targets.append(rec)
        ground_truth[cid] = e['folder_class']
    (run / 'summary').mkdir()
    for mode in MODES:
        (run / mode).mkdir()
    versions = {}
    for package in ['openai', 'httpx', 'numpy', 'Pillow', 'matplotlib']:
        versions[package] = importlib.metadata.version(package)
    manifest = {'run_id': run.name, 'created_utc': now(), 'state': 'prepared', 'model': model,
                'api_base_url': config.API_BASE_URL, 'temperature': 0.0, 'max_tokens': args.max_tokens,
                'server_cot': False, 'prompt_cot': False, 'temporary_labels': False,
                'modes': list(MODES), 'classes': list(PRED_CLASSES), 'true_classes': list(TRUE_CLASSES),
                'dataset_size': len(targets), 'planned_requests': len(targets) * len(MODES),
                'class_counts': dict(Counter(ground_truth.values())), 'dataset_audit_sha256': file_hash(audit_path),
                'prompt_tag': PROMPT_TAG, 'system_prompt_sha256': file_hash(run / 'inputs/system.txt'),
                'runner_sha256': file_hash(run / 'runner_snapshot.py'), 'seed': SEED,
                'example_policy': 'One externally supported, non-test ZTF example per true class; no Others/Unsure exemplars. Same three identities and order in every condition.',
                'input_policy': {'md_only': 'Sanitized metadata and derived features; no raw table, images, target class, catalog identity, scale-note injection, or per-source classification protocol.',
                                 'png_only': 'Lightcurve PNG only, plus common instructions and labeled image reference examples; no numerical text features or host cutouts.',
                                 'md_png': 'Exactly the same sanitized Markdown and PNG assets used in the two unimodal conditions; no host cutouts.',
                                 'png_title_redaction': f'White mask on top {HEADER_MASK_HEIGHT} pixels of the existing 1500x750 PNG to remove object title; identical treatment in every image-containing condition.'},
                'prompt_changes_from_production': ['Remove host/cutout morphology gate and morphology output schema identically for all modes.',
                                                   'Use a fixed compact JSON response schema and identical 3000-token maximum completion budget.',
                                                   'No Markdown-derived scale note in any condition.',
                                                   'Use frozen externally supported ZTF exemplars instead of conflicting production WFST labels.'],
                'execution_order': 'Targets sorted by seeded hash; source is the paired unit; modality order cyclically rotated across targets.',
                'replication': 'One independent API request per source and modality; this run does not estimate API stochastic-repeat variability.',
                'metrics_policy': 'Macro-F1 and balanced accuracy over TDE/SN/AGN; Others, Unsure, and API errors count as incorrect for labeled targets. Confusion matrices retain these columns. No true Others test sources, so Others-class recall is not estimated.',
                'image_transport': 'Frozen local PNG assets, expanded losslessly to base64 at request time. Saved request specs contain asset paths/hashes; result records include canonical expanded request-body SHA-256.',
                'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions},
                'few_shot': examples, 'targets': targets}
    if config.PROMPT_VERSION == config.DUAL_TABLE_VERSION:
        manifest['require_unsure_preference'] = True
    write_json(run / 'ground_truth.json', ground_truth)
    write_json(run / 'manifest.json', manifest)
    validate_frozen_inputs(run, manifest)
    write_json(run / 'status.json', {'state': 'prepared', 'updated_utc': now(), 'expected': 3195, 'completed': 0, 'succeeded': 0, 'failed': 0})
    print(str(run), flush=True)


def validate_frozen_inputs(run, manifest):
    assert file_hash(run / 'inputs/system.txt') == manifest['system_prompt_sha256']
    ids = [t['neutral_id'] for t in manifest['targets']]
    assert len(ids) == len(set(ids)) == manifest['dataset_size']
    examples = manifest['few_shot']
    assert {e['source_id'] for e in examples}.isdisjoint({t['source_id'][:12] for t in manifest['targets']})
    for rec in manifest['targets'] + examples:
        for key in ['md', 'png']:
            assert file_hash(run / rec[key]) == rec[key + '_sha256'], rec[key]
        text = (run / rec['md']).read_text()
        assert rec['source_id'] not in text and '_SN_PRF' not in text
        assert not re.search(r'^\|\s*Label\s*\||ZTF\d{2}[a-z]{7}', text, re.M)


def build_request_spec(run, manifest, target, mode):
    if mode not in MODES:
        raise ValueError(mode)
    content = []
    for ex in manifest['few_shot']:
        content.append({'type': 'text', 'text': f'Reference example {ex["neutral_id"]}. Known class: {ex["label"]}.'})
        if mode != 'png_only':
            content.append({'type': 'text', 'text': (run / ex['md']).read_text()})
        if mode != 'md_only':
            content.append({'type': 'image_file', 'path': ex['png'], 'sha256': ex['png_sha256']})
    content.append({'type': 'text', 'text': f'Target {target["neutral_id"]}: classify this source using only the following inputs.'})
    if mode != 'png_only':
        content.append({'type': 'text', 'text': (run / target['md']).read_text()})
    if mode != 'md_only':
        content.append({'type': 'image_file', 'path': target['png'], 'sha256': target['png_sha256']})
    return {'model': manifest['model'], 'temperature': manifest['temperature'], 'max_tokens': manifest['max_tokens'],
            'extra_body': {'chat_template_kwargs': {'enable_thinking': False}},
            'messages': [{'role': 'system', 'content': (run / 'inputs/system.txt').read_text()},
                         {'role': 'user', 'content': content}]}


def expand_request(run, spec):
    request = json.loads(json.dumps(spec))
    for message in request['messages']:
        if not isinstance(message['content'], list):
            continue
        items = []
        for item in message['content']:
            if item['type'] == 'image_file':
                data = (run / item['path']).read_bytes()
                assert digest(data) == item['sha256']
                items.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode(), 'detail': 'high'}})
            else:
                items.append(item)
        message['content'] = items
    return request


def canonical_hash(value):
    return digest(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode())


def redact_error(error):
    message = str(error)
    for key in config.API_KEYS:
        if key:
            message = message.replace(key, '[REDACTED]')
    message = re.sub(r'(api_key:\s*)[A-Za-z0-9_-]+', r'\1[REDACTED]', message)
    return message[:3000]


def execute_one(run, manifest, target, mode, max_attempts=3):
    cid = target['neutral_id']
    out = run / mode / (cid + '.json')
    spec = build_request_spec(run, manifest, target, mode)
    write_json(run / 'requests' / mode / (cid + '.json'), spec)
    request = expand_request(run, spec)
    request_hash = canonical_hash(request)
    errors, attempts = [], []
    started = time.monotonic()
    prior_attempts = list((run / 'attempts' / mode / cid).glob('*.json')) if (run / 'attempts' / mode / cid).exists() else []
    for number in range(1, max_attempts + 1):
        if stop_event.is_set():
            return None
        attempt = {'started_utc': now(), 'attempt': len(prior_attempts) + number}
        try:
            with classify.API_SLOTS.acquire():
                if not throttle_request():
                    return None
                with classify._get_client().with_options(timeout=90.0, max_retries=0) as client:
                    response = client.chat.completions.create(**request)
            message = response.choices[0].message
            raw = message.content or getattr(message, 'reasoning_content', None) or ''
            parsed = classify.parse_response(raw)
            c = parsed.get('classification') or {}
            valid = c.get('label') in PRED_CLASSES
            usage = response.usage.model_dump() if response.usage else {}
            attempt.update(raw_response=raw, parsed=parsed, usage=usage, provider_model=response.model,
                           response_id=response.id, finish_reason=response.choices[0].finish_reason,
                           content_field='content' if message.content else 'reasoning_content', valid_label=valid)
            if not valid:
                raise ValueError('Response lacks a valid classification label; full raw response is saved in this attempt.')
            if manifest.get('require_unsure_preference') and c['label'] == 'Unsure':
                lean = c.get('unsure_preference')
                if lean == 'Unsure' or lean not in manifest['classes']:
                    raise ValueError('Unsure requires a preference for one of the definitive classes.')
            attempt['status'] = 'success'
        except Exception as error:
            attempt.update(status='error', error_type=type(error).__name__, error=redact_error(error))
            errors.append({'attempt': attempt['attempt'], 'type': attempt['error_type'], 'message': attempt['error']})
        attempt['finished_utc'] = now()
        path = run / 'attempts' / mode / cid / f'{attempt["attempt"]:03d}.json'
        write_json(path, attempt)
        attempts.append(str(path.relative_to(run)))
        if attempt['status'] == 'success':
            result = {'case_id': cid, 'source_id': target['source_id'], 'mode': mode, 'status': 'success',
                      'timestamp': now(), 'requested_model': manifest['model'], 'provider_model': attempt['provider_model'],
                      'response_id': attempt['response_id'], 'finish_reason': attempt['finish_reason'],
                      'classification': parsed['classification'], 'reasoning': parsed.get('reasoning', {}),
                      'quality': parsed.get('quality', {}), 'usage': usage, 'raw_response': raw,
                      'request_sha256': request_hash, 'attempt_files': attempts, 'earlier_errors': errors,
                      'elapsed_seconds': round(time.monotonic() - started, 3)}
            write_json(out, result)
            return result
        if number < max_attempts:
            stop_event.wait(min(2 ** (number + 1), 16))
    result = {'case_id': cid, 'source_id': target['source_id'], 'mode': mode, 'status': 'error',
              'timestamp': now(), 'requested_model': manifest['model'], 'request_sha256': request_hash,
              'attempt_files': attempts, 'errors': errors, 'elapsed_seconds': round(time.monotonic() - started, 3)}
    write_json(out, result)
    return result


def read_results(run, manifest):
    return {(mode, target['neutral_id']): read_json(path)
            for mode in manifest.get('active_modes', MODES) for target in manifest['targets']
            if (path := run / mode / (target['neutral_id'] + '.json')).exists()}


def run_experiment(args):
    global request_interval
    request_interval = args.request_interval
    run = Path(args.run_dir).resolve()
    manifest = read_json(run / 'manifest.json')
    if config.API_BASE_URL != manifest['api_base_url']:
        raise RuntimeError('API endpoint differs from frozen manifest.')
    validate_frozen_inputs(run, manifest)
    results = read_results(run, manifest)
    active_modes = tuple(manifest.get('active_modes', MODES))
    jobs = []
    for i, target in enumerate(manifest['targets']):
        offset = i % len(active_modes)
        order = active_modes[offset:] + active_modes[:offset]
        for mode in order:
            previous = results.get((mode, target['neutral_id']))
            if previous and (previous['status'] == 'success' or not args.retry_errors):
                continue
            jobs.append((target, mode))
    if args.limit:
        # Smoke test: first matched source from each true class, all modes.
        truth = read_json(run / 'ground_truth.json')
        smoke_ids = {next(t['neutral_id'] for t in manifest['targets'] if truth[t['neutral_id']] == cls) for cls in TRUE_CLASSES}
        jobs = [j for j in jobs if j[0]['neutral_id'] in smoke_ids][:args.limit]
    started, completed_this_session = time.monotonic(), 0
    def status(state):
        counts = Counter(r['status'] for r in results.values())
        per_mode = {m: dict(Counter(r['status'] for (mode, _), r in results.items() if mode == m)) for m in active_modes}
        done = len(results)
        elapsed = time.monotonic() - started
        speed = completed_this_session / elapsed if elapsed else 0
        write_json(run / 'status.json', {'state': state, 'updated_utc': now(), 'expected': manifest['planned_requests'],
                                        'completed': done, 'succeeded': counts['success'], 'failed': counts['error'],
                                        'per_mode': per_mode, 'session_completed': completed_this_session,
                                        'session_elapsed_seconds': round(elapsed, 2),
                                        'requests_per_minute': round(speed * 60, 2),
                                        'estimated_remaining_minutes': round((manifest['planned_requests'] - done) / speed / 60, 2) if speed else None,
                                        'workers': args.workers})
    print(f'Run {manifest["run_id"]}: {len(jobs)} requests queued; {len(results)} already saved; workers={args.workers}', flush=True)
    manifest['state'] = 'running'
    manifest.setdefault('execution_sessions', []).append({'started_utc': now(), 'workers': args.workers, 'limit': args.limit,
                                                         'runner_sha256': file_hash(Path(__file__)), 'api_key_pool_size': len(config.API_KEYS),
                                                         'minimum_request_interval_seconds': request_interval})
    write_json(run / 'manifest.json', manifest)
    status('running')
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(execute_one, run, manifest, target, mode): (target, mode) for target, mode in jobs}
            for future in as_completed(futures):
                target, mode = futures[future]
                result = future.result()
                if result is None:
                    continue
                results[(mode, target['neutral_id'])] = result
                completed_this_session += 1
                status('running')
                if result['status'] == 'error' or completed_this_session % 10 == 0 or completed_this_session == len(jobs):
                    counts = Counter(r['status'] for r in results.values())
                    print(f'{len(results)}/{manifest["planned_requests"]} saved; success={counts["success"]} errors={counts["error"]}; last={target["neutral_id"]}/{mode}/{result["status"]}', flush=True)
                if result['status'] == 'error' and completed_this_session <= 9:
                    print(json.dumps(result.get('errors', [])[-1:], ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        stop_event.set()
        status('interrupted')
        raise
    complete = len(results) == manifest['planned_requests']
    failures = sum(r['status'] == 'error' for r in results.values())
    final_state = 'complete' if complete and not failures else 'complete_with_errors' if complete else 'partial'
    manifest['state'] = final_state
    manifest['execution_sessions'][-1]['finished_utc'] = now()
    write_json(run / 'manifest.json', manifest)
    status(final_state)
    summarize(run)


def metrics(truth, predictions):
    counts = {c: {} for c in TRUE_CLASSES}
    confusion = {c: {p: 0 for p in PRED_CLASSES + ('ERROR',)} for c in TRUE_CLASSES}
    for cid, label in truth.items():
        confusion[label][predictions.get(cid, 'ERROR')] += 1
    for cls in TRUE_CLASSES:
        tp = confusion[cls][cls]
        support = sum(confusion[cls].values())
        predicted = sum(confusion[c][cls] for c in TRUE_CLASSES)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        counts[cls] = {'support': support, 'precision': precision, 'recall': recall,
                       'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    correct = sum(confusion[c][c] for c in TRUE_CLASSES)
    return {'n': len(truth), 'accuracy': correct / len(truth) if truth else None,
            'balanced_accuracy': sum(v['recall'] for v in counts.values()) / 3 if truth else None,
            'macro_f1': sum(v['f1'] for v in counts.values()) / 3 if truth else None,
            'per_class': counts, 'confusion_matrix': confusion}


def summarize(run):
    manifest, truth = read_json(run / 'manifest.json'), read_json(run / 'ground_truth.json')
    results = read_results(run, manifest)
    summary = {'run_id': manifest['run_id'], 'model': manifest['model'], 'updated_utc': now(),
               'expected_per_mode': len(truth), 'state': manifest['state'], 'modes': {}, 'paired_comparisons': {}}
    prediction_rows = []
    all_predictions = {}
    for mode in manifest.get('active_modes', MODES):
        completed = {cid: r for (m, cid), r in results.items() if m == mode}
        predictions = {cid: (r['classification']['label'] if r['status'] == 'success' else 'ERROR') for cid, r in completed.items()}
        all_predictions[mode] = predictions
        measured_truth = {cid: truth[cid] for cid in completed}
        stats = metrics(measured_truth, predictions)
        stats.update(completed=len(completed), missing=len(truth) - len(completed),
                     api_or_parse_errors=sum(r['status'] == 'error' for r in completed.values()),
                     usage_totals={k: sum((r.get('usage') or {}).get(k, 0) or 0 for r in completed.values()) for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']})
        summary['modes'][mode] = stats
        for cid, r in completed.items():
            prediction_rows.append({'case_id': cid, 'source_id': r['source_id'], 'true_label': truth[cid], 'mode': mode,
                                    'prediction': predictions[cid], 'status': r['status'],
                                    'score': (r.get('classification') or {}).get('score'),
                                    'confidence': (r.get('classification') or {}).get('confidence'),
                                    'tokens': (r.get('usage') or {}).get('total_tokens')})
    for first, second in [('md_only', 'png_only'), ('md_only', 'md_png'), ('png_only', 'md_png')]:
        if first not in all_predictions or second not in all_predictions:
            continue
        shared = set(all_predictions[first]) & set(all_predictions[second])
        first_only = sum(all_predictions[first][c] == truth[c] and all_predictions[second][c] != truth[c] for c in shared)
        second_only = sum(all_predictions[first][c] != truth[c] and all_predictions[second][c] == truth[c] for c in shared)
        summary['paired_comparisons'][first + '_vs_' + second] = {'n_matched_sources': len(shared), 'first_only_correct': first_only, 'second_only_correct': second_only,
                                                                   'both_correct': sum(all_predictions[first][c] == all_predictions[second][c] == truth[c] for c in shared),
                                                                   'both_incorrect': len(shared) - first_only - second_only - sum(all_predictions[first][c] == all_predictions[second][c] == truth[c] for c in shared)}
    write_json(run / 'summary/metrics.json', summary)
    with (run / 'summary/predictions.csv').open('w', newline='') as handle:
        fields = ['case_id', 'source_id', 'true_label', 'mode', 'prediction', 'status', 'score', 'confidence', 'tokens']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(prediction_rows, key=lambda r: (r['case_id'], r['mode'])))
    lines = ['Prompt modality ablation', f'Run: {manifest["run_id"]}', f'State: {manifest["state"]}',
             f'Model: {manifest["model"]}; temperature 0; prompt {manifest["prompt_tag"]}.',
             'Ground truth: TDE 39, SN 987, AGN 39. One fixed non-test reference example per class.',
             'All modes use the same target identities, example identities and common system prompt.',
             'PNG-only includes no Markdown feature text or host cutout. MD-only includes no images.',
             'Target labels, identities, raw tables, per-target classification protocols and image identifier titles are excluded.', '',
             'Mode | Completed | Errors | Accuracy | Balanced accuracy | Macro-F1']
    for mode, s in summary['modes'].items():
        formatted = ['NA' if s[k] is None else f'{s[k]:.6f}' for k in ['accuracy', 'balanced_accuracy', 'macro_f1']]
        lines.append(f'{mode} | {s["completed"]}/{len(truth)} | {s["api_or_parse_errors"]} | ' + ' | '.join(formatted))
    if not results:
        lines.insert(0, 'NOT RUN: no API classifications or measured performance results exist yet.')
    lines += ['', 'Metrics use saved responses only when a run is partial. Do not interpret partial, unequal-source comparisons as final results.',
              'Macro metrics average the three true classes. Others/Unsure/error predictions count as incorrect, not exclusions.',
              'This single request per source/mode does not estimate repeat-to-repeat API variability.',
              'MD inputs contain computed features and rule-based hints; this is a representation ablation, not a comparison of identical raw information.',
              'Seven AGN labels have secondary-catalog-only support; inspect dataset_audit.json for provenance.',
              'Exact response text, attempt history and lossless request specifications are archived per case. API credentials are never archived.']
    (run / 'summary/report.txt').write_text('\n'.join(lines) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--output')
    p.add_argument('--model')
    p.add_argument('--max-tokens', type=int, default=3000)
    p = sub.add_parser('run')
    p.add_argument('run_dir')
    p.add_argument('--workers', type=int, default=config.LLM_CONCURRENCY)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--retry-errors', action='store_true')
    p.add_argument('--request-interval', type=float, default=1.0)
    p = sub.add_parser('summarize')
    p.add_argument('run_dir')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'run':
        run_experiment(args)
    else:
        summarize(Path(args.run_dir).resolve())


if __name__ == '__main__':
    main()
