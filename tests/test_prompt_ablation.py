import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prompt_ablation as ablation


class AblationIsolationTests(unittest.TestCase):
    def test_cancelled_mode_is_excluded_from_loaded_results(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for mode in ablation.MODES:
                (run / mode).mkdir()
                (run / mode / 'C0001.json').write_text(json.dumps({'mode': mode, 'status': 'success'}))
            manifest = {'active_modes': ['md_only', 'png_only'], 'targets': [{'neutral_id': 'C0001'}]}
            results = ablation.read_results(run, manifest)
            self.assertEqual(set(results), {('md_only', 'C0001'), ('png_only', 'C0001')})

    def test_target_label_identity_and_raw_protocol_are_removed(self):
        md = '''# ZTF20abcdefg_SN_PRF — Analysis
## Section 1: Source Metadata
| Source ID | ZTF20abcdefg_SN_PRF |
| Label | SN |
| Total points | 40 |
## Section 2: Derived Features
| g-r | 0.2 |
## Section 3: Raw Light Curve
SECRET_RAW_TABLE
## Section 4: Classification Protocol
SECRET_PROTOCOL
'''
        cleaned = ablation.sanitize_md(md, 'C0001')
        self.assertIn('Total points | 40', cleaned)
        self.assertIn('g-r | 0.2', cleaned)
        for forbidden in ['ZTF20abcdefg', '_SN_PRF', '| Label |', 'SECRET_RAW_TABLE', 'SECRET_PROTOCOL']:
            self.assertNotIn(forbidden, cleaned)

    def test_modes_hold_examples_constant_without_cross_modal_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'inputs').mkdir()
            (run / 'inputs/system.txt').write_text('COMMON SYSTEM')
            examples = []
            for i, label in enumerate(ablation.TRUE_CLASSES, 1):
                (run / f'e{i}.md').write_text(f'FEATURE_TEXT_{i}')
                examples.append({'neutral_id': f'E{i:02d}', 'label': label, 'md': f'e{i}.md', 'png': f'e{i}.png', 'png_sha256': str(i)})
            (run / 'target.md').write_text('TARGET_FEATURE_TEXT')
            target = {'neutral_id': 'C0001', 'md': 'target.md', 'png': 'target.png', 'png_sha256': 'target_hash'}
            manifest = {'model': 'test-vision-model', 'temperature': 0, 'max_tokens': 3000, 'few_shot': examples}
            specs = {mode: ablation.build_request_spec(run, manifest, target, mode) for mode in ablation.MODES}
            for spec in specs.values():
                self.assertEqual(spec['messages'][0]['content'], 'COMMON SYSTEM')
            md = specs['md_only']['messages'][1]['content']
            png = specs['png_only']['messages'][1]['content']
            both = specs['md_png']['messages'][1]['content']
            self.assertEqual(sum(i['type'] == 'image_file' for i in md), 0)
            self.assertEqual(sum(i['type'] == 'image_file' for i in png), 4)
            self.assertEqual(sum(i['type'] == 'image_file' for i in both), 4)
            self.assertNotIn('FEATURE_TEXT', json.dumps(png))
            self.assertIn('TARGET_FEATURE_TEXT', json.dumps(md))
            self.assertEqual([i for i in md if i['type'] == 'text'], [i for i in both if i['type'] == 'text'])
            self.assertEqual([i for i in png if i['type'] == 'image_file'], [i for i in both if i['type'] == 'image_file'])

    def test_abstentions_and_api_errors_are_not_silently_excluded(self):
        truth = {'a': 'TDE', 'b': 'SN', 'c': 'AGN'}
        scores = ablation.metrics(truth, {'a': 'TDE', 'b': 'Unsure', 'c': 'ERROR'})
        self.assertEqual(scores['n'], 3)
        self.assertEqual(scores['accuracy'], 1 / 3)
        self.assertEqual(scores['balanced_accuracy'], 1 / 3)
        self.assertEqual(scores['confusion_matrix']['SN']['Unsure'], 1)
        self.assertEqual(scores['confusion_matrix']['AGN']['ERROR'], 1)

    def test_cutout_gate_is_removed_from_common_prompt(self):
        prompt = ablation.common_system_prompt()
        self.assertNotIn('### 0.5 Source Morphology', prompt)
        self.assertNotIn('### 5. Host Galaxy', prompt)
        self.assertIn('## Required JSON output', prompt)

    def test_compact_schema_reflects_active_prompt_version(self):
        for version in ('v4', 'v5'):
            with self.subTest(version=version), patch.object(ablation.config, 'PROMPT_VERSION', version):
                prompt = ablation.common_system_prompt()
                tail = prompt.split('## Required JSON output')[-1]
                schema = json.loads(tail.splitlines()[-1])
                if version == 'v5':
                    self.assertIn('select exactly one unsure_preference', tail)
                    self.assertEqual(schema['classification']['unsure_preference'], 'TDE|SN|AGN|Others')
                else:
                    self.assertIsNone(schema['classification']['unsure_preference'])

    def test_pref_requirement_is_frozen_per_run_and_failed_attempts_keep_the_response(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ablation, 'throttle_request', return_value=True):
            run = Path(directory)
            (run / 'inputs').mkdir()
            (run / 'inputs/system.txt').write_text('FROZEN')
            (run / 'target.md').write_text('BLINDED')
            target = {'neutral_id': 'C0001', 'source_id': 'candidate', 'md': 'target.md'}
            manifest = {'model': 'mock', 'temperature': 0, 'max_tokens': 3000,
                        'classes': list(ablation.PRED_CLASSES), 'few_shot': []}
            for required, preference, expected in [(False, None, 'success'), (True, None, 'error'),
                                                   (True, 'Unsure', 'error'), (True, 'temporary_x', 'error'),
                                                   (True, 'Others', 'success')]:
                with self.subTest(required=required, preference=preference):
                    frozen = {**manifest, 'require_unsure_preference': True} if required else manifest
                    raw = json.dumps({'classification': {'label': 'Unsure', 'unsure_preference': preference}})
                    response = SimpleNamespace(usage=None, model='mock', id='test', choices=[
                        SimpleNamespace(message=SimpleNamespace(content=raw), finish_reason='stop')])
                    with patch.object(ablation.classify, '_get_client') as client:
                        mock_client = client.return_value.with_options.return_value.__enter__.return_value
                        mock_client.chat.completions.create.return_value = response
                        result = ablation.execute_one(run, frozen, target, 'md_only', max_attempts=1)
                    self.assertEqual(result['status'], expected)
                    attempt = ablation.read_json(run / result['attempt_files'][0])
                    self.assertEqual(attempt['raw_response'], raw)

    def test_no_responses_are_not_reported_as_zero_performance(self):
        scores = ablation.metrics({}, {})
        for key in ['accuracy', 'balanced_accuracy', 'macro_f1']:
            self.assertIsNone(scores[key])

    def test_image_title_is_fully_masked_without_erasing_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            source, dest = Path(directory) / 'source.png', Path(directory) / 'frozen.png'
            image = Image.new('RGB', (1500, 750), 'white')
            draw = ImageDraw.Draw(image)
            draw.rectangle((500, 15, 1000, 54), fill='black')
            draw.line((100, 55, 1450, 55), fill='black')
            image.save(source)
            ablation.neutral_image(source, dest)
            with Image.open(dest) as result:
                self.assertEqual(result.crop((0, 0, 1500, 55)).getextrema(), ((255, 255),) * 3)
                self.assertEqual(result.getpixel((750, 55)), (0, 0, 0))


if __name__ == '__main__':
    unittest.main()
