import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import classify
import config


REPORT = """### 2.2 Color Evolution
| Phase | g-r | Trend |
|---|---|---|
| Early | 0.3 | Red |

### 2.3 Per-Phase Summary

| Cutoff | N pts | Bands (g/r) | Phase | g-r (mag) | Trend |
|---|---|---|---|---|---|
| 30% | 53 | 32/21 | +0.294 | +0.02 +/- 0.06 | fall |

### 2.4 Data Quality Flags

| Feature | Confidence | Reason |
|---|---|---|
| Rise phase | HIGH | 20 pts in 10% window |
| Decline | HIGH | 97 post-peak pts |
| Color coverage | HIGH | 53 pairs |
| Decline | LOW | Observations span a seasonal gap |
"""


class MorphologyInputTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(config, "SOURCES_DIR", root))
        self.enterContext(patch.object(config, "RESULTS_DIR", root))
        self.enterContext(patch.object(config, "PROMPT_VERSION", "v5"))
        self.source = root / "candidate"
        self.source.mkdir()
        (self.source / "analysis.md").write_text(REPORT)

    def test_error_blind_phase_columns_removed_for_target_and_examples(self):
        for target in (True, False):
            text = classify.read_md("candidate", target_tables=target)
            self.assertIn("| 30% | 53 | 32/21 | +0.02 +/- 0.06 |", text)
            self.assertIn("| Early | 0.3 | Red |", text)
            self.assertIn("| Color coverage | HIGH | 53 pairs |", text)
            self.assertIn("| Decline | LOW | Observations span a seasonal gap |", text)
            self.assertNotIn("+0.294", text)
            self.assertNotIn("20 pts in 10% window", text)
            self.assertNotIn("97 post-peak pts", text)
        with patch.object(config, "PROMPT_VERSION", "v4"):
            self.assertEqual(classify.read_md("candidate"), REPORT)
        (self.source / "analysis.md").write_text(REPORT.replace("| fall |", "| Blue |"))
        self.assertIn("| 30% | 53 | 32/21 | +0.02 +/- 0.06 | Blue |", classify.read_md("candidate"))
        # Some archived reports have fewer separator cells than measurement columns.
        (self.source / "analysis.md").write_text(
            REPORT.replace("g-r (mag) | Trend", "g-r (mag) | u-r (mag) | Trend")
                  .replace("0.06 | fall", "0.06 | 0.4 +/- 0.1 | fall")
        )
        self.assertIn("| 30% | 53 | 32/21 | +0.02 +/- 0.06 | 0.4 +/- 0.1 |", classify.read_md("candidate"))

    def test_cross_check_only_with_attached_target_light_curve(self):
        marker = "Cross-check the target lightcurve.png against Table B"
        (self.source / "cutout.png").write_bytes(b"cutout")
        example = self.source.parent / "example"
        example.mkdir()
        (example / "analysis.md").write_text(REPORT)
        (example / "lightcurve.png").write_bytes(b"example curve")
        few = [("example", "AGN")]
        user = classify.build_prompt("candidate", few, mode="multimodal")[1]["content"]
        self.assertTrue(any(block["type"] == "image_url" for block in user))
        self.assertNotIn(marker, user[-1]["text"])
        (self.source / "lightcurve.png").write_bytes(b"target curve")
        user = classify.build_prompt("candidate", few, mode="multimodal")[1]["content"]
        self.assertIn(marker, user[-1]["text"])
        user = classify.build_prompt("candidate", few, mode="text")[1]["content"]
        self.assertNotIn(marker, user)

    def test_agn_attribution_and_measured_recurrence_are_separate_questions(self):
        metadata = ("## Section 1: Source Metadata\n\n"
                    "| WISE W1/W2/W1-W2 | 15.899 / 15.848 / 0.051 |\n\n")
        (self.source / "analysis.md").write_text(metadata + REPORT)
        (self.source / "lightcurve.png").write_bytes(b"target curve")
        for mode in ("text", "multimodal"):
            for cot in (False, True):
                with self.subTest(mode=mode, cot=cot):
                    system, user = classify.build_prompt("candidate", [], mode=mode, cot=cot)
                    report = user["content"] if mode == "text" else user["content"][-1]["text"]
                    self.assertIn("AGN attribution does not require repeated brightenings", system["content"])
                    if cot:
                        self.assertIn("AGN does not require recurrent brightenings", system["content"])
                        self.assertIn("Only when claiming distinct episodes", system["content"])
                    self.assertIn("across the full optical history", report)
                    self.assertNotIn("For an AGN variability indicator, distinguish local reversals", report)
                    self.assertIn("Before describing recurrent brightenings for ANY class", report)
                    self.assertIn("0.051 mag excludes AGN", report)

    def test_absolute_quiet_threshold_does_not_enter_v5(self):
        for criterion in ("Quiet = |flux| < max(0.1 × peak_flux_band, 30.0 μJy).",
                          "Threshold: |flux| < 30.0 μJy = quiet."):
            report = ("### 2.5 Baseline Detection\n\n> " + criterion + "\n\n"
                      "| Pre-peak | YES |\n\n### 2.6 Other measurements\nIndependent measurements.")
            (self.source / "analysis.md").write_text(report)
            for target in (False, True):
                text = classify.read_md("candidate", target_tables=target)
                self.assertNotIn("Pre-peak | YES", text)
                self.assertIn("Independent measurements.", text)
            with patch.object(config, "PROMPT_VERSION", "v4"):
                self.assertEqual(classify.read_md("candidate"), report)

    def test_zero_weights_omitted_only_from_v5_structured_indicators(self):
        zero = [{"name": "generic shape", "weight": 0.0}, {"name": "baseline", "weight": "0.00"}]
        keep = [{"name": "supported morphology", "weight": 0.2}, {"name": "missing weight"}]
        parsed = {"classification": {"label": "Unsure", "unsure_preference": "SN"},
                  "reasoning": {"indicators": zero + keep}}
        raw = json.dumps(parsed)
        for version, expected in (("v5", keep), ("v4", zero + keep)):
            with patch.object(config, "PROMPT_VERSION", version):
                result = classify.save_result("candidate", parsed, raw, None, "text", "offline", [])
                self.assertEqual(result["reasoning"]["indicators"], expected)
                self.assertEqual(result["_raw_response"], raw)
                self.assertEqual(parsed["reasoning"]["indicators"], zero + keep)
