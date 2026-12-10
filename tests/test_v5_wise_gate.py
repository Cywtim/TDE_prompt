import json
from decimal import Decimal
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import classify


def report(value):
    field = f"| WISE W1/W2/W1-W2 | {value} |\n" if value is not None else ""
    return (
        "## Section 1: Source Metadata\n\n"
        "| Field | Value |\n|---|---|\n"
        + field
        + "\n## Section 2: Derived Features\n"
    )


def reply(label, preference=None):
    data = {"classification": {"label": label, "unsure_preference": preference}}
    return json.dumps(data), None


@pytest.mark.parametrize(("field", "expected"), [
    ("14.240 / 13.790 / 0.451", Decimal("0.451")),
    ("14.240 / 13.740 / -", Decimal("0.500")),
    ("13.000 / 13.340 / -", Decimal("-0.340")),
    ("- / 13.790 / -", None),
    ("14.240 / 13.790 / <0.49", None),
    ("14.240 / 13.790 / poor", None),
    (">14.240 / 13.790 / -", None),
    (None, None),
])
def test_reads_only_target_metadata_measurements(field, expected):
    md = report(field) + "| WISE W1/W2/W1-W2 | 15.612 / 15.542 / 0.070 |\n"
    assert classify._target_wise_color(md) == expected


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v5")
    monkeypatch.setattr(classify.config, "SOURCES_DIR", tmp_path)
    for source in ("example", "target"):
        path = tmp_path / source
        path.mkdir()
        (path / "lightcurve.png").write_bytes(b"mock image body")

    def write(target_value, example_value):
        for source, value in (("target", target_value), ("example", example_value)):
            (tmp_path / source / "analysis.md").write_text(report(value), encoding="utf-8")

    return write


@pytest.mark.parametrize("mode", ["text", "multimodal"])
@pytest.mark.parametrize(("invalid", "corrected"), [
    (("AGN", None), ("SN", None)),
    (("Unsure", "AGN"), ("Unsure", "Others")),
])
def test_low_target_color_requires_one_correction_despite_red_example(sources, mode, invalid, corrected):
    sources("- / - / 0.499", "- / - / 0.820")
    messages = classify.build_prompt("target", [("example", "AGN")], mode, cot=True)
    answers = [reply(*invalid), reply(*corrected)]
    with patch.object(classify, "call_api", side_effect=answers) as api:
        parsed, raw, _ = classify.request_classification(messages)
    assert api.call_count == 2
    assert raw == answers[1][0]
    assert parsed["classification"] == {"label": corrected[0], "unsure_preference": corrected[1]}


@pytest.mark.parametrize("mode", ["text", "multimodal"])
@pytest.mark.parametrize("target", ["- / - / 0.500", "- / - / 0.850", None])
def test_blue_example_does_not_exclude_target_agn(sources, mode, target):
    sources(target, "- / - / 0.001")
    messages = classify.build_prompt("target", [("example", "SN")], mode)
    with patch.object(classify, "call_api", return_value=reply("AGN")) as api:
        parsed, _, _ = classify.request_classification(messages)
    api.assert_called_once()
    assert parsed["classification"]["label"] == "AGN"


@pytest.mark.parametrize(("label", "preference"), [
    ("TDE", None), ("SN", None), ("Others", None), ("Unsure", "SN"),
])
def test_low_wise_accepts_other_classes_without_correction(sources, label, preference):
    sources("- / - / 0.25", None)
    messages = classify.build_prompt("target", [], "text")
    with patch.object(classify, "call_api", return_value=reply(label, preference)) as api:
        parsed, _, _ = classify.request_classification(messages)
    api.assert_called_once()
    assert parsed["classification"] == {"label": label, "unsure_preference": preference}


@pytest.mark.parametrize(("label", "preference"), [("AGN", None), ("Unsure", "AGN")])
def test_failed_correction_never_saves_a_classification(sources, tmp_path, monkeypatch, label, preference):
    sources("- / - / 0.451", None)
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(classify.config, "RESULTS_DIR", results)
    monkeypatch.setattr(classify, "promt_load_index", lambda: {})
    monkeypatch.setattr(classify, "sample_few_shot", lambda *args, **kwargs: [])
    with patch.object(classify, "call_api", return_value=reply(label, preference)) as api:
        assert classify.classify_one("target", mode="multimodal", n_shot=0) is None
    assert api.call_count == 2
    assert not list(results.iterdir())


def test_legacy_version_still_accepts_agn_with_low_wise(sources, monkeypatch):
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v4")
    sources("- / - / 0.451", None)
    messages = classify.build_prompt("target", [], "text")
    with patch.object(classify, "call_api", return_value=reply("AGN")) as api:
        parsed, _, _ = classify.request_classification(messages)
    api.assert_called_once()
    assert parsed["classification"]["label"] == "AGN"
