import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import classify
from event_tables import PRE_EVENT_COUNT, SMOOTHED_BANDS, photometry_tables


def history(n):
    # Only the n exposures in the separate baseline block count. The
    # low points at the beginning of the event season are also in B.
    rows = [(i, 59000 + i // 3, "gr"[i % 2], 0, 1) for i in range(n)]
    rows.extend((n + i, 59200 + i, "g", f, 1) for i, f in enumerate([0, 0, 20, 30, 30]))
    rows.extend([(n + 5, 59202, "r", 18, 1), (n + 6, 59203, "r", 28, 1)])
    return rows


def binned_rows(levels, offsets=None, scatter=0, band="g", error=1):
    rows = []
    for i, f in enumerate(levels):
        start = 60200 + 14 * (offsets[i] if offsets else i)
        for day, dev in enumerate([-scatter, scatter, -scatter, scatter]):
            rows.append((len(rows), start + day, band, f + dev, error))
    return rows


def indicator(kind, weight, **kwargs):
    return {"name": kind, "agn_evidence": kind, "weight": weight, "direction": "AGN", **kwargs}


def model_reply(indicators):
    return json.dumps({"classification": {"label": "Unsure", "unsure_preference": "AGN"},
                       "reasoning": {"indicators": indicators}}), None


@pytest.mark.parametrize("count", [20, 21])
def test_pre_event_points_only(count):
    rows = history(count)
    # Repeated Row ID, bad flux, zero/negative errors and post-event exposures.
    rows.extend([rows[0], (900, 59001, "g", float("nan"), 1),
                 (901, 59001, "g", 0, 0), (902, 59002, "g", 0, -1),
                 (903, float("nan"), "g", 0, 1)])
    report = photometry_tables(rows)
    assert PRE_EVENT_COUNT + str(count) in report.splitlines()
    result = {"reasoning": {"indicators": [indicator("pre_event_variability", .1)]}}
    assert (classify._variability_error(result, report) is None) == (count == 21)


def test_unconstrained_onset_skips_even_with_many_points():
    report = photometry_tables([(i, 59000 + i, "g", 500 - i, 1) for i in range(150)])
    assert PRE_EVENT_COUNT + "unavailable" in report.splitlines()
    result = {"reasoning": {"indicators": [indicator("pre_event_variability", .01)]}}
    assert classify._variability_error(result, report)


def marked_ids(report):
    return [int(line.split("|")[1]) for line in report.split("## B. Full observed history")[1].splitlines()
            if line.endswith("| pre-event baseline |")]


def test_only_separate_baseline_exposures_count_not_other_pre_window_points():
    rows = [(1, 60000.5, "r", -4.6, .44), (2, 60008.5, "g", -3.4, .34),
            (3, 60008.5, "g", -.8, .29)]
    rows += [(4 + i, 60215 + i // 3, "gr"[i % 2], -4.6, 1) for i in range(21)]
    rows += [(25 + i, 60223 + i // 2, "gr"[i % 2], 10, 1) for i in range(8)]
    report = photometry_tables(rows)
    assert marked_ids(report) == []
    excluded = [int(line.split("|")[1]) for line in report.splitlines() if line.endswith("| excluded: time isolation |")]
    assert excluded == [1, 2, 3]
    assert PRE_EVENT_COUNT + "0" in report.splitlines() and "Pre-event variability: disabled." in report


def test_contiguous_baseline_without_gap_and_gap_without_a_resolved_contrast():
    rows = [(i, 60000 + i, "g", f, 1) for i, f in enumerate([0]*23 + [10]*4)]
    report = photometry_tables(rows)
    assert marked_ids(report) == list(range(22))
    rows = history(21)
    # A separate early block containing its own well-resolved flare.
    rows = [(i, t, b, 15 if i < 21 and 2 <= t-59000 <= 4 else f, e) for i,t,b,f,e in rows]
    assert marked_ids(photometry_tables(rows)) == []
    flat = [(i,t,b,0,e) for i,t,b,f,e in history(21)]
    assert PRE_EVENT_COUNT + "unavailable" in photometry_tables(flat).splitlines()


@pytest.mark.parametrize(("annotation", "expected"), [
    ({"row_ids": [0, 1, 1, 2]}, [0, 1, 2]),
    ({"mjd_range": [59000, 59000]}, [0, 1, 2]),
    ({"row_ids": []}, []),
    ({"row_ids": [0, 9999]}, None),
    ({"mjd_range": [59205, 59000]}, None),
])
def test_annotation_overrides_auto(annotation, expected):
    rows = history(21)
    report = photometry_tables(rows, baseline_annotation=annotation)
    assert marked_ids(report) == (expected or [])
    assert PRE_EVENT_COUNT + ("unavailable" if expected is None else str(len(expected))) in report.splitlines()


def test_only_unique_valid_annotated_exposures_are_marked():
    rows = history(21)
    invalid = (901, 59001, "g", 0, 0)
    report = photometry_tables([invalid, *rows, rows[0]], baseline_annotation={"row_ids": [0, 1, 901]})
    assert marked_ids(report) == [0, 1]
    assert PRE_EVENT_COUNT + "2" in report.splitlines()


def test_annotation_round_trip_and_sidecar_precedence(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    original = photometry_tables(history(21), baseline_annotation={"row_ids": [0, 1]})
    (folder / "analysis.md").write_text("# source\n\n" + original)

    def rebuild():
        return classify.read_md("source", source_dir=tmp_path, target_tables=True)

    assert marked_ids(rebuild()) == [0, 1]
    sidecar = folder / "pre_event_baseline.json"
    sidecar.write_text('{"mjd_range":[59000,59000]}')
    assert marked_ids(rebuild()) == [0, 1, 2]
    sidecar.write_text('{')
    assert PRE_EVENT_COUNT + "unavailable" in rebuild().splitlines()


@pytest.mark.parametrize(("levels", "offsets", "scatter", "error", "eligible"), [
    ([0, 0, 0, 0], None, 12, 1, False),   # Large nightly turns vanish in the means.
    ([0, 8, 0, 10], None, 0, 20, False),  # Smoothed differences are within uncertainties.
    ([0, 8, 0, 10], None, 20, 1, False),  # Excess scatter widens bin errors.
    ([0, 9, 8, 3], None, 0, 1, False),    # A single broad peak.
    ([0, 8, 0, 10], [0, 1, 5, 6], 0, 1, False),  # Do not join runs across the gap.
    ([0, 8, 0, 10], None, 0, 1, True),
])
def test_only_resolved_smoothed_structure_is_eligible(levels, offsets, scatter, error, eligible):
    report = photometry_tables(binned_rows(levels, offsets, scatter, error=error))
    assert SMOOTHED_BANDS + ("g" if eligible else "none") in report.splitlines()
    result = {"reasoning": {"indicators": [indicator("smoothed_irregularity", .1, band="g")]}}
    assert (classify._variability_error(result, report) is None) == eligible


def test_caps_apply_per_indicator_across_bands():
    report = f"{PRE_EVENT_COUNT}21\n{SMOOTHED_BANDS}g, r"
    pre = indicator("pre_event_variability", .10)
    irr = indicator("smoothed_irregularity", .10, band="g")
    host = indicator("host_context", .25)

    def validate(items):
        return classify._variability_error({"reasoning": {"indicators": items}}, report)

    assert validate([pre, irr, host]) is None
    assert validate([irr, {**irr, "weight": .001, "band": "r"}])
    assert validate([pre, {**pre, "weight": .01}])
    assert validate([{**irr, "band": "u"}])
    assert validate([indicator("pre_event_variability", "NaN")])


def test_one_high_precision_bad_night_cannot_create_a_smoothed_turn():
    rows = binned_rows([0, 8, 8, 10])
    i, day, band, _, _ = rows[8]
    rows[8] = i, day, band, -30, .001
    report = photometry_tables(rows)
    assert SMOOTHED_BANDS + "none" in report.splitlines()


def test_wrong_weight_reassessed_once_instead_of_saving_invalid_result(monkeypatch):
    monkeypatch.setattr(classify.config, "PROMPT_VERSION", "v5")
    report = photometry_tables(history(21))
    messages = [{"role": "user", "content": classify._TARGET_HEADING + report}]
    invalid = model_reply([indicator("pre_event_variability", .15)])
    valid = model_reply([indicator("pre_event_variability", .08)])
    with patch.object(classify, "call_api", side_effect=[invalid, valid]) as api:
        result, raw, _ = classify.request_classification(messages)
    assert api.call_count == 2 and "0.10" in api.call_args.args[0][-1]["content"]
    assert "error" not in result and raw == valid[0]
    with patch.object(classify, "call_api", side_effect=[invalid, invalid]):
        result, _, _ = classify.request_classification(messages)
    assert "error" in result
    with pytest.raises(ValueError, match="0.10"):
        classify.save_result("test", json.loads(invalid[0]), invalid[0], None,
                             "text", "model", [], messages=messages)
