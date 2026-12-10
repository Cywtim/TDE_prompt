import base64
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import classify
import config
from event_tables import HISTORY_TITLE, PRE_EVENT_COUNT, photometry_tables, select_photometry
from promt import compute_features, generate_md, photometry_array


def history_ids(report):
    return list(map(int, re.findall(r"^\| (\d+) \|", report.partition(HISTORY_TITLE)[2], re.MULTILINE)))


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_isolated_time_block_counts_unique_valid_exposures_across_bands(size):
    block = [(i, 60000 + i, "gr"[i % 2], 1, .5) for i in range(size)]
    other = [(10 + i, 60200 + i, "g", 1, .5) for i in range(5)]
    rows = block + [block[0], (9, 60000, "g", 20, 0)] + other
    decision = select_photometry(rows[::-1])
    assert decision.time_ids == (set(range(size)) if size <= 3 else set())
    assert not decision.flux_ids
    assert len(decision.retained) == (5 if size <= 3 else size + 5)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("sign", [-1, 1])
def test_flux_cluster_sizes_in_each_band_and_block(size, sign):
    rows = [(i, 60000 + i, "g", i, .5) for i in range(9)]
    rows += [(20 + i, 60001 + i, "g", sign * 90 + i, .5) for i in range(size)]
    rows += [(40 + i, 60001 + i, "r", sign * 90 + i, .5) for i in range(3)]
    rows += [(60 + i, 60200 + i, "g", sign * 90 + i, .5) for i in range(5)]
    expected = set(range(20, 20 + size)) if size <= 3 else set()
    for scale, offset in [(1, 0), (.001, -100)]:
        decision = select_photometry([(i, t, b, offset + scale*f, scale*e) for i, t, b, f, e in rows])
        assert decision.flux_ids == expected
        assert not decision.time_ids


def test_error_compatible_points_ramps_and_two_unsupported_flux_levels_are_kept():
    for flux, errors in [([0]*8+[20, 21], [1]*8+[7, 7]),
                         (list(range(0, 100, 10)), [.01]*10),
                         ([0, 0, 100, 100, 100], [.1]*5)]:
        rows = [(i, 60000 + i, "g", f, e) for i, (f, e) in enumerate(zip(flux, errors))]
        assert select_photometry(rows).retained == rows


def test_rejected_flux_dip_does_not_interrupt_a_well_sampled_baseline():
    flux = [0] * 23 + [10] * 4
    flux[9] = -100
    rows = [(i, 60000 + i, "g", f, .5) for i, f in enumerate(flux)]
    report = photometry_tables(rows, include_excluded=False)
    assert PRE_EVENT_COUNT + "21" in report.splitlines()
    assert 9 not in history_ids(report)


def test_archive_and_actual_target_input_share_one_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROMPT_VERSION", "v5")
    monkeypatch.setattr(config, "SOURCES_DIR", tmp_path)
    target = tmp_path / "candidate"
    target.mkdir()
    early = [(i + 1, 60000 + i, "r", 10, 1) for i in range(3)]
    main = [(i + 4, 60200 + i, "gr"[i % 2], 10, .5) for i in range(12)]
    spike = [(16, 60213, "g", 300, 1), (17, 60215, "g", 310, 1)]
    rows = early + main + spike
    arr, _ = photometry_array(rows)
    relative, features = compute_features(arr)
    report = generate_md("candidate", relative, features)
    assert history_ids(report) == list(range(1, 18))
    assert report.count("| excluded: time isolation |") == 3
    assert report.count("| excluded: flux isolation |") == 2
    (target / "analysis.md").write_text(report)
    (target / "lightcurve.png").write_bytes(b"original")
    (target / "cutout.png").write_bytes(b"host")
    expected_image = classify._filtered_plot_b64("candidate", main)
    # Cover both the newly generated archive and older reports containing only Section 3.
    for archived in [report, report.split("## A. Current event photometry")[0].replace(
            "| Peak flux | 10.00 uJy", "| Peak flux | 310.00 uJy")]:
        (target / "analysis.md").write_text(archived)
        text = classify.read_md("candidate", include_raw=True, target_tables=True)
        assert history_ids(text) == list(range(4, 16))
        assert "Section 3: Raw Light Curve" not in text
        assert "| Total points | 12 (g: 6, r: 6, u: 0) |" in text
        assert "| Peak flux | 10.00 uJy" in text
        assert "310.00 uJy" not in text
        assert "3 by time, 2 by same-band flux; 12 retained" in text
        _, user = classify.build_prompt("candidate", [], mode="multimodal")
        images = [part["image_url"]["url"].split(",")[1] for part in user["content"] if part["type"] == "image_url"]
        assert images == [expected_image, base64.b64encode(b"host").decode()]
        assert (target / "lightcurve.png").read_bytes() == b"original"


def test_only_isolated_blocks_and_an_annotation_on_rejected_points():
    rows = [(i, 60000 + 100 * (i // 2), "g", 5, 1) for i in range(6)]
    assert select_photometry(rows).retained == []
    text = photometry_tables(rows, baseline_annotation={"row_ids": [0, 1]}, include_excluded=False)
    assert PRE_EVENT_COUNT + "0" in text.splitlines()
    assert "No retained optical measurements" in text
    assert history_ids(text) == []
    assert classify._filtered_plot_b64("candidate", []) is None
