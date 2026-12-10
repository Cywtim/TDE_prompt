import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from event_tables import HISTORY_TITLE, photometry_tables


class NightlyChangeTests(unittest.TestCase):
    def test_levels_use_distinct_observed_nights_and_account_for_scatter(self):
        # MJD 60200 begins a 14-day bin. Duplicates on the isolated night are one night.
        nights = [60200.1, 60201.1, 60230.1, 60230.2, 60340.1, 60341.1]
        rows = [(i, night, "g", flux, 1.0) for i, (night, flux) in
                enumerate(zip(nights, [8, 12, 100, 100, 3, 3]), 1)]
        # Both observing blocks have sufficient coverage across the two bands.
        rows.extend([(7, 60340.1, "r", 4, 1), (8, 60341.1, "r", 4, 1)])
        history = photometry_tables(rows).split(HISTORY_TITLE)[1]
        levels = next(line for line in history.splitlines() if "g measured levels" in line)
        self.assertIn("60200-60201 (2): 10 +/- 2", levels)
        self.assertIn("60340-60341 (2): 3 +/- 0.71", levels)
        self.assertNotIn("60230", levels)

    def test_noisy_turns_and_resolved_turns_are_counted_by_band(self):
        rows = []
        for night, flux in enumerate((10, 12, 10, 12, 10), start=60000):
            for band, error in (("g", 1.0), ("r", 0.2)):
                rows.append((len(rows) + 1, night + 0.3, band, flux, error))
        history = photometry_tables(rows).split(HISTORY_TITLE)[1]
        self.assertIn("g: 5 nights; 0/4 adjacent steps at >=3 sigma; apparent turns: 3, with both steps at >=3 sigma: 0", history)
        self.assertIn("r: 5 nights; 4/4 adjacent steps at >=3 sigma; apparent turns: 3, with both steps at >=3 sigma: 3", history)

    def test_compare_ordered_gains_on_each_side_of_a_gap(self):
        for band, later_low, later_high, expected in [
            ("g", 7, 8, "net +1 +/- 1 uJy"),
            ("r", 3, 10, "net +7 +/- 1 uJy"),
            ("u", 8, 7, "no later bin mean exceeds an earlier one"),
        ]:
            with self.subTest(band=band):
                rows = []
                for day, flux in [(60200, 3), (60214, 10), (60340, later_low),
                                  (60354, later_high), (60368, 2)]:
                    for offset in (0, 1):
                        rows.append((len(rows) + 1, day + offset, band, flux, 1))
                history = photometry_tables(rows).split(HISTORY_TITLE)[1]
                line = next(line for line in history.splitlines() if "largest ordered increase" in line)
                before, after = line.split("after the gap:")
                self.assertIn("60200-60201 to 60214-60215, net +7 +/- 1 uJy", before)
                self.assertIn(expected, after)
                self.assertNotIn("60368", after)

    def test_same_night_scatter_and_observing_gap(self):
        # Formal errors alone would make the discrepant middle night a significant peak.
        rows = [(1, 60000, "g", 0, 1), (2, 60001.2, "g", 0, 1),
                (3, 60001.3, "g", 12, 1), (4, 60100, "g", 0, 1)]
        rows.extend([(5, 60000, "r", 3, 1), (6, 60100.1, "r", 3, 1),
                     (7, 60100.2, "r", 3, 1), (8, 60100.3, "r", 3, 1)])
        history = photometry_tables(rows).split(HISTORY_TITLE)[1]
        self.assertIn("g: 3 nights; 0/2 adjacent steps at >=3 sigma; apparent turns: 1, with both steps at >=3 sigma: 0", history)
        self.assertIn("longest spacing 99 d (MJD 60001 to 60100)", history)

    def test_relative_amplitude_survives_scale_and_offset_and_needs_a_resolved_reference(self):
        def ratio_lines(scale, offset, error):
            rows = []
            for night, flux in [(60200, 1), (60214, 11), (60340, 4), (60354, 6)]:
                for day in (night, night + 1):
                    rows.append((len(rows) + 1, day, "g", scale * flux + offset, scale * error))
            text = photometry_tables(rows)
            return [line for line in text.splitlines() if "relative amplitude (" in line]

        relative = ratio_lines(1, 0, 1)
        self.assertEqual(len(relative), 1)
        self.assertIn("20.0% +/- 10.2 percentage points", relative[0])
        self.assertEqual(relative, ratio_lines(0.001, -100, 1))
        self.assertEqual([], ratio_lines(1, 0, 5))
