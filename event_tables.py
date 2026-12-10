"""Target-only v5 photometry appendix for new and archived survey reports."""
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np


EVENT_TITLE = "## A. Current event photometry"
HISTORY_TITLE = "## B. Full observed history"


def archived_rows(report):
    """Recover only the measurements and precision actually stored in the raw table."""
    section = re.search(r"^## Section \d+: Raw Light Curve[^\n]*\n(.*?)(?=^## |\Z)",
                        report, re.MULTILINE | re.DOTALL)
    if not section:
        return []
    raw = section.group(1)
    origin = re.search(r"Day\s*=\s*MJD\s*-\s*(\d+(?:\.\d+)?)", raw)
    if not origin:
        return []
    rows = []
    for line in raw.splitlines():
        cells = [s.strip() for s in line.strip("|").split("|")]
        if len(cells) >= 5 and cells[0].isdigit():
            try:
                rows.append((int(cells[0]), float(origin[1]) + float(cells[1]),
                             cells[2], float(cells[3]), float(cells[4])))
            except ValueError:
                # An incomplete reconstruction is not a full-history table.
                return []
    return rows


def event_window(rows):
    """Locate the latest supported episode, including shoulders between quiet returns."""
    groups = defaultdict(list)
    for _, mjd, band, flux, error in rows:
        if np.isfinite(flux) and np.isfinite(error) and error > 0:
            groups[band, int(np.floor(mjd))].append((flux, error))
    nights = sorted({int(np.floor(row[1])) for row in rows})
    quiet = set()
    elevated = defaultdict(set)
    continuing_nights = set()
    fading_bands = []
    opening_fade_bands = []
    for band in sorted({row[2] for row in rows}):
        series = []
        for (observed_band, night), values in sorted(groups.items()):
            if observed_band == band:
                flux, err = np.asarray(values).T
                weights = (min(err) / err) ** 2
                series.append((night, np.average(flux, weights=weights), min(err) / np.sqrt(sum(weights))))
        if len(series) < 2:
            continue
        dates, flux, err = np.asarray(series).T
        # Within a band, each of two consecutive observed nights must exceed
        # both of two later consecutive nights, with independent flux errors.
        for first in range(len(series) - 3):
            bright = slice(first, first + 2)
            later = slice(first + 2, None)
            drop = flux[bright, None] - flux[None, later]
            uncertainty = np.hypot(err[bright, None], err[None, later])
            lower = np.all(drop >= 3 * uncertainty, axis=0)
            if np.any(lower[:-1] & lower[1:]):
                fading_bands.append(band)
                if first == 0:
                    opening_fade_bands.append(band)
                break

        # Anchor each comparison to two earlier nights. A later plateau must
        # never become the baseline used to judge the rise leading up to it.
        def reference(first):
            pair = slice(first, first + 2)
            f0, f1 = flux[pair]
            e0, e1 = err[pair]
            stable = abs(f1 - f0) <= 2 * np.hypot(e0, e1)
            if stable:
                quiet.update((band, int(n)) for n in dates[pair])
            return pair, stable, (f0 + f1) / 2, 1.4826 * abs(f1 - f0) / 2, np.hypot(e0, e1) / 2

        ref, stable, level, scatter, level_error = reference(0)
        for i in range(2, len(series)):
            night = int(dates[i])
            noise = np.hypot(err[i], np.hypot(scatter, level_error))
            if stable:
                if flux[i] - level >= 3 * noise:
                    elevated[night].add(band)
                elif level - 2 * noise <= flux[i] <= level:
                    quiet.add((band, night))
            else:
                # With no measured quiet level, require the new night to
                # exceed BOTH reference nights, including their uncertainties.
                if np.all(flux[i] - flux[ref] >= 3 * np.hypot(err[i], err[ref])):
                    elevated[night].add(band)
            # A sustained drop can establish a lower reference, including
            # when observations started bright. An isolated dip cannot.
            recent = slice(i - 1, i + 1)
            if (np.max(flux[recent]) < (level if stable else max(flux[ref]))
                    and abs(flux[i] - flux[i - 1]) <= 2 * np.hypot(err[i], err[i - 1])
                    and (not stable or np.all(level - flux[recent] >
                                              2 * np.hypot(err[recent], level_error)))):
                ref, stable, level, scatter, level_error = reference(i - 1)

        # A short gap in a sustained elevated band can contain nights on
        # which only a different band was observed at its reference level.
        # Require two elevated nights on each side and no significant new
        # rise across the gap before treating it as a continuing episode.
        active = [band in elevated[int(n)] for n in dates]
        cadence = np.median(np.diff(dates))
        for i in range(2, len(series) - 1):
            gap = dates[i] - dates[i - 1]
            if (1 < gap <= 3 * cadence and all(active[i - 2:i + 2])
                    and flux[i] - flux[i - 1] <= 2 * np.hypot(err[i], err[i - 1])):
                continuing_nights.update(nights[bisect_right(nights, dates[i - 1]):
                                                bisect_left(nights, dates[i])])

    observations = defaultdict(set)
    for _, mjd, band, _, _ in rows:
        observations[int(np.floor(mjd))].add(band)
    is_quiet = [n not in continuing_nights and all((b, n) in quiet for b in observations[n])
                for n in nights]
    # Two observed quiet nights delimit episodes. A gap alone does not.
    boundaries = [i for i in range(1, len(nights)) if is_quiet[i - 1] and is_quiet[i]]
    stops = [0, *boundaries, len(nights)]
    for left, right in reversed(list(zip(stops, stops[1:]))):
        if sum(len(elevated[n]) for n in nights[left:right]) >= 2:
            status = ("supported elevated episode" if left else
                      "supported brightening; onset unconstrained")
            return nights[left], nights[right - 1], quiet, status
    # Prefer a later supported rising episode when one exists. A lower state
    # after a decline is not evidence of quiescence before that decline.
    if opening_fade_bands:
        bands = ", ".join(opening_fade_bands)
        return nights[0], nights[-1], quiet, (
            f"opening nights significantly brighter than later nights in {bands}; "
            "candidate fading event, full observed history shown; onset unobserved, "
            "compare measured peaks within each band; return to quiescence unconfirmed"
        )
    if fading_bands:
        bands = ", ".join(fading_bands)
        return nights[0], nights[-1], quiet, (
            f"supported decline within the observed history in {bands}; "
            "two consecutive higher nights precede two consecutive lower nights; "
            "full history shown, assess onset and recovery from the data"
        )
    # Use the same joint quiet-night boundary as the episode splitter. A
    # compatible pair in an isolated band cannot by itself delimit an event.
    if groups and not boundaries:
        return nights[0], nights[-1], quiet, (
            "unconstrained candidate window; all available observations included; "
            "a single continuous outburst is unconfirmed"
        )
    return None, None, quiet, "no independently supported elevated episode"


def _weighted_mean(values, errors, *, allow_scatter=False):
    weights = (errors.min() / errors) ** 2
    mean = np.average(values, weights=weights)
    uncertainty = errors.min() / np.sqrt(weights.sum())
    if allow_scatter and len(values) > 1:
        chi2 = np.sum(((values - mean) / errors) ** 2)
        uncertainty *= max(1.0, np.sqrt(chi2 / (len(values) - 1)))
    return mean, uncertainty


def _largest_binned_rise(levels):
    """Return the dated-bin contrast, its size and its uncertainty."""
    low = levels[0]
    gain = 0.0
    for current in levels[1:]:
        delta = current[2] - low[2]
        if delta > gain:
            gain = delta
            first, last = low, current
        if current[2] < low[2]:
            low = current
    if gain == 0:
        return "no later bin mean exceeds an earlier one", None, None
    error = np.hypot(first[3], last[3])
    description = (f"MJD {first[0]}-{first[1]} to {last[0]}-{last[1]}, "
                   f"net +{gain:.3g} +/- {error:.2g} uJy")
    return description, gain, error


def _nightly_changes(rows):
    """Summarize local changes in B without treating a peak count as an episode count."""
    groups = defaultdict(list)
    for _, mjd, band, flux, error in rows:
        if np.isfinite(mjd) and np.isfinite(flux) and np.isfinite(error) and error > 0:
            groups[band, int(np.floor(mjd))].append((flux, error))
    if not groups:
        return []

    series = defaultdict(list)
    for (band, night), observations in sorted(groups.items()):
        fluxes, errors = np.asarray(observations).T
        flux, error = _weighted_mean(fluxes, errors, allow_scatter=True)
        series[band].append((night, flux, error))

    lines = [
        "Adjacent observed nights in B (per band, inverse-variance nightly means, "
        "errors inflated for within-night scatter). Step significance uses the flux "
        "difference divided by the quadrature sum of the two nightly errors. "
        "A local turn is a sign change across three successive observed nights. "
        "These counts cannot establish smoothness or irregularity. Below each band, "
        "14-day bins compare independently sampled flux levels. Bin boundaries are fixed "
        "at integer multiples of 14 MJD, with at least two nights per bin. Entries give "
        "the first and last sampled night, number of nights, and inverse-variance mean "
        "+/- 1 sigma in uJy, enlarged for excess nightly scatter. Inspect individual nights "
        "for shorter features. Gaps leave intervening behavior unknown."
    ]
    for band, values in series.items():
        nights, fluxes, errors = np.asarray(values).T
        if len(nights) == 1:
            lines.append(f"- {band}: one usable night, no between-night comparison.")
            continue
        steps = np.diff(fluxes) / np.hypot(errors[:-1], errors[1:])
        turns = ((steps[:-1] > 0) & (steps[1:] < 0)) | ((steps[:-1] < 0) & (steps[1:] > 0))
        large = np.abs(steps) >= 3
        supported = np.count_nonzero(turns & large[:-1] & large[1:])
        gaps = np.diff(nights)
        i = int(np.argmax(gaps))
        lines.append(
            f"- {band}: {len(nights)} nights; {large.sum()}/{len(steps)} adjacent steps at "
            f">=3 sigma; apparent turns: {turns.sum()}, with both steps at >=3 sigma: {supported}; "
            f"longest spacing {int(gaps[i])} d (MJD {int(nights[i])} to {int(nights[i + 1])})."
        )
        boundaries = np.flatnonzero(np.diff(nights // 14)) + 1
        levels = []
        for block in np.split(np.asarray(values), boundaries):
            if len(block) >= 2:
                dates, flux, error = block.T
                level, uncertainty = _weighted_mean(flux, error, allow_scatter=True)
                levels.append((int(dates[0]), int(dates[-1]), level, uncertainty, len(block)))
        if levels:
            lines.append(f"  {band} measured levels (uJy): " + "; ".join(
                f"{first}-{last} ({count}): {level:.3g} +/- {error:.2g}"
                for first, last, level, error, count in levels) + ".")
        # Compare changes on either side only if a full 14-day bin went unobserved.
        if nights[i + 1] // 14 - nights[i] // 14 > 1:
            before = [level for level in levels if level[1] <= nights[i]]
            after = [level for level in levels if level[0] >= nights[i + 1]]
            if len(before) >= 2 and len(after) >= 2:
                first_text, gain1, err1 = _largest_binned_rise(before)
                last_text, gain2, err2 = _largest_binned_rise(after)
                lines.append(
                    f"  {band} largest ordered increase among these multi-night bin means "
                    f"before the gap: {first_text}; after the gap: {last_text}. "
                    "Selected contrasts, measurement errors only. These describe sampled changes "
                    "on the bin timescale; the gap does not separate physical events by itself."
                )
                if gain1 is not None and gain1 >= 3 * err1 and gain2 is not None:
                    ratio = gain2 / gain1
                    # The two contrasts come from four disjoint bins.
                    ratio_error = np.hypot(err2, ratio * err1) / gain1
                    lines.append(
                        f"  {band} relative amplitude (later net rise / earlier net rise): "
                        f"{100 * ratio:.1f}% +/- {100 * ratio_error:.1f} percentage points "
                        "(first-order measurement errors, prior to accounting for selection). "
                        "The denominator is the earlier measured change, not the source or host flux."
                    )
                    if gain2 < 3 * err2:
                        lines.append(f"  {band}: even the selected later rise is below 3 sigma.")
    return lines


def _event_color_pairs(left, right, times, a, b, blue, red):
    """Match independent nightly detections, preferring same-night then shortest lag."""
    candidates = []
    for n in left:
        for m in range(n - 3, n + 4):
            if m in right:
                lag = abs(times[a, n] - times[b, m])
                if lag <= 3:
                    candidates.append((n != m, lag, n, m))
    used_left, used_right = set(), set()
    pairs = []
    for different_nights, lag, n, m in sorted(candidates):
        if n in used_left or m in used_right:
            continue
        used_left.add(n)
        used_right.add(m)
        f1, e1 = left[n]
        f2, e2 = right[m]
        color = -2.5 * np.log10(f1 / f2)
        error = 2.5 / np.log(10) * np.hypot(e1 / f1, e2 / f2)
        low, high = color - 2 * error, color + 2 * error
        if low >= blue and high <= red:
            location = "inside zone"
        elif low > red:
            location = "redward of zone"
        elif high < blue:
            location = "blueward of zone"
        else:
            location = "overlaps zone boundary"
        note = ""
        if different_nights:
            note = ", non-simultaneous"
            for data, night, flux, err in ((left, n, f1, e1), (right, m, f2, e2)):
                if any(k in data and abs(data[k][0] - flux) > 2 * np.hypot(err, data[k][1])
                       for k in range(min(n, m) - 1, max(n, m) + 2)):
                    note += ", nearby flux varies"
                    break
        pairs.append((min(n, m), f"{n}/{m}: {color:+.2f} +/- {error:.2f} (dt={lag:.2f} d{note}; photometric 2-sigma interval {location})"))
    return [description for _, description in sorted(pairs)]


def _decline_colors(rows, start, end):
    """Use independent same-night colors after both observed nightly maxima in A."""
    groups = defaultdict(list)
    for _, mjd, band, flux, error in rows:
        if np.isfinite(mjd) and start <= np.floor(mjd) <= end and np.isfinite(flux) and np.isfinite(error) and error > 0:
            groups[band, int(np.floor(mjd))].append((flux, error, mjd))
    times = {}
    detections = defaultdict(dict)
    for (band, night), observations in groups.items():
        fluxes, errors, dates = np.asarray(observations).T
        flux, error = _weighted_mean(fluxes, errors)
        times[band, night] = np.average(dates, weights=(errors.min() / errors) ** 2)
        if flux >= 3 * error:
            detections[band][night] = flux, error

    lines = ["Colors in A (S/N >= 3 in both bands). Event colors allow up to 3 days; post-peak trends use same-night pairs."]
    for band, nightly in sorted(detections.items()):
        peak = max(nightly, key=lambda n: nightly[n][0])
        last = max(nightly)
        if last > peak:
            peak_flux, peak_err = nightly[peak]
            last_flux, last_err = nightly[last]
            lines.append(f"- {band} highest measured night MJD {peak}: {peak_flux:.3g} +/- {peak_err:.2g} uJy; "
                         f"last detection MJD {last}: {last_flux:.3g} +/- {last_err:.2g} uJy. "
                         "These endpoints alone do not measure a decline duration or rate.")
    for a, b, blue, red in (("g", "r", -.6, .1), ("u", "g", -.5, .4), ("u", "r", -.9, .2)):
        left, right = detections[a], detections[b]
        if not left or not right:
            lines.append(f"- {a}-{b}: insufficient detections.")
            continue
        pairs = _event_color_pairs(left, right, times, a, b, blue, red)
        if pairs:
            lines.append(f"- Measured {a}-{b} in A (band nights, mag, photometric error only): "
                         + "; ".join(pairs) + ".")
        peak = max(max(d, key=lambda n: d[n][0]) for d in (left, right))
        nights = sorted(n for n in left.keys() & right.keys() if n > peak)
        if len(nights) < 4:
            lines.append(f"- {a}-{b}: {len(nights)} paired decline nights; same-night early/late statistic unavailable.")
            continue
        colors, errors = [], []
        for n in nights:
            f1, e1 = left[n]
            f2, e2 = right[n]
            colors.append(-2.5 * np.log10(f1 / f2))
            errors.append(2.5 / np.log(10) * np.hypot(e1 / f1, e2 / f2))
        phases = np.array_split(np.arange(len(nights)), 2)
        (early, e_early), (late, e_late) = [
            _weighted_mean(np.asarray(colors)[ix], np.asarray(errors)[ix], allow_scatter=True)
            for ix in phases
        ]
        delta = late - early
        error = np.hypot(e_early, e_late)
        verdict = "same-night early/late test does not establish reddening"
        if blue <= early <= red and delta - 2 * error > .15 and late - 2 * e_late > red:
            verdict = "SN-like"
        lines.append(f"- {a}-{b}: {len(nights)} nights, early {early:+.3f} +/- {e_early:.3f}, "
                     f"late {late:+.3f} +/- {e_late:.3f}, delta {delta:+.3f} +/- {error:.3f} mag; {verdict}.")
    return lines


def photometry_tables(rows, *, archived=False):
    rows = list(rows)
    if rows and all(np.isfinite(r[1]) for r in rows):
        start, end, quiet, status = event_window(rows)
    else:
        start, end, quiet, status = None, None, set(), "usable observation dates unavailable"
    lines = [EVENT_TITLE, "", f"Window status: {status}."]
    if start is not None:
        lines.append(f"Observing nights {start} through {end}, inclusive (floor of MJD).")
    if archived:
        lines.append("MJD reconstructed from rounded Day and epoch in the archived raw table. "
                     "Rounding near an integer MJD can change nightly grouping.")
    lines.append("The original plot and derived features summarize the full history in B.")
    header = ["| Row ID | Night | MJD | Band | Flux (uJy) | Error (uJy) | Scope |",
              "|---:|---:|---:|---|---:|---:|---|"]
    if start is not None:
        lines.extend(_decline_colors(rows, start, end))
    lines.extend(header)
    history = []
    for index, mjd, band, flux, err in rows:
        night = int(np.floor(mjd)) if np.isfinite(mjd) else None
        if start is None or night is None:
            scope = "history"
        elif night < start:
            scope = "pre-window baseline reference" if (band, night) in quiet else "pre-window"
        elif night > end:
            scope = "post-window"
        else:
            scope = "event"
        date = f"{mjd:.1f}" if archived else f"{mjd:.6f}"
        line = f"| {index} | {night} | {date} | {band} | {flux:.8g} | {err:.8g} | {scope} |"
        if scope == "event":
            lines.append(line)
        history.append(line)
    lines.extend(["", HISTORY_TITLE, "", *_nightly_changes(rows), "", *header, *history])
    return "\n".join(lines)
