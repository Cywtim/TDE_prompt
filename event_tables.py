"""Target-only v2 photometry appendix for new and archived survey reports."""
import re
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
    unknown = set()
    for band in sorted({row[2] for row in rows}):
        series = []
        for (observed_band, night), values in sorted(groups.items()):
            if observed_band == band:
                flux, err = np.asarray(values).T
                weights = (min(err) / err) ** 2
                series.append((night, np.average(flux, weights=weights), min(err) / np.sqrt(sum(weights))))
        if len(series) < 2:
            unknown.update((band, night) for night, _, _ in series)
            continue
        dates, flux, err = np.asarray(series).T
        stable = np.abs(np.diff(flux)) <= 2 * np.hypot(err[:-1], err[1:])
        centers = ((flux[:-1] + flux[1:]) / 2)[stable]
        if not len(centers):
            unknown.update((band, int(n)) for n in dates)
            continue
        level = np.quantile(centers, .25, method="lower")
        mask = np.abs(flux - level) <= 2 * np.hypot(err, np.median(err))
        if mask.sum() < 2:
            unknown.update((band, int(n)) for n in dates)
            continue
        level = np.median(flux[mask])
        mad = 1.4826 * np.median(np.abs(flux[mask] - level))
        level_err = max(mad, np.median(err[mask])) / np.sqrt(mask.sum())
        noise = np.hypot(err, np.hypot(mad, level_err))
        quiet.update((band, int(n)) for n in dates[(flux <= level) & (flux >= level - 2 * noise)])
        for n in dates[flux - level >= 3 * noise]:
            elevated[int(n)].add(band)

    observations = defaultdict(set)
    for _, mjd, band, _, _ in rows:
        observations[int(np.floor(mjd))].add(band)
    is_quiet = [all((b, n) in quiet for b in observations[n]) for n in nights]
    # Two observed quiet nights delimit episodes. A gap alone does not.
    boundaries = [i for i in range(1, len(nights)) if is_quiet[i - 1] and is_quiet[i]]
    stops = [0, *boundaries, len(nights)]
    for left, right in reversed(list(zip(stops, stops[1:]))):
        if sum(len(elevated[n]) for n in nights[left:right]) >= 2:
            return nights[left], nights[right - 1], quiet, "supported elevated episode"
    if unknown and not quiet:
        return nights[0], nights[-1], quiet, "unconstrained window; all available measurements shown"
    return None, None, quiet, "no independently supported elevated episode"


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
        lines.append("MJD reconstructed from rounded Day and epoch in the archived raw table.")
    lines.append("The original plot and derived features summarize the full history in B.")
    header = ["| Row ID | Night | MJD | Band | Flux (uJy) | Error (uJy) | Scope |",
              "|---:|---:|---:|---|---:|---:|---|"]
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
    lines.extend(["", HISTORY_TITLE, "", *header, *history])
    return "\n".join(lines)
