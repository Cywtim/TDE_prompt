#!/usr/bin/env python3
"""
cutout.py - Download sky survey cutout images from radec.txt

Supported surveys
-----------------
  SDSS          skyserver.sdss.org DR16 ImgCutout (default, 0.4"/px, ~1/3 of sky)
  DSS           archive.stsci.edu DSS2 red plates (all sky)
  CHINAVO_DSS2  China-VO HiPS CDS/P/DSS2/color (all sky, tiled)

Fallback chain: the requested survey is tried first; if it fails or the position
is outside its footprint (SDSS returns HTTP 404 "outside the SDSS footprint"),
the next survey in the chain is used (default: CHINAVO_DSS2 -> DSS).

Usage:
  python cutout.py ZTF19aadolpe_difference_photometry
  python cutout.py --all
  python cutout.py --all --survey DSS --size 400
  python cutout.py ZTF19aadolpe --force
  python cutout.py --selftest

Output: sources/{source_id}/cutout.png
"""

import sys, os, re, time, argparse, urllib.request, urllib.error
from pathlib import Path

import config

# ── Survey URL templates (single-request services) ──────────
SURVEY_URLS = {
    "SDSS": (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        "?ra={ra}&dec={dec}&scale={scale}&width={size}&height={size}&opt=G"
    ),
    "DSS": (
        "https://archive.stsci.edu/cgi-bin/dss_search"
        "?v=poss2ukstu_red&r={ra}&d={dec}&e=J2000&h={size_arcmin}&w={size_arcmin}&f=gif"
    ),
}

# ── HiPS surveys (tiled: Norder{N}/Dir{D}/Npix{P}.jpg) ──────
# Each tile is 512x512 HEALPix cell values at order (N + PIXEL_SHIFT).
HIPS_SURVEYS = {
    "CHINAVO_DSS2": {
        "base": os.environ.get("CHINAVO_HIPS_BASE",
                               "https://hips.china-vo.org/m/CDS_P_DSS2_color"),
        "order": 9,        # deepest order advertised in the HiPS properties
        "pixel_shift": 9,  # 2^9 = 512 pixels per tile edge
        "label": "China-VO HiPS CDS/P/DSS2/color",
    },
}

DEFAULT_FALLBACKS = ["CHINAVO_DSS2", "DSS"]

# Set by download_cutout(): which survey actually produced the last image.
last_survey = None


def _fetch(url, timeout=60, retries=3, pause=2.0):
    """GET url → bytes, with retries. Raises last exception on total failure."""
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            # 404 = position outside footprint: retrying cannot help
            if e.code == 404:
                raise
            last = e
        except Exception as e:
            last = e
        if i < retries - 1:
            time.sleep(pause * (i + 1))
    raise last


def hmsdms_to_deg(radec_str):
    """Parse 'HH:MM:SS.S ±DD:MM:SS.S' → (ra_deg, dec_deg)."""
    parts = radec_str.strip().split()
    if len(parts) != 2:
        return None, None
    try:
        ra_s, dec_s = parts[0], parts[1]
        h, m, s = ra_s.split(":")
        ra_deg = (float(h) + float(m) / 60 + float(s) / 3600) * 15
        sign = -1 if dec_s.startswith("-") else 1
        d_parts = dec_s.lstrip("+-").split(":")
        dec_deg = sign * (float(d_parts[0]) + float(d_parts[1]) / 60 + float(d_parts[2]) / 3600)
        return ra_deg, dec_deg
    except (ValueError, IndexError):
        return None, None


# ══════════════════════════════════════════════════════════
# HiPS tile mosaic (China-VO)
# ══════════════════════════════════════════════════════════
def _hips_morton_xy(local, shift):
    """Local sub-pixel index → (px, py) inside the 2^shift × 2^shift tile.

    HiPS tiles store HEALPix NESTED cell values; the in-tile layout is the
    Morton (Z-order) interleave with y on the even bits and x on the odd bits.
    Verified against SDSS for the same field: cross-correlation 0.80, offset 0.
    """
    import numpy as np
    px = np.zeros_like(local)
    py = np.zeros_like(local)
    for i in range(shift):
        py |= ((local >> (2 * i)) & 1) << i
        px |= ((local >> (2 * i + 1)) & 1) << i
    return px.astype(np.int64), py.astype(np.int64)


def download_cutout_hips(ra_deg, dec_deg, out_path, survey="CHINAVO_DSS2",
                         size=300, scale=0.4, timeout=60):
    """Build a cutout by mosaicking China-VO HiPS tiles. Returns True on success.

    Sampling: the sky area requested (size × scale arcsec) is resampled at the
    tile's native resolution, then Lanczos-resized to (size, size).
    """
    meta = HIPS_SURVEYS.get(survey)
    if meta is None:
        print(f"  [error] Unknown HiPS survey: {survey}")
        return False

    try:
        import numpy as np
        from PIL import Image
        from astropy_healpix import HEALPix
        import astropy.units as u
    except ImportError as e:
        print(f"  [error] HiPS cutout needs numpy + pillow + astropy-healpix ({e})")
        return False

    base, order, shift = meta["base"], meta["order"], meta["pixel_shift"]
    nside_p = 2 ** order
    nside_s = 2 ** (order + shift)
    hp = HEALPix(nside=nside_s, order='nested', frame='icrs')

    native_as = hp.pixel_resolution.to_value(u.arcsec)
    fov_as = size * scale
    n_nat = max(8, int(round(fov_as / native_as)))

    # sky grid centred on the target, at native sampling
    ii, jj = np.meshgrid(np.arange(n_nat), np.arange(n_nat), indexing="xy")
    d_ra = (ii - (n_nat - 1) / 2.0) * (native_as / 3600.0) / np.cos(np.deg2rad(dec_deg))
    d_dec = -(jj - (n_nat - 1) / 2.0) * (native_as / 3600.0)
    ra_g = ra_deg + d_ra
    dec_g = dec_deg + d_dec

    sub = hp.lonlat_to_healpix(ra_g * u.deg, dec_g * u.deg)
    parent = sub >> (2 * shift)
    local = sub & ((1 << (2 * shift)) - 1)
    px, py = _hips_morton_xy(local, shift)

    img = np.zeros((n_nat, n_nat), dtype=np.float32)
    filled = np.zeros((n_nat, n_nat), dtype=bool)

    for p in sorted(int(x) for x in np.unique(parent)):
        url = f"{base}/Norder{order}/Dir{(p // 10000) * 10000}/Npix{p}.jpg"
        try:
            raw = _fetch(url, timeout=timeout, retries=2)
        except Exception as e:
            print(f"  [warn] HiPS tile {p} unavailable ({str(e)[:60]})")
            continue
        import io
        tile = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.float32)
        th, tw = tile.shape
        m = (parent == p) & (px >= 0) & (px < tw) & (py >= 0) & (py < th)
        if not m.any():
            continue
        img[m] = tile[py[m], px[m]]
        filled |= m

    cover = filled.mean()
    if cover < 0.05:
        print(f"  [error] HiPS coverage too low ({cover:.0%})")
        return False

    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="L")
    out = out.resize((size, size), Image.LANCZOS)
    out.save(out_path, format="PNG")
    print(f"  [info] HiPS {survey}: order {order}, native {native_as:.2f}\"/px, "
          f"coverage {cover:.0%}")
    return True


# ══════════════════════════════════════════════════════════
# Single-URL surveys (SDSS / DSS)
# ══════════════════════════════════════════════════════════
def _download_single(ra_deg, dec_deg, out_path, survey, size, scale, timeout):
    tpl = SURVEY_URLS.get(survey)
    if tpl is None:
        print(f"  [error] Unknown survey: {survey}")
        return False
    size_arcmin = round(size * scale / 60.0, 2)
    url = tpl.format(ra=ra_deg, dec=dec_deg, scale=scale,
                     size=size, size_arcmin=size_arcmin)
    data = _fetch(url, timeout=timeout, retries=3)
    if len(data) < 500:
        print(f"  [error] {survey} returned {len(data)} bytes (too small)")
        return False
    with open(out_path, "wb") as f:
        f.write(data)
    return True


def _survey_ok(out_path):
    """Reject blank/placeholder images."""
    try:
        import numpy as np
        from PIL import Image
        a = np.asarray(Image.open(out_path).convert("L"), dtype=float)
        return a.size > 0 and a.std() > 1.0
    except Exception:
        # unreadable by PIL (e.g. GIF from DSS): fall back to size check only
        return Path(out_path).exists() and Path(out_path).stat().st_size > 500


def download_cutout(ra_deg, dec_deg, out_path, survey="SDSS", size=300, scale=0.4,
                    timeout=60, fallbacks=None):
    """Download a cutout, trying `survey` then `fallbacks`. Returns True on success."""
    global last_survey
    chain = [survey]
    if fallbacks is None:
        fallbacks = [s for s in DEFAULT_FALLBACKS if s != survey]
    chain += [s for s in fallbacks if s != survey]

    for name in chain:
        try:
            if name in HIPS_SURVEYS:
                ok = download_cutout_hips(ra_deg, dec_deg, out_path, survey=name,
                                          size=size, scale=scale, timeout=timeout)
            else:
                ok = _download_single(ra_deg, dec_deg, out_path, name, size, scale, timeout)
        except urllib.error.HTTPError as e:
            msg = e.reason if isinstance(e.reason, str) else str(e.reason)
            print(f"  [{name}] HTTP {e.code}: {msg[:80]}")
            ok = False
        except Exception as e:
            print(f"  [{name}] failed: {str(e)[:100]}")
            ok = False

        if ok and _survey_ok(out_path):
            last_survey = name
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            return True
        if name != chain[-1]:
            print(f"  [{name}] unusable → trying {chain[chain.index(name) + 1]}")
    return False


def process_one(source_id, survey="SDSS", size=300, scale=0.4, force=False, fallbacks=None):
    """Download cutout for a single source."""
    src_dir = config.SOURCES_DIR / source_id
    if not src_dir.is_dir():
        print(f"  [error] {source_id} - no source directory")
        return False

    radec_file = src_dir / "radec.txt"
    if not radec_file.exists():
        print(f"  [error] {source_id} - no radec.txt (run extract_radec.py first)")
        return False

    out_path = src_dir / "cutout.png"
    if out_path.exists() and not force:
        print(f"  [skip] {source_id} - cutout.png exists (use --force to overwrite)")
        return None

    content = radec_file.read_text().strip()
    if content == "unknown":
        print(f"  [skip] {source_id} - radec unknown")
        return False

    ra_deg, dec_deg = hmsdms_to_deg(content)
    if ra_deg is None:
        print(f"  [error] {source_id} - cannot parse radec: {content}")
        return False

    success = download_cutout(ra_deg, dec_deg, out_path, survey=survey,
                              size=size, scale=scale, fallbacks=fallbacks)
    if success:
        print(f"  [done] {source_id} → cutout.png ({last_survey} {size}px)")
    else:
        print(f"  [fail] {source_id} - all surveys failed")
    return success


def process_all(survey="SDSS", size=300, scale=0.4, force=False, max_files=None,
                fallbacks=None):
    """Download cutouts for all sources with valid radec.txt."""
    if not config.INDEX_FILE.exists():
        print("No index.json found")
        return

    import json
    with open(config.INDEX_FILE) as f:
        idx = json.load(f)

    sources = sorted(idx.keys())
    if max_files:
        sources = sources[:max_files]

    ok, skipped, failed = 0, 0, 0
    for i, source_id in enumerate(sources):
        result = process_one(source_id, survey=survey, size=size, scale=scale,
                             force=force, fallbacks=fallbacks)
        if result is None:
            skipped += 1
        elif result:
            ok += 1
        else:
            failed += 1
        if (i + 1) % 20 == 0:
            print(f"  ... {i + 1}/{len(sources)} (ok={ok} skip={skipped} fail={failed})")

    print(f"\nDone: {ok} ok, {skipped} skipped, {failed} failed (total {len(sources)})")


def selftest(ra=187.7059, dec=12.3911):
    """Check every configured cutout service and report size/brightness."""
    import numpy as np
    from PIL import Image
    import io, tempfile

    print(f"selftest at ra={ra} dec={dec}\n")
    for name in list(SURVEY_URLS) + list(HIPS_SURVEYS):
        tmp = Path(tempfile.mkdtemp()) / "t.jpg"
        t0 = time.time()
        try:
            if name in HIPS_SURVEYS:
                ok = download_cutout_hips(ra, dec, tmp, survey=name, size=300, scale=0.4)
            else:
                ok = _download_single(ra, dec, tmp, name, 300, 0.4, 60)
            if ok:
                a = np.asarray(Image.open(tmp).convert("L"), dtype=float)
                print(f"[{name}] OK  {a.shape}  mean={a.mean():.1f} std={a.std():.1f} "
                      f"({time.time() - t0:.1f}s)")
            else:
                print(f"[{name}] FAILED")
        except Exception as e:
            print(f"[{name}] FAIL {type(e).__name__}: {str(e)[:120]}")


def main():
    parser = argparse.ArgumentParser(
        description="cutout.py - download sky survey cutout images from radec.txt")
    parser.add_argument("source_id", nargs="?", help="Source ID (omit for --all)")
    parser.add_argument("--all", action="store_true", help="Process all sources in index.json")
    parser.add_argument("--survey", default="SDSS",
                        choices=list(SURVEY_URLS.keys()) + list(HIPS_SURVEYS.keys()),
                        help="Sky survey (default: SDSS)")
    parser.add_argument("--size", type=int, default=300,
                        help="Image size in pixels (default: 300)")
    parser.add_argument("--scale", type=float, default=0.4,
                        help="Pixel scale in arcsec/pixel (default: 0.4)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing cutout.png")
    parser.add_argument("--max", type=int,
                        help="Max sources in --all mode")
    parser.add_argument("--no-fallback", action="store_true",
                        help="Only try --survey, do not fall back to other surveys")
    parser.add_argument("--selftest", action="store_true",
                        help="Probe all configured cutout services and exit")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return
    fallbacks = [] if args.no_fallback else None
    if args.all:
        process_all(survey=args.survey, size=args.size, scale=args.scale,
                    force=args.force, max_files=args.max, fallbacks=fallbacks)
    elif args.source_id:
        process_one(args.source_id, survey=args.survey, size=args.size,
                    scale=args.scale, force=args.force, fallbacks=fallbacks)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
