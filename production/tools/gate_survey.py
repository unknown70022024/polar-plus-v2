"""tools/gate_survey.py -- measure the completeness gate on real files, cheaply.

The gate's thresholds are placeholders until this has been run: the v1 pipeline
learned that a threshold has to sit in a measured gap, not at a round number,
and that a gate which measures the wrong thing rejects good files while
accepting bad ones.

Only two variables decide the verdict (phase and optical depth), and only the
band |lat| < REPAIRABLE_LAT counts.  So this reads a contiguous third of the
globe -- one HDF5 chunk row, 2160 rows of latitude, every longitude, both
variables -- which for a GCC file is ~60 MB instead of 1.4 GB.  HDF5 chunks are
2160x4320, so anything smaller would cost the same bytes for fewer rows.

That is a sample of the gated band, not all of it.  It is large (28 % of the
globe, spanning 60 deg of latitude), it is the equatorward third where the gate
actually scores, and every file is measured the same way, so the distribution
it produces is the thing the threshold is chosen from.

    python tools/gate_survey.py --day 2026-12-05 --day 2026-12-06 --max 24
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ppv2 import fetch, health, reader  # noqa: E402

UTC = timezone.utc
GATE_VARS = ("cloud_phase", "cloud_optical_depth")
CLOUD_PHASES = (1, 2, 3, 5, 6, 7)


def sample_rows(h, n_rows: int) -> tuple:
    """The row range one chunk row covers, preferring the equatorward third."""
    chunks = h["cloud_phase"].chunks
    height = int(chunks[1]) if chunks else n_rows // 3
    n_chunks = max(1, n_rows // height)
    k = min(1, n_chunks - 1) if n_chunks > 2 else 0     # middle chunk row
    return k * height, min(n_rows, (k + 1) * height)


def measure(src: str, log=lambda *a, **k: None) -> dict:
    """Invalid fraction of the two gate variables over the sampled rows."""
    from common import decode_gcc, GCC_SPEC

    with reader.open_source(src, log=log) as (h, lat, lon):
        y0, y1 = sample_rows(h, lat.size)
        out = {"rows": [int(y0), int(y1)], "lat": [float(lat[y0]), float(lat[y1 - 1])]}
        planes = {}
        for name in GATE_VARS:
            scale, fill, lo, hi = GCC_SPEC[name]
            planes[name] = decode_gcc(h[name][0, y0:y1, :], scale, fill, lo, hi)
    phase, tau = planes["cloud_phase"], planes["cloud_optical_depth"]
    is_cloud = np.isin(np.nan_to_num(phase, nan=-1.0), CLOUD_PHASES)

    # Area weights from the full grid, then restricted to the rows we read --
    # the same definition as health.VariableHealth.unfillable_pct, evaluated on
    # the sample instead of the whole file.
    w_all = health.row_area_weights(lat_size := 6480)
    w = w_all[y0:y1]
    gate = health.unfillable_row_mask(lat_size)[y0:y1]
    for name, mask in (("phase", ~np.isfinite(phase)),
                       ("tau", is_cloud & ~np.isfinite(tau))):
        frac = mask.mean(axis=1)
        sel = gate
        if sel.sum() == 0:
            out[name] = float("nan")
            continue
        out[name] = float((frac[sel] * w[sel]).sum() / w[sel].sum() * 100.0)
        out[name + "_worst_row_pct"] = float(frac[sel].max() * 100.0)
    out["cloud_frac"] = float(is_cloud.mean())
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--day", action="append", default=[],
                   help="UTC day to survey, e.g. 2026-12-05 (repeatable)")
    p.add_argument("--max", type=int, default=24)
    p.add_argument("--min-age-hours", type=int, default=2)
    p.add_argument("--local", action="append", default=[],
                   help="also measure a local .nc file (full gated band)")
    p.add_argument("--threshold", type=float, default=None,
                   help="current tau threshold, printed for comparison")
    a = p.parse_args(argv)

    days = [datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=UTC) for d in a.day]
    if not days:
        now = datetime.now(UTC)
        days = [now.replace(hour=0, minute=0, second=0, microsecond=0)]

    found = []
    for day in days:
        for hh in (fetch.list_day(day) or []):
            found.append(day.replace(hour=hh))
    found.sort()
    if a.min_age_hours:
        cut = datetime.now(UTC) - timedelta(hours=a.min_age_hours)
        found = [t for t in found if t < cut]
    found = found[-a.max:]

    local = sorted(a.local)
    print(f"调查 {len(found)} 个远端文件 + {len(local)} 个本地文件"
          f"（{found[0]:%Y-%m-%d %H}Z .. {found[-1]:%Y-%m-%d %H}Z）" if found else "没有候选")
    print(f"{'文件':<22} {'纬带':<14} {'云量':>6} {'phase%':>8} {'tau%':>8}"
          f" {'最差行%':>8}")
    rows = []
    for t in found:
        url = fetch.url_for(t)
        try:
            m = measure(url)
        except Exception as exc:                        # noqa: BLE001 - defensive
            print(f"{t:%Y%m%d_%H%M} 读取失败: {exc}")
            continue
        m["stamp"] = t.strftime("%Y%m%d_%H%M")
        rows.append(m)
        print(f"{m['stamp']:<22} {m['lat'][0]:+6.1f}..{m['lat'][1]:+6.1f}"
              f" {m['cloud_frac']:6.3f} {m['phase']:8.3f} {m['tau']:8.3f}"
              f" {m.get('tau_worst_row_pct', 0):8.1f}")

    for path in local:
        try:
            m = measure(path)
        except Exception as exc:                        # noqa: BLE001 - defensive
            print(f"{path} 读取失败: {exc}")
            continue
        m["stamp"] = Path(path).stem
        rows.append(m)
        print(f"{m['stamp']:<22} {m['lat'][0]:+6.1f}..{m['lat'][1]:+6.1f}"
              f" {m['cloud_frac']:6.3f} {m['phase']:8.3f} {m['tau']:8.3f}"
              f" {m.get('tau_worst_row_pct', 0):8.1f}")

    if rows:
        tau = np.array([r["tau"] for r in rows])
        print(f"\ntau 不可修复缺失：最小 {tau.min():.3f}%  中位 {np.median(tau):.3f}%"
              f"  最大 {tau.max():.3f}%  （{len(tau)} 个文件）")
        if a.threshold is not None:
            over = int((tau > a.threshold).sum())
            print(f"当前阈值 {a.threshold}% 会拒绝 {over}/{len(tau)} 个文件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
