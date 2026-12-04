#!/usr/bin/env python3
"""Night-side test: render the night side with a virtual day-side sun.

The L1 field is not changed.  The same L2 forward operator is run twice:
  1. actual sun at 05:00 UTC -> the scene is on the night side, R = 0 (black);
  2. virtual local-noon sun   -> every pixel gets a day-side solar geometry.
The daytime ABI C02 image is kept as the reference for both runs.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import ensure_dir, save_json
from l2_rt import run_l2
from l3_instrument import run_l3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--abi-c02", default="")
    p.add_argument("--time", default="2026-11-22T05:00:00Z",
                   help="L1/L2 time; the scene is on the night side")
    p.add_argument("--ref-time", default="2026-11-22T17:00:21Z",
                   help="ABI C02 daytime reference time")
    p.add_argument("--out", default="out")
    p.add_argument("--lat0", type=float, default=-5.0)
    p.add_argument("--lat1", type=float, default=25.0)
    p.add_argument("--lon0", type=float, default=-65.0)
    p.add_argument("--lon1", type=float, default=-35.0)
    return p.parse_args()


def main():
    a = parse_args()
    out = ensure_dir(a.out)
    base = dict(
        data_dir="data",
        abi_l2_dir="data", abi_c02=a.abi_c02,
        lat0=a.lat0, lat1=a.lat1, lon0=a.lon0, lon1=a.lon1,
        time=a.time, ref_time=a.ref_time,
    )

    tmp_actual = Path(a.out) / "_night_actual"
    tmp_day = Path(a.out) / "_night_dayfill"

    actual = dict(base, out=str(tmp_actual), sun_mode="actual")
    run_l2(actual)
    m_actual = run_l3(actual)

    day = dict(base, out=str(tmp_day), sun_mode="local_noon")
    run_l2(day)
    m_day = run_l3(day)

    copies = [
        (tmp_actual / "l3_nadir.png", "night_actual.png"),
        (tmp_day / "l3_nadir.png", "night_dayfill.png"),
        (tmp_day / "l3_oblique.png", "night_dayfill_oblique.png"),
        (tmp_day / "l3_compare_abi.png", "night_compare.png"),
        (tmp_day / "l3_psd.png", "night_psd.png"),
    ]
    copied = []
    for src, dst in copies:
        if Path(src).exists():
            shutil.copy(src, out / dst)
            copied.append(dst)

    save_json(out / "night_metrics.json",
              {"time_night": a.time, "ref_time": a.ref_time,
               "actual_sun": m_actual, "local_noon": m_day})

    lines = [
        "# Night-side test: day-side radiation on the night side",
        "",
        f"- L1 field: the same GCC day scene (unchanged); L2 time `{a.time}`",
        f"- ABI reference: daytime C02 at `{a.ref_time}`",
        "",
        "## Actual sun (control)",
        "",
        f"- R p50 / p95: {m_actual.get('R_p50', 0):.4f} / "
        f"{m_actual.get('R_p95', 0):.4f}",
        f"- correlation vs daytime ABI: {m_actual.get('corr', float('nan')):.3f}",
        "",
        "## Virtual local-noon sun",
        "",
        f"- R p50 / p95: {m_day.get('R_p50', 0):.4f} / "
        f"{m_day.get('R_p95', 0):.4f}",
        f"- correlation vs daytime ABI: {m_day.get('corr', float('nan')):.3f}",
        "",
        "Only the sun direction changed. Cloud optical depth, cloud height,",
        "particle size, phase, surface and the L2/L3 operators are identical,",
        "so any visible texture is the same observed GCC cloud field. No",
        "texture is synthesised to fill the night side.",
    ]
    (out / "night_report.md").write_text("\n".join(lines), encoding="utf-8")
    for d in (tmp_actual, tmp_day):
        shutil.rmtree(d, ignore_errors=True)
    print("[night] wrote", ", ".join(copied))


if __name__ == "__main__":
    main()
