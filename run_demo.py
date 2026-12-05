#!/usr/bin/env python3
"""polar-plus-v2 demo: L1 field -> L2 radiance -> L3 instrument.

Run locally:
  python run_demo.py --source abi_l2 --abi-l2-dir data \
      --abi-c02 data/OR_ABI-L1b-RadF-M6C02_G19_...nc \
      --out out --lat0 -5 --lat1 25 --lon0 -65 --lon1 -35 \
      --time 2026-11-22T17:00:21Z

Run with GCC (the intended product path):
  python run_demo.py --source gcc --gcc data/gcc.nc ...

The three stages are separate modules and separate files on disk; this script
only orchestrates them and writes the human-readable report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import GCC_URL, ensure_dir, save_json
from l1_field import build_l1
from l2_rt import run_l2
from l3_instrument import run_l3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["gcc", "abi_l2"], default="gcc")
    p.add_argument("--gcc", default=GCC_URL,
                   help="local GCC .nc path or HTTP URL (remote = range reads)")
    p.add_argument("--abi-l2-dir", default="data")
    p.add_argument("--abi-c02", default="")
    p.add_argument("--out", default="out")
    p.add_argument("--lat0", type=float, default=-5.0)
    p.add_argument("--lat1", type=float, default=25.0)
    p.add_argument("--lon0", type=float, default=-65.0)
    p.add_argument("--lon1", type=float, default=-35.0)
    p.add_argument("--time", default="2026-11-22T17:00:21Z")
    p.add_argument("--ref-time", default="",
                   help="time for the ABI reference (default: --time)")
    p.add_argument("--sun-mode", choices=["actual", "local_noon", "moon"],
                   default="actual",
                   help="actual sun, actual Moon (night light), or a virtual "
                        "local-noon sun for the night-as-day test")
    p.add_argument("--stride", type=int, default=1,
                   help="GCC pixel stride: 1=3 km, 3=9 km (hemisphere demo)")
    p.add_argument("--nxy", type=int, default=1080,
                   help="fallback ABI L2 grid size (GCC uses its own 3 km grid)")
    p.add_argument("--stretch", choices=["reinhard", "asinh", "log", "linear"],
                   default="reinhard",
                   help="L3 display response (night: asinh or log)")
    p.add_argument("--black", type=float, default=None,
                   help="L3 black point in reflectance (default: auto for night)")
    p.add_argument("--white", type=float, default=None,
                   help="L3 white point in reflectance (default: auto for night)")
    p.add_argument("--psf", type=float, default=0.6,
                   help="L3 Gaussian PSF sigma in pixels")
    p.add_argument("--views", choices=["both", "nadir"], default="both",
                   help="nadir only saves time/memory for tiled night renders")
    return p.parse_args()


def write_report(cfg, l1, l2, l3):
    out = Path(cfg["out"])
    lines = []
    lines.append("# polar-plus-v2 demo report")
    lines.append("")
    lines.append(f"- scene time: `{cfg['time']}`")
    lines.append(f"- sun mode: `{cfg.get('sun_mode', 'actual')}`")
    lines.append(f"- region: lat {cfg['lat0']}..{cfg['lat1']}, "
                 f"lon {cfg['lon0']}..{cfg['lon1']}")
    lines.append(f"- L1 source: `{l1.get('source')}`")
    lines.append(f"- grid: {l1.get('grid')} x {l1.get('nz')} layers "
                 f"(dz={l1.get('dz_km')} km)")
    lines.append("")
    lines.append("## L1 -- 3-D cloud field")
    lines.append("")
    lines.append(f"- cloud fraction: {l1.get('cloud_fraction', 0):.3f}")
    lines.append(f"- column tau p50 / p95: {l1.get('tau_p50', 0):.2f} / "
                 f"{l1.get('tau_p95', 0):.2f}")
    lines.append(f"- cloud top p50 / p95: {l1.get('cth_p50', 0):.2f} / "
                 f"{l1.get('cth_p95', 0):.2f} km")
    lines.append(f"- effective radius p50: {l1.get('reff_p50', 0):.1f} um; "
                 f"ice fraction {l1.get('ice_fraction', 0):.3f}")
    rs = (l1.get("provenance") or {}).get("range_stats")
    if rs:
        lines.append(f"- GCC data fetched: **{rs['requested_bytes']/1e6:.1f} MB** "
                     f"in {rs['block_reads']} range block reads "
                     f"(full granule is 1.42 GB)")
    vf = (l1.get("provenance") or {}).get("valid_frac")
    if vf:
        lines.append("- GCC valid fraction: " + ", ".join(
            f"{k}={v:.2f}" for k, v in vf.items()))
    lines.append("")
    lines.append("## L2 -- forward operator")
    lines.append("")
    lines.append(f"- nadir reflectance p50 / p95: {l2.get('R_nadir_p50', 0):.3f} / "
                 f"{l2.get('R_nadir_p95', 0):.3f}")
    lines.append(f"- single-scattering share: {l2.get('R_single_share', 0):.3f}; "
                 f"two-stream diffuse share: {l2.get('R_diffuse_share', 0):.3f}")
    lines.append(f"- surface: {l2.get('surface_albedo')} "
                 f"({l2.get('surface_note')})")
    lines.append("")
    lines.append("## L3 -- instrument and comparison")
    lines.append("")
    lines.append(f"- stretch `{l3.get('stretch')}`; black/white "
                 f"{l3.get('black_point'):.4f}/{l3.get('white_point'):.4f}; "
                 f"PSF sigma {l3.get('psf_sigma_px')} px; "
                 f"grid dx ~ {l3.get('dx_km_approx', 0):.2f} km")
    if "corr" in l3:
        lines.append(f"- Pearson r vs ABI C02: **{l3['corr']:.3f}**; "
                     f"RMSE {l3['rmse']:.3f}; bias {l3['bias']:+.3f}")
        for k in ("hp_corr_3km", "hp_corr_6km", "hp_corr_12km", "hp_corr_24km"):
            if k in l3:
                lines.append(f"- {k}: {l3[k]:.3f}")
    else:
        lines.append("- ABI comparison not available (reference file missing)")
    lines.append("")
    lines.append("## What this is and is not")
    lines.append("")
    lines.append("- The L1 column optical depth is the observation; the vertical "
                 "arrangement inside the column is a stated model (truncated "
                 "Gaussian centred on the retrieved effective height).")
    lines.append("- L2 is single scattering + a two-stream diffuse term + a "
                 "Lambertian surface. It is not a full 3-D multiple-scattering "
                 "solver; gas absorption, polarisation and spherical geometry "
                 "are not modelled.")
    lines.append("- The ABI C02 0.5 km image is used as a reference/gate, not as "
                 "a runtime texture.")
    lines.append("- The surface albedo is a constant 0.12; no land/sea mask in "
                 "this demo, so land/sea contrast is approximated.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    for name in ("l1_tau.png", "l1_cth.png", "l1_cross_section.png",
                 "l2_nadir.png", "l2_oblique.png", "l2_components.png",
                 "l3_nadir.png", "l3_oblique.png", "l3_compare_abi.png",
                 "l3_psd.png", "l3_anaglyph.png"):
        if (out / name).exists():
            lines.append(f"- `{name}`")
    lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    cfg = vars(args)
    ensure_dir(cfg["out"])
    print(f"[demo] source={cfg['source']} region={cfg['lat0']}..{cfg['lat1']},"
          f"{cfg['lon0']}..{cfg['lon1']} time={cfg['time']}")
    l1 = build_l1(cfg)
    l2 = run_l2(cfg)
    l3 = run_l3(cfg)
    save_json(Path(cfg["out"]) / "demo_manifest.json",
              {"cfg": {k: str(v) for k, v in cfg.items()},
               "l1": l1, "l2": l2, "l3": l3})
    write_report(cfg, l1, l2, l3)
    print("[demo] done; see out/report.md")


if __name__ == "__main__":
    main()
