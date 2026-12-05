#!/usr/bin/env python3
"""Tiled 3 km night-side render: L1 -> L2 -> L3, one tile at a time.

The 9 km hemisphere of the first demo threw away two thirds of the GCC grid:
GCC v2a is a 1/36 deg (~3 km) product, and `stride=3` averaged 3x3 blocks
before any physics ran.  This script keeps the native 3 km grid and walks the
scene in tiles so the 41-layer extinction volume never has to exist for the
whole hemisphere at once.

Everything physical stays in L1/L2/L3:
  L1  read_gcc_window -> l1_arrays  (observed COD/CTH/CBH/CEH/reff/phase)
  L2  _rt             (3-D single scattering + two-stream + 3-D shadow)
  L3  instrument      (PSF, one global exposure, display response)

Only the display response is new: `asinh`/`log` keep simultaneous contrast in
thin and thick cloud instead of Reinhard clipping the bright end.  The night
mask uses the *actual* Sun, so the terminator is where the Sun really is even
when the render is lit by a virtual local-noon sun (the night-as-day test).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from common import (GCC_URL, ensure_dir, gcc_region_indices, lunar_geometry,
                    open_gcc, parse_time, read_gcc_window, save_json,
                    solar_geometry, subsolar_point)
from l1_field import Z, l1_arrays
from l2_rt import _rt
from l3_instrument import instrument

GCC_VARS = ["cloud_top_height", "cloud_bottom_height", "cloud_eff_height",
            "cloud_optical_depth", "cloud_eff_particle_size", "cloud_phase"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gcc", default=GCC_URL,
                   help="local GCC .nc (strongly preferred for tiling) or URL")
    p.add_argument("--out", default="out_night")
    p.add_argument("--lat0", type=float, default=-90.0)
    p.add_argument("--lat1", type=float, default=90.0)
    p.add_argument("--lon0", type=float, default=10.0)
    p.add_argument("--lon1", type=float, default=180.0)
    p.add_argument("--time", default="2026-11-22T17:00:00Z")
    p.add_argument("--tile", type=float, default=30.0,
                   help="tile size in degrees (30 -> 1080 px at 3 km)")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--sun-mode", choices=["local_noon", "moon", "actual"],
                   default="local_noon")
    p.add_argument("--stretch",
                   choices=["asinh", "log", "loglinear", "linear", "reinhard"],
                   default="loglinear")
    p.add_argument("--white", type=float, default=0.95)
    p.add_argument("--black", type=float, default=0.02)
    p.add_argument("--knee", type=float, default=0.35,
                   help="loglinear: reflectance where the log part hands over "
                        "to the linear part")
    p.add_argument("--knee-frac", type=float, default=0.55,
                   help="loglinear: fraction of the display range below the knee")
    p.add_argument("--shoulder", type=float, default=0.0,
                   help="soft highlight knee in display units; 0 disables")
    p.add_argument("--a-surf", type=float, default=0.03,
                   help="Lambertian surface albedo for the night render "
                        "(daytime gate keeps 0.12).  Kept dark because the "
                        "night hemisphere has no land/sea/snow mask: at 0.08 "
                        "a clear pixel reflects as much as thin cloud and the "
                        "whole scene reads grey.")
    p.add_argument("--gamma", type=float, default=1.3,
                   help="midtone lift for the 8-bit log response")
    p.add_argument("--psf", type=float, default=0.6)
    p.add_argument("--no-night-mask", action="store_true",
                   help="render the full rectangle, including the day side")
    p.add_argument("--max-tiles", type=int, default=0,
                   help="debug: stop after N tiles (0 = all)")
    return p.parse_args()


def light_field(lat, lon, time, mode):
    """Return (mu0, east, north) for one tile."""
    LON, LAT = np.meshgrid(lon, lat)
    if mode == "local_noon":
        decl, _ = subsolar_point(time)
        d = np.radians(LAT - decl)
        mu0 = np.clip(np.cos(d), 0.12, 1.0).astype(np.float32)
        north = (-np.sqrt(np.maximum(1.0 - mu0 ** 2, 0.0)) *
                 np.sign(LAT - decl)).astype(np.float32)
        east = np.zeros_like(mu0)
    elif mode == "moon":
        mu0, east, north, _, _ = lunar_geometry(LAT, LON, time)
        mu0 = mu0.astype(np.float32)
        east = east.astype(np.float32)
        north = north.astype(np.float32)
    else:
        mu0, east, north, _ = solar_geometry(LAT, LON, tscene)
        mu0 = mu0.astype(np.float32)
        east = east.astype(np.float32)
        north = north.astype(np.float32)
    return mu0, east, north


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def main():
    args = parse_args()
    out = ensure_dir(args.out)
    tscene = parse_time(args.time)
    stride = max(1, int(args.stride))
    tile_px = max(64, int(round(args.tile * 36.0 / stride)))
    px_km = 111.32 * 360.0 / 12960.0 * stride

    t_open = time.time()
    h, owner = open_gcc(args.gcc)
    print(f"[tiles] open {time.time()-t_open:.1f}s -> {args.gcc}")
    try:
        lat_all = np.asarray(h["lat"][:], dtype=np.float32)
        lon_all = np.asarray(h["lon"][:], dtype=np.float32)
        y0, y1, x0, x1 = gcc_region_indices(lat_all, lon_all,
                                            args.lat0, args.lat1,
                                            args.lon0, args.lon1)
        ny = len(range(y0, y1, stride))
        nx = len(range(x0, x1, stride))
        print(f"[tiles] region rows {y0}:{y1} cols {x0}:{x1} -> {ny}x{nx} px "
              f"({px_km:.2f} km, {ny*nx/1e6:.1f} Mpx)")

        R = np.full((ny, nx), np.nan, np.float32)
        TAU = np.full((ny, nx), np.nan, np.float16)
        CTH = np.full((ny, nx), np.nan, np.float16)
        n_tiles = 0
        t_start = time.time()
        for yy in range(y0, y1, tile_px):
            yb = min(yy + tile_px, y1)
            for xx in range(x0, x1, tile_px):
                xb = min(xx + tile_px, x1)
                t0 = time.time()
                fields = read_gcc_window(h, yy, yb, xx, xb, GCC_VARS,
                                         stride, log=lambda *a: None)
                fields["lat"] = lat_all[yy:yb:stride]
                fields["lon"] = lon_all[xx:xb:stride]
                fields["source"] = "gcc"
                arr = l1_arrays(fields, {"lat0": args.lat0, "lat1": args.lat1,
                                         "lon0": args.lon0, "lon1": args.lon1,
                                         "time": args.time})
                mu0, east, north = light_field(arr["lat"], arr["lon"], tscene,
                                               args.sun_mode)
                l1 = {"ext": arr["ext"], "tau_col": arr["tau"], "g": arr["g"],
                      "ssa": arr["ssa"], "z": Z, "ceh": arr["ceh"],
                      "cth": arr["cth"], "lat": arr["lat"], "lon": arr["lon"]}
                rt = _rt(l1, mu0, east, north, 0.0, 0.0, log=lambda *a: None,
                         a_surf=args.a_surf)
                iy = yy - y0; ix = xx - x0
                ty = len(range(yy, yb, stride)); tx = len(range(xx, xb, stride))
                R[iy:iy + ty, ix:ix + tx] = rt["R"]
                TAU[iy:iy + ty, ix:ix + tx] = arr["tau"]
                CTH[iy:iy + ty, ix:ix + tx] = arr["cth"]
                n_tiles += 1
                print(f"[tiles] {n_tiles:3d} lat {lat_all[yy]:6.1f}..{lat_all[yb-1]:6.1f} "
                      f"lon {lon_all[xx]:6.1f}..{lon_all[xb-1]:6.1f} "
                      f"cf={float((arr['tau']>0.05).mean()):.2f} "
                      f"{time.time()-t0:5.1f}s")
                del fields, arr, l1, rt
                if args.max_tiles and n_tiles >= args.max_tiles:
                    break
            if args.max_tiles and n_tiles >= args.max_tiles:
                break

        lat = lat_all[y0:y1:stride]
        lon = lon_all[x0:x1:stride]
        valid = np.isfinite(R) & (R > 0)
        print(f"[tiles] done {n_tiles} tiles in {time.time()-t_start:.0f}s; "
              f"R p50/p95={np.nanpercentile(R[valid],50):.3f}/"
              f"{np.nanpercentile(R[valid],95):.3f}")

        img = instrument(R, white=args.white, black=args.black,
                         stretch=args.stretch, psf=args.psf,
                         gamma=args.gamma,
                         knee=args.knee, knee_frac=args.knee_frac,
                         shoulder=args.shoulder if args.shoulder > 0 else None)

        # The night mask uses the real Sun, not the rendering light.
        LON, LAT = np.meshgrid(lon, lat)
        mu_sun, _, _, _ = solar_geometry(LAT, LON, tscene)
        night = (1.0 - smoothstep(mu_sun, -0.10, 0.02)).astype(np.float32)
        if not args.no_night_mask:
            img = np.clip(img.astype(np.float32) * night, 0, 255).astype(np.uint8)

        Image.fromarray(img).save(out / "night_hemisphere_3km.png", optimize=True)

        def _preview(a, width=2160):
            h, w = a.shape
            return Image.fromarray(a).resize(
                (width, int(width * h / w)), Image.LANCZOS)

        _preview(img).save(out / "night_hemisphere.png", optimize=True)

        # tau / CTH previews at the same 2160 px scale
        for name, a, vmax in (("night_tau_3km.png", TAU, 40.0),
                              ("night_cth_3km.png", CTH, 16.0)):
            f = np.where(np.isfinite(a), a, 0.0)
            g = np.clip(f / vmax, 0, 1) ** 0.5 * 255
            g[~np.isfinite(a)] = 0
            _preview(np.clip(g, 0, 255).astype(np.uint8)).save(out / name)

        np.savez_compressed(out / "night_field.npz", R=R.astype(np.float16),
                            tau=TAU, cth=CTH, lat=lat, lon=lon)
        save_json(out / "night_tiles.json", {
            "time": str(tscene), "sun_mode": args.sun_mode,
            "region": [args.lat0, args.lat1, args.lon0, args.lon1],
            "grid": [int(ny), int(nx)], "stride": stride,
            "px_km": px_km, "tiles": n_tiles, "tile_deg": args.tile,
            "stretch": args.stretch, "black": args.black, "white": args.white,
            "shoulder": args.shoulder, "a_surf": args.a_surf,
            "knee": args.knee, "knee_frac": args.knee_frac,
            "gamma": args.gamma, "psf": args.psf,
            "R_p50": float(np.nanpercentile(R[valid], 50)),
            "R_p95": float(np.nanpercentile(R[valid], 95)),
            "R_max": float(np.nanmax(R[valid])),
            "clip_frac": float((img == 255).mean()),
            "cloud_fraction": float(np.nanmean(TAU > 0.05)),
            "night_fraction": float(np.mean(mu_sun < 0)),
            "gcc": str(args.gcc),
        })
        print(f"[tiles] wrote {out}/night_hemisphere_3km.png")
    finally:
        h.close()
        if owner is not None:
            owner.close()


if __name__ == "__main__":
    main()
