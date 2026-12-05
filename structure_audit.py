#!/usr/bin/env python3
"""Structure audit for the night product.

Answers one question before any more display work: *which L1 variable still
carries the high-frequency structure that the Day/Night Band actually sees?*

The 750 m VIIRS overpass is the only place where we have a coincident
radiance reference, so the audit runs there.  For every retrieved field it
computes the correlation of the 24 km high-pass with the high-pass of the
DNB radiance/mu_moon, once over all valid pixels and once over the optically
thick subset (the pixels where the 3 km GCC product is stuck on its LUT top
bin, i.e. the ones that currently render as flat patches).

Output: out/structure_audit.json + out/structure_audit.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from common import ensure_dir, lunar_geometry, parse_time, save_json

DEFAULTS = {
    "ncomp": "data/ncomp_1700.nc",
    "height": "data/CloudHeight_1700.nc",
    "mask": "data/CloudMask_1700.nc",
    "dnb": "data/dnb/dnb_1700.h5",
    "geo": "data/dnb/geo_1700.h5",
}


def xyz(la, lo):
    la = np.radians(la)
    lo = np.radians(lo)
    return np.stack([np.cos(la) * np.cos(lo),
                     np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)


def load(path, keys, scale=None):
    out = {}
    with h5py.File(path, "r") as h:
        for k, v in keys.items():
            a = h[v][:].ravel().astype(np.float32)
            out[k] = a * (scale or {}).get(k, 1.0)
    return out


def regrid(src, tree, LON, LAT, thresh_km=1.5):
    dist, idx = tree.query(xyz(LAT, LON), k=1, workers=1,
                           distance_upper_bound=(thresh_km + 1.0) / 6371.0)
    valid = dist < (thresh_km / 6371.0)
    idx = np.where(valid, idx, 0)
    return {k: v[idx] for k, v in src.items()}, valid


def highpass(a, sigma_px):
    f = np.where(np.isfinite(a), a, 0.0)
    return a - gaussian_filter(f, sigma_px)


def main():
    p = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", default=v)
    p.add_argument("--out", default="out")
    p.add_argument("--lon0", type=float, default=118.0)
    p.add_argument("--lon1", type=float, default=134.0)
    p.add_argument("--lat0", type=float, default=-51.5)
    p.add_argument("--lat1", type=float, default=-46.0)
    p.add_argument("--res", type=float, default=0.0075)
    p.add_argument("--time", default="2026-11-22T17:00:53Z")
    p.add_argument("--hp-km", type=float, default=24.0)
    args = p.parse_args()
    out = ensure_dir(args.out)

    lon = np.arange(args.lon0, args.lon1, args.res, dtype=np.float32)
    lat = np.arange(args.lat0, args.lat1, args.res, dtype=np.float32)
    LON, LAT = np.meshgrid(lon, lat)

    ncomp = load(args.ncomp,
                 {"cod": "CloudMicroVisOD", "reff": "CloudMicroEffRad"})
    hgt = load(args.height, {"cth": "CldTopHght", "ttop": "CldTopTemp"})
    src = {**ncomp, **hgt}
    with h5py.File(args.mask, "r") as h:
        src["mask"] = h["CloudMaskBinary"][:].ravel().astype(np.float32)

    with h5py.File(args.ncomp, "r") as h:
        slat = h["Latitude"][:].ravel().astype(np.float64)
        slon = h["Longitude"][:].ravel().astype(np.float64)
    tree = cKDTree(xyz(slat, slon))
    f, valid = regrid(src, tree, LON, LAT)

    with h5py.File(args.geo, "r") as h:
        glat = h["All_Data/VIIRS-DNB-GEO_All/Latitude"][:].ravel().astype(np.float64)
        glon = h["All_Data/VIIRS-DNB-GEO_All/Longitude"][:].ravel().astype(np.float64)
        lza = h["All_Data/VIIRS-DNB-GEO_All/LunarZenithAngle"][:].ravel().astype(np.float32)
    with h5py.File(args.dnb, "r") as h:
        rad = h["All_Data/VIIRS-DNB-SDR_All/Radiance"][:].ravel().astype(np.float32)
    dtree = cKDTree(xyz(glat, glon))
    g, gvalid = regrid({"rad": rad, "lza": lza}, dtree, LON, LAT)
    rho = g["rad"] / np.maximum(np.cos(np.radians(g["lza"])), 0.05)

    ok = valid & gvalid & (f["mask"] > 0) & np.isfinite(f["cod"]) & \
        (f["cod"] > 0.05) & (f["cod"] < 900) & (rho > 0)
    cod = f["cod"]
    thick = ok & (cod >= np.percentile(cod[ok], 95))

    sigma_px = args.hp_km / (args.res * 111.0)
    hp_dnb = highpass(np.log10(np.maximum(rho, 1e-12)), sigma_px)
    fields = {
        "cloud_optical_depth": cod,
        "cloud_eff_particle_size": f["reff"],
        "cloud_top_height": f["cth"],
        "cloud_top_temp": f["ttop"],
    }

    def corr(a, b, m):
        aa = a[m]; bb = b[m]
        if aa.size < 200 or np.std(aa) < 1e-9 or np.std(bb) < 1e-9:
            return None
        return float(np.corrcoef(aa, bb)[0, 1])

    res = {"region": [args.lat0, args.lat1, args.lon0, args.lon1],
           "hp_km": args.hp_km,
           "n_valid": int(ok.sum()), "n_thick": int(thick.sum()),
           "cod_p95": float(np.percentile(cod[ok], 95)),
           "fields": {}}
    for name, a in fields.items():
        hp = highpass(a, sigma_px)
        res["fields"][name] = {
            "hp_corr_all": corr(hp, hp_dnb, ok),
            "hp_corr_thick": corr(hp, hp_dnb, thick),
            "local_std_all": float(np.nanstd(hp[ok])),
            "local_std_thick": float(np.nanstd(hp[thick])),
        }
    save_json(out / "structure_audit.json", res)
    print(res)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res["fields"])
    v1 = [res["fields"][n]["hp_corr_all"] or 0 for n in names]
    v2 = [res["fields"][n]["hp_corr_thick"] or 0 for n in names]
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    x = np.arange(len(names))
    ax.bar(x - 0.2, v1, 0.4, label="all valid pixels")
    ax.bar(x + 0.2, v2, 0.4, label="optically thick (OD >= p95)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel(f"high-pass correlation with DNB ({args.hp_km:.0f} km)")
    ax.axhline(0.35, color="0.4", ls="--", lw=1, label="acceptance bar 0.35")
    ax.set_title("Which L1 field carries the DNB's high-frequency structure?")
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(out / "structure_audit.png", dpi=130)
    print("wrote", out / "structure_audit.json", out / "structure_audit.png")


if __name__ == "__main__":
    main()
