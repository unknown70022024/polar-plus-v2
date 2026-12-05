#!/usr/bin/env python3
"""750 m night render from VIIRS NCOMP + CloudHeight + CloudPhase.

This is the high-resolution night path.  The 3 km GCC product is the global
backbone, but its 1/36 deg grid cannot carry the small-scale cloud texture a
night image is judged on.  NOAA's operational NCOMP EDR retrieves cloud
optical depth and effective radius from the VIIRS Day/Night Band at 750 m
under moonlight; CloudHeight supplies the cloud top; CloudPhase/CloudTopTemp
supply the phase; CloudMask supplies the clear/cloud decision.  Those are all
real observations, so L1 stays an observation-driven 3-D extinction field.

L1  COD/reff/CTH/phase -> truncated-Gaussian extinction volume
L2  same `_rt` operator as the daytime demo, lit by the actual Moon
L3  PSF + one global exposure + a log-ratio display response

The comparison target is the DNB radiance from the same 6-minute overpass,
normalised by the lunar cosine (radiance / mu_moon) so the illumination
geometry does not dominate the visual comparison.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from common import ensure_dir, lunar_geometry, parse_time, save_json
from l1_field import Z, l1_arrays
from l2_rt import _rt
from l3_instrument import instrument

DEFAULTS = {
    "ncomp": "data/ncomp_1700.nc",
    "height": "data/CloudHeight_1700.nc",
    "phase": "data/CloudPhase_1700.nc",
    "mask": "data/CloudMask_1700.nc",
    "dnb": "data/dnb/dnb_1700.h5",
    "geo": "data/dnb/geo_1700.h5",
}


def parse_args():
    p = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", default=v)
    p.add_argument("--out", default="out_night_750")
    p.add_argument("--lon0", type=float, default=118.0)
    p.add_argument("--lon1", type=float, default=134.0)
    p.add_argument("--lat0", type=float, default=-51.5)
    p.add_argument("--lat1", type=float, default=-46.0)
    p.add_argument("--res", type=float, default=0.0075, help="degrees per pixel")
    p.add_argument("--tile-px", type=int, default=1200)
    p.add_argument("--time", default="2026-11-22T17:00:53Z")
    p.add_argument("--stretch",
                   choices=["log", "loglinear", "asinh", "linear", "reinhard"],
                   default="loglinear")
    p.add_argument("--psf", type=float, default=1.0)
    p.add_argument("--black", type=float, default=0.006,
                   help="display black point in reflectance (fixed exposure)")
    p.add_argument("--white", type=float, default=0.97,
                   help="display white point in reflectance (fixed exposure)")
    p.add_argument("--knee", type=float, default=0.35,
                   help="loglinear: reflectance where the log part hands over "
                        "to the linear part")
    p.add_argument("--knee-frac", type=float, default=0.55,
                   help="loglinear: fraction of the display range below the knee")
    p.add_argument("--shoulder", type=float, default=0.0,
                   help="soft highlight knee in display units; 0 disables")
    p.add_argument("--smooth", type=float, default=0.8,
                   help="Gaussian sigma in pixels applied to the retrieved COD "
                        "(retrieval noise control; 0 disables)")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--sun-mode", choices=["moon", "structure"],
                   default="moon",
                   help="moon = the actual Moon (the 750 m track is moonlit); "
                        "structure = one fixed oblique light")
    p.add_argument("--light-elev", type=float, default=15.0)
    p.add_argument("--light-az", type=float, default=315.0)
    p.add_argument("--a-surf", type=float, default=0.07,
                   help="Lambertian surface albedo for the night ocean track")
    p.add_argument("--geo-shade", type=float, default=0.5,
                   help="cloud-top relief strength in L2 (0 = off)")
    p.add_argument("--no-compare", action="store_true")
    return p.parse_args()


def xyz(la, lo):
    la = np.radians(la)
    lo = np.radians(lo)
    return np.stack([np.cos(la) * np.cos(lo),
                     np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)


def load_sources(args):
    with h5py.File(args.ncomp, "r") as h:
        lat = h["Latitude"][:].ravel().astype(np.float64)
        lon = h["Longitude"][:].ravel().astype(np.float64)
        od = h["CloudMicroVisOD"][:].ravel().astype(np.float32)
        re = h["CloudMicroEffRad"][:].ravel().astype(np.float32)
        qf = h["QualityFlag"][:].ravel().astype(np.int16)
    with h5py.File(args.height, "r") as h:
        cth = h["CldTopHght"][:].ravel().astype(np.float32)
        temp = h["CldTopTemp"][:].ravel().astype(np.float32)
    with h5py.File(args.mask, "r") as h:
        cmask = h["CloudMaskBinary"][:].ravel().astype(np.int16)
    src = dict(lat=lat, lon=lon, od=od, re=re, qf=qf, cth=cth, temp=temp,
               cmask=cmask)
    print(f"[750] NCOMP source: {lat.size} px, "
          f"lat {lat.min():.1f}..{lat.max():.1f}, "
          f"lon {lon.min():.1f}..{lon.max():.1f}")
    return src


def load_dnb(args):
    with h5py.File(args.geo, "r") as h:
        lat = h["All_Data/VIIRS-DNB-GEO_All/Latitude"][:].ravel().astype(np.float64)
        lon = h["All_Data/VIIRS-DNB-GEO_All/Longitude"][:].ravel().astype(np.float64)
        lza = h["All_Data/VIIRS-DNB-GEO_All/LunarZenithAngle"][:].ravel().astype(np.float32)
    with h5py.File(args.dnb, "r") as h:
        rad = h["All_Data/VIIRS-DNB-SDR_All/Radiance"][:].ravel().astype(np.float32)
    return dict(lat=lat, lon=lon, lza=lza, rad=rad)


def regrid(src, tree, LON, LAT, thresh_km=1.5):
    dist, idx = tree.query(xyz(LAT, LON), k=1, workers=1,
                           distance_upper_bound=(thresh_km + 1.0) / 6371.0)
    valid = dist < (thresh_km / 6371.0)
    idx = np.where(valid, idx, 0)
    out = {k: v[idx] for k, v in src.items() if v.ndim == 1 and v.size > 1}
    return out, valid


def build_field(src_t, valid, smooth=0.8):
    od = src_t["od"].copy()
    re = src_t["re"].copy()
    cth = src_t["cth"] / 1000.0
    temp = src_t["temp"]
    cmask = src_t["cmask"]
    clear = (~valid) | (cmask == 0) | (od <= 0.0) | (od >= 900.0) | \
            (src_t["qf"] >= 5)
    ice = (temp < 250.0) & ~clear
    od = np.where(clear, 0.0, np.clip(od, 0.05, 150.0))
    cth = np.where(clear | (cth <= 0) | ~np.isfinite(cth), 2.0,
                   np.clip(cth, 0.3, 18.0))
    if smooth and smooth > 0:
        from scipy.ndimage import gaussian_filter
        od = gaussian_filter(od, smooth)
        od = np.where(clear & (od < 0.05), 0.0, od)
        cth = gaussian_filter(cth, smooth)
    cbh = np.maximum(cth - 2.0, 0.2)
    ceh = np.clip(cth - 1.0, cbh, cth)
    re = np.where((re > 0) & (re < 100), re, np.where(ice, 30.0, 12.0))
    return dict(tau=od.astype(np.float32), cth=cth.astype(np.float32),
                cbh=cbh.astype(np.float32), ceh=ceh.astype(np.float32),
                reff=re.astype(np.float32),
                phase=np.where(ice, 2, 1).astype(np.uint8),
                clear=clear.astype(bool), ice=ice)


def main():
    args = parse_args()
    out = ensure_dir(args.out)
    t0 = time.time()
    lon = np.arange(args.lon0, args.lon1, args.res, dtype=np.float32)
    lat = np.arange(args.lat0, args.lat1, args.res, dtype=np.float32)
    ny, nx = len(lat), len(lon)
    print(f"[750] grid {ny}x{nx} = {ny*nx/1e6:.2f} Mpx at {args.res} deg")

    src = load_sources(args)
    tree = cKDTree(xyz(src["lat"], src["lon"]))
    tscene = parse_time(args.time)

    R = np.full((ny, nx), np.nan, np.float32)
    TAU = np.full((ny, nx), np.nan, np.float16)
    CTH = np.full((ny, nx), np.nan, np.float16)
    DNB = np.full((ny, nx), np.nan, np.float32)
    RHO = np.full((ny, nx), np.nan, np.float32)
    MASK = np.zeros((ny, nx), bool)

    dnb = None
    if not args.no_compare:
        dnb = load_dnb(args)
        dtree = cKDTree(xyz(dnb["lat"], dnb["lon"]))

    n_tiles = 0
    for y0 in range(0, ny, args.tile_px):
        y1 = min(y0 + args.tile_px, ny)
        for x0 in range(0, nx, args.tile_px):
            x1 = min(x0 + args.tile_px, nx)
            t = time.time()
            LON, LAT = np.meshgrid(lon[x0:x1], lat[y0:y1])
            src_t, valid = regrid(src, tree, LON, LAT)
            fld = build_field(src_t, valid, smooth=args.smooth)
            arr = l1_arrays({"source": "ncomp", "lat": lat[y0:y1],
                             "lon": lon[x0:x1], **fld}, {"time": args.time})
            if args.sun_mode == "structure":
                el = np.radians(args.light_elev)
                a = np.radians(args.light_az)
                mu0 = np.full(LAT.shape, np.sin(el), np.float32)
                east = np.full(LAT.shape, np.cos(el) * np.sin(a), np.float32)
                north = np.full(LAT.shape, np.cos(el) * np.cos(a), np.float32)
            else:
                mu0, east, north, _, _ = lunar_geometry(LAT, LON, tscene)
            l1 = {"ext": arr["ext"], "tau_col": arr["tau"], "g": arr["g"],
                  "ssa": arr["ssa"], "z": Z, "ceh": arr["ceh"],
                  "cth": arr["cth"], "lat": lat[y0:y1], "lon": lon[x0:x1]}
            rt = _rt(l1, mu0.astype(np.float32), east.astype(np.float32),
                     north.astype(np.float32), 0.0, 0.0,
                     geo_shade=args.geo_shade,
                     a_surf=args.a_surf)
            R[y0:y1, x0:x1] = rt["R"]
            TAU[y0:y1, x0:x1] = arr["tau"]
            CTH[y0:y1, x0:x1] = arr["cth"]
            MASK[y0:y1, x0:x1] = valid
            if dnb is not None:
                g_t, gvalid = regrid(dnb, dtree, LON, LAT)
                rho = g_t["rad"] / np.maximum(
                    np.cos(np.radians(g_t["lza"])), 0.05)
                DNB[y0:y1, x0:x1] = np.where(gvalid, g_t["rad"], np.nan)
                RHO[y0:y1, x0:x1] = np.where(gvalid, rho, np.nan)
            n_tiles += 1
            print(f"[750] tile {n_tiles:2d} rows {y0}:{y1} cols {x0}:{x1} "
                  f"cf={float((arr['tau']>0.05).mean()):.2f} "
                  f"{time.time()-t:4.1f}s")

    R[~MASK] = np.nan
    TAU[~MASK] = np.nan
    CTH[~MASK] = np.nan
    print(f"[750] tiles done {time.time()-t0:.0f}s; "
          f"R p50/p95={np.nanpercentile(R,50):.3f}/{np.nanpercentile(R,95):.3f}")

    img = instrument(R, black=args.black, white=args.white,
                     stretch=args.stretch, psf=args.psf, gamma=args.gamma,
                     knee=args.knee, knee_frac=args.knee_frac,
                     shoulder=args.shoulder if args.shoulder > 0 else None)
    Image.fromarray(img).save(out / "night_viirs_750m.png", optimize=True)
    w = 2000
    prev = Image.fromarray(img).resize(
        (w, int(img.shape[0] * w / img.shape[1])), Image.LANCZOS)
    prev.save(out / "night_viirs_preview.png", optimize=True)

    metrics = {
        "time": str(tscene), "grid": [int(ny), int(nx)],
        "res_deg": args.res, "tiles": n_tiles,
        "stretch": args.stretch, "psf_px": args.psf,
        "smooth_px": args.smooth, "gamma": args.gamma,
        "black": args.black, "white": args.white,
        "knee": args.knee, "knee_frac": args.knee_frac,
        "sun_mode": args.sun_mode, "geo_shade": args.geo_shade,
        "light_elev": args.light_elev, "light_az": args.light_az,
        "img_max": int(img.max()), "frac_255": float((img == 255).mean()),
        "R_p50": float(np.nanpercentile(R, 50)),
        "R_p95": float(np.nanpercentile(R, 95)),
        "cloud_fraction": float(np.nanmean(TAU > 0.05)),
        "ncomp": str(args.ncomp), "height": str(args.height),
        "phase": str(args.phase), "mask": str(args.mask),
        "dnb": str(args.dnb) if dnb is not None else None,
    }

    if dnb is not None:
        rho_img = instrument(RHO, black=None, white=None, stretch="log",
                             psf=0.0, gamma=1.0)
        Image.fromarray(rho_img).save(out / "dnb_rho_750m.png", optimize=True)

        # same-column side-by-side at native resolution, plus a zoom
        comp = np.zeros((ny, nx * 2 + 20), np.uint8)
        comp[:, :nx] = img
        comp[:, nx + 20:] = rho_img
        Image.fromarray(comp).save(out / "night_vs_dnb_750m.png", optimize=True)
        comp_prev = Image.fromarray(comp).resize(
            (2000, int(ny * 2000 / comp.shape[1])), Image.LANCZOS)
        comp_prev.save(out / "night_vs_dnb_preview.png", optimize=True)

        valid = np.isfinite(R) & np.isfinite(RHO) & (R > 0) & (RHO > 0)
        metrics["corr_log"] = float(np.corrcoef(np.log10(R[valid]),
                                                np.log10(RHO[valid]))[0, 1])
        metrics["corr_linear"] = float(np.corrcoef(R[valid], RHO[valid])[0, 1])
        metrics["valid_frac"] = float(valid.mean())

        def psd(a, dx_km, n=256):
            a = np.nan_to_num(a).astype(float)
            h, w = a.shape
            y0 = max(0, h // 2 - n // 2)
            x0 = max(0, w // 2 - n // 2)
            c = a[y0:y0 + n, x0:x0 + n]
            c = c - c.mean()
            win = np.outer(np.hanning(c.shape[0]), np.hanning(c.shape[1]))
            p = np.abs(np.fft.fftshift(np.fft.fft2(c * win))) ** 2
            k = np.fft.fftshift(np.fft.fftfreq(n, d=dx_km))
            KX, KY = np.meshgrid(k, k)
            kr = np.sqrt(KX ** 2 + KY ** 2)
            b = np.linspace(0, kr.max(), 48)
            ii = np.digitize(kr.ravel(), b)
            prof = np.array([p.ravel()[ii == i].mean()
                             for i in range(1, len(b))])
            return 0.5 * (b[1:] + b[:-1]), prof

        k1, p1 = psd(np.log10(np.maximum(R, 1e-4)), args.res * 111.0)
        k2, p2 = psd(np.log10(np.maximum(RHO, 1e-12)), args.res * 111.0)
        for f in (0.05, 0.1, 0.2, 0.33, 0.5):
            i1 = np.argmin(np.abs(k1 - f)); i2 = np.argmin(np.abs(k2 - f))
            metrics[f"psd_ratio_{f:g}"] = float(p1[i1] / max(p2[i2], 1e-12))

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        st = max(1, int(max(ny, nx) / 1800))
        def sub(a):
            return a[::st, ::st]
        fig, ax = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
        ext = [args.lon0, args.lon1, args.lat0, args.lat1]
        im = ax[0, 0].imshow(np.where(sub(TAU) > 0, sub(TAU), np.nan), origin="lower",
                             extent=ext, cmap="viridis", vmin=0, vmax=20,
                             aspect="auto")
        ax[0, 0].set_title("L1 NCOMP 750 m COD"); fig.colorbar(im, ax=ax[0, 0])
        im = ax[0, 1].imshow(np.where(sub(CTH) > 0, sub(CTH), np.nan), origin="lower",
                             extent=ext, cmap="plasma", vmin=0, vmax=12,
                             aspect="auto")
        ax[0, 1].set_title("L1 CloudHeight CTH (km)"); fig.colorbar(im, ax=ax[0, 1])
        ax[1, 0].imshow(sub(img), origin="lower", extent=ext, cmap="gray",
                        vmin=0, vmax=255, aspect="auto")
        ax[1, 0].set_title("our L3 750 m night render (Moon + log)")
        ax[1, 1].imshow(sub(rho_img), origin="lower", extent=ext, cmap="gray",
                        vmin=0, vmax=255, aspect="auto")
        ax[1, 1].set_title("VIIRS DNB (same overpass, radiance/mu_moon)")
        for a in ax.ravel():
            a.set_xlabel("lon"); a.set_ylabel("lat")
        fig.savefig(out / "night_750_panels.png", dpi=110)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        ax.loglog(k1, p1, label="our 750 m render (log R)")
        ax.loglog(k2, p2, label="DNB 750 m (log radiance/mu)")
        for f in (0.05, 0.1, 0.2, 0.33):
            ax.axvline(f, color="0.7", lw=0.6, ls=":")
        ax.set_xlabel("spatial frequency (1/km)"); ax.set_ylabel("power")
        ax.set_title("Radial power spectrum, same 256 px crop")
        ax.legend(); ax.grid(True, which="both", alpha=0.2)
        fig.savefig(out / "night_750_psd.png", dpi=130)
        plt.close(fig)

    save_json(out / "night_750.json", metrics)
    print(f"[750] wrote {out}/night_viirs_750m.png; metrics {metrics}")


if __name__ == "__main__":
    main()
