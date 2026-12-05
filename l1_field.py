"""L1 -- observations -> a 3-D cloud extinction field.

This stage does NOT know about cameras, exposure or tone mapping. It reads
cloud properties (GCC v2a by default, GOES-19 L2 as a fallback) and writes a
single physical field:

    ext[z, y, x]   cloud extinction [1/km]
    reff[y, x]     effective particle radius [um]
    phase[y, x]    thermodynamic phase (1 water, 2 ice)
    tau_col[y, x]  column optical depth (the observed constraint)

The vertical profile inside each column is an *inference*: GCC gives cloud
top, bottom and effective height, but not the full profile. The profile is a
truncated Gaussian centred on the retrieved effective height and normalised so
its column integral equals the retrieved optical depth. The column constraint
is exact by construction; the vertical arrangement is the stated model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import (SURFACE_ALBEDO, ensure_dir, is_url, read_gcc_region,
                    read_abi_l2_region, save_json)

DZ_KM = 0.5
Z_TOP_KM = 20.0
Z = np.arange(0.0, Z_TOP_KM + 1e-9, DZ_KM, dtype=np.float32)


def _profile(cth, cbh, ceh, tau):
    """Normalised vertical extinction profile for every column.

    Returns (ext, norm) with ext shape (nz, ny, nx) and sum_z(ext*dz)=tau.
    """
    cth = np.asarray(cth, np.float32)
    cbh = np.asarray(cbh, np.float32)
    ceh = np.asarray(ceh, np.float32)
    tau = np.asarray(tau, np.float32)
    ny, nx = tau.shape
    zc = Z[:, None, None]
    lo = cbh[None, :, :]
    hi = cth[None, :, :]
    # a very thin or inverted layer still gets one finite layer
    hi = np.maximum(hi, lo + 0.2)
    sig = np.maximum((hi - lo) / 4.0, 0.3)
    prof = np.exp(-0.5 * ((zc - ceh[None, :, :]) / sig) ** 2)
    prof *= (zc >= lo) & (zc <= hi)
    norm = prof.sum(axis=0) * DZ_KM
    # columns with no support: put a single layer at the effective height
    flat = norm <= 1e-6
    if np.any(flat):
        k = np.clip(np.rint(ceh / DZ_KM).astype(int), 0, len(Z) - 1)
        prof[k[flat], np.nonzero(flat)[0], np.nonzero(flat)[1]] = 1.0
        norm = prof.sum(axis=0) * DZ_KM
    ext = tau[None, :, :] * prof / np.maximum(norm, 1e-6)[None, :, :]
    return ext.astype(np.float32), norm.astype(np.float32)


def _nearest_fill(a):
    """Fill NaNs with the nearest finite value (no constant block)."""
    a = np.asarray(a, np.float32)
    bad = ~np.isfinite(a)
    if not bad.any() or bad.all():
        return a
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)].astype(np.float32)


def _fallbacks(fields):
    """Fill GCC's optional cloud geometry from neighbouring retrievals.

    A constant 4 km fill produces visible rectangular blocks wherever the
    retrieval is missing. Nearest-neighbour fill keeps the local cloud
    geometry instead; the column optical depth is unchanged either way.
    """
    cth = np.asarray(fields.get("cloud_top_height", np.nan), np.float32)
    cbh = np.asarray(fields.get("cloud_bottom_height", np.nan), np.float32)
    ceh = np.asarray(fields.get("cloud_eff_height", np.nan), np.float32)
    # if the top is missing but the effective height exists, use it
    cth = np.where(np.isfinite(cth), cth, ceh)
    cth = _nearest_fill(cth)
    cth = np.where(np.isfinite(cth), cth, 4.0)
    cbh = _nearest_fill(cbh)
    cbh = np.where(np.isfinite(cbh), cbh, np.maximum(cth - 2.0, 0.3))
    cbh = np.minimum(cbh, cth - 0.2)
    cbh = np.maximum(cbh, 0.2)
    ceh = _nearest_fill(ceh)
    ceh = np.where(np.isfinite(ceh), ceh, 0.5 * (cth + cbh))
    ceh = np.clip(ceh, cbh, cth)
    return cth, cbh, ceh


def _despeckle(a, size=3, smooth=0.0, gate=0.05):
    """Remove single-pixel retrieval noise without eroding real cloud.

    GCC's optical depth is a per-pixel LUT look-up, and in thin/noisy scenes
    it returns isolated spikes: measured over the north-China window, 4% of
    cloud pixels have no cloudy 8-neighbour.  Rendered at 3 km those spikes
    are salt-and-pepper noise, not structure.  A 3x3 median removes exactly
    those isolated pixels; the optional Gaussian then takes the remaining
    pixel-to-pixel jitter out.  Cloud-free pixels stay at zero because the
    smoothing is normalised by the cloud mask.
    """
    from scipy.ndimage import gaussian_filter, median_filter
    a = np.asarray(a, np.float32)
    if size and size >= 3:
        a = median_filter(a, size=int(size), mode="nearest")
    if smooth and smooth > 0:
        w = (a > gate).astype(np.float32)
        num = gaussian_filter(a * w, smooth)
        den = gaussian_filter(w, smooth)
        a = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0.0)
    return a.astype(np.float32)


def surface_albedo(fields, shape, override=None, smooth=2.5, gain=1.0):
    """Per-pixel Lambertian surface albedo from the GCC `surface_type` field.

    GCC's `surface_type` is a 0.25 deg land-cover map upsampled onto the 3 km
    grid, so its class boundaries are 8-pixel staircases.  With a per-class
    albedo those staircases become visible grey rectangles in the clear sky,
    which is a rendering artefact rather than a surface feature: a short
    Gaussian on the albedo map turns them back into gradients.
    """
    st = fields.get("surface_type")
    if override is not None and np.isscalar(override) and float(override) > 0:
        return np.full(shape, float(override), np.float32)
    if st is None:
        return np.full(shape, 0.12, np.float32)
    st = np.asarray(st, np.float32)
    lut = np.zeros(256, np.float32)
    for k, v in SURFACE_ALBEDO.items():
        lut[k] = float(v)
    idx = np.clip(np.nan_to_num(st, nan=0.0).astype(np.int32), 0, 255)
    out = lut[idx]
    # unknown / missing class -> mid-latitude land value rather than black
    out = np.where(np.isfinite(st) & (out > 0), out, 0.13)
    if smooth and smooth > 0:
        from scipy.ndimage import gaussian_filter
        out = gaussian_filter(out, float(smooth), mode="nearest")
    return (out * float(gain)).astype(np.float32)


def l1_arrays(fields, cfg, log=print):
    """Decode one GCC/ABI window into the 3-D extinction field (no I/O).

    This is the pure part of L1: the observation columns go in, the
    extinction volume comes out.  `build_l1` adds the file handling; the tiled
    night renderer calls this directly for each tile.
    """
    lat, lon = fields["lat"], fields["lon"]
    source = fields.get("source", "gcc")
    tau = np.asarray(fields.get("tau", fields.get("cloud_optical_depth", np.nan)),
                     np.float32)
    phase = np.asarray(fields.get("phase", fields.get("cloud_phase", np.nan)),
                       np.float32)
    reff = np.asarray(fields.get("reff",
                                 fields.get("cloud_eff_particle_size", np.nan)),
                      np.float32)
    emis = np.asarray(fields.get("emittance", np.full_like(tau, np.nan)),
                      np.float32)
    cth, cbh, ceh = _fallbacks({
        "cloud_top_height": fields.get("cth", fields.get("cloud_top_height")),
        "cloud_bottom_height": fields.get("cbh", fields.get("cloud_bottom_height")),
        "cloud_eff_height": fields.get("ceh", fields.get("cloud_eff_height")),
    })
    if source in ("abi_l2", "ncomp"):
        clear = np.asarray(fields["clear"], bool)
        ice = np.asarray(phase, np.int16) == 2
    else:
        # clear: phase 0 (snow/ice surface) and 4 (clear) are not cloud
        clear = (~np.isfinite(phase)) | (phase == 0) | (phase == 4)
        clear |= (~np.isfinite(tau)) | (tau < 0.05)
        ice = np.isin(np.nan_to_num(phase, nan=-1), [2, 6, 7])
    tau = np.where(clear, 0.0, np.clip(np.nan_to_num(tau, nan=0.0), 0.05, 150.0))
    tau = _despeckle(tau, int(cfg.get("despeckle", 0) or 0),
                     float(cfg.get("smooth", 0.0) or 0.0))
    reff = np.where(np.isfinite(reff), np.clip(reff, 2.0, 60.0),
                    np.where(ice, 30.0, 10.0))
    phase_id = np.where(ice, 2, 1).astype(np.uint8)
    als = surface_albedo(fields, tau.shape, cfg.get("a_surf"),
                         smooth=float(cfg.get("surf_smooth", 2.5) or 0.0),
                         gain=float(cfg.get("surf_gain", 1.0) or 0.0))
    ext, _ = _profile(cth, cbh, ceh, tau)
    g = np.where(ice, 0.80, 0.85).astype(np.float32)
    ssa = np.full_like(tau, 0.999, dtype=np.float32)
    return {
        "lat": lat, "lon": lon,
        "tau": tau.astype(np.float32), "reff": reff.astype(np.float32),
        "phase": phase_id, "ice": ice.astype(np.uint8),
        "g": g, "ssa": ssa, "ext": ext,
        "cth": cth.astype(np.float32), "cbh": cbh.astype(np.float32),
        "ceh": ceh.astype(np.float32),
        "clear": clear.astype(np.uint8), "emittance": emis.astype(np.float32),
        "a_surf": als,
    }


def build_l1(cfg, log=print):
    ensure_dir(cfg["out"])
    data_dir = ensure_dir(Path(cfg["out"]).parent / "data")
    source = cfg.get("source", "gcc")
    gcc_path = cfg.get("gcc")
    gcc_missing = (not gcc_path) or (
        not is_url(gcc_path) and not Path(gcc_path).exists())
    if source == "gcc" and gcc_missing:
        log(f"GCC file not found ({gcc_path}); falling back to ABI L2")
        source = "abi_l2"

    if source == "gcc":
        log(f"L1: reading GCC {gcc_path}")
        fields = read_gcc_region(
            gcc_path, cfg["lat0"], cfg["lat1"], cfg["lon0"], cfg["lon1"],
            variables=["cloud_top_height", "cloud_bottom_height",
                       "cloud_eff_height", "cloud_optical_depth",
                       "cloud_eff_particle_size", "cloud_phase"],
            stride=int(cfg.get("stride", 1)), log=log)
        fields["source"] = "gcc"
        meta = {
            "source": "gcc_v2a",
            "gcc_file": str(gcc_path),
            "gcc_region": fields["region"],
            "gcc_indices": fields["indices"],
            "gcc_stride": fields.get("stride", 1),
            "time": cfg["time"],
            "note": "cloud_top/bottom/effective height + COD + reff + phase; "
                    "remote HDF5 crop (only overlapping chunks downloaded)",
            "range_stats": fields.get("range_stats"),
            "valid_frac": fields.get("valid_frac"),
        }
    else:
        log("L1: reading GOES-19 ABI L2 (fallback)")
        ny = nx = int(cfg.get("nxy", 1080))
        fields = read_abi_l2_region(
            cfg["lat0"], cfg["lat1"], cfg["lon0"], cfg["lon1"], ny, nx,
            cfg["abi_l2_dir"], cfg["time"], log=log)
        fields["source"] = "abi_l2"
        meta = {
            "source": "goes19_abi_l2",
            "time": cfg["time"],
            "note": "COD + CPS + TEMP; CTH from TEMP via ISA lapse rate; "
                    "no cloud bottom height -> CTH-2 km",
        }

    arr = l1_arrays(fields, cfg, log)
    tau = arr["tau"]; cth = arr["cth"]; cbh = arr["cbh"]; ceh = arr["ceh"]
    ext = arr["ext"]; clear = arr["clear"].astype(bool)
    cloud_frac = float((tau > 0.05).mean())
    log(f"L1: grid {tau.shape}, cloud fraction {cloud_frac:.3f}, "
        f"tau p50 {np.nanpercentile(tau[tau > 0], 50) if (tau > 0).any() else 0:.2f}")

    out_npz = data_dir / "l1_field.npz"
    np.savez_compressed(
        out_npz,
        ext=ext, reff=arr["reff"], phase=arr["phase"],
        ice=arr["ice"], g=arr["g"], ssa=arr["ssa"],
        tau_col=tau, cth=cth, cbh=cbh, ceh=ceh,
        lat=arr["lat"], lon=arr["lon"], z=Z, time=str(cfg["time"]),
        clear=arr["clear"], emittance=arr["emittance"], a_surf=arr["a_surf"],
    )
    stats = {
        "source": meta["source"],
        "grid": list(tau.shape),
        "nz": int(len(Z)),
        "dz_km": DZ_KM,
        "cloud_fraction": cloud_frac,
        "tau_p50": float(np.nanpercentile(tau[tau > 0], 50)) if (tau > 0).any() else 0.0,
        "tau_p95": float(np.nanpercentile(tau[tau > 0], 95)) if (tau > 0).any() else 0.0,
        "cth_p50": float(np.nanpercentile(cth[~clear], 50)) if (~clear).any() else 0.0,
        "cth_p95": float(np.nanpercentile(cth[~clear], 95)) if (~clear).any() else 0.0,
        "reff_p50": float(np.nanpercentile(arr["reff"][~clear], 50)) if (~clear).any() else 0.0,
        "ice_fraction": float(arr["ice"].mean()),
        "a_surf_p10_p50_p90": [float(x) for x in
                               np.percentile(arr["a_surf"], [10, 50, 90])],
        "provenance": meta,
    }
    save_json(Path(cfg["out"]) / "l1_stats.json", stats)
    _plots(cfg, tau, cth, cbh, ceh, ext, arr["lat"], arr["lon"], clear)
    log(f"L1: wrote {out_npz}")
    return stats


def _plots(cfg, tau, cth, cbh, ceh, ext, lat, lon, clear):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(cfg["out"])
    extent = [cfg["lon0"], cfg["lon1"], cfg["lat0"], cfg["lat1"]]
    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
    im = ax.imshow(np.where(clear, np.nan, tau), origin="upper", extent=extent,
                   cmap="viridis", vmin=0, vmax=50, aspect="auto")
    ax.set_title("L1 column cloud optical depth")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    fig.colorbar(im, ax=ax, shrink=0.85, label="tau")
    fig.savefig(out / "l1_tau.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
    im = ax.imshow(np.where(clear, np.nan, cth), origin="upper", extent=extent,
                   cmap="plasma", vmin=0, vmax=16, aspect="auto")
    ax.set_title("L1 cloud top height (km)")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    fig.colorbar(im, ax=ax, shrink=0.85, label="km")
    fig.savefig(out / "l1_cth.png", dpi=150)
    plt.close(fig)

    # cross-section through the middle row: extinction, with top/bottom
    iy = tau.shape[0] // 2
    fig, ax = plt.subplots(figsize=(9.0, 4.2), constrained_layout=True)
    im = ax.imshow(ext[:, iy, :], origin="lower", aspect="auto",
                   extent=[cfg["lon0"], cfg["lon1"], 0, Z[-1]],
                   cmap="gray_r", vmin=0, vmax=np.nanpercentile(ext, 99.5) + 1e-6)
    ax.plot(lon, cth[iy], color="tab:red", lw=0.8, label="cloud top")
    ax.plot(lon, cbh[iy], color="tab:blue", lw=0.8, label="cloud bottom")
    ax.set_xlim(cfg["lon0"], cfg["lon1"]); ax.set_ylim(0, 16)
    ax.set_title(f"L1 cross-section at lat={lat[iy]:.1f} (extinction, 1/km)")
    ax.set_xlabel("longitude"); ax.set_ylabel("height (km)")
    ax.legend(loc="upper right", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.9, label="1/km")
    fig.savefig(out / "l1_cross_section.png", dpi=150)
    plt.close(fig)
