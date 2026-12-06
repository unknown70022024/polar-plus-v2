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


def _drop_specks(a, min_px=6, gate=0.05):
    """Delete isolated cloud pixels that have no cloudy neighbour.

    Measured on the north-China window: 4 % of the pixels that the retrieval
    calls cloudy have no other cloudy pixel in their 8-neighbourhood.  At
    3 km those are single-pixel retrieval hits, and rendered they are the
    salt-and-pepper that makes the field look like noise.  Components smaller
    than `min_px` are replaced by the local median of the surrounding cloud.
    """
    from scipy.ndimage import label, median_filter
    a = np.asarray(a, np.float32)
    m = a > gate
    if not m.any():
        return a
    lab, nlab = label(m, structure=np.ones((3, 3), int))
    if nlab == 0:
        return a
    sizes = np.bincount(lab.ravel())
    small = sizes < min_px
    small[0] = False
    kill = small[lab]
    if not kill.any():
        return a
    out = a.copy()
    med = median_filter(a, size=5, mode="nearest")
    out[kill] = np.where(med[kill] > gate, med[kill], 0.0)
    return out.astype(np.float32)


def _degrid(a, floor=10.0, min_jump=2.0):
    """Remove the retrieval's 1-px dark grid lines from the optical depth.

    The GCC optical-depth field carries a regular lattice of one-pixel-wide
    lines where tau drops by 20-50 %, forming the rectangles the report calls
    "square mosaic".  They are tile boundaries of the retrieval, not cloud
    structure: they are everywhere exactly one pixel wide and axis-aligned.

    A 3x3 grey closing fills dark one-pixel structures without moving the
    edges of real cloud, and the replacement is restricted to pixels that are
    optically thick (where the retrieval is saturated anyway) and that the
    closing raises by more than `min_jump`.  Everywhere else the field is
    returned untouched, so this cannot erode thin cloud or create steps.
    """
    from scipy.ndimage import grey_closing
    a = np.asarray(a, np.float32)
    closed = grey_closing(a, size=(3, 3), mode="nearest")
    fill = (a >= floor) & ((closed - a) >= min_jump)
    out = a.copy()
    out[fill] = closed[fill]
    return out.astype(np.float32)


def surface_albedo(fields, shape, override=None, dlon=None, native_deg=0.25,
                   gain=1.0, smooth=0.0):
    """Per-pixel Lambertian surface albedo from the GCC `surface_type` field.

    GCC's `surface_type` is a coarse land-cover map nearest-neighbour
    upsampled onto the 3 km grid.  Applying the class LUT on that grid keeps
    the staircase, and every staircase edge becomes a grey rectangle in the
    clear sky -- the "square mosaic" in the reports.

    The cell size is measured from the class field itself (the class-jump
    columns repeat with the upsampling factor, 6 pixels on this granule), then
    the class map is collapsed to one value per cell with a median, the LUT is
    applied there, and the result is resampled back to 3 km with a kernel of
    half a cell.  That is a resampling of the source at its own resolution,
    not a filter on the artefact, and it carries no gain.
    """
    st = fields.get("surface_type")
    if override is not None and np.isscalar(override) and float(override) > 0:
        return np.full(shape, float(override), np.float32)
    if st is None:
        return np.full(shape, 0.12, np.float32)
    st = np.asarray(st, np.float32).copy()
    lut = np.zeros(256, np.float32)
    for k, v in SURFACE_ALBEDO.items():
        lut[k] = float(v)

    n = 0
    jumps = np.abs(np.diff(np.nan_to_num(st, nan=0.0), axis=1)) > 0.5
    idx = np.where(jumps.mean(axis=0) > 0.05)[0]
    if idx.size > 8:
        gaps = np.diff(idx)
        gaps = gaps[gaps > 0]
        if gaps.size:
            vals, counts = np.unique(gaps, return_counts=True)
            n = int(vals[np.argmax(counts)])
    if n < 2 and dlon:
        n = int(round(float(native_deg) / abs(float(dlon))))
    if n >= 2:
        from scipy.ndimage import median_filter
        st = median_filter(np.nan_to_num(st, nan=0.0), size=n, mode="nearest")

    idxc = np.clip(np.nan_to_num(st, nan=0.0).astype(np.int32), 0, 255)
    out = lut[idxc]
    out = np.where(np.isfinite(st) & (out > 0), out, 0.13)

    if n >= 2:
        from scipy.ndimage import map_coordinates, gaussian_filter
        ny, nx = out.shape
        cy, cx = (ny // n) * n, (nx // n) * n
        coarse = out[:cy, :cx].reshape(cy // n, n, cx // n, n).mean(axis=(1, 3))
        yy = np.linspace(0, coarse.shape[0] - 1, ny, dtype=np.float32)
        xx = np.linspace(0, coarse.shape[1] - 1, nx, dtype=np.float32)
        gy, gx = np.meshgrid(yy, xx, indexing="ij")
        out = map_coordinates(coarse, [gy, gx], order=1, mode="nearest")
        out = gaussian_filter(out, 0.5 * n, mode="nearest")
    # The source cell is ~25 km (0.25 deg); no structure below that scale is
    # real, so the field is finally resampled with a kernel of one source cell
    # (8 px at 3 km, i.e. sigma 4).  Without this the class staircase survives
    # as grey rectangles wherever the block grid is not perfectly aligned.
    from scipy.ndimage import gaussian_filter
    out = gaussian_filter(out, 4.0, mode="nearest")
    if smooth and smooth > 0:
        out = gaussian_filter(out, float(smooth), mode="nearest")
    return (out * float(gain)).astype(np.float32)


# ---------------------------------------------------------------------------
# Thermal structure (11 um)
# ---------------------------------------------------------------------------
C2_11UM = 14387.77 / 11.0          # hc/(lambda k) for 11 um, in K


def planck11(T):
    """Relative spectral radiance at 11 um (arbitrary units, monotone in T)."""
    T = np.maximum(np.asarray(T, np.float32), 1.0)
    return (1.0 / np.expm1(C2_11UM / T)).astype(np.float32)


def inv_planck11(x):
    """Inverse of `planck11`; returns brightness temperature in K."""
    x = np.maximum(np.asarray(x, np.float32), 1e-12)
    return (C2_11UM / np.log1p(1.0 / x)).astype(np.float32)


def temperature_profile(fields, cth, tau, clear, emis):
    """In-cloud temperature profile, constrained by the observed 11 um BT.

    This is the only vertical information in the product.  The retrieved
    column optical depth fixes the mass of the layer but says nothing about
    how it is arranged, and CTH/CBH only bound the support.  The 11 um
    brightness temperature does constrain it: with the retrieval's own cloud
    emittance,

        B(BT) = eps * B(T_top) + (1 - eps) * B(T_surf)

    gives the cloud-top temperature directly, and (T_surf - T_top)/CTH gives
    the lapse rate *of that column*, so no standard-atmosphere assumption is
    needed.  The result is used only as the vertical temperature of the
    extinction field; it is not a display quantity.

    Returns dict with t_surf, t_top, lapse and t_prof[z, y, x].
    """
    bt = fields.get("bt", fields.get("BT_10.8um"))
    shape = tau.shape
    if bt is None:
        ts = np.full(shape, 288.0, np.float32)
        tt = np.full(shape, 260.0, np.float32)
        lap = np.full(shape, 6.5, np.float32)
    else:
        bt = np.asarray(bt, np.float32)
        ok = np.isfinite(bt)
        ts = np.full(shape, np.nan, np.float32)
        ts[clear] = bt[clear]
        t_surf = float(np.median(ts[clear])) if np.isfinite(ts[clear]).any() else 288.0
        t_surf = float(np.clip(t_surf, 250.0, 320.0))
        eps = np.clip(np.nan_to_num(np.asarray(emis, np.float32), nan=1.0), 0.05, 1.0)
        bg = planck11(t_surf)
        tt = inv_planck11((planck11(np.nan_to_num(bt, nan=t_surf))
                           - (1.0 - eps) * bg) / eps)
        tt = np.clip(np.nan_to_num(tt, nan=t_surf - 20.0), 180.0, t_surf - 2.0)
        lap = np.clip((t_surf - tt) / np.maximum(cth, 0.3), 1.0, 9.0)
        ts = np.full(shape, t_surf, np.float32)
        ok = None
    zc = Z[:, None, None]
    t_prof = (ts[None, :, :] - lap[None, :, :] * zc).astype(np.float32)
    t_prof = np.clip(t_prof, 180.0, 330.0)
    return {"t_surf": ts, "t_top": tt.astype(np.float32),
            "lapse": lap.astype(np.float32), "t_prof": t_prof}


def l1_arrays(fields, cfg, log=print, profile=True):
    """Decode one GCC/ABI window into the 3-D extinction field (no I/O).

    This is the pure part of L1: the observation columns go in, the
    extinction volume comes out.  `build_l1` adds the file handling; the tiled
    night renderer calls this directly for each tile.

    `profile=False` skips the 41-layer extinction and temperature volumes and
    returns None for them.  The published cloud field needs neither: it carries
    the column optical depth and lets the closed-form two-stream operator in
    `ppv2.operator` compute the reflectance, which depends on tau alone.  The
    volumes are what makes a full-globe pass impossible in one piece --
    41 layers x 6480 x 12960 float32 is 13 GB -- so the banded reader turns
    them off and gets the same pointwise fields.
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
    # 32.00 is the SIST night cap (IR blackbody limit), not a thickness: at
    # polar night 91 % of the cloud pixels sit exactly on it.  Keep the flag so
    # downstream products can say "optical depth is a lower bound here".
    tau_sat = np.isclose(np.nan_to_num(tau, nan=0.0), 32.0) & ~clear
    tau = np.where(clear, 0.0, np.clip(np.nan_to_num(tau, nan=0.0), 0.05, 150.0))
    # Retrieval-lattice and speck cleanup are OFF by default.  Measured
    # against the observed 0.63 um reflectance in the same composite
    # (2026-11-22 05Z China window), the 3x3 median alone costs correlation
    # 0.968 -> 0.944 and RMSE 0.066 -> 0.082 dex, and removes a third of the
    # 3-5 km texture.  They stay available for the v2a lattice, which v2b
    # does not have.
    if int(cfg.get("degrid", 0) or 0):
        tau = _degrid(tau)
    tau = _drop_specks(tau, int(cfg.get("min_speck_px", 0) or 0))
    tau = _despeckle(tau, int(cfg.get("despeckle", 0) or 0),
                     float(cfg.get("smooth", 0.0) or 0.0))
    reff = np.where(np.isfinite(reff), np.clip(reff, 2.0, 60.0),
                    np.where(ice, 30.0, 10.0))
    phase_id = np.where(ice, 2, 1).astype(np.uint8)
    dlon = float(np.median(np.diff(lon))) if lon is not None and len(lon) > 1 else None
    als = surface_albedo(fields, tau.shape, cfg.get("a_surf"), dlon=dlon,
                         gain=float(cfg.get("surf_gain", 1.0) or 1.0))
    if profile:
        ext, _ = _profile(cth, cbh, ceh, tau)
        therm = temperature_profile(fields, cth, tau, clear, emis)
    else:
        ext = None
        therm = {k: None for k in ("t_surf", "t_top", "lapse", "t_prof")}
    g = np.where(ice, 0.80, 0.85).astype(np.float32)
    # Single-scattering albedo at 0.63 um.  Cloud droplets are conservative
    # there to better than 1e-5: the absorbers in the band are O3 and (very
    # weakly) water vapour, and both sit *above* the cloud, where L2 applies
    # them as a gas layer rather than as cloud absorption.  The previous value
    # of 0.999 put 1e-3 of absorption into every unit of optical depth; at
    # tau ~ 50 that is 0.05 of absorption and it pins
    #       R_inf = (1-gamma)/(1+gamma) = 0.849,
    # so the deck saturates at tau ~ 20 and every value from 20 to 150 draws
    # the same white.  Measured inside the v2b China deck (tau>40, 6 px from
    # the edge): observed R = 0.779 at tau 45-57 and 0.891 at tau 138-150,
    # i.e. it keeps rising; 0.999 gives 0.806 -> 0.848, 1-1e-5 gives
    # 0.780 -> 0.862.
    OMEGA_063 = 1.0 - 1.0e-5
    ssa = np.full_like(tau, OMEGA_063, dtype=np.float32)
    return {
        "lat": lat, "lon": lon,
        "tau": tau.astype(np.float32), "reff": reff.astype(np.float32),
        "phase": phase_id, "ice": ice.astype(np.uint8),
        "g": g, "ssa": ssa, "ext": ext,
        "cth": cth.astype(np.float32), "cbh": cbh.astype(np.float32),
        "ceh": ceh.astype(np.float32),
        "clear": clear.astype(np.uint8), "emittance": emis.astype(np.float32),
        "tau_sat": tau_sat.astype(np.uint8),
        "a_surf": als,
        "t_surf": therm["t_surf"], "t_top": therm["t_top"],
        "lapse": therm["lapse"], "t_prof": therm["t_prof"],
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
