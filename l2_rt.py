"""L2 -- 3-D extinction field -> top-of-atmosphere reflectance.

Physics, stated plainly:

  * single scattering along the view ray, with a Henyey-Greenstein phase
    function and a 3-D sun-shadow approximation (the optical depth above a
    layer is shifted horizontally along the solar azimuth by the layer's
    height above the shadow receiver);
  * a two-stream diffuse term for the multiple scattering that a single
    scattering calculation misses (R_col = tau'/(1+tau'), tau'=(1-g)tau);
  * a Lambertian surface term attenuated by the cloud column.

This is not a full 3-D multiple-scattering solver. It is a physically
structured operator that preserves the observed column optical depth and adds
the two things a 1-D column model cannot: side illumination and cloud shadows.
Everything else (gas absorption, polarisation, spherical geometry) is out of
scope and stated in the report.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import shift as nd_shift, map_coordinates

from common import (ensure_dir, parse_time, save_json, solar_geometry,
                   subsolar_point, lunar_geometry)
from geoshade import cloud_shading

A_SURF = 0.12          # Lambertian surface albedo (ocean + aerosol; no land mask)
SURF_NOTE = "constant 0.12; no land/sea mask in this demo"
CLOUD_ALBEDO_GAIN = 0.85  # non-conservative scattering / geometry loss


def _shift_pix(arr, east_km, north_km, lat_mean, dlon, dlat):
    """Shift a 2-D field by a horizontal displacement in km (bilinear)."""
    if abs(east_km) < 1e-3 and abs(north_km) < 1e-3:
        return arr
    dx = (east_km / (111.32 * max(np.cos(np.radians(lat_mean)), 0.1))) / dlon
    dy = (north_km / 111.32) / dlat
    return nd_shift(arr, shift=(dy, dx), order=1, mode="nearest")


def _shift_map(arr, east_km, north_km, lat2, dlon, dlat):
    """Per-pixel horizontal shift of a 2-D field (bilinear, one call)."""
    dx = (east_km / (111.32 * np.maximum(np.cos(np.radians(lat2)), 0.1))) / dlon
    dy = (north_km / 111.32) / dlat
    if np.nanmax(np.abs(dx)) < 1e-3 and np.nanmax(np.abs(dy)) < 1e-3:
        return arr
    yy, xx = np.indices(arr.shape, dtype=np.float32)
    return map_coordinates(arr, [yy + dy, xx + dx], order=1, mode="nearest",
                           prefilter=False)


def _phase_hg(cos_theta, g):
    """Henyey-Greenstein phase function normalised to 4*pi."""
    g = np.asarray(g, np.float32)
    denom = np.maximum(1.0 + g * g - 2.0 * g * cos_theta, 1e-4)
    return ((1.0 - g * g) / denom ** 1.5).astype(np.float32)


def _rt(l1, mu0, east, north, vza_deg, view_az_deg, log=print, a_surf=None,
        geo_shade=0.0, binary_shadow=None):
    """Run the single-scattering + two-stream operator for one view.

    `a_surf` overrides the Lambertian surface albedo for this call.  The night
    renderer uses a lower value than the daytime gate: with one constant
    albedo and no land/sea/snow mask, the 0.12 daytime value turns every clear
    pixel into a flat grey plate that reads as cloud.  The surface model stays
    the stated constant-albedo simplification.

    `binary_shadow` selects the legacy 0/1 `(0.55+0.45*shadow)` term.  It
    defaults to on when `geo_shade` is 0 and off when `geo_shade` is on: the
    two are alternative models of the same physical effect and must not be
    stacked.

    `geo_shade` (0 = off) multiplies the cloud term by the cloud-top relief
    from `geoshade.cloud_shading`: slope illumination plus height-field
    self-shadowing.  See that module for why the old binary shadow switch
    could not produce relief no matter what the display did.
    """
    if binary_shadow is None:
        binary_shadow = not bool(geo_shade)
    ext = l1["ext"].astype(np.float32)       # (nz, ny, nx), 1/km
    tau_col = l1["tau_col"].astype(np.float32)
    g = l1["g"].astype(np.float32)
    ssa = l1["ssa"].astype(np.float32)
    z = l1["z"].astype(np.float32)
    ceh = l1["ceh"].astype(np.float32)
    cth = l1["cth"].astype(np.float32)
    lat = l1["lat"].astype(np.float32)
    lon = l1["lon"].astype(np.float32)
    nz, ny, nx = ext.shape
    dz = float(z[1] - z[0])
    z_top = float(z[-1])
    dlat = float(lat[-1] - lat[0]) / max(ny - 1, 1)
    dlon = float(lon[-1] - lon[0]) / max(nx - 1, 1)
    lat_mean = float(np.mean(lat))

    mu0 = np.clip(mu0.astype(np.float32), 0.0, 1.0)
    night = mu0 < 0.03
    mu_safe = np.maximum(mu0, 0.03)
    tan_sza = np.sqrt(np.maximum(1.0 - mu_safe ** 2, 0.0)) / mu_safe
    horiz = np.sqrt(east ** 2 + north ** 2)
    east_dir = np.where(horiz > 1e-6, east / np.maximum(horiz, 1e-6), 0.0)
    north_dir = np.where(horiz > 1e-6, north / np.maximum(horiz, 1e-6), 0.0)

    vza = np.radians(vza_deg)
    mu_view = float(np.cos(vza))
    view_az = np.radians(view_az_deg)
    view_east = float(np.sin(vza) * np.sin(view_az))
    view_north = float(np.sin(vza) * np.cos(view_az))
    view_up = float(np.cos(vza))

    # view parallax: shift each layer by its height along the view azimuth
    ext_view = ext
    if float(vza_deg) > 0.01:
        ext_view = np.empty_like(ext)
        for k in range(nz):
            d = max(z_top - z[k], 0.0) * np.tan(vza)
            ext_view[k] = _shift_pix(ext[k], d * np.sin(view_az), d * np.cos(view_az),
                                     lat_mean, dlon, dlat)

    # sun optical depth above the effective height, for the diffuse shadow
    above_eff = np.zeros_like(tau_col)
    for k in range(nz):
        above_eff += np.where(z[k] > ceh, ext[k] * dz, 0.0)
    lat2 = np.repeat(lat[:, None], nx, axis=1)
    d_eff = np.maximum(z_top - ceh, 0.0) * tan_sza
    tau_sun_eff = _shift_map(above_eff, d_eff * east_dir, d_eff * north_dir,
                             lat2, dlon, dlat) / mu_safe
    shadow = np.exp(-tau_sun_eff)

    R_single = np.zeros_like(tau_col)
    tau_above = np.zeros_like(tau_col)
    for k in range(nz - 1, -1, -1):
        dtau = ext_view[k] * dz
        tau_view = tau_above / mu_view
        d_sun = np.maximum(z_top - z[k], 0.0) * tan_sza
        # shift the column above this layer along the solar azimuth
        shifted = _shift_map(tau_above, d_sun * east_dir, d_sun * north_dir,
                             lat2, dlon, dlat)
        tau_sun = shifted / mu_safe
        # scattering angle at the layer (sun and view directions)
        cos_theta = -(east * view_east + north * view_north + mu0 * view_up)
        P4 = _phase_hg(cos_theta, g)
        # Integrate the extinction *inside* the layer instead of treating it
        # as infinitesimally thin.  A geometrically thin cloud can hold its
        # whole optical depth in one 0.5 km layer; the thin-shell form then
        # adds ~tau*P4/4pi without any self-attenuation and produces
        # reflectance > 1 (dead-white cloud cores).
        K = 1.0 / mu_safe + 1.0 / mu_view
        layer = -np.expm1(-dtau * K) / K
        R_single += (ssa * P4 / (4.0 * mu_view)) * np.exp(-tau_sun - tau_view) * (layer / mu_view)
        tau_above += dtau

    tau_eff = (1.0 - g) * tau_col
    R_col = tau_eff / (1.0 + tau_eff)
    # The binary shadow switch `0.55 + 0.45*shadow` is kept for the legacy
    # (geo-shade off) path only.  When the geometry term is on it is replaced
    # by the continuous shading, because a 0/1 multiplier at 3 km produces
    # salt-and-pepper noise, not relief.
    if binary_shadow:
        shadow_term = 0.55 + 0.45 * shadow
    else:
        shadow_term = np.ones_like(shadow)
    R_diffuse = CLOUD_ALBEDO_GAIN * R_col * (1.0 - np.exp(-tau_col / mu_safe)) * shadow_term
    if a_surf is None:
        a_surf = A_SURF
    alb = np.asarray(a_surf, np.float32)
    R_surf = alb * np.exp(-tau_col * (1.0 / mu_safe + 1.0 / mu_view)) * mu0
    R_cloud = R_single + R_diffuse
    shade = None
    if geo_shade:
        gs = cloud_shading(cth, tau_col, mu0, east, north, lat, lon,
                           strength=float(geo_shade))
        shade = gs["shade"]
        R_cloud = R_cloud * shade
    # 1.0 is the physical ceiling for a non-glinting Lambertian scene; the old
    # 2.0 clamp only existed because the thin-shell term could reach it.
    R = np.clip(R_cloud + R_surf, 0.0, 1.0)
    R[night] = 0.0
    T_view = np.exp(-tau_col / mu_view)
    return {
        "R": R.astype(np.float32),
        "R_single": R_single.astype(np.float32),
        "R_diffuse": R_diffuse.astype(np.float32),
        "R_surf": R_surf.astype(np.float32),
        "shade": (shade.astype(np.float32) if shade is not None else None),
        "T_view": T_view.astype(np.float32),
        "shadow": shadow.astype(np.float32),
        "tau_sun_eff": tau_sun_eff.astype(np.float32),
        "mu0": mu0.astype(np.float32),
        "night": night,
    }


def run_l2(cfg, log=print):
    out = ensure_dir(cfg["out"])
    data_dir = Path(cfg.get("data_dir") or
                    (Path(cfg["out"]).parent / "data"))
    l1 = np.load(data_dir / "l1_field.npz")
    time = parse_time(cfg["time"])
    lat = l1["lat"]; lon = l1["lon"]
    LON, LAT = np.meshgrid(lon, lat)
    sun_mode = cfg.get("sun_mode", "actual")
    moon_illum = 1.0
    if sun_mode == "local_noon":
        # Night-as-day test: put every pixel at its own local noon.  The same
        # solar constant and the same L2 operator are used; only the sun
        # direction is replaced by a virtual day-side direction.
        decl, _ = subsolar_point(time)
        d = np.radians(LAT - decl)
        mu0 = np.clip(np.cos(d), 0.12, 1.0).astype(np.float32)
        north = (-np.sqrt(np.maximum(1.0 - mu0 ** 2, 0.0)) *
                 np.sign(LAT - decl)).astype(np.float32)
        east = np.zeros_like(mu0)
        log(f"L2: virtual local-noon sun (decl={decl:.1f} deg; "
            f"night-as-day test)")
    elif sun_mode == "moon":
        # The real night-side light source.  Reflectance is normalised by the
        # lunar cosine, exactly as the daytime operator normalises by the
        # solar cosine; absolute lunar irradiance is an exposure question (L3).
        mu0, east, north, _, moon_illum = lunar_geometry(LAT, LON, time)
        log(f"L2: actual Moon light (illum={moon_illum:.3f})")
    else:
        mu0, east, north, _ = solar_geometry(LAT, LON, time)
    log(f"L2: {sun_mode} illumination p50 mu0={np.nanmedian(mu0):.3f}")

    a_surf = float(cfg.get("a_surf", A_SURF))
    nadir = _rt(l1, mu0, east, north, 0.0, 0.0, log=log, a_surf=a_surf)
    log("L2: nadir done")
    if cfg.get("views", "both") == "nadir":
        obl = nadir            # tiled night render: nadir view only
    else:
        obl = _rt(l1, mu0, east, north, 45.0, 90.0, log=log, a_surf=a_surf)
        log("L2: oblique 45 deg done")

    out_npz = data_dir / "l2_radiance.npz"
    np.savez_compressed(
        out_npz,
        R_nadir=nadir["R"], R_oblique=obl["R"],
        R_single=nadir["R_single"], R_diffuse=nadir["R_diffuse"],
        R_surf=nadir["R_surf"], T_view=nadir["T_view"],
        shadow=nadir["shadow"], tau_sun_eff=nadir["tau_sun_eff"],
        mu0=nadir["mu0"], lat=lat, lon=lon, time=str(cfg["time"]),
    )
    stats = {
        "R_nadir_p50": float(np.nanpercentile(nadir["R"], 50)),
        "R_nadir_p95": float(np.nanpercentile(nadir["R"], 95)),
        "R_single_share": float(np.nanmean(nadir["R_single"]) /
                                max(np.nanmean(nadir["R"]), 1e-6)),
        "R_diffuse_share": float(np.nanmean(nadir["R_diffuse"]) /
                                 max(np.nanmean(nadir["R"]), 1e-6)),
        "surface_albedo": a_surf,
        "surface_note": SURF_NOTE,
        "single_scattering": "3-D HG, 3-D sun-shadow shift",
        "multiple_scattering": "two-stream R_col=tau'/(1+tau'), tau'=(1-g)tau",
        "oblique_vza_deg": 45.0,
        "oblique_az_deg": 90.0,
        "sun_mode": sun_mode,
        "moon_illum": float(moon_illum),
        "sun_note": ("local noon (virtual day-side sun)" if sun_mode == "local_noon"
                     else "actual Moon (lunar reflectance)" if sun_mode == "moon"
                     else "actual subsolar point"),
    }
    save_json(out / "l2_stats.json", stats)
    _plots(cfg, nadir, obl, l1)
    log(f"L2: wrote {out_npz}")
    return stats


def _plots(cfg, nadir, obl, l1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(cfg["out"])
    extent = [cfg["lon0"], cfg["lon1"], cfg["lat0"], cfg["lat1"]]
    for name, arr, title in [
        ("l2_nadir.png", nadir["R"], "L2 TOA reflectance, nadir"),
        ("l2_oblique.png", obl["R"], "L2 TOA reflectance, view zenith 45 deg"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
        im = ax.imshow(arr, origin="upper", extent=extent, cmap="gray",
                       vmin=0, vmax=0.95, aspect="auto")
        ax.set_title(title); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
        fig.colorbar(im, ax=ax, shrink=0.85, label="reflectance")
        fig.savefig(out / name, dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for ax, arr, title in zip(axes,
                              [nadir["R_single"], nadir["R_diffuse"], nadir["R"]],
                              ["single scattering", "two-stream diffuse", "total"]):
        im = ax.imshow(arr, origin="upper", extent=extent, cmap="gray",
                       vmin=0, vmax=0.95, aspect="auto")
        ax.set_title(title); ax.set_xlabel("longitude")
    axes[0].set_ylabel("latitude")
    fig.colorbar(im, ax=axes, shrink=0.8, label="reflectance")
    fig.savefig(out / "l2_components.png", dpi=150); plt.close(fig)
