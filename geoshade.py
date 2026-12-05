"""Geometry-aware shading of the cloud-top height field.

The old operator modulated reflectance with

    shadow = exp(-tau_sun_eff)          # 0 or 1 in practice

which is a switch, not a shade: measured over China, `shadow` took only two
values (0.000 and 1.000, p50 = 1.000) and inside the saturated cloud class
`corr(shadow, R) = 0.995`.  Two grey levels with hard edges is exactly what a
flat plate looks like.  This module replaces the switch with two continuous,
geometrically correct terms computed from the retrieved cloud-top height field:

1. **Slope illumination.**  The cloud-top normal from `grad(CTH)` is dotted with
   the light direction.  A face turned towards the light is brighter, a face
   turned away is darker.  For a flat top the factor is exactly 1.0, so a
   uniform cloud is unchanged and the operator only adds relief.

2. **Self-shadowing by the height field.**  Along the light azimuth, a pixel is
   shadowed when some upstream cloud top rises above the light ray,
   `(h(x - d*s) - h(x)) / d > cot(sza)`.  The rise is the maximum over upstream
   distances, and the transition is a soft sigmoid rather than a hard test.

Both terms are multiplied by a smooth gate on the column optical depth, so the
relief is applied only where there is an opaque cloud top to shade; thin cloud
and clear sky are left alone.

Nothing here is a display trick: `shade` is a dimensionless multiplier on the
reflected radiance, bounded and recorded in the L2 statistics.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import shift as nd_shift

KM_PER_DEG = 111.32


def _sample(a, di, dj):
    """out[i, j] = a[i + di, j + dj], bilinear, edge-clamped."""
    return nd_shift(a, shift=(-di, -dj), order=1, mode="nearest")


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _spacings(lat, lon):
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    dlat = float(lat[-1] - lat[0]) / max(len(lat) - 1, 1)
    dlon = float(lon[-1] - lon[0]) / max(len(lon) - 1, 1)
    dy_km = dlat * KM_PER_DEG              # signed: negative if lat descends
    dx_km = abs(dlon) * KM_PER_DEG * np.cos(np.radians(lat))
    return dlat, dlon, dy_km, np.maximum(dx_km, 1e-3)


def cloud_shading(cth, tau, mu0, east, north, lat, lon,
                  strength=0.5, gate=(4.0, 12.0), cap=2.5,
                  max_shadow_km=45.0, shadow_soft=4.0, max_gain=1.15):
    """Return the multiplicative shading of the cloud top.

    Parameters
    ----------
    cth : (ny, nx) cloud-top height [km]
    tau : (ny, nx) column optical depth; gates the shading
    mu0, east, north : (ny, nx) light direction (unit vector, up = mu0)
    strength : how strongly the geometric term is applied (0 = off)
    gate : optical depth ramp for "this pixel has an opaque cloud top"
    cap : upper bound on the slope-illumination factor
    max_shadow_km : how far upstream the shadow search looks
    max_gain : soft ceiling on `shade`.  An optically thick cloud already
        reflects ~0.8, so raising it by more than ~15% would clip at 1.0 and
        create the flat white plate this whole exercise is trying to remove.
        The bright end is therefore rolled off with a tanh knee; the dark end
        is not touched.

    Returns a dict with `shade` (>= 0, = 1 for a flat lit cloud) and the two
    component fields, so the L2 statistics can record what the term did.
    """
    h = np.asarray(cth, np.float32)
    if not np.isfinite(h).all():
        h = np.where(np.isfinite(h), h, 0.0).astype(np.float32)
    tau = np.asarray(tau, np.float32)
    mu0 = np.clip(np.asarray(mu0, np.float32), 0.0, 1.0)
    east = np.asarray(east, np.float32)
    north = np.asarray(north, np.float32)

    dlat, dlon, dy_km, dx_row = _spacings(lat, lon)
    dx_mean = float(dx_row.mean())
    px_km = float(np.sqrt(abs(dx_mean * dy_km)))

    # --- 1. slope illumination (n . L, normalised so a flat top gives 1) ---
    hx = np.gradient(h, axis=1) / dx_row[:, None].astype(np.float32)
    hy = np.gradient(h, axis=0) / np.float32(dy_km)
    denom = np.sqrt(1.0 + hx * hx + hy * hy)
    mu0s = np.maximum(mu0, 0.05)
    f_norm = (mu0 - hx * east - hy * north) / (mu0s * denom)
    f_norm = np.clip(f_norm, 0.0, cap).astype(np.float32)

    # --- 2. self-shadowing by the height field along the light azimuth ---
    horiz = np.sqrt(np.maximum(east * east + north * north, 0.0))
    safe = np.maximum(horiz, 1e-4)
    ue = (east / safe).astype(np.float32)
    un = (north / safe).astype(np.float32)
    # shadowed iff  rise > cot(sza) = mu0 / sin(sza); sun overhead -> never
    cot_sza = np.minimum(mu0 / safe, 1e3).astype(np.float32)
    # The transition is expressed *relative* to cot(sza), not in absolute
    # slope units: an absolute width comparable to the spread of `rise` would
    # make flat ground 30% shadowed, which is what a first version did.
    cot_rel = np.maximum(cot_sza, 0.02)

    rise = np.zeros_like(h)
    n_steps = max(1, int(np.ceil(max_shadow_km / max(px_km, 0.5))))
    dj_step = ue * (px_km / dx_mean)
    di_step = un * (px_km / dy_km)
    for k in range(1, n_steps + 1):
        d = k * px_km
        hs = _sample(h, di_step * k, dj_step * k)
        r = (hs - h) / np.float32(d)
        np.maximum(rise, r, out=rise)

    excess = np.clip((rise - cot_sza) / cot_rel, -20.0, 20.0)
    f_shadow = 1.0 / (1.0 + np.exp(shadow_soft * excess))
    f_shadow = np.clip(f_shadow, 0.0, 1.0).astype(np.float32)

    # --- gate on opaque cloud, and apply ---
    w = smoothstep(tau, gate[0], gate[1]).astype(np.float32)
    geo = (f_norm * f_shadow).astype(np.float32)
    shade = (1.0 + float(strength) * w * (geo - 1.0)).astype(np.float32)
    # soft ceiling on the bright end (see `max_gain`); the dark end is linear
    g0 = float(max_gain) - 1.0
    if g0 > 1e-6:
        over = shade > 1.0
        shade[over] = 1.0 + g0 * np.tanh((shade[over] - 1.0) / g0)
    shade = np.clip(shade, 0.0, float(max_gain))
    return {
        "shade": shade.astype(np.float32),
        "f_norm": f_norm,
        "f_shadow": f_shadow,
        "rise": rise,
        "cot_sza": cot_sza,
        "gate": w,
        "px_km": px_km,
        "n_steps": n_steps,
        "active_frac": float((w > 0.05).mean()),
    }
