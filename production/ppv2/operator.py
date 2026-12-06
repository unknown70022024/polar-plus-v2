"""ppv2.operator -- the radiative operator, as the contract with the renderer.

This is the whole physics of the product, and it is deliberately small: the
product path never uses the 41-layer column march that `l2_rt` can do, because
`geo_ratio` is off.  What ships is

    gamma = sqrt((1-om) / (1-om*g))
    R_inf = (1-gamma) / (1+gamma)
    x     = exp(-2*gamma*(1-g)*tau / mu0)
    R_2s  = R_inf*(1-x) / (1-R_inf^2*x)
    T     = exp(-tau_gas*(1/mu0 + 1/mu_v))
    R     = T * (R_2s + a_surf*exp(-tau*(1/mu0 + 1/mu_v)))

with om = 1-1e-5 (water droplets are conservative at 0.63 um; the band's
absorbers are above the cloud and enter as tau_gas), g = 0.85 water / 0.80
ice, tau_gas = 0.030.

Two constants are clamped exactly as `l2_rt` clamps them, and the app must
clamp them the same way or the two implementations will disagree at grazing
geometry:

    mu0    = max(mu0, 0.03)            below that the pixel is night
    mu_v   = clip(cos(view_zenith), 0.05, 1.0)

WHY REFLECTANCE AND NOT RADIANCE
--------------------------------
Reflectance is the quantity that makes day and night the same operator: the
app multiplies by the actual illuminance (solar or lunar) after the fact.  It
is also why the product can be re-lit at the renderer's clock instead of being
frozen at the field's timestamp -- the thing this whole pipeline exists to
fix.

THE GOLDEN VECTORS
------------------
`golden_vectors()` covers the domain of the clamped inputs.  Any second
implementation (the Earth engine's GLSL, in particular) must reproduce it to
|dR| <= GOLDEN_TOL, and that check is the only thing that makes "the daytime
validation still certifies what the user sees" a true statement.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ppv2.config import (G_ICE, G_WATER, OMEGA_063, TAU_GAS_063, TAU_HI,
                         TAU_LO, operator_fingerprint)

MU0_FLOOR = 0.03
MU_V_FLOOR = 0.05
NIGHT_MU0 = 0.03
GOLDEN_TOL = 0.005


def _gamma(g):
    g = np.asarray(g, np.float64)
    om = np.float64(OMEGA_063)
    return np.sqrt((1.0 - om) / np.maximum(1.0 - om * g, 1e-8))


def cloud_reflectance(tau, mu0, g):
    """Plane-parallel two-stream reflectance of the cloud column alone."""
    tau = np.asarray(tau, np.float64)
    mu0 = np.asarray(mu0, np.float64)
    g = np.asarray(g, np.float64)
    gam = _gamma(g)
    r_inf = (1.0 - gam) / (1.0 + gam)
    mu_safe = np.maximum(mu0, MU0_FLOOR)
    x = np.exp(-2.0 * gam * (1.0 - g) * np.maximum(tau, 0.0) / mu_safe)
    return r_inf * (1.0 - x) / np.maximum(1.0 - r_inf ** 2 * x, 1e-8)


def reflectance(tau, mu0, mu_v=1.0, ice=False, a_surf=0.12):
    """Top-of-atmosphere reflectance.  Scalar or array in, same shape out.

    ``mu0`` is the cosine of the *illuminating* body's zenith angle -- the Sun
    by day, the Moon at night.  ``ice`` selects g; ``a_surf`` is the Lambertian
    surface albedo.  Pixels with mu0 below ``NIGHT_MU0`` return 0.
    """
    tau = np.asarray(tau, np.float64)
    mu0 = np.asarray(mu0, np.float64)
    mu_v = np.clip(np.asarray(mu_v, np.float64), MU_V_FLOOR, 1.0)
    ice = np.asarray(ice, bool)
    g = np.where(ice, G_ICE, G_WATER)
    mu_safe = np.maximum(mu0, MU0_FLOOR)

    r_cloud = cloud_reflectance(tau, mu_safe, g)
    path = 1.0 / mu_safe + 1.0 / mu_v
    surface = np.asarray(a_surf, np.float64) * np.exp(-np.maximum(tau, 0.0) * path)
    t_gas = np.exp(-TAU_GAS_063 * path)
    r = np.clip((r_cloud + surface) * t_gas, 0.0, 1.0)
    return np.where(mu0 < NIGHT_MU0, 0.0, r)


def tau_from_code(code, bits: int = 8):
    """Decode the 8-bit log transport code back to optical depth.

    Code 0 means 'no data' and decodes to TAU_LO; callers should consult the
    FLAG_NO_RETRIEVAL bit instead of treating it as a measurement.
    """
    levels = (1 << bits) - 1
    v = np.clip(np.asarray(code, np.float64), 0.0, float(levels))
    return TAU_LO * (TAU_HI / TAU_LO) ** (v / levels)


def code_from_tau(tau, bits: int = 8):
    levels = (1 << bits) - 1
    t = np.clip(np.asarray(tau, np.float64), TAU_LO, TAU_HI)
    v = np.round(levels * np.log(t / TAU_LO) / math.log(TAU_HI / TAU_LO))
    return np.clip(v, 0, levels).astype(np.uint8)


# ---------------------------------------------------------------------------
# Golden vectors
# ---------------------------------------------------------------------------
def golden_vectors() -> dict:
    """A fixed grid over the whole clamped input domain.

    Deterministic: same arrays every call, so a stored file can be checked
    against a fresh build and a renderer can be checked against both.
    """
    tau = np.geomspace(TAU_LO, TAU_HI, 32)
    mu0 = np.concatenate([[MU0_FLOOR], np.linspace(0.05, 1.0, 8)])
    mu_v = np.array([MU_V_FLOOR, 0.3, 0.6, 0.85, 1.0])
    ice = np.array([False, True])
    a_surf = np.array([0.03, 0.15, 0.40, 0.80])

    g = np.meshgrid(tau, mu0, mu_v, ice, a_surf, indexing="ij")
    t, m0, mv, ic, asf = [x.ravel() for x in g]
    r = reflectance(t, m0, mv, ic, asf)
    return {"tau": t, "mu0": m0, "mu_v": mv, "ice": ic, "a_surf": asf, "R": r}


def write_golden(path: str | Path, precision: int = 6) -> int:
    """Write the golden vectors as JSONL.  Returns the number of rows."""
    g = golden_vectors()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(g["R"].size):
            fh.write(json.dumps({
                "tau": round(float(g["tau"][i]), 6),
                "mu0": round(float(g["mu0"][i]), 6),
                "mu_v": round(float(g["mu_v"][i]), 6),
                "ice": bool(g["ice"][i]),
                "a_surf": round(float(g["a_surf"][i]), 6),
                "R": round(float(g["R"][i]), precision),
            }, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_golden(path: str | Path) -> dict:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return {
        "tau": np.array([r["tau"] for r in rows]),
        "mu0": np.array([r["mu0"] for r in rows]),
        "mu_v": np.array([r["mu_v"] for r in rows]),
        "ice": np.array([r["ice"] for r in rows]),
        "a_surf": np.array([r["a_surf"] for r in rows]),
        "R": np.array([r["R"] for r in rows]),
    }


def check_golden(path: str | Path, tol: float = GOLDEN_TOL) -> tuple[bool, float]:
    """Verify the current operator against a stored golden set.

    Returns (ok, worst |dR|).  This is what a second implementation is checked
    with: it computes R from the same inputs and compares.
    """
    g = read_golden(path)
    r = reflectance(g["tau"], g["mu0"], g["mu_v"], g["ice"], g["a_surf"])
    worst = float(np.max(np.abs(r - g["R"])))
    return worst <= tol, worst


def describe() -> str:
    return (f"operator {operator_fingerprint()}: om={OMEGA_063:.7f} "
            f"g={G_WATER}/{G_ICE} tau_gas={TAU_GAS_063} "
            f"mu0>={MU0_FLOOR} mu_v>={MU_V_FLOOR}")
