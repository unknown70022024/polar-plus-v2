"""ppv2.pack -- encoding the column field into files, and back.

What is shipped, and why each thing is where it is (all measured on the real
v2b field, see PRODUCTION-PLAN.md 3.7):

    tau    8-bit log over [0.05, 150]  0.615 B/px   the product; carries the
                                                    whole validated operator
    flags  3 bits, one byte            0.050 B/px   ice, tau-at-cap, no-retrieval
    cth    half edges, 8-bit           0.422 B/px   not read by the operator,
    cbh    half edges, 8-bit           0.422 B/px   shipped for sun-ray shadows
    a_surf static, one file            0.5 MB total land cover, never changes

WebP lossless is the container.  Measured against PNG (0.659 B/px), JPEG2000
(0.745) and zstd on the raw codes (0.623), it is the best available lossless
codec for this data; and lossy is not usable at all -- WebP q=90 costs
max|dR| = 0.076, fifteen times the budget, because an image codec allocates
error by visual uniformity while this field's error is amplified by dR/dtau in
thin cloud.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from ppv2.config import (FLAG_ICE, FLAG_NO_RETRIEVAL, FLAG_TAU_SAT, HEIGHT_HI,
                         HEIGHT_LO, TAU_BITS, TAU_HI, TAU_LO)


def _levels(bits: int = TAU_BITS) -> int:
    return (1 << bits) - 1


def tau_encode(tau: np.ndarray, bits: int = TAU_BITS) -> np.ndarray:
    """Optical depth -> 8-bit log code.  Code 0 is reserved for 'no data'."""
    t = np.asarray(tau, np.float64)
    lv = _levels(bits)
    v = np.round(lv * np.log(np.clip(t, TAU_LO, TAU_HI) / TAU_LO)
                 / np.log(TAU_HI / TAU_LO))
    return np.clip(v, 0, lv).astype(np.uint8)


def tau_decode(code: np.ndarray, bits: int = TAU_BITS) -> np.ndarray:
    lv = _levels(bits)
    v = np.clip(np.asarray(code, np.float64), 0.0, float(lv))
    return TAU_LO * (TAU_HI / TAU_LO) ** (v / lv)


def height_encode(h: np.ndarray) -> np.ndarray:
    v = np.round(255.0 * (np.clip(np.nan_to_num(np.asarray(h, np.float64), nan=0.0),
                                  HEIGHT_LO, HEIGHT_HI) - HEIGHT_LO)
                 / (HEIGHT_HI - HEIGHT_LO))
    return np.clip(v, 0, 255).astype(np.uint8)


def height_decode(code: np.ndarray) -> np.ndarray:
    return HEIGHT_LO + (np.asarray(code, np.float64) / 255.0) * (HEIGHT_HI - HEIGHT_LO)


def flags_encode(ice: np.ndarray, tau_sat: np.ndarray,
                 no_retrieval: np.ndarray) -> np.ndarray:
    f = np.zeros(np.asarray(ice).shape, np.uint8)
    f |= (np.asarray(ice, bool).astype(np.uint8) * FLAG_ICE)
    f |= (np.asarray(tau_sat, bool).astype(np.uint8) * FLAG_TAU_SAT)
    f |= (np.asarray(no_retrieval, bool).astype(np.uint8) * FLAG_NO_RETRIEVAL)
    return f


def flags_decode(code: np.ndarray) -> dict:
    c = np.asarray(code, np.uint8)
    return {
        "ice": (c & FLAG_ICE) != 0,
        "tau_sat": (c & FLAG_TAU_SAT) != 0,
        "no_retrieval": (c & FLAG_NO_RETRIEVAL) != 0,
    }


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------
# WebP effort.  Measured on a real L1 tau face (1024^2, 160 kB): method 4
# gives 162.9 kB in 0.27 s, method 5 gives 160.4 kB in 0.65 s and method 6
# gives the same 160.4 kB in 3.75 s.  So 5 is where the curve flattens -- the
# last 1.5 % is free at 5 and costs 6x the CPU at 6, which over six faces and
# two channels per level is minutes per run for nothing.
WEBP_METHOD = 5


def save_webp(a: np.ndarray, path: str | Path, quality: int = 100) -> int:
    """Write a uint8 array as lossless WebP.  Returns the byte count."""
    from PIL import Image
    a = np.ascontiguousarray(np.clip(np.asarray(a), 0, 255).astype(np.uint8))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, format="WEBP", lossless=True, quality=quality,
                            method=WEBP_METHOD)
    return path.stat().st_size


def load_webp(path: str | Path) -> np.ndarray:
    from PIL import Image
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    return a


def webp_bytes(a: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(np.clip(a, 0, 255).astype(np.uint8))
                    ).save(buf, format="WEBP", lossless=True, quality=100,
                           method=WEBP_METHOD)
    return buf.getvalue()


def half(a: np.ndarray, factor: int = 2) -> np.ndarray:
    """Area-average downsample by an integer factor (edges must divide)."""
    f = int(factor)
    a = np.asarray(a, np.float64)
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    a = a[:ny, :nx]
    return a.reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))
