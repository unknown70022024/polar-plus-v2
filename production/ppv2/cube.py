"""ppv2.cube -- project a lat/lon field onto the six cube faces.

The projection is a contract with the renderer, not a preference.  The Earth
shader samples the cloud field with `samplerCube` and applies

    rotate(X, -90 deg) * rotate(Z, -90 deg)

to bring the face direction into the model's Y-up frame.  That rotation was
derived for this projection, so the projection is reproduced exactly:

    face  px: d = ( 1, -v, -u)      face  nx: d = (-1, -v,  u)
    face  py: d = ( u,  1,  v)      face  ny: d = ( u, -1, -v)
    face  pz: d = ( u, -v,  1)      face  nz: d = (-u, -v, -1)
    u, v in [-1, 1], normalised

    lat = asin(d.z)        lon = atan2(d.y, d.x)

Consequences worth stating because they look wrong if you assume the usual
glTF convention: pz/nz hold the poles (not py/ny), and a face image is
north-up.  The renderer's `CloudTileManifest` documents the same thing.

The source grid is GCC's: latitude descending from +90 to -90, longitude
ascending.  Resampling is bilinear in the source's own index space.
"""
from __future__ import annotations

import numpy as np

FACES = ("px", "nx", "py", "ny", "pz", "nz")

_FACE_UV = (
    lambda u, v: (np.ones_like(u), -v, -u),
    lambda u, v: (-np.ones_like(u), -v, u),
    lambda u, v: (u, np.ones_like(u), v),
    lambda u, v: (u, -np.ones_like(u), -v),
    lambda u, v: (u, -v, np.ones_like(u)),
    lambda u, v: (-u, -v, -np.ones_like(u)),
)


def face_latlon(n: int) -> list:
    """[(lat_deg, lon_deg), ...] for the six faces, each an (n, n) array.

    Row 0 is the top of the face image.  pz is the north cap, nz the south.
    """
    c = (np.arange(n, dtype=np.float64) + 0.5) * (2.0 / n) - 1.0
    u, v = np.meshgrid(c, c)                    # u varies across a row
    out = []
    for fn in _FACE_UV:
        dx, dy, dz = fn(u, v)
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        lat = np.degrees(np.arcsin(np.clip(dz / r, -1.0, 1.0)))
        lon = np.degrees(np.arctan2(dy / r, dx / r))
        out.append((lat, lon))
    return out


def sample_equirect(field: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                    lat_q: np.ndarray, lon_q: np.ndarray) -> np.ndarray:
    """Bilinear sample of a (lat, lon) grid at arbitrary points.

    `lat` is assumed monotone (either ascending or descending) and `lon`
    ascending and cycling through 360 deg.  Longitude wraps; latitude clamps.
    """
    from scipy.ndimage import map_coordinates

    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    f = np.asarray(field, np.float64)

    # row index for each sample (lat may be ascending or descending)
    ry = (lat_q - lat[0]) / (lat[-1] - lat[0]) * (len(lat) - 1)
    ry = np.clip(ry, 0.0, len(lat) - 1.0)

    dlon = float(np.median(np.diff(lon)))
    # longitude may be 0..360 or -180..180; map the query into the same span
    lon0 = float(lon[0])
    q = (lon_q - lon0) % 360.0 + lon0
    rx = (q - lon0) / dlon
    rx = np.mod(rx, len(lon))
    # for bilinear across the seam, use the wrapped index directly
    return map_coordinates(f, [ry, rx], order=1, mode="wrap")


def to_faces(field: np.ndarray, lat: np.ndarray, lon: np.ndarray,
             n: int) -> list:
    """Project one lat/lon field onto the six faces at edge size ``n``."""
    return [sample_equirect(field, lat, lon, la, lo) for la, lo in face_latlon(n)]


# Inverting the contract above: given a direction, which face holds it and
# where.  Each entry is (axis, side).
#
# (u, v) are *gnomonic* face coordinates, not raw direction components: a face
# pixel at (u, v) corresponds to the direction (1, -v, -u) for px and to
# (u, -v, 1) for pz -- the dominant component is 1, not |d|.  So u and v follow
# from d divided by its dominant component.  Using the raw components instead
# looks right on the face centred on an axis (where the divisor is 1) and is
# wrong everywhere else: measured on a latitude field, it put 51 deg where
# 36 deg belonged, and no amount of adding pixels fixed it.
FACE_AXIS = {
    "px": (0, +1), "nx": (0, -1),
    "py": (1, +1), "ny": (1, -1),
    "pz": (2, +1), "nz": (2, -1),
}

_UV_FROM_D = {
    "px": lambda d: (-d[..., 2] / d[..., 0], -d[..., 1] / d[..., 0]),
    "nx": lambda d: (-d[..., 2] / d[..., 0], d[..., 1] / d[..., 0]),
    "py": lambda d: (d[..., 0] / d[..., 1], d[..., 2] / d[..., 1]),
    "ny": lambda d: (-d[..., 0] / d[..., 1], d[..., 2] / d[..., 1]),
    "pz": lambda d: (d[..., 0] / d[..., 2], -d[..., 1] / d[..., 2]),
    "nz": lambda d: (d[..., 0] / d[..., 2], d[..., 1] / d[..., 2]),
}


def latlon_to_dir(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Unit vectors for degrees of latitude and longitude."""
    la, lo = np.radians(np.asarray(lat, np.float64)), np.radians(np.asarray(lon, np.float64))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)


def sample_faces(faces: list, d: np.ndarray,
                 names=FACES) -> np.ndarray:
    """Bilinearly sample a cube map along unit directions ``d`` (..., 3).

    The inverse of `face_latlon`: the face comes from the dominant axis *and
    its sign*, then (u, v) from the contract.  Getting the sign wrong does not
    raise -- it leaves a whole face unsampled, which is why the round-trip test
    exists.
    """
    from scipy.ndimage import map_coordinates

    d = np.asarray(d, np.float64)
    n = faces[0].shape[0]
    ax = np.argmax(np.abs(d), axis=-1)
    out = np.full(d.shape[:-1], np.nan)
    flat = out.reshape(-1)
    for i, name in enumerate(names):
        axis, sign = FACE_AXIS[name]
        sel = (ax == axis) & (sign * d[..., axis] > 0)
        if not np.any(sel):
            continue
        u, v = _UV_FROM_D[name](d[sel])
        col = (u + 1.0) * 0.5 * n - 0.5
        row = (v + 1.0) * 0.5 * n - 0.5
        vals = map_coordinates(np.asarray(faces[i], np.float32), [row, col],
                               order=1, mode="nearest")
        flat[np.flatnonzero(sel)] = vals
    return out


def from_faces(faces: list, n: int, lat_q: np.ndarray,
               lon_q: np.ndarray) -> np.ndarray:
    """Inverse projection: sample the six faces at the given lat/lon points.

    Used by the QC renderer and by the round-trip test, not by the product.
    """
    return sample_faces(faces, latlon_to_dir(lat_q, lon_q))
