"""Shared IO, geometry and plotting helpers for the polar-plus-v2 demo.

The three stages are deliberately separate:
  l1_field.py       observations -> a 3-D cloud extinction field
  l2_rt.py          3-D field -> TOA radiance (single scattering + two-stream)
  l3_instrument.py  radiance -> an instrument image (PSF, exposure, tone map)
This module is used by all three but contains no stage policy.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np

try:
    import ephem
except Exception:  # pragma: no cover
    ephem = None

try:
    import pyproj
except Exception:  # pragma: no cover
    pyproj = None


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def save_json(path, obj):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def parse_time(text):
    """Accept 2026-11-22T17:00:21Z or 2026-11-22 17:00:21."""
    if isinstance(text, dt.datetime):
        t = text
    else:
        s = str(text).strip().replace("Z", "+00:00")
        try:
            t = dt.datetime.fromisoformat(s)
        except ValueError:
            t = dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(dt.timezone.utc)


# ---------------------------------------------------------------------------
# solar geometry (one subsolar point, then a dot product)
# ---------------------------------------------------------------------------
def subsolar_point(t):
    """Return (lat_deg, lon_deg) of the subsolar point at UTC time t."""
    if ephem is None:
        raise RuntimeError("ephem is required for solar geometry")
    sun = ephem.Sun(t)
    obs = ephem.Observer()
    obs.lon = "0"
    obs.lat = "0"
    obs.date = t
    gst = float(obs.sidereal_time())
    dec = float(sun.dec)
    ra = float(sun.ra)
    lon = np.degrees(ra - gst)
    lon = (lon + 180.0) % 360.0 - 180.0
    return float(np.degrees(dec)), float(lon)


def solar_geometry_from_subsolar(lat, lon, decl, sub_lon):
    """Sun geometry for an explicit subsolar point (degrees).

    Returns (mu0, east, north, up) with the unit vector toward the Sun in a
    local east/north/up frame.  This is also the entry point for virtual-sun
    experiments: pass a day-side or local-noon subsolar point and the same
    forward operator renders the night side as if it were daylit.
    """
    la = np.radians(np.asarray(lat, dtype=np.float64))
    lo = np.radians(np.asarray(lon, dtype=np.float64))
    de = np.radians(float(decl))
    H = lo - np.radians(float(sub_lon))
    mu0 = np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de) * np.cos(H)
    mu0 = np.clip(mu0, -1.0, 1.0)
    east = -np.cos(de) * np.sin(H)
    north = np.sin(de) * np.cos(la) - np.cos(de) * np.sin(la) * np.cos(H)
    return mu0, east, north, mu0


def solar_geometry(lat, lon, t):
    """Per-pixel sun geometry at UTC time t."""
    decl, sub_lon = subsolar_point(t)
    return solar_geometry_from_subsolar(lat, lon, decl, sub_lon)


# ---------------------------------------------------------------------------
# lunar geometry (the real night-side illumination)
# ---------------------------------------------------------------------------
def sublunar_point(t):
    """Return (lat_deg, lon_deg, illuminated_fraction) of the sublunar point.

    Uses the same geocentric apparent place + sidereal-time construction as
    `subsolar_point`, so the Moon and Sun live in one frame.  The Moon is the
    physical light source for the night side: at 17 UTC on 2026-11-22 it is
    94.7% illuminated over ~17N, 73E, which is why VIIRS DNB sees the Indian
    Ocean cloud field at all.
    """
    if ephem is None:
        raise RuntimeError("ephem is required for lunar geometry")
    moon = ephem.Moon(t)
    obs = ephem.Observer()
    obs.lon = "0"
    obs.lat = "0"
    obs.date = t
    gst = float(obs.sidereal_time())
    lon = np.degrees(float(moon.ra) - gst)
    lon = (lon + 180.0) % 360.0 - 180.0
    return float(np.degrees(float(moon.dec))), float(lon), float(moon.moon_phase)


def lunar_geometry(lat, lon, t):
    """Per-pixel moon geometry, in the same frame as `solar_geometry`.

    Returns (mu0, east, north, up, illuminated_fraction) where mu0 is the
    cosine of the lunar zenith angle.  mu0 <= 0 means the Moon is below the
    horizon and the pixel receives no direct moonlight.
    """
    decl, sub_lon, illum = sublunar_point(t)
    mu0, east, north, up = solar_geometry_from_subsolar(lat, lon, decl, sub_lon)
    return mu0, east, north, up, illum


def light_geometry(lat, lon, t, mode="sun"):
    """Dispatch between the actual Sun and the actual Moon."""
    if mode == "moon":
        mu0, east, north, up, illum = lunar_geometry(lat, lon, t)
        return mu0, east, north, up, {"mode": "moon", "illum": illum}
    mu0, east, north, up = solar_geometry(lat, lon, t)
    return mu0, east, north, up, {"mode": "sun", "illum": 1.0}


# ---------------------------------------------------------------------------
# GCC v2a
# ---------------------------------------------------------------------------
GCC_URL = ("https://satcorps.larc.nasa.gov/prod/GCC-GEO-LEO/v2a/"
           "visst-pixel-netcdf/2026/11/22/"
           "satcorps-gcc.v02a.geoleo.glob-comp.2026326.1700.3km.nc")


def is_url(path):
    return str(path).startswith(("http://", "https://"))


def open_gcc(path, block_size=4 << 20):
    """Open a local GCC file, or a remote one with HTTP range reads.

    The remote file is HDF5. h5py is given a seekable fsspec file, so only the
    HDF5 metadata plus the chunks that overlap the requested crop are fetched.
    A 30x30 degree crop at 1/36 degree touches at most a few 1620x3240 chunks
    per variable instead of the whole 1.42 GB granule.

    Returns (h5py.File, owner); close the h5py file first, then owner if set.
    """
    import h5py
    if not is_url(path):
        return h5py.File(str(path), "r"), None
    import fsspec
    fo = fsspec.open(
        str(path), "rb", block_size=block_size,
        cache_type="blockcache",
        cache_options={"maxblocks": 64},
    ).open()
    return h5py.File(fo, "r"), fo


# name -> (scale, fill, valid_lo, valid_hi)  (valid range optional)
GCC_SPEC = {
    "cloud_top_height":      (0.001, 65535, 1, 25000),
    "cloud_bottom_height":   (0.001, 65535, 1, 25000),
    "cloud_eff_height":      (0.001, 65535, 1, 25000),
    "cloud_optical_depth":   (0.01, 65535, 1, 15000),
    "cloud_eff_particle_size": (0.5, 255, 1, 254),
    "cloud_phase":           (1.0, 127, 0, 13),
    "cloud_emittance":       (0.005, 255, 0, 254),
    "ref_0.63um":            (0.0001, 65535, 0, 32767),
    "solar_zenith":          (0.01, -32768, -18000, 18000),
    "BT_10.8um":             (0.01, 65535, 18000, 40000),
    "surface_type":          (1.0, 255, 0, 254),
}

# Broadband 0.63 um albedo per GCC `surface_type` (IGBP-like 1-20).
#
# The entries marked *measured* are the median clear-sky day-side BRF of this
# product, taken from the same granule's `ref_0.63um` over pixels whose
# `cloud_optical_depth` is fill (i.e. no cloud) and solar zenith < 60 deg.
# That replaces the previous single constant 0.12/0.03 with an observation.
# The snow classes (15, 19, 20) had no uncontaminated day-side sample in this
# granule -- their apparent BRF above 1.0 is cloud contamination -- so those
# keep literature values for snow.
SURFACE_ALBEDO = {
    0: 0.070,   # water (fill class)
    1: 0.199,   # evergreen needleleaf      (measured)
    2: 0.113,   # evergreen broadleaf       (measured)
    3: 0.120,   # deciduous needleleaf
    4: 0.164,   # deciduous broadleaf       (measured)
    5: 0.116,   # mixed forest              (measured)
    6: 0.148,   # closed shrubland          (measured)
    7: 0.207,   # open shrubland            (measured)
    8: 0.162,   # woody savanna             (measured)
    9: 0.149,   # savanna                   (measured)
    10: 0.191,  # grassland                 (measured)
    11: 0.100,  # permanent wetland
    12: 0.126,  # cropland                  (measured)
    13: 0.120,  # urban
    14: 0.134,  # cropland mosaic           (measured)
    15: 0.650,  # snow and ice (glacier)    (literature)
    16: 0.204,  # barren                    (measured)
    17: 0.073,  # water bodies              (measured)
    18: 0.180,  # tundra
    19: 0.600,  # snow-covered ground       (literature)
    20: 0.650,  # permanent snow / ice      (literature)
}
SURFACE_ALBEDO_NOTE = ("per-`surface_type` albedo: measured from this "
                       "granule's clear day-side ref_0.63um except the snow "
                       "classes; replaces the constant 0.12/0.03")


def gcc_region_indices(lat, lon, lat0, lat1, lon0, lon1):
    """GCC lat is descending, lon ascending; return y0,y1,x0,x1."""
    if float(lat[0]) < float(lat[-1]):
        y0 = int(np.searchsorted(lat, lat0))
        y1 = int(np.searchsorted(lat, lat1, side="right"))
    else:
        y0 = int(np.searchsorted(-lat, -lat1))
        y1 = int(np.searchsorted(-lat, -lat0, side="right"))
    x0 = int(np.searchsorted(lon, lon0))
    x1 = int(np.searchsorted(lon, lon1, side="right"))
    return y0, y1, x0, x1


def decode_gcc(raw, scale, fill, lo=None, hi=None):
    v = raw.astype(np.float32) * np.float32(scale)
    bad = raw == fill
    if lo is not None:
        bad |= raw < lo
    if hi is not None:
        bad |= raw > hi
    v[bad] = np.nan
    return v


def read_gcc_window(h, y0, y1, x0, x1, variables=None, stride=1, log=print):
    """Decode one pixel window from an already-open GCC file.

    This is the tiling primitive: a hemisphere at 3 km is read tile by tile
    from one open handle, so the HDF5 metadata is parsed once and each tile
    only touches the chunks it needs.
    """
    import time

    if variables is None:
        variables = list(GCC_SPEC)
    step = max(1, int(stride))
    out = {"valid_frac": {}}
    for name in variables:
        if name not in h:
            log(f"  GCC variable missing: {name}")
            continue
        d = h[name]
        scale, fill, lo, hi = GCC_SPEC[name]
        t0 = time.time()
        sub = d[0, y0:y1:step, x0:x1:step]
        out[name] = decode_gcc(sub, scale, fill, lo, hi)
        frac = float(np.isfinite(out[name]).mean())
        out["valid_frac"][name] = frac
        log(f"  GCC {name:24s} {out[name].shape} "
            f"valid={frac*100:5.1f}% ({time.time()-t0:.1f}s)")
    return out


def read_gcc_region(path, lat0, lat1, lon0, lon1, variables=None,
                    stride=1, log=print):
    """Read a lat/lon crop of a local or remote GCC NetCDF4/HDF5 file.

    For a URL only the chunks overlapping the crop are fetched (HTTP Range).
    Returns a dict with the decoded variables plus `lat`, `lon`, `region`.
    """
    import time

    path = str(path)
    if variables is None:
        variables = list(GCC_SPEC)
    t_open = time.time()
    h, owner = open_gcc(path)
    range_stats = None
    try:
        log(f"  GCC open ({'remote range' if owner else 'local'}): "
            f"{time.time()-t_open:.2f}s")
        lat = h["lat"][:]
        lon = h["lon"][:]
        y0, y1, x0, x1 = gcc_region_indices(lat, lon, lat0, lat1, lon0, lon1)
        step = max(1, int(stride))
        out = {
            "lat": np.asarray(lat[y0:y1:step], dtype=np.float32),
            "lon": np.asarray(lon[x0:x1:step], dtype=np.float32),
            "region": [float(lat0), float(lat1), float(lon0), float(lon1)],
            "indices": [int(y0), int(y1), int(x0), int(x1)],
            "stride": step,
            "path": path,
            "valid_frac": {},
        }
        log(f"  GCC crop rows {y0}:{y1}:{step} cols {x0}:{x1}:{step} "
            f"({len(out['lat'])}x{len(out['lon'])} px)")
        fields = read_gcc_window(h, y0, y1, x0, x1, variables, step, log=log)
        out.update(fields)
        if owner is not None and getattr(owner, "cache", None) is not None:
            c = owner.cache
            range_stats = {
                "requested_bytes": int(getattr(c, "total_requested_bytes", 0)),
                "block_reads": int(getattr(c, "miss_count", 0)),
                "block_size_bytes": int(getattr(c, "blocksize", 0)),
            }
            log(f"  GCC range fetched "
                f"{range_stats['requested_bytes']/1e6:.1f} MB in "
                f"{range_stats['block_reads']} block reads")
            out["range_stats"] = range_stats
    finally:
        h.close()
        if owner is not None:
            owner.close()
    return out


# ---------------------------------------------------------------------------
# GOES-R ABI fixed grid (L1b and 2 km L2)
# ---------------------------------------------------------------------------
def geos_projection(h5file):
    """Build a pyproj geos projection from a GOES NetCDF's attrs."""
    attrs = h5file["goes_imager_projection"].attrs
    h = float(np.asarray(attrs["perspective_point_height"]).ravel()[0])
    lon0 = float(np.asarray(attrs["longitude_of_projection_origin"]).ravel()[0])
    a = float(np.asarray(attrs["semi_major_axis"]).ravel()[0])
    b = float(np.asarray(attrs["semi_minor_axis"]).ravel()[0])
    proj = pyproj.Proj(proj="geos", h=h, lon_0=lon0, a=a, b=b, sweep="x")
    return proj, h, lon0


def abi_scan_axes(h5file):
    """Decode the ABI x/y scan-angle axes into radians."""
    x = h5file["x"]
    y = h5file["y"]
    xs = np.asarray(x[:], dtype=np.float64) * float(np.asarray(x.attrs["scale_factor"]).ravel()[0]) \
        + float(np.asarray(x.attrs["add_offset"]).ravel()[0])
    ys = np.asarray(y[:], dtype=np.float64) * float(np.asarray(y.attrs["scale_factor"]).ravel()[0]) \
        + float(np.asarray(y.attrs["add_offset"]).ravel()[0])
    return xs, ys


def abi_sample(h5file, var, lat, lon, scale=1.0, fill=None, offset=0.0,
               order=1, margin=6):
    """Sample an ABI L1b/L2 field on a (lat, lon) grid.

    The variable array is 21696^2 (L1b) or 5424^2 (L2). Only the bounding box
    of the requested grid is read from disk. `lat` is descending or ascending;
    the geostationary projection makes the mapping non-separable, so the
    bounding box is computed from the projected target grid.
    """
    from scipy.ndimage import map_coordinates

    proj, H, _ = geos_projection(h5file)
    xa, ya = abi_scan_axes(h5file)
    xm, ym = proj(np.asarray(lon), np.asarray(lat))
    xs = xm / H
    ys = ym / H
    # axis order in the file: x ascending, y descending
    c0 = int(np.searchsorted(xa, np.nanmin(xs)))
    c1 = int(np.searchsorted(xa, np.nanmax(xs)))
    r0 = int(np.searchsorted(-ya, -np.nanmax(ys)))
    r1 = int(np.searchsorted(-ya, -np.nanmin(ys)))
    c0 = max(0, c0 - margin); c1 = min(len(xa), c1 + margin)
    r0 = max(0, r0 - margin); r1 = min(len(ya), r1 + margin)
    if c1 <= c0 or r1 <= r0:
        raise ValueError("ABI target grid falls outside the disk")
    d = h5file[var]
    sub = np.asarray(d[r0:r1, c0:c1])
    if fill is None:
        fill = d.attrs.get("_FillValue")
    bad = np.zeros(sub.shape, bool)
    if fill is not None:
        bad |= sub == np.asarray(fill).ravel()[0]
    v = sub.astype(np.float32) * np.float32(scale) + np.float32(offset)
    if fill is not None:
        v[bad] = np.nan
    # fractional pixel indices inside the subset
    fx = (xs - xa[c0]) / (xa[c1 - 1] - xa[c0]) * (c1 - c0 - 1)
    fy = (ys - ya[r0]) / (ya[r1 - 1] - ya[r0]) * (r1 - r0 - 1)
    sampled = map_coordinates(v, [fy, fx], order=order, mode="nearest")
    sampled_bad = map_coordinates(bad.astype(np.float32), [fy, fx], order=0, mode="nearest") > 0.5
    sampled[sampled_bad] = np.nan
    return sampled, (r0, r1, c0, c1)


def read_abi_l2_region(lat0, lat1, lon0, lon1, ny, nx, abi_dir, time, log=print):
    """Fallback L1 from GOES-19 L2 COD/CPS/TEMP (2 km).

    This exists so the demo can run without GCC (the local machine cannot
    download 1.4 GB at 60 kB/s). The GitHub workflow uses GCC; this path is
    documented as a fallback, not as the primary product.
    """
    import h5py
    abi_dir = Path(abi_dir)
    lat = np.linspace(lat1, lat0, ny, dtype=np.float32)
    lon = np.linspace(lon0, lon1, nx, dtype=np.float32)
    LON, LAT = np.meshgrid(lon, lat)
    out = {"lat": lat, "lon": lon, "region": [lat0, lat1, lon0, lon1]}
    files = {
        "cod": next(abi_dir.glob("OR_ABI-L2-COD2KMF-*.nc"), None),
        "cps": next(abi_dir.glob("OR_ABI-L2-CPSF-*.nc"), None),
        "temp": next(abi_dir.glob("OR_ABI-L2-ACHTF-*.nc"), None),
        "mask": next(abi_dir.glob("OR_ABI-L2-ACMF-*.nc"), None),
    }
    if not all(files.values()):
        raise FileNotFoundError(f"missing ABI L2 files in {abi_dir}: {files}")

    def one(path, var, scale, fill=None, offset=0.0):
        with h5py.File(path, "r") as h:
            v, _ = abi_sample(h, var, LAT, LON, scale=scale, fill=fill,
                              offset=offset)
        return v

    tau = one(files["cod"], "COD", 0.00244163, 65535)
    cps = one(files["cps"], "CPS", 0.00244163, 65535)
    # ACHTF TEMP has add_offset=180.0 K; without it CTH is pinned at 14-16 km
    temp = one(files["temp"], "TEMP", 0.00244163, 65535, offset=180.0)
    prob = one(files["mask"], "Cloud_Probabilities", 1.5261e-05, 65535)
    # cloud top height from cloud-top temperature with a standard lapse rate
    cth = np.clip((288.15 - temp) / 6.5, 0.5, 16.0)
    cbh = np.maximum(cth - 2.0, 0.3)
    ceh = 0.5 * (cth + cbh)
    ice = temp < 250.0
    phase = np.where(ice, 2, 1).astype(np.uint8)
    clear = (~np.isfinite(tau)) | (prob < 0.5) | (tau < 0.05)
    tau = np.where(clear, 0.0, np.clip(tau, 0.0, 150.0))
    reff = np.where(np.isfinite(cps), np.clip(cps, 2.0, 60.0), np.where(ice, 30.0, 10.0))
    out.update(tau=tau, reff=reff, phase=phase, cth=cth, cbh=cbh, ceh=ceh,
               clear=clear, source="abi_l2", time=time)
    log(f"  ABI L2 fallback: cloud fraction={1-clear.mean():.3f}")
    return out


# ---------------------------------------------------------------------------
# GOES-19 ABI L1b C02 (0.5 km) reference
# ---------------------------------------------------------------------------
def read_abi_c02(path, lat, lon, time, kappa0=0.0018891999498009682, log=print):
    """Return (reflectance, valid) of ABI C02 on the target grid."""
    import h5py
    LON, LAT = np.meshgrid(np.asarray(lon), np.asarray(lat))
    with h5py.File(path, "r") as h:
        rad, _ = abi_sample(h, "Rad", LAT, LON, scale=np.float32(0.15859237),
                            fill=4095, offset=np.float32(-20.289911), order=1)
        dqf, _ = abi_sample(h, "DQF", LAT, LON, scale=1.0, fill=255, order=0)
    mu0, _, _, _ = solar_geometry(LAT, LON, time)
    rho = rad * kappa0 / np.maximum(mu0, 0.05)
    valid = np.isfinite(rho) & np.isfinite(dqf) & (dqf == 0) & (rad > 0) & (rho < 1.5)
    rho = np.where(valid, rho, np.nan).astype(np.float32)
    log(f"  ABI C02 reference: valid={np.isfinite(rho).mean()*100:.1f}% "
        f"p50={np.nanmedian(rho):.3f}")
    return rho, valid
