"""ppv2.mosaic -- turn a granule into whole-globe code planes, band by band.

The product is a set of uint8 images on the source's 3 km grid:

    tau     log optical depth       84 MB   the field
    flags   ice / at-cap / no-data  84 MB
    cth     cloud top height        21 MB   (halved: it is delivered at half
    cbh     cloud bottom height     21 MB    the level edge anyway)
    albedo  surface albedo           5 MB   (halved, and static)

Those five planes are what `ppv2.build` projects onto the cube.  Total 215 MB,
which is the reason the globe is assembled in bands: 215 MB is a working set,
2-6 GB is not.

Two quantities are genuinely non-local and are handled outside the band loop
on purpose:

  * **surface albedo** -- `l1_field.surface_albedo` estimates the size of the
    land-cover cells from the class field, collapses the map to one value per
    cell, then resamples it back.  That is a whole-map operation: measured, a
    half-map with a 24-row halo differs from the whole map by up to 0.052
    albedo (4.5 % of pixels by more than one code), because the cell lattice is
    re-derived per window.  So it is computed once, on the full plane, and the
    3.1 GB peak that costs is paid before the other planes exist.
  * **the completeness gate** -- area-weighted per row, so it accumulates.

Nothing here decides whether to publish.  It only measures.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field as dc_field

import numpy as np

from ppv2 import health as health_mod
from ppv2 import pack
from ppv2.config import FLAG_ICE, FLAG_NO_RETRIEVAL, FLAG_TAU_SAT
from ppv2.field import CLOUD_PHASES
from ppv2.reader import BAND_ROWS, bands, open_source, read_band, read_plane

logger = logging.getLogger(__name__)

# The variables this pipeline consumes, in one place.
VARIABLES = ("cloud_optical_depth", "cloud_phase", "cloud_top_height",
             "cloud_bottom_height", "cloud_eff_height", "surface_type")

# Heights and albedo are halved before projection: the delivery is a 512^2 cube
# face (8 km per pixel at the equator) and the source is 3 km, so halving to
# 6 km still oversamples the delivered image 13x.  Measured: shipping those
# channels at the full edge would cost 0.42 B/px each, more than tau itself.
AUX_DIVISOR = 2


@dataclass
class CodePlane:
    """One uint8 code image and the latitude/longitude axes it lives on."""
    codes: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def shape(self):
        return self.codes.shape


@dataclass
class CodePlanes:
    """Everything `ppv2.build` needs, already encoded."""
    tau: CodePlane
    flags: CodePlane
    cth: CodePlane
    cbh: CodePlane
    albedo: CodePlane
    health: dict = dc_field(default_factory=dict)
    source: str = ""
    time: object = None
    # How each channel was produced when it is not obvious from the file:
    # currently only `albedo` ("gcc surface_type" vs "constant").
    source_info: dict = dc_field(default_factory=dict)

    def metrics(self) -> dict:
        """The self-audit, measured on the codes that are actually shipped."""
        h = self.health
        tau = self.tau.codes
        flags = self.flags.codes
        cloud = tau > 0
        n = int(tau.size)
        out = {
            "shape": list(tau.shape),
            "cloud_fraction": float(cloud.sum() / n) if n else 0.0,
            "ice_fraction": (float((flags & FLAG_ICE).astype(bool).sum() / n)
                             if n else 0.0),
            "tau_at_cap_fraction": (float((flags & FLAG_TAU_SAT).astype(bool).sum() / n)
                                    if n else 0.0),
            "no_retrieval_fraction": (float((flags & FLAG_NO_RETRIEVAL).astype(bool).sum() / n)
                                      if n else 0.0),
        }
        if n:
            # Median of the published codes, not of the raw field: this is the
            # distribution a client can actually reconstruct.
            codes = tau[cloud]
            out["tau_p50"] = float(pack.tau_decode(np.percentile(codes, 50))) if codes.size else 0.0
            out["tau_p95"] = float(pack.tau_decode(np.percentile(codes, 95))) if codes.size else 0.0
            out["tau_p99"] = float(pack.tau_decode(np.percentile(codes, 99))) if codes.size else 0.0
        else:
            out["tau_p50"] = out["tau_p95"] = out["tau_p99"] = 0.0
        for name, hh in (h or {}).items():
            out[f"health_{name}_pct"] = round(float(hh.unfillable_pct), 3)
            # The global figure is where a polar gap is visible: it is real
            # data loss, just not loss the gate counts (nothing can repair it).
            out[f"health_{name}_global_pct"] = round(float(hh.global_pct), 3)
            # The difference is the polar cap.  v1 could ignore it because
            # SSEC repainted |lat|>60; v2 does not, so every run states how
            # much of the globe it is publishing without data.
            out[f"health_{name}_polar_pct"] = round(
                float(hh.global_pct) - float(hh.unfillable_pct), 3)
        info = self.source_info or {}
        if info.get("albedo") == "constant":
            # Say it in the audit too: a flat albedo plane is not an error but
            # it is a degraded channel, and nobody would notice otherwise.
            out["albedo_degraded"] = True
            out["albedo_value"] = info.get("albedo_value")
        return out


# ---------------------------------------------------------------------------
# Downsampling a plane without materialising it twice
# ---------------------------------------------------------------------------
def halve_plane(a: np.ndarray, factor: int = 2, band_rows: int = BAND_ROWS,
                ignore_nan: bool = True) -> np.ndarray:
    """Block-average a plane by an integer factor, band by band.

    The naive ``a.reshape(ny//f, f, nx//f, f).mean(axis=(1, 3))`` copies the
    whole plane as float64 first (672 MB for the globe).  This walks the output
    instead and only ever holds one block of rows.
    """
    f = max(1, int(factor))
    a = np.asarray(a)
    ny, nx = a.shape
    oy, ox = ny // f, nx // f
    if f == 1:
        return a.astype(np.float32, copy=True)
    out = np.empty((oy, ox), np.float32)
    step = max(1, int(band_rows) // f)
    for o0 in range(0, oy, step):
        o1 = min(oy, o0 + step)
        blk = np.asarray(a[o0 * f:o1 * f, :ox * f], np.float32).reshape(
            o1 - o0, f, ox, f)
        if ignore_nan:
            cnt = np.isfinite(blk).sum(axis=(1, 3))
            tot = np.nansum(blk, axis=(1, 3))
            out[o0:o1] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        else:
            out[o0:o1] = blk.mean(axis=(1, 3))
    return out


def coarse_axes(lat: np.ndarray, lon: np.ndarray, factor: int = 2):
    """Cell-centre axes for a block-averaged plane.

    Averages cells 2i and 2i+1, so the surviving centre sits half a cell below
    lat[2i] -- not at lat[2i].  Half a 3 km cell matters little at an 8 km
    delivery, but a metre of unearned error is still unearned.
    """
    f = max(1, int(factor))
    if f == 1:
        return lat, lon
    l = np.asarray(lat, np.float64)[::f]
    o = np.asarray(lon, np.float64)[::f]
    if l.size > 1:
        l = l + np.median(np.diff(np.asarray(lat, np.float64))) * (f - 1) / 2.0
    if o.size > 1:
        o = o + np.median(np.diff(np.asarray(lon, np.float64))) * (f - 1) / 2.0
    return l.astype(np.float32), o.astype(np.float32)


# ---------------------------------------------------------------------------
# One band's worth of decoding
# ---------------------------------------------------------------------------
def band_products(fields: dict, cfg: dict | None = None):
    """Decode one band into the column field the codes are made from.

    Delegates to `l1_field.l1_arrays` so the published field and the research
    field cannot disagree about what a column of cloud is.  `profile=False`
    drops the 41-layer volume (the product's operator is closed-form and reads
    tau alone), and `a_surf` is pinned to a scalar because the real albedo is a
    whole-map product computed separately -- see the module docstring.
    """
    from ppv2.field import from_arrays

    base = {"smooth": 0.0, "despeckle": 0, "degrid": 0, "min_speck_px": 0,
            "a_surf": 0.12}
    base.update(cfg or {})
    return from_arrays(fields, base, profile=False)


def band_codes(fields: dict, cfg: dict | None = None) -> dict:
    """Codes for one band, plus the per-variable invalid masks of the gate."""
    col = band_products(fields, cfg)
    phase = np.asarray(fields.get("cloud_phase", np.full(col.shape, np.nan)),
                       np.float32)
    raw_tau = np.asarray(fields.get("cloud_optical_depth",
                                    np.full(col.shape, np.nan)), np.float32)
    is_cloud = np.isin(np.nan_to_num(phase, nan=-1.0), CLOUD_PHASES)
    masks = {
        "phase": ~np.isfinite(phase),
        "tau": is_cloud & ~np.isfinite(raw_tau),
    }
    for name in ("cloud_top_height", "cloud_bottom_height", "surface_type"):
        v = fields.get(name)
        if v is None:
            continue
        v = np.asarray(v, np.float32)
        masks[name] = (is_cloud & ~np.isfinite(v)) if name != "surface_type" \
            else ~np.isfinite(v)
    return {
        "tau": pack.tau_encode(col.tau),
        "flags": pack.flags_encode(col.ice, col.tau_sat, col.no_retrieval),
        "cth_km": np.asarray(col.cth, np.float32),
        "cbh_km": np.asarray(col.cbh, np.float32),
        "masks": masks,
    }


# ---------------------------------------------------------------------------
# Surface albedo: the one whole-plane pass
# ---------------------------------------------------------------------------
# The albedo used when the granule does not carry a land-cover class.  This is
# `l1_field.SURFACE_ALBEDO`'s own fallback and roughly the open-ocean value;
# land is brighter (0.12 - 0.28), so thin cloud over land is under-lit.
ALBEDO_FALLBACK = 0.12


def albedo_plane(h, lat: np.ndarray, lon: np.ndarray,
                 divisor: int = AUX_DIVISOR, log=logger.info,
                 source: dict | None = None) -> np.ndarray:
    """Whole-globe surface albedo as a uint8 code plane at 1/divisor resolution.

    `l1_field.surface_albedo` is called once, on the full 3 km class plane,
    because it is a whole-map operation (see the module docstring).  Its 3.1 GB
    peak is paid here, before the code planes are allocated.

    **`surface_type` is optional, and NASA stopped shipping it.**  Measured:
    the 2026-11-22 v2b granule has 38 variables including `surface_type`; the
    2026-12-06 one has 37 and no land-cover variable at all.  The cloud field
    does not depend on it, so its absence degrades one channel instead of
    failing the run -- but it has to be *said*, in `root.json` and in
    `metrics.json`, because a flat 0.12 plane and a real land-cover map are
    indistinguishable once encoded.
    """
    from l1_field import surface_albedo

    if "surface_type" not in h:
        log(f"  本文件没有 surface_type（NASA v2b 已移除），"
            f"地表反照率退化为常数 {ALBEDO_FALLBACK}")
        if source is not None:
            source["albedo"] = "constant"
            source["albedo_value"] = ALBEDO_FALLBACK
        hny, hnx = lat.size // divisor, lon.size // divisor
        codes = np.full((hny, hnx), round(ALBEDO_FALLBACK * 255), np.uint8)
        return codes
    if source is not None:
        source["albedo"] = "gcc surface_type"

    st = read_plane(h, "surface_type", lat.size, lon.size)
    log(f"  表面类型已读 {st.shape}，计算反照率（整幅，峰值约 3 GB）")
    a = surface_albedo({"surface_type": st, "lat": lat, "lon": lon}, st.shape,
                       dlon=float(np.median(np.diff(lon))))
    del st
    if divisor > 1:
        a = halve_plane(a, divisor)
    codes = np.clip(np.round(np.nan_to_num(a, nan=0.13) * 255.0), 0, 255).astype(np.uint8)
    log(f"  反照率 {codes.shape} 码 {int(codes.min())}..{int(codes.max())}")
    return codes


# ---------------------------------------------------------------------------
# The two entry points
# ---------------------------------------------------------------------------
def codes_global(path_or_url: str, band_rows: int = BAND_ROWS,
                 divisor: int = AUX_DIVISOR, log=logger.info) -> CodePlanes:
    """Assemble the whole globe's code planes from a granule, band by band."""
    divisor = max(1, int(divisor))
    band_rows = max(divisor, int(band_rows))
    if band_rows % divisor:
        raise ValueError(f"band_rows {band_rows} 必须是 divisor {divisor} 的整数倍")

    source_info = {"albedo": "unknown"}
    with open_source(path_or_url) as (h, lat, lon):
        ny, nx = lat.size, lon.size
        n_bands = (ny + band_rows - 1) // band_rows
        log(f"  GCC {ny}x{nx}，{n_bands} 带读取：{path_or_url}")

        alb = albedo_plane(h, lat, lon, divisor, log=log, source=source_info)

        tau = np.zeros((ny, nx), np.uint8)
        flags = np.zeros((ny, nx), np.uint8)
        hny, hnx = ny // divisor, nx // divisor
        cth = np.zeros((hny, hnx), np.float32)
        cbh = np.zeros((hny, hnx), np.float32)

        # Only variables the file actually carries.  Creating an accumulator
        # for an absent one makes it unreadable by construction -- `seen.all()`
        # is False -- and the gate then rejects every granule from a NASA
        # release that dropped a variable, which is what 2026-12-06 did to
        # `surface_type`.  A missing optional variable is a degraded channel,
        # not a failed read.
        hs = {name: health_mod.variable_health(lat, name)
              for name in ("phase", "tau", "cloud_top_height",
                           "cloud_bottom_height", "surface_type")
              if name in ("phase", "tau") or name in h}

        for i, (y0, y1) in enumerate(bands(ny, band_rows)):
            f = read_band(h, VARIABLES, y0, y1, nx, log=log)
            f["lat"] = lat[y0:y1]
            f["lon"] = lon
            out = band_codes(f)
            tau[y0:y1] = out["tau"]
            flags[y0:y1] = out["flags"]
            oy0, oy1 = y0 // divisor, y1 // divisor
            cth[oy0:oy1] = halve_plane(out["cth_km"], divisor)
            cbh[oy0:oy1] = halve_plane(out["cbh_km"], divisor)
            for name, mask in out["masks"].items():
                hs[name].add_band(mask, y0)
            del f, out
            log(f"  带 {i + 1}/{n_bands} 完成（行 {y0}:{y1}）")

    hlat, hlon = coarse_axes(lat, lon, divisor)
    return CodePlanes(
        tau=CodePlane(tau, lat, lon),
        flags=CodePlane(flags, lat, lon),
        cth=CodePlane(pack.height_encode(np.nan_to_num(cth, nan=0.0)), hlat, hlon),
        cbh=CodePlane(pack.height_encode(np.nan_to_num(cbh, nan=0.0)), hlat, hlon),
        albedo=CodePlane(alb, hlat, hlon),
        health={k: v.finalize() for k, v in hs.items()},
        source=str(path_or_url),
        source_info=source_info,
    )


def codes_window(fields: dict, cfg: dict | None = None) -> CodePlanes:
    """Code planes for one already-read window (the regional path).

    Same codes as `codes_global`, but everything is at the window's own axes
    and the albedo comes from the window's own `surface_type` -- for a region
    that is the correct filter, which is why the regional path keeps using it.
    """
    from ppv2.field import from_arrays

    col = from_arrays(fields, cfg, profile=False)
    out = band_codes(fields, cfg)
    alb = np.clip(np.round(np.nan_to_num(col.a_surf, nan=0.13) * 255.0),
                  0, 255).astype(np.uint8)
    hs = {}
    for name, mask in out["masks"].items():
        acc = health_mod.variable_health(col.lat, name)
        acc.add(mask)
        hs[name] = acc.finalize()
    return CodePlanes(
        tau=CodePlane(out["tau"], col.lat, col.lon),
        flags=CodePlane(out["flags"], col.lat, col.lon),
        cth=CodePlane(pack.height_encode(out["cth_km"]), col.lat, col.lon),
        cbh=CodePlane(pack.height_encode(out["cbh_km"]), col.lat, col.lon),
        albedo=CodePlane(alb, col.lat, col.lon),
        health=hs,
        source=str(fields.get("path", "")),
    )
