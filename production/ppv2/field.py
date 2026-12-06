"""ppv2.field -- L1: the six consumed GCC variables become one column field.

Nothing here knows about cameras, pixels, encodings or the Moon.  It answers
one question per column: how much cloud is there, at what heights, what phase,
and what is the surface underneath.  The radiative consequence of all that is
`ppv2.operator`.

The GCC variables consumed (out of the 11 in the file's spec) are listed in
`CONSUMED`.  `ref_0.63um`, `solar_zenith`, `cloud_emittance`, `view_zenith`,
`relative_time` and `satellite_ID` are deliberately not read: the first is the
validation truth and must never enter the product; the geometry is recomputed
from the epoch (so day and night use the same code path); and the last two are
diagnostics the product does not yet expose.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# The research modules this pipeline reuses (l1_field, common) live one level
# up, at the repository root.  Importing them here rather than copying them is
# deliberate: the production path and the research path must not be able to
# disagree about what a column of cloud means.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# name -> (scale, fill) for the variables this pipeline consumes.
CONSUMED = {
    "cloud_optical_depth": (0.01, 65535),
    "cloud_top_height": (0.001, 65535),
    "cloud_bottom_height": (0.001, 65535),
    "cloud_eff_height": (0.001, 65535),
    "cloud_phase": (1.0, 127),
    "surface_type": (1.0, 255),
}

# Phase classes GCC uses.  0 and 4 are not cloud; 2/6/7 are ice.
CLEAR_PHASE = (0, 4)
ICE_PHASE = (2, 6, 7)
# Phase classes that mean "there is cloud here".  The complement of CLEAR_PHASE
# plus the fill value, spelled out because the gate and the flag have to agree.
CLOUD_PHASES = (1, 2, 3, 5, 6, 7)


@dataclass
class ColumnField:
    """One region of the world, as columns on GCC's 3 km grid."""
    lat: np.ndarray           # (ny,) descending
    lon: np.ndarray           # (nx,) ascending
    tau: np.ndarray           # (ny, nx) optical depth, 0 for clear
    ice: np.ndarray           # (ny, nx) bool
    cth: np.ndarray           # (ny, nx) km
    cbh: np.ndarray           # (ny, nx) km
    a_surf: np.ndarray        # (ny, nx) Lambertian albedo
    tau_sat: np.ndarray       # (ny, nx) bool, tau sits on the 32.00 night cap
    no_retrieval: np.ndarray  # (ny, nx) bool, tau is our fill, not a measurement
    time: object = None

    @property
    def shape(self):
        return self.tau.shape

    def summary(self) -> str:
        cf = float((self.tau > 0.05).mean())
        return (f"grid {self.shape}, 中心 {self.lat[self.shape[0] // 2]:.2f}"
                f"{'N' if self.lat[self.shape[0] // 2] >= 0 else 'S'} "
                f"{self.lon[self.shape[1] // 2]:.2f}E, 云量 {cf:.2f}, "
                f"τ 封顶 {(self.tau_sat).mean() * 100:.1f}%, "
                f"无反演 {(self.no_retrieval).mean() * 100:.1f}%")


def from_arrays(fields: dict, cfg: dict | None = None, log=logger.info,
                profile: bool = True) -> ColumnField:
    """Build a ColumnField from decoded GCC arrays.

    `fields` uses the names in CONSUMED plus `lat`/`lon`.  The heavy lifting
    (clear masking, the 32.00 cap flag, the surface albedo LUT) is delegated to
    `l1_field.l1_arrays` so the production path and the research path cannot
    disagree about what a column means.

    `profile=False` drops the 41-layer extinction/temperature volumes, which
    the closed-form operator does not read.  That is what makes a banded
    whole-globe read possible.
    """
    from l1_field import l1_arrays

    cfg = dict(cfg or {})
    arr = l1_arrays(fields, {"smooth": 0.0, "despeckle": 0, "degrid": 0,
                             "min_speck_px": 0, **cfg}, log=log, profile=profile)

    tau = np.asarray(arr["tau"], np.float64)
    phase = np.asarray(fields.get("cloud_phase", np.full(tau.shape, np.nan)),
                       np.float64)
    clear = arr["clear"].astype(bool)
    # no_retrieval: tau is our zero, not a measurement.  Two ways that happens,
    # and both must be flagged, because the client cannot tell them from real
    # clear sky otherwise:
    #   phase fill                     -> the retrieval produced nothing here
    #   phase says cloud, tau missing  -> a cloud with no optical depth
    # A *clear* classification is a measurement ("no cloud"), so it is not a
    # gap.  Without this, `FLAG_NO_RETRIEVAL` could never be set at all: every
    # pixel that reaches here has already been forced to a finite tau.
    raw_tau = np.asarray(fields.get("cloud_optical_depth",
                                    np.full(tau.shape, np.nan)), np.float64)
    is_cloud_phase = np.isin(np.nan_to_num(phase, nan=-1.0), CLOUD_PHASES)
    no_ret = (~np.isfinite(phase)) | (is_cloud_phase & ~np.isfinite(raw_tau))

    return ColumnField(
        lat=np.asarray(fields["lat"], np.float32),
        lon=np.asarray(fields["lon"], np.float32),
        tau=tau,
        ice=np.asarray(arr["ice"], bool),
        cth=np.asarray(arr["cth"], np.float64),
        cbh=np.asarray(arr["cbh"], np.float64),
        a_surf=np.asarray(arr["a_surf"], np.float64),
        tau_sat=np.asarray(arr["tau_sat"], bool),
        no_retrieval=no_ret,
    )


def read_gcc(path_or_url: str, lat0: float, lat1: float, lon0: float,
             lon1: float, log=logger.info) -> dict:
    """Read the consumed variables for one lat/lon window from a GCC file.

    Works for a local file and for an HTTP URL (range reads), because the
    upstream reader does not care which it is.
    """
    from common import read_gcc_region
    return read_gcc_region(path_or_url, lat0, lat1, lon0, lon1,
                           variables=list(CONSUMED), log=log)
