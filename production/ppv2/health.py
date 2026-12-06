"""ppv2.health -- did the file actually contain the things we consume?

Why this module exists
----------------------
NASA's hourly GCC files are published at HH:00Z and keep being rewritten for
hours afterwards (measured Last-Modified advances of +2 h to +8 h).  Every
variable in the file carries data of its own, and this pipeline consumes six
of them.  The file-level signals people normally reach for --

    Content-Length, Last-Modified, granule counts, total size

-- say nothing useful: the file can still be growing for reasons unrelated to
the variables we read, and it can already look "finalised" while one of them
is missing whole latitude bands.

So the gate measures the variables themselves, in area, before the rest of the
file is trusted.

The measurement
---------------
For each consumed variable:

    unfillable_pct = 100 * sum over rows with |lat| < REPAIRABLE_LAT of
                              (row invalid fraction * row area share)

Rows are weighted by their exact spherical area, ``sin(hi) - sin(lo)``, not by
the midpoint approximation, because a row at the pole is a tenth the area of a
row at the equator.

There is deliberately **no** allowance inside |lat| >= REPAIRABLE_LAT: a polar
gap is real data loss that this product reports as a lower bound
(``FLAG_TAU_SAT``), never as a filled value.

What this replaced
------------------
The v1 pipeline counted 405x810 sub-blocks that were >=95% invalid and rejected
at four of them.  Measured over 45 real files that count was wrong in both
directions at once: a block is a fixed pixel count, so it covers 0.060% of the
globe at the pole and 0.610% at the equator (10.2x spread); >=95% is a cliff,
so the verdict tracked the *shape* of the damage rather than its size; and it
ignored whether the loss was recoverable.  The result was that accept/reject
was not even monotone in data loss -- a file missing 5.69% of the globe was
accepted while one missing 3.87% was rejected.  This module keeps the area
measurement and demotes the dead-block count to a diagnostic.

Everything here is defensive.  It runs on every invocation, including the very
first one, and no failure may abort a run: every entry point returns a usable
value instead of raising.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from ppv2.config import (GATE_ENFORCE, REPAIRABLE_LAT, SECONDARY_MAX_PCT,
                         UNFILLABLE_MAX_PCT)

logger = logging.getLogger(__name__)

# GCC's grid: 6480 rows from +90 to -90 at 1/36 degree.
DEFAULT_ROWS = 6480
DEFAULT_LAT0 = 90.0
DEFAULT_DLAT = -1.0 / 36.0


def row_edges(n_rows: int = DEFAULT_ROWS, lat0: float = DEFAULT_LAT0,
              dlat: float = DEFAULT_DLAT) -> tuple[np.ndarray, np.ndarray]:
    """Latitude edges (lo, hi) of every row.  lo is the southern edge."""
    top = lat0 + np.arange(n_rows) * dlat
    bot = top + dlat
    return np.minimum(top, bot), np.maximum(top, bot)


def row_area_weights(n_rows: int = DEFAULT_ROWS, lat0: float = DEFAULT_LAT0,
                     dlat: float = DEFAULT_DLAT) -> np.ndarray:
    """Spherical area share of each row, summing to 2 (one hemisphere is 1).

    Uses sin(hi) - sin(lo), the exact band area on the unit sphere.  The
    weights are normalised so that sum(w) == 2 exactly, i.e. w/2 is the
    fraction of the globe in that row.
    """
    lo, hi = row_edges(n_rows, lat0, dlat)
    w = np.sin(np.radians(hi)) - np.sin(np.radians(lo))
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        return np.full(n_rows, 2.0 / max(n_rows, 1))
    return w * (2.0 / total)


def row_centres(n_rows: int = DEFAULT_ROWS, lat0: float = DEFAULT_LAT0,
                dlat: float = DEFAULT_DLAT) -> np.ndarray:
    return lat0 + (np.arange(n_rows) + 0.5) * dlat


def unfillable_row_mask(n_rows: int = DEFAULT_ROWS, lat0: float = DEFAULT_LAT0,
                        dlat: float = DEFAULT_DLAT,
                        repair_lat: float = REPAIRABLE_LAT) -> np.ndarray:
    """True for rows whose loss nothing can repair (|lat| < repair_lat)."""
    return np.abs(row_centres(n_rows, lat0, dlat)) < repair_lat


def variable_health(lat: np.ndarray, name: str,
                    repair_lat: float = REPAIRABLE_LAT) -> "VariableHealth":
    """Accumulator sized to the actual latitude grid of a read.

    Uses the rows that were read, not the whole-globe grid: a regional read has
    its own row edges, and pretending it has 6480 of them would mark every
    variable unreadable.
    """
    lat = np.asarray(lat, np.float64)
    n = lat.size
    if n >= 2:
        mid = 0.5 * (lat[:-1] + lat[1:])
        lo = np.concatenate([[lat[0] + 0.5 * (lat[0] - lat[1])], mid])
        hi = np.concatenate([mid, [lat[-1] - 0.5 * (lat[-2] - lat[-1])]])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        w = np.sin(np.radians(hi)) - np.sin(np.radians(lo))
        w = np.abs(w)
        tot = float(w.sum())
        w = w * (2.0 / tot) if tot > 0 else np.full(n, 2.0 / n)
        centre = 0.5 * (lo + hi)
        mask = np.abs(centre) < repair_lat
    else:
        w = np.ones(n)
        mask = np.abs(lat) < repair_lat
    acc = VariableHealth(name, n_rows=n)
    acc.w = w
    acc.mask = mask
    acc.frac = np.zeros(n, np.float64)
    acc.seen = np.zeros(n, bool)
    return acc


@dataclass
class Health:
    """One variable's completeness verdict.  Immutable in practice."""
    name: str
    unfillable_pct: float = 0.0      # area-weighted loss nothing can repair
    global_pct: float = 0.0          # area-weighted loss everywhere
    rows_seen: int = 0
    worst_row: int = -1
    worst_row_pct: float = 0.0
    dead_blocks: int = 0             # diagnostic only, never decides anything
    finite: bool = True

    @property
    def summary(self) -> str:
        if not self.finite:
            return f"{self.name}: 无法评估（读取失败），按不通过处理"
        return (f"{self.name}: 不可修复缺失 {self.unfillable_pct:.3f}%"
                f"（全球 {self.global_pct:.3f}%，最差行 {self.worst_row}"
                f" = {self.worst_row_pct:.1f}%）")


class VariableHealth:
    """Accumulates one variable's invalid fraction, band by band.

    Streaming rather than whole-array so a tiled or banded read can feed it
    without materialising a 6480x12960 array of booleans per variable.
    """

    def __init__(self, name: str, n_rows: int = DEFAULT_ROWS,
                 lat0: float = DEFAULT_LAT0, dlat: float = DEFAULT_DLAT,
                 repair_lat: float = REPAIRABLE_LAT):
        self.name = name
        self.n_rows = int(n_rows)
        self.w = row_area_weights(self.n_rows, lat0, dlat)
        self.mask = unfillable_row_mask(self.n_rows, lat0, dlat, repair_lat)
        self.frac = np.zeros(self.n_rows, np.float64)
        self.seen = np.zeros(self.n_rows, bool)
        self._failed = False

    def add_band(self, invalid_band: np.ndarray, row0: int) -> None:
        """Add rows [row0, row0+n) of a boolean invalid mask.  Never raises."""
        try:
            band = np.asarray(invalid_band, dtype=bool)
            if band.ndim == 1:
                band = band[:, None]
            n = band.shape[0]
            row0 = int(row0)
            if row0 < 0 or row0 + n > self.n_rows:
                logger.warning("%s: band %d+%d outside the grid", self.name, row0, n)
                self._failed = True
                return
            frac = band.mean(axis=1)
            self.frac[row0:row0 + n] = frac
            self.seen[row0:row0 + n] = True
        except Exception:                               # noqa: BLE001 - defensive
            logger.warning("%s: band %d could not be evaluated", self.name, row0,
                           exc_info=True)
            self._failed = True

    def add(self, invalid: np.ndarray) -> None:
        """Add a whole-grid invalid mask (convenience for tests and small crops)."""
        self.add_band(invalid, 0)

    def exceeded(self, limit: float) -> bool:
        """True when the unfillable loss is over ``limit`` percent."""
        v = self.unfillable_pct()
        return (not np.isfinite(v)) or v > float(limit)

    def unfillable_pct(self) -> float:
        if self._failed or not self.seen.all():
            return float("nan")
        sel = self.mask & self.seen
        # fraction of the whole globe, so a polar-only loss reads small
        return float((self.frac[sel] * self.w[sel]).sum() / self.w.sum() * 100.0)

    def global_pct(self) -> float:
        if self._failed or not self.seen.all():
            return float("nan")
        return float((self.frac[self.seen] * self.w[self.seen]).sum()
                     / self.w.sum() * 100.0)

    def finalize(self) -> Health:
        """Close the accumulator.  Never raises; a failed read is a failure."""
        try:
            if self._failed or not self.seen.all():
                return Health(self.name, finite=False)
            sel = self.mask & self.seen
            per_row = np.where(sel, self.frac, -1.0)
            j = int(np.argmax(per_row)) if per_row.size else -1
            return Health(
                name=self.name,
                unfillable_pct=self.unfillable_pct(),
                global_pct=self.global_pct(),
                rows_seen=int(self.seen.sum()),
                worst_row=j,
                worst_row_pct=float(per_row[j] * 100.0) if j >= 0 else 0.0,
                dead_blocks=0,
                finite=True,
            )
        except Exception:                               # noqa: BLE001 - defensive
            logger.warning("%s: finalize failed", self.name, exc_info=True)
            return Health(self.name, finite=False)


def count_dead_blocks(invalid: np.ndarray, sub_rows: int = 405,
                      sub_cols: int = 810, frac: float = 0.95) -> int:
    """Diagnostic only -- the v1 gate's old criterion, kept for comparisons.

    It no longer decides anything: a block is a fixed pixel count, so the same
    count means 10.2x more globe at the equator than at the pole.
    """
    try:
        a = np.asarray(invalid, dtype=bool)
        ny, nx = a.shape
        sy, sx = max(ny // sub_rows, 1), max(nx // sub_cols, 1)
        a = a[:sub_rows * sy, :sub_cols * sx]
        blk = a.reshape(sub_rows, sy, sub_cols, sx).mean(axis=(1, 3))
        return int((blk >= frac).sum())
    except Exception:                                   # noqa: BLE001 - defensive
        return 0


@dataclass
class Gate:
    """The whole-file verdict across every consumed variable."""
    ok: bool = False
    enforced: bool = GATE_ENFORCE
    reasons: list = field(default_factory=list)
    healths: dict = field(default_factory=dict)

    def summary(self) -> str:
        head = "通过" if self.ok else "不通过"
        mode = "" if self.enforced else "（影子模式：只记录）"
        return f"完整性 {head}{mode}: " + " | ".join(self.reasons)


def evaluate_gate(healths: dict, enforce: bool | None = None) -> Gate:
    """Decide from per-variable health.  Never raises.

    A variable missing from ``thresholds`` is secondary: it warns and never
    rejects.  An unreadable variable is a rejection regardless of threshold,
    because we cannot tell whether the data is there.
    """
    if enforce is None:
        enforce = GATE_ENFORCE
    g = Gate(enforced=enforce, healths=dict(healths))
    ok = True
    for name, h in healths.items():
        g.reasons.append(h.summary)
        if not h.finite:
            ok = False
            continue
        limit = UNFILLABLE_MAX_PCT.get(name)
        if limit is None:
            if h.unfillable_pct > SECONDARY_MAX_PCT:
                g.reasons.append(f"  {name} 超过次要门限 {SECONDARY_MAX_PCT}%"
                                 f"（只告警，不拦截）")
            continue
        if h.unfillable_pct > limit:
            ok = False
    # `ok` is the raw verdict; whether it stops the run is the caller's
    # decision (see Gate.enforced), which is what makes shadow mode possible.
    g.ok = ok
    if not enforce:
        g.reasons.append("门限未启用（影子模式），本结果只写进日志")
    return g
