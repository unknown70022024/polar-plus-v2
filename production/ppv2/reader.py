"""ppv2.reader -- read a whole GCC granule without holding it.

Why this module exists
----------------------
A v2b granule is 6480 x 12960 (84 Mpx) and the pipeline consumes six of its
variables.  Read as float32 that is 2.0 GB before anything is computed, and
the research L1 turns each window into a 41-layer volume, which at this size
would be 13 GB.  A GitHub runner does not have it and neither does a laptop
that is also running a browser.

The field, however, never needs two rows at once for the part it publishes:
tau, phase, CTH/CBH and surface type all become pointwise codes.  So the
granule is read in latitude bands and each band is turned into codes and
dropped.  The only whole-globe products are the six small code planes
(84 MB each as uint8) and the surface albedo, which is the one genuinely
non-local quantity -- it is computed in one piece on purpose, see
`ppv2.mosaic`.

A band is a contiguous run of rows in the source's own axis order (latitude
descending), addressed by absolute row index so the caller can place the codes
without knowing whether it is reading a laptop copy or a range read from NASA.

Remote reads
------------
`common.open_gcc` already gives a seekable HDF5 handle over HTTP range reads,
so a band costs the chunks that overlap it and nothing else.  Bands are
deliberately large (6 deg = 360 rows) because each one is a round trip.
"""
from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Rows per band.  360 rows is 10 deg of latitude: 18 bands for the globe, so
# 18 x 6 variables = 108 range requests remotely, and 360 x 12960 float32
# = 19 MB per variable in flight.
BAND_ROWS = 360


@contextmanager
def open_source(path_or_url: str, log=logger.info):
    """Open a local GCC file or a remote one with range reads.

    Yields (handle, lat, lon).  The axes are read once, in full: they are
    kilobytes, and every later step needs them whole.
    """
    from common import open_gcc

    h, owner = open_gcc(str(path_or_url))
    try:
        lat = np.asarray(h["lat"][:], np.float32)
        lon = np.asarray(h["lon"][:], np.float32)
        yield h, lat, lon
    finally:
        h.close()
        if owner is not None:
            owner.close()


def bands(n_rows: int, band_rows: int = BAND_ROWS):
    """Yield (y0, y1) covering [0, n_rows) with the last band shortened."""
    step = max(1, int(band_rows))
    for y0 in range(0, int(n_rows), step):
        yield y0, min(int(n_rows), y0 + step)


def read_band(h, variables, y0: int, y1: int, nx: int, stride: int = 1,
              log=logger.info) -> dict:
    """Decode one band of every variable, in the file's own row order."""
    from common import read_gcc_window

    out = read_gcc_window(h, int(y0), int(y1), 0, int(nx), list(variables),
                          int(stride), log=log)
    out.pop("valid_frac", None)
    return out


def read_plane(h, name: str, ny: int, nx: int,
               band_rows: int = BAND_ROWS) -> np.ndarray:
    """Read one variable's full plane, band by band, as float32.

    Only for the variables whose *whole* plane is genuinely needed (surface
    type, which feeds a non-local filter).  84 Mpx float32 = 336 MB, so this
    is used exactly once per run.
    """
    from common import decode_gcc, GCC_SPEC

    scale, fill, lo, hi = GCC_SPEC[name]
    d = h[name]
    out = np.empty((int(ny), int(nx)), np.float32)
    for y0, y1 in bands(ny, band_rows):
        out[y0:y1] = decode_gcc(d[0, y0:y1, :], scale, fill, lo, hi)
    return out


def read_axes(path_or_url: str):
    """(lat, lon) only -- cheap enough to use for candidate inspection."""
    with open_source(path_or_url) as (_h, lat, lon):
        return lat, lon
