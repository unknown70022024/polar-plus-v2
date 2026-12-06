"""ppv2.build -- code planes -> the published cube pyramid.

One run turns one granule into:

    <out>/L0/tau/{face}.webp      L0/flags/{face}.webp
    <out>/L1/tau/{face}.webp      L1/flags/{face}.webp
    <out>/L2/tau/{face}.webp      L2/flags/{face}.webp
    <out>/aux/cth/{face}.webp     aux/cbh/{face}.webp   aux/albedo/{face}.webp
    <out>/root.json               <- the manifest clients poll
    <out>/metrics.json            <- the self-audit

Levels exist because the two consumers resolve different things: a 4K
wallpaper whose Earth disc is 1600 px needs 4.0 Mpx of sphere (L1 = 6.29 Mpx),
and only a full-screen close-up needs L2 (25.2 Mpx).  Nothing is discarded --
each client fetches the level its screen can show.

Everything is projected from **codes**, never from the physical field.  That is
deliberate: the codes are what the client receives, so encoding first means the
published image is exactly the array whose error was measured (8 bits:
max|dR| = 0.0036).  Projecting first and encoding per-face would quantise after
resampling and could not be reasoned about the same way.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ppv2 import cube, operator, pack
from ppv2.config import (DEFAULT_LEVEL, FACES, HEIGHT_DIVISOR, HEIGHT_HI,
                         HEIGHT_LO, LEVELS, ROOT_BASE_KEY, ROOT_LEVELS_KEY,
                         ROOT_OPERATOR_KEY, ROOT_TS_KEY, ROOT_VERSION_KEY,
                         pipeline_version)
from ppv2.mosaic import CodePlane, CodePlanes

logger = logging.getLogger(__name__)

HEIGHT_LEVEL = "L1"          # aux ships at half of L1's edge (512)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def face_codes(plane: CodePlane, n: int) -> list:
    """Project one code plane onto the six faces at edge ``n``.

    The one place a code image meets the cube.  `sample_equirect` interpolates
    bilinearly and the result is rounded *here*, so every consumer -- regional
    run, global run, QC render -- gets the same image from the same plane.
    """
    # `sample_equirect` works in float64, so this conversion happens anyway:
    # a global 84 Mpx plane costs 672 MB for the duration of one level.  That
    # was left alone deliberately -- the run's peak is the 3.1 GB surface
    # albedo pass, which happens earlier, so pushing float32 through the
    # projection would buy nothing measurable and would change the rounding of
    # every face image by a 0.5-code tie.
    src = np.asarray(plane.codes, np.float64)
    return [np.round(f).clip(0, 255).astype(np.uint8)
            for f in cube.to_faces(src, plane.lat, plane.lon, n)]


def write_faces(plane: CodePlane, n: int, path_tmpl: str, out: Path) -> list:
    """Encode one plane's six face images and return the files written."""
    faces = face_codes(plane, n)
    wrote = []
    for name, f in zip(FACES, faces):
        p = out / path_tmpl.format(face=name)
        pack.save_webp(f, p)
        wrote.append(p)
    return wrote


def build_level(planes: CodePlanes, level: str, out: Path,
                want_flags: bool = True) -> dict:
    """Project and encode one level.  Returns its manifest entry."""
    n = LEVELS[level]
    wrote = write_faces(planes.tau, n, f"{level}/tau/{{face}}.webp", out)
    if want_flags:
        wrote += write_faces(planes.flags, n, f"{level}/flags/{{face}}.webp", out)

    return {
        "name": level,
        "px": n,
        "bytes": int(sum(p.stat().st_size for p in wrote)),
        "sha256": hashlib.sha256(
            b"".join(_sha256(p).encode() for p in wrote)).hexdigest()[:16],
        "tau": f"{level}/tau/{{face}}.webp",
        "flags": (f"{level}/flags/{{face}}.webp" if want_flags else None),
    }


def build_aux(planes: CodePlanes, out: Path) -> dict:
    """Heights and static albedo, at half of L1's edge (512^2 per face).

    Heights are not read by the operator (reflectance depends on tau alone);
    they exist so a renderer can cast sun-ray shadows from cloud tops.  At
    512^2 the cube pixel is 8 km at the equator, which is the resolution the
    source supports once it has been halved to 6 km.
    """
    n = LEVELS[HEIGHT_LEVEL] // HEIGHT_DIVISOR
    entry = {"px": n, "bytes": 0, "cth": "aux/cth/{face}.webp",
             "cbh": "aux/cbh/{face}.webp", "albedo": "aux/albedo/{face}.webp"}
    for name in ("cth", "cbh", "albedo"):
        plane = getattr(planes, name)
        for p in write_faces(plane, n, f"aux/{name}/{{face}}.webp", out):
            entry["bytes"] += p.stat().st_size
    entry["albedo_scale"] = "a_surf = code/255"
    info = planes.source_info or {}
    entry["albedo_source"] = info.get("albedo", "unknown")
    if "albedo_value" in info:
        entry["albedo_value"] = info["albedo_value"]
    return entry


def build(planes: CodePlanes, out: str | Path, base_url: str,
          timestamp: datetime | None = None, levels=tuple(LEVELS),
          source_bytes: int | None = None) -> dict:
    """Write every level plus root.json.  Returns the manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ts = timestamp or datetime.now(timezone.utc)
    stamp = ts.strftime("%Y%m%d_%H%M%S")
    version, _src = pipeline_version()

    entries = [build_level(planes, lv, out) for lv in levels]
    aux = build_aux(planes, out)

    total = sum(lv["bytes"] for lv in entries) + aux["bytes"]
    root = {
        ROOT_BASE_KEY: f"{base_url.rstrip('/')}/",
        ROOT_TS_KEY: stamp,
        ROOT_VERSION_KEY: version,
        ROOT_OPERATOR_KEY: operator.operator_fingerprint(),
        ROOT_LEVELS_KEY: entries,
        "default_level": DEFAULT_LEVEL,
        "faces": list(FACES),
        "aux": aux,
        "encoding": {
            "tau": f"v/255 = log(tau/{pack.TAU_LO})/log({pack.TAU_HI}/{pack.TAU_LO})",
            "tau_range": [pack.TAU_LO, pack.TAU_HI],
            "height_range": [HEIGHT_LO, HEIGHT_HI],
            "flags": {"ice": 1, "tau_sat": 2, "no_retrieval": 4},
            "container": "webp lossless, uint8",
        },
        "grid": {"source": "GCC 3 km",
                 "lat0": float(planes.tau.lat[0]),
                 "lat1": float(planes.tau.lat[-1]),
                 "lon0": float(planes.tau.lon[0]),
                 "lon1": float(planes.tau.lon[-1])},
        "source_file": Path(str(planes.source)).name if planes.source else "",
        "source_bytes": int(source_bytes) if source_bytes else None,
        "field_time": stamp,
        "bytes_total": total,
    }
    (out / "root.json").write_text(json.dumps(root, indent=1), encoding="utf-8")
    logger.info("root.json: %s  version %s  operator %s  %d bytes total",
                stamp, version, root[ROOT_OPERATOR_KEY], total)
    return root
