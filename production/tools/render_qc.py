"""tools/render_qc.py -- look at what was published, as an image.

Three orthographic views, sampled straight out of the published cube faces
(no intermediate grid), run through the same closed-form operator the app runs,
twice: once lit by the Sun and once by the Moon at the same instant.  That is
the whole claim of the product in one picture -- one field, any light.

The display law is linear in reflectance with fixed limits.  No fitted curve,
no gamma, no percentiles: both of this product's display failures were a tuned
curve (a log10 stretch that squeezed three quarters of the range into the
bottom ten of 256 codes) and a physics bug (in-cloud absorption that made every
deck saturate at the same white).

    python tools/render_qc.py --field /tmp/field_global --out qc.png
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ppv2 import cube, operator, pack  # noqa: E402


def load_level(field: Path, level: str = "L2", channel: str = "tau"):
    root = json.loads((field / "root.json").read_text(encoding="utf-8"))
    faces = [pack.load_webp(field / level / channel / f"{n}.webp")
             for n in root["faces"]]
    return root, faces


def sample_cube(faces: list, names: list, d: np.ndarray) -> np.ndarray:
    """Sample the published cube along unit directions -- the product's own
    inverse projection, not a copy of it."""
    return cube.sample_faces(faces, d, names=names)


def light_position(dt: datetime, body: str = "sun") -> tuple:
    """(declination, subsolar longitude) of the Sun or Moon, in degrees."""
    import ephem
    obs = ephem.Observer()
    obs.date = ephem.Date(dt)
    obs.lon, obs.lat, obs.elevation = "0", "0", 0
    obj = ephem.Sun(obs) if body == "sun" else ephem.Moon(obs)
    lon = np.degrees(float(obs.sidereal_time()) - float(obj.ra)) + 180.0
    lon = (lon + 180.0) % 360.0 - 180.0
    return float(np.degrees(obj.dec)), lon


def view_dirs(size: int, view: tuple) -> tuple:
    """Unit directions and a disc mask for an orthographic view."""
    vlat, vlon = np.radians(view)
    c = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    x, y = np.meshgrid(c, -c)
    r2 = x * x + y * y
    inside = r2 <= 1.0
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    east = np.array([-np.sin(vlon), np.cos(vlon), 0.0])
    north = np.array([-np.sin(vlat) * np.cos(vlon),
                      -np.sin(vlat) * np.sin(vlon), np.cos(vlat)])
    up = np.array([np.cos(vlat) * np.cos(vlon),
                   np.cos(vlat) * np.sin(vlon), np.sin(vlat)])
    d = x[..., None] * east + y[..., None] * north + z[..., None] * up
    return d, inside


def light_vector(decl: float, lon: float) -> np.ndarray:
    dl, lo = np.radians(decl), np.radians(lon)
    return np.array([np.cos(dl) * np.cos(lo), np.cos(dl) * np.sin(lo), np.sin(dl)])


def panel(faces, names, view, sun_decl, sun_lon, moon_decl, moon_lon,
          size, rmax) -> np.ndarray:
    d, inside = view_dirs(size, view)
    # Decode *after* sampling: a client interpolates the texture and then
    # decodes, so the QC shows the same quantity the app will.
    tau = np.maximum(pack.tau_decode(sample_cube(faces, names, d)), 0.05)
    mu_sun = np.clip(d @ light_vector(sun_decl, sun_lon), 0.0, 1.0)
    mu_moon = np.clip(d @ light_vector(moon_decl, moon_lon), 0.0, 1.0)
    r_sun = operator.reflectance(tau, np.maximum(mu_sun, 0.03))
    r_moon = operator.reflectance(tau, np.maximum(mu_moon, 0.03))
    r_sun[mu_sun < 0.03] = 0.0
    r_moon[mu_moon < 0.03] = 0.0
    both = np.concatenate([r_sun[None], r_moon[None]], axis=0)
    both[:, ~inside] = np.nan
    return np.clip(both / rmax, 0.0, 1.0)


def main(argv=None) -> int:
    from PIL import Image, ImageDraw

    p = argparse.ArgumentParser()
    p.add_argument("--field", required=True)
    p.add_argument("--out", default="qc.png")
    p.add_argument("--level", default="L2")
    p.add_argument("--size", type=int, default=560)
    p.add_argument("--when", default="", help="ISO instant (default: now)")
    p.add_argument("--rmax", type=float, default=0.62, help="linear stretch top")
    a = p.parse_args(argv)

    when = (datetime.fromisoformat(a.when.replace("Z", "+00:00"))
            if a.when else datetime.now(timezone.utc))
    root, faces = load_level(Path(a.field), a.level)
    names = root["faces"]
    sun = light_position(when, "sun")
    moon = light_position(when, "moon")
    illum = float(__import__("ephem").Moon(when).moon_phase)

    print(f"时刻 {when:%Y-%m-%d %H:%M}Z  太阳 赤纬 {sun[0]:.1f}° 直射 {sun[1]:.1f}°")
    print(f"                      月亮 赤纬 {moon[0]:.1f}° 直射 {moon[1]:.1f}°"
          f" 相位 {illum * 100:.0f}%")
    print(f"线性显示 0..{a.rmax}，{a.level} {faces[0].shape[0]}²")

    views = [(sun[0], sun[1]), (sun[0], sun[1] - 110.0), (sun[0], sun[1] + 110.0)]
    rows = []
    for v in views:
        rows.append(panel(faces, names, v, *sun, *moon, a.size, a.rmax))
    # each panel is (2, size, size): row 0 sun, row 1 moon
    img = np.concatenate([np.concatenate([p[0] for p in rows], axis=1),
                          np.concatenate([p[1] for p in rows], axis=1)], axis=0)
    rgb = (np.where(np.isnan(img), 0.02, img) * 255).astype(np.uint8)
    im = Image.fromarray(np.dstack([rgb] * 3))
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), f"sun  {when:%Y-%m-%d %H:%M}Z", fill=(255, 255, 255))
    dr.text((8, a.size + 6), f"moon  illum {illum * 100:.0f}%", fill=(255, 255, 255))
    im.save(a.out)
    print(f"写出 {a.out}")

    # the same numbers the picture shows, so the claim is checkable in text
    d, inside = view_dirs(a.size, views[0])
    # Decode *after* sampling: a client interpolates the texture and then
    # decodes, so the QC shows the same quantity the app will.
    tau = np.maximum(pack.tau_decode(sample_cube(faces, names, d)), 0.05)
    r = operator.reflectance(tau, np.maximum(np.clip(d @ light_vector(*sun), 0.03, 1.0), 0.03))
    r = r[inside]
    print(f"第一视图：R p10/p50/p90 = {np.percentile(r, 10):.3f}/"
          f"{np.percentile(r, 50):.3f}/{np.percentile(r, 90):.3f}，"
          f"落在 0.62 以上的比例 {(r > 0.62).mean() * 100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
