"""ppv2.cli -- one command turns one GCC granule into the published field.

    # the newest complete granule, whole globe, published
    python -m ppv2.cli --out out_field --publish

    # a specific file, anywhere
    python -m ppv2.cli --gcc data/v2b_1700.nc --out out_field

    # a window, for QC
    python -m ppv2.cli --gcc data/v2b_1700.nc \
        --lat0 20 --lat1 36 --lon0 100 --lon1 118 --out out_cn

Exit codes: 0 published (or built locally), 2 gate rejected, 3 nothing to do,
4 the source file changed while we were reading it, 1 error.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ppv2 import build as build_mod
from ppv2 import fetch, mosaic, operator
from ppv2.config import (GATE_ENFORCE, LEVELS, ROOT_OPERATOR_KEY, ROOT_TS_KEY,
                         describe_base_url, pipeline_version, public_base_url)
from ppv2.health import evaluate_gate

logger = logging.getLogger("ppv2")


def parse_time(text: str) -> datetime:
    t = str(text).strip().replace("Z", "+00:00")
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M%z", "%Y%m%d_%H%M%S"):
        try:
            d = datetime.strptime(t, fmt)
            return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"无法解析时间 {text!r}（用 2026-11-22T17:00:00Z 或 20261122_170000）")


def time_from_name(path_or_url: str) -> datetime | None:
    """Nominal time of a granule, from its name.  None when it has none."""
    import re
    m = re.search(r"glob-comp\.(\d{7})\.(\d{2})00\.3km\.nc", str(path_or_url))
    if not m:
        return None
    try:
        d = datetime.strptime(m.group(1), "%Y%j").replace(
            hour=int(m.group(2)), tzinfo=timezone.utc)
        return d
    except ValueError:
        return None


def _read_json(path: Path) -> dict | None:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                   # noqa: BLE001 - defensive
        pass
    return None


def is_global(lat0, lat1, lon0, lon1) -> bool:
    return (lat0 <= -89.99 and lat1 >= 89.99 and lon1 - lon0 >= 359.9)


def change_vs_live(planes, faces: list | None) -> dict:
    """How far the new L0 field moved from what is published.

    Compared in code space on the L0 tau faces, which is what a client sees at
    a glance.  The number is logged and shipped in metrics.json; whether it
    suppresses a publication is the caller's decision, because the threshold
    for "the field has not moved" is not yet measured (plan M0).
    """
    if not faces:
        return {"live": False}
    new = build_mod.face_codes(planes.tau, LEVELS["L0"])
    if len(new) != len(faces):
        return {"live": False, "reason": "面数不一致"}
    d = []
    for a, b in zip(new, faces):
        if a.shape != b.shape:
            return {"live": False, "reason": "尺寸不一致"}
        cloud = (a > 0) | (b > 0)
        if cloud.any():
            d.append(np.abs(a[cloud].astype(np.int16) - b[cloud].astype(np.int16)))
    if not d:
        return {"live": True, "cloud_px": 0}
    dd = np.concatenate(d)
    return {"live": True, "n": int(dd.size),
            "p50_code": float(np.percentile(dd, 50)),
            "p95_code": float(np.percentile(dd, 95)),
            "changed_frac_gt8": float((dd > 8).mean())}


def resolve_source(a, base_url: str, version: str) -> dict:
    """(source, nominal time, how it was chosen).  Never raises for "none"."""
    if a.at:
        when = parse_time(a.at)
        cand = fetch.with_size(fetch.Candidate(when=when, url=fetch.url_for(when)))
        if not cand.available:
            return {"source": None, "time": when, "how": f"--at {a.at} 不可用"}
        return {"source": cand.url, "time": when, "size": cand.size,
                "how": f"--at {a.at}"}
    if a.gcc:
        ts = parse_time(a.time) if a.time else time_from_name(a.gcc)
        if ts is None and not str(a.gcc).startswith("http"):
            p = Path(a.gcc)
            if p.exists():
                ts = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc)
        return {"source": a.gcc, "time": ts, "how": "--gcc 指定"}

    live = bool(base_url) and base_url.startswith("http") \
        and "localhost" not in base_url and "127.0.0.1" not in base_url
    root = fetch.live_root(base_url) if live else None
    local_root = _read_json(Path(a.out) / "root.json")
    floor = fetch.resolve_floor(base_url, version, override=a.floor_ts,
                                root=root, local_root=local_root)
    print(f" 下界：{floor.reason}"
          + (f" -> {floor.when:%Y%m%d_%H%M}" if floor.when else ""))
    if floor.bootstrap:
        print(" 本次是新版本/首次发布：忽略一次下界（搜索窗口仍然生效）")
    if not live:
        print(" 未配置公开地址：跳过线上 root.json 的读取（下界只看搜索窗口）")
    cands = fetch.discover(search_hours=a.search_hours,
                           min_age_hours=a.min_age_hours)
    last_size = None
    if root and root.get("source_bytes"):
        last_size = int(root["source_bytes"])
    choice = fetch.choose(cands, floor, last_size=last_size)
    print(f" {choice.reason}")
    return {"source": choice.candidate.url if choice.candidate else None,
            "time": choice.candidate.when if choice.candidate else None,
            "size": choice.candidate.size if choice.candidate else None,
            "how": choice.reason, "root": root}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="build and publish the pole-to-pole cloud field")
    p.add_argument("--gcc", default="", help="local GCC .nc or an HTTP URL (default: walk)")
    p.add_argument("--gcc-url", default="",
                   help="the URL a local --gcc was downloaded from, so the "
                        "file's identity can be checked after the read")
    p.add_argument("--lat0", type=float, default=-90.0)
    p.add_argument("--lat1", type=float, default=90.0)
    p.add_argument("--lon0", type=float, default=0.0)
    p.add_argument("--lon1", type=float, default=360.0)
    p.add_argument("--out", default="out_field")
    p.add_argument("--time", default="", help="nominal time of the GCC file")
    p.add_argument("--levels", default=",".join(LEVELS),
                   help="which levels to build (default all)")
    p.add_argument("--base-url", default="", help="public site root")
    p.add_argument("--enforce-gate", action="store_true",
                   help="let the completeness gate stop the run (default: log only)")
    p.add_argument("--no-flags", action="store_true")
    p.add_argument("--band-rows", type=int, default=0,
                   help="rows per band in the global read (default 360 = 10 deg)")
    p.add_argument("--search-hours", type=int, default=0, help="walk window")
    p.add_argument("--min-age-hours", type=int, default=0,
                   help="ignore granules younger than this")
    p.add_argument("--floor-ts", default=None,
                   help="override the publish floor (none | YYYYMMDD_HHMM)")
    p.add_argument("--at", default="",
                   help="publish exactly this nominal hour, no walk")
    p.add_argument("--plan", action="store_true",
                   help="只解析输入并打印，不读取、不构建（给 CI 用）")
    p.add_argument("--publish", action="store_true", help="push the result")
    p.add_argument("--publish-dry-run", action="store_true",
                   help="build the commit but do not push")
    p.add_argument("--remote", default="", help="git remote for --publish")
    p.add_argument("--allow-placeholder", action="store_true",
                   help="permit publishing a localhost baseUrl (smoke tests only)")
    p.add_argument("--skip-if-unchanged", action="store_true",
                   help="do not publish when the field did not move")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if a.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s")
    t0 = datetime.now(timezone.utc)

    from ppv2.config import MIN_AGE_HOURS, SEARCH_HOURS
    a.search_hours = a.search_hours or SEARCH_HOURS
    a.min_age_hours = a.min_age_hours or MIN_AGE_HOURS

    version, src = pipeline_version()
    print(f"build {version} ({src})")
    print(operator.describe())

    base = (a.base_url or public_base_url() or "").rstrip("/")
    if not base:
        base = "http://localhost:8080"
        print(" 未配置公开地址，root.json 写占位地址")
    else:
        print(f" 发布目标 {describe_base_url()}")

    # ---- find the input -----------------------------------------------------
    try:
        picked = resolve_source(a, base, version)
    except Exception as exc:                            # noqa: BLE001 - defensive
        print(f"寻找输入失败：{exc}")
        return 1
    if not picked["source"]:
        print("没有可用的输入，本次不发布")
        return 3
    source = picked["source"]
    if a.plan:
        # One line, machine readable: the workflow spins up the download from
        # this, so the candidate walk exists in exactly one place.
        stamp = picked["time"].strftime("%Y-%m-%dT%H:%M:%SZ") if picked["time"] else ""
        print(f"INPUT\t{source}\t{stamp}")
        return 0
    print(f" 输入 {source}")
    if picked["time"]:
        print(f" 标称时间 {picked['time']:%Y-%m-%d %H:%M}Z")

    # ---- read and encode ----------------------------------------------------
    regional = not is_global(a.lat0, a.lat1, a.lon0, a.lon1)
    # Ported from v1: NASA rewrites each hourly file in place for hours, so the
    # bytes we just downloaded can be a mix of two versions.  The identity is
    # taken before and after the read; if it moved, nothing from this read is
    # published.
    verify_url = a.gcc_url or (source if str(source).startswith("http") else "")
    before_sig = fetch.signature(verify_url) if verify_url else None
    if verify_url and before_sig is None:
        print(" 警告：取不到源文件签名，本次无法校验读取期间是否被改写")
    try:
        if regional:
            print(f" 区域 {a.lat0}..{a.lat1}N / {a.lon0}..{a.lon1}E（逐窗读取）")
            from ppv2 import field as field_mod
            fields = field_mod.read_gcc(source, a.lat0, a.lat1, a.lon0, a.lon1,
                                        log=print)
            planes = mosaic.codes_window(fields)
        else:
            planes = mosaic.codes_global(source, band_rows=a.band_rows or 360,
                                         log=print)
    except Exception as exc:                            # noqa: BLE001 - defensive
        print(f"读取/编码失败：{exc}")
        if a.verbose:
            raise
        return 1

    if verify_url:
        after_sig = fetch.signature(verify_url)
        if not fetch.stable(before_sig, after_sig):
            if before_sig is None or after_sig is None:
                print(" 取不到源文件签名，无法确认读取期间文件没被改写，"
                      "本次不发布（失败关闭）")
            else:
                print(f" 源文件在读取期间被改写（{after_sig} ≠ {before_sig}），"
                      f"本次不发布，下一次运行会重取")
            return 4

    planes.time = picked["time"]
    enforce = bool(a.enforce_gate or GATE_ENFORCE)
    gate = evaluate_gate(planes.health, enforce=enforce)
    print(" " + gate.summary())
    if gate.enforced and not gate.ok:
        print(" 完整性门限不通过，本次不发布（文件留在 " + str(a.out) + " 未推送）")
        return 2

    m = planes.metrics()
    for name in ("phase", "tau"):
        g = m.get(f"health_{name}_global_pct")
        u = m.get(f"health_{name}_pct")
        if g is None or u is None:
            continue
        polar = g - u
        note = ""
        if polar > 5.0:
            note = ("  <- 极区整片没有反演；flags 里标了 no_retrieval，"
                    "本产品不做极点重绘")
        print(f" 缺失 {name}: 全球 {g:.3f}%（其中极区 {polar:.3f}%，"
              f"门限只计 |lat|<60 的 {u:.3f}%）{note}")
    print(f" 云量 {m['cloud_fraction']:.3f}  τ_p50 {m['tau_p50']:.2f}"
          f"  τ_p99 {m['tau_p99']:.1f}  冰 {m['ice_fraction']:.3f}"
          f"  封顶 {m['tau_at_cap_fraction'] * 100:.2f}%")

    # ---- did the field move? ------------------------------------------------
    try:
        live = fetch.live_faces(base, level="L0") if base else None
        cmove = change_vs_live(planes, live)
    except Exception:                                   # noqa: BLE001 - defensive
        cmove = {"live": False}
    if cmove.get("live"):
        print(f" 与线上 L0 的编码差 p50 {cmove.get('p50_code', 0):.1f}"
              f" / p95 {cmove.get('p95_code', 0):.1f} 码"
              f"（{cmove.get('changed_frac_gt8', 0) * 100:.1f}% 像素差 > 8 码）")

    # ---- build --------------------------------------------------------------
    levels = tuple(x.strip() for x in a.levels.split(",") if x.strip())
    stamp = picked["time"] or datetime.now(timezone.utc)
    root = build_mod.build(planes, a.out, base, timestamp=stamp, levels=levels,
                           source_bytes=picked.get("size"))

    metrics = dict(m)
    metrics.update({
        "levels": list(levels),
        "gate": gate.summary(),
        "gate_ok": bool(gate.ok),
        "gate_enforced": bool(gate.enforced),
        "input": source,
        "input_how": picked["how"],
        "input_bytes": picked.get("size"),
        "version_source": src,
        "change_vs_live": cmove,
        "elapsed_s": round((datetime.now(timezone.utc) - t0).total_seconds(), 1),
    })
    (Path(a.out) / "metrics.json").write_text(
        json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")

    total = root["bytes_total"]
    print(f" 完成 {a.out}  总 {total / 1e6:.2f} MB"
          f"  timestamp {root[ROOT_TS_KEY]}  operator {root[ROOT_OPERATOR_KEY]}")
    for lv in root["levels"]:
        print(f"   {lv['name']:3s} {lv['px']:5d}²  {lv['bytes'] / 1e6:6.2f} MB"
              f"  {lv['sha256']}")
    print(f"   aux {root['aux']['px']:5d}²  {root['aux']['bytes'] / 1e6:6.2f} MB")

    # ---- publish ------------------------------------------------------------
    if a.publish or a.publish_dry_run:
        from ppv2 import publish as publish_mod
        if a.skip_if_unchanged and cmove.get("live") \
                and cmove.get("p95_code", 99) <= 8 \
                and not _gap_exceeded(plane_time=picked["time"], root=picked.get("root")):
            print(" 场没有明显变化，本次不发布（--skip-if-unchanged）")
            return 0
        try:
            res = publish_mod.publish(
                a.out, remote=(a.remote or None),
                dry_run=a.publish_dry_run,
                allow_placeholder=a.allow_placeholder,
                message=f"cloud field {root[ROOT_TS_KEY]} ({version})")
        except Exception as exc:                        # noqa: BLE001 - defensive
            print(f" 发布失败：{exc}")
            return 1
        print(f" 发布 {'完成' if res['pushed'] else '未推送'}"
              f"  {res['sha'][:12]}  {res['files']} 个文件  {res['bytes'] / 1e6:.2f} MB")
        return 0
    return 0


def _gap_exceeded(plane_time, root) -> bool:
    """True when the publication cadence ceiling forces a publish anyway."""
    if not root or not plane_time:
        return True
    from ppv2.config import MAX_PUBLISH_GAP_HOURS
    live = fetch.parse_ts(root.get("timestamp"))
    if live is None:
        return True
    gap = abs((plane_time - live).total_seconds()) / 3600.0
    return gap >= MAX_PUBLISH_GAP_HOURS


if __name__ == "__main__":
    sys.exit(main())
