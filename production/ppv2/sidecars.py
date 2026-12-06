"""ppv2.sidecars -- the two files the cloud pipeline does not produce.

v1 publishes three things from one site root:

    root.json + tiles/      the cloud field        <- this pipeline
    storms.json             Blitzortung lightning  <- v1's lightning pipeline
    aurora.json             NOAA OVATION oval      <- v1's aurora fetcher

The app fetches all three from the same base, so moving the cloud field to a
new site without them would point the client at a root that exists and a
storms.json that 404s.

The decision here is **not to reimplement either one**, which is what "migrate
them over and don't touch them" can actually mean:

  aurora   `tools/fetch_aurora.py` is a byte-identical copy of v1's
           `polar_plus/fetch_aurora.py` (md5 001c1dc1a45b6d2eb71d0d8d1e5d4ed5),
           run as a subprocess with its own `OUTPUT_DIR`.  If it is a copy it
           cannot drift.
  storms   v1's lightning pipeline needs EUMETSAT credentials and three
           sources fused; it keeps running on v1 and this mirrors its output.
           Reimplementing it here would be a second pipeline, not a port.

Both are best-effort.  A failed sidecar never fails the run and never removes
a sidecar already in the tree: a site with yesterday's lightning is better than
a site whose cloud field was withheld because NOAA was down.  What was copied,
from where, and how old it is goes into `sidecars.json`, so the tree says which
bytes came from which pipeline rather than pretending they are one product.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# v1's live site -- the authority for storms.json, and the fallback for aurora.
V1_BASE = "https://unknown70022024.github.io/polar_plus"

AURORA_SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "fetch_aurora.py"
AURORA_MAX_AGE_HOURS = 6.0      # NOAA refreshes its forecast every ~5 min
STORMS_MAX_AGE_HOURS = 3.0      # v1's lightning runs hourly-ish

PROVENANCE = "sidecars.json"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def fetch_aurora(out_dir: Path, log=logger.info) -> dict:
    """Run v1's aurora fetcher unchanged, and report what it produced.

    Its contract is `OUTPUT_DIR=<dir>` in, `<dir>/latest/aurora.json` out, so
    it is run against a temporary directory and the file is moved into place
    only if it exists.  A half-written aurora.json therefore never reaches the
    published tree.
    """
    if not AURORA_SCRIPT.is_file():
        return {"ok": False, "reason": f"缺少 {AURORA_SCRIPT}"}
    with tempfile.TemporaryDirectory(prefix="aurora-") as tmp:
        env = dict(os.environ, OUTPUT_DIR=tmp)
        try:
            proc = subprocess.run([sys.executable, str(AURORA_SCRIPT)],
                                  env=env, capture_output=True, text=True,
                                  timeout=120, check=False)
        except Exception as exc:                        # noqa: BLE001 - defensive
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        src = Path(tmp) / "latest" / "aurora.json"
        if proc.returncode != 0 or not src.is_file():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return {"ok": False, "reason": " ".join(tail) or f"退出码 {proc.returncode}"}
        shutil.copy2(src, out_dir / "aurora.json")
        log(f"  极光：来自 NOAA OVATION（本地抓取）")
        return {"ok": True, "source": "noaa-ovation-local",
                "bytes": (out_dir / "aurora.json").stat().st_size}


def mirror(name: str, out_dir: Path, base: str = V1_BASE,
           log=logger.info) -> dict:
    """Copy one file from v1's live site into the tree.  Never raises."""
    from ppv2 import fetch

    url = f"{base.rstrip('/')}/{name}"
    blob = fetch.http_get_bytes(url, timeout=30)
    if not blob:
        return {"ok": False, "reason": f"取不到 {url}"}
    try:
        json.loads(blob.decode("utf-8"))               # must be JSON, not a 404 page
    except Exception as exc:                            # noqa: BLE001 - defensive
        return {"ok": False, "reason": f"{url} 不是合法 JSON：{exc}"}
    (out_dir / name).write_bytes(blob)
    log(f"  {name}：镜像自 v1（{len(blob) / 1024:.1f} kB）")
    return {"ok": True, "source": url, "bytes": len(blob)}


def age_hours(path: Path) -> float | None:
    """Age of a sidecar's own content, or None if it does not say."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                   # noqa: BLE001 - defensive
        return None
    stamp = None
    if isinstance(data, dict):
        stamp = data.get("forecast_time")
    if not stamp:
        return None
    try:
        when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (_now() - when).total_seconds() / 3600.0


def refresh(out_dir: str | Path, log=logger.info) -> dict:
    """Make `storm.json` and `aurora.json` present in a built tree.

    Order matters for aurora: try the real source first, then v1's copy.  For
    storms there is only v1's copy.  Anything already in the tree stays if a
    fetch fails, so a bad hour cannot blank a working site.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"at": _now().strftime("%Y%m%d_%H%M%S"), "files": {}}

    a = fetch_aurora(out, log=log)
    if not a["ok"]:
        log(f"  极光本地抓取失败（{a['reason']}），改镜像 v1")
        a = mirror("aurora.json", out, log=log)
        if not a["ok"]:
            log(f"  极光不可用：{a['reason']}（保留树里已有的一份）")
    a["age_hours"] = age_hours(out / "aurora.json") if (out / "aurora.json").is_file() else None
    if a.get("age_hours") and a["age_hours"] > AURORA_MAX_AGE_HOURS:
        log(f"  极光数据已 {a['age_hours']:.1f} 小时未更新（NOAA 或 v1 停更）")
    report["files"]["aurora.json"] = a

    s = mirror("storms.json", out, log=log)
    if not s["ok"]:
        log(f"  闪电不可用：{s['reason']}（保留树里已有的一份）")
    report["files"]["storms.json"] = s

    (out / PROVENANCE).write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                  encoding="utf-8")
    return report


def main(argv=None) -> int:
    import argparse

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="attach storms.json and aurora.json")
    p.add_argument("--out", required=True, help="a built field directory")
    a = p.parse_args(argv)
    out = Path(a.out)
    if not (out / "root.json").is_file():
        print(f"{out} 没有 root.json，先构建再挂侧车")
        return 1
    report = refresh(out)
    missing = [k for k, v in report["files"].items() if not v.get("ok")]
    print(f"侧车：" + "，".join(
        f"{k}={'ok' if v.get('ok') else '缺'}" for k, v in report["files"].items()))
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())
