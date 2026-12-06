"""ppv2.fetch -- find the newest GCC granule that is actually there and whole.

The walk
--------
NASA publishes one global composite per nominal hour as

    .../v2b/visst-pixel-netcdf/<YYYY>/<MM>/<DD>/
        satcorps-gcc.v02b.geoleo.glob-comp.<YYYYDDD>.<HH>00.3km.nc

and keeps rewriting the file for hours afterwards (measured Last-Modified
advances of +2 h to +8 h), so the newest *nominal* hour is not the newest
*complete* hour.  Two consequences shape this module:

  * a candidate must be at least MIN_AGE_HOURS old before it is trusted;
  * the walk must go backwards, because NASA also produces multi-day runs of
    damaged files and the right answer then is last week's file, not nothing.

Discovery uses the directory index when it is there (one small HTML page lists
the whole day, measured 6 lines for 6 files) and falls back to a HEAD per
candidate when it is not -- so a change of server layout degrades to v1's
behaviour instead of stopping.

The size pre-filter can only ever SKIP a candidate, never accept one: a file
smaller than `SIZE_FILTER_RATIO` of the last accepted size is assumed truncated
and is not read.  Publication is decided by the completeness gate alone, and a
walk that skipped everything is retried with the filter off.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from ppv2.config import (FACES, FLOOR_TS_ENV, MIN_AGE_HOURS, SEARCH_HOURS,
                         SIZE_FILTER_RATIO)

logger = logging.getLogger(__name__)

GCC_ROOT = "https://satcorps.larc.nasa.gov/prod/GCC-GEO-LEO/v2b/visst-pixel-netcdf"
NAME_TMPL = "satcorps-gcc.v02b.geoleo.glob-comp.{doy}.{hh:02d}00.3km.nc"
_NAME_RE = re.compile(r"glob-comp\.(\d{7})\.(\d{4})\.3km\.nc")

# A complete global composite is ~1.4 GB.  Anything below this is not a file
# worth spending 20 minutes of range reads on, whatever the listing says.
MIN_FILE_BYTES = 300_000_000

# Timestamp strings in root.json: YYYYMMDD_HHMM[SS].  Regex before strptime,
# because strptime accepts "20261122_170000" for the %H%M pattern in some
# locales and silently drops the seconds.
_TS_RE = re.compile(r"^(\d{8})_(\d{4}|\d{6})$")

_UA = "polar-plus-v2/1.0"


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
# The host resets connections under load (measured: a directory index that
# worked a minute earlier refused with ECONNRESET), so a GET is retried once.
# A HEAD is not: probes are already counted and three failures in a row means
# the host is gone, so retrying each one only makes an outage take longer to
# report.  Timeouts are short for the same reason -- this runs every hour.
RETRIES = 1
RETRY_PAUSE = 1.0
INDEX_TIMEOUT = 15
HEAD_TIMEOUT = 15
ROOT_TIMEOUT = 15


def _request(url: str, method: str = "GET", timeout: int = 60,
             retries: int | None = None):
    import time

    tries = RETRIES if retries is None else int(retries)
    req = urllib.request.Request(url, method=method,
                                 headers={"User-Agent": _UA})
    last = None
    for attempt in range(tries + 1):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception as exc:                        # noqa: BLE001 - retry
            last = exc
            if attempt < tries:
                time.sleep(RETRY_PAUSE * (attempt + 1))
    raise last


def http_get_text(url: str, timeout: int = INDEX_TIMEOUT) -> str | None:
    """Page text, "" for a 404, or None when the host could not be reached.

    The three answers are different questions: a 404 means "this directory is
    not there" (a future day, an empty day), None means "I do not know".  The
    candidate walk falls back to probing only in the second case.
    """
    try:
        with _request(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return ""
        logger.info("GET %s: HTTP %s", url, exc.code)
        return None
    except Exception as exc:                            # noqa: BLE001 - defensive
        logger.info("GET %s 失败: %s", url, exc)
        return None


def http_get_bytes(url: str, timeout: int = 60) -> bytes | None:
    try:
        with _request(url, timeout=timeout) as r:
            return r.read()
    except Exception as exc:                            # noqa: BLE001 - defensive
        logger.info("GET %s 失败: %s", url, exc)
        return None


def http_get_json(url: str, timeout: int = 30) -> dict | None:
    text = http_get_text(url, timeout=timeout)
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:                                   # noqa: BLE001 - defensive
        logger.info("GET %s: 不是合法 JSON", url)
        return None


def head(url: str, timeout: int = HEAD_TIMEOUT) -> dict | None:
    """(size, last_modified) of a URL without downloading it, or None."""
    try:
        with _request(url, method="HEAD", timeout=timeout, retries=0) as r:
            size = r.headers.get("Content-Length")
            return {"size": int(size) if size else None,
                    "last_modified": r.headers.get("Last-Modified"),
                    "url": url}
    except Exception as exc:                            # noqa: BLE001 - defensive
        logger.info("HEAD %s 失败: %s", url, exc)
        return None


def signature(url: str) -> tuple | None:
    """(Content-Length, Last-Modified, ETag) -- a file's identity, not its data.

    Ported from v1 (`_head_gcc`).  NASA rewrites each hourly file in place for
    hours, so a download can be a mix of two versions: half the bands from
    before the rewrite and half from after.  Nothing in the data says so --
    both halves look valid -- which is why the check is on the file's identity
    taken before and after the read.
    """
    try:
        with _request(url, method="HEAD", timeout=HEAD_TIMEOUT,
                      retries=0) as r:
            return (r.headers.get("Content-Length"),
                    r.headers.get("Last-Modified"),
                    r.headers.get("ETag"))
    except Exception as exc:                            # noqa: BLE001 - defensive
        logger.info("HEAD %s 失败: %s", url, exc)
        return None


def stable(before, after) -> bool:
    """True when the two signatures agree.  Unknown signatures are not stable."""
    if before is None or after is None:
        return False
    return tuple(before) == tuple(after)


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------
def day_dir(when: datetime) -> str:
    return f"{GCC_ROOT}/{when:%Y}/{when:%m}/{when:%d}"


def name_for(when: datetime) -> str:
    return NAME_TMPL.format(doy=int(when.strftime("%Y%j")), hh=when.hour)


def url_for(when: datetime) -> str:
    return f"{day_dir(when)}/{name_for(when)}"


def live_faces(base_url: str, level: str = "L0", channel: str = "tau",
               faces=FACES) -> list | None:
    """The published level's six face images, or None.  Never raises."""
    import io

    from PIL import Image
    if not base_url:
        return None
    out = []
    for name in faces:
        url = f"{base_url.rstrip('/')}/cloudfield/{level}/{channel}/{name}.webp"
        blob = http_get_bytes(url, timeout=30)
        if blob is None:
            return None
        try:
            a = np.array(Image.open(io.BytesIO(blob)))
        except Exception:                               # noqa: BLE001 - defensive
            logger.info("线上 %s 不是可解码的图片", url)
            return None
        out.append(a if a.ndim == 2 else a[..., 0])
    return out


def parse_ts(text: str) -> datetime | None:
    """Parse a root.json timestamp.  None when it is not one."""
    m = _TS_RE.match(str(text or "").strip())
    if not m:
        return None
    fmt = "%Y%m%d_%H%M%S" if len(m.group(2)) == 6 else "%Y%m%d_%H%M"
    try:
        return datetime.strptime(m.group(1) + "_" + m.group(2), fmt).replace(
            tzinfo=timezone.utc)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def list_day(when: datetime, timeout: int = INDEX_TIMEOUT) -> list[int] | None:
    """Nominal hours present for one day, ascending.  None if the index fails.

    An empty list is a real answer ("this directory exists and is empty", or
    the day is in the future); None means "I could not tell", which is what
    triggers the HEAD fallback.  A 404 is an empty day, not an outage.
    """
    text = http_get_text(day_dir(when) + "/", timeout=timeout)
    if text is None:
        return None
    doy = int(when.strftime("%Y%j"))
    hours = set()
    for m in _NAME_RE.finditer(text):
        if int(m.group(1)) == doy:
            hours.add(int(m.group(2)[:2]))
    return sorted(hours)


@dataclass
class Candidate:
    when: datetime            # nominal time, UTC
    url: str
    size: int | None = None
    available: bool = True

    @property
    def age_hours(self) -> float:
        now = datetime.now(timezone.utc)
        return (now - self.when).total_seconds() / 3600.0

    @property
    def stamp(self) -> str:
        return self.when.strftime("%Y%m%d_%H%M%S")


def _probe(when: datetime) -> Candidate:
    info = head(url_for(when)) or {}
    return Candidate(when=when, url=url_for(when),
                     size=info.get("size"), available=bool(info))


def _hours_between(start: datetime, end: datetime):
    """Nominal hours from ``start`` to ``end`` inclusive, ascending."""
    t = start.replace(minute=0, second=0, microsecond=0)
    while t <= end:
        yield t
        t += timedelta(hours=1)


def discover(now: datetime | None = None, search_hours: int = SEARCH_HOURS,
             min_age_hours: int = MIN_AGE_HOURS,
             use_index: bool = True, max_failures: int = 3) -> list[Candidate]:
    """Every candidate in the search window that the server says exists.

    Newest first.  One index request per day spanned; a day whose index fails
    is probed hour by hour instead (24 HEADs), so a layout change costs time
    but never correctness.
    """
    now = now or datetime.now(timezone.utc)
    newest = now - timedelta(hours=max(0, int(min_age_hours)))
    oldest = now - timedelta(hours=max(1, int(search_hours)))
    out: list[Candidate] = []
    failures = 0
    gave_up = False
    reachable = None
    day = oldest.replace(hour=0, minute=0, second=0, microsecond=0)
    while day <= newest and not gave_up:
        listed = list_day(day) if use_index else None
        probed = listed is None
        hours = list(range(24)) if probed else listed
        if probed:
            if reachable is None:
                # Before probing 48 hours one request at a time, find out
                # whether the host answers at all.  If it does not, an hourly
                # job must say so in half a minute instead of hanging.
                reachable = _probe(newest.replace(minute=0, second=0,
                                                  microsecond=0)).available
                if not reachable:
                    logger.error("目录索引与 HEAD 都失败，判定主机不可达，停止回溯")
                    return out
            logger.info("%s 目录索引不可用，改用 HEAD 逐小时探测", day.date())
        for hh in hours:
            t = day.replace(hour=hh)
            if not (oldest <= t <= newest):
                continue
            if not probed:
                out.append(Candidate(when=t, url=url_for(t)))
                continue
            c = _probe(t)
            if not c.available:
                # Three failures in a row is not "this hour is missing", it is
                # "the host is not answering".  Probing 48 hours at one request
                # per hour would turn an outage into an hour-long hang, so stop
                # and let the caller report "nothing to do".
                failures += 1
                if failures >= max_failures:
                    logger.error("连续 %d 次探测失败，判定网络不可用，停止回溯",
                                 failures)
                    gave_up = True
                    break
                continue
            failures = 0
            out.append(c)
        day += timedelta(days=1)
    out.sort(key=lambda c: c.when, reverse=True)
    logger.info("窗口内候选 %d 个：%s", len(out),
                ", ".join(c.stamp for c in out[:6]) or "无")
    return out


def with_size(c: Candidate) -> Candidate:
    """Fill in a candidate's size with one HEAD (index listings omit it)."""
    if c.size is not None:
        return c
    info = head(c.url) or {}
    c.size = info.get("size")
    c.available = bool(info)
    return c


# ---------------------------------------------------------------------------
# The live field's identity -- what the floor is measured against
# ---------------------------------------------------------------------------
def live_root(base_url: str, timeout: int = ROOT_TIMEOUT) -> dict | None:
    """The published root.json, or None.  Never raises."""
    if not base_url:
        return None
    url = f"{base_url.rstrip('/')}/cloudfield/root.json"
    root = http_get_json(url, timeout=timeout)
    if root is None:
        logger.info("没有读到线上的 root.json（%s）", url)
    return root


@dataclass
class Floor:
    """The instant before which nothing may be published, and why."""
    when: datetime | None = None
    reason: str = "无下界"
    bootstrap: bool = False

    def blocks(self, candidate: datetime) -> bool:
        return self.when is not None and candidate <= self.when


_UNSET = object()


def clamp_future(when: datetime | None, now: datetime) -> datetime | None:
    """Pull a timestamp ahead of now back to the top of the current hour.

    Ported from v1.  A live root.json with a timestamp in the future (clock
    skew, a hand-edited file, a bad merge) would otherwise put the floor above
    every candidate the search window can produce, and the pipeline would
    publish nothing -- for as long as that file is live.  Clamping turns a
    permanent silent outage into a one-hour delay.
    """
    if when is None or when <= now:
        return when
    floored = now.replace(minute=0, second=0, microsecond=0)
    logger.warning("时间戳 %s 晚于当前时刻，已夹到 %s",
                   when.strftime("%Y%m%d_%H%M"), floored.strftime("%Y%m%d_%H%M"))
    return floored


def resolve_floor(base_url: str, version: str, now: datetime | None = None,
                  override: str | None = None, root=_UNSET,
                  local_root: dict | None = None) -> Floor:
    """Combine the explicit override, the live field and the search window.

    The live field's version decides whether the floor applies at all.  A live
    root.json from a *different* build is not a floor, it is the data the new
    build exists to replace -- so the first run of a new build ignores the floor
    once.  The search window still bounds it, so "ignore the floor" can never
    mean "publish something ancient".
    """
    now = now or datetime.now(timezone.utc)
    window = now - timedelta(hours=max(1, int(SEARCH_HOURS)))
    if override is None:
        override = os.environ.get(FLOOR_TS_ENV, "")
    override = str(override or "").strip()

    if override.lower() in ("none", "off", "0", "disable", "disabled"):
        return Floor(when=window, reason=f"{FLOOR_TS_ENV}=none，只受搜索窗口约束")
    if override:
        parsed = parse_ts(override)
        if parsed is None:
            logger.warning("%s=%r 无法解析，忽略", FLOOR_TS_ENV, override)
        else:
            forced = clamp_future(parsed, now)
            return Floor(when=max(forced, window),
                         reason=f"{FLOOR_TS_ENV}={forced:%Y%m%d_%H%M}")

    if root is _UNSET:
        root = live_root(base_url)

    # Two sources, later wins -- v1's rule.  The remote copy is what clients
    # see; the local one is the last run's output in the same directory, which
    # is the freshest thing known when the remote is unreachable or this is a
    # local replay.  Taking the later of the two means the floor can never
    # regress, whichever source happens to be available.
    candidates = [r for r in (root, local_root) if r]
    if not candidates:
        return Floor(when=window,
                     reason="没有线上 root.json，也没有本地上一版（首次发布）",
                     bootstrap=True)
    live = max(candidates, key=lambda r: parse_ts(r.get("timestamp"))
               or datetime.min.replace(tzinfo=timezone.utc))
    live_ts = parse_ts(live.get("timestamp"))
    live_ver = str(live.get("version") or "")
    if live_ts is None:
        return Floor(when=window, reason="上一版 root.json 没有可用的 timestamp",
                     bootstrap=True)
    if live_ver != str(version):
        return Floor(when=window, bootstrap=True,
                     reason=(f"上一版版本 {live_ver or '(无)'} ≠ 本次 {version}，"
                             f"首个新版本发布会忽略一次下界"))
    live_ts = clamp_future(live_ts, now)
    return Floor(when=max(live_ts, window),
                 reason=f"上一版 {live_ts:%Y%m%d_%H%M}（版本一致）")


# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------
@dataclass
class Choice:
    candidate: Candidate | None
    reason: str
    skipped: list = None

    def __post_init__(self):
        self.skipped = self.skipped or []


def fmt_size(n: int | None) -> str:
    return f"{n / 1e9:.2f} GB" if n else "未知体积"


def choose(candidates: list[Candidate], floor: Floor,
           last_size: int | None = None,
           size_ratio: float = SIZE_FILTER_RATIO) -> Choice:
    """Pick the newest candidate above the floor that is not obviously truncated.

    Two passes: the first applies the size filter, the second does not.  That
    ordering is what makes the filter safe -- it can delay a decision by one
    pass, never lose the newest real file.
    """
    if not candidates:
        return Choice(None, "搜索窗口内没有任何候选文件")

    for use_filter in (True, False):
        for c in candidates:
            if floor.blocks(c.when):
                continue
            if use_filter:
                if c.size is None:
                    c = with_size(c)
                if c.size is None or not c.available:
                    logger.info("%s 无法探测体积，第一轮跳过", c.stamp)
                    continue
                if c.size < MIN_FILE_BYTES:
                    logger.info("%s 只有 %s，明显不完整，跳过", c.stamp,
                                fmt_size(c.size))
                    continue
                if last_size and c.size < size_ratio * float(last_size):
                    logger.info("%s 只有上次的 %.0f%%，跳过", c.stamp,
                                c.size / float(last_size) * 100)
                    continue
            note = "" if use_filter else "（体积过滤关闭后重试）"
            return Choice(c, f"选中 {c.stamp}，{fmt_size(c.size)}{note}")

    if not [c for c in candidates if not floor.blocks(c.when)]:
        return Choice(None, f"窗口内 {len(candidates)} 个候选都在下界之下"
                            f"（{floor.reason}）")
    return Choice(None, "窗口内的候选都被体积过滤跳过")
