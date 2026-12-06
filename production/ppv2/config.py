"""ppv2.config -- constants, level geometry, and the identity of the running build.

Three things live here and nothing else:

  * what the product is made of (the GCC variables we consume, their scales,
    and the level geometry of the published cube pyramid);
  * the thresholds and knobs, each with the measurement or the reason it has
    the value it has;
  * `pipeline_version()` -- the identity of the code that produced a field,
    written into `root.json` so the next run can tell whether it is looking at
    its own output or at a previous build's.

The version marker is the one mechanism carried over from the v1 pipeline
(`polar_plus`), because it is the reason a change can ever take effect: the
publish floor refuses to publish anything older than what is live, which is
right until the live data is itself the defect a new build exists to replace.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

# ---------------------------------------------------------------------------
# Product geometry and encoding
# ---------------------------------------------------------------------------
# The published field is a cube pyramid.  Face order is libGDX / OpenGL order
# and must not be reordered: the Earth engine indexes faces by this order and
# its cloud rotation is derived from the projection used here.
FACES = ("px", "nx", "py", "ny", "pz", "nz")

# level name -> face edge in pixels.  Chosen from what a screen can resolve,
# not from the source grid:
#   1024^2 x6 = 6.29 Mpx -> a 4K wallpaper whose Earth disc is 1600 px needs
#                           4.0 Mpx of sphere, so L1 is 1.6x oversampled;
#   2048^2 x6 = 25.2 Mpx -> a full-screen 4K close-up needs 23.2 Mpx.
LEVELS = {"L0": 256, "L1": 1024, "L2": 2048}

# The level a client that does not say anything should get.  The wallpaper and
# the app's default view both live here; L2 is fetched only when zoomed.
DEFAULT_LEVEL = "L1"

# tau is carried as an 8-bit log code over [TAU_LO, TAU_HI].  Code 0 is "no
# data"; 1..255 are the field.  Measured: 8 bits put max |dR| = 0.0036, i.e.
# just under one display code (1/255 = 0.0039), and the error is flat across
# tau -- the log grid is already an R-uniform quantiser.  7 bits would be
# 0.0073 and 6 bits 0.0148 with 14% noise on the deck's 0.011 dex texture.
TAU_LO = 0.05
TAU_HI = 150.0
TAU_BITS = 8
_TAU_LOGSPAN = None            # filled lazily by tau_encode/tau_decode

# Height channels.  CTH/CBH are carried at half the level's edge in pixels:
# the validated operator does not read them at all (R depends on tau only),
# they exist so a renderer can add sun-ray shadows.  Measured: shipping them
# at the level's full edge would add 0.42 B/px each, i.e. more than tau.
HEIGHT_DIVISOR = 2
HEIGHT_LO = 0.0
HEIGHT_HI = 20.0

# Flags: bit0 ice, bit1 tau at the SIST night cap (32.00, a lower bound), bit2
# no retrieval (tau is our fill, not a measurement).  Measured: 0.050 B/px,
# cheap enough to ship at the level's full edge.
FLAG_ICE = 0x01
FLAG_TAU_SAT = 0x02
FLAG_NO_RETRIEVAL = 0x04


def face_pixels(level: str) -> int:
    return LEVELS[level]


# ---------------------------------------------------------------------------
# The radiative operator's constants
# ---------------------------------------------------------------------------
# These are repeated in operator.py (where they are used) and hashed here, so a
# change to any of them changes the field's `operator` fingerprint without
# anybody having to remember to bump a version number.
OMEGA_063 = 1.0 - 1.0e-5      # water droplets are conservative at 0.63 um
G_WATER = 0.85
G_ICE = 0.80
TAU_GAS_063 = 0.030           # O3 + the Rayleigh airlight that does not return


@lru_cache(maxsize=1)
def operator_fingerprint() -> str:
    """12-hex identity of the radiative operator's constants.

    A commit id is not enough: the same code with a different TAU_GAS_063
    produces a different reflectance field, and the app has to be able to say
    which physics it is running against.
    """
    payload = json.dumps({
        "omega": OMEGA_063, "g_water": G_WATER, "g_ice": G_ICE,
        "tau_gas": TAU_GAS_063, "tau_lo": TAU_LO, "tau_hi": TAU_HI,
        "tau_bits": TAU_BITS,
    }, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


# ---------------------------------------------------------------------------
# The completeness gate
# ---------------------------------------------------------------------------
# Per-variable thresholds, as an area-weighted invalid fraction over the
# region nothing can repair (|lat| < REPAIRABLE_LAT).  The v1 pipeline learned
# this the hard way: the gate must measure the variable it consumes, in area,
# and the threshold must sit in a gap that was actually measured.
#
# These values are PLACEHOLDERS until M0 measures the real distribution over
# ~45 GCC files.  Until then ENFORCE=0 runs the gate in shadow mode, which is
# how the v1 pipeline changed its own threshold without a blind day.
REPAIRABLE_LAT = 60.0
UNFILLABLE_MAX_PCT = {
    "tau": 1.05,          # borrowed from v1's BT_10.8um threshold, same shape
    "phase": 1.05,
}
SECONDARY_MAX_PCT = 5.0   # cloud_top/bottom/eff, surface_type: warn only
# Shadow by default: the gate measures and records, and does not stop a run.
# The production workflow sets PPV2_GATE_ENFORCE=1, so the deployed pipeline
# enforces while a local experiment or a replay does not.  (This expression was
# inverted once -- `not in (...)` made the default "enforce" while the comment
# and the plan both said "shadow" -- which is why there is a test for it.)
GATE_ENFORCE = os.environ.get("PPV2_GATE_ENFORCE", "0").strip().lower() \
    in ("1", "true", "yes", "on")

# A candidate file smaller than this fraction of the last published file is
# assumed truncated and skipped without reading it.  This can only SKIP, never
# accept: publication is decided by the gate alone, and the walk falls back to
# an unfiltered pass when the filter skips everything.
SIZE_FILTER_RATIO = float(os.environ.get("PPV2_SIZE_FILTER", "0.75"))

# ---------------------------------------------------------------------------
# The backward walk
# ---------------------------------------------------------------------------
# GCC files keep being rewritten for hours after their nominal time (measured
# Last-Modified advances of +2h to +8h), so the newest eligible candidate is
# MIN_AGE_HOURS old.  The window is 48 h because NASA produces runs of damaged
# files lasting a day or more; a tighter window means publishing nothing.
MIN_AGE_HOURS = int(os.environ.get("PPV2_MIN_AGE_HOURS", "2"))
SEARCH_HOURS = int(os.environ.get("PPV2_SEARCH_HOURS", "48"))

# Do not republish unless the field actually moved.  The cloud field is slower
# than the light, which is the whole reason the operator lives in the app; so
# the publication cadence is set by the field, not by GCC's hourly grid.
MAX_PUBLISH_GAP_HOURS = float(os.environ.get("PPV2_MAX_GAP_HOURS", "3"))
CHANGE_TAU_P95 = float(os.environ.get("PPV2_CHANGE_TAU_P95", "0.5"))

# ---------------------------------------------------------------------------
# Where the product is published
# ---------------------------------------------------------------------------
PUBLIC_BASE_URL_ENV = "PPV2_PUBLIC_BASE_URL"
# The published tree *is* the site root: root.json sits next to L0/L1/L2 and,
# like v1's site, next to storms.json and aurora.json.  So baseUrl is the site
# root itself and every path in the manifest is relative to it.  v1 put
# root.json at the site root and pointed baseUrl at tiles/; with a level
# pyramid there is no single tile directory, so the root is the only stable
# anchor.  Getting this off by one segment published a manifest whose baseUrl
# 404'd -- which is why `publish.check_manifest` also looks at the host.
LOCAL_BASE_URL_FALLBACK = "http://localhost:8080"


def public_base_url() -> str | None:
    """Site root this run publishes to, or None when unconfigured.

    Never raises.  A caller that must publish treats None as fatal; run() only
    needs a value to put in root.json.
    """
    for var in (PUBLIC_BASE_URL_ENV, "PAGES_ROOT_URL"):
        value = (os.environ.get(var) or "").strip()
        if value:
            return value.rstrip("/")
    repo = (os.environ.get("GITHUB_REPOSITORY") or "").strip()
    if "/" in repo:
        owner, name = repo.split("/", 1)
        if owner and name:
            return f"https://{owner.lower()}.github.io/{name.strip()}"
    return None


def describe_base_url() -> str:
    explicit = (os.environ.get(PUBLIC_BASE_URL_ENV) or "").strip()
    if explicit:
        return f"{explicit.rstrip('/')} (from {PUBLIC_BASE_URL_ENV})"
    value = public_base_url()
    return f"{value} (derived)" if value else "未配置（root.json 将写占位地址）"


# ---------------------------------------------------------------------------
# Publish marker -- how a run recognises that it is the first of this build
# ---------------------------------------------------------------------------
# Every root.json carries the identity of the code that produced the field.
# The marker is a version string, not a boolean, because "is this the first
# run?" is really "was the live data produced by a build whose behaviour
# matches mine?".
#
#   live root.json WITHOUT a version        -> first run of a marked build
#   live root.json WITH A DIFFERENT version -> first run of a new build
#   live root.json WITH THE SAME version    -> normal, bounded operation
#
# A first run ignores the publish floor once (so a new gate can replace the
# data it exists to fix) but the search window still applies, so it can never
# publish genuinely stale data.
VERSION_ENV = "PPV2_VERSION"
VERSION_FILE_ENV = "PPV2_VERSION_FILE"
CI_SHA_ENV = "GITHUB_SHA"
DEFAULT_VERSION_FILE = "/app/version.txt"
DEV_VERSION = "dev"
_SHORT_SHA_LEN = 12
_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")


def _normalise_version(raw: str | None) -> str | None:
    """Canonicalise a version string, or None when unusable.

    A full 40-char SHA is shortened to 12 (git's default abbreviation) so the
    value stays short in root.json while a 12-char value coming back from an
    older marker still compares equal.  Anything else is passed through
    verbatim: it will not equal a SHA and so bootstraps once, which is the
    safe direction.
    """
    if raw is None:
        return None
    value = str(raw).strip()
    if not value:
        return None
    low = value.lower()
    if _HEX_RE.match(low):
        return low[:_SHORT_SHA_LEN]
    return value


def is_commit_version(value: str | None) -> bool:
    return bool(value) and _HEX_RE.match(str(value).lower()) is not None


def _repo_root() -> Path | None:
    """Nearest ancestor that is a git checkout, or None.

    Walking up rather than assuming a depth: the package sits at
    `<repo>/production/ppv2/`, and the version marker silently degraded to
    "dev" -- which makes every run a bootstrap -- for exactly one release
    because this used to be `parent.parent` and landed on `production/`.
    """
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:6]:
        if (parent / ".git").exists():
            return parent
    return None


def _version_from_git() -> tuple[str | None, bool]:
    """(HEAD, dirty) for a source checkout, or (None, False) in a container."""
    repo_root = _repo_root()
    if repo_root is None:
        return None, False
    try:
        head = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=5, check=False)
        if head.returncode != 0:
            return None, False
        status = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=5, check=False)
    except Exception:                                   # noqa: BLE001 - defensive
        return None, False
    dirty = status.returncode == 0 and bool(status.stdout.strip())
    return _normalise_version(head.stdout), dirty


def _version_from_file() -> str | None:
    path = Path(os.environ.get(VERSION_FILE_ENV) or DEFAULT_VERSION_FILE)
    try:
        if not path.is_file():
            return None
        return _normalise_version(path.read_text(encoding="utf-8"))
    except Exception:                                   # noqa: BLE001 - defensive
        return None


@lru_cache(maxsize=1)
def pipeline_version() -> tuple[str, str]:
    """(version, where it came from).  Cached: it must not differ inside a run.

    Resolution order, first hit wins:
      1. PPV2_VERSION        explicit override (replaying a deployed revision)
      2. the build-time file what the image was built from, when a container
                             baked one in; outranks a developer's checkout
      3. GITHUB_SHA          exact, free on Actions
      4. git rev-parse HEAD  any other source checkout
      5. "dev"               nothing identified the build -> every run
                             bootstraps, which is loud rather than silent
    """
    explicit = _normalise_version(os.environ.get(VERSION_ENV))
    if explicit:
        return explicit, VERSION_ENV
    baked = _version_from_file()
    if baked:
        return baked, os.environ.get(VERSION_FILE_ENV) or DEFAULT_VERSION_FILE
    ci_sha = _normalise_version(os.environ.get(CI_SHA_ENV))
    if ci_sha:
        return ci_sha, CI_SHA_ENV
    from_git, dirty = _version_from_git()
    if from_git:
        src = "git HEAD"
        if dirty:
            src += "（工作区有未提交改动）"
        return from_git, src
    return DEV_VERSION, "未识别的构建"


ROOT_VERSION_KEY = "version"
ROOT_TS_KEY = "timestamp"
ROOT_BASE_KEY = "baseUrl"
ROOT_LEVELS_KEY = "levels"
ROOT_OPERATOR_KEY = "operator"

# Floor override, for experiments and replays:
#   ""            -> auto (live root.json)
#   "none"/"off"  -> no bound at all
#   "YYYYMMDD_HHMM[SS]" -> that exact instant
FLOOR_TS_ENV = "PPV2_FLOOR_TS"
ROOT_TS_TIMEOUT = 15
_TS_RE = re.compile(r"^(\d{8})_(\d{4}|\d{6})$")
