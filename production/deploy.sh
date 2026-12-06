#!/usr/bin/env bash
# production/deploy.sh -- the 4-hourly job: newest granule -> published site.
#
# Run by cron on the machine that holds the checkout, not by GitHub Actions.
# Two reasons, both measured:
#
#   * the clock.  v1 measured GitHub's `schedule:` firing 2-6 times a day out
#     of 12 requested, median gap 4.57 h against a 2 h design interval.  Cron
#     on a machine that is already running has no such failure mode.
#   * the download.  1.4 GB per run; doing it here keeps it off the Actions
#     minutes and lets it land on the disk that has 493 GB free.
#
# Exit codes: 0 published or nothing to do, non-zero means look at the log.
# Nothing here is allowed to publish a partial or unhealthy field: every
# decision is made by `ppv2.cli`, which refuses on the gate, on a source file
# that moved during the read, and on a placeholder base URL.
set -uo pipefail

REPO="/run/media/unknown_user/My Passport/polar-plus-v2"
PROD="$REPO/production"
CACHE="$REPO/data"                      # gitignored, on the 493 GB volume
OUT="$REPO/out_field"                   # build tree, also gitignored
LOG_DIR="$REPO/logs"
REMOTE="git@github.com:unknown70022024/polar-plus-v2.git"
BASE_URL="https://unknown70022024.github.io/polar-plus-v2"
PY="/usr/bin/python3"
LOCK="$CACHE/.deploy.lock"

mkdir -p "$CACHE" "$LOG_DIR"
STAMP=$(date -u +%Y%m%d_%H%M%S)
LOG="$LOG_DIR/deploy_$STAMP.log"

# One run at a time.  A 4-hourly job that overlaps itself would race on the
# same build tree and the same branch.
exec 9>"$LOCK"
if ! flock -n 9; then
    echo "$(date -u +%FT%TZ) another run holds $LOCK, exiting"
    exit 0
fi

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

cd "$PROD" || { log "无法进入 $PROD"; exit 1; }
log "=== deploy $STAMP  (repo $REPO)"

export PYTHONUNBUFFERED=1
export PPV2_PUBLIC_BASE_URL="$BASE_URL"
export PPV2_GATE_ENFORCE=1

# ---- 1. which granule -------------------------------------------------------
# PPV2_AT=2026-12-06T10:00:00Z replays one nominal hour instead of walking.
# Used for a manual replay, and for testing this script without waiting for a
# fresh granule.
AT="${PPV2_AT:-}"
if [ -n "$AT" ]; then
    PLAN=$("$PY" -m ppv2.cli --plan --at "$AT" 2>&1)
else
    PLAN=$("$PY" -m ppv2.cli --plan 2>&1)
fi
echo "$PLAN" >> "$LOG"
LINE=$(printf '%s\n' "$PLAN" | grep -m1 '^INPUT' || true)
if [ -z "$LINE" ]; then
    log "没有可用输入（NASA 不可达或窗口内没有健康文件），本次不发布"
    exit 0
fi
URL=$(printf '%s' "$LINE" | cut -f2)
HOUR=$(printf '%s' "$LINE" | cut -f3)
log "选定 $HOUR  $URL"

# ---- 2. download ------------------------------------------------------------
# Measured from this host on 2026-12-06 against satcorps: one stream ran at
# 50 KB/s - 2.0 MB/s depending on the minute, and a 4-way split sustained
# 2.8 MB/s.  Worse, a single stalled stream once crawled at 85 KB/s while the
# other three had already finished, which is what a naive parallel download
# does -- it waits for the slowest.
#
# So: 12 segments, fetched in parallel, and every round re-fetches only the
# *missing* bytes of each segment with a fresh connection.  A segment that
# stalls is abandoned at its current length and resumed next round instead of
# holding everything up.  The parts live under a URL-keyed directory and are
# removed only after the assembled file matches Content-Length, so re-running
# the job resumes rather than restarting.
#
# The verification is not decoration: the granule is HDF5, so a short segment
# shifts every following byte and the file still opens, decodes, and produces
# a field that is subtly and silently wrong.
PARTS=""
NC=""

fetch_granule() {
    local url="$1"
    local key size n=12 chunk round i start end want got started

    key=$(printf '%s' "$url" | md5sum | cut -c1-12)
    PARTS="$CACHE/parts_$key"
    NC="$CACHE/gcc_$key.nc"

    size=$(curl -sSI --connect-timeout 30 --max-time 60 "$url" \
           | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2; exit}')
    # A granule already complete on disk is not downloaded again: a run that
    # failed at the build (a gate rejection, a torn read) should not cost
    # another 1.3 GB and 15 minutes next time.
    if [ -n "${size:-}" ] && [ -f "$NC" ] && \
       [ "$(stat -c%s "$NC")" = "$size" ]; then
        log "复用已下载的 $NC（$size 字节）"
        return 0
    fi
    if [ -z "${size:-}" ] || [ "$size" -lt 100000000 ]; then
        log "取不到合理的大小（${size:-未知}），退化成单流下载"
        curl -fL --retry 4 --retry-all-errors --retry-delay 5 \
             --connect-timeout 30 --max-time 3000 -sS -o "$NC" "$url"
        return $?
    fi
    log "文件 $size 字节，分 $n 段并行下载（parts: $PARTS）"
    chunk=$(( (size + n - 1) / n ))
    mkdir -p "$PARTS"

    for round in 1 2 3 4; do
        started=0
        for i in $(seq 1 "$n"); do
            start=$(( (i - 1) * chunk ))
            end=$(( i * chunk - 1 ))
            [ "$end" -ge "$size" ] && end=$(( size - 1 ))
            want=$(( end - start + 1 ))
            got=0
            [ -f "$PARTS/$i" ] && got=$(stat -c%s "$PARTS/$i" 2>/dev/null || echo 0)
            if [ "$got" -gt "$want" ]; then
                # Longer than the range it stands for: a curl that retried an
                # explicit range appends that range a second time, so the file
                # holds duplicate bytes.  Which bytes are duplicated cannot be
                # told from the length, so the part is thrown away rather than
                # repaired -- an HDF5 file assembled from it still opens and
                # decodes, which is exactly the failure that must not ship.
                log "第 $i 段 $got > $want 字节（曾被重复写入），丢弃重下"
                rm -f "$PARTS/$i"
                got=0
            fi
            [ "$got" -ge "$want" ] && continue
            # No --retry here, deliberately: a retried range re-requests from
            # the *original* offset and appends those bytes a second time,
            # duplicating them into the part file.  Resume is this loop's job
            # -- it re-reads each part's size and asks for exactly the rest.
            # --speed-limit abandons a transfer that has gone to sleep, which
            # is what a stalled NASA connection looks like: still open,
            # ~85 KB/s, and --max-time alone would sit on it for 15 minutes.
            ( curl -fsS --connect-timeout 20 --max-time 600 \
                   --speed-limit 20480 --speed-time 60 \
                   -r "$((start + got))-$end" "$url" >> "$PARTS/$i" 2>/dev/null ) &
            started=$(( started + 1 ))
        done
        [ "$started" -eq 0 ] && break
        wait
        log "第 $round 轮补了 $started 段，现有 $(du -cb "$PARTS"/* 2>/dev/null | tail -1 | cut -f1) / $size 字节"
    done

    local total=0
    for i in $(seq 1 "$n"); do
        start=$(( (i - 1) * chunk ))
        end=$(( i * chunk - 1 ))
        [ "$end" -ge "$size" ] && end=$(( size - 1 ))
        want=$(( end - start + 1 ))
        got=$(stat -c%s "$PARTS/$i" 2>/dev/null || echo 0)
        if [ "$got" -ne "$want" ]; then
            log "第 $i 段 $got/$want 字节，放弃本次下载（分段保留，下次续传）"
            return 1
        fi
        total=$(( total + got ))
    done
    if [ "$total" -ne "$size" ]; then
        log "分段合计 $total != $size，放弃"
        return 1
    fi
    # Concatenated one by one, not `cat "$PARTS"/$(seq ...)`: word splitting
    # puts the directory prefix on the first name only, so that form reads
    # segment 1 and then looks for files called "2", "3", ... in the current
    # directory.  It fails safe (cat's status is checked) but it fails.
    : > "$NC"
    for i in $(seq 1 "$n"); do
        cat "$PARTS/$i" >> "$NC" || return 1
    done
    local got_size
    got_size=$(stat -c%s "$NC")
    if [ "$got_size" -ne "$size" ]; then
        log "拼接后 $got_size != $size，丢弃"
        rm -f "$NC"
        return 1
    fi
    rm -rf "$PARTS"
    PARTS=""
    return 0
}

if ! fetch_granule "$URL"; then
    log "下载未完成：$URL"
    exit 1
fi
log "下载完成 $(du -h "$NC" | cut -f1)"

# Byte count is not integrity: a segment assembled from a duplicated tail keeps
# the right length and the wrong bytes, and HDF5 then fails with "wrong B-tree
# signature" halfway through the build.  This opens the file and reads one
# band of every consumed variable before anything depends on it.  It cannot
# catch a corrupted *data* chunk (HDF5 stores no per-chunk checksum), but it
# catches the structural damage that reassembly produces.
if ! "$PY" - "$NC" <<'PYCHECK' >> "$LOG" 2>&1
import sys
import h5py
with h5py.File(sys.argv[1], "r") as f:
    for name in ("cloud_phase", "cloud_optical_depth", "cloud_top_height"):
        f[name][0, 3000:3060, :].max()
    f["lat"][:]
print("HDF5 结构检查通过")
PYCHECK
then
    log "下载的文件读不出来（结构损坏），丢弃，下次重下"
    rm -f "$NC"
    rm -rf "$PARTS"
    exit 1
fi

# ---- 3. build (no publish yet: storms.json/aurora.json are attached next) ---
rm -rf "$OUT"
set +e
"$PY" -m ppv2.cli --gcc "$NC" --gcc-url "$URL" --time "$HOUR" \
    --out "$OUT" --enforce-gate >> "$LOG" 2>&1
RC=$?
set -e
case "$RC" in
    0) log "构建完成" ;;
    2) log "完整性门限不通过，本次不发布（线上保持上一版）"; exit 0 ;;
    4) log "源文件在读取期间被 NASA 改写，本次不发布，下一轮重取"; exit 0 ;;
    3) log "没有可用输入，本次不发布"; exit 0 ;;
    *) log "构建失败，退出码 $RC"; exit "$RC" ;;
esac

# ---- 4. sidecars ------------------------------------------------------------
# v1 stays the authority for lightning; aurora is fetched from NOAA directly
# and falls back to v1's copy.  Failures here do not stop the publication.
"$PY" -m ppv2.sidecars --out "$OUT" >> "$LOG" 2>&1
log "侧车：$( [ -f "$OUT/storms.json" ] && echo -n 'storms.json ' ; \
              [ -f "$OUT/aurora.json" ] && echo -n 'aurora.json ' ; echo)"

# ---- 5. publish -------------------------------------------------------------
set +e
"$PY" -m ppv2.publish --dir "$OUT" --remote "$REMOTE" \
    --message "cloud field $HOUR" >> "$LOG" 2>&1
RC=$?
set -e
if [ "$RC" -ne 0 ]; then
    log "发布会失败，退出码 $RC（见 $LOG）"
    exit "$RC"
fi

# ---- 6. tidy ----------------------------------------------------------------
# Keep the tree and this run's download; drop the rest so the cache cannot grow
# to tens of gigabytes.
ls -1t "$CACHE"/gcc_*.nc 2>/dev/null | tail -n +2 | xargs -r rm -f
[ -n "${PARTS:-}" ] && rm -rf "$PARTS"
find "$LOG_DIR" -name 'deploy_*.log' -mtime +14 -delete 2>/dev/null || true
log "完成：$(tail -3 "$LOG" | grep -E '已推送|未推送' | tail -1)"
exit 0
