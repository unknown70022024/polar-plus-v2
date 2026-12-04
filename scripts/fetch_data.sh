#!/usr/bin/env bash
# Fetch the demo's ABI reference inputs (the L3 gate).
# GCC is NOT downloaded: run_demo.py reads only the needed HDF5 chunks of the
# remote GCC granule over HTTP Range. A full GCC file is ~1.42 GB; the needed
# 30x30 degree crop is a few chunks (~40-80 MB) and is fetched during L1.
set -u
D="${1:-data}"
mkdir -p "$D"

ABI_L2_BASE="https://noaa-goes19.s3.amazonaws.com"
ABI_L2_FILES=(
  "ABI-L2-COD2KMF/2026/326/17/OR_ABI-L2-COD2KMF-M6_G19_s20263261700216_e20263261709524_c20263261714248.nc"
  "ABI-L2-ACHTF/2026/326/17/OR_ABI-L2-ACHTF-M6_G19_s20263261700216_e20263261709524_c20263261712267.nc"
  "ABI-L2-CPSF/2026/326/17/OR_ABI-L2-CPSF-M6_G19_s20263261700216_e20263261709524_c20263261714249.nc"
  "ABI-L2-ACMF/2026/326/17/OR_ABI-L2-ACMF-M6_G19_s20263261700216_e20263261709524_c20263261710227.nc"
  "ABI-L2-CCLF/2026/326/17/OR_ABI-L2-CCLF-M6_G19_s20263261700216_e20263261709524_c20263261717500.nc"
)
ABI_C02="ABI-L1b-RadF/2026/326/17/OR_ABI-L1b-RadF-M6C02_G19_s20263261700216_e20263261709524_c20263261709560.nc"

get() {  # url, out
  [ -s "$2" ] && return 0
  echo "fetch $(basename "$2")"
  curl -L --retry 10 --retry-delay 3 --retry-all-errors -C - -o "$2" "$1" || true
}

for f in "${ABI_L2_FILES[@]}"; do
  out="$D/$(basename "$f")"
  get "$ABI_L2_BASE/$f" "$out"
done
get "$ABI_L2_BASE/$ABI_C02" "$D/$(basename "$ABI_C02")"

echo "--- inputs (GCC is read remotely, not stored here) ---"
ls -lh "$D"/*.nc 2>/dev/null || true
