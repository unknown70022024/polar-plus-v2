#!/usr/bin/env bash
# Fetch the demo inputs. GCC is the product path; ABI L2 is the fallback;
# ABI C02 0.5 km is the reference/gate. GitHub runners reach NASA/NOAA fast;
# the local machine does not, which is why this runs in Actions.
set -u
D="${1:-data}"
mkdir -p "$D"

GCC_URL="https://satcorps.larc.nasa.gov/prod/GCC-GEO-LEO/v2a/visst-pixel-netcdf/2026/11/22/satcorps-gcc.v02a.geoleo.glob-comp.2026326.1700.3km.nc"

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

get "$GCC_URL" "$D/gcc.nc"
if [ -s "$D/gcc.nc" ]; then
  if python -c "import h5py,sys; h5py.File(sys.argv[1],'r').close()" "$D/gcc.nc" 2>/dev/null; then
    echo "GCC ok: $(ls -lh "$D/gcc.nc")"
  else
    echo "GCC file is not a valid HDF5; removing so L1 falls back to ABI L2"
    rm -f "$D/gcc.nc"
  fi
fi

for f in "${ABI_L2_FILES[@]}"; do
  out="$D/$(basename "$f")"
  get "$ABI_L2_BASE/$f" "$out"
done
get "$ABI_L2_BASE/$ABI_C02" "$D/$(basename "$ABI_C02")"

echo "--- inputs ---"
ls -lh "$D"/*.nc 2>/dev/null || true
