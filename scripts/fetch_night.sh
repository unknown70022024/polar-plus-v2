#!/usr/bin/env bash
# Fetch the 750 m nighttime inputs: VIIRS NCOMP (COD/reff), CloudHeight
# (CTH), CloudPhase, CloudMask, and the DNB SDR/GEO for the same overpass.
# All are public NOAA-20 products on the noaa-nesdis-n20-pds S3 bucket.
set -u
D="${1:-data}"
N="${D}/night"
mkdir -p "$N" "$D/dnb"

B="https://noaa-nesdis-n20-pds.s3.amazonaws.com"
NC="VIIRS-JRR-CloudNCOMP/2026/11/22/JRR-CloudNCOMP_v3r2_j01_s202611221700538_e202611221702183_c202611221727455.nc"
CH="VIIRS-JRR-CloudHeight/2026/11/22/JRR-CloudHeight_v3r2_j01_s202611221700538_e202611221702183_c202611221722020.nc"
CP="VIIRS-JRR-CloudPhase/2026/11/22/JRR-CloudPhase_v3r2_j01_s202611221700538_e202611221702183_c202611221722020.nc"
CM="VIIRS-JRR-CloudMask/2026/11/22/JRR-CloudMask_v3r2_j01_s202611221700538_e202611221702183_c202611221722020.nc"
SV="VIIRS-DNB-SDR/2026/11/22/SVDNB_j01_d20261122_t1700538_e1702183_b46696_c20261122171748838000_oeac_ops.h5"
GD="VIIRS-DNB-GEO/2026/11/22/GDNBO_j01_d20261122_t1700538_e1702183_b46696_c20261122171548645000_oeac_ops.h5"

get() {  # url, out
  [ -s "$2" ] && return 0
  echo "fetch $(basename "$2")"
  curl -L --retry 8 --retry-delay 3 --retry-all-errors -C - -o "$2" "$1" || true
}

get "$B/$NC" "$N/ncomp_1700.nc"
get "$B/$CH" "$N/CloudHeight_1700.nc"
get "$B/$CP" "$N/CloudPhase_1700.nc"
get "$B/$CM" "$N/CloudMask_1700.nc"
get "$B/$SV" "$D/dnb/dnb_1700.h5"
get "$B/$GD" "$D/dnb/geo_1700.h5"
ls -lh "$N"/*.nc "$D/dnb"/*.h5 2>/dev/null || true
