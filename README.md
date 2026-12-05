# polar-plus-v2

A demo of a **strict L1 -> L2 -> L3** cloud rendering pipeline, inspired by the
V4 Milky-Way architecture: build a physical 3-D field from observations (L1),
propagate radiation through it (L2), and only then let an instrument model form
an image (L3).

This is a demo, not the production `polar_plus` pipeline. It is deliberately
small enough to run on a GitHub Actions runner and to be inspected stage by
stage.

## The three layers

| layer | file | input | output |
|---|---|---|---|
| **L1** | `l1_field.py` | GCC v2a (3 km) or VIIRS NCOMP/CloudHeight (750 m) | `data/l1_field.npz`: `ext[z,y,x]` [1/km], `reff`, `phase`, `tau_col`, `cth/cbh/ceh` |
| **L2** | `l2_rt.py` | `l1_field.npz` + solar geometry | `data/l2_radiance.npz`: TOA reflectance at nadir and at 45 deg view, single/diffuse/surface components |
| **L3** | `l3_instrument.py` | `l2_radiance.npz` (+ ABI C02 reference) | `out/*.png`, `out/l3_metrics.json` |

The stages are separate files and separate `.npz` products. L1 does not know
what a camera is; L2 does not know what an exposure is; L3 does not read the
observations. That is the point of the split.

## What the L1 field is

For every column:

```
z_base = cloud_bottom_height
z_top  = cloud_top_height
z_eff  = cloud_eff_height
tau    = cloud_optical_depth
reff   = cloud_eff_particle_size
phase  = cloud_phase   (1 water, 2 ice, 4 clear)
```

The vertical extinction profile is a **truncated Gaussian** centred on `z_eff`
and normalised so that its column integral equals the observed `tau`. The
column constraint is exact; the vertical arrangement is a stated model. GCC
gives one effective layer, not a multi-layer profile; EarthCARE/DARDAR would be
needed for true multi-layer structure.

The **ABI L2 fallback** (`--source abi_l2`) uses GOES-19 `COD2KMF` + `CPSF` +
`ACHTF` + `ACMF`. It estimates cloud top height from cloud-top temperature via
an ISA lapse rate and sets cloud base to `CTH - 2 km`. It is kept as a backup
and for local runs; the demo path is GCC.

## Partial GCC reads

The GCC granule is 1.42 GB, but L1 does not download it. The file is HDF5; each
cloud variable is stored in 1620x3240 chunks (2160x4320 for uint8 variables).
`common.open_gcc()` gives h5py a seekable HTTP file backed by fsspec range
requests, so opening the granule and reading a 30x30 degree crop fetches only
the HDF5 metadata plus the few chunks that overlap the crop. At 1/36 degree the
crop is 1080x1080 px, which touches one or two chunks per variable. The logs
report the per-variable read time; typical volume is tens of MB, not 1.4 GB.

## What L2 does

- single scattering along the view ray with a Henyey-Greenstein phase function;
- a 3-D sun-shadow approximation: the optical depth above a layer is shifted
  horizontally along the solar azimuth by the layer's height above the shadow
  receiver;
- a diffuse term `R_col = tau'/(1+tau')`, `tau'=(1-g)tau`, for the multiple
  scattering a single-scattering calculation misses;
- the single-scattering source is integrated **inside** each 0.5 km layer
  (`(1-exp(-dtau*K))/K`, `K=1/mu0+1/mu_view`), not applied as a thin shell.
  A geometrically thin cloud can hold its whole optical depth in one layer;
  the thin-shell form then added `~tau*P4/4pi` with no self-attenuation and
  produced reflectance above 1.0 (dead-white cloud cores).  With the exact
  layer integral the scene stays at `R<=1`, and the output is clipped at the
  physical ceiling of 1.0;
- a Lambertian surface, constant 0.12 for the daytime gate and 0.03 for the
  night renderer (no land/sea/snow mask either way).

It is **not** a full 3-D multiple-scattering solver. Gas absorption,
polarisation, spherical geometry and a land/sea albedo map are out of scope and
listed in the report.

## What L3 does

A Gaussian PSF, one global exposure, and a selectable display response:
`reinhard` for the daytime comparison, and `log`/`loglinear` for the night
side. The log response is a log-ratio between a low and a high reflectance
percentile, which is how night imagers show a two-decade radiance range; the
old log1p curve mapped the whole cloud deck into the top two display levels
and hid exactly the texture this demo is judged on. The same transform is
applied to the L2 render and to the reference. Metrics: Pearson r, RMSE,
bias, scale-resolved high-pass correlation and a radial power spectrum.

`loglinear` is the response the night products now use. A pure log curve spends
almost all of its 256 codes on the two decades below `R=0.2` and leaves only a
handful above `R=0.6`, where a saturated cloud deck lives; below `--knee` the
curve stays log, above it the response is linear in reflectance up to `--white`
(`--knee-frac` sets how much of the display range the log part gets). That is
what turns the thick-cloud plateau back into a gradient.

## Night side

The night side has two paths, both driven by real observations:

1. **Global: 3 km tiled GCC** (`night_tiles.py`).  The earlier hemisphere used
   `--stride 3`, i.e. it averaged 3x3 GCC blocks before any physics ran and
   threw away two thirds of the 1/36 deg grid.  The tiled renderer keeps the
   native 3 km grid, walks the hemisphere in 30 deg tiles, and stitches one
   full-resolution image.  It is lit by one fixed oblique light
   (`--sun-mode structure`, 15 deg elevation) so that an opaque cloud top
   shows its relief everywhere, and it is masked by the **actual** solar
   terminator.  The real Moon is available as `--sun-mode moon`; see
   "Why the light is a fixed oblique source" below.
2. **Regional: 750 m VIIRS NCOMP** (`night_viirs.py`).  NOAA's operational
   NCOMP EDR retrieves cloud optical depth and effective radius from the VIIRS
   Day/Night Band under moonlight at 750 m; CloudHeight supplies CTH,
   CloudPhase/CloudTopTemp the phase, CloudMask the clear/cloud decision.  L1
   is built at 750 m, L2 is lit by the **actual Moon** (ephemeris geometry,
   94.7% illuminated at this overpass), and L3 uses the loglinear response.  The
   control is the DNB radiance from the same 6-minute overpass, divided by the
   lunar cosine so the comparison is about cloud structure, not exposure.

The night field is real either way: the GCC COD/CTH/reff/phase or the NCOMP
COD/reff/CTH/phase.  Nothing is synthesised; the only model is the vertical
arrangement inside a column and the radiative operator.

### v3: the flat plates were the operator, not the tone curve

Everything above (in-layer attenuation, `loglinear`, the white point) moved
pixels around inside a field that at 3 km was **mostly constant**.  Measuring
the operator, not the display, found why:

| measurement | value |
|---|---|
| `shadow = exp(-tau_sun_eff)` percentiles | p1 0.000 / p10 0.067 / **p50 1.000** / p90 1.000 |
| `corr(shadow, R)` inside the saturated class | **0.995** |
| 3x3 local std of the display code, saturated class | **0.32 codes** (56.5% below 0.5) |
| `corr(R, CTH)` inside the saturated class | -0.51 (globally), -0.195 on a 540x540 crop |

`shadow` had only two values, 0 and 1, so `R = GAIN * R_col * (...)*(0.55+0.45*shadow)`
painted **two grey levels with hard edges**, and inside the `tau=32` plateau that
switch was the *entire* source of variation (0.995).  Cloud top height varied
from 1.8 to 14.5 km in the same region and changed nothing.

The fix is `geoshade.py`, a continuous geometric term applied to the cloud
reflectance:

1. **Slope illumination**: the normal of the retrieved `CTH` field dotted with
   the light direction, normalised so a flat top gives exactly 1.0;
2. **Height-field self-shadowing**: along the light azimuth a pixel is shaded
   when an upstream top rises above the light ray by more than `cot(sza)`,
   using a soft relative threshold instead of a 0/1 test;
3. gated by a smooth ramp on `tau` (4 to 12) so thin cloud and clear sky keep
   their own reflectance;
4. the bright end rolls off with a tanh knee at +15% so an already-opaque
   cloud never clips at 1.0 -- the "dead white" failure mode.

Measured over the full 3 km hemisphere (`out/night_tiles.json`, image max 252,
`clip_frac` 0.0):

| metric | before | after |
|---|---|---|
| 3x3 local std, saturated class | 0.32 codes | **3.05 codes** |
| share of saturated pixels below 0.5 codes | 56.5% | 23.4% |
| display codes 0-255 used in the saturated class | ~3 | 60+ |
| pixels at 255 | 0 | 0 |

![before / after](docs/night_v3_before_after.jpg)

Two further data-side fixes came out of the same measurement:

* **Speckle.**  GCC's optical depth is a per-pixel LUT look-up and returns
  isolated spikes; 4% of cloud pixels have no cloudy 8-neighbour.  Rendered at
  3 km those are salt-and-pepper noise, not structure.  `--despeckle 3` (median)
  plus a mask-normalised `--smooth 0.7` removes them.
* **Surface albedo.**  `_FillValue` in `cloud_optical_depth` is **not** a
  missing retrieval: `cloud_phase` there is 0 or 4, i.e. clear sky (100% of the
  fill pixels).  Those pixels need a *surface*, and the file has `surface_type`.
  `common.SURFACE_ALBEDO` is measured from this granule's own clear day-side
  `ref_0.63um` (water 0.073, cropland 0.126, barren 0.204, ...); the snow
  classes keep literature values.  GCC's `surface_type` is a 0.25 deg map, so
  its 8-pixel class edges are smoothed (`--surf-smooth 2.5`) and the whole
  surface is scaled by `--surf-gain 0.6` so the cloud stays the subject.

### Why the light is a fixed oblique source

At 2026-11-22 17:00 the Moon is above the horizon for 91.4% of the night
hemisphere (sublunar point 17.3 N, 73.5 E), so `--sun-mode moon` is a valid
product and it is what the 750 m path uses.  But the Moon is nearly overhead
over China (mu0 = 0.81 at 30 N 110 E), and an overhead light produces almost no
self-shadowing at 3 km: measured `hp_corr` of the shaded render against the DNB
degraded rather than improved.  The 3 km product therefore uses one fixed
oblique light (15 deg elevation, 315 deg azimuth) and says so: it is a
hillshade light for structure, not the real Moon.  The real-Moon render is
still available and is the physically honest control.

### Why the 3 km image clipped to white

The first 3 km hemisphere had 4.6% of its pixels at exactly 255.  It was not a
mask fill: every one of those pixels had a valid GCC optical depth.  Three
things stacked up:

1. **L2 overestimated thick cloud.**  The single-scattering sum treated each
   0.5 km layer as infinitesimally thin.  Night GCC columns are geometrically
   thin but optically thick (median cloud thickness ~1.3 km for `tau` at the
   LUT ceiling), so one layer carried `tau` without attenuating itself;
   reflectance reached 1.34, i.e. above unity.
2. **The night COD product saturates.**  GCC's night LUT piles ~7-10% of the
   cloud pixels on exactly `tau=32` (the water-cloud top bin), and ~2.5% on
   `tau=8`.  All the `tau=32` pixels have the same reflectance, so the bright
   cloud cores are a flat plateau instead of a gradient.
3. **The display white point was 0.70**, below that plateau's reflectance, so
   the whole plateau was clipped to 255.

Fix: exact in-layer attenuation (R max 1.34 -> 0.83 over the whole
hemisphere), night white point 0.70 -> 0.85, an exponential highlight
shoulder at 0.92 and a 1.3 midtone lift, so no pixel reaches 255 by clipping.

![night clipping diagnosis](docs/night_clip_diagnosis.jpg)  The 255 fraction is now 0.0 on the test crop
(was 8.9%) and the hemisphere image reports `clip_frac` in `night_tiles.json`.

### Why that still looked like the same image

Getting the pixels off 255 is necessary but not sufficient: on the 3 km
hemisphere the fix moved only the top ~4.6% of pixels, by ~20 codes, and the
flat white sheet stayed flat.  The plateau is *inside* the log curve's
compressed top -- every `R` from 0.65 to 0.79 lands between code 240 and 246 --
so a plateau at `R~0.72` keeps six codes of separation no matter where the
white point is placed, and the eye reads it as one white sheet.  Moving the
white point from 0.70 to 0.85 simply moved 255 to 249.

The `loglinear` response fixes that by spending the top 45% of the display
range linearly on `R` in `0.35..0.95`: the saturated plateau now spans ~90
codes instead of six, so the cloud deck shows its internal gradient.  Measured
over the whole hemisphere, the top decile spans 67 display codes (was 30, and
the top 4.6% of them were pinned at 255), the maximum is 237 instead of 255,
and `clip_frac` is 0.0.

![night tone response](docs/night_tone_fix.jpg)

### What the remaining flat patches are (it is a fill, but not in our parser)

A flat patch that looks like "out of range -> filled with white" is exactly what
it looks like, and the fill is real, but it happens inside the GCC product, not
in `decode_gcc`.  Reading the raw granule over China (73-136 E, 18-53 N,
1260x2268 px):

| raw `cloud_optical_depth` | share | what it is |
|---|---|---|
| 65535 (`_FillValue`) | 41.4% | no retrieval; identical mask in `cloud_top_height` (100% overlap) |
| 3200 -> `tau=32.00` | 4.81% | the night LUT **top bin** -- every one of these pixels is exactly 32.00 |
| 800 -> `tau=8.00` | 4.49% | the next LUT bin |

`_FillValue` is 65535, `valid_range` is `[1, 15000]`, so 32.00 is not a fill
code -- it is the top of a coarse look-up table.  But because every one of those
pixels carries the same optical depth, they all get the same reflectance
(`R = 0.704 +- 0.001`) and therefore a **single display code (218)**.  No tone
curve can put texture into a value that does not vary.  Those patches are
5.5% of the hemisphere (`tau >= 31.9`), and they are the "white blobs".

The grey plates are the other half of the same story: the 41.4% fill pixels
become `tau=0`, are shaded with the surface albedo, and 0.08 of a local-noon
sun is as bright as thin cloud -- hence grey.  0.03 puts them at black.

![China diagnosis](docs/night_china_diagnosis.jpg)

The **grey plates** were the 41.4% clear-sky pixels drawn with a constant 0.12
(albedo) x mu0, which is as bright as thin cloud.  They are now drawn with the
per-`surface_type` albedo scaled by 0.6, and the display black point is 0.006
instead of 0.02, so a dark moonlit surface stays visible while cloud remains
much brighter.  (An earlier version of this paragraph blamed 4x4 blocks in the
cloud mask; re-measuring the raw granule showed no block structure in
`cloud_optical_depth` -- the only 8-pixel blockiness is in `surface_type`.)

## Demo scene

- time: `2026-11-22T17:00:21Z`
- region: lat `-5..25`, lon `-65..-35` (tropical Atlantic / Caribbean)
- L1: GCC v2a `2026326.1700` (3 km, 6480x12960 global grid, cropped)
- reference: GOES-19 ABI C02 0.5 km full disk, same time
- fallback: GOES-19 ABI L2 `COD2KMF/ACHTF/CPSF/ACMF` (2 km)

## Run locally

```bash
pip install -r requirements.txt
# GCC path (intended):
python run_demo.py --source gcc --gcc data/gcc.nc \
  --abi-l2-dir data --abi-c02 data/OR_ABI-L1b-RadF-M6C02_G19_...nc \
  --out out --lat0 -5 --lat1 25 --lon0 -65 --lon1 -35 \
  --time 2026-11-22T17:00:21Z
# ABI L2 fallback:
python run_demo.py --source abi_l2 --abi-l2-dir data \
  --abi-c02 data/OR_ABI-L1b-RadF-M6C02_G19_...nc \
  --out out --lat0 -5 --lat1 25 --lon0 -65 --lon1 -35 \
  --time 2026-11-22T17:00:21Z
```

## Run on GitHub Actions

`.github/workflows/demo.yml` runs on pushes to `main` (and manually via
`workflow_dispatch`). It downloads the ABI reference/fallback inputs, reads the
GCC crop remotely, runs the three stages,
uploads `out/` as an artifact, and pushes the outputs to the `demo-output`
branch for easy viewing.

## Outputs

| file | content |
|---|---|
| `out/l1_tau.png` | L1 column optical depth |
| `out/l1_cth.png` | L1 cloud top height |
| `out/l1_cross_section.png` | L1 extinction cross-section with top/bottom |
| `out/l2_nadir.png` | L2 TOA reflectance, nadir |
| `out/l2_oblique.png` | L2 TOA reflectance, view zenith 45 deg |
| `out/l2_components.png` | single / diffuse / total |
| `out/l3_nadir.png` | L3 instrument image |
| `out/l3_oblique.png` | L3 oblique view |
| `out/l3_compare_abi.png` | L3 vs ABI C02 vs difference |
| `out/l3_psd.png` | radial power spectrum |
| `out/l3_anaglyph.png` | red/cyan parallax anaglyph |
| `out/night_hemisphere.png` | 3 km tiled night hemisphere (GCC, loglinear response) |
| `out/night_viirs_750m.png` | 750 m night cloud image (NCOMP + Moon) |
| `out/night_750_panels.png` | NCOMP COD / CTH / our render / DNB |
| `out/night_vs_dnb_preview.png` | our 750 m render next to the DNB |
| `out/night_750_psd.png` | 750 m power spectrum vs DNB |
| `out/report.md` | measured report |

## Known limitations

- L1 is one effective cloud layer per column; no true multi-layer profile.
- Missing GCC cloud-top/bottom heights are filled from the nearest valid
  retrieval (not a constant), so large gaps are interpolated, not observed.
- The global night field is 3 km GCC; its Nyquist is ~6 km.  Sub-3 km texture
  needs the 750 m NCOMP path, which only exists along VIIRS night overpasses
  (it is a swath product, not a global grid).
- L2 is single scattering + two-stream diffuse; no full multiple scattering.
- Surface albedo is a constant (0.12 day, 0.03 night); there is no
  land/sea/snow mask, so a snow-covered surface is drawn as dark as ocean.
- The night COD LUT saturates at `tau=32` for water cloud and `tau=150` in the
  daytime product, and the clear/cloud mask is computed on 4x4 pixel blocks.
  Flat bright cores and 12 km mask blocks are data properties, not rendering
  artefacts; the renderer no longer turns them into clipped white.
- NCOMP is a retrieval, so it has its own noise and clear/cloud decision; the
  750 m image is smoother than the raw DNB but keeps real 750 m structure.
- The 750 m render uses a nadir view; DNB at the swath edge is off-nadir, so
  brightness is compared structurally, not radiometrically.
