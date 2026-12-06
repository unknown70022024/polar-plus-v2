# polar-plus-v2 demo report

- scene time: `2026-11-22T17:00:21Z`
- sun mode: `actual`
- region: lat -5.0..25.0, lon -65.0..-35.0
- L1 source: `gcc_v2a`
- grid: [1080, 1080] x 41 layers (dz=0.5 km)

## L1 -- 3-D cloud field

- cloud fraction: 0.471
- column tau p50 / p95: 3.13 / 33.89
- cloud top p50 / p95: 3.10 / 12.97 km
- effective radius p50: 14.5 um; ice fraction 0.147
- GCC data fetched: **109.1 MB** in 26 range block reads (full granule is 1.42 GB)
- GCC valid fraction: cloud_top_height=0.47, cloud_bottom_height=0.47, cloud_eff_height=0.47, cloud_optical_depth=0.47, cloud_eff_particle_size=0.47, cloud_phase=1.00

## L2 -- forward operator

- nadir reflectance p50 / p95: 0.095 / 0.483
- single-scattering share: 0.013; two-stream diffuse share: 0.698
- surface: 0.12 (constant 0.12; no land/sea mask in this demo)

## L3 -- instrument and comparison

- stretch `reinhard`; black/white 0.0000/1.0000; PSF sigma 0.6 px; grid dx ~ 3.05 km
- Pearson r vs ABI C02: **0.712**; RMSE 0.134; bias -0.001
- hp_corr_3km: 0.159
- hp_corr_6km: 0.307
- hp_corr_12km: 0.429
- hp_corr_24km: 0.513

## What this is and is not

- The L1 column optical depth is the observation; the vertical arrangement inside the column is a stated model (truncated Gaussian centred on the retrieved effective height).
- L2 is single scattering + a two-stream diffuse term + a Lambertian surface. It is not a full 3-D multiple-scattering solver; gas absorption, polarisation and spherical geometry are not modelled.
- The ABI C02 0.5 km image is used as a reference/gate, not as a runtime texture.
- The surface albedo is a constant 0.12; no land/sea mask in this demo, so land/sea contrast is approximated.

## Files

- `l1_tau.png`
- `l1_cth.png`
- `l1_cross_section.png`
- `l2_nadir.png`
- `l2_oblique.png`
- `l2_components.png`
- `l3_nadir.png`
- `l3_oblique.png`
- `l3_compare_abi.png`
- `l3_psd.png`
- `l3_anaglyph.png`
