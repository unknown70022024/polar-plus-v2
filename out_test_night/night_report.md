# Night-side test: day-side radiation on the night side

- L1 field: the same GCC day scene (unchanged); L2 time `2026-11-22T05:00:00Z`
- ABI reference: daytime C02 at `2026-11-22T17:00:21Z`

## Actual sun (control)

- R p50 / p95: 0.0000 / 0.0000
- correlation vs daytime ABI: nan

## Virtual local-noon sun

- R p50 / p95: 0.2956 / 0.2969
- correlation vs daytime ABI: nan

Only the sun direction changed. Cloud optical depth, cloud height,
particle size, phase, surface and the L2/L3 operators are identical,
so any visible texture is the same observed GCC cloud field. No
texture is synthesised to fill the night side.