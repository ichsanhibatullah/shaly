# Changelog

## 0.2.1 (unreleased)
- `standardize_curves` handles lasio duplicate mnemonics (`GR:1`, `RT:2`), preferring the plain
  name and then the lowest suffix, and skips curves that are entirely null.
- `read_las(depth_unit="m"|"ft")` converts depth units and always returns depth increasing,
  so bottom-up logged files work.
- New aliases: `ECGR` (GR), `NPHI_SAN` / `TNPH_SAN` (NPHI), `RT_HRLT` (RT).
- New notebook `examples/other_basins.ipynb`: blind test on L5-8 (Dutch North Sea) and
  Kennetcook #2 (Nova Scotia).

## 0.2.0 (2026-12-15)
- New `shaly.uncertainty` module: Monte Carlo net pay and hydrocarbon pore thickness with P90/P50/P10.
  - Distributions: `Fixed`, `Uniform`, `Triangular`, `Normal` (optionally truncated), `LogNormal`.
  - Correlated sampling (rank correlation via Gaussian copula), e.g. m–n.
  - Any numeric `Parameters` field or cutoff can be uncertain; one draw per realisation per zone.
  - `tornado()` one-at-a-time sensitivity and `rank_correlation()` global sensitivity.
  - `plotting.mc_plot` (histogram + exceedance) and `plotting.tornado_plot`.
- Volve 15/9-19 SR uncertainty notebook, including per-zone vs per-depth sampling comparison.
- scipy is now a dependency.

## 0.1.0 (2026-12-15)
- LAS I/O through lasio, with mnemonic standardisation (`read_las`, `write_las`).
- Shale volume from GR: linear, Larionov (Tertiary / older), Clavier, Steiber.
- Porosity: density, Wyllie sonic, neutron-density (average / RMS), effective porosity.
- Rw: apparent Rw, Pickett-plot fit, Arps temperature correction.
- Water saturation: Archie, Simandoux (classic and modified, any n), Indonesia.
- Cutoffs, net reservoir / net pay flags, interval and zone summaries.
- One-call `interpret()` workflow and matplotlib log / Pickett plots.
- Volve 15/9-19 SR demo notebook.
