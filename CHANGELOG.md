# Changelog

## 0.3.0 (unreleased)
- **Waxman-Smits and dual water.** `sw_waxman_smits` (Newton, total porosity, B from `b_juhasz`
  or given), `sw_dual_water` (total or effective saturation), with helpers `qv_from_cec`,
  `qv_from_shale` (normalised Qv from logs, Juhasz 1981), `swb_from_vsh` and `rwb_from_shale`.
  `interpret()` accepts `"waxman_smits"` and `"dual_water"` in `sw_models` (new `Parameters`
  fields `temp_c`, `b`, `phit_shale_total`) and adds `SWT_*`, `SWB` and `QV` columns.
- **Shaly-sand-aware Rw.** `rw_shaly` inverts Archie, Simandoux, Indonesia or Waxman-Smits at
  Sw = 1; `estimate_rw` compares them over a water leg (optional `vsh_max`);
  `rt_shale_corrected` removes shale conduction from Rt for Pickett plots.
- **Interactive Pickett plot.** `plotting.pickett_interactive` (plotly, `pip install
  "shaly[interactive]"`): Rw slider, hover depth, raw / shale-corrected Rt toggle.
- **ML features.** New `shaly.features` module: `physics_features` and `add_physics_features`
  turn an interpretation into a model-ready feature table (Vsh, PHIT, PHIE, Sw per model, model
  spread, BVW, BVH, log Rt, log Rwa, Rt/Rsh, neutron-density separation, flags).
- `log_plot` keeps at least 0.2–200 ohm.m on the resistivity track.
- New notebook `examples/v03_models_and_features.ipynb` (Volve water leg Rw, five models on four
  wells, L5-8 wellsite check, new field: De Ruyter P11-A-02A) and script
  `examples/ml_features_force2020.py` (FORCE 2020 lithology, blind wells).

## 0.2.1 (merged 2026-12-27, not released separately; ships with 0.3.0)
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
