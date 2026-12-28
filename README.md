# shaly

[![CI](https://github.com/ichsanhibatullah/shaly/actions/workflows/ci.yml/badge.svg)](https://github.com/ichsanhibatullah/shaly/actions/workflows/ci.yml)

**Deterministic well-log interpretation for Python, built on top of [lasio](https://github.com/kinverarity1/lasio).**

lasio reads your LAS files. `shaly` turns the curves into a petrophysical
interpretation: shale volume, porosity, water saturation with five models
(Archie, Simandoux, Indonesia, Waxman-Smits and dual water), shaly-sand-aware Rw,
cutoffs, net pay with uncertainty, and physics-based features for machine learning.
Every equation is a plain, vectorised function you can test and read, and one
call runs the whole chain.

![Volve 15/9-19 SR interpretation](docs/images/volve_logplot.png)

## Install

```bash
pip install shaly            # core: numpy, pandas, scipy, lasio
pip install "shaly[plot]"    # + matplotlib plots
pip install "shaly[interactive]"  # + plotly interactive Pickett plot
```

## Quick start

```python
import shaly as sh

df, las = sh.read_las("15-9-19_SR_COMP.LAS")       # DEN->RHOB, NEU->NPHI, RDEP->RT ...

params = sh.Parameters(
    rw=0.0185, a=1, m=2, n=2,
    gr_clean=15, gr_shale=80, vsh_method="larionov_older",
    neutron_in_percent=True,
    sw_models=("archie", "simandoux", "indonesia"),
    cutoff_model="indonesia",
    cutoffs=sh.Cutoffs(vsh_max=0.4, phi_min=0.10, sw_max=0.5),
)
out = sh.interpret(df.loc[4250:4500], params)       # adds VSH, PHIT, PHIE, SW_*, PAY_FLAG
print(sh.summarize(out.loc[4300:4345]))             # gross, net pay, N/G, PHIE, Sw, HC column
```

Or use the functions directly:

```python
vsh = sh.vsh_larionov_tertiary(df["GR"], 20, 120)
phie = sh.phi_effective(sh.phi_neutron_density(sh.phi_density(df["RHOB"]), df["NPHI"] / 100), vsh, None)
sw = sh.sw_indonesia(df["RT"], phie, vsh, rw=0.05, rsh=2.0)
fit = sh.pickett_fit(water["RT"], water["PHIT"], m=2.0)   # Rw from the Sw = 1 line
```

## What's included

| Step | Functions |
|---|---|
| LAS I/O (via lasio) | `read_las`, `write_las`, `standardize_curves` |
| Shale volume | `gamma_ray_index`, `vsh_linear`, `vsh_larionov_tertiary`, `vsh_larionov_older`, `vsh_clavier`, `vsh_steiber` |
| Porosity | `phi_density`, `phi_sonic_wyllie`, `phi_neutron_density` (average / RMS), `phi_effective` |
| Formation water | `rwa`, `rw_from_rwa`, `pickett_fit`, `rw_temperature_correction` (Arps); v0.3: `rw_shaly`, `estimate_rw`, `rt_shale_corrected` |
| Water saturation | `sw_archie`, `sw_simandoux` (classic / modified, any *n*), `sw_indonesia`; v0.3: `sw_waxman_smits`, `sw_dual_water`, `b_juhasz`, `qv_from_cec`, `qv_from_shale`, `swb_from_vsh`, `rwb_from_shale` |
| Net pay | `Cutoffs`, `apply_cutoffs`, `summarize`, `summarize_zones` |
| Workflow & plots | `interpret`, `Parameters`, `plotting.log_plot`, `plotting.pickett_plot` |
| Interactive (v0.3) | `plotting.pickett_interactive` (plotly: Rw slider, raw / shale-corrected Rt) |
| ML features (v0.3) | `physics_features`, `add_physics_features` |
| Uncertainty (v0.2) | `run_monte_carlo`, `tornado`, `sample_parameters`, `Fixed` / `Uniform` / `Triangular` / `Normal` / `LogNormal`, `plotting.mc_plot`, `plotting.tornado_plot` |

All functions accept scalars, NumPy arrays or pandas Series, keep the Series
index, propagate NaN, and clip results to physical ranges.

## Saturation equations

| Model | Equation |
|---|---|
| Archie (1942) | $S_w = \left(\dfrac{a R_w}{\phi^m R_t}\right)^{1/n}$ |
| Simandoux (1963) | $\dfrac{1}{R_t} = \dfrac{\phi^m S_w^n}{a R_w} + \dfrac{V_{sh} S_w}{R_{sh}}$ (modified: divide the first term by $1-V_{sh}$) |
| Indonesia (Poupon & Leveaux, 1971) | $\dfrac{1}{\sqrt{R_t}} = \left[\dfrac{V_{sh}^{\,1 - V_{sh}/2}}{\sqrt{R_{sh}}} + \dfrac{\phi^{m/2}}{\sqrt{a R_w}}\right] S_w^{n/2}$ |

| Waxman-Smits (1968) | $\dfrac{1}{R_t} = \dfrac{\phi_t^{m^*} S_{wt}^{n^*}}{a}\left(\dfrac{1}{R_w} + \dfrac{B\,Q_v}{S_{wt}}\right)$ |
| Dual water (Clavier et al., 1984) | $\dfrac{1}{R_t} = \dfrac{\phi_t^{m} S_{wt}^{n}}{a}\left[\dfrac{1}{R_w} + \dfrac{S_{wb}}{S_{wt}}\left(\dfrac{1}{R_{wb}} - \dfrac{1}{R_w}\right)\right]$ |

Every shaly-sand model reduces exactly to Archie when its shale term is zero; the test suite checks this,
and checks that every returned Sw satisfies its own equation. Waxman-Smits and dual water work on total
porosity; without core CEC, shaly estimates Qv from the logs (normalised Qv, Juhasz 1981) and bound water from
$S_{wb} = V_{sh}\,\phi_{t,sh}/\phi_t$.

## Why the Indonesia equation?

Poupon and Leveaux built it for Indonesian reservoirs: fresh formation water and
high shale content, where Simandoux was developed for saline water. The demo
compares both on the same Volve inputs:

![Sw vs Vsh for each model](docs/images/synthetic_sw_vs_vsh.png)

See [`examples/volve_demo.ipynb`](examples/volve_demo.ipynb) for the full workflow:
Pickett-plot Rw, interpretation, model-gap analysis and net pay by model.

## Net pay with uncertainty (v0.2)

Interpretation parameters are estimates, so `shaly.uncertainty` turns them into
distributions and runs the whole workflow as a Monte Carlo simulation. The output is
**P90 / P50 / P10** net pay and hydrocarbon pore thickness
(HCPT = Σ h·PHIE·(1−Sw), the hydrocarbon pore volume per unit area).

```python
dists = {
    "m": sh.Triangular(1.8, 2.0, 2.2),
    "n": sh.Triangular(1.8, 2.0, 2.4),
    "rw": sh.LogNormal(median=0.0185, high_low_ratio=2.0),
    "gr_shale": sh.Triangular(70, 80, 100),
    "vsh_max": sh.Triangular(0.3, 0.4, 0.5),   # cutoffs can be uncertain too
}
res = sh.run_monte_carlo(zone, base, dists, n=2000, correlations={("m", "n"): 0.6}, seed=42)
res.percentiles()                       # P90 (low), P50, P10 (high) of every output
sh.tornado(zone, base, dists)           # one-at-a-time sensitivity
res.rank_correlation("hc_column")       # global sensitivity
```

Design choices:

* **One parameter draw per realisation, applied to the whole zone.** m, n and Rw are
  systematic: if they are wrong, they are wrong everywhere. Redrawing them at every depth
  lets errors cancel and makes the spread roughly 10× too narrow on the Volve example.
* **Correlated inputs.** Rank correlations (e.g. m–n) are imposed with a Gaussian
  copula, which keeps every marginal distribution exactly.
* **Industry percentile convention.** P90 is the low case and P10 the high case.
* **Scope.** This is in-well net pay / HCPT uncertainty, not a reserves estimate.

![Monte Carlo net pay and HCPT](docs/images/volve_mc_distributions.png)
![Tornado chart](docs/images/volve_tornado.png)

On the Volve Hugin oil leg, the GR clean/shale picks and the Vsh cutoff move HCPT more
than Rw, m or n. In a shaly sand, the shale-volume picks drive more of the uncertainty
than the Archie parameters do. See
[`examples/volve_uncertainty.ipynb`](examples/volve_uncertainty.ipynb).

## v0.3: shaly-sand Rw, cation-exchange models, a new field and ML features

**Shaly-sand-aware Rw.** In a shaly water leg the shale conducts too, so Archie's Rwa comes out
*low*, and every Sw computed with it too low. `estimate_rw` inverts each model at Sw = 1 instead.
On the Volve water leg (Vsh ≤ 0.4) Archie gives Rw ≈ 0.018 Ω·m and Simandoux ≈ 0.025 Ω·m, about
40% higher:

![Shale-corrected Pickett on the Volve water leg](docs/images/volve_rw_shale_corrected.png)

```python
est = sh.estimate_rw(water["RT"], water["PHIT"], water["VSH"], rsh=1.19)   # archie / simandoux / indonesia
from shaly.plotting import pickett_interactive
pickett_interactive(out["RT"], out["PHIT"], rw=0.0185, vsh=out["VSH"], rsh=1.19).show()
```

**Five models, four wells, one new field.** Waxman-Smits and dual water sit next to the
Vsh-based models (`sw_models=(..., "waxman_smits", "dual_water")`, plus `temp_c` for B):

![Five saturation models on four wells](docs/images/five_models_four_wells.png)

* **De Ruyter P11-A-02A** (new field: a horizontal LWD well in a producing Dutch oil field): the sands read
  oil-bearing with every model (Sw ≈ 0.15) along 404 m of the 672 m lateral, and stay pay even at seven
  times the assumed Rw.
* **L5-8 reality check:** the file's own 1999 wellsite answer (HILT, Rw 0.015) calls the well wet. shaly's
  Rw (0.014) matches it and its main sand reads wet, but in the washout the cation-exchange models dip
  below the pay cutoff. In salt-saturated brine, Qv comes out as zero, so the difference is total vs
  effective porosity, not clay conduction.

See [`examples/v03_models_and_features.ipynb`](examples/v03_models_and_features.ipynb).

**Physics features for ML.** `add_physics_features` runs the interpretation per well and appends
Vsh, PHIT, PHIE, Sw per model, model spread, BVW, BVH, log Rt, log Rwa, Rt/Rsh and neutron-density
separation. On the FORCE 2020 lithology data (LightGBM, validated by well only), adding them helped a
little, and not on every well:

| Features | CV accuracy (98 wells, by well) | CV penalty score | Hidden test accuracy (10 wells) | Hidden test score |
|---|---|---|---|---|
| Raw logs + depth | 0.597 | −1.114 | 0.604 | −1.126 |
| + shaly features | 0.619 | −1.047 | 0.626 | −1.104 |
| + shaly features without Sw | 0.619 | −1.047 | 0.611 | −1.126 |

The per-well gain is +0.05 penalty score on average (95% CI −0.02 to +0.12; 56 of 98 wells better), and 7
of the 10 hidden wells improved. The most useful features were the per-well normalised ones, Rt/Rsh and
Vsh, which put every well on its own shale baseline. Script:
[`examples/ml_features_force2020.py`](examples/ml_features_force2020.py) (one seed, every 4th sample).

## Tested on other basins

shaly was built on Volve, so it was also run blind on two open wells from different basins,
with no changes to the methods:

| Well | Basin | Result |
|---|---|---|
| L5-8 (NLOG, 1999) | Southern North Sea, Netherlands | Main sand comes out water-bearing (Sw 0.80–0.85) with every model; the only "pay" sits in a washout. In salt-saturated brine, Indonesia gives a *lower* Sw than Simandoux, the opposite of Volve. |
| Kennetcook #2 (2007) | Windsor Block, Nova Scotia | The Horton shale is resistive (Rt ≈ 240 Ω·m, gas-charged); sand cutoffs reject it. Shaly-sand models assume conductive shale, so shale gas is out of scope. |

![Simandoux vs Indonesia flip](docs/images/model_flip.png)

Running real-world files also fixed LAS handling for duplicate mnemonics (`GR:1`), empty
curves, depths in feet, bottom-up logging and sandstone-calibrated neutron curves (v0.2.1).
See [`examples/other_basins.ipynb`](examples/other_basins.ipynb).

## Relationship to other packages

* **lasio**: LAS reading/writing. `shaly` depends on it and does not reimplement it.
* **welly**: well and curve objects, plotting, data-quality tests. `shaly` works on plain
  DataFrames, so `welly.Well.df()` output can be passed straight to `interpret()`.
* **petropy**: similar goal, but no longer maintained.

## Data

The demo uses well 15/9-19 SR from the Equinor **Volve** open dataset, released under the
Equinor Open Data Licence. The other wells are public data from NLOG (L5-8; P11-A-02A, De Ruyter) and
Nova Scotia (Kennetcook #2), via the community repositories
[andymcdgeo/Petrophysics-Python-Series](https://github.com/andymcdgeo/Petrophysics-Python-Series) and
[agile-geoscience/welly](https://github.com/agile-geoscience/welly). The ML experiment uses the
[FORCE 2020 lithology dataset](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition)
(NOLD 2.0 licence). Notebooks download their LAS files on first run.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Roadmap

* Bad-hole (caliper / DRHO) flag, so washouts like L5-8's are caught automatically
* Lithology from density-neutron-PEF crossplots
* Kerogen-corrected porosity for organic shales

## License

MIT
