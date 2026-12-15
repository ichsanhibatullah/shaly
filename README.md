# petrointerp

**Deterministic well-log interpretation for Python, built on top of [lasio](https://github.com/kinverarity1/lasio).**

lasio reads your LAS files. `petrointerp` turns the curves into a petrophysical
interpretation: shale volume, porosity, water saturation with the three classic
models (Archie, Simandoux and the Indonesia equation), cutoffs and net pay.
Every equation is a plain, vectorised function you can test and read, and one
call runs the whole chain.

![Volve 15/9-19 SR interpretation](docs/images/volve_logplot.png)

## Install

```bash
pip install petrointerp            # core: numpy, pandas, lasio
pip install "petrointerp[plot]"    # + matplotlib plots
```

## Quick start

```python
import petrointerp as pi

df, las = pi.read_las("15-9-19_SR_COMP.LAS")       # DEN->RHOB, NEU->NPHI, RDEP->RT ...

params = pi.Parameters(
    rw=0.0185, a=1, m=2, n=2,
    gr_clean=15, gr_shale=80, vsh_method="larionov_older",
    neutron_in_percent=True,
    sw_models=("archie", "simandoux", "indonesia"),
    cutoff_model="indonesia",
    cutoffs=pi.Cutoffs(vsh_max=0.4, phi_min=0.10, sw_max=0.5),
)
out = pi.interpret(df.loc[4250:4500], params)       # adds VSH, PHIT, PHIE, SW_*, PAY_FLAG
print(pi.summarize(out.loc[4300:4345]))             # gross, net pay, N/G, PHIE, Sw, HC column
```

Or use the functions directly:

```python
vsh = pi.vsh_larionov_tertiary(df["GR"], 20, 120)
phie = pi.phi_effective(pi.phi_neutron_density(pi.phi_density(df["RHOB"]), df["NPHI"] / 100), vsh, None)
sw = pi.sw_indonesia(df["RT"], phie, vsh, rw=0.05, rsh=2.0)
fit = pi.pickett_fit(water["RT"], water["PHIT"], m=2.0)   # Rw from the Sw = 1 line
```

## What's included

| Step | Functions |
|---|---|
| LAS I/O (via lasio) | `read_las`, `write_las`, `standardize_curves` |
| Shale volume | `gamma_ray_index`, `vsh_linear`, `vsh_larionov_tertiary`, `vsh_larionov_older`, `vsh_clavier`, `vsh_steiber` |
| Porosity | `phi_density`, `phi_sonic_wyllie`, `phi_neutron_density` (average / RMS), `phi_effective` |
| Formation water | `rwa`, `rw_from_rwa`, `pickett_fit`, `rw_temperature_correction` (Arps) |
| Water saturation | `sw_archie`, `sw_simandoux` (classic / modified, any *n*), `sw_indonesia` |
| Net pay | `Cutoffs`, `apply_cutoffs`, `summarize`, `summarize_zones` |
| Workflow & plots | `interpret`, `Parameters`, `plotting.log_plot`, `plotting.pickett_plot` |

All functions accept scalars, NumPy arrays or pandas Series, keep the Series
index, propagate NaN, and clip results to physical ranges.

## Saturation equations

| Model | Equation |
|---|---|
| Archie (1942) | $S_w = \left(\dfrac{a R_w}{\phi^m R_t}\right)^{1/n}$ |
| Simandoux (1963) | $\dfrac{1}{R_t} = \dfrac{\phi^m S_w^n}{a R_w} + \dfrac{V_{sh} S_w}{R_{sh}}$ (modified: divide the first term by $1-V_{sh}$) |
| Indonesia (Poupon & Leveaux, 1971) | $\dfrac{1}{\sqrt{R_t}} = \left[\dfrac{V_{sh}^{\,1 - V_{sh}/2}}{\sqrt{R_{sh}}} + \dfrac{\phi^{m/2}}{\sqrt{a R_w}}\right] S_w^{n/2}$ |

Both shaly-sand models reduce exactly to Archie when $V_{sh}=0$; the test suite checks this,
and checks that every returned Sw satisfies its own equation.

## Why the Indonesia equation?

Poupon and Leveaux built it for Indonesian reservoirs: fresh formation water and
high shale content, where Simandoux was developed for saline water. The demo
compares both on the same Volve inputs:

![Sw vs Vsh for each model](docs/images/synthetic_sw_vs_vsh.png)

See [`examples/volve_demo.ipynb`](examples/volve_demo.ipynb) for the full workflow:
Pickett-plot Rw, interpretation, model-gap analysis and net pay by model.

## Relationship to other packages

* **lasio**: LAS reading/writing. `petrointerp` depends on it and does not reimplement it.
* **welly**: well and curve objects, plotting, data-quality tests. `petrointerp` works on plain
  DataFrames, so `welly.Well.df()` output can be passed straight to `interpret()`.
* **petropy**: similar goal, but no longer maintained.

## Data

The demo uses well 15/9-19 SR from the Equinor **Volve** open dataset, released under the
Equinor Open Data Licence. The notebook downloads the LAS file on first run.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Roadmap (v0.2)

* Shaly-sand-aware Rw estimation and an interactive Pickett plot
* Waxman-Smits / dual-water
* Lithology from density-neutron-PEF crossplots
* Monte Carlo uncertainty on Sw and net pay

## License

MIT
