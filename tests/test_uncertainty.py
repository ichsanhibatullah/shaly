import numpy as np
import pandas as pd
import pytest
from scipy import stats

import shaly as sh
from shaly import uncertainty as unc


# ---------------------------------------------------------------- synthetic zone
@pytest.fixture
def zone():
    """10 m synthetic zone: clean oil sand on top, shaly sand, water sand at the base."""
    z = np.arange(2000.0, 2010.0, 0.5)
    k = z.size
    gr = np.r_[np.full(8, 25.0), np.full(6, 60.0), np.full(6, 30.0)]
    rhob = np.full(k, 2.32)  # PHID = 0.2
    nphi = np.full(k, 0.20)
    rt = np.r_[np.full(8, 40.0), np.full(6, 15.0), np.full(6, 1.5)]
    return pd.DataFrame({"GR": gr, "RHOB": rhob, "NPHI": nphi, "RT": rt}, index=z)


@pytest.fixture
def base():
    return sh.Parameters(
        rw=0.06, gr_clean=20, gr_shale=120, rsh=2.0, cutoff_model="indonesia",
        cutoffs=sh.Cutoffs(vsh_max=0.5, phi_min=0.08, sw_max=0.5),
    )


# ---------------------------------------------------------------- distributions
@pytest.mark.parametrize(
    "dist, lo, hi",
    [
        (sh.Uniform(1.8, 2.2), 1.8, 2.2),
        (sh.Triangular(1.7, 2.0, 2.4), 1.7, 2.4),
        (sh.Normal(2.0, 0.1, low=1.85, high=2.1), 1.85, 2.1),
    ],
)
def test_bounded_distributions_stay_in_range(dist, lo, hi):
    x = dist.sample(5000, rng=1)
    assert x.min() >= lo - 1e-12 and x.max() <= hi + 1e-12


def test_distribution_moments():
    rng = 7
    assert sh.Uniform(0, 1).sample(20000, rng).mean() == pytest.approx(0.5, abs=0.01)
    assert sh.Triangular(0, 0, 3).sample(20000, rng).mean() == pytest.approx(1.0, abs=0.03)
    assert sh.Normal(5, 2).sample(20000, rng).std() == pytest.approx(2.0, rel=0.03)
    assert sh.Fixed(3.3).sample(4).tolist() == [3.3] * 4


def test_lognormal_percentiles():
    d = sh.LogNormal(median=0.05, high_low_ratio=4.0)
    p10, p50, p90 = d.ppf(np.array([0.1, 0.5, 0.9]))
    assert p50 == pytest.approx(0.05)
    assert p90 / p10 == pytest.approx(4.0)
    assert d.p50 == pytest.approx(0.05)


@pytest.mark.parametrize(
    "bad",
    [lambda: sh.Uniform(2, 1), lambda: sh.Triangular(1, 3, 2), lambda: sh.Normal(0, 0),
     lambda: sh.LogNormal(-1, 2), lambda: sh.LogNormal(1, 0.5)],
)
def test_invalid_distributions(bad):
    with pytest.raises(ValueError):
        bad()


# ---------------------------------------------------------------- sampling
def test_sampling_is_reproducible_and_keeps_marginals():
    d = {"m": sh.Uniform(1.8, 2.2), "n": sh.Triangular(1.8, 2.0, 2.4)}
    a = sh.sample_parameters(d, 2000, {("m", "n"): 0.7}, seed=3)
    b = sh.sample_parameters(d, 2000, {("m", "n"): 0.7}, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert a["m"].between(1.8, 2.2).all()
    assert a["n"].between(1.8, 2.4).all()


@pytest.mark.parametrize("rho", [-0.6, 0.0, 0.8])
def test_rank_correlation_is_imposed(rho):
    d = {"m": sh.Uniform(1.8, 2.2), "n": sh.Normal(2.0, 0.1), "rw": sh.LogNormal(0.05, 3)}
    s = sh.sample_parameters(d, 6000, {("m", "n"): rho}, seed=11)
    assert stats.spearmanr(s["m"], s["n"]).statistic == pytest.approx(rho, abs=0.04)
    assert stats.spearmanr(s["m"], s["rw"]).statistic == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize(
    "corr",
    [{("m", "x"): 0.5}, {("m", "m"): 0.5}, {("m", "n"): 1.0}],
)
def test_bad_correlations(corr):
    d = {"m": sh.Uniform(1.8, 2.2), "n": sh.Uniform(1.8, 2.2)}
    with pytest.raises(ValueError):
        sh.sample_parameters(d, 10, corr)


def test_non_positive_definite_correlation():
    d = {k: sh.Uniform(0, 1) for k in "abc"}
    corr = {("a", "b"): 0.9, ("b", "c"): 0.9, ("a", "c"): -0.9}
    with pytest.raises(ValueError, match="positive definite"):
        sh.sample_parameters(d, 10, corr)


# ---------------------------------------------------------------- Monte Carlo
def test_fixed_distributions_reproduce_deterministic_result(zone, base):
    det = sh.summarize(sh.interpret(zone, base))
    res = sh.run_monte_carlo(zone, base, {"rw": sh.Fixed(0.06), "m": sh.Fixed(2.0)}, n=5, seed=0)
    assert np.allclose(res.outputs["net_pay"], det["net_pay"])
    assert np.allclose(res.outputs["hc_column"], det["hc_column"])


def test_monte_carlo_percentile_convention(zone, base):
    dists = {"rw": sh.LogNormal(0.06, 2.5), "m": sh.Uniform(1.8, 2.2), "n": sh.Uniform(1.8, 2.3),
             "sw_max": sh.Triangular(0.4, 0.5, 0.6)}
    res = sh.run_monte_carlo(zone, base, dists, n=300, correlations={("m", "n"): 0.5}, seed=1)
    pct = res.percentiles()
    assert (pct["P90"] <= pct["P50"]).all() and (pct["P50"] <= pct["P10"]).all()
    assert pct.loc["hc_column", "P10"] > pct.loc["hc_column", "P90"]
    assert len(res.samples) == 300 and {"rw", "m", "net_pay"} <= set(res.samples.columns)


def test_higher_rw_means_less_hydrocarbon(zone, base):
    res = sh.run_monte_carlo(zone, base, {"rw": sh.Uniform(0.03, 0.12)}, n=200, seed=2)
    assert res.rank_correlation("hc_column")["rw"] < -0.9


def test_cutoff_parameters_are_applied(zone, base):
    res = sh.run_monte_carlo(zone, base, {"vsh_max": sh.Uniform(0.05, 0.6)}, n=200, seed=4)
    assert res.rank_correlation("net_res")["vsh_max"] > 0.5


def test_unknown_parameter_and_missing_base(zone, base):
    with pytest.raises(ValueError):
        sh.run_monte_carlo(zone, base, {"foo": sh.Uniform(0, 1)}, n=2)
    with pytest.raises(ValueError):
        sh.run_monte_carlo(zone, sh.Parameters(rw=0.05), {"m": sh.Uniform(1.8, 2.2)}, n=2)


def test_tornado(zone, base):
    dists = {"rw": sh.Uniform(0.03, 0.12), "m": sh.Uniform(1.9, 2.1), "a": sh.Fixed(1.0)}
    t = sh.tornado(zone, base, dists, output="hc_column")
    assert t["parameter"].iloc[0] == "rw"  # widest range dominates
    assert t["swing"].is_monotonic_decreasing
    row = t.set_index("parameter").loc["rw"]
    assert row["output_at_high"] < row["base"] < row["output_at_low"]
    assert t.set_index("parameter").loc["a", "swing"] == pytest.approx(0.0)


def test_uncertainty_plots(zone, base):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from shaly.plotting import mc_plot, tornado_plot

    dists = {"rw": sh.Uniform(0.03, 0.12), "m": sh.Uniform(1.9, 2.1)}
    res = sh.run_monte_carlo(zone, base, dists, n=50, seed=0)
    assert mc_plot(res, "net_pay") is not None
    assert tornado_plot(sh.tornado(zone, base, dists)) is not None


def test_module_namespace():
    assert unc.CUTOFF_FIELDS == ("vsh_max", "phi_min", "sw_max")
