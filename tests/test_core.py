import numpy as np
import pandas as pd
import pytest

import petrointerp as pi


# ---------------------------------------------------------------- Vsh
def test_igr_endpoints_and_clip():
    gr = np.array([10.0, 20.0, 70.0, 120.0, 200.0])
    igr = pi.gamma_ray_index(gr, 20, 120)
    np.testing.assert_allclose(igr, [0, 0, 0.5, 1, 1])


@pytest.mark.parametrize(
    "fn", [pi.vsh_linear, pi.vsh_larionov_tertiary, pi.vsh_larionov_older, pi.vsh_clavier, pi.vsh_steiber]
)
def test_vsh_methods_bounded_monotonic(fn):
    gr = np.linspace(20, 120, 101)
    v = fn(gr, 20, 120)
    assert v[0] == pytest.approx(0, abs=1e-3)
    assert v[-1] == pytest.approx(1, abs=0.02)
    assert np.all(np.diff(v) >= 0)


def test_nonlinear_vsh_below_linear():
    gr = np.linspace(25, 115, 50)
    lin = pi.vsh_linear(gr, 20, 120)
    for fn in (pi.vsh_larionov_tertiary, pi.vsh_larionov_older, pi.vsh_steiber, pi.vsh_clavier):
        assert np.all(fn(gr, 20, 120) <= lin + 1e-12)


def test_larionov_known_values():
    # IGR = 0.5
    assert pi.vsh_larionov_tertiary(70, 20, 120) == pytest.approx(0.083 * (2**1.85 - 1))
    assert pi.vsh_larionov_older(70, 20, 120) == pytest.approx(0.33 * (2**1.0 - 1))


def test_vsh_series_roundtrip_and_bad_endpoints():
    s = pd.Series([30.0, 60.0, np.nan], index=[1000.0, 1000.5, 1001.0], name="GR")
    v = pi.vsh_gr(s, 20, 120, method="larionov_older")
    assert isinstance(v, pd.Series)
    assert list(v.index) == list(s.index)
    assert np.isnan(v.iloc[2])
    with pytest.raises(ValueError):
        pi.gamma_ray_index(s, 100, 50)
    with pytest.raises(ValueError):
        pi.vsh_gr(s, 20, 120, method="nope")


# ---------------------------------------------------------------- porosity
def test_density_porosity():
    assert pi.phi_density(2.65) == pytest.approx(0.0)
    assert pi.phi_density(1.0) == pytest.approx(1.0)
    assert pi.phi_density(2.32) == pytest.approx(0.2)


def test_nd_combinations():
    assert pi.phi_neutron_density(0.2, 0.3) == pytest.approx(0.25)
    assert pi.phi_neutron_density(0.2, 0.3, method="rms") == pytest.approx(np.sqrt(0.065))
    with pytest.raises(ValueError):
        pi.phi_neutron_density(0.2, 0.3, method="x")


def test_effective_porosity_and_percent():
    assert pi.phi_effective(0.25, 0.2, 0.15) == pytest.approx(0.22)
    assert pi.phi_effective(0.25, 0.2, None) == pytest.approx(0.20)
    assert pi.percent_to_fraction(25.0) == pytest.approx(0.25)


def test_sonic_wyllie():
    assert pi.phi_sonic_wyllie(55.5) == pytest.approx(0.0)
    assert pi.phi_sonic_wyllie(189.0) == pytest.approx(1.0)


# ---------------------------------------------------------------- saturation
def test_archie_known_value():
    # a=1, m=n=2, Rw=0.05, phi=0.2, Rt=20 -> Sw = sqrt(0.05/(0.04*20)) = 0.25
    assert pi.sw_archie(20, 0.2, 0.05) == pytest.approx(0.25)


def test_archie_water_zone_is_one():
    rw, phi = 0.08, 0.25
    rt = rw / phi**2  # Ro
    assert pi.sw_archie(rt, phi, rw) == pytest.approx(1.0)


@pytest.mark.parametrize("n", [2.0, 1.8, 2.3])
def test_shaly_models_reduce_to_archie_when_clean(n):
    rt = np.array([2.0, 10.0, 50.0])
    phi = np.array([0.15, 0.22, 0.28])
    arch = pi.sw_archie(rt, phi, 0.05, a=0.81, m=2.0, n=n)
    sim = pi.sw_simandoux(rt, phi, 0.0, 0.05, 2.0, a=0.81, m=2.0, n=n)
    ind = pi.sw_indonesia(rt, phi, 0.0, 0.05, 2.0, a=0.81, m=2.0, n=n)
    np.testing.assert_allclose(sim, arch, rtol=1e-6)
    np.testing.assert_allclose(ind, arch, rtol=1e-10)


@pytest.mark.parametrize("n", [2.0, 1.7, 2.5])
@pytest.mark.parametrize("modified", [False, True])
def test_simandoux_satisfies_equation(n, modified):
    rng = np.random.default_rng(0)
    phi = rng.uniform(0.08, 0.3, 200)
    vsh = rng.uniform(0.0, 0.5, 200)
    rt = rng.uniform(3, 60, 200)
    rw, rsh, a, m = 0.06, 2.5, 1.0, 2.0
    sw = pi.sw_simandoux(rt, phi, vsh, rw, rsh, a=a, m=m, n=n, modified=modified)
    k = (1 - vsh) if modified else 1.0
    interior = (sw > 0) & (sw < 1)
    lhs = phi**m * sw**n / (a * rw * k) + vsh * sw / rsh
    np.testing.assert_allclose(lhs[interior], (1 / rt)[interior], rtol=1e-7)


def test_indonesia_satisfies_equation():
    phi, vsh, rt, rw, rsh = 0.18, 0.3, 15.0, 0.1, 3.0
    sw = pi.sw_indonesia(rt, phi, vsh, rw, rsh)
    lhs = (vsh ** (1 - vsh / 2) / np.sqrt(rsh) + phi / np.sqrt(rw)) * sw
    assert lhs == pytest.approx(1 / np.sqrt(rt))


def test_shale_correction_lowers_sw():
    # Shale conductivity explains part of the conductivity, so Sw drops vs Archie.
    rt, phi, vsh, rw, rsh = 8.0, 0.2, 0.3, 0.05, 2.0
    arch = pi.sw_archie(rt, phi, rw)
    assert pi.sw_simandoux(rt, phi, vsh, rw, rsh) < arch
    assert pi.sw_indonesia(rt, phi, vsh, rw, rsh) < arch


def test_sw_is_clipped_and_nan_propagates():
    sw = pi.sw_archie(np.array([0.01, np.nan]), np.array([0.2, 0.2]), 0.1)
    assert sw[0] == 1.0
    assert np.isnan(sw[1])


def test_sw_model_dispatch_and_errors():
    kw = {"rt": 10.0, "phi": 0.2, "vsh": 0.2, "rw": 0.05, "rsh": 2.0}
    assert pi.sw_model("archie", **kw) == pytest.approx(pi.sw_archie(10.0, 0.2, 0.05))
    assert pi.sw_model("modified_simandoux", **kw) == pytest.approx(
        pi.sw_simandoux(10.0, 0.2, 0.2, 0.05, 2.0, modified=True)
    )
    with pytest.raises(ValueError):
        pi.sw_model("waxman", **kw)
    with pytest.raises(ValueError):
        pi.sw_archie(10.0, 0.2, rw=-1)


# ---------------------------------------------------------------- resistivity
def test_pickett_recovers_parameters():
    phi = np.linspace(0.1, 0.3, 30)
    a_rw, m = 0.045, 2.1
    rt = a_rw / phi**m
    fit = pi.pickett_fit(rt, phi)
    assert fit.m == pytest.approx(m)
    assert fit.a_rw == pytest.approx(a_rw)
    fixed = pi.pickett_fit(rt, phi, m=2.1, a=0.9)
    assert fixed.rw == pytest.approx(a_rw / 0.9)
    np.testing.assert_allclose(fit.rt_at(phi), rt)


def test_rwa_and_rw_from_rwa():
    phi = np.array([0.2, 0.2, 0.2, 0.2])
    rt = np.array([1.25, 5.0, 10.0, 20.0])  # first sample is wet with Rw=0.05
    np.testing.assert_allclose(pi.rwa(rt, phi), phi**2 * rt)
    assert pi.rw_from_rwa(rt, phi, percentile=0) == pytest.approx(0.05)


def test_arps():
    assert pi.rw_temperature_correction(0.1, 25, 25) == pytest.approx(0.1)
    assert pi.rw_temperature_correction(0.1, 24, 100) == pytest.approx(0.1 * 45.5 / 121.5)
    assert pi.rw_temperature_correction(0.1, 75, 200, unit="F") == pytest.approx(0.1 * 81.77 / 206.77)


# ---------------------------------------------------------------- net pay
def _interval():
    z = np.arange(1000.0, 1010.0, 1.0)
    return pd.DataFrame(
        {
            "VSH": [0.1, 0.1, 0.5, 0.2, 0.1, 0.1, 0.6, 0.1, 0.1, 0.1],
            "PHIE": [0.2, 0.2, 0.2, 0.05, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
            "SW": [0.3, 0.3, 0.3, 0.3, 0.8, 0.3, 0.3, 0.3, 0.3, 0.3],
        },
        index=z,
    )


def test_cutoffs_and_summary():
    df = pi.apply_cutoffs(_interval(), pi.Cutoffs(vsh_max=0.4, phi_min=0.08, sw_max=0.6))
    assert df["RES_FLAG"].sum() == 7
    assert df["PAY_FLAG"].sum() == 6
    s = pi.summarize(df)
    assert s["gross"] == pytest.approx(10.0)
    assert s["net_res"] == pytest.approx(7.0)
    assert s["net_pay"] == pytest.approx(6.0)
    assert s["ntg_pay"] == pytest.approx(0.6)
    assert s["phie_pay"] == pytest.approx(0.2)
    assert s["sw_pay"] == pytest.approx(0.3)
    assert s["hc_column"] == pytest.approx(6 * 0.2 * 0.7)


def test_summarize_zones():
    df = pi.apply_cutoffs(_interval())
    t = pi.summarize_zones(df, {"upper": (1000, 1004), "lower": (1005, 1009), "none": (2000, 2100)})
    assert list(t.index) == ["upper", "lower"]
    assert t.loc["lower", "net_pay"] == pytest.approx(4.0)
