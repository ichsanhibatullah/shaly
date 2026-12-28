"""Tests for v0.3: cation-exchange models, shaly-sand Rw, interactive Pickett, ML features."""

import numpy as np
import pandas as pd
import pytest

import shaly as sh


def _synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    depth = 2000 + np.arange(n) * 0.5
    gr = np.where(np.arange(n) % 40 < 25, rng.uniform(20, 40, n), rng.uniform(100, 130, n))
    rhob = np.where(gr < 60, rng.uniform(2.20, 2.30, n), rng.uniform(2.45, 2.55, n))
    nphi = np.where(gr < 60, rng.uniform(0.20, 0.26, n), rng.uniform(0.30, 0.36, n))
    rt = np.where(gr < 60, rng.uniform(15, 30, n), rng.uniform(0.6, 0.9, n))
    return pd.DataFrame({"GR": gr, "RHOB": rhob, "NPHI": nphi, "RT": rt}, index=depth)


# --- Waxman-Smits -----------------------------------------------------------


def test_b_juhasz_room_temperature():
    # About 4 (S/m)/(meq/cc) at 25 degC for saline water, rising with temperature
    assert 3.5 < sh.b_juhasz(0.05, 25) < 4.5
    assert sh.b_juhasz(0.05, 80) > sh.b_juhasz(0.05, 25)


def test_waxman_smits_reduces_to_archie_with_zero_qv():
    rt = np.array([5.0, 10.0, 50.0])
    assert np.allclose(sh.sw_waxman_smits(rt, 0.2, 0.05, 0.0, b=4.0), sh.sw_archie(rt, 0.2, 0.05))


def test_waxman_smits_round_trip():
    phit, rw, qv, b, swt = 0.22, 0.08, 0.4, 4.0, 0.45
    rt = 1.0 / (phit**2 * swt**2 * (1 / rw + b * qv / swt))
    assert sh.sw_waxman_smits(rt, phit, rw, qv, b=b) == pytest.approx(swt, abs=1e-8)
    # clay conduction lowers Sw against Archie on the same porosity
    assert sh.sw_waxman_smits(rt, phit, rw, qv, b=b) < sh.sw_archie(rt, phit, rw)


def test_waxman_smits_needs_b_or_temperature():
    with pytest.raises(ValueError):
        sh.sw_waxman_smits(10.0, 0.2, 0.05, 0.3)


def test_qv_from_cec():
    # CEC 5 meq/100 g, phit 0.2, grain 2.65 -> 5 * 0.8 * 2.65 / 20 = 0.53
    assert sh.qv_from_cec(5.0, 0.2) == pytest.approx(0.53)


def test_qv_from_shale_scales_with_vsh_and_warns_when_negative():
    q = sh.qv_from_shale(np.array([0.0, 0.5, 1.0]), 0.2, rsh=1.0, phit_shale=0.2, rw=0.5, b=4.0)
    assert q[0] == 0 and 0 < q[1] < q[2]
    with pytest.warns(UserWarning):
        assert sh.qv_from_shale(0.5, 0.2, rsh=50.0, phit_shale=0.2, rw=0.02, b=4.0) == 0


# --- dual water -------------------------------------------------------------


def test_dual_water_reduces_to_archie_without_bound_water():
    rt = np.array([5.0, 10.0, 50.0])
    assert np.allclose(sh.sw_dual_water(rt, 0.2, 0.05, 0.2, 0.0), sh.sw_archie(rt, 0.2, 0.05))


def test_dual_water_pure_wet_shale_is_fully_wet():
    rsh, phit_sh = 2.0, 0.15
    rwb = sh.rwb_from_shale(rsh, phit_sh)
    assert sh.sw_dual_water(rsh, phit_sh, 0.05, rwb, 1.0) == pytest.approx(1.0)


def test_dual_water_round_trip_and_effective():
    phit, rw, rwb, swb, swt = 0.25, 0.05, 0.2, 0.2, 0.5
    ct = phit**2 * swt**2 * (1 / rw + swb / swt * (1 / rwb - 1 / rw))
    assert sh.sw_dual_water(1 / ct, phit, rw, rwb, swb) == pytest.approx(swt, abs=1e-8)
    swe = sh.sw_dual_water(1 / ct, phit, rw, rwb, swb, effective=True)
    assert swe == pytest.approx((swt - swb) / (1 - swb), abs=1e-8)


def test_swb_from_vsh_clipped():
    swb = sh.swb_from_vsh(np.array([0.0, 0.5, 1.0]), 0.1, 0.3)
    assert np.allclose(swb, [0.0, 1.0, 1.0])


# --- shaly-sand-aware Rw ----------------------------------------------------


def test_rw_shaly_inverts_each_model_at_sw_1():
    phi, vsh, rw, rsh = np.array([0.15, 0.2, 0.25]), np.array([0.3, 0.2, 0.1]), 0.04, 2.0
    rt_sim = 1 / (phi**2 / rw + vsh / rsh)
    assert np.allclose(sh.rw_shaly(rt_sim, phi, vsh, rsh, model="simandoux"), rw)
    rt_ind = 1 / (vsh ** (1 - vsh / 2) / np.sqrt(rsh) + phi / np.sqrt(rw)) ** 2
    assert np.allclose(sh.rw_shaly(rt_ind, phi, vsh, rsh, model="indonesia"), rw)
    qv, b = np.array([0.2, 0.1, 0.05]), 4.0
    rt_ws = 1 / (phi**2 * (1 / rw + b * qv))
    assert np.allclose(sh.rw_shaly(rt_ws, phi, model="waxman_smits", qv=qv, b=b), rw)
    assert np.allclose(sh.rw_shaly(rt_sim, phi, model="archie"), sh.rwa(rt_sim, phi))


def test_archie_rwa_understates_rw_in_shaly_water_sand():
    phi, vsh, rw, rsh = np.full(50, 0.2), np.linspace(0.1, 0.4, 50), 0.04, 2.0
    rt = 1 / (phi**2 / rw + vsh / rsh)
    est = sh.estimate_rw(rt, phi, vsh, rsh)
    assert est["simandoux"] == pytest.approx(rw)
    assert est["archie"] < 0.95 * rw
    assert set(est.to_frame().index) == {"archie", "simandoux", "indonesia"}


def test_rt_shale_corrected():
    assert sh.rt_shale_corrected(10.0, 0.0, 2.0) == pytest.approx(10.0)
    assert sh.rt_shale_corrected(1 / (1 / 20 + 0.2 / 2), 0.2, 2.0) == pytest.approx(20.0)
    assert np.isnan(sh.rt_shale_corrected(1.0, 1.0, 1.0))


def test_rw_shaly_errors():
    with pytest.raises(ValueError):
        sh.rw_shaly(10.0, 0.2, model="simandoux")
    with pytest.raises(ValueError):
        sh.rw_shaly(10.0, 0.2, model="nope")


# --- workflow and features --------------------------------------------------


def test_interpret_with_cation_exchange_models():
    df = _synthetic()
    p = sh.Parameters(
        rw=0.05, temp_c=70, sw_models=("archie", "simandoux", "indonesia", "waxman_smits", "dual_water")
    )
    out = sh.interpret(df, p)
    for c in ("SW_WAXMAN_SMITS", "SWT_WAXMAN_SMITS", "SW_DUAL_WATER", "SWT_DUAL_WATER", "SWB", "QV"):
        assert c in out
    assert out.attrs["params"]["phit_shale_total"] > 0
    assert out.attrs["params"]["b"] > 0
    sand = out["VSH"] < 0.2
    assert out.loc[sand, "SW_DUAL_WATER"].median() < 0.6
    assert out.loc[out["VSH"] > 0.9, "SWT_DUAL_WATER"].median() > 0.8


def test_interpret_waxman_smits_needs_temperature():
    with pytest.raises(ValueError):
        sh.interpret(_synthetic(), sh.Parameters(rw=0.05, sw_models=("waxman_smits",)))


def test_physics_features_and_prefix():
    df = _synthetic()
    p = sh.Parameters(rw=0.05)
    feats = sh.physics_features(sh.interpret(df, p))
    for c in ("VSH", "PHIE", "SW", "BVW", "BVH", "LOG_RT", "LOG_RWA", "RT_RSH", "ND_SEP", "SW_SPREAD"):
        assert c in feats
    assert np.allclose(feats["BVW"] + feats["BVH"], feats["PHIE"])
    res = sh.add_physics_features(df, p)
    assert {"GR", "SHALY_VSH", "SHALY_SW"} <= set(res.columns)
    assert len(res) == len(df)


def test_pickett_interactive():
    pytest.importorskip("plotly")
    from shaly.plotting import pickett_interactive

    df = _synthetic()
    out = sh.interpret(df, sh.Parameters(rw=0.05))
    fig = pickett_interactive(out["RT"], out["PHIE"], rw=0.05, vsh=out["VSH"], rsh=out.attrs["params"]["rsh"])
    assert len(fig.layout.sliders[0].steps) >= 41
    assert len(fig.data) == 2 + 4
    assert fig.layout.updatemenus
