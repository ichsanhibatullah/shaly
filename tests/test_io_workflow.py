import numpy as np
import pandas as pd
import pytest

import petrointerp as pi

LAS_TEXT = """~VERSION INFORMATION
 VERS.   2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0
 WRAP.   NO  : ONE LINE PER DEPTH STEP
~WELL INFORMATION
 STRT.M  1000.0 : START DEPTH
 STOP.M  1004.0 : STOP DEPTH
 STEP.M  1.0    : STEP
 NULL.   -999.25: NULL VALUE
 WELL.   SYNTH-1: WELL
~CURVE INFORMATION
 DEPT.M     : DEPTH
 GR  .GAPI  : GAMMA RAY
 DEN .G/CC  : BULK DENSITY
 NEU .%     : NEUTRON POROSITY
 RDEP.OHMM  : DEEP RESISTIVITY
~A
1000.0  20.0  2.30  22.0  30.0
1001.0  30.0  2.32  24.0  25.0
1002.0 110.0  2.55  38.0   2.0
1003.0 120.0  2.58  40.0   1.8
1004.0  25.0  2.35 -999.25 0.6
"""


@pytest.fixture
def las_path(tmp_path):
    p = tmp_path / "synth.las"
    p.write_text(LAS_TEXT)
    return p


def test_read_las_standardizes(las_path):
    df, las = pi.read_las(las_path)
    assert {"GR", "RHOB", "NPHI", "RT"} <= set(df.columns)
    assert las.well["WELL"].value == "SYNTH-1"
    assert np.isnan(df.loc[1004.0, "NPHI"])


def test_standardize_keeps_existing_and_unknown():
    df = pd.DataFrame(columns=["GR", "SGR", "ild", "FOO"])
    out, mapping = pi.standardize_curves(df)
    assert mapping == {"ild": "RT"}
    assert list(out.columns) == ["GR", "SGR", "RT", "FOO"]


def test_interpret_end_to_end(las_path, tmp_path):
    df, las = pi.read_las(las_path)
    params = pi.Parameters(rw=0.05, gr_clean=20, gr_shale=120, neutron_in_percent=True, rsh=2.0)
    out = pi.interpret(df, params)
    for c in ["VSH", "PHID", "PHIN", "PHIT", "PHIE", "SW_ARCHIE", "SW_SIMANDOUX", "SW_INDONESIA", "SW"]:
        assert c in out
    assert out.loc[1000.0, "VSH"] == pytest.approx(0.0)
    assert bool(out.loc[1000.0, "PAY_FLAG"])
    assert not bool(out.loc[1002.0, "RES_FLAG"])
    assert not bool(out.loc[1004.0, "PAY_FLAG"])  # missing NPHI
    assert out.attrs["params"]["rsh"] == 2.0
    # round-trip to LAS
    path = tmp_path / "out.las"
    pi.write_las(out[["GR", "VSH", "PHIE", "SW"]], path, template=las)
    back, _ = pi.read_las(path, standardize=False)
    np.testing.assert_allclose(back["VSH"], out["VSH"], atol=1e-4)


def test_interpret_picks_parameters(las_path):
    df, _ = pi.read_las(las_path)
    out = pi.interpret(df, pi.Parameters(rw=0.05, neutron_in_percent=True))
    p = out.attrs["params"]
    assert p["gr_clean"] < p["gr_shale"]
    assert p["rsh"] > 0


def test_pick_rsh_needs_shale():
    with pytest.raises(ValueError):
        pi.pick_rsh(pd.Series([1.0, 2.0]), pd.Series([0.1, 0.2]))


def test_plots_smoke(las_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from petrointerp.plotting import log_plot, pickett_plot

    df, _ = pi.read_las(las_path)
    out = pi.interpret(df, pi.Parameters(rw=0.05, gr_clean=20, gr_shale=120, neutron_in_percent=True, rsh=2.0))
    fig, _ = log_plot(out, title="synth")
    fit = pi.pickett_fit(out["RT"], out["PHIE"], m=2.0)
    pickett_plot(out["RT"], out["PHIE"], fit=fit)
    assert fig is not None
