import numpy as np
import pandas as pd
import pytest

import shaly as sh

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
    df, las = sh.read_las(las_path)
    assert {"GR", "RHOB", "NPHI", "RT"} <= set(df.columns)
    assert las.well["WELL"].value == "SYNTH-1"
    assert np.isnan(df.loc[1004.0, "NPHI"])


def test_standardize_keeps_existing_and_unknown():
    df = pd.DataFrame(columns=["GR", "SGR", "ild", "FOO"])
    out, mapping = sh.standardize_curves(df)
    assert mapping == {"ild": "RT"}
    assert list(out.columns) == ["GR", "SGR", "RT", "FOO"]


def test_interpret_end_to_end(las_path, tmp_path):
    df, las = sh.read_las(las_path)
    params = sh.Parameters(rw=0.05, gr_clean=20, gr_shale=120, neutron_in_percent=True, rsh=2.0)
    out = sh.interpret(df, params)
    for c in ["VSH", "PHID", "PHIN", "PHIT", "PHIE", "SW_ARCHIE", "SW_SIMANDOUX", "SW_INDONESIA", "SW"]:
        assert c in out
    assert out.loc[1000.0, "VSH"] == pytest.approx(0.0)
    assert bool(out.loc[1000.0, "PAY_FLAG"])
    assert not bool(out.loc[1002.0, "RES_FLAG"])
    assert not bool(out.loc[1004.0, "PAY_FLAG"])  # missing NPHI
    assert out.attrs["params"]["rsh"] == 2.0
    # round-trip to LAS
    path = tmp_path / "out.las"
    sh.write_las(out[["GR", "VSH", "PHIE", "SW"]], path, template=las)
    back, _ = sh.read_las(path, standardize=False)
    np.testing.assert_allclose(back["VSH"], out["VSH"], atol=1e-4)


def test_interpret_picks_parameters(las_path):
    df, _ = sh.read_las(las_path)
    out = sh.interpret(df, sh.Parameters(rw=0.05, neutron_in_percent=True))
    p = out.attrs["params"]
    assert p["gr_clean"] < p["gr_shale"]
    assert p["rsh"] > 0


def test_pick_rsh_needs_shale():
    with pytest.raises(ValueError):
        sh.pick_rsh(pd.Series([1.0, 2.0]), pd.Series([0.1, 0.2]))


def test_plots_smoke(las_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from shaly.plotting import log_plot, pickett_plot

    df, _ = sh.read_las(las_path)
    out = sh.interpret(df, sh.Parameters(rw=0.05, gr_clean=20, gr_shale=120, neutron_in_percent=True, rsh=2.0))
    fig, _ = log_plot(out, title="synth")
    fit = sh.pickett_fit(out["RT"], out["PHIE"], m=2.0)
    pickett_plot(out["RT"], out["PHIE"], fit=fit)
    assert fig is not None


def test_standardize_handles_lasio_duplicate_suffixes():
    df = pd.DataFrame(columns=["GR:2", "GR:1", "TNPH:1", "RHOZ", "RLA5:1", "RT_HRLT:1"])
    out, mapping = sh.standardize_curves(df)
    assert mapping["GR:1"] == "GR"
    assert mapping["TNPH:1"] == "NPHI"
    assert mapping["RHOZ"] == "RHOB"
    assert mapping["RT_HRLT:1"] == "RT"
    assert "GR:2" in out.columns


def test_standardize_sandstone_neutron():
    _, mapping = sh.standardize_curves(pd.DataFrame(columns=["NPHI_LIM", "NPHI_SAN", "RLA5"]))
    assert mapping == {"NPHI_SAN": "NPHI", "RLA5": "RT"}


def test_read_las_feet_to_metres_and_sorted(tmp_path):
    text = LAS_TEXT.replace("STRT.M  1000.0", "STRT.F  1004.0").replace("STOP.M  1004.0", "STOP.F  1000.0")
    text = text.replace("STEP.M  1.0", "STEP.F  -1.0").replace("DEPT.M", "DEPT.F")
    body, data = text.split("~A\n")
    rows = data.strip().splitlines()[::-1]
    p = tmp_path / "ft.las"
    p.write_text(body + "~A\n" + "\n".join(rows) + "\n")
    df, _ = sh.read_las(p, depth_unit="m")
    assert df.index.is_monotonic_increasing
    assert df.index[0] == pytest.approx(1000.0 * 0.3048)
    with pytest.raises(ValueError):
        sh.read_las(p, depth_unit="km")


def test_standardize_skips_empty_columns():
    df = pd.DataFrame({"RT:1": [np.nan, np.nan], "RT_HRLT:1": [1.0, 2.0], "GR": [50.0, 60.0]})
    _, mapping = sh.standardize_curves(df)
    assert mapping == {"RT_HRLT:1": "RT"}
