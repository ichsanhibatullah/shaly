"""Physics-based features from shaly's interpretation, for machine learning.

Raw logs (GR, RHOB, NPHI, RT) mix rock, fluid and borehole effects. The
interpretation separates them into quantities with physical meaning: shale
volume, porosity, water saturation and their products. :func:`physics_features`
turns an :func:`shaly.interpret` result into a model-ready feature table, and
:func:`add_physics_features` runs the interpretation and appends the features
to the original frame in one call.

The features are deterministic transforms of the logs, so they add no new
measurement. What they add is structure (ratios, log transforms, model
agreement) that a tree model would otherwise have to learn from data. Check
their value on blind wells, never on random splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .workflow import Parameters, interpret

__all__ = ["FEATURE_DESCRIPTIONS", "add_physics_features", "physics_features"]

FEATURE_DESCRIPTIONS = {
    "VSH": "Shale volume from GR (v/v)",
    "PHIT": "Total porosity, neutron-density (v/v)",
    "PHIE": "Effective porosity (v/v)",
    "SW": "Water saturation of the chosen model (v/v)",
    "SW_SPREAD": "Max minus min Sw across the saturation models (model disagreement)",
    "BVW": "Bulk volume water, PHIE * SW (v/v)",
    "BVH": "Bulk volume hydrocarbon, PHIE * (1 - SW) (v/v)",
    "LOG_RT": "log10 of deep resistivity",
    "LOG_RWA": "log10 of apparent water resistivity PHIT**m * RT / a",
    "RT_RSH": "log10 of RT / Rsh: resistivity relative to the shale",
    "ND_SEP": "Neutron minus density porosity (shale / gas indicator)",
    "RES_FLAG": "1 where the sample passes the reservoir cutoffs",
    "PAY_FLAG": "1 where the sample passes the pay cutoffs",
}


def physics_features(out: pd.DataFrame, rt: str = "RT") -> pd.DataFrame:
    """Feature table from an :func:`shaly.interpret` result.

    Returns a new DataFrame with the columns of :data:`FEATURE_DESCRIPTIONS`
    that can be computed, plus every ``SW_<MODEL>`` column present.
    """
    p = out.attrs.get("params", {})
    a = p.get("a", 1.0)
    m = p.get("m", 2.0)
    rsh = p.get("rsh")
    f = pd.DataFrame(index=out.index)
    for c in ("VSH", "PHIT", "PHIE", "SW"):
        if c in out:
            f[c] = out[c]
    models = p.get("sw_models") or ()
    sw_cols = [f"SW_{mdl.upper()}" for mdl in models if f"SW_{mdl.upper()}" in out]
    for c in sw_cols:
        f[c] = out[c]
    if len(sw_cols) > 1:
        f["SW_SPREAD"] = out[sw_cols].max(axis=1) - out[sw_cols].min(axis=1)
    if "PHIE" in out and "SW" in out:
        f["BVW"] = out["PHIE"] * out["SW"]
        f["BVH"] = out["PHIE"] * (1.0 - out["SW"])
    if rt in out:
        r = out[rt].where(out[rt] > 0)
        f["LOG_RT"] = np.log10(r)
        if "PHIT" in out:
            f["LOG_RWA"] = np.log10(out["PHIT"].where(out["PHIT"] > 0) ** m * r / a)
        if rsh:
            f["RT_RSH"] = np.log10(r / rsh)
    if "PHIN" in out and "PHID" in out:
        f["ND_SEP"] = out["PHIN"] - out["PHID"]
    for c in ("RES_FLAG", "PAY_FLAG"):
        if c in out:
            f[c] = out[c].astype(float)
    return f


def add_physics_features(
    df: pd.DataFrame,
    params: Parameters,
    prefix: str = "SHALY_",
    **curves: str,
) -> pd.DataFrame:
    """Run :func:`shaly.interpret` on ``df`` and append the physics features.

    Columns are added with ``prefix`` so they never overwrite input logs.
    ``curves`` passes curve names to :func:`interpret` (``gr=``, ``rhob=``,
    ``nphi=``, ``rt=``). Run it per well: GR end-points and Rsh are picked
    from the data passed in.
    """
    out = interpret(df, params, **curves)
    feats = physics_features(out, rt=curves.get("rt", "RT"))
    res = df.copy()
    for c in feats.columns:
        res[prefix + c] = feats[c]
    res.attrs["params"] = out.attrs.get("params", {})
    return res
