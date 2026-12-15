"""One-call deterministic interpretation of a log DataFrame."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from . import porosity, saturation, vshale
from .netpay import Cutoffs, apply_cutoffs

__all__ = ["Parameters", "interpret", "pick_gr_endpoints", "pick_rsh"]


@dataclass
class Parameters:
    """Interpretation parameters.

    ``gr_clean``/``gr_shale``/``rsh`` left as ``None`` are picked from the
    data (see :func:`pick_gr_endpoints` and :func:`pick_rsh`).
    """

    rw: float
    a: float = 1.0
    m: float = 2.0
    n: float = 2.0
    gr_clean: float | None = None
    gr_shale: float | None = None
    vsh_method: str = "linear"
    rho_matrix: float = 2.65
    rho_fluid: float = 1.0
    neutron_in_percent: bool = False
    nd_method: str = "average"
    phit_shale: float | None = 0.0
    rsh: float | None = None
    sw_models: tuple[str, ...] = ("archie", "simandoux", "indonesia")
    cutoff_model: str = "indonesia"
    cutoffs: Cutoffs = field(default_factory=Cutoffs)

    def to_dict(self) -> dict:
        return asdict(self)


def pick_gr_endpoints(gr: pd.Series, low: float = 5.0, high: float = 95.0) -> tuple[float, float]:
    """GR clean and shale lines as low/high percentiles of the GR log."""
    g = gr.dropna().to_numpy(float)
    return float(np.percentile(g, low)), float(np.percentile(g, high))


def pick_rsh(rt: pd.Series, vsh: pd.Series, vsh_min: float = 0.8) -> float:
    """Shale resistivity as the median Rt where ``Vsh >= vsh_min``."""
    sel = rt[(vsh >= vsh_min) & rt.notna()]
    if sel.empty:
        raise ValueError(f"no samples with Vsh >= {vsh_min}; pass rsh explicitly")
    return float(sel.median())


def interpret(
    df: pd.DataFrame,
    params: Parameters,
    gr: str = "GR",
    rhob: str = "RHOB",
    nphi: str = "NPHI",
    rt: str = "RT",
) -> pd.DataFrame:
    """Run Vsh -> porosity -> Sw -> cutoffs on ``df`` and return a new frame.

    Added columns: ``VSH``, ``PHID``, ``PHIN``, ``PHIT``, ``PHIE``,
    ``SW_<MODEL>`` for each model in ``params.sw_models``, ``SW`` (the model
    named by ``params.cutoff_model``), ``RES_FLAG`` and ``PAY_FLAG``. Picked
    parameters are stored in ``out.attrs['params']``.
    """
    out = df.copy()
    p = replace(params)

    if p.gr_clean is None or p.gr_shale is None:
        lo, hi = pick_gr_endpoints(out[gr])
        p.gr_clean = lo if p.gr_clean is None else p.gr_clean
        p.gr_shale = hi if p.gr_shale is None else p.gr_shale
    out["VSH"] = vshale.vsh_gr(out[gr], p.gr_clean, p.gr_shale, method=p.vsh_method)

    out["PHID"] = porosity.phi_density(out[rhob], p.rho_matrix, p.rho_fluid)
    phin = porosity.percent_to_fraction(out[nphi]) if p.neutron_in_percent else out[nphi]
    out["PHIN"] = phin.clip(0.0, 1.0)
    out["PHIT"] = porosity.phi_neutron_density(out["PHID"], out["PHIN"], method=p.nd_method)
    out["PHIE"] = porosity.phi_effective(out["PHIT"], out["VSH"], p.phit_shale)

    if p.rsh is None and any(mdl != "archie" for mdl in p.sw_models):
        p.rsh = pick_rsh(out[rt], out["VSH"])

    common = {"rt": out[rt], "phi": out["PHIE"], "rw": p.rw, "a": p.a, "m": p.m, "n": p.n}
    for mdl in p.sw_models:
        kw = dict(common)
        if mdl != "archie":
            kw.update({"vsh": out["VSH"], "rsh": p.rsh})
        out[f"SW_{mdl.upper()}"] = saturation.sw_model(mdl, **kw)

    out["SW"] = out[f"SW_{p.cutoff_model.upper()}"]
    out = apply_cutoffs(out, p.cutoffs)
    out.attrs["params"] = p.to_dict()
    return out
