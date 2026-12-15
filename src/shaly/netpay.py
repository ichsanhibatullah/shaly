"""Cutoffs, net reservoir / net pay flags and interval summaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Cutoffs", "apply_cutoffs", "summarize", "summarize_zones"]


@dataclass(frozen=True)
class Cutoffs:
    """Petrophysical cutoffs.

    A sample is *net reservoir* when ``Vsh <= vsh_max`` and ``PHIE >= phi_min``,
    and *net pay* when it is also ``Sw <= sw_max``.
    """

    vsh_max: float = 0.4
    phi_min: float = 0.08
    sw_max: float = 0.6


def apply_cutoffs(
    df: pd.DataFrame,
    cutoffs: Cutoffs | None = None,
    vsh: str = "VSH",
    phi: str = "PHIE",
    sw: str = "SW",
) -> pd.DataFrame:
    """Return a copy of ``df`` with boolean ``RES_FLAG`` and ``PAY_FLAG`` columns.

    Rows with any missing input are flagged False. ``cutoffs`` defaults to
    :class:`Cutoffs()`.
    """
    cutoffs = cutoffs or Cutoffs()
    out = df.copy()
    res = (out[vsh] <= cutoffs.vsh_max) & (out[phi] >= cutoffs.phi_min)
    pay = res & (out[sw] <= cutoffs.sw_max)
    out["RES_FLAG"] = res.fillna(False).astype(bool)
    out["PAY_FLAG"] = pay.fillna(False).astype(bool)
    return out


def _thickness(depth: np.ndarray) -> np.ndarray:
    """Thickness represented by each sample (half the distance to its neighbours)."""
    if depth.size == 1:
        return np.array([0.0])
    d = np.diff(depth)
    t = np.empty_like(depth, dtype=float)
    t[0] = d[0]
    t[-1] = d[-1]
    t[1:-1] = (d[:-1] + d[1:]) / 2.0
    return np.abs(t)


def summarize(
    df: pd.DataFrame,
    phi: str = "PHIE",
    sw: str = "SW",
    vsh: str = "VSH",
    depth: str | None = None,
) -> dict:
    """Summarize an interval that already has ``RES_FLAG`` / ``PAY_FLAG``.

    Uses the index as depth unless ``depth`` names a column. Averages over
    net reservoir/pay are thickness-weighted; Sw is pore-volume weighted.
    Returns gross, net reservoir, net pay, net-to-gross, average PHIE, Sw
    and Vsh over pay, and hydrocarbon column ``sum(h * PHIE * (1 - Sw))``.
    """
    if df.empty:
        raise ValueError("empty interval")
    z = (df[depth] if depth else pd.Series(df.index, index=df.index)).to_numpy(float)
    h = _thickness(z)
    res = df["RES_FLAG"].to_numpy(bool)
    pay = df["PAY_FLAG"].to_numpy(bool)
    p = df[phi].to_numpy(float)
    s = df[sw].to_numpy(float)
    v = df[vsh].to_numpy(float)

    def wavg(x: np.ndarray, w: np.ndarray) -> float:
        return float(np.sum(x * w) / np.sum(w)) if np.sum(w) > 0 else float("nan")

    gross = float(h.sum())
    net_res = float(h[res].sum())
    net_pay = float(h[pay].sum())
    return {
        "top": float(z.min()),
        "base": float(z.max()),
        "gross": gross,
        "net_res": net_res,
        "net_pay": net_pay,
        "ntg_res": net_res / gross if gross else float("nan"),
        "ntg_pay": net_pay / gross if gross else float("nan"),
        "phie_res": wavg(p[res], h[res]),
        "phie_pay": wavg(p[pay], h[pay]),
        "sw_pay": wavg(s[pay], h[pay] * p[pay]),
        "vsh_pay": wavg(v[pay], h[pay]),
        "hc_column": float(np.sum(h[pay] * p[pay] * (1.0 - s[pay]))),
    }


def summarize_zones(
    df: pd.DataFrame, zones: dict[str, tuple[float, float]], **kwargs
) -> pd.DataFrame:
    """Summarize several zones given as ``{name: (top, base)}`` in index depth units."""
    rows = {}
    for name, (top, base) in zones.items():
        sub = df.loc[(df.index >= top) & (df.index <= base)]
        if not sub.empty:
            rows[name] = summarize(sub, **kwargs)
    return pd.DataFrame.from_dict(rows, orient="index")
