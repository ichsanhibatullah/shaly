"""Matplotlib plots: log layout and Pickett plot. Requires ``pip install petrointerp[plot]``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .resistivity import PickettFit

__all__ = ["log_plot", "pickett_plot"]


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install petrointerp[plot]") from e
    return plt


def log_plot(
    df: pd.DataFrame,
    top: float | None = None,
    base: float | None = None,
    sw_columns: list[str] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (14, 10),
):
    """Six-track layout: GR, resistivity, density-neutron, porosity, Sw + pay flag, Vsh."""
    plt = _plt()
    d = df.loc[(df.index >= (top if top is not None else df.index.min()))
               & (df.index <= (base if base is not None else df.index.max()))]
    z = d.index.to_numpy()
    sw_columns = sw_columns or [c for c in d.columns if c.startswith("SW_")]

    fig, ax = plt.subplots(1, 6, figsize=figsize, sharey=True)
    ax[0].plot(d["GR"], z, color="#2b7a2b", lw=0.8)
    ax[0].set_xlim(0, max(150.0, float(np.nanpercentile(d["GR"], 95)) * 1.2))
    ax[0].set_xlabel("GR (API)")
    if "VSH" in d:
        ax[5].fill_betweenx(z, 0, d["VSH"], color="#8c6d31", alpha=0.6, lw=0, label="Vsh")
        ax[5].fill_betweenx(z, d["VSH"], 1, color="#f1d77e", alpha=0.6, lw=0, label="Sand")
        ax[5].set_xlim(0, 1)
        ax[5].set_xlabel("Vsh (v/v)")
        ax[5].legend(loc="lower right", fontsize=7)
    else:
        ax[5].set_visible(False)

    ax[1].semilogx(d["RT"], z, color="#b22222", lw=0.8, label="RT")
    if "RXO" in d:
        ax[1].semilogx(d["RXO"], z, color="#555555", lw=0.6, ls="--", label="RXO")
    ax[1].set_xlabel("Resistivity (ohm.m)")
    ax[1].legend(loc="lower right", fontsize=7)

    ax[2].plot(d["RHOB"], z, color="#c0392b", lw=0.8)
    ax[2].set_xlim(1.95, 2.95)
    ax[2].set_xlabel("RHOB (g/cc)")
    if "PHIN" in d:
        t2 = ax[2].twiny()
        t2.plot(d["PHIN"], z, color="#1f4e9c", lw=0.8)
        t2.set_xlim(0.45, -0.15)
        t2.set_xlabel("NPHI (v/v)")

    if "PHIT" in d:
        ax[3].plot(d["PHIT"], z, color="#444444", lw=0.6, label="PHIT")
    if "PHIE" in d:
        ax[3].fill_betweenx(z, 0, d["PHIE"], color="#3a87c8", alpha=0.5, lw=0, label="PHIE")
    ax[3].set_xlim(0.4, 0)
    ax[3].set_xlabel("Porosity (v/v)")
    ax[3].legend(loc="lower right", fontsize=7)

    palette = ["#222222", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]
    for i, c in enumerate(sw_columns):
        ax[4].plot(d[c], z, lw=0.9, color=palette[i % len(palette)], label=c.replace("SW_", "").title())
    if "PAY_FLAG" in d:
        ax[4].fill_betweenx(z, 1.0, 0.92, where=d["PAY_FLAG"].to_numpy(), color="#e6b800", lw=0, step="mid")
    ax[4].set_xlim(1, 0)
    ax[4].set_xlabel("Sw (v/v)")
    ax[4].legend(loc="lower left", fontsize=7)

    for a in ax:
        a.grid(alpha=0.3)
    ax[0].invert_yaxis()
    ax[0].set_ylabel("Depth")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, ax


def pickett_plot(
    rt: pd.Series,
    phi: pd.Series,
    fit: PickettFit | None = None,
    sw_lines: tuple[float, ...] = (1.0, 0.5, 0.3, 0.2),
    n: float = 2.0,
    color: pd.Series | None = None,
    ax=None,
):
    """Log-log Rt vs porosity with iso-Sw lines from a :class:`PickettFit`."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    if color is None:
        sc = ax.scatter(rt, phi, s=4, color="#3a6ea5", alpha=0.6)
    else:
        sc = ax.scatter(rt, phi, s=4, c=color, cmap="viridis", alpha=0.6)
    if color is not None:
        plt.colorbar(sc, ax=ax, label=getattr(color, "name", None))
    if fit is not None:
        p = np.logspace(-2, 0, 50)
        for sw in sw_lines:
            ax.plot(fit.rt_at(p, sw=sw, n=n), p, lw=1, label=f"Sw={sw:g}")
        ax.legend(title=f"m={fit.m:.2f}, aRw={fit.a_rw:.3f}", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 1000)
    ax.set_ylim(0.01, 1)
    ax.set_xlabel("Rt (ohm.m)")
    ax.set_ylabel("Porosity (v/v)")
    ax.grid(which="both", alpha=0.3)
    return ax
