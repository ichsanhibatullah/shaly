"""LAS input/output built on `lasio <https://github.com/kinverarity1/lasio>`_.

petrointerp does not parse LAS itself: lasio reads the file, and this module
maps vendor mnemonics to a small set of standard curve names so the
interpretation functions can find them.
"""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike

import lasio
import pandas as pd

__all__ = ["DEFAULT_ALIASES", "read_las", "standardize_curves", "write_las"]

#: Standard name -> candidate mnemonics, in order of preference.
DEFAULT_ALIASES: dict[str, list[str]] = {
    "GR": ["GR", "GRC", "SGR", "CGR", "GR_EDTC", "HGR", "GRD"],
    "RHOB": ["RHOB", "DEN", "RHOZ", "ZDEN", "DENS", "HROM", "RHO8"],
    "NPHI": ["NPHI", "NEU", "TNPH", "CNC", "NPOR", "HNPO", "CNCF", "NPHI_LS"],
    "RT": ["RT", "RDEP", "ILD", "LLD", "RD", "AT90", "RLA5", "HDRS", "AHT90", "RILD"],
    "RXO": ["RXO", "RMED", "ILM", "LLS", "MSFL", "RM", "AT30", "RLA3"],
    "DT": ["DT", "AC", "DTC", "DTCO", "DT24"],
    "CALI": ["CALI", "CAL", "HCAL", "C1", "CALS"],
    "PEF": ["PEF", "PE", "PEFZ", "PEF8"],
}


def standardize_curves(
    df: pd.DataFrame, aliases: Mapping[str, list[str]] | None = None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename the first matching mnemonic for each standard curve.

    Matching is case-insensitive. Curves with no standard name are kept as
    they are. Returns the renamed frame and the mapping ``{original: standard}``.
    """
    aliases = dict(DEFAULT_ALIASES if aliases is None else aliases)
    upper = {c.upper(): c for c in df.columns}
    mapping: dict[str, str] = {}
    for std, candidates in aliases.items():
        if std in df.columns:
            continue
        for cand in candidates:
            orig = upper.get(cand.upper())
            if orig is not None and orig not in mapping:
                mapping[orig] = std
                break
    return df.rename(columns=mapping), mapping


def read_las(
    path: str | PathLike,
    standardize: bool = True,
    aliases: Mapping[str, list[str]] | None = None,
    **lasio_kwargs,
) -> tuple[pd.DataFrame, lasio.LASFile]:
    """Read a LAS file with lasio and return ``(DataFrame, LASFile)``.

    The frame is indexed by depth. With ``standardize=True`` curves are
    renamed to the standard names in :data:`DEFAULT_ALIASES`.
    """
    las = lasio.read(path, **lasio_kwargs)
    df = las.df()
    if standardize:
        df, _ = standardize_curves(df, aliases)
    return df, las


def write_las(
    df: pd.DataFrame,
    path: str | PathLike,
    template: lasio.LASFile | None = None,
    units: Mapping[str, str] | None = None,
) -> lasio.LASFile:
    """Write ``df`` (depth index) to a LAS file, copying header sections from ``template``."""
    las = lasio.LASFile()
    if template is not None:
        las.well = template.well
        las.params = template.params
    las.set_data_from_df(df)
    units = units or {}
    for curve in las.curves:
        if curve.mnemonic in units:
            curve.unit = units[curve.mnemonic]
    las.write(str(path), version=2.0)
    return las
