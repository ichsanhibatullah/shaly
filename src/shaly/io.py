"""LAS input/output built on `lasio <https://github.com/kinverarity1/lasio>`_.

shaly does not parse LAS itself: lasio reads the file, and this module
maps vendor mnemonics to a small set of standard curve names so the
interpretation functions can find them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from os import PathLike

import lasio
import pandas as pd

__all__ = ["DEFAULT_ALIASES", "read_las", "standardize_curves", "write_las"]

#: Standard name -> candidate mnemonics, in order of preference.
DEFAULT_ALIASES: dict[str, list[str]] = {
    "GR": ["GR", "GRC", "SGR", "CGR", "GR_EDTC", "ECGR", "HGR", "GRD"],
    "RHOB": ["RHOB", "DEN", "RHOZ", "ZDEN", "DENS", "HROM", "RHO8"],
    "NPHI": ["NPHI", "NEU", "TNPH", "NPHI_SAN", "TNPH_SAN", "CNC", "NPOR", "HNPO", "CNCF",
             "NPHI_LS"],
    "RT": ["RT", "RDEP", "ILD", "LLD", "RD", "AT90", "RT_HRLT", "RLA5", "HDRS", "AHT90", "RILD"],
    "RXO": ["RXO", "RMED", "ILM", "LLS", "MSFL", "RM", "AT30", "RLA3"],
    "DT": ["DT", "AC", "DTC", "DTCO", "DT24"],
    "CALI": ["CALI", "CAL", "HCAL", "C1", "CALS"],
    "PEF": ["PEF", "PE", "PEFZ", "PEF8"],
}


_DUP_SUFFIX = re.compile(r"^(?P<base>.+?):(?P<n>\d+)$")


def _base_and_rank(name: str) -> tuple[str, int]:
    """Split a lasio duplicate-mnemonic name like ``GR:2`` into (``GR``, 2); plain names rank 0."""
    m = _DUP_SUFFIX.match(name)
    if m:
        return m.group("base").upper(), int(m.group("n"))
    return name.upper(), 0


def standardize_curves(
    df: pd.DataFrame, aliases: Mapping[str, list[str]] | None = None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename the first matching mnemonic for each standard curve.

    Matching is case-insensitive. When a file repeats a mnemonic, lasio names
    the copies ``GR:1``, ``GR:2`` ...; these match ``GR`` too, and the plain
    name (or else the lowest number) is preferred. Columns that contain no
    data at all are skipped, so an empty duplicate never hides a real curve.
    Curves with no standard name are kept as they are. Returns the renamed frame and the mapping
    ``{original: standard}``.
    """
    aliases = dict(DEFAULT_ALIASES if aliases is None else aliases)
    by_base: dict[str, list[tuple[int, str]]] = {}
    for col in df.columns:
        if df[col].notna().sum() == 0 and len(df):
            continue
        base, rank = _base_and_rank(str(col))
        by_base.setdefault(base, []).append((rank, col))
    mapping: dict[str, str] = {}
    for std, candidates in aliases.items():
        if std in df.columns:
            continue
        for cand in candidates:
            options = sorted(by_base.get(cand.upper(), []))
            options = [c for _, c in options if c not in mapping]
            if options:
                mapping[options[0]] = std
                break
    return df.rename(columns=mapping), mapping


_FEET = {"F", "FT", "FEET", "FOOT"}


def read_las(
    path: str | PathLike,
    standardize: bool = True,
    aliases: Mapping[str, list[str]] | None = None,
    depth_unit: str | None = None,
    **lasio_kwargs,
) -> tuple[pd.DataFrame, lasio.LASFile]:
    """Read a LAS file with lasio and return ``(DataFrame, LASFile)``.

    The frame is indexed by depth and sorted shallow to deep (some files are
    logged bottom-up). With ``standardize=True`` curves are renamed to the
    standard names in :data:`DEFAULT_ALIASES`. With ``depth_unit="m"`` a
    depth index recorded in feet is converted to metres, so thicknesses and
    net pay come out in metres.
    """
    las = lasio.read(path, **lasio_kwargs)
    df = las.df().sort_index()
    if depth_unit is not None:
        if depth_unit.lower() not in ("m", "ft"):
            raise ValueError("depth_unit must be 'm', 'ft' or None")
        unit = (las.curves[0].unit or las.well["STRT"].unit or "").strip().upper()
        if depth_unit.lower() == "m" and unit in _FEET:
            df.index = df.index * 0.3048
        elif depth_unit.lower() == "ft" and unit in {"M", "METER", "METERS", "METRE", "METRES"}:
            df.index = df.index / 0.3048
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
