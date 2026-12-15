"""Monte Carlo uncertainty on net pay and hydrocarbon pore thickness.

Interpretation parameters (Archie a, m, n, Rw, Rsh, GR lines, cutoffs, ...)
become probability distributions instead of single numbers. Each Monte Carlo
realisation draws **one** parameter set, runs the full deterministic
:func:`shaly.interpret` workflow over the zone, and records the zone summary.
The spread of those summaries is the uncertainty on net pay, average
properties and hydrocarbon pore thickness (HCPT, ``sum(h * PHIE * (1 - Sw))``,
the hydrocarbon pore volume per unit area).

Why one draw per realisation, not one per depth sample
------------------------------------------------------
Parameters such as m, n and Rw describe the rock and water of the whole zone.
If they are wrong, they are wrong *everywhere* in the zone at once. Drawing a
new value at every depth sample would let high and low errors cancel along
the well, and the resulting net pay distribution would be unrealistically
narrow. One draw per realisation keeps those errors systematic.

Percentile convention
---------------------
Industry convention is used: **P90 is the low case** (90 % probability that
the true value is at least this large), P50 the median and **P10 the high
case**. So for any output ``P90 <= P50 <= P10``.

This is in-well uncertainty on net pay and HCPT at the well location. It is
not a reserves estimate, which also needs area, recovery factor, formation
volume factor and their uncertainties.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np
import pandas as pd
from scipy import stats

from .netpay import Cutoffs, summarize
from .workflow import Parameters, interpret

__all__ = [
    "CUTOFF_FIELDS",
    "Fixed",
    "LogNormal",
    "MonteCarloResult",
    "Normal",
    "Triangular",
    "Uniform",
    "run_monte_carlo",
    "sample_parameters",
    "tornado",
]

#: Parameters that live on :class:`shaly.Cutoffs` rather than :class:`shaly.Parameters`.
CUTOFF_FIELDS = tuple(f.name for f in fields(Cutoffs))

_OUTPUTS = ["net_res", "net_pay", "ntg_pay", "phie_pay", "sw_pay", "vsh_pay", "hc_column"]


# --------------------------------------------------------------------------- distributions
class _Dist:
    """Base class. Subclasses implement ``ppf`` (inverse CDF) on ``u`` in (0, 1)."""

    def ppf(self, u: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def sample(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        return self.ppf(rng.uniform(size=n))

    @property
    def p50(self) -> float:
        return float(self.ppf(np.array([0.5]))[0])


@dataclass(frozen=True)
class Fixed(_Dist):
    """A constant (no uncertainty)."""

    value: float

    def ppf(self, u):
        return np.full(np.shape(u), float(self.value))


@dataclass(frozen=True)
class Uniform(_Dist):
    """Uniform between ``low`` and ``high``."""

    low: float
    high: float

    def __post_init__(self):
        if self.high < self.low:
            raise ValueError("Uniform: high must be >= low")

    def ppf(self, u):
        return self.low + np.asarray(u) * (self.high - self.low)


@dataclass(frozen=True)
class Triangular(_Dist):
    """Triangular with ``low``, most likely ``mode`` and ``high``."""

    low: float
    mode: float
    high: float

    def __post_init__(self):
        if not self.low <= self.mode <= self.high or self.low == self.high:
            raise ValueError("Triangular: need low <= mode <= high and low < high")

    def ppf(self, u):
        u = np.asarray(u, dtype=float)
        a, c, b = self.low, self.mode, self.high
        fc = (c - a) / (b - a)
        return np.where(
            u < fc,
            a + np.sqrt(u * (b - a) * (c - a)),
            b - np.sqrt((1.0 - u) * (b - a) * (b - c)),
        )


@dataclass(frozen=True)
class Normal(_Dist):
    """Normal with ``mean`` and ``sd``, optionally truncated to [``low``, ``high``]."""

    mean: float
    sd: float
    low: float = -np.inf
    high: float = np.inf

    def __post_init__(self):
        if self.sd <= 0:
            raise ValueError("Normal: sd must be positive")
        if self.high <= self.low:
            raise ValueError("Normal: high must be > low")

    def ppf(self, u):
        lo = stats.norm.cdf((self.low - self.mean) / self.sd)
        hi = stats.norm.cdf((self.high - self.mean) / self.sd)
        return self.mean + self.sd * stats.norm.ppf(lo + np.asarray(u) * (hi - lo))


@dataclass(frozen=True)
class LogNormal(_Dist):
    """Log-normal given its median and the P90/P10 ratio (``high_low_ratio`` >= 1).

    Convenient for Rw and Rsh, which are positive and right-skewed: the
    10th and 90th percentiles are ``median / sqrt(r)`` and ``median * sqrt(r)``.
    """

    median: float
    high_low_ratio: float

    def __post_init__(self):
        if self.median <= 0 or self.high_low_ratio < 1:
            raise ValueError("LogNormal: median > 0 and high_low_ratio >= 1 required")

    def ppf(self, u):
        sigma = np.log(self.high_low_ratio) / (2.0 * stats.norm.ppf(0.9))
        return self.median * np.exp(sigma * stats.norm.ppf(np.asarray(u)))


# --------------------------------------------------------------------------- sampling
def _correlation_matrix(names: list[str], correlations: dict | None) -> np.ndarray:
    k = len(names)
    c = np.eye(k)
    for (p, q), rho in (correlations or {}).items():
        if p not in names or q not in names:
            raise ValueError(f"correlation ({p}, {q}) names a parameter without a distribution")
        if p == q:
            raise ValueError("a parameter cannot be correlated with itself")
        if not -1.0 < rho < 1.0:
            raise ValueError("correlation must be strictly between -1 and 1")
        i, j = names.index(p), names.index(q)
        c[i, j] = c[j, i] = rho
    if np.min(np.linalg.eigvalsh(c)) <= 0:
        raise ValueError("correlation matrix is not positive definite")
    return c


def sample_parameters(
    distributions: dict[str, _Dist],
    n: int,
    correlations: dict[tuple[str, str], float] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Draw ``n`` parameter sets, one row per realisation.

    ``correlations`` maps parameter pairs to a target rank correlation, e.g.
    ``{("m", "n"): 0.7}``. Correlation is imposed with a Gaussian copula
    (Iman-Conover style): correlated standard normals are mapped to uniforms
    and then through each distribution's inverse CDF, so every marginal
    distribution is preserved exactly.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    names = list(distributions)
    rng = np.random.default_rng(seed)
    c = _correlation_matrix(names, correlations)
    # Pearson correlation on normals that gives the requested Spearman rank correlation.
    c_normal = 2.0 * np.sin(np.pi * c / 6.0)
    np.fill_diagonal(c_normal, 1.0)
    z = rng.standard_normal((n, len(names))) @ np.linalg.cholesky(c_normal).T
    u = np.clip(stats.norm.cdf(z), 1e-12, 1 - 1e-12)
    return pd.DataFrame(
        {name: distributions[name].ppf(u[:, i]) for i, name in enumerate(names)}
    ).rename_axis("realisation")


# --------------------------------------------------------------------------- running
def _apply(base: Parameters, values: dict[str, float]) -> Parameters:
    p_kw, c_kw = {}, {}
    valid = {f.name for f in fields(Parameters)}
    for k, v in values.items():
        if k in CUTOFF_FIELDS:
            c_kw[k] = float(v)
        elif k in valid and k not in ("cutoffs", "sw_models", "cutoff_model", "vsh_method", "nd_method"):
            p_kw[k] = float(v)
        else:
            raise ValueError(f"{k!r} is not an uncertain numeric parameter")
    return replace(base, cutoffs=replace(base.cutoffs, **c_kw), **p_kw)


def _evaluate(df: pd.DataFrame, params: Parameters, summary_kw: dict) -> dict:
    out = interpret(df, params, **summary_kw.get("curves", {}))
    s = summarize(out)
    return {k: s[k] for k in _OUTPUTS}


@dataclass
class MonteCarloResult:
    """Samples of the input parameters and the zone outputs, one row per realisation."""

    inputs: pd.DataFrame
    outputs: pd.DataFrame
    base: Parameters
    distributions: dict = field(repr=False)

    @property
    def samples(self) -> pd.DataFrame:
        return pd.concat([self.inputs, self.outputs], axis=1)

    def percentiles(self, columns: list[str] | None = None) -> pd.DataFrame:
        """P90 (low), P50 and P10 (high) of each output, plus mean and std."""
        cols = columns or list(self.outputs.columns)
        o = self.outputs[cols]
        return pd.DataFrame(
            {
                "P90": o.quantile(0.10),
                "P50": o.quantile(0.50),
                "P10": o.quantile(0.90),
                "mean": o.mean(),
                "std": o.std(),
            }
        )

    def rank_correlation(self, output: str = "net_pay") -> pd.Series:
        """Spearman rank correlation of each varying input with ``output``.

        A global sensitivity measure that, unlike a tornado chart, accounts for
        all parameters varying together (and for imposed correlations).
        """
        varying = [c for c in self.inputs if self.inputs[c].nunique() > 1]
        rc = {c: stats.spearmanr(self.inputs[c], self.outputs[output]).statistic for c in varying}
        s = pd.Series(rc, name=f"spearman_vs_{output}")
        return s.reindex(s.abs().sort_values(ascending=False).index)


def run_monte_carlo(
    df: pd.DataFrame,
    base: Parameters,
    distributions: dict[str, _Dist],
    n: int = 1000,
    correlations: dict[tuple[str, str], float] | None = None,
    seed: int | None = None,
    curves: dict[str, str] | None = None,
) -> MonteCarloResult:
    """Monte Carlo net pay / HCPT over one zone.

    Parameters
    ----------
    df : DataFrame
        Log data for **one zone** (depth index), as passed to :func:`shaly.interpret`.
    base : Parameters
        Deterministic parameters. Anything without a distribution keeps this value.
        Set ``rsh``, ``gr_clean`` and ``gr_shale`` explicitly so they are not
        re-picked from the data in every realisation.
    distributions : dict
        Parameter name -> distribution. Names are :class:`Parameters` fields
        (``rw``, ``a``, ``m``, ``n``, ``rsh``, ``gr_clean``, ``gr_shale``,
        ``rho_matrix``, ``phit_shale`` ...) or cutoff fields
        (``vsh_max``, ``phi_min``, ``sw_max``).
    n : int
        Number of realisations.
    correlations : dict, optional
        Rank correlations between parameter pairs, e.g. ``{("m", "n"): 0.7}``.
    seed : int, optional
        Random seed for reproducible results.
    curves : dict, optional
        Curve-name overrides passed to :func:`shaly.interpret` (``gr``, ``rhob``, ``nphi``, ``rt``).
    """
    if base.rsh is None or base.gr_clean is None or base.gr_shale is None:
        raise ValueError("set base.rsh, base.gr_clean and base.gr_shale explicitly for Monte Carlo")
    base = replace(base, sw_models=(base.cutoff_model,))
    inputs = sample_parameters(distributions, n, correlations, seed)
    kw = {"curves": curves or {}}
    rows = [_evaluate(df, _apply(base, row), kw) for row in inputs.to_dict("records")]
    outputs = pd.DataFrame(rows, index=inputs.index)
    return MonteCarloResult(inputs=inputs, outputs=outputs, base=base, distributions=distributions)


def tornado(
    df: pd.DataFrame,
    base: Parameters,
    distributions: dict[str, _Dist],
    output: str = "hc_column",
    low: float = 0.10,
    high: float = 0.90,
    curves: dict[str, str] | None = None,
) -> pd.DataFrame:
    """One-at-a-time sensitivity for a tornado chart.

    Each parameter is set to its ``low`` and ``high`` percentile while all
    others sit at their P50. Returns one row per parameter with the output at
    the low and high input, the swing, and the base case, sorted by swing.
    """
    base = replace(base, sw_models=(base.cutoff_model,))
    kw = {"curves": curves or {}}
    p50 = {k: d.p50 for k, d in distributions.items()}
    base_val = _evaluate(df, _apply(base, p50), kw)[output]
    rows = []
    for k, d in distributions.items():
        lo_in, hi_in = (float(v) for v in d.ppf(np.array([low, high])))
        lo_out = _evaluate(df, _apply(base, {**p50, k: lo_in}), kw)[output]
        hi_out = _evaluate(df, _apply(base, {**p50, k: hi_in}), kw)[output]
        rows.append(
            {
                "parameter": k,
                "input_low": lo_in,
                "input_high": hi_in,
                "output_at_low": lo_out,
                "output_at_high": hi_out,
                "swing": abs(hi_out - lo_out),
                "base": base_val,
            }
        )
    return pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
