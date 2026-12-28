"""Do shaly's physics features help an ML lithology model on wells it has never seen?

FORCE 2020 lithology data (Bormann et al., 2020; NOLD 2.0 licence), 98 training wells and the
10-well hidden test set. LightGBM, three feature sets:

* raw:               depth + logs (GR, RHOB, NPHI, RDEP, RMED, DTC, PEF, CALI, SP, DRHO)
* raw + shaly:       + shaly.physics_features (Vsh, PHIT, PHIE, Sw x3, spread, BVW, BVH, ...)
* raw + shaly no Sw: + the same minus saturation-based features

Validation is by well only: 5-fold GroupKFold on the training wells, then train on all training
wells and score the hidden test wells. Metric: accuracy and the FORCE penalty-matrix score
(0 is perfect, higher is better).

shaly is run per well with GR end-points and Rsh picked from that well's own logs and Rw as the
10th percentile of Rwa: no labels are used to build the features.

Get the data (about 120 MB) from
https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/tree/master/lithology_competition
(data/train.zip, data/hidden_test.csv, code/DapoA/penalty_matrix.npy) and run:

    pip install "shaly" lightgbm scikit-learn
    python ml_features_force2020.py /path/to/lithology_competition

Runtime: about 30-40 minutes on 4 cores with every 4th sample used for training (STEP = 4).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import shaly as sh

warnings.filterwarnings("ignore")

LITH = {30000: 0, 65030: 1, 65000: 2, 80000: 3, 74000: 4, 70000: 5, 70032: 6,
        88000: 7, 86000: 8, 99000: 9, 90000: 10, 93000: 11}
NAMES = ["Sandstone", "Sandstone/Shale", "Shale", "Marl", "Dolomite", "Limestone", "Chalk",
         "Halite", "Anhydrite", "Tuff", "Coal", "Basement"]
RAW = ["DEPTH_MD", "GR", "RHOB", "NPHI", "RDEP", "RMED", "DTC", "PEF", "CALI", "SP", "DRHO"]
STEP = 4
LGB = {"objective": "multiclass", "num_class": 12, "n_estimators": 300, "learning_rate": 0.08,
       "num_leaves": 63, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
       "colsample_bytree": 0.8, "verbose": -1, "n_jobs": 4}


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep=";", usecols=["WELL", *RAW, "FORCE_2020_LITHOFACIES_LITHOLOGY"])
    d["y"] = d["FORCE_2020_LITHOFACIES_LITHOLOGY"].map(LITH)
    return d[d["y"].notna()]


def add_shaly(d: pd.DataFrame) -> pd.DataFrame:
    """Per-well shaly interpretation -> SHALY_* feature columns (NaN where logs are missing)."""
    parts = []
    for _, g in d.groupby("WELL", sort=False):
        g = g.reset_index(drop=True)
        x = g.rename(columns={"RDEP": "RT"}).set_index("DEPTH_MD")
        ok = x[["GR", "RHOB", "NPHI", "RT"]].notna().all(axis=1)
        feats = pd.DataFrame(index=x.index)
        if ok.sum() > 200:
            phit = sh.phi_neutron_density(sh.phi_density(x["RHOB"]), x["NPHI"].clip(0, 1))
            rw = sh.rw_from_rwa(x["RT"][ok], phit[ok], percentile=10)  # no labels used
            p = sh.Parameters(rw=max(rw, 0.005), phit_shale=None,
                              sw_models=("archie", "simandoux", "indonesia"))
            try:
                feats = sh.physics_features(sh.interpret(x, p))
            except ValueError:
                pass
        parts.append(pd.concat([g, feats.add_prefix("SHALY_").reset_index(drop=True)], axis=1))
    return pd.concat(parts, ignore_index=True)


def main(root: str) -> None:
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    root = Path(root)
    pen = np.load(root / "code/DapoA/penalty_matrix.npy")
    tr = add_shaly(load(root / "data/train.csv"))
    te = add_shaly(load(root / "data/hidden_test.csv"))
    sh_cols = [c for c in tr.columns if c.startswith("SHALY_")]
    no_sw = [c for c in sh_cols if not any(k in c for k in ("SW", "BVW", "BVH", "PAY"))]
    sets = {"raw": RAW, "raw + shaly": RAW + sh_cols, "raw + shaly (no Sw)": RAW + no_sw}

    trs = tr.iloc[::STEP]
    y, groups = trs["y"].astype(int).to_numpy(), trs["WELL"].to_numpy()
    yt = te["y"].astype(int).to_numpy()
    folds = list(GroupKFold(n_splits=5).split(trs, y, groups))
    results = {}
    for name, cols in sets.items():
        acc, score = [], []
        for k, (a, b) in enumerate(folds):
            m = lgb.LGBMClassifier(**LGB, random_state=k).fit(trs.iloc[a][cols], y[a])
            pr = m.predict(trs.iloc[b][cols])
            acc.append(float((pr == y[b]).mean()))
            score.append(float(-pen[y[b], pr].mean()))
        m = lgb.LGBMClassifier(**LGB, random_state=0).fit(trs[cols], y)
        pt = m.predict(te[cols])
        results[name] = {"cv_accuracy": np.mean(acc), "cv_score": np.mean(score),
                         "test_accuracy": float((pt == yt).mean()), "test_score": float(-pen[yt, pt].mean())}
        print(name, {k: round(v, 4) for k, v in results[name].items()}, flush=True)
    Path("ml_features_force2020_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lithology_competition")
