"""Loading, filtering and orienting the speed-dating data."""
import os
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("DATING_DATA", ROOT / "Speed Dating Data.csv"))
SEED = 42

TRAITS = ["attr", "sinc", "intel", "fun", "amb", "shar"]
TRAIT_NAMES = ["Attractive", "Sincere", "Intelligent", "Fun", "Ambitious", "Shared interests"]
PREFS = [t + "1_1" for t in TRAITS]          # stated preference weights
SELF = [t + "3_1" for t in TRAITS[:5]]       # self-ratings (none exists for shared interests)


def load_data(path=DATA_PATH):
    """Return (participants indexed by iid, dates with one row per couple).

    Waves 6-9 are dropped (different preference scale), as are participants with
    incomplete preferences. Preferences are normalized to sum to one. In the date
    table `iid` is the woman (person a) and `pid` the man (person b).
    """
    d = pd.read_csv(path, encoding="latin1")
    d = d.loc[~d.wave.between(6, 9)].copy()
    p = d.groupby("iid")[PREFS + SELF + ["age", "wave", "gender"]].first()
    ok = p[PREFS].notna().all(axis=1) & p[PREFS].ge(0).all(axis=1) & p[PREFS].sum(axis=1).gt(0)
    p = p.loc[ok].copy()
    p[PREFS] = p[PREFS].div(p[PREFS].sum(axis=1), axis=0)
    d = d.loc[d.iid.isin(p.index) & d.pid.isin(p.index) & (d.iid < d.pid)]
    d = d.drop_duplicates(["wave", "iid", "pid"]).reset_index(drop=True)
    assert (d.match == d.dec * d.dec_o).all()
    assert (d.gender == 0).all()
    return p, d


def to_directional(d):
    """Two rows per date, one per decision-maker.

    Rows 0..n-1 are the women's decisions and n..2n-1 the men's, in date order.
    Trait columns hold the decision-maker's ratings of the partner.
    """
    own = d[["wave", "iid", "pid", "int_corr", "dec"] + TRAITS].copy()
    other = d[["wave", "pid", "iid", "int_corr", "dec_o"] + [t + "_o" for t in TRAITS]].copy()
    other.columns = own.columns
    own["male"], other["male"] = 0, 1
    return pd.concat([own, other], ignore_index=True)


def make_model(estimator):
    """Imputation and scaling are part of the pipeline, so they only see training rows."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
