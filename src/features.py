"""Couple-level and person-level feature construction."""
import numpy as np
import pandas as pd

from src.preprocessing import PREFS, SELF, TRAITS


def weighted_mean(weights, ratings):
    """Row-wise weighted mean, ignoring missing ratings and renormalizing the weights."""
    den = (weights * np.isfinite(ratings)).sum(axis=1)
    num = np.nansum(weights * ratings, axis=1)
    return np.divide(num, den, out=np.full(len(weights), np.nan), where=den > 0)


def sides(p, d):
    """Participant attributes of person a and person b, aligned to the dates."""
    return p.loc[d.iid].reset_index(drop=True), p.loc[d.pid].reset_index(drop=True)


def feature_groups(p, d):
    """Symmetric couple features, by information source."""
    a, b = sides(p, d)
    sym = lambda cols: pd.DataFrame(
        {k: v for c in cols for k, v in ((c + "_mean", (a[c] + b[c]) / 2), (c + "_gap", abs(a[c] - b[c])))})
    ratings = pd.DataFrame(index=d.index)
    for t in TRAITS:
        ratings[t + "_mean"] = (d[t] + d[t + "_o"]) / 2
        ratings[t + "_min"] = np.minimum(d[t], d[t + "_o"])
    return {
        "demographics": pd.DataFrame({"age_gap": abs(a.age - b.age), "mean_age": (a.age + b.age) / 2}),
        "interest correlation": pd.DataFrame({"interest_corr": d.int_corr}),
        "stated preferences": sym(PREFS),
        "self-ratings": sym(SELF),
        "observed ratings": ratings,
    }


def base_features(p, d):
    """The baseline feature sets: available before the date, and after it."""
    g = feature_groups(p, d)
    pre = pd.concat([g[k] for k in ("demographics", "interest correlation", "stated preferences", "self-ratings")], axis=1)
    return {"pre": pre, "post": pd.concat([pre, g["observed ratings"]], axis=1)}


def satisfaction(p, d, scenario, weights=None):
    """How well each partner satisfies the other: (a's satisfaction, b's satisfaction).

    Pre-date, the partner's traits are their self-ratings; post-date, the ratings
    the decision-maker gave. `weights` optionally replaces the stated weights
    with a (weights_a, weights_b) pair.
    """
    a, b = sides(p, d)
    wa, wb = weights if weights is not None else (a[PREFS].to_numpy(), b[PREFS].to_numpy())
    if scenario == "pre":
        ra, rb, n = b[SELF].to_numpy(), a[SELF].to_numpy(), 5
    else:
        ra, rb, n = d[TRAITS].to_numpy(), d[[t + "_o" for t in TRAITS]].to_numpy(), 6
    return weighted_mean(wa[:, :n], ra), weighted_mean(wb[:, :n], rb)


def mutual(sa, sb):
    """Mutual compatibility: average satisfaction and the less satisfied side."""
    return np.column_stack([(sa + sb) / 2, np.minimum(sa, sb)])


def preference_similarity(p, d):
    """How alike two people's stated preferences are (they may or may not satisfy each other)."""
    a, b = sides(p, d)
    x, y = a[PREFS].to_numpy(), b[PREFS].to_numpy()
    cosine = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
    return np.column_stack([cosine, -np.linalg.norm(x - y, axis=1)])


def pair_clusters(d, membership):
    """Symmetric couple features from (hard or soft) memberships; last column is the
    probability that both people belong to the same group."""
    a, b = membership.loc[d.iid].to_numpy(), membership.loc[d.pid].to_numpy()
    return np.column_stack([(a + b) / 2, abs(a - b), (a * b).sum(axis=1)])
