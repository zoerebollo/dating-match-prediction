"""Test 03 - Are probabilistic preference profiles more useful than rigid ones?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src import evaluation as ev
from src.clustering import original_memberships, preference_space, select_gmm
from src.features import base_features, mutual, pair_clusters, satisfaction
from src.models import downstream_models
from src.preprocessing import PREFS, SEED, TRAITS, load_data


def em_trace(x, k, cov, steps=60):
    """Mean log-likelihood after each EM iteration, one step at a time."""
    g = GaussianMixture(k, covariance_type=cov, reg_covar=1e-4, max_iter=1, tol=0, warm_start=True, random_state=SEED)
    trace = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(steps):
            trace.append(g.fit(x).score(x))
    return trace


def describe(p, out):
    """The BIC-selected mixture on all participants (not used for prediction)."""
    x = preference_space(p[PREFS])
    g, _ = select_gmm(x)
    resp = g.predict_proba(x)
    prof = pd.DataFrame(resp.T @ p[PREFS].to_numpy() / resp.sum(0)[:, None], columns=TRAITS)
    prof.insert(0, "share", resp.mean(0))
    prof["covariance_condition_number"] = [np.linalg.cond(c if c.ndim == 2 else np.diag(c)) for c in g.covariances_]
    ev.save(prof, out, "probabilistic_profiles")
    top = resp.max(1)
    unc = pd.DataFrame([dict(k=g.n_components, covariance=g.covariance_type, mean_max_probability=top.mean(),
                             share_above_90pct=(top > .9).mean(), share_below_60pct=(top < .6).mean(),
                             mean_normalized_entropy=(-(resp * np.log(resp + 1e-300)).sum(1) / np.log(g.n_components)).mean())])
    ev.save(unc, out, "membership_uncertainty")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].hist(top, bins=np.linspace(0, 1, 21), color=ev.BLUE, rwidth=.92)
    axes[0].set(title="How certain are memberships?", xlabel="Largest posterior probability", ylabel="Participants")
    axes[1].plot(range(1, 61), em_trace(x, g.n_components, g.covariance_type), color=ev.BLUE)
    axes[1].set(title="EM convergence (one initialization)", xlabel="Iteration", ylabel="Mean log-likelihood")
    ev.savefig(fig, out, "membership_and_em")
    return prof, unc


def main():
    out = ev.result_dir(3)
    p, d = load_data()
    base, y = base_features(p, d), d.match.to_numpy()
    comp = {s: mutual(*satisfaction(p, d, s)) for s in base}
    prof, unc = describe(p, out)

    def worker(tr, te):
        m = original_memberships(p, d, tr)
        pc = {k: pair_clusters(d, v) for k, v in m.items()}
        rows = []
        for s, b in base.items():
            b = b.to_numpy()
            sets = {"no clusters": b, "hard (hierarchical)": np.column_stack([b, pc["hard"]]),
                    "GMM hard labels": np.column_stack([b, pc["gmm_hard"]]),
                    "GMM soft (BIC)": np.column_stack([b, pc["soft"]]),
                    "GMM soft (AIC)": np.column_stack([b, pc["soft_aic"]]),
                    "soft similarity only": np.column_stack([b, pc["soft"][:, -1:]]),
                    "soft + compatibility": np.column_stack([b, pc["soft"], comp[s]])}
            rows += [dict(scenario=s, model=n, features=f, k=m["soft"].shape[1], **ev.fit_score(e, x, y, tr, te))
                     for n, e in downstream_models().items() for f, x in sets.items()]
        return rows

    r = ev.run_splits(worker, d.wave)
    s = ev.summarize(r, ["scenario", "model", "features"])
    c = ev.compare(r, "features", "no clusters", by=["scenario", "model"])
    sub = r[r.features.isin(["GMM hard labels", "hard (hierarchical)", "GMM soft (BIC)"])]
    sh = ev.compare(sub, "features", "GMM soft (BIC)", by=["scenario", "model"])
    for df, name in ((r, "fold_results"), (s, "summary"), (c, "vs_baseline"), (sh, "hard_vs_soft")):
        ev.save(df, out, name)
    ev.plot_differences(c[c.model == "logistic"], "features", out, "effect_of_soft_clusters",
                        "Adding cluster information to logistic regression")
    ev.show("Component profiles", prof)
    ev.show("Membership uncertainty", unc)
    ev.show("Change in average precision vs no clusters", c[c.metric == "average_precision"])
    ev.show("Hard minus soft", sh[sh.metric == "average_precision"])


if __name__ == "__main__":
    main()
