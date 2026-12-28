"""Test 02 - Does categorizing people into hard preference groups improve predictions?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from src import evaluation as ev
from src.clustering import LINKAGES, fold_space, hard_clusters, one_hot, preference_space
from src.features import base_features, pair_clusters
from src.models import downstream_models
from src.preprocessing import PREFS, SEED, TRAITS, load_data

KS = range(2, 7)


def silhouettes(x):
    return {(l, k): silhouette_score(x, AgglomerativeClustering(k, linkage=l).fit_predict(x)) for l in LINKAGES for k in KS}


def describe(p, out):
    """Descriptive clustering of all participants (not used for prediction)."""
    x = preference_space(p[PREFS])
    rng = np.random.default_rng(SEED)
    # Null reference: one Gaussian cloud with the same covariance, hence no groups.
    null = pd.DataFrame([silhouettes(rng.multivariate_normal(np.zeros(5), np.cov(x.T), len(x))) for _ in range(50)])
    rows, profiles = [], []
    for (l, k), s in silhouettes(x).items():
        lab = AgglomerativeClustering(k, linkage=l).fit_predict(x)
        sizes = np.sort(np.bincount(lab))[::-1]
        rows.append(dict(linkage=l, k=k, silhouette=s, null_silhouette_mean=null[(l, k)].mean(),
                         null_silhouette_95th=null[(l, k)].quantile(.95), largest_group_share=sizes[0] / len(x),
                         sizes=" / ".join(map(str, sizes)), cophenetic_correlation=cophenet(linkage(x, l), pdist(x))[0]))
        prof = p[PREFS].groupby(lab).mean().set_axis(TRAITS, axis=1)
        profiles.append(prof.assign(linkage=l, k=k, group=prof.index, size=np.bincount(lab)))
    diag = pd.DataFrame(rows)
    ev.save(diag, out, "clustering_diagnostics")
    ev.save(pd.concat(profiles), out, "cluster_profiles")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, l in zip(axes, LINKAGES):
        dendrogram(linkage(x, l), truncate_mode="lastp", p=25, ax=ax, no_labels=True, color_threshold=0,
                   above_threshold_color=ev.BLUE)
        ax.set_title(f"{l.capitalize()} linkage")
        ax.set_ylabel("Merge distance")
    ev.savefig(fig, out, "dendrograms")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, l in zip(axes, LINKAGES):
        g = diag[diag.linkage == l]
        ax.plot(g.k, g.silhouette, "o-", color=ev.BLUE, label="Participants")
        ax.plot(g.k, g.null_silhouette_95th, "o-", color=ev.ORANGE, label="95th pct. with no groups (simulated)")
        ax.set_title(f"{l.capitalize()} linkage")
        ax.set_xlabel("Number of groups")
    axes[0].set_ylabel("Silhouette")
    axes[0].legend(fontsize=7)
    ev.savefig(fig, out, "silhouettes")
    return diag


def main():
    out = ev.result_dir(2)
    p, d = load_data()
    base, y = base_features(p, d), d.match.to_numpy()
    diag = describe(p, out)

    def worker(tr, te):
        x, mask = fold_space(p, d, tr)
        sets, chosen = {}, {}
        for l in LINKAGES:
            fits = {k: hard_clusters(x, mask, k, l) for k in KS}
            best = max(fits, key=lambda k: fits[k][1])
            sets[f"{l}, best silhouette"], chosen[f"{l}, best silhouette"] = one_hot(fits[best][0], best, p.index), best
            if l == "ward":
                for k in KS:
                    sets[f"ward, k={k}"], chosen[f"ward, k={k}"] = one_hot(fits[k][0], k, p.index), k
        rows = []
        for s, b in base.items():
            for name, est in downstream_models().items():
                rows.append(dict(scenario=s, model=name, features="no clusters", **ev.fit_score(est, b, y, tr, te)))
                for f, m in sets.items():
                    rows.append(dict(scenario=s, model=name, features=f, k=chosen[f],
                                     **ev.fit_score(est, np.column_stack([b, pair_clusters(d, m)]), y, tr, te)))
        return rows

    r = ev.run_splits(worker, d.wave)
    s = ev.summarize(r, ["scenario", "model", "features"])
    c = ev.compare(r, "features", "no clusters", by=["scenario", "model"])
    for df, name in ((r, "fold_results"), (s, "summary"), (c, "vs_baseline")):
        ev.save(df, out, name)
    ev.plot_differences(c[c.model == "logistic"], "features", out, "effect_of_hard_clusters",
                        "Adding hard clusters to logistic regression")
    ev.show("Clustering diagnostics", diag)
    ev.show("Change in average precision from adding hard clusters", c[c.metric == "average_precision"])


if __name__ == "__main__":
    main()
