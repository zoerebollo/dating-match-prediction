"""Test 08 - Which information actually contributes to predictive performance?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import evaluation as ev
from src.clustering import fold_space, select_gmm
from src.features import feature_groups, mutual, pair_clusters, satisfaction
from src.models import downstream_models
from src.preprocessing import load_data


def main():
    out = ev.result_dir(8)
    p, d = load_data()
    y, groups = d.match.to_numpy(), feature_groups(p, d)

    def worker(tr, te):
        z, mask = fold_space(p, d, tr)
        soft = pd.DataFrame(select_gmm(z[mask])[0].predict_proba(z), index=p.index)
        rows = []
        for s in ("pre", "post"):
            g = {k: v.to_numpy() for k, v in groups.items() if s == "post" or k != "observed ratings"}
            g["compatibility"] = mutual(*satisfaction(p, d, s))
            g["cluster membership"] = pair_clusters(d, soft)
            stack = lambda keys: np.column_stack([g[k] for k in keys])
            sets = [("only", k, [k]) for k in g] + [("removed", "all features", list(g))]
            sets += [("removed", k, [j for j in g if j != k]) for k in g]
            if s == "post":
                # Compatibility is computed from the ratings, so removing one leaves the other as a stand-in.
                sets.append(("removed", "ratings + compatibility", [j for j in g if j not in ("observed ratings", "compatibility")]))
                sets += [("added to ratings", "observed ratings", ["observed ratings"])]
                sets += [("added to ratings", k, ["observed ratings", k]) for k in g if k != "observed ratings"]
            for name, est in downstream_models().items():
                rows += [dict(part=part, scenario=s, model=name, group=k, **ev.fit_score(est, stack(keys), y, tr, te))
                         for part, k, keys in sets]
                rows.append(dict(part="only", scenario=s, model=name, group="chance", average_precision=y[te].mean(), roc_auc=.5))
        return rows

    r = ev.run_splits(worker, d.wave)
    s = ev.summarize(r, ["part", "scenario", "model", "group"])
    c = pd.concat([ev.compare(r[r.part == part], "group", ref, by=["part", "scenario", "model"]) for part, ref in
                   (("only", "chance"), ("removed", "all features"), ("added to ratings", "observed ratings"))])
    for df, name in ((r, "fold_results"), (s, "summary"), (c, "comparisons")):
        ev.save(df, out, name)
    for part, name, title in (("only", "each_group_alone", "Each information source on its own"),
                              ("removed", "each_group_removed", "Removing one source from the full model (left = source was useful)")):
        ev.plot_differences(c[(c.part == part) & (c.model == "logistic")], "group", out, name, title + ", logistic regression")
    ev.show("Performance (logistic)", s[s.model == "logistic"][["part", "scenario", "group", "average_precision_mean", "roc_auc_mean"]])
    ev.show("Comparisons, average precision", c[c.metric == "average_precision"])


if __name__ == "__main__":
    main()
