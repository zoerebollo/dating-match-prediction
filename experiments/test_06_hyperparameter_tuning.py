"""Test 06 - Are weak predictions caused by insufficient model optimization?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from src import evaluation as ev
from src.features import base_features
from src.models import tuning_grids
from src.preprocessing import load_data, make_model


def main():
    out = ev.result_dir(6)
    p, d = load_data()
    base, y, waves = base_features(p, d), d.match.to_numpy(), d.wave.to_numpy()

    def worker(tr, te):
        rows = []
        for s, x in base.items():
            x = x.to_numpy()
            for name, (est, grid) in tuning_grids().items():
                rows.append(dict(scenario=s, model=name, version="default", **ev.fit_score(est, x, y, tr, te)))
                model = make_model(est)
                step = model.steps[-1][0]
                # Inner folds are also grouped by event; the outer test events are never seen.
                search = GridSearchCV(model, {f"{step}__{k}": v for k, v in grid.items()}, cv=GroupKFold(4),
                                      scoring="average_precision").fit(x[tr], y[tr], groups=waves[tr])
                chosen = {k.split("__")[1]: v for k, v in search.best_params_.items()}
                rows.append(dict(scenario=s, model=name, version="tuned", inner_average_precision=search.best_score_, **chosen,
                                 **ev.metrics(y[te], ev.scores_of(search, x[te]), search.predict(x[te]))))
        return rows

    r = ev.run_splits(worker, d.wave)
    s = ev.summarize(r, ["scenario", "model", "version"])
    c = ev.compare(r, "version", "default", by=["scenario", "model"])
    t = r[r.version == "tuned"].fillna({"class_weight": "none"})
    chosen = pd.concat([t.groupby(["scenario", "model"])[k].value_counts().rename("times_chosen").reset_index()
                        .rename(columns={k: "value"}).assign(parameter=k) for k in ("C", "gamma", "penalty", "class_weight")])
    chosen = chosen.sort_values(["scenario", "model", "parameter", "times_chosen"], ascending=[True, True, True, False])
    optimism = t.groupby(["scenario", "model"]).apply(
        lambda g: pd.Series({"inner_ap": g.inner_average_precision.mean(), "outer_ap": g.average_precision.mean()}),
        include_groups=False).reset_index()
    for df, name in ((r, "fold_results"), (s, "summary"), (c, "tuned_vs_default"), (chosen, "chosen_parameters"),
                     (optimism, "inner_vs_outer")):
        ev.save(df, out, name)
    ev.plot_differences(c, "model", out, "gain_from_tuning", "Tuned minus default hyperparameters")
    ev.show("Performance", s[["scenario", "model", "version", "average_precision_mean", "average_precision_std", "roc_auc_mean", "f1_mean"]])
    ev.show("Tuned minus default", c)
    ev.show("Most often chosen", chosen.groupby(["scenario", "model", "parameter"]).head(2))
    ev.show("Inner vs outer", optimism)


if __name__ == "__main__":
    main()
