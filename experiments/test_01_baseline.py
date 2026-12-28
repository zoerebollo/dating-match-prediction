"""Test 01 - Can mutual attraction be predicted without latent preference modeling?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from src import evaluation as ev
from src.features import base_features
from src.models import baseline_models
from src.preprocessing import load_data


def main():
    out = ev.result_dir(1)
    p, d = load_data()
    base, y = base_features(p, d), d.match.to_numpy()

    def worker(tr, te):
        return [dict(scenario=s, model=n, **ev.fit_score(m, x, y, tr, te))
                for s, x in base.items() for n, m in baseline_models().items()]

    r = ev.run_splits(worker, d.wave)
    s = ev.summarize(r, ["scenario", "model"])
    c = ev.compare(r, "model", "dummy", by=["scenario"])
    for df, name in ((r, "fold_results"), (s, "summary"), (c, "vs_dummy")):
        ev.save(df, out, name)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, sharex=True)
    for ax, (sc, title) in zip(axes, (("pre", "Pre-date information"), ("post", "Post-date information"))):
        g = s[(s.scenario == sc) & (s.model != "dummy")]
        ev.dot_ci(ax, g.model, g.average_precision_mean, g.average_precision_mean - g.average_precision_std,
                  g.average_precision_mean + g.average_precision_std)
        ev.reference_line(ax, s[s.model == "dummy"].average_precision_mean.iloc[0], "chance (match rate)")
        ax.set_title(title, pad=14)
        ax.set_xlabel("Average precision (mean ± SD over 25 splits)")
    ev.savefig(fig, out, "average_precision")
    ev.show("Baseline classification", s[["scenario", "model", "average_precision_mean", "average_precision_std",
                                          "roc_auc_mean", "f1_mean", "precision_mean", "recall_mean"]])


if __name__ == "__main__":
    main()
