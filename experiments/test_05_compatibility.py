"""Test 05 - Is satisfying preferences more important than sharing them?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import evaluation as ev
from src.features import base_features, mutual, preference_similarity, satisfaction
from src.models import logistic
from src.preprocessing import PREFS, SEED, load_data


def main():
    out = ev.result_dir(5)
    p, d = load_data()
    base, y, n = base_features(p, d), d.match.to_numpy(), len(d)
    similarity = preference_similarity(p, d)
    decisions = np.concatenate([d.dec, d.dec_o])          # women's then men's decisions

    def worker(tr, te):
        rng = np.random.default_rng([SEED, int(te.sum())])
        mean_w = p.loc[p.wave.isin(d.wave.iloc[tr].unique()), PREFS].mean().to_numpy()
        # Control: every person keeps a real person's weights, but not their own.
        shuffled = pd.DataFrame(p[PREFS].to_numpy()[rng.permutation(len(p))], index=p.index)
        weights = {"own stated weights": None,
                   "someone else's weights": (shuffled.loc[d.iid].to_numpy(), shuffled.loc[d.pid].to_numpy()),
                   "average person's weights": (np.tile(mean_w, (n, 1)),) * 2,
                   "equal weights": (np.full((n, 6), 1 / 6),) * 2}
        both = lambda i: np.concatenate([i, i + n])
        rows = []
        for s, b in base.items():
            sat = {k: satisfaction(p, d, s, w) for k, w in weights.items()}
            sa, sb = sat["own stated weights"]
            m = mutual(sa, sb)
            alone = {"similarity": similarity, "satisfaction: woman's only": sa[:, None], "satisfaction: man's only": sb[:, None],
                     "satisfaction: mutual": m, "satisfaction + similarity": np.column_stack([m, similarity])}
            rows += [dict(part="alone", scenario=s, features=f, **ev.fit_score(logistic(), x, y, tr, te)) for f, x in alone.items()]
            added = {"baseline": b, "+ similarity": np.column_stack([b, similarity]), "+ satisfaction": np.column_stack([b, m]),
                     "+ both": np.column_stack([b, m, similarity])}
            rows += [dict(part="added", scenario=s, features=f, **ev.fit_score(logistic(), x, y, tr, te)) for f, x in added.items()]
            rows += [dict(part="weights", scenario=s, features=f, **ev.fit_score(logistic(), mutual(*v), y, tr, te)) for f, v in sat.items()]
            # Directional: each person's own yes/no decision.
            own, partner = np.concatenate([sa, sb]), np.concatenate([sb, sa])
            sim2 = np.vstack([similarity, similarity])
            direc = {"similarity": sim2, "my preferences satisfied": own[:, None], "partner's preferences satisfied": partner[:, None],
                     "both directions": np.column_stack([own, partner])}
            rows += [dict(part="decision", scenario=s, features=f, **ev.fit_score(logistic(), x, decisions, both(tr), both(te)))
                     for f, x in direc.items()]
        return rows

    r = ev.run_splits(worker, d.wave)
    s = ev.summarize(r, ["part", "scenario", "features"])
    c = pd.concat([ev.compare(r[r.part == part], "features", ref, by=["part", "scenario"]) for part, ref in
                   (("alone", "similarity"), ("added", "baseline"), ("weights", "own stated weights"), ("decision", "similarity"))])
    for df, name in ((r, "fold_results"), (s, "summary"), (c, "comparisons")):
        ev.save(df, out, name)
    ev.plot_differences(c[c.part == "alone"], "features", out, "satisfaction_vs_similarity",
                        "Predicting matches: satisfied preferences vs similar preferences")
    ev.plot_differences(c[c.part == "weights"], "features", out, "whose_weights",
                        "Do a person's own stated weights matter?")
    ev.show("Performance", s[["part", "scenario", "features", "average_precision_mean", "average_precision_std", "roc_auc_mean"]])
    ev.show("Comparisons", c[c.metric == "average_precision"])


if __name__ == "__main__":
    main()
