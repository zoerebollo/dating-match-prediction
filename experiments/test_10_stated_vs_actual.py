"""Test 10 - Do people actually know what they find attractive?

Stated: the points a person allotted to each trait before the event.
Actual: how strongly their yes/no decisions track their ratings of partners on it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, spearmanr

from src import evaluation as ev
from src.features import weighted_mean
from src.models import logistic
from src.preprocessing import PREFS, SEED, TRAIT_NAMES, TRAITS, load_data, make_model, to_directional

N_BOOT = 1000


def prepare(p, d):
    """Decisions with stated weights, within-person centered ratings and the consensus on the partner."""
    q = to_directional(d)
    w = p.loc[q.iid, PREFS].to_numpy()
    q[["w_" + t for t in TRAITS]] = w
    # Centering removes generous/harsh raters: what matters is who a person rated above their own average.
    c = q[TRAITS] - q.groupby("iid")[TRAITS].transform("mean")
    q[["c_" + t for t in TRAITS]] = (c / c.std()).fillna(0)
    # Consensus: mean rating the partner got from everybody else, free of this rater's halo effect.
    g = q.groupby("pid")[TRAITS]
    others = (g.transform("sum") - q[TRAITS].fillna(0)) / (g.transform("count") - q[TRAITS].notna()).replace(0, np.nan)
    others = others - others.groupby(q.iid).transform("mean")
    q[["o_" + t for t in TRAITS]] = (others / others.std()).fillna(0)
    q["yes_rate"] = q.groupby("iid").dec.transform("mean")
    return q


def pooled_importance(q, prefix):
    """Standardized coefficients of the six traits, controlling for the person's overall yes rate."""
    x = np.column_stack([q[[prefix + t for t in TRAITS]], np.log((q.yes_rate + .05) / (1.05 - q.yes_rate))])
    return logistic(C=10).fit(x, q.dec).coef_[0][:6]


def moderation(q):
    """Interaction of own stated weight and rating: do people who say a trait matters respond to it more?"""
    w = q[["w_" + t for t in TRAITS]].to_numpy()
    x = q[["c_" + t for t in TRAITS]].to_numpy()
    w = (w - w.mean(0)) / w.std(0)
    z = np.column_stack([x, x * w, w, np.log((q.yes_rate + .05) / (1.05 - q.yes_rate))])
    return logistic(C=10).fit(z, q.dec).coef_[0][6:12]


def trait_correlation(g, t):
    g = g[[t, "dec"]].dropna()
    return g[t].corr(g.dec) if g[t].nunique() > 1 and g.dec.nunique() > 1 else np.nan


def individual_importance(q, min_dates=8):
    """Per person: correlation of their decisions with their rating of each trait."""
    rows = []
    for i, g in q.groupby("iid"):
        if len(g) < min_dates or g.dec.nunique() < 2:
            continue
        rows.append(dict(iid=i, wave=g.wave.iloc[0], male=g.male.iloc[0], dates=len(g),
                         **{"r_" + t: trait_correlation(g, t) for t in TRAITS}, **{"w_" + t: g["w_" + t].iloc[0] for t in TRAITS}))
    return pd.DataFrame(rows)


def awareness(ind):
    """Across people: does the stated weight agree with the revealed one, per trait? Plus the
    within-person rank agreement across the six traits."""
    per_trait = [spearmanr(ind["w_" + t], ind["r_" + t], nan_policy="omit").statistic for t in TRAITS]
    full = ind.dropna()
    w = rankdata(full[["w_" + t for t in TRAITS]], axis=1)
    r = rankdata(full[["r_" + t for t in TRAITS]], axis=1)
    ok = w.std(1) > 0
    w, r = w[ok] - 3.5, r[ok] - 3.5
    within = (w * r).sum(1) / np.sqrt((w ** 2).sum(1) * (r ** 2).sum(1))
    # Same agreement with a random other person's stated weights: what shared averages alone produce.
    n = len(w)
    cross = (r / np.linalg.norm(r, axis=1, keepdims=True)) @ (w / np.linalg.norm(w, axis=1, keepdims=True)).T
    return np.array(per_trait + [within.mean(), (cross.sum() - np.trace(cross)) / (n * (n - 1))])


def bootstrap(q, stat):
    """Resample whole events, relabeling repeats so people stay distinct."""
    parts = {w: g for w, g in q.groupby("wave")}

    def one(seed):
        ws = np.random.default_rng([SEED, seed]).choice(list(parts), len(parts))
        return stat(pd.concat([parts[w].assign(iid=parts[w].iid + 10_000 * j) for j, w in enumerate(ws)], ignore_index=True))

    return np.array(Parallel(n_jobs=ev.N_JOBS)(delayed(one)(s) for s in range(N_BOOT)))


def table(names, est, boot, **kw):
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    return pd.DataFrame({**kw, "quantity": names, "estimate": est, "ci_low": lo, "ci_high": hi})


def main():
    out = ev.result_dir(10)
    p, d = load_data()
    q = prepare(p, d)

    imp = []
    for who, sub in (("everyone", q), ("women", q[q.male == 0]), ("men", q[q.male == 1])):
        stated = p.loc[sub.iid.unique(), PREFS].mean().to_numpy()
        for kind, prefix in (("own ratings", "c_"), ("others' consensus", "o_")):
            est = pooled_importance(sub, prefix)
            t = table(TRAIT_NAMES, est, bootstrap(sub, lambda s, f=prefix: pooled_importance(s, f)), group=who, ratings=kind)
            t["stated_weight"] = stated
            t["stated_rank"], t["actual_rank"] = (rankdata(-v) for v in (stated, est))
            imp.append(t)
    imp = pd.concat(imp)
    ev.save(imp, out, "stated_vs_revealed")

    mod = table(TRAIT_NAMES, moderation(q), bootstrap(q, moderation))
    ev.save(mod, out, "does_stated_weight_moderate")
    ind = individual_importance(q)
    names = TRAIT_NAMES + ["Within-person rank agreement", "  same, with a random other person's weights"]
    aware = table(names, awareness(ind), bootstrap(ind, awareness), people=len(ind))
    ev.save(aware, out, "individual_self_knowledge")

    # Can a decision be predicted from what people say they want? Weights are applied to their own ratings.
    x = q[TRAITS].to_numpy()

    def worker(tr, te):
        n = len(d)
        tr2, te2 = np.concatenate([tr, tr + n]), np.concatenate([te, te + n])
        dec = q.dec.to_numpy()
        w = q[["w_" + t for t in TRAITS]].to_numpy()
        people = q.iloc[tr2].drop_duplicates("iid")[["w_" + t for t in TRAITS]].mean().to_numpy()
        rev = np.maximum(make_model(logistic()).fit(x[tr2], dec[tr2])[-1].coef_[0], 0)
        rev = rev / rev.sum()
        tile = lambda v: np.tile(v, (len(q), 1))
        scores = {"own stated weights": w, "average stated weights": tile(people), "equal weights": tile(np.full(6, 1 / 6)),
                  "revealed weights (learned)": tile(rev), "attractiveness rating only": tile(np.eye(6)[0])}
        return [dict(weights=k, **ev.fit_score(logistic(), weighted_mean(v, x)[:, None], dec, tr2, te2)) for k, v in scores.items()]

    r = ev.run_splits(worker, d.wave)
    s, c = ev.summarize(r, ["weights"]), ev.compare(r, "weights", "own stated weights")
    for df, name in ((r, "fold_results"), (s, "prediction_summary"), (c, "prediction_vs_stated")):
        ev.save(df, out, name)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for (who, color, off) in (("women", ev.BLUE, -.12), ("men", ev.ORANGE, .12)):
        g = imp[(imp.group == who) & (imp.ratings == "own ratings")]
        axes[0].plot(g.stated_weight * 100, np.arange(6) + off, "o", ms=7, color=color, mec="white", mew=1.2, label=who.capitalize())
        ev.dot_ci(axes[1], TRAIT_NAMES, g.estimate, g.ci_low, g.ci_high, color, off)
    axes[0].set(title="What they say", xlabel="Average points out of 100", xlim=(0, None))
    axes[0].grid(axis="y", visible=False)
    axes[0].legend(loc="lower right")
    axes[1].set(title="What their decisions show", xlabel="Effect of a one-SD higher rating on log-odds of yes (95% interval)")
    ev.reference_line(axes[1], 0, None)
    ev.savefig(fig, out, "stated_vs_revealed")

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    g = aware.iloc[:6]
    ev.dot_ci(ax, g.quantity, g.estimate, g.ci_low, g.ci_high)
    ev.reference_line(ax, 0, None)
    ax.set_title("Do people who say a trait matters act on it more?")
    ax.set_xlabel("Rank correlation of stated and revealed importance across people (95% interval)")
    ev.savefig(fig, out, "individual_self_knowledge")
    ev.show("Stated vs revealed importance", imp)
    ev.show("Moderation by stated weight", mod)
    ev.show("Individual self-knowledge", aware)
    ev.show("Predicting decisions", s[["weights", "average_precision_mean", "roc_auc_mean"]])
    ev.show("Versus own stated weights", c)


if __name__ == "__main__":
    main()
