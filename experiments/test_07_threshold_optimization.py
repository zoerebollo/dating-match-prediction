"""Test 07 - Can more genuine matches be found without sacrificing too much precision?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import GroupKFold

from src import evaluation as ev
from src.features import base_features
from src.models import baseline_models
from src.preprocessing import load_data, make_model

MODELS = ["logistic", "logistic_balanced", "RBF_balanced"]
MIN_PRECISION = .5


def choose_thresholds(y, score):
    """Pick thresholds from out-of-fold training scores."""
    prec, rec, thr = precision_recall_curve(y, score)
    prec, rec = prec[:-1], rec[:-1]
    f = lambda b: (1 + b * b) * prec * rec / np.maximum(b * b * prec + rec, 1e-12)
    ok = prec >= MIN_PRECISION
    return {"maximize F1": thr[f(1).argmax()], "maximize F2 (favors recall)": thr[f(2).argmax()],
            f"precision ≥ {MIN_PRECISION}": thr[np.where(ok, rec, -1).argmax()] if ok.any() else thr[prec.argmax()]}


def main():
    out = ev.result_dir(7)
    p, d = load_data()
    base, y, waves = base_features(p, d), d.match.to_numpy(), d.wave.to_numpy()

    def worker(tr, te):
        rows = []
        for s, x in base.items():
            x = x.to_numpy()
            for name in MODELS:
                est = baseline_models()[name]
                fit = lambda idx: make_model(clone(est)).fit(x[idx], y[idx])
                score = lambda m, i: m.predict_proba(x[i])[:, 1] if hasattr(m, "predict_proba") else m.decision_function(x[i])
                oof = np.empty(len(tr))
                for a, b in GroupKFold(4).split(tr, groups=waves[tr]):
                    oof[b] = score(fit(tr[a]), tr[b])
                model = fit(tr)
                test = score(model, te)
                rules = {"default": .5 if hasattr(model, "predict_proba") else 0., **choose_thresholds(y[tr], oof)}
                for rule, t in rules.items():
                    pred = (test >= t).astype(int)
                    tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
                    rows.append(dict(scenario=s, model=name, rule=rule, threshold=t, flagged_share=pred.mean(), tp=tp, fp=fp, fn=fn,
                                     tn=tn, **ev.metrics(y[te], test, pred), scores=test, labels=y[te]))
        return rows

    r = ev.run_splits(worker, d.wave)
    curves = r[(r.repeat == 0) & (r.rule == "default")]
    counts = r[r.repeat == 0].groupby(["scenario", "model", "rule"], sort=False)[["tp", "fp", "fn", "tn"]].sum().reset_index()
    counts["precision"] = counts.tp / (counts.tp + counts.fp)
    counts["recall"] = counts.tp / (counts.tp + counts.fn)
    r = r.drop(columns=["scores", "labels"])
    s = ev.summarize(r, ["scenario", "model", "rule"])
    s["flagged_share"] = r.groupby(["scenario", "model", "rule"], sort=False).flagged_share.mean().to_numpy()
    s["threshold_std"] = r.groupby(["scenario", "model", "rule"], sort=False).threshold.std().to_numpy()
    c = ev.compare(r, "rule", "default", by=["scenario", "model"], metrics=("f1", "precision", "recall"))
    for df, name in ((r, "fold_results"), (s, "summary"), (counts, "confusion_counts"), (c, "vs_default")):
        ev.save(df, out, name)

    # Curves pool the five test folds of the first partition (every date appears once).
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6))
    for row, (sc, title) in zip(axes, (("pre", "Pre-date"), ("post", "Post-date"))):
        for name, color in zip(MODELS, (ev.BLUE, ev.ORANGE, ev.AQUA)):
            g = curves[(curves.scenario == sc) & (curves.model == name)]
            t, z = np.concatenate(g.labels.tolist()), np.concatenate(g.scores.tolist())
            fpr, tpr, _ = roc_curve(t, z)
            pr, re, _ = precision_recall_curve(t, z)
            row[0].plot(fpr, tpr, color=color, label=name)
            row[1].plot(re[re > .02], pr[re > .02], color=color, label=name)
        row[0].plot([0, 1], [0, 1], color=ev.MUTED, lw=1.5, ls=(0, (4, 3)))
        ev.reference_line(row[1], y.mean(), f"match rate {y.mean():.2f}", axis="y")
        row[0].set(title=f"{title}: ROC", xlabel="False positive rate", ylabel="True positive rate")
        row[1].set(title=f"{title}: precision-recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1))
    axes[0, 0].legend()
    ev.savefig(fig, out, "roc_and_pr_curves")

    g = counts[(counts.scenario == "post") & (counts.model == "logistic")]
    fig, axes = plt.subplots(1, len(g), figsize=(3 * len(g), 3))
    for ax, (_, q) in zip(axes, g.iterrows()):
        m = np.array([[q.tn, q.fp], [q.fn, q.tp]], float)
        ax.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = m[i, j] / m[i].sum()
                ax.text(j, i, f"{m[i, j]:.0f}\n{share:.0%}", ha="center", va="center", color="white" if share > .55 else ev.INK)
        ax.set_xticks([0, 1], ["No match", "Match"])
        ax.set_yticks([0, 1], ["No match", "Match"])
        ax.set(xlabel="Predicted", ylabel="Actual")
        ax.set_title(q.rule, fontsize=9)
        ax.grid(False)
    ev.savefig(fig, out, "confusion_matrices_post_logistic")
    ev.show("Performance by threshold rule", s[["scenario", "model", "rule", "f1_mean", "precision_mean", "recall_mean", "flagged_share", "threshold_std"]])
    ev.show("Confusion counts (first partition)", counts)
    ev.show("Change from default", c[c.metric == "f1"])


if __name__ == "__main__":
    main()
