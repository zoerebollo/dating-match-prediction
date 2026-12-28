"""Grouped cross-validation, metrics, paired comparisons and output helpers."""
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold

from src.preprocessing import ROOT, SEED, make_model

N_SPLITS, N_REPEATS = 5, 5
N_JOBS = int(os.environ.get("N_JOBS", -1))

# NumPy with Apple's Accelerate raises false floating-point warnings in matmul on finite
# inputs. The environment variable passes the same filter on to the worker processes.
_FALSE_ALARMS = [f"{w} encountered in matmul" for w in ("divide by zero", "overflow", "invalid value")]
for _w in _FALSE_ALARMS:
    warnings.filterwarnings("ignore", message=_w, category=RuntimeWarning)
os.environ["PYTHONWARNINGS"] = ",".join(f"ignore:{w}:RuntimeWarning" for w in _FALSE_ALARMS)
METRICS = ["average_precision", "roc_auc", "f1", "precision", "recall"]

# Reference palette (validated for color-vision deficiency in this order).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": .8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 2})


# ---------------------------------------------------------------- resampling
def outer_splits(groups, repeats=N_REPEATS):
    """Five-fold CV grouped by event, repeated. Repeat 0 is the initial code's partition."""
    out = []
    for r in range(repeats):
        cv = GroupKFold(N_SPLITS) if r == 0 else GroupKFold(N_SPLITS, shuffle=True, random_state=SEED + r)
        out += [(r, f, tr, te) for f, (tr, te) in enumerate(cv.split(groups, groups=groups), 1)]
    return out


def run_splits(worker, groups, repeats=N_REPEATS):
    """Run worker(tr, te) -> list of dicts on each split, in parallel; returns a long table."""
    splits = outer_splits(groups, repeats)
    done = Parallel(n_jobs=N_JOBS)(delayed(worker)(tr, te) for _, _, tr, te in splits)
    return pd.DataFrame([dict(repeat=r, fold=f, **row) for (r, f, _, _), rows in zip(splits, done) for row in rows])


# ---------------------------------------------------------------- metrics
def scores_of(model, x):
    return model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:, 1]


def metrics(y, score, pred=None):
    out = {"average_precision": average_precision_score(y, score), "roc_auc": roc_auc_score(y, score)}
    if pred is not None:
        out.update(f1=f1_score(y, pred, zero_division=0), precision=precision_score(y, pred, zero_division=0),
                   recall=recall_score(y, pred, zero_division=0))
    return out


def fit_score(estimator, x, y, tr, te):
    x = np.asarray(x, float)
    model = make_model(clone(estimator)).fit(x[tr], y[tr])
    return metrics(y[te], scores_of(model, x[te]), model.predict(x[te]))


def summarize(r, keys):
    """Mean and SD over folds."""
    cols = [m for m in METRICS if m in r]
    s = r.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    return s.reset_index()


def corrected_ci(diff, level=.95):
    """Nadeau-Bengio corrected resampled t interval for paired per-split differences.

    Repeated CV splits overlap, so the naive standard error is far too small; the
    variance is inflated by the test/train size ratio (1/4 for five folds).
    """
    diff = np.asarray(diff, float)
    n, m = len(diff), diff.mean()
    se = np.sqrt(diff.var(ddof=1) * (1 / n + 1 / (N_SPLITS - 1)))
    if se == 0:
        return m, m, m, 1.0
    h = stats.t.ppf((1 + level) / 2, n - 1) * se
    return m, m - h, m + h, 2 * stats.t.sf(abs(m / se), n - 1)


def compare(r, column, reference, by=(), metrics=("average_precision", "roc_auc")):
    """Paired difference of every level of `column` from `reference`, within `by`."""
    by = list(by)
    rows = []
    for key, g in (r.groupby(by, sort=False) if by else [((), r)]):
        for metric in metrics:
            w = g.pivot(index=["repeat", "fold"], columns=column, values=metric)[g[column].unique()]
            ref = reference if reference in w else None
            for level in w.columns.drop(ref) if ref else []:
                diff = w[level] - w[ref]
                m, lo, hi, pv = corrected_ci(diff)
                rows.append({**dict(zip(by, key)), column: level, "reference": ref, "metric": metric, "difference": m,
                             "ci_low": lo, "ci_high": hi, "p_value": pv, "splits_better": (diff > 0).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- output
def result_dir(number):
    out = ROOT / "results" / f"test_{number:02d}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save(df, out, name):
    df.to_csv(Path(out) / f"{name}.csv", index=False, float_format="%.5g")


def show(title, df):
    print(f"\n{title}\n{df.round(3).to_string(index=False)}", flush=True)


def savefig(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / f"{name}.png")
    plt.close(fig)


def dot_ci(ax, labels, mid, lo, hi, color=BLUE, offset=0, label=None):
    """Horizontal dots with intervals, first label on top."""
    y = np.arange(len(labels)) + offset
    mid, lo, hi = map(np.asarray, (mid, lo, hi))
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.plot(mid, y, "o", ms=7, color=color, mec="white", mew=1.2, label=label)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.grid(axis="y", visible=False)


def reference_line(ax, value, text, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(value, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    if text and axis == "x":
        ax.annotate(text, (value, 1), xycoords=("data", "axes fraction"), xytext=(3, 1), textcoords="offset points",
                    fontsize=7.5, color=MUTED, va="bottom")
    elif text:
        ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                    fontsize=7.5, color=MUTED, ha="right")


def plot_differences(cmp, column, out, name, title, metric="average_precision", panel="scenario"):
    """Paired differences with corrected 95% intervals, one panel per scenario."""
    cmp = cmp[cmp.metric == metric]
    panels = list(cmp[panel].unique()) if panel else [None]
    # Panels share one y axis but may lack some levels, so rows are placed by name, never by order.
    levels = list(max((cmp[cmp[panel] == v] if panel else cmp for v in panels), key=len)[column])
    levels += [v for v in cmp[column].unique() if v not in levels]
    n = len(levels)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels) + 1.2, .32 * n + 1.5), sharey=True, squeeze=False)
    for ax, v in zip(axes[0], panels):
        g = cmp[cmp[panel] == v] if panel else cmp
        g = g.set_index(column).reindex(levels)
        dot_ci(ax, levels, g.difference, g.ci_low, g.ci_high)
        reference_line(ax, 0, None)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.set_title({"pre": "Pre-date", "post": "Post-date"}.get(v, v or ""))
        ax.set_xlabel(f"Difference in {metric.replace('_', ' ')} vs {g.reference.dropna().iloc[0]}")
    fig.suptitle(title, x=.01, ha="left", fontweight="bold", fontsize=11)
    savefig(fig, out, name)
