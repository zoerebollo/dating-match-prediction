"""Test 09 - Do different types of people follow different mechanisms of attraction?

Attraction is one person's decision, so the experts model P(yes | person, partner) and
are weighted by the decision-maker's own membership probabilities. A match needs two
yeses, so P(match) is the product of the two sides.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import evaluation as ev
from src.clustering import fit_gmm, fold_space, preference_space
from src.features import base_features
from src.models import logistic
from src.preprocessing import PREFS, SEED, SELF, TRAIT_NAMES, TRAITS, load_data, to_directional

KS = (2, 3, 4)
N_PERM = 5      # shuffled-membership controls per split
N_BOOT = 500


def person_features(p, q, scenario):
    """What the decision-maker knows, seen from their side."""
    me, partner = p.loc[q.iid].reset_index(drop=True), p.loc[q.pid].reset_index(drop=True)
    x = pd.DataFrame({"male": q.male, "age_difference": partner.age - me.age, "interest_corr": q.int_corr})
    x[["partner_" + c for c in SELF]] = partner[SELF]
    x[["my_" + c for c in PREFS]] = me[PREFS]
    if scenario == "post":
        x[TRAITS] = q[TRAITS]
    return x.to_numpy(float)


def experts(x, y, r, tr, te):
    """One logistic model per component, each date weighted by its membership; mixed by membership."""
    fits = [logistic().fit(x[tr], y[tr], sample_weight=r[tr, k]) for k in range(r.shape[1])]
    return sum(r[te, k] * m.predict_proba(x[te])[:, 1] for k, m in enumerate(fits))


def partially_pooled(x, y, r, tr, te):
    """Shared coefficients plus L2-shrunk deviations per component."""
    z = np.column_stack([x] + [r[:, [k]] * np.column_stack([np.ones(len(x)), x]) for k in range(r.shape[1])])
    return logistic(C=.1).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]


def coefficients(p, q, out):
    """Expert coefficients on all data for k=2, with event-bootstrap intervals (descriptive)."""
    x0 = preference_space(p[PREFS])
    g = fit_gmm(x0, 2, "full", 1e-2)
    order = np.argsort(-(g.predict_proba(x0).T @ p[PREFS[0]] / g.predict_proba(x0).sum(0)))
    resp = g.predict_proba(x0)[:, order]
    prof = pd.DataFrame(resp.T @ p[PREFS].to_numpy() / resp.sum(0)[:, None], columns=TRAITS)
    prof.insert(0, "share", resp.mean(0))
    ev.save(prof, out, "component_profiles")
    r = pd.DataFrame(resp, index=p.index).loc[q.iid].to_numpy()
    x = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(q[TRAITS])
    y, waves = q.dec.to_numpy(), q.wave.to_numpy()
    rows_of = {w: np.flatnonzero(waves == w) for w in np.unique(waves)}

    def fit(idx):
        return np.array([logistic().fit(x[idx], y[idx], sample_weight=r[idx, k]).coef_[0] for k in range(2)])

    def boot(seed):
        ws = np.random.default_rng(seed).choice(list(rows_of), len(rows_of))
        return fit(np.concatenate([rows_of[w] for w in ws]))

    est, b = fit(np.arange(len(y))), np.array(Parallel(n_jobs=ev.N_JOBS)(delayed(boot)(s) for s in range(N_BOOT)))
    lo, hi = np.quantile(b, [.025, .975], axis=0)
    diff = b[:, 0] - b[:, 1]
    tab = pd.DataFrame({"trait": TRAIT_NAMES, "component_1": est[0], "c1_low": lo[0], "c1_high": hi[0], "component_2": est[1],
                        "c2_low": lo[1], "c2_high": hi[1], "difference": est[0] - est[1],
                        "difference_low": np.quantile(diff, .025, axis=0), "difference_high": np.quantile(diff, .975, axis=0)})
    ev.save(tab, out, "expert_coefficients")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, (color, off) in enumerate(((ev.BLUE, -.12), (ev.ORANGE, .12))):
        ev.dot_ci(ax, TRAIT_NAMES, est[k], lo[k], hi[k], color, off,
                  f"Component {k + 1} ({prof.share[k]:.0%} of people, states {prof.attr[k]:.0%} attractiveness)")
    ev.reference_line(ax, 0, None)
    ax.set_xlabel("Effect of a one-SD higher rating on the log-odds of saying yes")
    ax.set_title("What drives yes decisions within each preference component", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=7.5)
    ev.savefig(fig, out, "expert_coefficients")
    return prof, tab


def main():
    out = ev.result_dir(9)
    p, d = load_data()
    q, n = to_directional(d), len(d)
    dec, match, base = q.dec.to_numpy(), d.match.to_numpy(), base_features(p, d)
    raw = {s: person_features(p, q, s) for s in ("pre", "post")}
    prof, coef = coefficients(p, q, out)

    def worker(tr, te):
        rng = np.random.default_rng([SEED, int(te.sum())])
        z, mask = fold_space(p, d, tr)
        tr2, te2 = np.concatenate([tr, tr + n]), np.concatenate([te, te + n])
        member = {k: pd.DataFrame(fit_gmm(z[mask], k, "full", 1e-2).predict_proba(z), index=p.index) for k in KS}
        rows = []
        for s, x in raw.items():
            x = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(x[tr2]).transform(x)

            def add(model, prob, **kw):
                both = prob[:len(te)] * prob[len(te):]
                rows.append(dict(scenario=s, model=model, target="decision", **ev.metrics(dec[te2], prob), **kw))
                rows.append(dict(scenario=s, model=model, target="match", **ev.metrics(match[te], both), **kw))

            add("one global model", logistic().fit(x[tr2], dec[tr2]).predict_proba(x[te2])[:, 1])
            rows.append(dict(scenario=s, model="direct match model (test 01)", target="match",
                             **{k: v for k, v in ev.fit_score(logistic(), base[s], match, tr, te).items() if k in ("average_precision", "roc_auc")}))
            for k, m in member.items():
                r = m.loc[q.iid].to_numpy()
                add(f"experts, k={k}", experts(x, dec, r, tr2, te2))
                add(f"partially pooled, k={k}", partially_pooled(x, dec, r, tr2, te2))
                # Control: real membership vectors handed to the wrong people.
                fake = [pd.DataFrame(m.to_numpy()[rng.permutation(len(m))], index=m.index).loc[q.iid].to_numpy() for _ in range(N_PERM)]
                start = len(rows)
                for f in fake:
                    add(f"experts, k={k}, shuffled", experts(x, dec, f, tr2, te2))
                extra = pd.DataFrame(rows[start:])
                del rows[start:]
                rows.extend(extra.groupby(["scenario", "model", "target"], as_index=False).mean().to_dict("records"))
        return rows

    r = ev.run_splits(worker, d.wave)
    s = ev.summarize(r, ["scenario", "target", "model"])
    c = ev.compare(r, "model", "one global model", by=["scenario", "target"])
    sh = pd.concat([ev.compare(r[r.model.isin([f"experts, k={k}", f"experts, k={k}, shuffled"])], "model",
                               f"experts, k={k}, shuffled", by=["scenario", "target"]) for k in KS])
    for df, name in ((r, "fold_results"), (s, "summary"), (c, "vs_global_model"), (sh, "vs_shuffled_memberships")):
        ev.save(df, out, name)
    ev.plot_differences(c[c.target == "match"], "model", out, "experts_vs_global", "Specialized models vs one global model, predicting matches")
    ev.show("Component profiles", prof)
    ev.show("Expert coefficients", coef)
    ev.show("Performance", s)
    ev.show("Versus one global model", c[c.metric == "average_precision"])
    ev.show("Versus shuffled memberships", sh[sh.metric == "average_precision"])


if __name__ == "__main__":
    main()
