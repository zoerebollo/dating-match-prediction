"""Test 04 - Is there evidence that multiple latent preference groups exist?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, spearmanr
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold

from src import evaluation as ev
from src.clustering import fit_gmm, fold_space, preference_space
from src.features import base_features, pair_clusters
from src.models import logistic
from src.preprocessing import PREFS, SEED, load_data

KS = range(1, 9)
COVS = ["spherical", "tied", "diag", "full"]
REGS = [1e-6, 1e-4, 1e-2, 1e-1]
N_NULL, N_BOOT = 60, 200


def grid_row(p, k, cov, reg):
    """Information criteria on everyone, and log-likelihood of people from unseen events."""
    x = preference_space(p[PREFS])
    g = fit_gmm(x, k, cov, reg, n_init=10)
    held = []
    for tr, te in GroupKFold(5).split(x, groups=p.wave):
        mask = np.isin(np.arange(len(x)), tr)
        z = preference_space(p[PREFS], mask)
        held.append(fit_gmm(z[tr], k, cov, reg).score(z[te]))
    eig = np.linalg.eigvalsh(g.covariances_) if cov == "full" else np.atleast_1d(g.covariances_)
    return dict(k=k, covariance=cov, reg_covar=reg, parameters=g._n_parameters(), aic=g.aic(x), bic=g.bic(x),
                heldout_loglik=np.mean(held), heldout_sd=np.std(held, ddof=1), converged=g.converged_,
                smallest_component=g.weights_.min(), smallest_variance=eig.min())


def stability_row(x, k, cov, reg):
    """Agreement between solutions from different single random initializations and from resampled people."""
    fits = [fit_gmm(x, k, cov, reg, n_init=1, seed=s, init_params="random_from_data") for s in range(20)]
    labs = [g.predict(x) for g in fits]
    pairs = [adjusted_rand_score(labs[i], labs[j]) for i in range(20) for j in range(i)]
    ref, rng, boot = fit_gmm(x, k, cov, reg, n_init=10).predict(x), np.random.default_rng(SEED), []
    for _ in range(20):
        half = rng.choice(len(x), len(x) // 2, replace=False)
        boot.append(adjusted_rand_score(ref, fit_gmm(x[half], k, cov, reg).predict(x)))
    return dict(k=k, covariance=cov, reg_covar=reg, ari_between_starts=np.mean(pairs), ari_half_samples=np.mean(boot),
                loglik_sd_between_starts=np.std([g.score(x) for g in fits]))


def one_group_people(p, rng, rounded):
    """Simulate people from ONE Gaussian in points space (0-100). With `rounded`, also apply what
    questionnaire respondents do: no negative points, multiples of five."""
    raw = p[PREFS].to_numpy() * 100
    z = rng.multivariate_normal(raw.mean(0), np.cov(raw.T), len(raw))
    if rounded:
        z = np.maximum(np.round(z / 5) * 5, 0)
        z = z / z.sum(1, keepdims=True) * 100
    return z / 100


def one_skewed_group(p, rng):
    """One group whose answers are as skewed as the real ones: a Gaussian copula with the
    observed marginal distributions and rank correlations. No subgroups by construction."""
    raw = p[PREFS].to_numpy()
    z = rng.multivariate_normal(np.zeros(6), 2 * np.sin(np.pi / 6 * spearmanr(raw).statistic), len(raw), check_valid="ignore")
    out = np.column_stack([np.quantile(raw[:, j], norm.cdf(z[:, j]), method="nearest") for j in range(6)])
    return out / out.sum(1, keepdims=True)


def simulate(p, kind, rng):
    return one_skewed_group(p, rng) if kind == "one skewed group" else one_group_people(p, rng, "rounded" in kind)


def bic_choice(prefs, reg):
    x = preference_space(prefs)
    return {cov: min(range(1, 7), key=lambda k: fit_gmm(x, k, cov, reg, n_init=3).bic(x)) for cov in ("diag", "full")}


def null_row(p, seed, kind, reg):
    rng = np.random.default_rng(seed)
    if kind == "real data, jittered":        # blur the multiples of five
        z = np.maximum(p[PREFS].to_numpy() + rng.uniform(-.025, .025, (len(p), 6)), 0)
        z /= z.sum(1, keepdims=True)
    else:
        z = simulate(p, kind, rng)
    return [dict(data=kind, reg_covar=reg, covariance=c, selected_k=k) for c, k in bic_choice(z, reg).items()]


def lrt(x):
    """Likelihood-ratio statistic of two full-covariance components against one."""
    return 2 * len(x) * (fit_gmm(x, 2, "full", 1e-2).score(x) - fit_gmm(x, 1, "full", 1e-2).score(x))


def boot_lrt(p, kind, seed):
    rng = np.random.default_rng(seed)
    return lrt(preference_space(simulate(p, kind, rng)))


def main():
    out = ev.result_dir(4)
    p, d = load_data()
    x, y, par = preference_space(p[PREFS]), d.match.to_numpy(), Parallel(n_jobs=ev.N_JOBS)

    grid = pd.DataFrame(par(delayed(grid_row)(p, k, c, r) for c in COVS for r in REGS for k in KS))
    ev.save(grid, out, "model_grid")
    best = pd.DataFrame([dict(reg_covar=r, criterion=n, **grid[grid.reg_covar == r].sort_values(col, ascending=asc)
                              .iloc[0][["k", "covariance", "aic", "bic", "heldout_loglik", "smallest_variance"]])
                         for r in REGS for n, col, asc in (("AIC", "aic", True), ("BIC", "bic", True),
                                                           ("held-out log-likelihood", "heldout_loglik", False))])
    ev.save(best, out, "selected_models")
    stab = pd.DataFrame(par(delayed(stability_row)(x, k, c, r) for c in ("diag", "full") for r in (1e-4, 1e-2) for k in range(2, 7)))
    ev.save(stab, out, "stability")

    null = pd.DataFrame(sum(par(delayed(null_row)(p, s, kind, r) for kind in
                                ("one group, exact answers", "one group, rounded answers", "one skewed group", "real data, jittered")
                                for r in (1e-4, 1e-2) for s in range(N_NULL)), []))
    real = pd.DataFrame([dict(data="real data", reg_covar=r, covariance=c, selected_k=k)
                         for r in (1e-4, 1e-2) for c, k in bic_choice(p[PREFS], r).items()])
    null = pd.concat([real, null]).groupby(["data", "reg_covar", "covariance"], sort=False).selected_k.agg(
        simulations="size", median_k="median", share_choosing_more_than_one=lambda k: (k > 1).mean()).reset_index()
    ev.save(null, out, "null_simulations")

    obs, boots = lrt(x), {}
    for kind in ("one group, exact answers", "one group, rounded answers", "one skewed group"):
        boots[kind] = np.array(par(delayed(boot_lrt)(p, kind, s) for s in range(N_BOOT)))
    tests = pd.DataFrame([dict(null=k, observed_statistic=obs, null_median=np.median(b),
                               null_95th=np.quantile(b, .95), p_value=(1 + (b >= obs).sum()) / (1 + len(b))) for k, b in boots.items()])
    ev.save(tests, out, "bootstrap_likelihood_ratio")

    base = base_features(p, d)

    def worker(tr, te):
        z, mask = fold_space(p, d, tr)
        rows = []
        for k in range(1, 7):
            m = pd.DataFrame(fit_gmm(z[mask], k, "full", 1e-2).predict_proba(z), index=p.index)
            for s, b in base.items():
                f = b if k == 1 else np.column_stack([b, pair_clusters(d, m)])
                rows.append(dict(scenario=s, components=f"k={k}", **ev.fit_score(logistic(), f, y, tr, te)))
        return rows

    r = ev.run_splits(worker, d.wave)
    c = ev.compare(r, "components", "k=1", by=["scenario"])
    ev.save(ev.summarize(r, ["scenario", "components"]), out, "downstream_summary")
    ev.save(c, out, "downstream_vs_one_component")
    ev.plot_differences(c, "components", out, "downstream_by_k", "Does the number of components matter for prediction?")

    for reg, name in ((1e-4, "weak regularization (1e-4)"), (1e-2, "stronger regularization (1e-2)")):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, col, t in zip(axes, ("aic", "bic", "heldout_loglik"),
                              ("AIC (lower is better)", "BIC (lower is better)", "Held-out log-likelihood (higher is better)")):
            for cov, color in zip(("tied", "diag", "full"), (ev.BLUE, ev.ORANGE, ev.AQUA)):
                g = grid[(grid.covariance == cov) & (grid.reg_covar == reg)]
                ax.plot(g.k, g[col], "o-", ms=5, color=color, label=cov)
            ax.set(title=t, xlabel="Components")
        axes[0].legend(title="Covariance")
        fig.suptitle(f"Model order selection, {name}", x=.01, ha="left", fontweight="bold")
        ev.savefig(fig, out, f"model_order_reg_{reg:g}")

    ev.show("Selected models", best)
    ev.show("Stability", stab)
    ev.show("BIC choice under null data", null)
    ev.show("One vs two components, parametric bootstrap", tests)
    ev.show("Downstream", c[c.metric == "average_precision"])


if __name__ == "__main__":
    main()
