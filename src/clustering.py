"""Latent preference groups: hierarchical clustering and Gaussian mixtures."""
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.cluster import AgglomerativeClustering
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.preprocessing import PREFS, SEED

LINKAGES = ["ward", "average", "complete"]


def preference_space(prefs, train=None):
    """Five orthonormal contrasts (removes the sum-to-one constraint), scaled on `train`."""
    x = np.asarray(prefs) @ helmert(6).T
    train = np.ones(len(x), bool) if train is None else train
    return StandardScaler().fit(x[train]).transform(x)


def fit_gmm(x, k, cov="full", reg=1e-4, n_init=5, seed=SEED, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianMixture(k, covariance_type=cov, reg_covar=reg, n_init=n_init, random_state=seed, **kw).fit(x)


def select_gmm(x, ks=range(2, 7), covs=("diag", "full"), **kw):
    """Fit the grid once; return the BIC-best and AIC-best converged models."""
    models = [m for k in ks for c in covs if (m := fit_gmm(x, k, c, **kw)).converged_]
    return min(models, key=lambda m: m.bic(x)), min(models, key=lambda m: m.aic(x))


def hard_clusters(x, train, k, linkage):
    """Cluster training people; assign everyone else to the nearest training centroid."""
    lab = AgglomerativeClustering(k, linkage=linkage).fit_predict(x[train])
    centers = np.array([x[train][lab == j].mean(axis=0) for j in range(k)])
    out = ((x[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
    out[train] = lab
    return out, silhouette_score(x[train], lab)


def one_hot(labels, k, index):
    return pd.DataFrame(np.eye(k)[labels], index=index)


def train_mask(p, d, tr):
    """Participants whose event is in the training folds."""
    return p.wave.isin(d.wave.iloc[tr].unique()).to_numpy()


def fold_space(p, d, tr):
    mask = train_mask(p, d, tr)
    return preference_space(p[PREFS], mask), mask


def original_memberships(p, d, tr):
    """The four membership encodings of the initial code, fitted on training events only."""
    x, mask = fold_space(p, d, tr)
    bic, aic = select_gmm(x[mask])
    hard = [(*hard_clusters(x, mask, k, l), k) for k in range(2, 7) for l in LINKAGES]
    lab, _, k = max(hard, key=lambda z: z[1])
    soft = bic.predict_proba(x)
    return {
        "hard": one_hot(lab, k, p.index),
        "soft": pd.DataFrame(soft, index=p.index),
        "gmm_hard": one_hot(soft.argmax(1), bic.n_components, p.index),
        "soft_aic": pd.DataFrame(aic.predict_proba(x), index=p.index),
    }
