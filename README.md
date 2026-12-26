# The Mathematics of Attraction

Can latent dating preference groups improve mutual match prediction?

## Run in VS Code

Use Python 3.10+ and open this folder. Put your original `Speed Dating Data.csv` here (not included). In the terminal:

```sh
python -m venv .venv
```

Activate: macOS/Linux `source .venv/bin/activate`; Windows PowerShell `.venv\Scripts\Activate.ps1`. Select the virtual environment in VS Code.

```sh
python -m pip install -r requirements.txt
python main.py
```

Or `python main.py --data "/path/to/Speed Dating Data.csv" --out results`.

## Experiments

- A: dummy, logistic regression (L2, L1, balanced), linear and RBF SVM (including balanced RBF).
- B: hierarchical clustering, 2–6 groups, Ward/average/complete linkage; select by training silhouette. New participants assigned to nearest training centroid. DBSCAN is exploratory only (noise and silhouette reported).
- D: Gaussian mixtures fitted by EM, 2–6 components, diagonal/full covariance, five initializations; select by BIC or AIC. Compare hard GMM assignments with soft probabilities from the same BIC model.
- Both logistic and RBF classifiers are compared with baseline, compatibility, hard, soft, gmm_hard, soft_aic and soft_compatibility features.
- Pre-date features use age, interests, stated preferences and self-ratings; post-date adds mutual impressions. Compatibility is a weighted partner rating, using self-ratings as a pre-date proxy and actual impressions after dates. Missing ratings are omitted from the weighted average and weights renormalized.

## Evaluation and limitations

Five-fold GroupKFold by event (wave). All fitted preprocessing, clustering and classifiers use training waves only. One row per date, with symmetric pair features. Exclude waves 6–9 because the questionnaire uses a different scale, and participants missing complete preferences. Normalize the remaining preferences and use five orthonormal contrasts for clustering. Decisions and follow-up outcomes are never predictors. No race or religion features are used.

`results/summary.csv` reports mean and standard deviation across folds; average precision is the primary ranking metric (a discrete summary of precision-recall, not trapezoidal PR-AUC). SVM uses decision scores, not calibrated probabilities. Default decision thresholds are used for F1. The comparisons are exploratory: reserve untouched events or use nested grouped validation before claiming a final selected model's generalization performance. Cluster numbers are arbitrary and not aligned across folds. GMM candidates start at two components, so this does not establish that multiple groups are necessary. Hierarchical centroid assignment is an approximation. Post-date impressions are recorded alongside decisions, so post-date results are retrospective rather than a deployable pre-date prediction. The dataset measures immediate mutual interest, not relationship success.

Outputs: fold_results.csv, summary.csv, clustering_diagnostics.csv, cluster_profiles.csv (first training fold), dendrogram.png and tsne.png (first training fold). t-SNE is visualization only.

## Extend

Try a one-component GMM null model, tune C/gamma with inner grouped CV, compare preference-only and physical-only features, plot precision-recall curves, and assess cluster stability across seeds. Do not select hyperparameters on outer test folds. Check dataset redistribution terms before uploading raw data publicly.
