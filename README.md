# The Mathematics of Attraction

Can latent dating preference groups improve mutual match prediction?

Ten experiments on the Columbia speed-dating data. Findings are in [experiment_log.md](experiment_log.md).

## Run

Put `Speed Dating Data.csv` in this folder (it is not included in the repository), then:

```sh
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python main.py                     # all ten experiments, several minutes
python main.py --tests 1 4 10      # some of them
python experiments/test_04_model_selection.py   # or one directly
```

`--data "/path/to/file.csv"` points to a dataset elsewhere. All CPU cores are used; set `N_JOBS=4` to limit that.
Each test overwrites its own tables (CSV) and figures (PNG) in `results/test_XX/`.

## Structure

| Path | Contents |
|---|---|
| `src/preprocessing.py` | Loading, filtering, normalizing preferences, imputation and scaling |
| `src/features.py` | Couple features, compatibility, preference similarity, cluster features |
| `src/clustering.py` | Hierarchical clustering, Gaussian mixtures, fold-safe memberships |
| `src/models.py` | Classifiers and tuning grids |
| `src/evaluation.py` | Grouped cross-validation, metrics, paired intervals, plots |
| `experiments/` | One script per research question |
| `results/original_run/` | Output of the initial single-file version |

## Method

- **Data.** 440 participants, 3,289 dates, 17 events, 16.5% of dates are matches. Events 6-9 are excluded because their questionnaire used another preference scale, as are participants without complete preferences. Preferences are normalized to sum to one. Race and religion are not used.
- **Two scenarios.** *Pre-date* features are age, interest correlation, stated preferences and self-ratings. *Post-date* adds the ratings partners gave each other. Those are recorded alongside the decisions, so post-date results explain decisions rather than forecast them.
- **Clustering space.** Five orthonormal contrasts of the six preferences, which removes the sum-to-one constraint.
- **Validation.** Five-fold cross-validation grouped by event, repeated five times (25 splits). Imputation, scaling, clustering, tuning and thresholds use training events only. The first repeat is the partition of the initial version.
- **Metric.** Average precision, whose chance level is the match rate. ROC AUC is reported too.
- **Comparisons.** Differences are paired by split, with Nadeau-Bengio corrected 95% intervals, because repeated splits overlap. They are not adjusted for the number of comparisons, so isolated borderline results deserve little weight.

## Limitations

There are only 17 events, so small effects cannot be detected. Folds differ in match rate. The data measure immediate mutual interest among graduate students in 2002-2004, not relationship success. Cluster numbers are arbitrary and not aligned across folds. Check the dataset's redistribution terms before uploading the raw data.
