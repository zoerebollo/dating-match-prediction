# Experiment log

Results of the run on 2026-12-28. AP is average precision, mean over 25 event-grouped splits; chance is 0.176.
Brackets are corrected 95% intervals for paired differences. See the README for the method.

## Summary

| # | Question | Answer |
|---|---|---|
| 01 | Can mutual attraction be predicted without latent preferences? | After the date, yes (AP 0.50). Before it, barely (AP 0.23). |
| 02 | Do hard preference groups improve predictions? | No |
| 03 | Are soft memberships more useful than hard ones? | No, they perform the same |
| 04 | Do multiple latent groups exist? | Preferences are not one Gaussian population, but only a two-way split is reproducible, and it does not help prediction |
| 05 | Is satisfying preferences more important than sharing them? | After the date, clearly. Before it, neither helps. |
| 06 | Are weak predictions caused by poor tuning? | No. Tuning helps the RBF SVM after the date, but does not rescue pre-date prediction. |
| 07 | Can we find more matches at acceptable precision? | After the date, yes: recall 31% to 61%, precision 61% to 44% |
| 08 | Which information contributes? | The ratings given during the date |
| 09 | Do different types follow different mechanisms? | No convincing evidence |
| 10 | Do people know what they find attractive? | Partly. They understate shared interests and overstate intelligence and sincerity. |

**Overall.** Latent preference groups do not improve match prediction, whichever way they are built or used.
What people state beforehand carries little information about whom they will match with; how they perceive each other on the date carries most of it.

## 01 Baseline classification

| Model | Pre-date AP | Pre-date AUC | Post-date AP | Post-date AUC |
|---|---|---|---|---|
| Dummy | 0.176 | 0.500 | 0.176 | 0.500 |
| Logistic, L2 | 0.229 | 0.561 | 0.495 | 0.815 |
| Logistic, L1 | 0.229 | 0.561 | 0.496 | 0.816 |
| Logistic, balanced | 0.231 | 0.562 | 0.496 | 0.816 |
| Linear SVM | 0.192 | 0.519 | 0.487 | 0.806 |
| Linear SVM, balanced | 0.226 | 0.556 | 0.490 | 0.814 |
| RBF SVM | 0.195 | 0.522 | 0.475 | 0.770 |
| RBF SVM, balanced | 0.236 | 0.578 | 0.475 | 0.801 |

- Linear models are as good as kernel models.
- L1 and class weighting do not change the ranking of couples. Class weighting only moves the decision threshold: post-date recall goes from 31% to 74%.
- Without class weighting, pre-date models find no matches at their default threshold (F1 is 0).

## 02 Hard clustering

- Average linkage has the best silhouette (0.54 at two groups), but its groups are 432 and 8 people: it separates outliers, not types.
- Ward gives balanced groups (228 / 212), but its silhouette (0.19) is no higher than for simulated data without any groups (95th percentile 0.23).
- Adding clusters to the baseline changes AP by between -0.013 and +0.007 across all linkages, group counts, models and scenarios. Every interval includes zero.

## 03 Soft clustering

- Soft minus hard labels of the same mixture: AP difference below 0.001 in every setting.
- The reason is visible in the posteriors: 78% of people belong to one component with over 90% probability, so soft and hard memberships are nearly the same thing.
- Neither soft memberships nor cluster similarity improves on the baseline. Soft plus compatibility gains 0.006 post-date [-0.009, 0.022].
- Two of the five components are nearly flat (covariance condition number above 10,000): they fit people who gave identical or rounded answers. Test 04 follows this up.

## 04 Model order selection

- **The selected number depends on the settings.** BIC picks 7, 5, 6 and 3 components as the covariance regularization goes from 1e-6 to 1e-1. With weak regularization, components collapse onto repeated, rounded answers.
- **BIC with diagonal covariance is misleading.** It picks two or more components in 100% of simulations with only one correlated group.
- **One group is nevertheless rejected.** The two-component likelihood gain is 459. Simulating a single group gives at most 36 (Gaussian), 44 (with rounded answers) and 154 (with the real skewness) at the 95th percentile; p = 0.005 for each, the smallest value 200 simulations allow.
- **Only two components are reproducible.** With full covariance and regularization 1e-2, agreement between random starts (adjusted Rand index) is 0.98 for two components, 0.60 for three and 0.38 for six. After blurring the rounding, BIC with full covariance typically picks two.
- The two components (45% / 55% of people) mostly differ in the weight on attractiveness: 31 against 18 points.
- No number of components from two to six predicts matches better than one.

A better-fitting mixture shows that preferences are not Gaussian. It does not prove that distinct types of people exist; two components can also describe one continuous, irregular population.

## 05 Preference-weighted compatibility

Predictors used alone, AP:

| Predictor | Pre-date | Post-date |
|---|---|---|
| Similar preferences | 0.201 | 0.201 |
| Woman's preferences satisfied | 0.227 | 0.357 |
| Man's preferences satisfied | 0.160 | 0.330 |
| Mutual satisfaction | 0.207 | 0.471 |

- Post-date, mutual satisfaction beats similarity by 0.269 [0.206, 0.333], and both directions together beat either one. Similarity adds nothing on top.
- Pre-date, with self-ratings standing in for partner quality, satisfaction is no better than similarity (+0.006 [-0.053, 0.066]).
- A person's decision depends on their own preferences being satisfied (AP 0.69), not on satisfying the partner's (0.46, against 0.44 for similarity).
- **Control.** Most of this is simply liking the partner. Replacing people's own weights with a random person's costs 0.024 [-0.004, 0.052], and with the average person's 0.009 [-0.015, 0.033]. The personal weighting is not shown to matter.
- Added to the post-date baseline, satisfaction gains 0.011 [0.000, 0.022]: small and borderline.

## 06 Hyperparameter optimization

Nested cross-validation, tuned minus default AP:

| Model | Pre-date | Post-date |
|---|---|---|
| Logistic | -0.003 [-0.024, 0.019] | +0.010 [-0.013, 0.032] |
| Linear SVM | +0.011 [-0.033, 0.054] | +0.012 [-0.019, 0.044] |
| RBF SVM | +0.020 [-0.022, 0.063] | +0.031 [0.002, 0.060] |

- The default RBF SVM was overfitting post-date. Tuning (gamma 0.01, C mostly 0.1, balanced classes) brings it to 0.506, level with the tuned linear models (0.500-0.504).
- All tuned models converge to about 0.50 post-date and 0.20-0.23 pre-date. The limit is the information, not the model.
- Strong regularization is preferred throughout, sometimes at the edge of the grid (linear SVM C = 0.001). That again points to weak signal.

## 07 Classification threshold optimization

Post-date logistic regression, thresholds chosen on training events:

| Rule | Precision | Recall | F1 | Dates flagged |
|---|---|---|---|---|
| Default (0.5) | 0.61 | 0.31 | 0.41 | 9% |
| Precision at least 0.5 | 0.51 | 0.49 | 0.50 | 17% |
| Maximize F1 | 0.44 | 0.61 | 0.51 | 25% |
| Maximize F2 | 0.32 | 0.82 | 0.46 | 45% |

- Moving the threshold raises F1 by 0.101 [0.052, 0.149]. The precision target of 0.5 holds on unseen events and is the best compromise if false alarms matter.
- Class weighting and threshold tuning are substitutes: the balanced model gains nothing significant from tuning (+0.012 [-0.014, 0.037]).
- Pre-date, maximizing F1 means flagging 84% of all dates at 18% precision, so no threshold is useful.

## 08 Feature ablation

Logistic regression, AP:

| Source | Alone | Change when removed from the full post-date model |
|---|---|---|
| Observed ratings | 0.510 | -0.054 [-0.092, -0.017] |
| Compatibility (post-date) | 0.471 | -0.012 [-0.023, -0.000] |
| Ratings and compatibility together | - | -0.276 [-0.354, -0.199] |
| Demographics | 0.221 | -0.009 [-0.020, 0.003] |
| Stated preferences | 0.206 | +0.009 [-0.007, 0.024] |
| Interest correlation | 0.199 | +0.001 [-0.004, 0.006] |
| Cluster membership | 0.198 | +0.005 [-0.011, 0.020] |
| Self-ratings | 0.191 | +0.016 [-0.004, 0.036] |

- Ratings alone (0.510) do at least as well as all features together (0.501).
- Compatibility is computed from the ratings, so each partly replaces the other; only removing both shows their full contribution.
- Pre-date, age is the only source that alone beats chance (+0.045 [0.004, 0.086]).

## 09 Cluster-specific models

Each component gets its own model of a person's yes/no decision, mixed by membership probability. P(match) is the product of both sides.

- Compared with one global model, two experts change post-date AP by +0.003 [-0.008, 0.013] for decisions and -0.002 [-0.014, 0.011] for matches. Three and four experts, and partially pooled versions, do no better.
- Experts do not reliably beat experts given shuffled memberships. The closest case is four experts on post-date decisions, +0.012 [-0.000, 0.023].
- Both components respond almost identically to attractiveness (1.08 and 1.02) and fun (0.51 and 0.51), although they *state* very different weights on attractiveness. The one difference is shared interests (0.43 against 0.70, difference -0.28 [-0.53, -0.02]), one of six comparisons.
- Side result: predicting two decisions and multiplying gives post-date AP 0.521 against 0.495 for predicting the match directly, a gain of 0.026 [-0.001, 0.054].

## 10 Stated versus actual preferences

Average stated points, and the effect of a one-SD higher rating on the log-odds of a yes (ratings centered within person):

| Trait | Women state | Women act | Men state | Men act |
|---|---|---|---|---|
| Attractive | 18.7 | 1.24 | 29.1 | 1.52 |
| Sincere | 18.2 | 0.14 | 16.1 | 0.15 |
| Intelligent | 21.5 | 0.33 | 19.4 | 0.07 |
| Fun | 17.3 | 0.69 | 17.4 | 0.89 |
| Ambitious | 12.0 | 0.01 | 7.7 | -0.08 |
| Shared interests | 12.3 | 0.95 | 10.2 | 0.57 |

- **As a group:** attractiveness ranks first for women's decisions although they rank intelligence first. Both sexes place shared interests fifth, but it ranks second for women and third for men. Ambition is last in both.
- **As individuals:** self-knowledge is real but weak. People who state a higher weight do respond more to attractiveness, sincerity, intelligence and shared interests (interactions 0.13-0.20, intervals above zero). But a person's ranking of the six traits correlates only 0.08 with the ranking their decisions imply, against 0.05 using a random other person's stated weights.
- **For prediction:** weights learned from other people's decisions predict decisions better than a person's own stated weights (AP 0.745 against 0.689, +0.057 [0.036, 0.077]). The attractiveness rating alone does as well as the stated weights (0.686).
- **Halo effect:** people may rate someone as fun or as sharing interests because they already like them. Using other raters' consensus instead, attractiveness stays first (0.81) and fun second (0.28), but shared interests falls to 0.08 [0.00, 0.16]. Consensus is a poor measure of shared interests, which depend on the pair, so this does not settle the question.
- Individual estimates rest on about 15 dates per person, so noise lowers the individual correlations.

## Status of the plan

All ten experiments are implemented and run. Tests 01-03 reproduce the initial code: on its five folds, results agree to within 0.0002.
