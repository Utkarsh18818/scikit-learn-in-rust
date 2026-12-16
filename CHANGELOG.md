# Release notes

Each version covers the Rust library, `cargo ml` and the optional Python
bindings. **Unreleased** collects changes on `main` since the last tag.
[Published versions](https://github.com/dmoliveira/scikit-learn-in-rust/releases)
· [How to add a note](CONTRIBUTING.md#release-notes)

## Unreleased

### Fixed

- Python type checkers retain the `Ridge` type through `fit` and `partial_fit`,
  and infer NumPy floating-point predictions for single and multiple targets
  ([#166](https://github.com/dmoliveira/scikit-learn-in-rust/issues/166)).

### Added

- Reuse a [scaled Rust classifier](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/model_selection.md#when-is-a-label-not-enough)
  in one-vs-rest and voting with `WithResponses`. Voting and stacking can
  also fit dense regressors through `regressor_trainer`.
- [Trace two forest predictions](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/forest-draws.md)
  after matching the bootstrap draws. On the published split, closer
  agreement with scikit-learn came with a higher test error.
- Save or copy fitted `PCA`, `TruncatedSVD`, `NMF`, `FastICA` and
  `FactorAnalysis` in Python. `IncrementalPCA`, `MiniBatchNMF` and
  `LatentDirichletAllocation` can also resume training. Try [two identical
  dictionaries that learn differently](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/fitted-state.md#can-identical-dictionaries-learn-differently).
- Save or copy fitted decision trees, extra trees and their forests for
  classification and regression. `apply` keeps the same leaf IDs, and
  [out-of-bag counts distinguish a zero from a missing vote](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/docs/fitted-state.md#when-does-zero-mean-no-votes).

## 0.4.0 — 2026-12-16

You can now save or copy **24 more fitted Python estimators** with
`pickle`, `joblib` or `copy.deepcopy`. Try the [three readings 1, 1, 4](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#which-neighbor-is-me):
after a restart, each duplicate still finds the other as its nearest neighbor.

### Added

- Save fitted numeric pipelines with imputation, variance selection and
  robust scaling. `MinMaxScaler` and `MaxAbsScaler` can also resume
  training after a reload. See [what a scale of one can hide](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#what-does-a-scale-of-one-mean).
- Save or copy fitted `LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer`,
  `OrdinalEncoder` and `OneHotEncoder` in Python pipelines. The fitted
  vocabulary preserves class order, missing codes and the meaning of
  [empty indicator blocks](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#what-does-an-empty-indicator-block-mean).
- Return a fitted neighbor index from a joblib worker. Searches, classifiers,
  regressors and graph transformers keep row IDs. Local outlier scores,
  kernel densities, class centroids and learned neighborhood projections
  also survive a restart. Run `cargo xtask reference neighbor_restart_reference`
  to compare restored Rust searches with scikit-learn.
- The [benchmark index](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/BENCHMARKS.md)
  links the seven reference workloads, larger datasets and paired builds.
  `fitted_copy` can trace repeated loads and compare them with deep copies
  or plain buffers. `cargo xtask profile-summary` reports how much memory
  changed since the first reading.

### Changed

- Python reads fitted records directly from a byte slice. After 128 loads
  and drops of a [1,024-feature Ridge](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/BENCHMARKS.md#how-much-does-the-new-ridge-reader-save),
  median peak RSS on the next load fell from 574.69 to 94.51 MiB.
  Later loads took 12.57 → 4.45 ms. Narrow peaks varied.
- Ridge and neighbor searches use the saved matrix length to plan an
  initial allocation of at most 8 MiB. In [matched neighbor reloads](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/BENCHMARKS.md#what-does-one-extra-training-row-cost),
  all 24 pairs at 64 features used less peak memory and loaded faster.
  At 4 features, 8 of 12 pairs loaded more slowly.

### Fixed

- Python encoders preserve [raw bytes and Boolean categories](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/tests/test_reference.py)
  on inverse transform. Mixed label lists and public vocabularies keep
  adjacent large integer IDs distinct when combined with floats.
- `cargo xtask` now checks the active worktree when multiple checkouts
  share a build directory. A reused executable could previously read the
  other checkout's proofs and evidence or write release notes there.

### Known limits

Use the same package version to save and restore. Every fitted step in
a pipeline must [support the operation](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.4.0/docs/fitted-state.md#resume-a-fitted-python-model).
Thanks to @wevonosky for reporting the failed saves and worker returns
in [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161).

## 0.3.0 — 2026-12-16

You can now pause a training stream, save the fitted model and give it
the next batch after a restart. Try the [three-point Ridge example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/docs/fitted-state.md):
two lines that make the same prediction today learn different things
from the same new observation.

### Added

- Python `pickle` and `joblib` can save fitted `Ridge`, `StandardScaler`,
  `GaussianNB`, `SGDRegressor`, `SGDClassifier`, `SGDOneClassSVM`,
  `Perceptron` and `MiniBatchKMeans`. Incremental fits keep the state
  needed by the next update.
- `BernoulliNB`, `MultinomialNB`, `ComplementNB` and `CategoricalNB`
  resume from counts. Even [unused category codes](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/docs/fitted-state.md#does-an-unused-category-matter)
  can affect the next prediction.
- Restore fitted linear and logistic models for prediction. `KMeans`
  and `BisectingKMeans` preserve their [routes and distances](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/docs/fitted-state.md#why-save-the-intermediate-centers).
  A fitted pipeline or search can be saved when every component supports it.
- Rust's `serde` feature checks dimensions and fitted state when
  loading `MultiLinearModel`, `RidgeDecision`, `LogisticModel`,
  `SgdOutlierFit`, `Clusters`, `BisectingClusters`, `DiscreteModel`
  and `CategoricalModel`.

### Changed

- `copy.deepcopy` copies supported Rust models directly. It beat saving
  and restoring in all [18 Ridge comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/BENCHMARKS.md#does-copying-a-fitted-model-need-a-file-format)
  in each of two runs. At 1,024 features the second run measured
  22.39 → 0.22 ms per copy.

### Fixed

- Extension benchmarks now hash and install libraries in 64 KiB chunks.
  With this change, the [wide pickle control](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.3.0/BENCHMARKS.md#can-importing-a-library-change-the-memory-result)
  had three higher and three lower memory peaks. The narrow loads still
  used more extra memory. `cargo xtask profile-summary` shows starting
  RSS, and `fitted_copy --split-pickle` measures saves and loads separately.

### Known limits

Use the same package version to save and restore. For incremental Ridge,
start with `partial_fit` on dense, unweighted, single-target data.
Keep `fit_intercept=True` and use a finite, positive `alpha`.
Other model families are still being added. Thanks to @wevonosky for
the examples in [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161).

## 0.2.0 — 2026-12-16

If you're comparing models, you can now see which folds decided the
winner. Try the [four-row tie](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.2.0/docs/model_selection.md#which-row-won-the-search)
and look up `cv_results_["params"][best_index_]` on a fitted search.
When repeating an older search, check the selected parameters again:
ties and distribution draws can select a different model.

### Added

- Rust's [`model_selection::k_fold`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.2.0/docs/model_selection.md#how-many-indices-does-a-fold-need)
  yields one ordered pair at a time. Clone the iterator to replay the
  remaining folds or skip ahead with `nth`.
- Python `GridSearchCV` and `RandomizedSearchCV` now show individual
  fold scores, masked parameter columns, timings and the winning row
  even when `refit=False`. Read `mean_test_score` as a NumPy array;
  use `.tolist()` if you need a list.

### Changed

- Python regression searches with integer `cv` now build indices on
  demand. With the new results table, peak memory fell in all four
  [20-fold comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.2.0/BENCHMARKS.md#what-does-reporting-every-fold-score-cost)
  on 200,003 rows. Two searches ran faster and two ran slower.

### Fixed

- Python grid search sorts parameter names before breaking ties.
  Both searches warn and select the first candidate when every mean
  score is NaN. Empty candidate lists fail before training
  ([#299](https://github.com/dmoliveira/scikit-learn-in-rust/issues/299)).
- Python `RandomizedSearchCV` now advances a shared NumPy stream by
  the actual draws and passes it to distributions in sorted key order.
  Searches using `rvs` may select different candidates with the same
  seed ([#301](https://github.com/dmoliveira/scikit-learn-in-rust/issues/301)).

### Known limits

The Python result table covers a single score per fold. User-supplied
splitters still need a snapshot of their indices so each candidate sees
the same rows, even when the splitter can only run once.

## 0.1.1 — 2026-12-16

This patch speeds up clustering on narrow tables and fixes Python fits
that could change a model you were still using. To try it, follow
[one HDBSCAN edge](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.1/docs/sparse-distances.md#when-can-hdbscan-skip-an-edge)
or see [why a rejected fit used to change target units](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.1/docs/scaling.md#can-a-failed-fit-change-the-units).

### Changed

- HDBSCAN can skip edges on narrow dense Euclidean inputs. In the
  [paired study](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.1/BENCHMARKS.md#can-we-skip-edges-without-changing-the-tree),
  all 24 fits ran faster than v0.1.0 with identical labels and memberships.
  Extra fit memory rose in 23 pairs.

### Fixed

- Python `TransformedTargetRegressor` keeps predictions in their original
  units after a rejected fit and preserves one-column targets
  ([#291](https://github.com/dmoliveira/scikit-learn-in-rust/issues/291)).
  Supply a transformer or both `func` and `inverse_func`. Use an explicit
  identity function for a direction you want to leave unchanged.
- Pipelines, column transformers and feature unions now preserve a frozen
  step's training statistics. Call `transform` or `predict` on the frozen
  step instead of a combined training method
  ([#293](https://github.com/dmoliveira/scikit-learn-in-rust/issues/293)).
- Searches, selectors, multioutput models and one-vs-rest classifiers can
  train from fitted templates without overwriting them. A rejected refit
  preserves the original class labels and output models
  ([#295](https://github.com/dmoliveira/scikit-learn-in-rust/issues/295)).

### Known limits

Equal-weight edges can still give different HDBSCAN noise assignments
from scikit-learn. Reusing a Python model's settings does not save its
fitted state. See [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161)
for `pickle` and `joblib` support.

## 0.1.0 — 2026-12-16

This first source release gives learners a fixed starting point for
repeating an experiment. Try the [interactive playbook](https://dmoliveira.github.io/scikit-learn-in-rust/),
then run `cargo run --locked --release --example stream` from the `v0.1.0`
checkout. If you used an earlier development snapshot, check the new
checkpoint limit and the `full` import migration below.

### Added

- Explore 106 lessons, 14 animated Rust notebooks and 71 interactive 3D
  models. The [evidence dashboard](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
  shows which examples have independent checks.
- Train, score and update models from CSV with `cargo ml`. The traffic
  exercise scores each forecast before using the answer for training.
- Compare rolling and expanding training windows with `walk_forward`.
  Measure the gap between predicted probabilities and observed frequencies
  with `BinaryCalibration::mean_absolute_gap()`.
- Run `cargo xtask profile-hdbscan` to compare clustering time, memory,
  noise and memberships on the same generated points.

### Changed

- Python trees, forests and K-means default to `random_state=None`.
  Pass an integer such as `0` to repeat a fit.
- The CLI limits each model checkpoint to 64 MiB. For larger files, pass
  `--max-checkpoint-bytes 134217728` on each command to allow 128 MiB.
- `PolynomialFeatures` now builds its exponent table when you read
  `powers_`. Fitting wide sparse inputs uses less memory; repeated reads
  can take longer.

### Removed

- The `full` feature no longer brings conflicting FerroLearn names into
  native modules. To keep the older tree implementation, use
  `tree::backend::DecisionTreeClassifier`. See the
  [import migration table](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.0/docs/coverage.md#migrating-a-full-import).

### Fixed

- `LabelEncoder` and `LabelBinarizer` accept one-shot iterators and keep
  distinct unsigned integer IDs above `2**63` separate.
- A rejected chain refit leaves the previous model usable. Cross-validation
  also preserves earlier splits when a generator reuses its index buffers.
- Tied search scores share a rank, and `OneVsRestClassifier` picks the
  first maximum when decision scores tie.
- `r2_score` avoids a false perfect score on large batches with `float16`
  predictions and `float64` targets. Thanks to
  [Kadafimuamar](https://github.com/Kadafimuamar) for the tie fixes and
  mixed-precision regression case.

### Known limits

The project is experimental. All 207 estimator paths in the scikit-learn
1.10.0 inventory compile in Rust, but supported options and numerical
results vary. Equal-weight HDBSCAN edges can change which points count as
noise. See the [matched comparisons](https://github.com/dmoliveira/scikit-learn-in-rust/blob/v0.1.0/BENCHMARKS.md#when-does-hdbscan-disagree).
