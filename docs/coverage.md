# Reading the estimator inventory

An import is just the first check. `cargo xtask catalog` builds a downstream
crate twice: with the default features for `core` paths, then with `full` for
the entire [pinned inventory](estimators.json). The optional `python` flag
records inclusion in the binding export list. Neither flag checks model
quality. The [evidence viewer](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
links individual checks to the exact fixtures and recorded outcomes.

## Native replacements

Run `cargo xtask reference NAME` with the last column below, or omit `NAME`
to run the full independent comparison suite. These are Rust integration
tests using a pinned scikit-learn interpreter. Inputs are dense `f64` unless
specified. **Persistence:** none of the generic wrappers or new solvers in
this table promises a reloadable model. The [versioned workflow](native-workflow.md)
is a separate, narrower route that saves fitted mixed preprocessing and
Ridge together. A warm start or incremental update is in-memory state.

| Paths | Options and limits | Sparse behavior | Reference test |
|---|---|---|---|
| ColumnTransformer, Pipeline, GridSearchCV | Ordered typed branches, explicit splits, fresh preprocessing per fold and refit; no dynamic parameter names | Dense mixed input, optional CSR output to compatible estimators | `selection_reference` |
| FeatureUnion, TransformedTargetRegressor | Two branches per union; one target with a supplied inverse | Union densifies branch outputs | `composition_reference` |
| RandomizedSearchCV, FixedThresholdClassifier, TunedThresholdClassifierCV, CalibratedClassifierCV | Finite draws without replacement; binary cutoffs; sigmoid or isotonic on out-of-fold scores | Search delegates row selection; dense classifiers | `calibration_reference` |
| HistGradientBoostingClassifier, HistGradientBoostingRegressor | Log loss or squared error, weighted bins and learned NaN routing; numeric features only | Dense | `histogram_reference` |
| IsolationForest, RandomTreesEmbedding | Seeded random splits; [different sampling and split procedures](../examples/anomaly_forest.md) | Dense input; one CSR entry per embedding tree | `anomaly_reference` |
| LinearSVC, LinearSVR, SVC, SVR, NuSVC, NuSVR, OneClassSVM | [Linear and kernel objectives](svm.md), no built-in probability fitting | Dense and CSR; caller owns precomputed kernels | `svm_reference` |
| MLPClassifier, MLPRegressor, BernoulliRBM | [Constant SGD](mlp.md), two-logit binary classifier; persistent contrastive divergence for the RBM | Dense | `rbm_reference` |
| BaggingClassifier, BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor, VotingClassifier | CART bagging with integer sample and feature counts, SAMME, AdaBoost.R2, weighted hard or soft voting | Dense | `ensemble_meta_reference` |
| RFE, RFECV, SelectFromModel, SequentialFeatureSelector | Importance callbacks, absolute thresholds, contiguous CV folds, maximize scores | Dense | `selectors_reference` |
| OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier, MultiOutputClassifier, MultiOutputRegressor, ClassifierChain, RegressorChain | Sequential base fits, sorted classes, explicit or seeded chain order; optional held-out chain features | Dense, one column per output | `multi_reference` |
| GaussianMixture, BayesianGaussianMixture | [Full covariance, one start](../src/mixture/guide.md); compare components after alignment | Dense | `mixtures_reference` |
| GaussianProcessRegressor | Constant, RBF (shared or per-feature scale) and white kernels, sums and products, diagonal noise, optional bounded log-parameter optimization and seeded restarts | Dense, quadratic kernel storage | `gp_reference` |
| GaussianProcessClassifier | Fixed kernels, logistic link, Laplace approximation, binary or one-vs-rest; check per-class convergence diagnostics | Dense, one quadratic factor per binary task | `gp_reference` |

## Migrating a `full` import

The native names live directly under modules such as `svm`, `ensemble`,
`neural_network`, `feature_selection`, `calibration`, `mixture`, `multiclass`,
`multioutput` and `model_selection`. Add `::backend` after the module to
select the previous FerroLearn implementation, e.g.
`sklearn_rust::svm::backend::SVC`. For composition use `pipeline::backend::Pipeline`,
`pipeline::BackendFeatureUnion`, `compose::backend::ColumnTransformer` or
`compose::BackendTransformedTargetRegressor`. Use `metrics::native` for a
consistent score signature with either feature set. For both Gaussian
process estimators, the old types live under `gaussian_process::backend`.

## Why do repeated observations change uncertainty?

With two identical inputs, opposite labels and a unit RBF kernel, the
classifier has no reason to prefer either label. At zero latent mean, each
label contributes `p(1−p) = 1/4` to the precision. Starting at unit precision
gives a latent variance of `1 / (1 + 1/4 + 1/4) = 2/3`. Both probabilities
stay at `1/2`. The [duplicate-row test](../src/gaussian_process/classifier.rs)
checks those values and the change in variance away from the training point.

The [Lean checks](../proofs/Kernels.lean) cover one row of the Laplace
linear solve and the completed square behind the regression variance
correction. They assume the respective solves; they do not establish
convergence, calibration or floating-point accuracy. Run `cargo xtask
reference gp_reference` to compare five held-out queries per fixture
against scikit-learn.
