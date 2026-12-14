Full-covariance Gaussian mixtures for dense, finite `f64` matrices.

```rust
use sklearn_rust::{array, mixture::{GaussianMixture, BayesianGaussianMixture}};
let x = array![[-3.], [-2.], [-1.], [1.], [2.], [3.]];
let em = GaussianMixture::new(2).fit(&x)?;
let vb = BayesianGaussianMixture::new(2).fit(&x)?;
let query = array![[-2.], [0.], [2.]];
assert_eq!(em.predict_proba(&query)?.dim(), (3, 2));
assert!(vb.score(&query)?.is_finite());
# Ok::<_, sklearn_rust::Error>(())
```

Rows are observations, columns are features. Fit requires at least two
observations and one feature. Queries must be nonempty with the same width.
`new(k)` sets `n_components` (default 1, at most the training row count).
Both estimators use one K-means++/Lloyd initialization (`seed = 0`),
`max_iter = 100` positive update steps, `tol = 1e-3` and `reg_covar = 1e-6`
added to the empirical covariance diagonal. Set public fields before fitting.
Zero tolerance disables early stopping. Zero regularization requires
positive-definite covariances. Only full covariances and one start are
supported; there are no sparse inputs, sample weights or warm starts.

`GaussianMixture` uses EM. `BayesianGaussianMixture` uses mean-field
variational Bayes. `weight_concentration_prior_type` defaults to
`WeightPrior::DirichletProcess` (truncated stick breaking, so order matters).
`WeightPrior::DirichletDistribution` selects symmetric finite weights.
`weight_concentration_prior` defaults to `None` (1/k) or accepts a positive
finite number via `Some`. The Normal-Wishart prior fixes the mean at the
training mean, mean precision at 1, degrees of freedom at the feature count
and inverse scale at the unbiased sample covariance. For a singular sample
covariance we add `reg_covar` to its diagonal to obtain a proper prior.

`lower_bounds()` records the mean log likelihood at each EM expectation step
or the simplified variational evidence bound (total, omitting fixed terms).
`converged` means consecutive bounds differed by less than `tol` in absolute
value. The last parameter update is retained even at the iteration limit;
`score` uses these final parameters and averages `score_samples`. Variational
scores use the log-sum-exp of expected log joint densities, as in scikit-learn,
rather than an integrated Student-t predictive density. `predict_proba` returns
one responsibility per row and component. Component IDs are local to a fit.

With `full`, `mixture::backend` exposes the FerroLearn mixture estimators and
covariance types. The native paths and defaults are the same with either feature set.
