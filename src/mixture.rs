#![doc = include_str!("mixture/guide.md")]

use crate::{Axis, Labels, Matrix, Result, Vector, argmax, check, cluster::KMeans};
use nalgebra::{DMatrix, DVector};
use std::f64::consts::TAU;

mod variational;
use variational::Prior;

#[cfg(feature = "full")]
pub use backend::{BayesianCovType, CovarianceType};
#[cfg(feature = "full")]
pub use ferrolearn_cluster as backend;

/// Maximum-likelihood EM with one full covariance per component.
#[derive(Clone, Copy, Debug)]
pub struct GaussianMixture {
    pub n_components: usize,
    pub tol: f64,
    pub reg_covar: f64,
    pub max_iter: usize,
    pub seed: u32,
}

/// Prior over component weights in a variational mixture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightPrior {
    /// Truncated stick breaking with independent Beta factors.
    #[default]
    DirichletProcess,
    /// Exchangeable finite mixture with a symmetric Dirichlet prior.
    DirichletDistribution,
}

/// Mean-field variational inference with Normal-Wishart component factors.
#[derive(Clone, Copy, Debug)]
pub struct BayesianGaussianMixture {
    pub n_components: usize,
    pub tol: f64,
    pub reg_covar: f64,
    pub max_iter: usize,
    pub seed: u32,
    pub weight_concentration_prior_type: WeightPrior,
    /// Positive concentration; `None` uses `1 / n_components`.
    pub weight_concentration_prior: Option<f64>,
}

impl Default for GaussianMixture {
    fn default() -> Self {
        Self {
            n_components: 1,
            tol: 1e-3,
            reg_covar: 1e-6,
            max_iter: 100,
            seed: 0,
        }
    }
}

impl GaussianMixture {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<MixtureModel> {
        fit(x, self, None)
    }
}

impl Default for BayesianGaussianMixture {
    fn default() -> Self {
        let base = GaussianMixture::default();
        Self {
            n_components: base.n_components,
            tol: base.tol,
            reg_covar: base.reg_covar,
            max_iter: base.max_iter,
            seed: base.seed,
            weight_concentration_prior_type: WeightPrior::default(),
            weight_concentration_prior: None,
        }
    }
}

impl BayesianGaussianMixture {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<MixtureModel> {
        let base = GaussianMixture {
            n_components: self.n_components,
            tol: self.tol,
            reg_covar: self.reg_covar,
            max_iter: self.max_iter,
            seed: self.seed,
        };
        fit(x, &base, Some(self))
    }
}

/// Parameters and optimization history of a fitted mixture.
#[derive(Debug)]
pub struct MixtureModel {
    params: Parameters,
    origin: Vector,
    means: Matrix,
    lower_bounds: Vec<f64>,
    pub converged: bool,
}

#[derive(Debug)]
struct Parameters {
    means: Matrix,
    covariances: Vec<Matrix>,
    weights: Vector,
    // Cholesky factors and log contributions independent of the query.
    factors: Vec<DMatrix<f64>>,
    constants: Vector,
}

fn fit(
    x: &Matrix,
    options: &GaussianMixture,
    bayesian: Option<&BayesianGaussianMixture>,
) -> Result<MixtureModel> {
    let (n, p) = x.dim();
    let k = options.n_components;
    check(x, p)?;
    if n < 2 || !(1..=n).contains(&k) {
        return Err("require at least two samples and 1 <= n_components <= n_samples");
    }
    if options.max_iter == 0
        || !options.tol.is_finite()
        || options.tol < 0.
        || !options.reg_covar.is_finite()
        || options.reg_covar < 0.
    {
        return Err("require positive max_iter and finite nonnegative tol and reg_covar");
    }

    // Remove a common offset before summing. In these coordinates the
    // Normal-Wishart prior mean is zero.
    let mut centered = x - &x.row(0);
    let shift = centered.mean_axis(Axis(0)).unwrap();
    centered -= &shift;
    check(&centered, p)?;
    let prior = bayesian
        .map(|opts| Prior::new(&centered, opts))
        .transpose()?;
    let init = KMeans {
        seed: options.seed.into(),
        ..KMeans::new(k)
    }
    .fit(&centered)?;
    let mut resp = Matrix::zeros((n, k));
    for (i, &label) in init.labels.iter().enumerate() {
        resp[[i, label]] = 1.;
    }

    let update = |r: &Matrix| Parameters::update(&centered, r, options.reg_covar, prior.as_ref());
    let (mut params, _) = update(&resp)?;
    let mut lower_bounds = Vec::<f64>::new();
    let mut converged = false;
    for _ in 0..options.max_iter {
        let scores = params.evaluate(&centered, None, Some(&mut resp))?;
        let (next, normalizer) = update(&resp)?;
        params = next;
        let bound = if prior.is_some() {
            normalizer
                - resp
                    .iter()
                    .filter(|&&r| r > 0.)
                    .map(|r| r * r.ln())
                    .sum::<f64>()
        } else {
            scores.mean().unwrap()
        };
        if !bound.is_finite() {
            return Err("nonfinite mixture objective; rescale X or adjust regularization");
        }
        converged = lower_bounds
            .last()
            .is_some_and(|last| (bound - last).abs() < options.tol);
        lower_bounds.push(bound);
        if converged {
            break;
        }
    }
    // Keep the relative means for inference: a midpoint between adjacent
    // large floats cannot be represented as an absolute f64 coordinate.
    let origin = x.row(0).to_owned();
    params.means += &shift;
    let means = &params.means + &origin;
    check(&means, p)?;
    Ok(MixtureModel {
        params,
        origin,
        means,
        lower_bounds,
        converged,
    })
}

impl Parameters {
    // M step. For the variational model also return the parameter-dependent
    // log normalizers in the simplified evidence lower bound.
    fn update(x: &Matrix, resp: &Matrix, reg: f64, prior: Option<&Prior>) -> Result<(Self, f64)> {
        let p = x.ncols();
        let counts = resp.sum_axis(Axis(0)).mapv(|n| n.max(10. * f64::EPSILON));
        let (weights, mut constants, mut bound) = match prior {
            Some(prior) => prior.weights(&counts),
            None => {
                let weights = &counts / counts.sum();
                let log_weights = weights.mapv(f64::ln);
                (weights, log_weights, 0.)
            }
        };
        let mut means = resp.t().dot(x);
        let mut covariances = Vec::with_capacity(counts.len());
        let mut factors = Vec::with_capacity(counts.len());
        for (j, &count) in counts.iter().enumerate() {
            let mut mean = means.row_mut(j);
            mean /= count;
            // Center before forming the weighted Gram matrix: no subtraction
            // of second moments, even for very narrow components.
            let mut residuals = x - &mean;
            for (mut row, &r) in residuals.rows_mut().into_iter().zip(resp.column(j)) {
                row *= r.sqrt();
            }
            let mut cov = residuals.t().dot(&residuals);
            cov.diag_mut().mapv_inplace(|v| v + count * reg);
            if let Some(prior) = prior {
                prior.component(count, mean, &mut cov);
            } else {
                cov /= count;
            }
            check(&cov, p)?;
            let chol = DMatrix::from_fn(p, p, |a, b| cov[[a, b]])
                .cholesky()
                .ok_or("singular mixture covariance; increase reg_covar or rescale X")?;
            let logdet = chol.ln_determinant();
            constants[j] -= 0.5 * (p as f64 * TAU.ln() + logdet);
            if let Some(prior) = prior {
                let (correction, term) = prior.normalizers(count, logdet);
                constants[j] += correction;
                bound += term;
            }
            if !constants[j].is_finite() {
                return Err("nonfinite mixture normalizer");
            }
            factors.push(chol.unpack());
            covariances.push(cov);
        }
        Ok((
            Self {
                means,
                covariances,
                weights,
                factors,
                constants,
            },
            bound,
        ))
    }

    fn evaluate(
        &self,
        x: &Matrix,
        origin: Option<&Vector>,
        mut resp: Option<&mut Matrix>,
    ) -> Result<Vector> {
        let mut scores = Vector::zeros(x.nrows());
        let mut joint = Vector::zeros(self.weights.len());
        let mut delta = DVector::zeros(x.ncols());
        for (i, row) in x.rows().into_iter().enumerate() {
            for (j, factor) in self.factors.iter().enumerate() {
                for c in 0..x.ncols() {
                    delta[c] = (row[c] - origin.map_or(0., |v| v[c])) - self.means[[j, c]];
                }
                if !factor.solve_lower_triangular_mut(&mut delta) {
                    return Err("singular mixture factor");
                }
                joint[j] = self.constants[j] - 0.5 * delta.norm_squared();
            }
            // Normalize on the shifted scale, even when adding log(sum)
            // back to the maximum would round it away.
            let max = joint.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            joint.mapv_inplace(|v| (v - max).exp());
            let sum = joint.sum();
            scores[i] = max + sum.ln();
            if !scores[i].is_finite() {
                return Err("mixture score overflow; rescale X");
            }
            if let Some(ref mut out) = resp {
                joint /= sum;
                out.row_mut(i).assign(&joint);
            }
        }
        Ok(scores)
    }
}

impl MixtureModel {
    /// Component centers in rows, in the same order as `predict_proba` columns.
    pub fn means(&self) -> &Matrix {
        &self.means
    }

    /// Full covariance matrices (inverse expected precisions for variational fits).
    pub fn covariances(&self) -> &[Matrix] {
        &self.params.covariances
    }

    /// Mixing proportions, or normalized posterior mean weights.
    pub fn weights(&self) -> &Vector {
        &self.params.weights
    }

    pub fn n_iter(&self) -> usize {
        self.lower_bounds.len()
    }

    /// Mean EM log likelihood or simplified variational bound at each iteration.
    pub fn lower_bounds(&self) -> &[f64] {
        &self.lower_bounds
    }

    pub fn lower_bound(&self) -> f64 {
        *self.lower_bounds.last().unwrap()
    }

    /// Per-row log likelihood or log-sum-exp of expected log joint densities.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.means().ncols())?;
        self.params.evaluate(x, Some(&self.origin), None)
    }

    pub fn score(&self, x: &Matrix) -> Result<f64> {
        let scores = self.score_samples(x)?;
        Ok(scores.iter().map(|v| v / scores.len() as f64).sum())
    }

    /// Row-normalized component responsibilities.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.means().ncols())?;
        let mut resp = Matrix::zeros((x.nrows(), self.weights().len()));
        self.params
            .evaluate(x, Some(&self.origin), Some(&mut resp))?;
        Ok(resp)
    }

    /// Most probable zero-based component, breaking ties by first index.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self.predict_proba(x)?.map_axis(Axis(1), argmax))
    }
}
