//! Coordinate updates for q(weights) and q(mean, precision).
use super::{BayesianGaussianMixture, Matrix, Result, Vector, WeightPrior};
use nalgebra::DMatrix;
use ndarray::ArrayViewMut1;
use statrs::function::gamma::{digamma, ln_gamma};
use std::f64::consts::LN_2;

pub(super) struct Prior {
    kind: WeightPrior,
    concentration: f64,
    inverse_scale: Matrix,
}

impl Prior {
    pub fn new(centered: &Matrix, opts: &BayesianGaussianMixture) -> Result<Self> {
        let concentration = opts
            .weight_concentration_prior
            .unwrap_or(1. / opts.n_components as f64);
        if !concentration.is_finite() || concentration <= 0. {
            return Err("weight concentration must be finite and positive");
        }
        let (n, p) = centered.dim();
        let mut inverse_scale = centered.t().dot(centered) / (n - 1) as f64;
        // A proper Wishart prior needs a positive-definite inverse scale.
        let positive = |m: &Matrix| {
            DMatrix::from_fn(p, p, |i, j| m[[i, j]])
                .cholesky()
                .is_some()
        };
        if n <= p || !positive(&inverse_scale) {
            inverse_scale
                .diag_mut()
                .mapv_inplace(|v| v + opts.reg_covar);
            if opts.reg_covar == 0. || !positive(&inverse_scale) {
                return Err("singular covariance prior; increase reg_covar or rescale X");
            }
        }
        Ok(Self {
            kind: opts.weight_concentration_prior_type,
            concentration,
            inverse_scale,
        })
    }

    // E[pi], E[log pi] and the posterior log partition function. The
    // expected logs, not logs of the reported weights, drive the E step.
    pub fn weights(&self, counts: &Vector) -> (Vector, Vector, f64) {
        match self.kind {
            WeightPrior::DirichletDistribution => {
                let alpha = counts + self.concentration;
                let total = alpha.sum();
                let psi = digamma(total);
                let log_partition =
                    alpha.iter().map(|&a| ln_gamma(a)).sum::<f64>() - ln_gamma(total);
                (
                    &alpha / total,
                    alpha.mapv(|a| digamma(a) - psi),
                    log_partition,
                )
            }
            WeightPrior::DirichletProcess => {
                // q(v_j) = Beta(1 + N_j, gamma + sum_{l>j} N_l).
                let mut tail = self.concentration;
                let mut b = Vector::zeros(counts.len());
                for j in (0..counts.len()).rev() {
                    b[j] = tail;
                    tail += counts[j];
                }
                let mut weights = Vector::zeros(counts.len());
                let mut logs = Vector::zeros(counts.len());
                let (mut left, mut log_left, mut log_partition) = (1., 0., 0.);
                for (j, &count) in counts.iter().enumerate() {
                    let a = 1. + count;
                    let sum = a + b[j];
                    let psi = digamma(sum);
                    weights[j] = left * (a / sum);
                    logs[j] = log_left + digamma(a) - psi;
                    left *= b[j] / sum;
                    log_left += digamma(b[j]) - psi;
                    log_partition += ln_gamma(a) + ln_gamma(b[j]) - ln_gamma(sum);
                }
                weights /= weights.sum();
                (weights, logs, log_partition)
            }
        }
    }

    // With m0 = 0, beta0 = 1 and nu0 = p, update the empirical mean and
    // regularized scatter in place to m_j and (nu_j W_j)^-1.
    pub fn component(&self, count: f64, mut mean: ArrayViewMut1<'_, f64>, scatter: &mut Matrix) {
        let fraction = count / (1. + count);
        *scatter += &self.inverse_scale;
        for (i, mut row) in scatter.rows_mut().into_iter().enumerate() {
            row.scaled_add(fraction * mean[i], &mean);
        }
        *scatter /= mean.len() as f64 + count;
        mean *= fraction;
    }

    // Correction to log N(x | m, (nu W)^-1) for mean and precision
    // uncertainty, plus the Normal-Wishart contribution to the bound.
    pub fn normalizers(&self, count: f64, logdet: f64) -> (f64, f64) {
        let p = self.inverse_scale.ncols();
        let nu = p as f64 + count;
        let beta = 1. + count;
        let mut correction = p as f64 * (LN_2 - nu.ln() - beta.recip());
        let mut partition =
            0.5 * (nu * (p as f64 * (LN_2 - nu.ln()) - logdet) - p as f64 * beta.ln());
        for i in 0..p {
            let arg = 0.5 * (nu - i as f64);
            correction += digamma(arg);
            partition += ln_gamma(arg);
        }
        (0.5 * correction, partition)
    }
}
