//! Isolation by random axis-aligned partitions.
use super::random_partition::Tree;
use crate::{Array1, Matrix, Result, Vector, check};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use statrs::consts::EULER_MASCHERONI;

/// Random isolation trees. `max_samples = None` uses min(256, n).
/// Scores are negative anomaly scores; smaller values are more anomalous.
#[derive(Clone, Copy, Debug)]
pub struct IsolationForest {
    pub n_estimators: usize,
    pub max_samples: Option<usize>,
    /// None uses the conventional -0.5 offset; otherwise in (0, 0.5].
    pub contamination: Option<f64>,
    pub random_state: u64,
}

impl Default for IsolationForest {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            max_samples: None,
            contamination: None,
            random_state: 0,
        }
    }
}

/// The expected unsuccessful search path length, using the logarithmic
/// harmonic-number approximation used by scikit-learn.
fn average_path(n: usize) -> f64 {
    match n {
        0 | 1 => 0.,
        2 => 1.,
        _ => 2. * (((n - 1) as f64).ln() + EULER_MASCHERONI) - 2. * (n - 1) as f64 / n as f64,
    }
}

pub struct FittedIsolationForest {
    trees: Vec<Tree>,
    width: usize,
    pub max_samples: usize,
    pub offset: f64,
}

impl IsolationForest {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }
    pub fn with_max_samples(mut self, n: Option<usize>) -> Self {
        self.max_samples = n;
        self
    }
    pub fn with_contamination(mut self, c: Option<f64>) -> Self {
        self.contamination = c;
        self
    }
    pub fn with_random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    pub fn fit(&self, x: &Matrix) -> Result<FittedIsolationForest> {
        check(x, x.ncols())?;
        if self.n_estimators == 0 {
            return Err("n_estimators must be positive");
        }
        if self
            .contamination
            .is_some_and(|c| !c.is_finite() || c <= 0. || c > 0.5)
        {
            return Err("contamination must be in (0, 0.5]");
        }
        let n = self.max_samples.unwrap_or(x.nrows().min(256));
        if n == 0 || n > x.nrows() {
            return Err("max_samples must be in 1..=n_samples");
        }
        let depth = if n <= 1 {
            0
        } else {
            (usize::BITS - (n - 1).leading_zeros()) as usize
        };
        let mut rng = StdRng::seed_from_u64(self.random_state);
        let mut trees = Vec::with_capacity(self.n_estimators);
        for _ in 0..self.n_estimators {
            let mut rows: Vec<_> = (0..x.nrows()).collect();
            rows.shuffle(&mut rng);
            rows.truncate(n);
            trees.push(Tree::fit(x, rows, depth, &mut rng));
        }
        let mut fit = FittedIsolationForest {
            trees,
            width: x.ncols(),
            max_samples: n,
            offset: -0.5,
        };
        if let Some(c) = self.contamination {
            let mut scores = fit.score_samples(x)?.to_vec();
            scores.sort_by(f64::total_cmp);
            let pos = c * (scores.len() - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            fit.offset = scores[lo] + (scores[hi] - scores[lo]) * (pos - lo as f64);
        }
        Ok(fit)
    }
}

impl FittedIsolationForest {
    /// Negative of 2^(-mean(path length)/c(max_samples)).
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.width)?;
        let normalizer = average_path(self.max_samples);
        Ok(Array1::from_iter((0..x.nrows()).map(|i| {
            let path: f64 = self
                .trees
                .iter()
                .map(|t| {
                    let (_, depth, count) = t.apply(x, i);
                    depth as f64 + average_path(count)
                })
                .sum();
            if normalizer == 0. {
                -0.5
            } else {
                -2_f64.powf(-path / (self.trees.len() as f64 * normalizer))
            }
        })))
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.score_samples(x)?.mapv(|s| s - self.offset))
    }
    /// Returns -1 for negative decisions and 1 otherwise, including ties.
    pub fn predict(&self, x: &Matrix) -> Result<Array1<i32>> {
        Ok(self
            .decision_function(x)?
            .mapv(|s| if s < 0. { -1 } else { 1 }))
    }
}
