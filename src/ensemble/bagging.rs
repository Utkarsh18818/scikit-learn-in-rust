use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax, check, classes,
    mt19937::Mt19937,
    supervised,
    tree::{
        DecisionTreeClassifier, DecisionTreeRegressor, FittedDecisionTreeClassifier,
        FittedDecisionTreeRegressor,
    },
};
use std::borrow::Cow;

/// Draw rows and columns independently for each tree. Counts are absolute,
/// not fractions. No warm start, external sample weights or out-of-bag scoring.
#[derive(Clone, Copy, Debug)]
pub struct BaggingOptions {
    /// Number of sequential fits (default 10, must be positive).
    pub n_estimators: usize,
    /// Positive row count; `None` draws as many rows as the input has.
    pub max_samples: Option<usize>,
    /// Positive column count up to the input width; `None` uses that width.
    pub max_features: Option<usize>,
    /// Draw rows with replacement (default true). Without replacement the
    /// row count must not exceed the training size.
    pub bootstrap: bool,
    /// Draw columns with replacement (default false).
    pub bootstrap_features: bool,
    /// MT19937 seed (default 0), restarted on each fit. Also seeds the
    /// native trees, whose split tie order can differ from scikit-learn.
    pub random_state: u32,
}

impl Default for BaggingOptions {
    fn default() -> Self {
        Self {
            n_estimators: 10,
            max_samples: None,
            max_features: None,
            bootstrap: true,
            bootstrap_features: false,
            random_state: 0,
        }
    }
}

/// Average class probabilities of bagged CART trees (unlimited depth, Gini
/// by default). Supply dense finite rows × features and one `usize` label
/// per row. Tree comparisons use `f32`; exact vote ties favor the lowest label.
#[derive(Clone, Copy, Debug, Default)]
pub struct BaggingClassifier {
    pub options: BaggingOptions,
    /// Tree template; the ensemble sets its seed for each fit.
    pub estimator: DecisionTreeClassifier,
}

/// Average predictions of bagged least-squares CART trees (unlimited depth
/// by default). Supply dense finite rows × features and one finite `f64`
/// target per row. Tree comparisons use `f32`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BaggingRegressor {
    pub options: BaggingOptions,
    /// Tree template; the ensemble sets its seed for each fit.
    pub estimator: DecisionTreeRegressor,
}

struct Member<T> {
    features: Option<Vec<usize>>,
    tree: T,
}

pub struct FittedBaggingClassifier {
    members: Vec<Member<FittedDecisionTreeClassifier>>,
    width: usize,
}

pub struct FittedBaggingRegressor {
    members: Vec<Member<FittedDecisionTreeRegressor>>,
    width: usize,
}

fn columns<'a>(x: &'a Matrix, features: Option<&[usize]>) -> Cow<'a, Matrix> {
    match features {
        None => Cow::Borrowed(x),
        Some(ids) => Cow::Owned(x.select(Axis(1), ids)),
    }
}

impl BaggingOptions {
    fn train<T>(
        self,
        x: &Matrix,
        fit: impl Fn(&Matrix, &Vector, u64) -> Result<T>,
    ) -> Result<Vec<Member<T>>> {
        let (n, p) = x.dim();
        let rows = self.max_samples.unwrap_or(n);
        let cols = self.max_features.unwrap_or(p);
        if self.n_estimators == 0
            || rows == 0
            || (!self.bootstrap && rows > n)
            || !(1..=p).contains(&cols)
        {
            return Err("invalid bagging estimator, sample or feature count");
        }
        let mut seeds = Mt19937::new(self.random_state);
        let mut counts = Vector::zeros(n);
        let mut members = Vec::new();
        for _ in 0..self.n_estimators {
            // Tree and bag start from the same per-member seed, independently.
            let mut rng = Mt19937::new(seeds.interval(i32::MAX as usize - 1) as u32);
            let tree_seed = rng.clone().interval(i32::MAX as usize - 1) as u64;
            let features = if self.bootstrap_features {
                Some((0..cols).map(|_| rng.interval(p - 1)).collect())
            } else if cols < p {
                Some(rng.subset(p, cols))
            } else {
                None
            };
            // Multiplicities avoid copying rows and keep all class columns
            // aligned even when a bag omits a class entirely.
            counts.fill(0.);
            if self.bootstrap {
                for _ in 0..rows {
                    counts[rng.interval(n - 1)] += 1.;
                }
            } else if rows < n {
                for i in rng.subset(n, rows) {
                    counts[i] = 1.;
                }
            } else {
                counts.fill(1.);
            }
            let tree = fit(&columns(x, features.as_deref()), &counts, tree_seed)?;
            members.push(Member { features, tree });
        }
        Ok(members)
    }
}

macro_rules! bagging {
    ($name:ident, $target:ty, $validate:ident, $fitted:ident) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_n_estimators(mut self, n: usize) -> Self {
                self.options.n_estimators = n;
                self
            }
            pub fn with_random_state(mut self, seed: u32) -> Self {
                self.options.random_state = seed;
                self
            }
            pub fn with_max_samples(mut self, n: Option<usize>) -> Self {
                self.options.max_samples = n;
                self
            }
            pub fn with_max_features(mut self, n: Option<usize>) -> Self {
                self.options.max_features = n;
                self
            }
            pub fn with_bootstrap(mut self, enabled: bool) -> Self {
                self.options.bootstrap = enabled;
                self
            }
            pub fn with_bootstrap_features(mut self, enabled: bool) -> Self {
                self.options.bootstrap_features = enabled;
                self
            }
            pub fn fit(&self, x: &Matrix, y: &$target) -> Result<$fitted> {
                $validate(x, y)?;
                let members = self.options.train(x, |features, counts, seed| {
                    self.estimator
                        .with_random_state(seed)
                        .fit_with_sample_weight(features, y, counts)
                })?;
                Ok($fitted {
                    members,
                    width: x.ncols(),
                })
            }
        }
    };
}

bagging!(BaggingClassifier, Labels, classes, FittedBaggingClassifier);
bagging!(BaggingRegressor, Vector, supervised, FittedBaggingRegressor);

impl FittedBaggingClassifier {
    /// Sorted labels corresponding to the probability columns.
    pub fn classes(&self) -> &[usize] {
        self.members[0].tree.classes()
    }

    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut out = Matrix::zeros((x.nrows(), self.classes().len()));
        for m in &self.members {
            out += &m.tree.predict_proba(&columns(x, m.features.as_deref()))?;
        }
        out /= self.members.len() as f64;
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |p| self.classes()[argmax(p)]))
    }
}

impl FittedBaggingRegressor {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.width)?;
        let mut out = Vector::zeros(x.nrows());
        for m in &self.members {
            let predictions = m.tree.predict(&columns(x, m.features.as_deref()))?;
            out.scaled_add(1. / self.members.len() as f64, &predictions);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn leaf_probabilities_not_majority_votes() -> Result<()> {
        let x = Matrix::ones((4, 1));
        let model = BaggingClassifier::new()
            .with_bootstrap(false)
            .fit(&x, &array![9, 3, 9, 3])?;
        assert_eq!(model.classes(), [3, 9]);
        assert_eq!(model.predict_proba(&array![[0.]])?, array![[0.5, 0.5]]);
        assert_eq!(model.predict(&array![[0.]])?, array![3]);
        Ok(())
    }

    #[test]
    fn bootstrap_counts_and_omitted_classes() -> Result<()> {
        // Seed zero's first bag draws rows 0, 3, 2, 0.
        let x = Matrix::ones((4, 1));
        let query = array![[2.]];
        let model = BaggingClassifier::new()
            .with_n_estimators(1)
            .fit(&x, &array![8, 1, 6, 6])?;
        assert_eq!(model.predict_proba(&query)?, array![[0., 0.5, 0.5]]);
        let reg = BaggingRegressor::new().with_n_estimators(1);
        let y = array![2., 100., 6., 10.];
        assert_eq!(reg.fit(&x, &y)?.predict(&query)?, array![5.]);
        assert!(
            reg.with_bootstrap(false)
                .with_max_samples(Some(5))
                .fit(&x, &y)
                .is_err()
        );
        assert!(reg.with_max_features(Some(0)).fit(&x, &y).is_err());
        Ok(())
    }
}
