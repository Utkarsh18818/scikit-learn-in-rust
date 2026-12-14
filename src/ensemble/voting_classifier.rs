use super::{Predictor, Trainer};
use crate::{Axis, Labels, Matrix, Result, argmax, check, classes};

/// Return one probability row per query, columns in sorted training-label order.
pub type ProbabilityPredictor = Box<dyn Fn(&Matrix) -> Result<Matrix> + Send + Sync>;
/// Fit a probability predictor using the original labels, without recoding.
pub type ProbabilityTrainer = Box<dyn Fn(&Matrix, &Labels) -> Result<ProbabilityPredictor>>;

enum Voters<H, S> {
    Hard(Vec<H>),
    Soft(Vec<S>),
}

/// Weighted hard or soft voting on dense finite rows × features and one
/// `usize` label per row. Trainers run sequentially on the entire input.
/// Voting draws no randomness; seed stochastic trainers individually.
/// Exact ties favor the smallest label. No mixing hard and soft predictors.
pub struct VotingClassifier {
    base: Voters<Trainer<usize>, ProbabilityTrainer>,
    weights: Vec<f64>,
}

pub struct FittedVotingClassifier {
    models: Voters<Predictor<usize>, ProbabilityPredictor>,
    weights: Vec<f64>,
    classes: Vec<usize>,
    width: usize,
}

impl VotingClassifier {
    /// Hard voting (default): one vote per trainer, using original labels.
    pub fn new(base: Vec<Trainer<usize>>) -> Self {
        Self {
            weights: vec![1.; base.len()],
            base: Voters::Hard(base),
        }
    }

    /// Average probability rows, equally weighted by default. Each trainer
    /// must emit **all** classes in sorted order, including absent predictions.
    pub fn soft(base: Vec<ProbabilityTrainer>) -> Self {
        Self {
            weights: vec![1.; base.len()],
            base: Voters::Soft(base),
        }
    }

    /// One finite nonnegative weight per trainer, with positive finite sum.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = weights;
        self
    }

    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<FittedVotingClassifier> {
        let classes = classes(x, y)?;
        let count = match &self.base {
            Voters::Hard(base) => base.len(),
            Voters::Soft(base) => base.len(),
        };
        let sum: f64 = self.weights.iter().sum();
        if count != self.weights.len()
            || self.weights.iter().any(|&w| w < 0.)
            || !sum.is_finite()
            || sum <= 0.
        {
            return Err(
                "expected nonempty voters and nonnegative weights with positive finite sum",
            );
        }
        let models = match &self.base {
            Voters::Hard(base) => {
                Voters::Hard(base.iter().map(|fit| fit(x, y)).collect::<Result<_>>()?)
            }
            Voters::Soft(base) => {
                Voters::Soft(base.iter().map(|fit| fit(x, y)).collect::<Result<_>>()?)
            }
        };
        Ok(FittedVotingClassifier {
            models,
            weights: self.weights.clone(),
            classes,
            width: x.ncols(),
        })
    }
}

impl FittedVotingClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let scores = match &self.models {
            Voters::Hard(models) => {
                check(x, self.width)?;
                let mut votes = Matrix::zeros((x.nrows(), self.classes.len()));
                for (model, &weight) in models.iter().zip(&self.weights) {
                    let labels = model(x)?;
                    if labels.len() != x.nrows() {
                        return Err("voter returned wrong row count");
                    }
                    for (i, label) in labels.iter().enumerate() {
                        let j = self
                            .classes
                            .binary_search(label)
                            .map_err(|_| "unknown class prediction")?;
                        votes[[i, j]] += weight;
                    }
                }
                votes
            }
            Voters::Soft(_) => self.predict_proba(x)?,
        };
        Ok(scores.map_axis(Axis(1), |row| self.classes[argmax(row)]))
    }

    /// Weighted probabilities in sorted class order. Hard voting returns an error.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let Voters::Soft(models) = &self.models else {
            return Err("predict_proba requires soft voting");
        };
        check(x, self.width)?;
        let mut out = Matrix::zeros((x.nrows(), self.classes.len()));
        for (model, &weight) in models.iter().zip(&self.weights) {
            let p = model(x)?;
            if p.dim() != out.dim()
                || p.iter().any(|v| !(0.0..=1.0).contains(v))
                || p.rows()
                    .into_iter()
                    .any(|row| (row.sum() - 1.).abs() > 1e-8)
            {
                return Err("expected one probability distribution per query over all classes");
            }
            out.scaled_add(weight, &p);
        }
        out /= self.weights.iter().sum::<f64>();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, dummy::DummyClassifier, tree::DecisionTreeClassifier};

    fn majority() -> Trainer<usize> {
        Box::new(|x, y| {
            let m = DummyClassifier::fit(x, y)?;
            Ok(Box::new(move |q| m.predict(q)))
        })
    }

    fn tree() -> Trainer<usize> {
        Box::new(|x, y| {
            let m = DecisionTreeClassifier::new().fit(x, y)?;
            Ok(Box::new(move |q| m.predict(q)))
        })
    }

    #[test]
    fn weights_break_ties_between_heterogeneous_voters() -> Result<()> {
        let x = array![[0.], [1.], [2.]];
        let y = array![11, 11, 2];
        let tied = VotingClassifier::new(vec![majority(), tree()]).fit(&x, &y)?;
        assert_eq!(tied.predict(&x)?, y);
        assert!(tied.predict_proba(&x).is_err());
        let weighted = VotingClassifier::new(vec![majority(), tree()])
            .with_weights(vec![2., 1.])
            .fit(&x, &y)?;
        assert_eq!(weighted.predict(&x)?, array![11, 11, 11]);
        Ok(())
    }

    #[test]
    fn reject_malformed_voters_and_weights() -> Result<()> {
        let x = array![[0.], [1.]];
        let y = array![3, 7];
        let invalid =
            VotingClassifier::new(vec![Box::new(|_, _| Ok(Box::new(|_| Ok(array![3, 5]))))]);
        assert!(invalid.fit(&x, &y)?.predict(&x).is_err());
        let invalid = VotingClassifier::soft(vec![Box::new(|_, _| {
            Ok(Box::new(|_| Ok(Matrix::ones((2, 2)))))
        })]);
        assert!(invalid.fit(&x, &y)?.predict(&x).is_err());
        for weights in [vec![], vec![-1.], vec![0.], vec![f64::NAN]] {
            assert!(
                VotingClassifier::new(vec![majority()])
                    .with_weights(weights)
                    .fit(&x, &y)
                    .is_err()
            );
        }
        Ok(())
    }
}
