//! Tree ensembles, weighted voting and stacking with out-of-fold predictions.
// Keep the original FerroLearn submodules reachable with `full`.
#[path = "ensemble/adaboost.rs"]
mod native_adaboost;
#[path = "ensemble/bagging.rs"]
mod native_bagging;
mod voting_classifier;
pub use native_adaboost::{
    AdaBoostClassifier, AdaBoostLoss, AdaBoostOptions, AdaBoostRegressor, FittedAdaBoostClassifier,
    FittedAdaBoostRegressor,
};
pub use native_bagging::{
    BaggingClassifier, BaggingOptions, BaggingRegressor, FittedBaggingClassifier,
    FittedBaggingRegressor,
};
pub use voting_classifier::{
    FittedVotingClassifier, ProbabilityPredictor, ProbabilityTrainer, VotingClassifier,
};

mod histogram;
pub use histogram::{
    FittedHistGradientBoostingClassifier, FittedHistGradientBoostingRegressor, HistBoostedTrees,
    HistBoostingOptions, HistGradientBoostingClassifier, HistGradientBoostingRegressor, HistNode,
    HistTree,
};

#[path = "ensemble/random_trees_embedding.rs"]
mod embedding;
#[path = "ensemble/isolation_forest.rs"]
mod isolation;
mod random_partition;
pub use crate::tree::{
    ClassificationCriterion, MaxFeatures,
    boosting::{
        BoostedTrees, BoostingOptions, BoostingStages, FittedGradientBoostingClassifier,
        FittedGradientBoostingRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
    },
    forest::{
        ExtraTreesClassifier, ExtraTreesRegressor, FittedForestClassifier, FittedForestRegressor,
        Forest, ForestOptions, OutOfBag, RandomForestClassifier, RandomForestRegressor,
    },
};
use crate::{Array1, Axis, Labels, Matrix, Result, Vector, check, classes, folds, supervised};
pub use embedding::{FittedRandomTreesEmbedding, RandomTreesEmbedding};
#[cfg(feature = "full")]
pub use ferrolearn_tree as backend;
#[cfg(feature = "full")]
pub use ferrolearn_tree::*;
pub use isolation::{FittedIsolationForest, IsolationForest};

pub type Predictor<T> = Box<dyn Fn(&Matrix) -> Result<Array1<T>> + Send + Sync>;
pub type Trainer<T> = Box<dyn Fn(&Matrix, &Array1<T>) -> Result<Predictor<T>>>;

/// Average the predictions of independently fitted regressors.
pub struct VotingRegressor {
    pub estimators: Vec<Trainer<f64>>,
    /// One weight per estimator; `None` averages uniformly. Like `np.average`,
    /// negative weights are allowed but the sum must be nonzero.
    pub weights: Option<Vec<f64>>,
}

pub struct FittedVotingRegressor {
    models: Vec<Predictor<f64>>,
    weights: Vector,
    total: f64,
    width: usize,
}

impl VotingRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<FittedVotingRegressor> {
        supervised(x, y)?;
        let k = self.estimators.len();
        if k == 0 {
            return Err("empty ensemble");
        }
        let weights = match &self.weights {
            None => Vector::from_elem(k, 1.),
            Some(w) if w.len() != k => return Err("expected one weight per estimator"),
            Some(w) => Vector::from(w.clone()),
        };
        if weights.iter().any(|w| !w.is_finite()) {
            return Err("weights must be finite");
        }
        let total = weights.sum();
        if total == 0. || !total.is_finite() {
            return Err("weights must have a finite nonzero sum");
        }
        let models = self
            .estimators
            .iter()
            .map(|train| train(x, y))
            .collect::<Result<_>>()?;
        Ok(FittedVotingRegressor {
            models,
            weights,
            total,
            width: x.ncols(),
        })
    }
}

impl FittedVotingRegressor {
    /// Each estimator's predictions as one column, in the order given.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut out = Matrix::zeros((x.nrows(), self.models.len()));
        for (mut col, model) in out.columns_mut().into_iter().zip(&self.models) {
            let pred = model(x)?;
            if pred.len() != x.nrows() {
                return Err("base estimator returned wrong row count");
            }
            col.assign(&pred);
        }
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.transform(x)?.dot(&self.weights) / self.total)
    }
}

pub struct StackingRegressor {
    pub folds: usize,
    pub base: Vec<Trainer<f64>>,
    pub final_estimator: Trainer<f64>,
}

pub struct StackingClassifier {
    pub folds: usize,
    pub base: Vec<Trainer<usize>>,
    pub final_estimator: Trainer<usize>,
}

pub struct Stack<T> {
    models: Vec<Predictor<T>>,
    meta: Predictor<T>,
    width: usize,
    encode: Encoder<T>,
}

type Encoder<T> = Box<dyn Fn(&Array1<T>) -> Result<Matrix> + Send + Sync>;

fn stack<T: Clone>(
    x: &Matrix,
    y: &Array1<T>,
    n: usize,
    base: &[Trainer<T>],
    meta: &Trainer<T>,
    encode: Encoder<T>,
) -> Result<Stack<T>> {
    if base.is_empty() {
        return Err("empty ensemble");
    }
    let mut models = Vec::new();
    let splits = folds(x.nrows(), n)?;
    let cols = encode(y)?.ncols();
    let mut z = Matrix::zeros((x.nrows(), cols * base.len()));
    for (j, train) in base.iter().enumerate() {
        for (fit, test) in &splits {
            let model = train(&x.select(Axis(0), fit), &y.select(Axis(0), fit))?;
            let pred = model(&x.select(Axis(0), test))?;
            if pred.len() != test.len() {
                return Err("base estimator returned wrong row count");
            }
            let block = encode(&pred)?;
            for ((r, c), &v) in block.indexed_iter() {
                z[[test[r], j * cols + c]] = v;
            }
        }
        models.push(train(x, y)?);
    }
    Ok(Stack {
        models,
        meta: meta(&z, y)?,
        width: x.ncols(),
        encode,
    })
}

impl<T> Stack<T> {
    pub fn predict(&self, x: &Matrix) -> Result<Array1<T>> {
        check(x, self.width)?;
        let parts = self
            .models
            .iter()
            .map(|m| (self.encode)(&m(x)?))
            .collect::<Result<Vec<_>>>()?;
        let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
        let z = ndarray::concatenate(Axis(1), &views).map_err(|_| "invalid base predictions")?;
        if z.nrows() != x.nrows() {
            return Err("unexpected prediction length");
        }
        (self.meta)(&z)
    }
}

impl StackingRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<Stack<f64>> {
        supervised(x, y)?;
        stack(
            x,
            y,
            self.folds,
            &self.base,
            &self.final_estimator,
            Box::new(|pred| Ok(pred.clone().insert_axis(Axis(1)))),
        )
    }
}

impl StackingClassifier {
    /// One-hot encode hard predictions. Interleave each class for stratified folds.
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Stack<usize>> {
        let labels = classes(x, y)?;
        let mut order: Vec<_> = (0..y.len()).collect();
        order.sort_by_key(|&i| y[i]);
        let encode = move |pred: &Labels| {
            let mut block = Matrix::zeros((pred.len(), labels.len()));
            for (i, v) in pred.iter().enumerate() {
                let j = labels
                    .binary_search(v)
                    .map_err(|_| "unknown class prediction")?;
                block[[i, j]] = 1.;
            }
            Ok(block)
        };
        stack(
            &x.select(Axis(0), &order),
            &y.select(Axis(0), &order),
            self.folds,
            &self.base,
            &self.final_estimator,
            Box::new(encode),
        )
    }
}
