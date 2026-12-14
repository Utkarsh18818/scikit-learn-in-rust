//! Stochastic gradients on dense or compressed sparse rows. `fit` runs
//! multiple epochs; `partial_fit` runs one and retains the learning clock.
use super::{LinearModel, SolverStop};
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, argmax, csr::Features,
    logit::binary_probabilities, mt19937::Mt19937,
};
use ndarray::linalg::general_mat_vec_mul;
use rayon::prelude::*;

mod optimizer;
use optimizer::{Solver, State, seed};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SgdLoss {
    SquaredError,
    Huber(f64),
    EpsilonInsensitive(f64),
    SquaredEpsilonInsensitive(f64),
    Hinge,
    SquaredHinge,
    Perceptron,
    ModifiedHuber,
    LogLoss,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SgdPenalty {
    None,
    L2,
    L1,
    /// Fraction of the penalty assigned to L1.
    ElasticNet(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SgdRate {
    Optimal,
    Constant(f64),
    InvScaling {
        eta0: f64,
        power: f64,
    },
    Adaptive(f64),
    /// Passive-aggressive I, with an upper bound on the step.
    Pa1(f64),
    /// Passive-aggressive II, with a quadratic slack penalty.
    Pa2(f64),
}

#[derive(Clone, Copy, Debug)]
pub struct SgdOptions {
    pub alpha: f64,
    pub penalty: SgdPenalty,
    pub learning_rate: SgdRate,
    pub fit_intercept: bool,
    pub shuffle: bool,
    pub seed: u32,
    /// First sample (one-based) to include in the model average.
    pub average: Option<usize>,
    pub max_iter: usize,
    /// Set to `None` for a fixed number of epochs.
    pub tol: Option<f64>,
    pub n_iter_no_change: usize,
}
impl Default for SgdOptions {
    fn default() -> Self {
        Self {
            alpha: 1e-4,
            penalty: SgdPenalty::L2,
            learning_rate: SgdRate::Optimal,
            fit_intercept: true,
            shuffle: true,
            seed: 0,
            average: None,
            max_iter: 1000,
            tol: Some(1e-3),
            n_iter_no_change: 5,
        }
    }
}

fn validate(x: Features<'_>, w: Option<&Vector>) -> Result<()> {
    x.validate(|_| true)?;
    if let Some(w) = w {
        if w.len() != x.shape().0 || w.iter().any(|v| !v.is_finite() || *v < 0.) {
            return Err("expected one finite nonnegative weight per sample");
        }
        if !w.iter().any(|v| *v > 0.) {
            return Err("sample weights must have positive mass");
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct SGDRegressor {
    pub loss: SgdLoss,
    pub options: SgdOptions,
}

impl Default for SGDRegressor {
    fn default() -> Self {
        Self {
            loss: SgdLoss::SquaredError,
            options: SgdOptions {
                learning_rate: SgdRate::InvScaling {
                    eta0: 0.01,
                    power: 0.25,
                },
                ..Default::default()
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct SgdRegressorFit {
    config: SGDRegressor,
    state: State,
}

impl std::ops::Deref for SgdRegressorFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        self.state.model()
    }
}

impl SGDRegressor {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<SgdRegressorFit> {
        self.train(x.into(), y, None, None, false)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<SgdRegressorFit> {
        self.train(x.into(), y, Some(w), None, false)
    }
    pub fn partial_fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: Option<&Vector>,
    ) -> Result<SgdRegressorFit> {
        self.train(x.into(), y, w, None, true)
    }
    fn train(
        &self,
        x: Features<'_>,
        y: &Vector,
        w: Option<&Vector>,
        old: Option<&State>,
        partial: bool,
    ) -> Result<SgdRegressorFit> {
        validate(x, w)?;
        self.options.validate(self.loss, false)?;
        if y.len() != x.shape().0 || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite response per sample");
        }
        let solver = Solver {
            options: self.options,
            loss: self.loss,
            one_class: false,
        };
        let state = solver.train(
            x,
            |i| (y[i], w.map_or(1., |w| w[i])),
            old,
            partial,
            seed(&mut Mt19937::new(self.options.seed)),
        )?;
        Ok(SgdRegressorFit {
            state,
            config: *self,
        })
    }
}
impl SgdRegressorFit {
    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: Option<&Vector>,
    ) -> Result<()> {
        *self = self.config.train(x.into(), y, w, Some(&self.state), true)?;
        Ok(())
    }
    pub fn n_iter(&self) -> usize {
        self.state.iterations
    }
    pub fn stop_reason(&self) -> SolverStop {
        self.state.stop_reason
    }
    pub fn samples_seen(&self) -> usize {
        self.state.seen
    }
}

#[derive(Clone, Debug, Default)]
pub enum SgdClassWeight {
    #[default]
    Uniform,
    Balanced,
    /// Positive-class multipliers in sorted class order. Binary models
    /// also use the negative class multiplier.
    Values(Vec<f64>),
}

#[derive(Clone, Debug)]
pub struct SGDClassifier {
    pub loss: SgdLoss,
    pub class_weight: SgdClassWeight,
    pub options: SgdOptions,
}

impl Default for SGDClassifier {
    fn default() -> Self {
        Self {
            loss: SgdLoss::Hinge,
            class_weight: SgdClassWeight::Uniform,
            options: Default::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SgdClassifierFit {
    config: SGDClassifier,
    classes: Vec<usize>,
    states: Vec<State>,
}

impl SGDClassifier {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<SgdClassifierFit> {
        self.train(x.into(), y, None, None, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<SgdClassifierFit> {
        self.train(x.into(), y, Some(w), None, None)
    }
    /// Declare all possible classes on the first batch, including absent labels.
    pub fn partial_fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        classes: &[usize],
        w: Option<&Vector>,
    ) -> Result<SgdClassifierFit> {
        self.train(x.into(), y, w, Some(classes), None)
    }
    fn train(
        &self,
        x: Features<'_>,
        y: &Labels,
        w: Option<&Vector>,
        declared: Option<&[usize]>,
        old: Option<&[State]>,
    ) -> Result<SgdClassifierFit> {
        validate(x, w)?;
        self.options.validate(self.loss, true)?;
        let partial = declared.is_some();
        let mut classes = declared.map_or_else(|| y.to_vec(), |v| v.to_vec());
        classes.sort_unstable();
        classes.dedup();
        let k = classes.len();
        if k < 2 || y.len() != x.shape().0 {
            return Err("SGD requires two or more classes and one label per row");
        }
        let mut counts = vec![0; k];
        for label in y {
            let j = classes
                .binary_search(label)
                .map_err(|_| "undeclared SGD class")?;
            counts[j] += 1;
        }
        let factors = match &self.class_weight {
            SgdClassWeight::Uniform => vec![1.; k],
            SgdClassWeight::Balanced if partial => {
                return Err("use fixed class weights with partial_fit");
            }
            SgdClassWeight::Balanced => counts
                .iter()
                .map(|&n| y.len() as f64 / k as f64 / n as f64)
                .collect(),
            SgdClassWeight::Values(v)
                if v.len() == k && v.iter().all(|a| a.is_finite() && *a >= 0.) =>
            {
                v.clone()
            }
            _ => return Err("expected one finite nonnegative weight per class"),
        };
        let solver = Solver {
            options: self.options,
            loss: self.loss,
            one_class: false,
        };
        let binary = k == 2;
        let mut rng = Mt19937::new(self.options.seed);
        let seeds: Vec<_> = (0..if binary { 1 } else { k })
            .map(|_| {
                let mut dataset = Mt19937::new(if binary {
                    self.options.seed
                } else {
                    seed(&mut rng)
                });
                dataset.interval(i32::MAX as usize - 2);
                seed(&mut dataset)
            })
            .collect();
        let states = seeds
            .into_par_iter()
            .enumerate()
            .map(|(j, s)| {
                let positive = if binary { 1 } else { j };
                let negative_weight = if binary { factors[0] } else { 1. };
                solver.train(
                    x,
                    |i| {
                        let (sign, factor) = if y[i] == classes[positive] {
                            (1., factors[positive])
                        } else {
                            (-1., negative_weight)
                        };
                        (sign, factor * w.map_or(1., |w| w[i]))
                    },
                    old.map(|v| &v[j]),
                    partial,
                    s,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SgdClassifierFit {
            config: self.clone(),
            states,
            classes,
        })
    }
}

impl SgdClassifierFit {
    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: Option<&Vector>,
    ) -> Result<()> {
        *self = self
            .config
            .train(x.into(), y, w, Some(&self.classes), Some(&self.states))?;
        Ok(())
    }
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn n_iter(&self) -> usize {
        self.states.iter().map(|s| s.iterations).max().unwrap()
    }
    /// All one-vs-rest fits must meet the stopping test for convergence.
    pub fn stop_reason(&self) -> SolverStop {
        if self
            .states
            .iter()
            .any(|s| s.stop_reason == SolverStop::IterationLimit)
        {
            SolverStop::IterationLimit
        } else {
            self.states[0].stop_reason
        }
    }
    pub fn samples_seen(&self) -> usize {
        self.states.iter().map(|s| s.seen).max().unwrap()
    }
    pub fn weights(&self) -> Matrix {
        Matrix::from_shape_fn(
            (self.states.len(), self.states[0].model().coef.len()),
            |(i, j)| self.states[i].model().coef[j],
        )
    }
    pub fn intercepts(&self) -> Vector {
        Vector::from_iter(self.states.iter().map(|s| s.model().intercept))
    }
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        // All one-vs-rest models share a feature space. Check dense input once
        // and use the same matrix-vector product as dot directly in each column.
        if let Features::Dense(a) = x {
            let width = self.states[0].model().coef.len();
            if a.ncols() != width {
                return Err("feature count mismatch");
            }
            crate::check(a, width)?;
        }
        let mut scores = Matrix::zeros((x.shape().0, self.states.len()));
        for (mut out, state) in scores.columns_mut().into_iter().zip(&self.states) {
            let model = state.model();
            match x {
                Features::Dense(a) => {
                    general_mat_vec_mul(1., a, &model.coef, 0., &mut out);
                    out += model.intercept;
                }
                Features::Sparse(_) => out.assign(&model.predict(x)?),
            }
        }
        Ok(scores)
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |r| {
            self.classes[if r.len() == 1 {
                usize::from(r[0] > 0.)
            } else {
                argmax(r)
            }]
        }))
    }
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut scores = self.decision_function(x)?;
        let probabilities: fn(f64) -> [f64; 2] = match self.config.loss {
            SgdLoss::LogLoss => binary_probabilities,
            SgdLoss::ModifiedHuber => |v| {
                let p = 0.5 * (v.clamp(-1., 1.) + 1.);
                [1. - p, p]
            },
            _ => return Err("probabilities require log loss or modified Huber"),
        };
        if scores.ncols() == 1 {
            let mut out = Matrix::zeros((scores.nrows(), 2));
            for (row, &z) in out
                .as_slice_mut()
                .unwrap()
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&scores)
            {
                *row = probabilities(z);
            }
            return Ok(out);
        }
        scores.mapv_inplace(|v| probabilities(v)[1]);
        for mut row in scores.rows_mut() {
            let total = row.sum();
            if total == 0. {
                let p = 1. / row.len() as f64;
                row.fill(p);
            } else {
                row /= total;
            }
        }
        Ok(scores)
    }
}

/// Online linear novelty detection. `nu` takes the place of alpha and
/// sets the offset drift. The slopes always use the L2 penalty.
#[derive(Clone, Copy, Debug)]
pub struct SGDOneClassSVM {
    pub nu: f64,
    pub options: SgdOptions,
}
impl Default for SGDOneClassSVM {
    fn default() -> Self {
        Self {
            nu: 0.5,
            options: Default::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SgdOutlierFit {
    config: SGDOneClassSVM,
    state: State,
}
impl SGDOneClassSVM {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<SgdOutlierFit> {
        self.train(x.into(), None, None, false)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<SgdOutlierFit> {
        self.train(x.into(), Some(w), None, false)
    }
    pub fn partial_fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: Option<&Vector>,
    ) -> Result<SgdOutlierFit> {
        self.train(x.into(), w, None, true)
    }
    fn train(
        &self,
        x: Features<'_>,
        w: Option<&Vector>,
        old: Option<&State>,
        partial: bool,
    ) -> Result<SgdOutlierFit> {
        validate(x, w)?;
        let options = SgdOptions {
            alpha: self.nu,
            penalty: SgdPenalty::L2,
            ..self.options
        };
        if !(self.nu > 0. && self.nu <= 1.)
            || matches!(options.learning_rate, SgdRate::Pa1(_) | SgdRate::Pa2(_))
        {
            return Err("expected nu in (0,1] and a one-class learning rate");
        }
        options.validate(SgdLoss::Hinge, true)?;
        let solver = Solver {
            options,
            loss: SgdLoss::Hinge,
            one_class: true,
        };
        let state = solver.train(
            x,
            |i| (1., w.map_or(1., |w| w[i])),
            old,
            partial,
            seed(&mut Mt19937::new(options.seed)),
        )?;
        Ok(SgdOutlierFit {
            state,
            config: *self,
        })
    }
}
impl SgdOutlierFit {
    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        w: Option<&Vector>,
    ) -> Result<()> {
        *self = self.config.train(x.into(), w, Some(&self.state), true)?;
        Ok(())
    }
    pub fn n_iter(&self) -> usize {
        self.state.iterations
    }
    pub fn stop_reason(&self) -> SolverStop {
        self.state.stop_reason
    }
    pub fn samples_seen(&self) -> usize {
        self.state.seen
    }
    pub fn coef(&self) -> &Vector {
        &self.state.model().coef
    }
    pub fn offset(&self) -> f64 {
        1. - self.state.model().intercept
    }
    pub fn score_samples<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        self.state.model().raw_scores(x)
    }
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        Ok(self.score_samples(x)? - self.offset())
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array1<i32>> {
        Ok(self
            .decision_function(x)?
            .mapv(|d| if d >= 0. { 1 } else { -1 }))
    }
}
