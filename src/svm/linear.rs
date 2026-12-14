use super::{ClassWeight, SolverStatus, classification, regression, stopping};
use crate::{Labels, Matrix, Result, Vector, argmax, check, csr::Features, mt19937::Mt19937};

/// Minimize half the squared weight norm plus C times the sum of losses.
/// The optional bias is the weight of a synthetic, regularized feature.
#[derive(Clone, Copy, Debug)]
pub struct LinearOptions {
    pub c: f64,
    pub fit_intercept: bool,
    pub intercept_scaling: f64,
    pub tol: f64,
    pub max_iter: usize,
    pub seed: u32,
}

impl Default for LinearOptions {
    fn default() -> Self {
        Self {
            c: 1.,
            fit_intercept: true,
            intercept_scaling: 1.,
            tol: 1e-4,
            max_iter: 1000,
            seed: 0,
        }
    }
}

/// L2-regularized binary or one-vs-rest classifier.
#[derive(Clone, Debug)]
pub struct LinearSVC {
    /// Use squared hinge loss (default) instead of hinge loss.
    pub squared: bool,
    /// In multiclass one-vs-rest fits, only the positive class receives
    /// its multiplier. Binary fits use both class multipliers.
    pub class_weight: ClassWeight,
    pub options: LinearOptions,
}

impl Default for LinearSVC {
    fn default() -> Self {
        Self {
            squared: true,
            class_weight: ClassWeight::Uniform,
            options: LinearOptions::default(),
        }
    }
}

/// L2-regularized epsilon-insensitive regression.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinearSVR {
    pub epsilon: f64,
    /// Square the distance beyond the epsilon tube.
    pub squared: bool,
    pub options: LinearOptions,
}

#[derive(Clone, Debug)]
pub struct LinearSVCFit {
    pub classes: Vec<usize>,
    /// One row for the higher binary label, otherwise one per class.
    pub coef: Matrix,
    pub intercept: Vector,
    /// Signed dual coefficients, with training samples along columns.
    pub dual_coef: Matrix,
    pub status: Vec<SolverStatus>,
}

#[derive(Clone, Debug)]
pub struct LinearSVRFit {
    pub coef: Vector,
    pub intercept: f64,
    /// Signed dual coefficients in training order.
    pub dual_coef: Vector,
    pub status: SolverStatus,
}

fn score(x: Features<'_>, i: usize, coef: &Vector, bias: f64) -> f64 {
    let mut value = bias;
    x.visit(i, |j, v| value += coef[j] * v);
    value
}

struct Coordinate {
    lower: f64,
    upper: f64,
    norm: f64,
    diagonal: f64,
}

impl LinearOptions {
    // Signed dual u: minimize ||X' u||²/2 - y'u + eps ||u||₁.
    // Squared loss replaces the C box by u_i²/(4 C_i). Classification
    // additionally restricts the sign to y_i, with y_i in {-1,+1}.
    fn solve(
        self,
        x: Features<'_>,
        y: &Vector,
        costs: &Vector,
        squared: bool,
        tube: Option<f64>,
    ) -> Result<LinearSVRFit> {
        stopping(self.max_iter, self.tol)?;
        let scale = self.intercept_scaling;
        if self.fit_intercept && (!scale.is_finite() || scale <= 0.) {
            return Err("expected finite positive intercept scaling");
        }
        let bias_norm = if self.fit_intercept {
            scale * scale
        } else {
            0.
        };
        let eps = tube.unwrap_or(0.);
        let (n, p) = x.shape();
        let mut coords = Vec::with_capacity(n);
        let mut order = Vec::new();
        for (i, &cost) in costs.iter().enumerate() {
            let mut norm = bias_norm;
            x.visit(i, |_, v| norm += v * v);
            let quadratic = squared && cost > 0.;
            let diagonal = if quadratic { 0.5 / cost } else { 0. };
            if !(norm + diagonal).is_finite() {
                return Err("linear SVM curvature overflow; rescale inputs");
            }
            let cap = if quadratic { f64::INFINITY } else { cost };
            coords.push(Coordinate {
                lower: if tube.is_some() || y[i] < 0. {
                    -cap
                } else {
                    0.
                },
                upper: if tube.is_some() || y[i] > 0. { cap } else { 0. },
                norm,
                diagonal,
            });
            if cost > 0. {
                order.push(i);
            }
        }
        let mut rng = Mt19937::new(self.seed);
        let mut coef = Vector::zeros(p);
        let mut intercept = 0.;
        let mut dual = Vector::zeros(n);
        for n_iter in 1..=self.max_iter {
            rng.shuffle(&mut order);
            for &i in &order {
                let q = &coords[i];
                let residual = y[i] - score(x, i, &coef, intercept) + dual[i] * q.norm;
                let curvature = q.norm + q.diagonal;
                // For an empty row and no bias the loss is constant in
                // the primal; the dual subproblem can be purely linear.
                let optimum = if residual > eps {
                    if curvature == 0. {
                        q.upper
                    } else {
                        (residual - eps) / curvature
                    }
                } else if residual < -eps {
                    if curvature == 0. {
                        q.lower
                    } else {
                        (residual + eps) / curvature
                    }
                } else {
                    0.
                };
                let next = optimum.clamp(q.lower, q.upper);
                let step = next - dual[i];
                if !residual.is_finite() || !step.is_finite() {
                    return Err("nonfinite linear SVM update");
                }
                if step != 0. {
                    dual[i] = next;
                    x.visit(i, |j, v| coef[j] += step * v);
                    intercept += step * bias_norm;
                }
            }
            // Evaluate both one-sided derivatives at the *same* iterate.
            let mut violation = 0.0_f64;
            for &i in &order {
                let q = &coords[i];
                let g = score(x, i, &coef, intercept) - y[i] + q.diagonal * dual[i];
                if !g.is_finite() {
                    return Err("nonfinite linear SVM gradient");
                }
                if dual[i] < q.upper {
                    violation = violation.max(-g + if dual[i] < 0. { eps } else { -eps });
                }
                if dual[i] > q.lower {
                    violation = violation.max(g + if dual[i] > 0. { eps } else { -eps });
                }
            }
            let converged = violation <= self.tol;
            if converged || n_iter == self.max_iter {
                return Ok(LinearSVRFit {
                    coef,
                    intercept,
                    dual_coef: dual,
                    status: SolverStatus {
                        n_iter,
                        violation,
                        converged,
                    },
                });
            }
        }
        unreachable!()
    }
}

impl LinearSVC {
    pub fn new(c: f64) -> Self {
        Self {
            options: LinearOptions {
                c,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LinearSVCFit> {
        self.train(x.into(), y, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<LinearSVCFit> {
        self.train(x.into(), y, Some(w))
    }

    fn train(&self, x: Features<'_>, y: &Labels, w: Option<&Vector>) -> Result<LinearSVCFit> {
        let (classes, costs) = classification(x, y, self.options.c, w, &self.class_weight)?;
        let k = if classes.len() == 2 { 1 } else { classes.len() };
        let mut coef = Matrix::zeros((k, x.shape().1));
        let mut dual_coef = Matrix::zeros((k, y.len()));
        let mut intercept = Vector::zeros(k);
        let mut status = Vec::with_capacity(k);
        for j in 0..k {
            let positive = classes[if k == 1 { 1 } else { j }];
            let signs = y.mapv(|label| if label == positive { 1. } else { -1. });
            // LIBLINEAR uses the base penalty for the pooled negative
            // class, retaining the individual sample weights on both sides.
            let ovr_costs =
                (k > 1 && !matches!(self.class_weight, ClassWeight::Uniform)).then(|| {
                    Vector::from_shape_fn(y.len(), |i| {
                        if y[i] == positive {
                            costs[i]
                        } else {
                            self.options.c * w.map_or(1., |weights| weights[i])
                        }
                    })
                });
            let fit = self.options.solve(
                x,
                &signs,
                ovr_costs.as_ref().unwrap_or(&costs),
                self.squared,
                None,
            )?;
            coef.row_mut(j).assign(&fit.coef);
            dual_coef.row_mut(j).assign(&fit.dual_coef);
            intercept[j] = fit.intercept;
            status.push(fit.status);
        }
        Ok(LinearSVCFit {
            classes,
            coef,
            intercept,
            dual_coef,
            status,
        })
    }
}

impl LinearSVCFit {
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        x.validate(|_| true)?;
        if x.shape().1 != self.coef.ncols() {
            return Err("feature count mismatch");
        }
        let mut scores = match x {
            Features::Dense(a) => a.dot(&self.coef.t()),
            Features::Sparse(a) => a.dot_transposed(&self.coef),
        };
        scores += &self.intercept;
        check(&scores, self.coef.nrows())?;
        Ok(scores)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        let scores = self.decision_function(x)?;
        Ok(Labels::from_iter(scores.rows().into_iter().map(|row| {
            self.classes[if row.len() == 1 {
                usize::from(row[0] > 0.)
            } else {
                argmax(row)
            }]
        })))
    }
}

impl LinearSVR {
    pub fn new(c: f64) -> Self {
        Self {
            options: LinearOptions {
                c,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearSVRFit> {
        self.train(x.into(), y, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<LinearSVRFit> {
        self.train(x.into(), y, Some(w))
    }

    fn train(&self, x: Features<'_>, y: &Vector, w: Option<&Vector>) -> Result<LinearSVRFit> {
        let costs = regression(x, y, self.options.c, w, self.epsilon)?;
        self.options
            .solve(x, y, &costs, self.squared, Some(self.epsilon))
    }
}

impl LinearSVRFit {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let x = x.into();
        x.validate(|_| true)?;
        if x.shape().1 != self.coef.len() {
            return Err("feature count mismatch");
        }
        let out = Vector::from_shape_fn(x.shape().0, |i| score(x, i, &self.coef, self.intercept));
        if out.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite prediction");
        }
        Ok(out)
    }
}
