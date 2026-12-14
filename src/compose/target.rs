use super::TransformedTargetRegressor;
use crate::{
    Result, Vector,
    pipeline::{FitEstimator, FitTransform, Predict, RowCount, Transform},
};

/// Inverse of a fitted transformation.
pub trait InverseTransform<X> {
    fn inverse_transform(&self, x: &X) -> Result<X>;
}

/// Population standardization of a single finite target; constant scale is 1.
#[derive(Clone, Copy, Default)]
pub struct StandardTargetScaler;

/// Training mean and scale used for both target transformation directions.
pub struct TargetScale {
    pub mean: f64,
    pub scale: f64,
}

impl FitTransform<Vector> for StandardTargetScaler {
    type Output = Vector;
    type Fitted = TargetScale;
    fn fit(&self, y: &Vector) -> Result<TargetScale> {
        if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
            return Err("expected nonempty finite targets");
        }
        let mean = y.sum() / y.len() as f64;
        let scale = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
        if !mean.is_finite() || !scale.is_finite() {
            return Err("target statistics must be finite");
        }
        Ok(TargetScale {
            mean,
            scale: if scale == 0. { 1. } else { scale },
        })
    }
}
impl Transform<Vector> for TargetScale {
    type Output = Vector;
    fn transform(&self, y: &Vector) -> Result<Vector> {
        map_target(y, |v| (v - self.mean) / self.scale)
    }
}
impl InverseTransform<Vector> for TargetScale {
    fn inverse_transform(&self, y: &Vector) -> Result<Vector> {
        map_target(y, |v| v * self.scale + self.mean)
    }
}
fn map_target(y: &Vector, f: impl Fn(f64) -> f64) -> Result<Vector> {
    if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected nonempty finite targets");
    }
    let out = y.mapv(f);
    if out.iter().any(|v| !v.is_finite()) {
        return Err("transformed targets must be finite");
    }
    Ok(out)
}

/// Fitted target transformer and regressor.
pub struct FittedTargetRegressor<T, E> {
    pub transformer: T,
    pub regressor: E,
}

impl<T, E> TransformedTargetRegressor<T, E> {
    pub fn new(transformer: T, regressor: E) -> Self {
        Self {
            transformer,
            regressor,
        }
    }
    pub fn fit<X: RowCount, F>(
        &self,
        x: &X,
        y: &Vector,
    ) -> Result<FittedTargetRegressor<F, E::Fitted>>
    where
        T: FitTransform<Vector, Output = Vector, Fitted = F>,
        F: Transform<Vector, Output = Vector> + InverseTransform<Vector>,
        E: FitEstimator<X, Vector>,
    {
        if x.row_count() == 0 || x.row_count() != y.len() || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target per sample");
        }
        let transformer = self.transformer.fit(y)?;
        let transformed = transformer.transform(y)?;
        if transformed.len() != y.len() || transformed.iter().any(|v| !v.is_finite()) {
            return Err("target transform must preserve finite rows");
        }
        let regressor = self.regressor.fit(x, &transformed)?;
        Ok(FittedTargetRegressor {
            transformer,
            regressor,
        })
    }
}
impl<T, E> FittedTargetRegressor<T, E> {
    pub fn predict<X: RowCount>(&self, x: &X) -> Result<Vector>
    where
        T: InverseTransform<Vector>,
        E: Predict<X, Output = Vector>,
    {
        if x.row_count() == 0 {
            return Err("expected nonempty rows");
        }
        let y = self.regressor.predict(x)?;
        if y.len() != x.row_count() || y.iter().any(|v| !v.is_finite()) {
            return Err("regressor must predict one finite value per sample");
        }
        let out = self.transformer.inverse_transform(&y)?;
        if out.len() != y.len() || out.iter().any(|v| !v.is_finite()) {
            return Err("inverse must preserve finite rows");
        }
        Ok(out)
    }
}
impl<X: RowCount, T, E, F> FitEstimator<X, Vector> for TransformedTargetRegressor<T, E>
where
    T: FitTransform<Vector, Output = Vector, Fitted = F>,
    F: Transform<Vector, Output = Vector> + InverseTransform<Vector>,
    E: FitEstimator<X, Vector>,
{
    type Fitted = FittedTargetRegressor<F, E::Fitted>;
    fn fit(&self, x: &X, y: &Vector) -> Result<Self::Fitted> {
        TransformedTargetRegressor::fit(self, x, y)
    }
}
impl<X: RowCount, T: InverseTransform<Vector>, E: Predict<X, Output = Vector>> Predict<X>
    for FittedTargetRegressor<T, E>
{
    type Output = Vector;
    fn predict(&self, x: &X) -> Result<Vector> {
        FittedTargetRegressor::predict(self, x)
    }
}
