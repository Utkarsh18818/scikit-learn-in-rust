use super::{FeatureUnion, FitTransform, Transform};
use crate::{
    Matrix, Result,
    compose::{MixedData, Transformed},
};

/// Number of input samples, used to reject branches that alter row count.
pub trait RowCount {
    fn row_count(&self) -> usize;
}
impl RowCount for Matrix {
    fn row_count(&self) -> usize {
        self.nrows()
    }
}
impl<T> RowCount for MixedData<T> {
    fn row_count(&self) -> usize {
        self.numerical.nrows()
    }
}
impl RowCount for Transformed {
    fn row_count(&self) -> usize {
        self.features().shape().0
    }
}

/// A branch result that can be concatenated into a dense matrix.
pub trait DenseBlock {
    fn into_dense(self) -> Matrix;
}
impl DenseBlock for Matrix {
    fn into_dense(self) -> Matrix {
        self
    }
}
impl DenseBlock for Transformed {
    fn into_dense(self) -> Matrix {
        self.to_dense()
    }
}

/// Fitted branch values, available for inspection.
pub struct FittedFeatureUnion<A, B> {
    pub left: A,
    pub right: B,
}

impl<A, B> FeatureUnion<A, B> {
    pub fn new(left: A, right: B) -> Self {
        Self { left, right }
    }

    pub fn fit<X>(&self, x: &X) -> Result<FittedFeatureUnion<A::Fitted, B::Fitted>>
    where
        X: RowCount,
        A: FitTransform<X>,
        B: FitTransform<X>,
        A::Output: DenseBlock,
        B::Output: DenseBlock,
    {
        if x.row_count() == 0 {
            return Err("expected nonempty rows");
        }
        let fitted = FittedFeatureUnion {
            left: self.left.fit(x)?,
            right: self.right.fit(x)?,
        };
        fitted.transform(x)?;
        Ok(fitted)
    }
}

impl<A, B> FittedFeatureUnion<A, B> {
    pub fn transform<X>(&self, x: &X) -> Result<Matrix>
    where
        X: RowCount,
        A: Transform<X>,
        B: Transform<X>,
        A::Output: DenseBlock,
        B::Output: DenseBlock,
    {
        let rows = x.row_count();
        let left = self.left.transform(x)?.into_dense();
        let right = self.right.transform(x)?.into_dense();
        if rows == 0 || left.nrows() != rows || right.nrows() != rows {
            return Err("branches must preserve nonempty row count");
        }
        let width = left
            .ncols()
            .checked_add(right.ncols())
            .ok_or("feature count overflow")?;
        if width == 0 {
            return Err("transformation produced no features");
        }
        let mut output = Matrix::zeros((rows, width));
        output
            .slice_mut(ndarray::s![.., ..left.ncols()])
            .assign(&left);
        output
            .slice_mut(ndarray::s![.., left.ncols()..])
            .assign(&right);
        Ok(output)
    }
}

impl<X: RowCount, A: FitTransform<X>, B: FitTransform<X>> FitTransform<X> for FeatureUnion<A, B>
where
    A::Output: DenseBlock,
    B::Output: DenseBlock,
{
    type Output = Matrix;
    type Fitted = FittedFeatureUnion<A::Fitted, B::Fitted>;
    fn fit(&self, x: &X) -> Result<Self::Fitted> {
        FeatureUnion::fit(self, x)
    }
}
impl<X: RowCount, A: Transform<X>, B: Transform<X>> Transform<X> for FittedFeatureUnion<A, B>
where
    A::Output: DenseBlock,
    B::Output: DenseBlock,
{
    type Output = Matrix;
    fn transform(&self, x: &X) -> Result<Matrix> {
        FittedFeatureUnion::transform(self, x)
    }
}
