use super::{SelectRows, Split, validate_splits};
use crate::{Labels, Matrix, Result};
use std::collections::HashSet;

/// Pass each fresh estimator and only its held-out rows to the evaluator.
/// Missing training classes would change the response column mapping.
pub(crate) fn cross_fit<F>(
    x: &Matrix,
    y: &Labels,
    splits: &[Split],
    n_classes: usize,
    fit: &impl Fn(&Matrix, &Labels) -> Result<F>,
    mut evaluate: impl FnMut(F, &Matrix, &Labels, &[usize]) -> Result<()>,
) -> Result<()> {
    validate_splits(y.len(), splits)?;
    for split in splits {
        let train_y = y.select_rows(&split.train)?;
        if train_y.iter().collect::<HashSet<_>>().len() != n_classes {
            return Err("each training fold must contain every class");
        }
        let estimator = fit(&x.select_rows(&split.train)?, &train_y)?;
        evaluate(
            estimator,
            &x.select_rows(&split.test)?,
            &y.select_rows(&split.test)?,
            &split.test,
        )?;
    }
    Ok(())
}
