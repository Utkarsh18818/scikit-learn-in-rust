use sklearn_rust::{
    Matrix, Result, Vector, array,
    feature_selection::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector},
};

#[test]
fn elimination_ranking_ties_and_transform() -> Result<()> {
    let x = array![[1., 2., 3., 4.], [5., 6., 7., 8.]];
    let y = array![0., 1.];
    let fit = |x: &Matrix, _: &Vector| Ok(Vector::ones(x.ncols()));
    let importance = |m: &Vector| Ok(m.clone());
    let r = RFE {
        n_features: Some(2),
        step: 1,
    }
    .fit(&x, &y, fit, importance)?;
    assert_eq!(r.indices, [2, 3]);
    assert_eq!(r.ranking, [3, 2, 1, 1]);
    assert_eq!(r.transform(&x)?, array![[3., 4.], [7., 8.]]);
    assert!(r.transform(&array![[1., 2.]]).is_err());
    let model = SelectFromModel { threshold: 1. }.fit(&x, &y, fit, importance)?;
    assert_eq!(model.indices, [0, 1, 2, 3]);
    let model = SelectFromModel { threshold: 2. }.fit(
        &x,
        &y,
        |_: &Matrix, _: &Vector| Ok(array![-3., 1., 2., 0.]),
        importance,
    )?;
    assert_eq!(model.indices, [0, 2]);
    assert_eq!(model.transform(&x)?, array![[1., 3.], [5., 7.]]);
    let stepped = RFE {
        n_features: Some(1),
        step: 2,
    }
    .fit(&x, &y, fit, importance)?;
    assert_eq!(stepped.ranking, [3, 3, 2, 1]);
    assert!(
        RFE {
            n_features: Some(1),
            step: 0
        }
        .fit(&x, &y, fit, importance)
        .is_err()
    );
    Ok(())
}

#[test]
fn cv_is_deterministic_and_fits_only_training_rows() -> Result<()> {
    let x = array![
        [0., 10., 1.],
        [1., 11., 1.],
        [2., 12., 1.],
        [3., 13., 1.],
        [4., 14., 1.],
        [5., 15., 1.]
    ];
    let y = array![0., 1., 2., 3., 4., 5.];
    let fit = |x: &Matrix, y: &Vector| {
        assert_eq!(x.nrows(), y.len());
        Ok(y.clone())
    };
    let importance = |_: &Vector| Ok(array![1., 1., 1.]);
    let score = |trained: &Vector, _: &Matrix, test: &Vector| {
        assert!(test.iter().all(|v| !trained.iter().any(|t| t == v)));
        Ok(1.)
    };
    let s = SequentialFeatureSelector {
        n_features: Some(2),
        backward: false,
        folds: 3,
    };
    assert_eq!(s.fit(&x, &y, fit, score)?.indices, [0, 1]);
    assert_eq!(s.fit(&x, &y, fit, score)?.indices, [0, 1]);
    let backward = SequentialFeatureSelector {
        backward: true,
        ..s
    };
    assert_eq!(backward.fit(&x, &y, fit, score)?.indices, [1, 2]);
    // Use a width-aware importance callback; the final full-data refit is not scored.
    let fit_width = |x: &Matrix, y: &Vector| Ok((x.ncols(), y.clone()));
    let importance_width = |m: &(usize, Vector)| Ok(Vector::ones(m.0));
    let score_width = |m: &(usize, Vector), _: &Matrix, test: &Vector| {
        assert!(test.iter().all(|v| !m.1.iter().any(|t| t == v)));
        Ok(1.)
    };
    let r = RFECV {
        min_features: 1,
        step: 1,
        folds: 3,
    }
    .fit(&x, &y, fit_width, importance_width, score_width)?;
    assert_eq!(r.indices, [2]);
    assert_eq!(r.cv_scores, [1., 1., 1.]);
    assert!(RFE::default().fit(&x, &y, fit, importance).is_err());
    Ok(())
}
