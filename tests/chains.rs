use sklearn_rust::{
    Matrix, Result, array,
    linear_model::{Ridge, RidgeClassifier},
    multiclass::BinaryModel,
    multioutput::{ChainMethod, ChainOrder, ClassifierChain, RegressorChain},
    neighbors::KNeighborsClassifier,
};

#[test]
fn regression_trains_on_truth_then_appends_predictions_in_chain_order() -> Result<()> {
    let x = array![[-1.], [1.]];
    let y = array![[-2., -1.], [2., 1.]];
    let mut reg = RegressorChain::new(Ridge::new(2.));
    reg.order = ChainOrder::Explicit(vec![1, 0]);
    let fit = reg.fit(&x, &y)?;
    // y1 = x gives beta = 1/2. Training against [x, y1] for y0 = 2x
    // gives the system [[4,2],[2,4]] beta = [4,4].
    let second = &fit.estimators()[1];
    assert_eq!(second.coef.len(), 2);
    assert!(second.coef.iter().all(|v| (v - 2. / 3.).abs() < 1e-14));
    let p = fit.predict(&array![[3.]])?;
    assert!((p[[0, 1]] - 1.5).abs() < 1e-14);
    assert!((p[[0, 0]] - 3.).abs() < 1e-14);
    assert!((fit.score(&x, &y)? - 0.75).abs() < 1e-14);
    assert!(fit.predict(&array![[0., 1.]]).is_err());
    Ok(())
}

#[test]
fn contiguous_held_out_regression_has_opposite_slope() -> Result<()> {
    let mut reg = RegressorChain::new(Ridge::new(4.));
    reg.cv = Some(2);
    let x = Matrix::zeros((4, 1));
    let y = array![[0., 0.], [0., 0.], [2., 2.], [2., 2.]];
    let fit = reg.fit(&x, &y)?;
    // Fold means give [2,2,0,0], not the full-data mean of 1. The
    // second model sees centered cross-product -4 and scatter 4.
    let second = &fit.estimators()[1];
    assert!((second.coef[1] + 0.5).abs() < 1e-14);
    assert!((second.intercept - 1.5).abs() < 1e-14);
    assert_eq!(fit.predict(&array![[1.]])?, array![[1., 1.]]);
    Ok(())
}

#[test]
fn requested_response_is_distinct_from_the_feature_sent_down_the_chain() -> Result<()> {
    let mut clf = ClassifierChain::new(KNeighborsClassifier::new().with_n_neighbors(3));
    clf.order = ChainOrder::Explicit(vec![1, 0]);
    let x = array![[0.], [0.1], [0.2], [0.65]];
    let y = array![[1, 1], [0, 1], [0, 0], [1, 1]];
    let q = array![[0.]];
    // First prediction: 1, with p=2/3. With 1 appended, the second
    // classifier sees neighbors 0,1,3. With 2/3 it sees 0,1,2.
    let hard = clf.fit(&x, &y)?;
    assert_eq!(hard.predict(&q)?, array![[1, 1]]);
    assert_eq!(hard.predict_proba(&q)?, array![[2. / 3., 2. / 3.]]);
    assert!(hard.decision_function(&q).is_err());
    clf.chain_method = ChainMethod::PredictProba;
    let soft = clf.fit(&x, &y)?;
    assert_eq!(soft.predict(&q)?, array![[0, 1]]);
    assert_eq!(soft.predict_proba(&q)?, array![[1. / 3., 2. / 3.]]);
    assert_eq!(soft.score(&q, &array![[1, 1]])?, 0.);
    Ok(())
}

#[test]
fn stratified_held_out_margins_feed_the_next_classifier() -> Result<()> {
    let mut clf = ClassifierChain::new(RidgeClassifier::default());
    clf.cv = Some(2);
    clf.chain_method = ChainMethod::DecisionFunction;
    let x = Matrix::zeros((6, 1));
    let y = array![[0, 1], [1, 1], [1, 0], [0, 1], [0, 0], [1, 0]];
    let fit = clf.fit(&x, &y)?;
    // Fold 0 holds rows 0,1,3 out: their margin is +1/3, the others
    // get -1/3. Signed targets in output 1 give slope 2 / (2/3 + 1).
    let BinaryModel::Fitted(second) = &fit.estimators()[1] else {
        panic!("nonconstant target");
    };
    assert!((second.model.coef[[0, 1]] - 1.2).abs() < 1e-12);
    let scores = fit.decision_function(&array![[0.]])?;
    assert!(scores.iter().all(|v| v.abs() < 1e-12));
    assert!(fit.predict_proba(&x).is_err());
    Ok(())
}

#[test]
fn seeded_permutation_constants_and_invalid_chain_configuration() -> Result<()> {
    let mut clf = ClassifierChain::new(RidgeClassifier::default());
    let x = array![[-1.], [1.]];
    let y = array![[0, 1, 1, 0], [0, 1, 1, 0]];
    clf.order = ChainOrder::Random(0);
    let fit = clf.fit(&x, &y)?;
    assert_eq!(fit.order(), [2, 3, 1, 0]); // RandomState(0).permutation(4)
    assert_eq!(fit.predict(&x)?, y);
    assert_eq!(fit.predict_proba(&x)?, y.mapv(|v| v as f64));
    assert_eq!(
        fit.decision_function(&array![[0.]])?,
        array![[-1., 1., 1., -1.]]
    );
    for order in [vec![0, 1], vec![0, 0, 2, 3], vec![1, 2, 3, 4]] {
        clf.order = ChainOrder::Explicit(order);
        assert!(clf.fit(&x, &y).is_err());
    }
    clf.order = ChainOrder::Natural;
    assert!(clf.fit(&x, &array![[0], [2]]).is_err());
    clf.cv = Some(3);
    assert!(clf.fit(&x, &y).is_err());
    Ok(())
}
