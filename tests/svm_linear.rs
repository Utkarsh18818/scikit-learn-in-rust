use sklearn_rust::{
    array,
    csr::Features,
    svm::{ClassWeight, LinearOptions, LinearSVC, LinearSVR},
};

#[test]
fn hinge_and_squared_hinge_have_different_optimal_margins() {
    let x = array![[-1.], [1.]];
    let y = array![3, 9];
    for (squared, margin) in [(true, 0.8), (false, 1.)] {
        let fit = LinearSVC {
            squared,
            ..Default::default()
        }
        .fit(&x, &y)
        .unwrap();
        assert!(fit.status[0].converged);
        assert!((fit.coef[[0, 0]] - margin).abs() < 1e-12);
        assert!(fit.intercept[0].abs() < 1e-12);
        assert_eq!(fit.dual_coef, array![[-margin / 2., margin / 2.]]);
        assert_eq!(fit.predict(&array![[0.], [2.]]).unwrap(), array![3, 9]);
    }
}

#[test]
fn regularized_bias_and_imbalance() {
    let x = array![[0.], [0.], [0.], [0.]];
    let y = array![1, 1, 1, 8];
    let mut model = LinearSVC {
        options: LinearOptions {
            intercept_scaling: 2.,
            tol: 1e-9,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = model.fit(&x, &y).unwrap();
    assert!((fit.intercept[0] + 16. / 33.).abs() < 1e-8);
    model.class_weight = ClassWeight::Balanced;
    assert!(model.fit(&x, &y).unwrap().intercept[0].abs() < 1e-8);
    model.class_weight = ClassWeight::Values(vec![1., 4.]);
    assert_eq!(
        model.fit(&x, &y).unwrap().predict(&x).unwrap(),
        array![8, 8, 8, 8]
    );
    assert!(
        model
            .fit_with_sample_weight(&x, &y, &array![1., 1., 1., 0.])
            .is_err()
    );
}

#[test]
fn sparse_one_vs_rest_and_honest_budget() {
    let x = array![[1., 0.], [2., 0.], [0., 1.], [0., 2.], [-1., -1.]];
    let sparse = Features::from(&x).to_csr().unwrap();
    let y = array![5, 5, 2, 2, 22];
    let mut model = LinearSVC::default();
    let fit = model.fit(&sparse, &y).unwrap();
    assert_eq!(fit.classes, [2, 5, 22]);
    assert_eq!(fit.predict(&x).unwrap(), y);
    assert_eq!(fit.predict(&sparse).unwrap(), y);
    assert_eq!(fit.coef, model.fit(&x, &y).unwrap().coef);
    model.options.max_iter = 1;
    let short = model.fit(&x, &y).unwrap();
    assert!(
        short
            .status
            .iter()
            .any(|s| !s.converged && s.n_iter == 1 && s.violation > model.options.tol)
    );
}

#[test]
fn svr_tube_box_zero_norm_and_squared_slack() {
    let x = array![[1., 0.], [0., 1.], [0., 0.], [1., 1.]];
    let sparse = Features::from(&x).to_csr().unwrap();
    let y = array![2., -0.25, -1., 99.];
    let w = array![1., 1., 0.5, 0.];
    let mut model = LinearSVR {
        epsilon: 0.5,
        options: LinearOptions {
            fit_intercept: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = model.fit_with_sample_weight(&sparse, &y, &w).unwrap();
    assert_eq!(fit.dual_coef, array![1., 0., -0.5, 0.]);
    assert_eq!(fit.predict(&sparse).unwrap(), array![1., 0., 0., 1.]);
    assert!(fit.status.converged);
    model.squared = true;
    model.options.c = 2.;
    let fit = model.fit_with_sample_weight(&x, &y, &w).unwrap();
    assert_eq!(fit.dual_coef, array![1.2, 0., -1., 0.]);
    assert!(fit.status.converged);
    assert!(fit.predict(&array![[1.]]).is_err());
    assert!(model.fit(&x, &array![1., 2., f64::NAN, 3.]).is_err());
    assert!(LinearSVC::new(0.).fit(&x, &array![0, 0, 1, 1]).is_err());
}
