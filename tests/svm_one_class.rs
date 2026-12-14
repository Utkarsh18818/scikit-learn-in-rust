use sklearn_rust::{
    array,
    csr::Features,
    svm::{Kernel, OneClassSVM},
};

#[test]
fn rbf_boundary_mass_and_novelty() {
    let x = array![[-0.5], [0.5]];
    let sparse = Features::from(&x).to_csr().unwrap();
    let fit = OneClassSVM::new(0.5)
        .with_kernel(Kernel::Rbf(1.))
        .fit(&sparse)
        .unwrap();
    assert!(fit.model.status.converged);
    assert_eq!(fit.model.dual_coef, array![0.5, 0.5]);
    let rho = (1. + (-1_f64).exp()) / 2.;
    assert!((fit.offset() - rho).abs() < 1e-12);
    assert!(
        fit.decision_function(&x)
            .unwrap()
            .iter()
            .all(|d| d.abs() < 1e-12)
    );
    let query = array![[0.], [5.]];
    assert_eq!(fit.predict(&query).unwrap(), array![1, -1]);
    assert_eq!(
        fit.decision_function(&query).unwrap(),
        fit.score_samples(&query).unwrap() - rho
    );
}

#[test]
fn weighted_caps_saturation_and_duplicate_rows() {
    let x = array![[3.], [1.], [2.], [0.]];
    let weights = array![1., 0.5, 1.5, 0.];
    let mut model = OneClassSVM::new(0.5).with_kernel(Kernel::Linear);
    let fit = model.fit_with_sample_weight(&x, &weights).unwrap();
    assert_eq!(fit.model.support, [1, 2]);
    assert_eq!(fit.model.dual_coef, array![0.5, 1.]);
    assert_eq!(fit.offset(), 5.);
    model.nu = 1.;
    let full = model.fit_with_sample_weight(&x, &weights).unwrap();
    assert_eq!(full.model.dual_coef, array![1., 0.5, 1.5]);
    assert_eq!(full.offset(), 19.5);
    assert!(full.model.status.converged);
    let same = OneClassSVM::default()
        .fit(&array![[0.], [0.], [0.]])
        .unwrap();
    assert_eq!(same.offset(), 1.5);
    for nu in [0., 1.01, f64::NAN] {
        assert!(OneClassSVM::new(nu).fit(&x).is_err());
    }
}
