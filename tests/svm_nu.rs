use sklearn_rust::{
    array,
    csr::{CsrMatrix, Features},
    svm::{ClassWeight, Kernel, NuSVC, NuSVR},
};

#[test]
fn weighted_nu_boundary_on_wide_sparse_rows() {
    let x = CsrMatrix::new(
        (2, 10_000_000),
        vec![0, 1, 2],
        vec![0, 9_999_999],
        vec![1., 1.],
    )
    .unwrap();
    let y = array![0, 1];
    let weights = array![7., 93.];
    let fit = NuSVC::new(0.14)
        .fit_with_sample_weight(&x, &y, &weights)
        .unwrap();
    assert_eq!(fit.predict(&x).unwrap(), y);
    let m = &fit.models[0];
    assert!(m.dual_coef.sum().abs() < 1e-12);
    assert!((m.dual_coef[0] * m.nu_scale.unwrap() + 7.).abs() < 1e-12);
    assert!(
        NuSVC::new(0.141)
            .fit_with_sample_weight(&x, &y, &weights)
            .is_err()
    );
}

#[test]
fn nu_classifier_conserves_each_mass_and_normalizes_free_margins() {
    let x = array![[0.], [6.], [1.], [5.]];
    let y = array![4, 9, 4, 9];
    let sparse = Features::from(&x).to_csr().unwrap();
    let fit = NuSVC::new(0.25)
        .with_kernel(Kernel::Linear)
        .fit(&sparse, &y)
        .unwrap();
    let m = &fit.models[0];
    assert!(m.status.converged && m.status.n_iter >= 2);
    assert_eq!(m.support, [2, 3]);
    assert_eq!(&m.dual_coef * m.nu_scale.unwrap(), array![-0.5, 0.5]);
    assert_eq!(
        fit.decision_function(&x).unwrap(),
        array![[-1.5], [1.5], [-1.], [1.]]
    );
    assert_eq!(fit.predict(&sparse).unwrap(), y);
}

#[test]
fn nu_pair_feasibility_and_degenerate_margin() {
    let x = array![[-1.], [-2.], [-3.], [1.], [4.], [5.]];
    let y = array![2, 2, 2, 8, 9, 9];
    let mut model = NuSVC::new(0.6);
    assert!(model.fit(&x, &y).is_err());
    model.class_weight = ClassWeight::Balanced;
    let fit = model.fit(&x, &y).unwrap();
    assert_eq!(fit.predict(&x).unwrap(), y);
    for m in &fit.models {
        let raw = &m.dual_coef * m.nu_scale.unwrap();
        assert!(raw.sum().abs() < 1e-10);
        assert!((raw.mapv(f64::abs).sum() - 2.4).abs() < 1e-10);
    }
    let pair = array![[0.], [1.]];
    let labels = array![0, 1];
    let saturated = NuSVC::new(1.).fit(&pair, &labels).unwrap();
    assert_eq!(saturated.predict(&pair).unwrap(), labels);
    assert!(NuSVC::default().fit(&array![[1.], [1.]], &labels).is_err());
    assert!(NuSVC::new(0.).fit(&pair, &labels).is_err());
}

#[test]
fn nu_regression_recovers_bias_and_tube_from_two_kkt_levels() {
    let x = array![[-1.], [1.], [0.]];
    let y = array![-1., 7., 100.];
    let sparse = Features::from(&x).to_csr().unwrap();
    let model = NuSVR::new(0.5).with_kernel(Kernel::Linear);
    let fit = model
        .fit_with_sample_weight(&sparse, &y, &array![1., 1., 0.])
        .unwrap();
    assert!(fit.model.status.converged);
    assert_eq!(fit.model.dual_coef, array![-0.5, 0.5]);
    assert_eq!(fit.model.intercept, 3.);
    assert_eq!(fit.epsilon, 3.);
    assert_eq!(fit.predict(&x).unwrap(), array![2., 4., 3.]);
    let flat = model.fit(&x, &array![3., 3., 3.]).unwrap();
    assert_eq!(flat.epsilon, 0.);
    assert!(flat.model.dual_coef.is_empty());
    assert_eq!(flat.predict(&sparse).unwrap(), array![3., 3., 3.]);
    assert!(NuSVR::new(1.01).fit(&x, &y).is_err());
}

#[test]
fn nonlinear_nu_regression_obeys_tube_kkt_conditions() {
    let x = array![[0.], [0.5], [1.], [1.25], [1.75], [2.]];
    let y = array![1., 3., 1.5, -1., -2., 0.];
    let mut model = NuSVR::new(0.6).with_kernel(Kernel::Rbf(2.));
    model.options.tol = 1e-8;
    let fit = model.fit(&x, &y).unwrap();
    let m = &fit.model;
    let residual = y - fit.predict(&x).unwrap();
    assert!(m.status.converged && fit.epsilon > 0.);
    assert!(m.dual_coef.sum().abs() < 1e-10);
    assert!((m.dual_coef.mapv(f64::abs).sum() - 3.6).abs() < 1e-10);
    for (i, &r) in residual.iter().enumerate() {
        let c = m.support.binary_search(&i).map_or(0., |j| m.dual_coef[j]);
        assert!(c.abs() <= 1.);
        if c.abs() < 1. {
            assert!(r.abs() <= fit.epsilon + 1e-8);
        }
        if c != 0. {
            assert!(r * c.signum() >= fit.epsilon - 1e-8);
        }
    }
}
