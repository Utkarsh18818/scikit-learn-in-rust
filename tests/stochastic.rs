use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{
        SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdLoss, SgdOptions, SgdPenalty, SgdRate,
    },
};

#[test]
fn binary_intercept_average_is_independent_of_partial_fit_boundaries() -> Result<()> {
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            average: Some(1),
            learning_rate: SgdRate::Constant(0.01),
            shuffle: false,
            ..Default::default()
        },
        ..Default::default()
    };
    // For all-positive labels and zero features only the bias moves.
    let mut bias = 0_f64;
    let mut total = 0.;
    for _ in 0..8 {
        bias += 0.01 / (1. + bias.exp());
        total += bias;
    }
    for n in [1, 4, 8] {
        let x = Matrix::zeros((n, 1));
        let y = Labels::ones(n);
        let mut model = cfg.partial_fit(&x, &y, &[0, 1], None)?;
        for _ in 1..8 / n {
            model.partial_fit(&x, &y, None)?;
        }
        assert!((model.intercepts()[0] - total / 8.).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn sparse_lazy_decay_and_average_match_eager_weight_updates() -> Result<()> {
    let x = Matrix::from_shape_fn((139, 7), |(i, j)| {
        if (i + 2 * j) % 4 == 0 {
            ((i * j + 7) as f64).sin()
        } else {
            0.
        }
    });
    let y = Vector::from_shape_fn(139, |i| ((i + 1) as f64 * 0.72).cos());
    let w = Vector::from_shape_fn(139, |i| (i % 5) as f64 / 3.);
    let csr = Features::from(&x).to_csr()?;
    // Strong decay repeatedly crosses the rescaling threshold.
    let cfg = SGDRegressor {
        options: SgdOptions {
            shuffle: false,
            alpha: 2.,
            average: Some(19),
            fit_intercept: false,
            max_iter: 3,
            tol: None,
            learning_rate: SgdRate::Constant(0.15),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut b = Vector::zeros(7);
    let mut sum = b.clone();
    for t in 1..=417 {
        let i = (t - 1) % 139;
        let change = 0.15 * w[i] * (y[i] - x.row(i).dot(&b));
        b *= 0.7;
        b.scaled_add(change, &x.row(i));
        if t >= 19 {
            sum += &b;
        }
    }
    let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
    assert_eq!(fit.samples_seen(), 417);
    assert_eq!(fit.n_iter(), 3);
    let error = (&fit.coef - sum / 399.).mapv(f64::abs).sum();
    assert!(error < 1e-12, "averaged slope error: {error:e}");
    Ok(())
}

#[test]
fn uneven_batches_keep_the_clock_and_rejected_updates_are_atomic() -> Result<()> {
    let x = Matrix::from_shape_fn((71, 4), |(i, j)| ((i * j + 3 * i + 1) as f64).sin());
    let y = &x.column(1) * 2. - &x.column(2) * 1.5 + 3.;
    let cfg = SGDRegressor {
        options: SgdOptions {
            shuffle: false,
            max_iter: 1,
            average: Some(13),
            ..SGDRegressor::default().options
        },
        ..Default::default()
    };
    let expected = cfg.fit(&x, &y)?;
    let first: Vec<_> = (0..7).collect();
    let mut stream =
        cfg.partial_fit(&x.select(Axis(0), &first), &y.select(Axis(0), &first), None)?;
    for rows in (7..71).collect::<Vec<_>>().chunks(19) {
        stream.partial_fit(&x.select(Axis(0), rows), &y.select(Axis(0), rows), None)?;
    }
    let before = stream.predict(&x)?;
    assert!(
        stream
            .partial_fit(&x, &y, Some(&Vector::zeros(71)))
            .is_err()
    );
    assert!((&before - expected.predict(&x)?).mapv(f64::abs).sum() < 1e-12);
    assert!(stream.partial_fit(&x, &y, Some(&array![-1.])).is_err());
    assert!(stream.partial_fit(&(&x * 1e308), &y, None).is_err());
    assert_eq!(stream.samples_seen(), 71);
    assert_eq!(before, stream.predict(&x)?);
    Ok(())
}

#[test]
fn late_classes_and_independent_one_vs_rest_probabilities() -> Result<()> {
    let x = array![
        [2., 0.],
        [1., 0.],
        [0., 1.],
        [0., 2.],
        [-1., -1.],
        [-2., -2.]
    ];
    let y = array![400, 400, 7, 7, 26, 26];
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.2),
            shuffle: false,
            max_iter: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let a = [0, 1];
    let b = [2, 3, 4, 5];
    let mut fit = cfg.partial_fit(
        &x.select(Axis(0), &a),
        &y.select(Axis(0), &a),
        &[26, 400, 7],
        None,
    )?;
    let before = fit.weights();
    assert!(fit.partial_fit(&x, &Labels::zeros(6), None).is_err());
    assert_eq!(fit.weights(), before);
    fit.partial_fit(&x.select(Axis(0), &b), &y.select(Axis(0), &b), None)?;
    assert_eq!(fit.classes(), &[7, 26, 400]);
    assert_eq!(fit.predict(&x)?, y);
    let margins = fit.decision_function(&x)?;
    let mut strided = x.t().as_standard_layout().into_owned().reversed_axes();
    let csr = Features::from(&x).to_csr()?;
    assert_eq!(fit.decision_function(&strided)?, margins);
    assert_eq!(fit.decision_function(&csr)?, margins);
    strided[[5, 1]] = f64::NAN;
    assert_eq!(fit.decision_function(&strided), Err("X must be finite"));
    assert_eq!(
        fit.decision_function(&Matrix::zeros((1, 3))),
        Err("feature count mismatch")
    );
    assert!(fit.decision_function(&Matrix::zeros((0, 2))).is_err());
    for (j, &label) in fit.classes().iter().enumerate() {
        let binary = cfg.fit(&x, &y.mapv(|v| usize::from(v == label)))?;
        let pred = binary.decision_function(&x)?;
        assert!((&pred.column(0) - &margins.column(j)).mapv(f64::abs).sum() < 1e-12);
    }
    for row in fit.predict_proba(&x)?.rows() {
        assert!((row.sum() - 1.).abs() < 1e-13);
    }
    Ok(())
}

#[test]
fn passive_aggressive_and_one_class_have_distinct_offsets() -> Result<()> {
    let x = array![[3., 4.], [3., 4.]];
    let options = SgdOptions {
        penalty: SgdPenalty::None,
        fit_intercept: false,
        shuffle: false,
        max_iter: 1,
        learning_rate: SgdRate::Pa1(1.),
        ..Default::default()
    };
    let model = SGDClassifier {
        options,
        ..Default::default()
    }
    .partial_fit(&x, &array![2, 2], &[1, 2], None)?;
    assert!((model.decision_function(&x)?[[0, 0]] - 1.).abs() < 1e-12);
    let outlier = SGDOneClassSVM {
        nu: 0.25,
        options: SgdOptions {
            fit_intercept: true,
            learning_rate: SgdRate::Constant(0.1),
            ..options
        },
    };
    let model = outlier.fit(&array![[1., 0.]])?;
    assert!((model.offset() + 0.075).abs() < 1e-14);
    let q = array![[1., 0.], [-1., 0.]];
    assert_eq!(model.predict(&q)?, array![1, -1]);
    assert_eq!(
        model.decision_function(&q)?,
        model.score_samples(&q)? - model.offset()
    );
    Ok(())
}

#[test]
fn sparse_work_is_proportional_to_the_batch_and_stored_coordinates() -> Result<()> {
    let (n, p) = (20_000, 100_000);
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        (0..n).map(|i| i % 2 * (p - 1)).collect(),
        vec![1.; n],
    )?;
    let y = Vector::from_shape_fn(n, |i| if i % 2 == 0 { 1. } else { -1. });
    let cfg = SGDRegressor {
        options: SgdOptions {
            max_iter: 2,
            average: Some(500),
            learning_rate: SgdRate::Constant(0.02),
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = cfg.fit(&x, &y)?;
    assert!(fit.coef[0] > 0.98 && fit.coef[p - 1] < -0.98);
    assert_eq!(fit.coef.iter().filter(|&&v| v != 0.).count(), 2);
    Ok(())
}
