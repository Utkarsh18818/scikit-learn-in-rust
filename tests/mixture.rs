use sklearn_rust::{
    Matrix, Result, array,
    mixture::{BayesianGaussianMixture, GaussianMixture, WeightPrior},
};
use statrs::consts::EULER_MASCHERONI;
use std::f64::consts::{LN_2, TAU};

#[test]
fn full_covariance_density_survives_a_large_offset() -> Result<()> {
    // Population covariance [[1,1],[1,2]] has determinant one.
    let x = array![[-1., -2.], [-1., 0.], [1., 0.], [1., 2.]] + 1e12;
    let fit = GaussianMixture {
        reg_covar: 0.,
        ..Default::default()
    }
    .fit(&x)?;
    assert_eq!(fit.covariances()[0], array![[1., 1.], [1., 2.]]);
    assert!(fit.converged);
    assert_eq!(fit.n_iter(), 2);
    let query = array![[0., 0.], [1., 2.], [1., -2.]] + 1e12;
    for (logp, half_distance) in fit.score_samples(&query)?.iter().zip([0., 1., 5.]) {
        assert!((logp + TAU.ln() + half_distance).abs() < 1e-12);
    }
    // The exact mean lies halfway between adjacent representable values.
    let adjacent = array![[1e16], [1e16 + 2.]];
    let model = GaussianMixture::default().fit(&adjacent)?;
    assert!((model.score(&adjacent)? - model.lower_bound()).abs() < 1e-12);
    Ok(())
}

#[test]
fn variational_scores_include_precision_mean_and_stick_uncertainty() -> Result<()> {
    let x = array![[-1.], [0.], [1.]];
    let cfg = BayesianGaussianMixture {
        reg_covar: 0.,
        ..Default::default()
    };
    let finite = BayesianGaussianMixture {
        weight_concentration_prior_type: WeightPrior::DirichletDistribution,
        ..cfg
    }
    .fit(&x)?;
    let stick = cfg.fit(&x)?;
    // nu = beta = 4, inverse scale = 3, psi(2) = 1 - Euler's constant.
    let expected = 0.5 * (1. - EULER_MASCHERONI - LN_2 - 0.25 - (TAU * 0.75).ln());
    assert_eq!(finite.covariances()[0], array![[0.75]]);
    let query = array![[0.], [1.]];
    let scores = finite.score_samples(&query)?;
    assert!((scores[0] - expected).abs() < 1e-12);
    assert!((scores[1] - expected + 2. / 3.).abs() < 1e-12);
    // A single truncated Beta(4,1) stick has normalized weight one but
    // E[log v] = -1/4, unlike the one-element Dirichlet.
    assert_eq!(stick.weights(), &array![1.]);
    assert!((stick.score(&query)? - finite.score(&query)? + 0.25).abs() < 1e-12);
    Ok(())
}

#[test]
fn posteriors_are_normalized_in_the_tails_and_follow_component_order() -> Result<()> {
    let x = array![[-5.], [-4.], [-3.], [3.], [4.], [5.]];
    let query = array![[-1e6], [0.], [1e6]];
    let cfg = GaussianMixture {
        seed: 42,
        ..GaussianMixture::new(2)
    };
    let fit = cfg.fit(&x)?;
    let left = usize::from(fit.means()[[0, 0]] > 0.);
    let posterior = fit.predict_proba(&query)?;
    let labels = fit.predict(&query)?;
    assert_eq!((labels[0], labels[2]), (left, 1 - left));
    for (row, expected) in posterior.rows().into_iter().zip([1., 0.5, 0.]) {
        assert!((row[left] - expected).abs() < 1e-12);
        assert!((row.sum() - 1.).abs() < 1e-12);
    }
    assert!(fit.score_samples(&query)?[0].is_finite());
    assert!(fit.lower_bounds().windows(2).all(|w| w[1] >= w[0] - 1e-12));
    assert!((fit.score(&x)? - fit.lower_bound()).abs() < 1e-12);
    Ok(())
}

#[test]
fn seeded_soft_updates_are_reproducible_and_report_iteration_limits() -> Result<()> {
    let x = array![[-3.], [-2.], [-1.], [0.], [0.5], [2.], [2.5]];
    let cfg = BayesianGaussianMixture {
        seed: 17,
        max_iter: 5,
        tol: 0.,
        ..BayesianGaussianMixture::new(3)
    };
    let a = cfg.fit(&x)?;
    let b = cfg.fit(&x)?;
    assert_eq!(a.lower_bounds(), b.lower_bounds());
    assert!(a.lower_bounds().windows(2).all(|w| w[1] > w[0]));
    assert_eq!(a.predict_proba(&x)?, b.predict_proba(&x)?);
    assert_eq!(a.n_iter(), 5);
    assert!(!a.converged);
    assert!((a.weights().sum() - 1.).abs() < 1e-12);
    let first = GaussianMixture {
        max_iter: 1,
        ..GaussianMixture::new(2)
    }
    .fit(&x)?;
    assert!(!first.converged);
    assert!(first.score(&x)? > first.lower_bound());
    Ok(())
}

#[test]
fn singular_data_needs_regularization_and_bad_inputs_are_rejected() -> Result<()> {
    let x = Matrix::from_elem((4, 2), 3.);
    let cfg = GaussianMixture::new(2);
    assert!(
        GaussianMixture {
            reg_covar: 0.,
            ..cfg
        }
        .fit(&x)
        .is_err()
    );
    for fit in [cfg.fit(&x)?, BayesianGaussianMixture::new(2).fit(&x)?] {
        assert!(fit.score(&x)?.is_finite());
        assert!(fit.predict_proba(&array![[1.]]).is_err());
        assert!(fit.score_samples(&array![[f64::NAN, 1.]]).is_err());
        assert!(fit.predict(&Matrix::zeros((0, 2))).is_err());
    }
    for invalid in [
        GaussianMixture::new(0),
        GaussianMixture::new(5),
        GaussianMixture {
            tol: f64::INFINITY,
            ..cfg
        },
        GaussianMixture {
            reg_covar: -1.,
            ..cfg
        },
        GaussianMixture { max_iter: 0, ..cfg },
    ] {
        assert!(invalid.fit(&x).is_err());
    }
    assert!(cfg.fit(&array![[0.], [f64::NAN]]).is_err());
    assert!(GaussianMixture::default().fit(&array![[1.]]).is_err());
    assert!(
        BayesianGaussianMixture {
            weight_concentration_prior: Some(0.),
            ..Default::default()
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}
