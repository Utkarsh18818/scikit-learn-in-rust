#![cfg(feature = "reference")]

use numpy::{PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix, array,
    mixture::{BayesianGaussianMixture, GaussianMixture, MixtureModel, WeightPrior},
};

fn training() -> Matrix {
    array![
        [-4.5, -1.],
        [-3.8, 0.6],
        [-3.4, -0.2],
        [-3., -1.4],
        [-2.5, 1.1],
        [-2., 0.3],
        [-1.3, -0.8],
        [-0.7, 0.4],
        [0.7, -0.3],
        [1.2, 0.8],
        [2., 1.3],
        [2.7, -1.],
        [3.2, 0.3],
        [3.4, 1.],
        [3.8, -0.5],
        [4.4, 0.6],
    ]
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-8 * (1. + expected.abs()),
        "Rust {actual} vs scikit-learn {expected}"
    );
}

fn compare(
    x: &Matrix,
    fit: &MixtureModel,
    class: &str,
    prior: Option<(&str, f64)>,
) -> PyResult<()> {
    let query = array![[-3.8, 0.], [-0.5, 1.], [0., 0.], [0.5, -1.], [3., 1.]];
    let scores = fit.score_samples(&query).unwrap();
    let posterior = fit.predict_proba(&query).unwrap();
    let labels = fit.predict(&query).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let kwargs = PyDict::new(py);
        kwargs.set_item("n_components", 2)?;
        kwargs.set_item("random_state", 0)?;
        if let Some((kind, concentration)) = prior {
            kwargs.set_item("weight_concentration_prior_type", kind)?;
            kwargs.set_item("weight_concentration_prior", concentration)?;
        }
        let model = py
            .import("sklearn.mixture")?
            .getattr(class)?
            .call((), Some(&kwargs))?
            .call_method1("fit", (x.to_pyarray(py),))?;
        assert!(fit.converged);
        assert_eq!(
            fit.converged,
            model.getattr("converged_")?.extract::<bool>()?
        );
        assert_eq!(fit.n_iter(), model.getattr("n_iter_")?.extract::<usize>()?);
        close(fit.lower_bound(), model.getattr("lower_bound_")?.extract()?);

        let means = model
            .getattr("means_")?
            .extract::<PyReadonlyArray2<f64>>()?;
        let weights = model
            .getattr("weights_")?
            .extract::<PyReadonlyArray1<f64>>()?;
        let means = means.as_array();
        // Match components by the ordering of their separated first coordinates.
        let reversed =
            (fit.means()[[0, 0]] < fit.means()[[1, 0]]) != (means[[0, 0]] < means[[1, 0]]);
        let aligned = if reversed { [1, 0] } else { [0, 1] };
        for (j, &other) in aligned.iter().enumerate() {
            close(fit.weights()[j], weights.as_array()[other]);
            for col in 0..x.ncols() {
                close(fit.means()[[j, col]], means[[other, col]]);
            }
        }
        let q = query.to_pyarray(py);
        let logp = model
            .call_method1("score_samples", (&q,))?
            .extract::<PyReadonlyArray1<f64>>()?;
        let probs = model
            .call_method1("predict_proba", (&q,))?
            .extract::<PyReadonlyArray2<f64>>()?;
        let predicted: Vec<usize> = model
            .call_method1("predict", (&q,))?
            .call_method0("tolist")?
            .extract()?;
        close(
            fit.score(&query).unwrap(),
            model.call_method1("score", (&q,))?.extract()?,
        );
        for i in 0..query.nrows() {
            close(scores[i], logp.as_array()[i]);
            assert_eq!(aligned[labels[i]], predicted[i]);
            for (j, &other) in aligned.iter().enumerate() {
                close(posterior[[i, j]], probs.as_array()[[i, other]]);
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn gaussian_mixture() -> PyResult<()> {
    let x = training();
    // Start in the opposite cluster to exercise the component alignment.
    let fit = GaussianMixture {
        seed: 42,
        ..GaussianMixture::new(2)
    }
    .fit(&x)
    .unwrap();
    compare(&x, &fit, "GaussianMixture", None)
}

#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn bayesian_gaussian_mixture() -> PyResult<()> {
    let x = training();
    let cfg = BayesianGaussianMixture::new(2);
    compare(&x, &cfg.fit(&x).unwrap(), "BayesianGaussianMixture", None)?;
    let finite = BayesianGaussianMixture {
        weight_concentration_prior_type: WeightPrior::DirichletDistribution,
        weight_concentration_prior: Some(1.5),
        ..cfg
    };
    compare(
        &x,
        &finite.fit(&x).unwrap(),
        "BayesianGaussianMixture",
        Some(("dirichlet_distribution", 1.5)),
    )
}
