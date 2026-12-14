#![cfg(feature = "reference")]

use anyhow::{Result, anyhow};
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Labels, Matrix, array,
    calibration::{CalibratedClassifierCV, CalibrationMethod},
    metrics::native::accuracy_score,
    model_selection::{
        Direction, FixedThresholdClassifier, RandomizedSearchCV, Split, TunedThresholdClassifierCV,
    },
    neighbors::{FittedKNeighborsClassifier, KNeighborsClassifier},
};

fn native<T>(result: sklearn_rust::Result<T>) -> Result<T> {
    result.map_err(|e| anyhow!(e))
}

fn data() -> (Matrix, Labels, Matrix) {
    (
        array![
            [0.],
            [4.],
            [10.],
            [15.],
            [23.],
            [32.],
            [43.],
            [56.],
            [71.],
            [88.],
            [107.],
            [128.]
        ],
        array![11, 11, 11, 11, 37, 11, 11, 37, 37, 37, 37, 37],
        array![[-2.], [19.5], [38.5], [54.5], [69.5], [130.]],
    )
}

fn splits() -> Vec<Split> {
    let (a, b): (Vec<_>, Vec<_>) = (0..12).partition(|i| i % 2 == 0);
    vec![
        Split {
            train: a.clone(),
            test: b.clone(),
        },
        Split { train: b, test: a },
    ]
}

fn knn(x: &Matrix, y: &Labels) -> sklearn_rust::Result<FittedKNeighborsClassifier> {
    KNeighborsClassifier::new().with_n_neighbors(3).fit(x, y)
}

fn reference<'py>(
    py: Python<'py>,
    name: &str,
    kwargs: &Bound<'py, PyDict>,
    x: &Matrix,
    y: &Labels,
) -> PyResult<Bound<'py, PyAny>> {
    let params = PyDict::new(py);
    params.set_item("n_neighbors", 3)?;
    params.set_item("algorithm", "kd_tree")?;
    let estimator = py
        .import("sklearn.neighbors")?
        .getattr("KNeighborsClassifier")?
        .call((), Some(&params))?;
    if name.ends_with("CV") {
        kwargs.set_item(
            "cv",
            splits()
                .into_iter()
                .map(|s| (s.train, s.test))
                .collect::<Vec<_>>(),
        )?;
        kwargs.set_item("n_jobs", 1)?;
    }
    let module = if name == "CalibratedClassifierCV" {
        "sklearn.calibration"
    } else {
        "sklearn.model_selection"
    };
    py.import(module)?
        .getattr(name)?
        .call((estimator,), Some(kwargs))?
        .call_method1(
            "fit",
            (
                x.clone().into_pyarray(py),
                y.mapv(|v| v as i64).into_pyarray(py),
            ),
        )
}

fn check_labels(model: &Bound<'_, PyAny>, x: &Matrix, actual: &Labels) -> PyResult<()> {
    let expected: Vec<usize> = model
        .call_method1("predict", (x.clone().into_pyarray(model.py()),))?
        .call_method0("tolist")?
        .extract()?;
    assert_eq!(actual.to_vec(), expected);
    Ok(())
}

#[test]
#[ignore = "requires the benchmark reference Python environment"]
fn calibrated_probabilities_match_sklearn() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let (x, y, query) = data();
        for (method, name, tolerance) in [
            (CalibrationMethod::Sigmoid, "sigmoid", 1e-6),
            (CalibrationMethod::Isotonic, "isotonic", 1e-12),
        ] {
            for ensemble in [false, true] {
                let config = CalibratedClassifierCV {
                    method,
                    ensemble,
                    ..CalibratedClassifierCV::new(splits())
                };
                let model =
                    native(config.fit(&x, &y, knn, FittedKNeighborsClassifier::predict_proba))?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("method", name)?;
                kwargs.set_item("ensemble", ensemble)?;
                let reference = reference(py, "CalibratedClassifierCV", &kwargs, &x, &y)?;
                let expected: Vec<Vec<f64>> = reference
                    .call_method1("predict_proba", (query.clone().into_pyarray(py),))?
                    .call_method0("tolist")?
                    .extract()?;
                let actual = native(model.predict_proba(&query))?;
                assert_eq!(actual.dim(), (expected.len(), 2));
                for ((i, j), &p) in actual.indexed_iter() {
                    let target = expected[i][j];
                    assert!(
                        (p - target).abs() < tolerance,
                        "{name}, ensemble={ensemble}, ({i}, {j}): {p} vs {target}"
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark reference Python environment"]
fn fixed_positive_label_matches_sklearn() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let (x, y, query) = data();
        let config = FixedThresholdClassifier {
            threshold: 2. / 3.,
            pos_label: Some(11),
        };
        let model = native(config.fit(&x, &y, knn, |m, x| {
            Ok(m.predict_proba(x)?.column(0).to_owned())
        }))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("threshold", config.threshold)?;
        kwargs.set_item("pos_label", 11)?;
        let reference = reference(py, "FixedThresholdClassifier", &kwargs, &x, &y)?;
        check_labels(&reference, &query, &native(model.predict(&query))?)?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark reference Python environment"]
fn tuned_cutoff_and_curve_match_sklearn() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let (x, y, query) = data();
        let config = TunedThresholdClassifierCV::new(
            vec![0.2, 0.45, 0.6, 0.8],
            Direction::Maximize,
            splits(),
        );
        let model = native(config.fit(
            &x,
            &y,
            knn,
            |m, x| Ok(m.predict_proba(x)?.column(1).to_owned()),
            accuracy_score,
        ))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("thresholds", config.thresholds.clone())?;
        kwargs.set_item("store_cv_results", true)?;
        kwargs.set_item("scoring", "accuracy")?;
        let reference = reference(py, "TunedThresholdClassifierCV", &kwargs, &x, &y)?;
        let expected: f64 = reference.getattr("best_threshold_")?.extract()?;
        assert_eq!(model.best_threshold(), expected);
        let scores: Vec<f64> = reference
            .getattr("cv_results_")?
            .get_item("scores")?
            .call_method0("tolist")?
            .extract()?;
        assert_eq!(model.candidates.len(), scores.len());
        for (candidate, expected) in model.candidates.iter().zip(scores) {
            assert!((candidate.mean_score - expected).abs() < 1e-12);
        }
        check_labels(&reference, &query, &native(model.predict(&query))?)?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark reference Python environment"]
fn randomized_draws_scores_and_refit_match_sklearn() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let (x, y, query) = data();
        let mut search =
            RandomizedSearchCV::new(vec![1, 2, 3, 4, 5, 6], Direction::Maximize, splits());
        search.n_iter = 4;
        search.seed = 17;
        let result = native(search.fit(
            &x,
            &y,
            |&k, x, y| KNeighborsClassifier::new().with_n_neighbors(k).fit(x, y),
            FittedKNeighborsClassifier::predict,
            accuracy_score,
        ))?;
        let params = PyDict::new(py);
        params.set_item("n_neighbors", search.candidates.clone())?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("param_distributions", params)?;
        kwargs.set_item("n_iter", search.n_iter)?;
        kwargs.set_item("random_state", search.seed)?;
        kwargs.set_item("scoring", "accuracy")?;
        let reference = reference(py, "RandomizedSearchCV", &kwargs, &x, &y)?;
        let cv = reference.getattr("cv_results_")?;
        let draws: Vec<usize> = cv
            .get_item("param_n_neighbors")?
            .call_method0("tolist")?
            .extract()?;
        assert_eq!(
            result
                .sampled_indices
                .iter()
                .map(|&i| search.candidates[i])
                .collect::<Vec<_>>(),
            draws
        );
        for fold in 0..search.splits.len() {
            let expected: Vec<f64> = cv
                .get_item(format!("split{fold}_test_score"))?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(result.candidates.len(), expected.len());
            for (candidate, expected) in result.candidates.iter().zip(expected) {
                assert!((candidate.fold_scores[fold] - expected).abs() < 1e-12);
            }
        }
        assert_eq!(
            result.best_index,
            reference.getattr("best_index_")?.extract::<usize>()?
        );
        check_labels(
            &reference,
            &query,
            &native(result.best_estimator.predict(&query))?,
        )?;
        Ok(())
    })
}
