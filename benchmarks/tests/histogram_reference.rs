#![cfg(feature = "reference")]

use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    array,
    ensemble::{
        HistBoostingOptions, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    },
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn missing_bin_on_both_sides_of_a_cut() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[1.], [2.], [3.], [4.], [f64::NAN], [f64::NAN]];
        let q = array![[2.5], [2.51], [f64::NAN]];
        let options = HistBoostingOptions {
            max_bins: 2,
            min_samples_leaf: 2,
            max_iter: 1,
            learning_rate: 0.75,
            l2_regularization: 2.,
            early_stopping: Some(false),
            ..Default::default()
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("max_bins", 2)?;
        kwargs.set_item("min_samples_leaf", 2)?;
        kwargs.set_item("max_iter", 1)?;
        kwargs.set_item("learning_rate", 0.75)?;
        kwargs.set_item("l2_regularization", 2.)?;
        kwargs.set_item("early_stopping", false)?;
        let ensemble = py.import("sklearn.ensemble")?;
        for missing in [0, 1] {
            let labels = array![0_usize, 0, 1, 1, missing, missing];
            let target = labels.mapv(|v| 2. + 6. * v as f64);
            let r = HistGradientBoostingRegressor { options }
                .fit(&x, &target)
                .unwrap();
            let c = HistGradientBoostingClassifier { options }
                .fit(&x, &labels)
                .unwrap();
            for (name, y, method, values) in [
                (
                    "HistGradientBoostingRegressor",
                    target.to_pyarray(py).into_any(),
                    "predict",
                    r.predict(&q).unwrap().to_vec(),
                ),
                (
                    "HistGradientBoostingClassifier",
                    labels.to_pyarray(py).into_any(),
                    "predict_proba",
                    c.predict_proba(&q).unwrap().iter().copied().collect(),
                ),
            ] {
                let reference: Vec<f64> = ensemble
                    .getattr(name)?
                    .call((), Some(&kwargs))?
                    .call_method1("fit", (x.to_pyarray(py), y))?
                    .call_method1(method, (q.to_pyarray(py),))?
                    .call_method0("ravel")?
                    .call_method0("tolist")?
                    .extract()?;
                assert_eq!(values.len(), reference.len());
                for (a, b) in values.iter().zip(reference) {
                    // Upstream histograms use single-precision gradients.
                    assert!((a - b).abs() < 1e-7, "{name}: {a} vs {b}");
                }
            }
        }
        Ok(())
    })
}
