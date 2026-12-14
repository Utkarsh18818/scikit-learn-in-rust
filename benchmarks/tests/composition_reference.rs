#![cfg(feature = "reference")]

use numpy::IntoPyArray;
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use sklearn_rust::{
    Array2, array,
    compose::{
        Column, ColumnTransformer, MixedData, Output, StandardTargetScaler,
        TransformedTargetRegressor,
    },
    linear_model::Ridge,
    pipeline::FeatureUnion,
};

#[test]
#[ignore]
fn feature_union_matches_sklearn() -> PyResult<()> {
    Python::initialize();
    let x = array![[1.], [3.], [5.]];
    let test = array![[7.], [9.]];
    let branch = |scale| {
        ColumnTransformer::new(
            vec![Column::Numerical {
                columns: vec![0],
                impute: None,
                scale,
            }],
            Output::Dense,
        )
    };
    let train = MixedData {
        numerical: x.clone(),
        categorical: Array2::<u8>::zeros((3, 0)),
    };
    let query = MixedData {
        numerical: test.clone(),
        categorical: Array2::<u8>::zeros((2, 0)),
    };
    let actual = FeatureUnion::new(branch(true), branch(false))
        .fit(&train)
        .unwrap()
        .transform(&query)
        .unwrap();
    Python::attach(|py| {
        let prep = py.import("sklearn.preprocessing")?;
        let scale = prep.getattr("StandardScaler")?.call0()?;
        let identity = prep.getattr("FunctionTransformer")?.call0()?;
        let branches = PyList::new(py, [("scale", scale), ("identity", identity)])?;
        let union = py
            .import("sklearn.pipeline")?
            .getattr("FeatureUnion")?
            .call1((branches,))?;
        union.call_method1("fit", (x.into_pyarray(py),))?;
        let expected: Vec<Vec<f64>> = union
            .call_method1("transform", (test.into_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        for (i, row) in expected.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                assert!((actual[[i, j]] - value).abs() < 1e-10);
            }
        }
        Ok(())
    })
}

#[test]
#[ignore]
fn transformed_target_regressor_matches_sklearn() -> PyResult<()> {
    Python::initialize();
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![10., 14., 17., 23.];
    let test = array![[4.], [8.]];
    let actual = TransformedTargetRegressor::new(StandardTargetScaler, Ridge::new(1.))
        .fit(&x, &y)
        .unwrap()
        .predict(&test)
        .unwrap();
    Python::attach(|py| {
        let ridge = py
            .import("sklearn.linear_model")?
            .getattr("Ridge")?
            .call0()?;
        let scaler = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("regressor", ridge)?;
        kwargs.set_item("transformer", scaler)?;
        let model = py
            .import("sklearn.compose")?
            .getattr("TransformedTargetRegressor")?
            .call((), Some(&kwargs))?;
        model.call_method1("fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
        let expected: Vec<f64> = model
            .call_method1("predict", (test.into_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-10);
        }
        Ok(())
    })
}
