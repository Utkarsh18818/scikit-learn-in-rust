#![cfg(feature = "reference")]

use anyhow::{Result, ensure};
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Axis, Matrix,
    ensemble::{IsolationForest, RandomTreesEmbedding},
};

// Pairwise definition, including half credit for tied scores.
fn auc(scores: &[f64], anomalous: &[bool]) -> f64 {
    let mut wins = 0.;
    let mut pairs = 0;
    for (i, &a) in anomalous.iter().enumerate().filter(|(_, a)| **a) {
        assert!(a);
        for (j, _) in anomalous.iter().enumerate().filter(|(_, a)| !**a) {
            wins += if scores[i] > scores[j] {
                1.
            } else if scores[i] == scores[j] {
                0.5
            } else {
                0.
            };
            pairs += 1;
        }
    }
    wins / pairs as f64
}

#[test]
#[ignore = "requires the local scikit-learn reference environment"]
fn digits_novelty_reference() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let digits = py.import("sklearn.datasets")?.call_method0("load_digits")?;
        // Extract only a small prefix of this bundled dataset; fit and evaluate
        // a still smaller subset, never on the complete digits dataset.
        let slice = pyo3::types::PySlice::new(py, 0, 800, 1);
        let data: Vec<Vec<f64>> = digits
            .getattr("data")?
            .get_item(&slice)?
            .call_method0("tolist")?
            .extract()?;
        let labels: Vec<usize> = digits
            .getattr("target")?
            .get_item(&slice)?
            .call_method0("tolist")?
            .extract()?;
        let x = Matrix::from_shape_vec((data.len(), 64), data.into_iter().flatten().collect())?;
        let mut train = Vec::new();
        let mut test = Vec::new();
        let mut truth = Vec::new();
        let (mut normals, mut anomalies) = (0, 0);
        for (i, &label) in labels.iter().enumerate() {
            if train.len() < 300 {
                if label != 9 {
                    train.push(i);
                }
            } else if label == 9 && anomalies < 30 {
                test.push(i);
                truth.push(true);
                anomalies += 1;
            } else if label != 9 && normals < 100 {
                test.push(i);
                truth.push(false);
                normals += 1;
            }
            if normals == 100 && anomalies == 30 {
                break;
            }
        }
        ensure!(train.len() == 300 && normals == 100 && anomalies == 30);
        ensure!(train.iter().all(|i| !test.contains(i)));
        let training = x.select(Axis(0), &train);
        let holdout = x.select(Axis(0), &test);

        let config = IsolationForest::new()
            .with_n_estimators(100)
            .with_max_samples(Some(128))
            .with_random_state(42);
        let native = config.fit(&training).map_err(anyhow::Error::msg)?;
        let native_scores = native.score_samples(&holdout).map_err(anyhow::Error::msg)?;
        ensure!(native_scores.iter().all(|v| v.is_finite() && *v < 0.));
        ensure!(
            native_scores
                == config
                    .fit(&training)
                    .map_err(anyhow::Error::msg)?
                    .score_samples(&holdout)
                    .map_err(anyhow::Error::msg)?
        );

        let ensemble = py.import("sklearn.ensemble")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("n_estimators", 100)?;
        kwargs.set_item("max_samples", 128)?;
        kwargs.set_item("random_state", 42)?;
        kwargs.set_item("n_jobs", 1)?;
        let px = training.clone().into_pyarray(py);
        let ph = holdout.clone().into_pyarray(py);
        let class = ensemble.getattr("IsolationForest")?;
        let fit = class.call((), Some(&kwargs))?.call_method1("fit", (&px,))?;
        let scores = |model: &Bound<'_, PyAny>| -> Result<Vec<f64>> {
            Ok(model
                .call_method1("score_samples", (&ph,))?
                .call_method0("tolist")?
                .extract()?)
        };
        let reference = scores(&fit)?;
        let repeat = class.call((), Some(&kwargs))?.call_method1("fit", (&px,))?;
        ensure!(reference == scores(&repeat)?);
        ensure!(
            reference.len() == holdout.nrows()
                && reference.iter().all(|v| v.is_finite() && *v < 0.)
        );

        let native_anomaly: Vec<_> = native_scores.iter().map(|s| -s).collect();
        let reference_anomaly: Vec<_> = reference.iter().map(|s| -s).collect();
        let native_auc = auc(&native_anomaly, &truth);
        let reference_auc = auc(&reference_anomaly, &truth);
        println!(
            "digits novelty: train=300, holdout=100 normal + 30 digit 9; native ROC AUC={native_auc:.6}; sklearn ROC AUC={reference_auc:.6}"
        );
        // Both should rank held-out digit 9 above normals more often than not.
        ensure!(native_auc > 0.5 && reference_auc > 0.5);

        let embedding = RandomTreesEmbedding::new()
            .with_n_estimators(10)
            .with_max_depth(4)
            .with_random_state(42);
        let embedded = embedding
            .fit(&training)
            .map_err(anyhow::Error::msg)?
            .transform(&holdout)
            .map_err(anyhow::Error::msg)?;
        let embedded_repeat = embedding
            .fit(&training)
            .map_err(anyhow::Error::msg)?
            .transform(&holdout)
            .map_err(anyhow::Error::msg)?;
        ensure!(embedded.shape().0 == holdout.nrows() && embedded.shape().1 >= 10);
        ensure!(embedded.nnz() == holdout.nrows() * 10);
        ensure!(embedded.to_dense() == embedded_repeat.to_dense());
        ensure!((0..holdout.nrows()).all(|i| embedded.row(i).count() == 10));

        let kw = PyDict::new(py);
        kw.set_item("n_estimators", 10)?;
        kw.set_item("max_depth", 4)?;
        kw.set_item("random_state", 42)?;
        kw.set_item("n_jobs", 1)?;
        let reference_embedding = ensemble
            .getattr("RandomTreesEmbedding")?
            .call((), Some(&kw))?
            .call_method1("fit", (&px,))?;
        let sparse = reference_embedding.call_method1("transform", (&ph,))?;
        let repeat_sparse = ensemble
            .getattr("RandomTreesEmbedding")?
            .call((), Some(&kw))?
            .call_method1("fit", (&px,))?
            .call_method1("transform", (&ph,))?;
        let different: usize = sparse
            .call_method1("__ne__", (&repeat_sparse,))?
            .getattr("nnz")?
            .extract()?;
        ensure!(different == 0);
        let shape: (usize, usize) = sparse.getattr("shape")?.extract()?;
        let nnz: usize = sparse.getattr("nnz")?.extract()?;
        let per_row: Vec<usize> = sparse
            .call_method1("getnnz", (1,))?
            .call_method0("tolist")?
            .extract()?;
        ensure!(shape.0 == holdout.nrows() && shape.1 >= 10 && nnz == holdout.nrows() * 10);
        ensure!(per_row.iter().all(|&n| n == 10));
        println!(
            "embedding: native {:?}, nnz {}; sklearn {:?}, nnz {}",
            embedded.shape(),
            embedded.nnz(),
            shape,
            nnz
        );
        Ok(())
    })
}
