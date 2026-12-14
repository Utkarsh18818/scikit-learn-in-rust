//! A separate Rust executable embeds CPython and calls upstream scikit-learn.
//! Transferring ownership to NumPy and extracting predictions are outside both clocks.
use anyhow::{Context, Result, ensure};
use numpy::IntoPyArray;
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};
use sklearn_bench::{
    Case, Request, Worker, interpreter, measure, measure_passes, training_batches,
};
use sklearn_rust::{Labels, csr::CsrMatrix};
use std::{env, io, time::Instant};

fn csr_matrix<'py>(py: Python<'py>, x: CsrMatrix) -> Result<Bound<'py, PyAny>> {
    let csr = py.import("scipy.sparse")?.getattr("csr_matrix")?;
    let shape = x.shape();
    let (offsets, indices, values) = x.into_parts();
    let parts = (
        values.into_pyarray(py),
        indices.into_pyarray(py),
        offsets.into_pyarray(py),
    );
    Ok(csr.call1((parts, shape))?)
}

fn topics(
    py: Python<'_>,
    request: &Request,
    class: &Bound<'_, PyAny>,
    kwargs: &Bound<'_, PyDict>,
    versions: String,
) -> Result<Worker> {
    let job = &request.job;
    let x = csr_matrix(py, request.sparse(true)?)?;
    let labels = request
        .topic_labels()?
        .map(|column| column.into_pyarray(py));
    let (fit, models) = measure(job.train, job.repeats, || {
        labels
            .iter()
            .map(|y| Ok(class.call((), Some(kwargs))?.call_method1("fit", (&x, y))?))
            .collect::<Result<Vec<_>>>()
    })?;
    drop((x, labels));
    let test = csr_matrix(py, request.sparse(false)?)?;
    let (inference, out) = measure(job.test, job.repeats, || {
        models
            .iter()
            .map(|m| Ok(m.call_method1("predict", (&test,))?))
            .collect::<Result<Vec<_>>>()
    })?;
    let columns = out
        .into_iter()
        .map(|p| {
            Ok(sklearn_rust::Labels::from_vec(
                p.call_method0("tolist")?.extract()?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Worker {
        fit,
        inference,
        predictions: sklearn_bench::sparse::pack_topics(columns, job.test)?,
        versions: Some(versions),
    })
}

fn run(py: Python<'_>, request: &Request) -> Result<Worker> {
    let job = &request.job;
    // Joblib's threaded forest can start a multiprocessing resource tracker.
    // Embedded CPython otherwise tries to launch this Rust worker as Python.
    py.import("sys")?
        .setattr("executable", env::current_dir()?.join(interpreter()))?;
    let version =
        |module: &str| -> PyResult<String> { py.import(module)?.getattr("__version__")?.extract() };
    let sklearn = version("sklearn")?;
    ensure!(sklearn == "1.10.0", "unexpected scikit-learn {sklearn}");
    let versions = format!(
        "CPython {} · scikit-learn {sklearn} · NumPy {} · SciPy {}",
        py.import("platform")?
            .call_method0("python_version")?
            .extract::<String>()?,
        version("numpy")?,
        version("scipy")?
    );
    let kwargs = PyDict::new(py);
    let module = match job.case {
        Case::AdultHist | Case::BikeHist => {
            kwargs.set_item("max_iter", 40)?;
            kwargs.set_item("max_bins", 64)?;
            kwargs.set_item("max_leaf_nodes", 15)?;
            kwargs.set_item("l2_regularization", 1.)?;
            kwargs.set_item("early_stopping", false)?;
            kwargs.set_item("random_state", job.seed)?;
            "ensemble"
        }
        Case::MnistMlp | Case::FashionMnistMlp => {
            kwargs.set_item("hidden_layer_sizes", (32,))?;
            kwargs.set_item("solver", "sgd")?;
            kwargs.set_item("max_iter", 3)?;
            kwargs.set_item("batch_size", 128)?;
            kwargs.set_item("learning_rate_init", 0.05)?;
            kwargs.set_item("momentum", 0.)?;
            kwargs.set_item("nesterovs_momentum", false)?;
            kwargs.set_item("shuffle", false)?;
            kwargs.set_item("random_state", job.seed)?;
            "neural_network"
        }
        Case::Movielens => {
            kwargs.set_item("alpha", 5e-7)?;
            kwargs.set_item("learning_rate", "constant")?;
            kwargs.set_item("eta0", 0.05)?;
            kwargs.set_item("max_iter", 3)?;
            kwargs.set_item("average", true)?;
            kwargs.set_item("fit_intercept", false)?;
            kwargs.set_item("shuffle", false)?;
            kwargs.set_item("tol", py.None())?;
            kwargs.set_item("random_state", job.seed)?;
            "linear_model"
        }
        Case::Ridge | Case::Bike | Case::Year | Case::Taxi | Case::TaxiFeb => {
            kwargs.set_item("alpha", 1.)?;
            "linear_model"
        }
        Case::Logistic | Case::Adult => {
            kwargs.set_item("tol", 1e-7)?;
            if job.case == Case::Adult {
                kwargs.set_item("max_iter", 1000)?;
            }
            "linear_model"
        }
        Case::Digits => "neighbors",
        Case::MnistKnn | Case::FashionMnistKnn => {
            kwargs.set_item("algorithm", "brute")?;
            "neighbors"
        }
        Case::Poker => {
            kwargs.set_item("max_depth", 12)?;
            kwargs.set_item("random_state", job.seed)?;
            "tree"
        }
        Case::Covertype
        | Case::Criteo
        | Case::CriteoSmall
        | Case::Higgs
        | Case::Susy
        | Case::Mnist
        | Case::FashionMnist
        | Case::Rcv1 => {
            kwargs.set_item("loss", "log_loss")?;
            kwargs.set_item("learning_rate", "constant")?;
            let (rate, epochs) = if job.case == Case::Rcv1 {
                (0.1, 5)
            } else {
                (0.01, 1)
            };
            kwargs.set_item("eta0", rate)?;
            kwargs.set_item("max_iter", epochs)?;
            kwargs.set_item("average", job.average.unwrap_or(!job.case.online()))?;
            kwargs.set_item("shuffle", false)?;
            kwargs.set_item("tol", py.None())?;
            kwargs.set_item("random_state", job.seed)?;
            kwargs.set_item("n_jobs", job.threads)?;
            "linear_model"
        }
        Case::Kmeans => {
            kwargs.set_item("n_clusters", 4)?;
            kwargs.set_item("init", Case::centers().into_pyarray(py))?;
            kwargs.set_item("n_init", 1)?;
            "cluster"
        }
        Case::Scale => "preprocessing",
        Case::Kde => {
            kwargs.set_item("bandwidth", 0.45)?;
            "neighbors"
        }
        Case::Forest => {
            kwargs.set_item("n_estimators", 16)?;
            kwargs.set_item("max_depth", 10)?;
            kwargs.set_item("random_state", job.seed)?;
            kwargs.set_item("n_jobs", job.threads)?;
            "ensemble"
        }
    };
    let class = py
        .import(format!("sklearn.{module}"))?
        .getattr(job.case.spec().1)?;
    if job.case == Case::Rcv1 {
        return topics(py, request, &class, &kwargs, versions);
    }
    let (fit, model) = if job.case.online() {
        let rows = job.batch_rows.context("missing online batch size")?;
        let classes = vec![0_usize, 1].into_pyarray(py);
        measure_passes(job.train, job.repeats, |_| {
            let start = Instant::now();
            let model = class.call((), Some(&kwargs))?;
            let mut elapsed = start.elapsed();
            let mut first = true;
            let mut update = |x: Bound<'_, PyAny>, y: Labels| -> Result<()> {
                let y = y.into_pyarray(py);
                let start = Instant::now();
                if first {
                    model.call_method1("partial_fit", (&x, &y, &classes))?;
                    first = false;
                } else {
                    model.call_method1("partial_fit", (&x, &y))?;
                }
                elapsed += start.elapsed();
                Ok(())
            };
            if job.case.criteo() {
                sklearn_bench::criteo::batches(request, true, |x, y| {
                    update(csr_matrix(py, x)?, y)
                })?;
            } else {
                training_batches(request, rows, |x, y| {
                    update(
                        x.into_pyarray(py).into_any(),
                        y.mapv_into_any(|v| v as usize),
                    )
                })?;
            }
            ensure!(
                model.getattr("t_")?.extract::<f64>()? == (job.train + 1) as f64,
                "incorrect reference SGD sample count"
            );
            Ok((elapsed, model))
        })?
    } else {
        let (x, y) = if job.case == Case::Movielens {
            (
                csr_matrix(py, request.sparse(true)?)?,
                request.rating_targets()?,
            )
        } else {
            let (x, y) = request.split(true)?;
            (x.into_pyarray(py).into_any(), y)
        };
        let mut inputs = vec![x];
        match job.case {
            Case::Digits
            | Case::Logistic
            | Case::Covertype
            | Case::Adult
            | Case::AdultHist
            | Case::Poker
            | Case::Mnist
            | Case::MnistKnn
            | Case::MnistMlp
            | Case::FashionMnistMlp
            | Case::FashionMnist
            | Case::FashionMnistKnn => {
                inputs.push(y.mapv_into_any(|v| v as usize).into_pyarray(py).into_any())
            }
            Case::Ridge
            | Case::Forest
            | Case::Bike
            | Case::BikeHist
            | Case::Year
            | Case::Taxi
            | Case::TaxiFeb
            | Case::Movielens => inputs.push(y.into_pyarray(py).into_any()),
            _ => {}
        }
        let inputs = PyTuple::new(py, inputs)?;
        measure(job.train, job.repeats, || {
            Ok(class
                .call((), Some(&kwargs))?
                .call_method1("fit", &inputs)?)
        })?
    };
    if job.case.criteo() {
        let (inference, predictions) = sklearn_bench::criteo::predict_batches(
            request,
            |x| csr_matrix(py, x),
            |batch| Ok(model.call_method1("predict_proba", (batch,))?),
            |out| {
                Ok(out
                    .call_method0("ravel")?
                    .call_method0("tolist")?
                    .extract()?)
            },
        )?;
        return Ok(Worker {
            fit,
            inference,
            predictions,
            versions: Some(versions),
        });
    }
    if job.case == Case::Poker || job.case.image_knn() {
        let (inference, predictions) = sklearn_bench::predict_batches(
            request,
            "python",
            |x| x.into_pyarray(py),
            |batch| Ok(model.call_method1("predict", (batch,))?),
            |labels| Ok(labels.call_method0("tolist")?.extract()?),
        )?;
        return Ok(Worker {
            fit,
            inference,
            predictions,
            versions: Some(versions),
        });
    }
    let test = if job.case == Case::Movielens {
        csr_matrix(py, request.sparse(false)?)?
    } else {
        request.split(false)?.0.into_pyarray(py).into_any()
    };
    let method = match job.case {
        Case::Scale => "transform",
        Case::Kde => "score_samples",
        Case::Logistic | Case::Adult | Case::AdultHist | Case::Higgs | Case::Susy => {
            "predict_proba"
        }
        _ => "predict",
    };
    let (inference, out) = measure(job.test, job.repeats, || {
        Ok(model.call_method1(method, (&test,))?)
    })?;
    let predictions = out
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    Ok(Worker {
        fit,
        inference,
        predictions,
        versions: Some(versions),
    })
}

fn main() -> Result<()> {
    let job = serde_json::from_reader(io::stdin())?;
    Python::initialize();
    let output = Python::attach(|py| run(py, &job))?;
    serde_json::to_writer(io::stdout().lock(), &output)?;
    Ok(())
}

#[cfg(test)]
mod native;

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn criteo_signed_buckets_match_sklearn() -> Result<()> {
    use sklearn_rust::feature_extraction::FeatureHasher;
    use std::collections::BTreeMap;

    let keys: Vec<_> = (1..=26).map(|i| format!("C{i}=0000000a")).collect();
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let hasher = py
            .import("sklearn.feature_extraction")?
            .getattr("FeatureHasher")?;
        for width in [1, 7, 1 << 16, 1 << 20] {
            let opts = PyDict::new(py);
            opts.set_item("n_features", width)?;
            opts.set_item("input_type", "string")?;
            let csr = hasher
                .call((), Some(&opts))?
                .call_method1("transform", (vec![&keys],))?;
            csr.call_method0("eliminate_zeros")?;
            let indices: Vec<usize> = csr.getattr("indices")?.call_method0("tolist")?.extract()?;
            let values: Vec<f64> = csr.getattr("data")?.call_method0("tolist")?.extract()?;
            let mut actual = BTreeMap::new();
            for key in &keys {
                let (col, sign) = FeatureHasher(width)
                    .signed_hash(key)
                    .map_err(anyhow::Error::msg)?;
                *actual.entry(col).or_insert(0.) += sign;
            }
            actual.retain(|_, value| *value != 0.);
            assert_eq!(actual, indices.into_iter().zip(values).collect());
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn criteo_workers_agree_across_partial_csr_batches() -> Result<()> {
    use sklearn_bench::{Job, criteo::write_row};
    use std::fs::File;

    let dir = tempfile::tempdir()?;
    let case = Case::CriteoSmall;
    let width = 1 << 16;
    let mut train = File::create(dir.path().join("train"))?;
    let mut test = File::create(dir.path().join("test"))?;
    let a = [(0, -2.), (width - 1, 1.), (width + 12, 0.4)];
    let b = [(0, 1.), (width, -0.3)];
    for (y, row) in [(0, &a[..]), (0, &[][..]), (1, &b[..]), (0, &a), (1, &b)] {
        write_row(&mut train, width, Some(y), row)?;
    }
    for row in [&a[..], &b[..], &[]] {
        write_row(&mut test, width, None, row)?;
    }
    let req = Request {
        job: Job {
            case,
            train: 5,
            test: 3,
            features: case.spec().5,
            seed: 42,
            threads: 1,
            repeats: 1,
            batch_rows: Some(2),
            average: Some(false),
        },
        prepared: Some(dir.path().into()),
    };
    let rust = native::run(&req)?.predictions;
    Python::initialize();
    let reference = Python::attach(|py| run(py, &req))?.predictions;
    assert_eq!(rust.len(), 6);
    assert_eq!(reference.len(), rust.len());
    assert!(rust[1] < rust[3]);
    for (a, b) in rust.iter().zip(reference) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    Ok(())
}
