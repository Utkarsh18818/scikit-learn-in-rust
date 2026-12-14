//! Bounded kernel comparisons. See docs/profile-dense.md for the controls.
use ndarray::{Zip, linalg::general_mat_mul, s};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use sklearn_rust::{
    Array2, Axis, Labels, Matrix, Result, Vector,
    ensemble::RandomForestClassifier,
    linear_model::{LinearModel, Ridge, SGDClassifier, SgdLoss, SgdOptions, SgdRate, SolverStop},
    tree::{Node, Tree},
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

const ROWS: usize = 16_384;

// Count requests across the pool on a separate pass, outside the timer.
#[global_allocator]
static ALLOCATOR: Meter = Meter;
struct Meter;
static COUNTING: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

fn record(size: usize) {
    if COUNTING.load(Relaxed) {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size, Relaxed);
    }
}

// SAFETY: forward every request, pointer and layout unchanged to System.
// The counters use only atomics, including during allocator initialization.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn compare<T, const N: usize>(cases: [(&str, &dyn Fn() -> T); N]) {
    for (_, run) in cases {
        black_box(run());
    }
    let mut times = [[0.; N]; 9];
    for (round, samples) in times.iter_mut().enumerate() {
        for offset in 0..N {
            let i = (round + offset) % N;
            let start = Instant::now();
            let result = black_box(cases[i].1());
            samples[i] = start.elapsed().as_secs_f64() * 1e3;
            drop(result);
        }
    }
    for (i, (name, run)) in cases.into_iter().enumerate() {
        let mut ms = times.map(|round| round[i]);
        ms.sort_unstable_by(f64::total_cmp);
        BYTES.store(0, Relaxed);
        CALLS.store(0, Relaxed);
        COUNTING.store(true, Relaxed);
        let result = black_box(run());
        COUNTING.store(false, Relaxed);
        println!(
            "{name:24} {:.3} [{:.3}, {:.3}] {:5} {:10}",
            ms[4],
            ms[2],
            ms[6],
            CALLS.load(Relaxed),
            BYTES.load(Relaxed)
        );
        drop(result);
    }
}

// Isolate centering + Gram products, keeping the same four shards and means.
fn grams(x: &Matrix, means: &[Vector], kib: usize, reuse: bool) -> Vec<Matrix> {
    let p = x.ncols();
    let rows = kib * 1024 / (8 * p);
    x.axis_chunks_iter(Axis(0), 4096)
        .into_par_iter()
        .zip(means)
        .map(|(shard, mean)| {
            let mut buffer = None;
            let mut gram = Matrix::zeros((p, p));
            for chunk in shard.axis_chunks_iter(Axis(0), rows) {
                let block = buffer.get_or_insert_with(|| Matrix::zeros((rows, p)));
                let mut z = block.slice_mut(s![..chunk.nrows(), ..]);
                Zip::from(&mut z)
                    .and(chunk)
                    .and_broadcast(mean)
                    .for_each(|out, &v, &m| *out = v - m);
                general_mat_mul(1., &z.t(), &z, 1., &mut gram);
                if !reuse {
                    buffer = None;
                }
            }
            gram
        })
        .collect()
}

fn year(rng: &mut StdRng) {
    let x = Matrix::from_shape_fn((ROWS, 90), |_| rng.random_range(-1.0..1.0));
    let y = &x.column(0) * 5. + x.column(1) + 1990.;
    let means: Vec<_> = x
        .axis_chunks_iter(Axis(0), 4096)
        .map(|shard| shard.mean_axis(Axis(0)).unwrap())
        .collect();
    let reference = grams(&x, &means, 128, true);
    assert_eq!(grams(&x, &means, 128, false), reference);
    for size in [32, 64] {
        for (a, b) in grams(&x, &means, size, true).iter().zip(&reference) {
            assert!(a.iter().zip(b).all(|(u, v)| (u - v).abs() < 1e-9));
        }
    }
    compare([
        ("Gram 32 KiB", &|| grams(&x, &means, 32, true)),
        ("Gram 64 KiB", &|| grams(&x, &means, 64, true)),
        ("Gram 128 KiB", &|| grams(&x, &means, 128, true)),
        ("Gram 128 KiB fresh", &|| grams(&x, &means, 128, false)),
    ]);
    compare([("Ridge fit", &|| Ridge::new(1.).fit(&x, &y).unwrap())]);
}

// Reconstruct the per-class LinearModel path. In the second control the
// first prediction validates the entire matrix for all subsequent classes.
fn scores(x: &Matrix, models: &[LinearModel], recheck: bool) -> Matrix {
    let mut scores = Matrix::zeros((x.nrows(), models.len()));
    for (j, model) in models.iter().enumerate() {
        let column = if recheck || j == 0 {
            model.predict(x).unwrap()
        } else {
            x.dot(&model.coef) + model.intercept
        };
        scores.column_mut(j).assign(&column);
    }
    scores
}

// Change only the number of queries visiting a tree before switching trees.
// The output and Rayon work units (256 queries) are the same for all tiles.
fn traverse<const TILE: usize>(x: &Matrix, trees: &[Tree]) -> Array2<usize> {
    let mut ids = Array2::zeros((x.nrows(), trees.len()));
    ids.axis_chunks_iter_mut(Axis(0), 256)
        .into_par_iter()
        .zip(x.axis_chunks_iter(Axis(0), 256).into_par_iter())
        .for_each(|(mut out, rows)| {
            for start in (0..rows.nrows()).step_by(TILE) {
                for (j, tree) in trees.iter().enumerate() {
                    for i in start..(start + TILE).min(rows.nrows()) {
                        let mut id = 0;
                        while let Node::Split {
                            feature,
                            threshold,
                            missing_left,
                            right,
                        } = tree.nodes()[id]
                        {
                            let v = rows[[i, feature]] as f32 as f64;
                            let left = if v.is_nan() {
                                missing_left
                            } else {
                                v <= threshold
                            };
                            id = if left { id + 1 } else { right };
                        }
                        out[[i, j]] = id;
                    }
                }
            }
        });
    ids
}

fn cover(rng: &mut StdRng) -> Result<()> {
    let mut x = Matrix::zeros((ROWS, 54));
    for mut row in x.rows_mut() {
        for v in row.iter_mut().take(10) {
            *v = rng.random_range(-1.0..1.0);
        }
        row[rng.random_range(10..14)] = 1.;
        row[rng.random_range(14..54)] = 1.;
    }
    let y = Labels::from_shape_fn(ROWS, |i| 1 + ((x[[i, 0]] + 1.) * 3.5) as usize);
    let sgd = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.01),
            max_iter: 1,
            average: Some(1),
            shuffle: false,
            tol: None,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = sgd.fit(&x, &y)?;
    assert_eq!(fit.classes().len(), 7);
    assert_eq!(fit.n_iter(), 1);
    assert_eq!(fit.stop_reason(), SolverStop::FixedEpochs);
    assert_eq!(fit.samples_seen(), ROWS);
    let models: Vec<_> = fit
        .weights()
        .rows()
        .into_iter()
        .zip(fit.intercepts())
        .map(|(coef, intercept)| LinearModel {
            coef: coef.to_owned(),
            intercept,
        })
        .collect();
    let expected = scores(&x, &models, true);
    assert_eq!(scores(&x, &models, false), expected);
    assert_eq!(fit.decision_function(&x)?, expected);
    compare([("SGD fit", &|| sgd.fit(&x, &y).unwrap())]);
    compare([
        ("check each + temp", &|| scores(&x, &models, true)),
        ("check once + temp", &|| scores(&x, &models, false)),
        ("SGD decision_function", &|| {
            fit.decision_function(&x).unwrap()
        }),
    ]);
    compare([("SGD predict", &|| fit.predict(&x).unwrap())]);

    let forest = RandomForestClassifier::new()
        .with_n_estimators(16)
        .with_max_depth(Some(12))
        .fit(
            &x.slice(s![..4096, ..]).to_owned(),
            &y.slice(s![..4096]).to_owned(),
        )?;
    let trees = forest.trees();
    let ids = forest.apply(&x)?;
    assert_eq!(traverse::<1>(&x, trees), ids);
    assert_eq!(traverse::<32>(&x, trees), ids);
    assert_eq!(traverse::<256>(&x, trees), ids);
    compare([
        ("tree tile 1", &|| traverse::<1>(&x, trees)),
        ("tree tile 32", &|| traverse::<32>(&x, trees)),
        ("tree tile 256", &|| traverse::<256>(&x, trees)),
    ]);
    compare([("forest apply", &|| forest.apply(&x).unwrap())]);
    Ok(())
}

fn main() -> Result<()> {
    for threads in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            println!("{threads} thread(s)           median ms [Q1, Q3]  calls      bytes");
            let mut rng = StdRng::seed_from_u64(22);
            year(&mut rng);
            cover(&mut rng)
        })?;
    }
    Ok(())
}
