//! Single-thread microkernels for the two bounded pixel ranges. Unlike the
//! fused estimator, replay one fixed query batch so each step has its own clock.
use anyhow::{Error, Result, ensure};
use sklearn_bench::{Case, Job};
use sklearn_rust::{
    Axis, Labels, Matrix,
    neighbors::{Graph, KNeighborsClassifier, NearestNeighbors},
};
use std::{hint::black_box, time::Instant};

const LANES: usize = 8;
const QUERIES: usize = LANES * 4;
const K: usize = 5;
const TRIALS: usize = 7;
type Panel = [f64; LANES];

fn scalar(train: &[f64], queries: &Matrix, out: &mut [Panel]) {
    let n = train.len() / queries.ncols();
    for (q, query) in queries.rows().into_iter().enumerate() {
        let start = (q / LANES) * n;
        let query = query.as_slice().unwrap();
        for (row, dst) in train.chunks_exact(query.len()).zip(&mut out[start..]) {
            let mut sum = 0.;
            for (&x, &v) in row.iter().zip(query) {
                let delta = v - x;
                sum += delta * delta;
            }
            dst[q % LANES] = sum;
        }
    }
}

// A training tile can stay hot across panels, at the cost of switching
// between the four sets of packed query columns more frequently.
fn panels(train: &[f64], packed: &[Panel], width: usize, tile: usize, out: &mut [Panel]) {
    let n = train.len() / width;
    for (block, rows) in train.chunks(width * tile).enumerate() {
        for (columns, dst) in packed.chunks_exact(width).zip(out.chunks_exact_mut(n)) {
            for (row, result) in rows.chunks_exact(width).zip(&mut dst[block * tile..]) {
                let mut sums = [0.; LANES];
                for (&v, column) in row.iter().zip(columns) {
                    for lane in 0..LANES {
                        let d = column[lane] - v;
                        sums[lane] += d * d;
                    }
                }
                *result = sums;
            }
        }
    }
}

// Replay the 2k partition and rounded cutoff on finite pixel distances.
fn select(distances: &[Panel], graph: &mut Graph) {
    let order = |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));
    let n = distances.len() / (QUERIES / LANES);
    for (block, edges) in distances
        .chunks_exact(n)
        .zip(graph.as_chunks_mut::<LANES>().0)
    {
        let mut upper = [f64::INFINITY; LANES];
        for row in edges.iter_mut() {
            row.clear();
        }
        for (i, sums) in block.iter().enumerate() {
            for (j, row) in edges.iter_mut().enumerate() {
                if sums[j] <= upper[j] {
                    row.push((i, sums[j].sqrt()));
                    if row.len() == 2 * K {
                        let bound = row.select_nth_unstable_by(K - 1, order).1.1;
                        upper[j] = bound.next_up().powi(2);
                        row.truncate(K);
                    }
                }
            }
        }
        for row in edges {
            if row.len() > K {
                row.select_nth_unstable_by(K, order);
                row.truncate(K);
            }
            row.sort_unstable_by(order);
        }
    }
}

fn vote(graph: &Graph, labels: &Labels) -> [usize; QUERIES] {
    std::array::from_fn(|i| {
        let mut counts = [0u8; 10];
        for &(id, _) in &graph[i] {
            counts[labels[id]] += 1;
        }
        (0..10).max_by_key(|&j| (counts[j], 9 - j)).unwrap()
    })
}

pub fn run() -> Result<()> {
    for case in [Case::Digits, Case::MnistKnn] {
        let (name, _, _, train, _, features) = case.spec();
        let job = Job {
            case,
            train,
            test: QUERIES,
            features,
            seed: 42,
            threads: 1,
            repeats: TRIALS,
            batch_rows: None,
            average: None,
        };
        let (x, y, queries) = if case == Case::Digits {
            let (x, y) = job.split(true)?;
            let (test, _) = job.split(false)?;
            (
                x,
                y,
                test.slice_axis(Axis(0), (..QUERIES).into()).to_owned(),
            )
        } else {
            let data = super::idx::load(&job, &crate::cache::MNIST)?;
            (data.x, data.y, data.test)
        };
        let labels = y.mapv(|v| v as usize);
        let queries = queries.as_standard_layout().into_owned();
        let data = x.as_standard_layout();
        let rows = data.as_slice().unwrap();
        let packed: Vec<Panel> = (0..features * QUERIES / LANES)
            .map(|i| std::array::from_fn(|j| queries[[i / features * LANES + j, i % features]]))
            .collect();
        let mut reference = vec![[0.; LANES]; train * QUERIES / LANES];
        scalar(rows, &queries, &mut reference);
        let mut out = vec![[0.; LANES]; reference.len()];
        let mut graph = vec![Vec::new(); QUERIES];
        select(&reference, &mut graph);
        let predicted = vote(&graph, &labels);
        let mut samples = [[0.; TRIALS]; 6];
        // Rotate through a warm-up and seven trials. Amortize the clock on
        // tiny votes; black_box prevents hoisting them out of the loop.
        for round in 0..=TRIALS {
            for i in 0..samples.len() {
                let phase = (i + round) % samples.len();
                if phase < 4 {
                    out.fill([f64::NAN; LANES]);
                }
                let start = Instant::now();
                match phase {
                    0 => scalar(rows, &queries, &mut out),
                    1..=3 => panels(
                        rows,
                        &packed,
                        features,
                        [train, 256, 32][phase - 1],
                        &mut out,
                    ),
                    4 => select(&reference, &mut graph),
                    _ => {
                        for _ in 0..1024 {
                            black_box(vote(black_box(&graph), black_box(&labels)));
                        }
                    }
                }
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if round > 0 {
                    samples[phase][round - 1] = if phase == 5 { ms / 1024. } else { ms };
                }
                if phase < 4 {
                    ensure!(
                        out == reference,
                        "distance mismatch for {name}, phase {phase}"
                    );
                }
            }
        }
        let index = NearestNeighbors::new().fit(&x).map_err(Error::msg)?;
        ensure!(
            index
                .kneighbors(Some(&queries), Some(K))
                .map_err(Error::msg)?
                == graph,
            "different neighbors on {name}"
        );
        drop(index);
        let model = KNeighborsClassifier::new()
            .fit_owned(x, labels)
            .map_err(Error::msg)?;
        ensure!(
            model.predict(&queries).map_err(Error::msg)?.to_vec() == predicted,
            "different labels on {name}"
        );
        println!("{name}: {train} × {features}, {QUERIES} queries, k={K}, exact matches");
        for (label, mut times) in ["scalar", "panel", "tile 256", "tile 32", "select", "vote"]
            .into_iter()
            .zip(samples)
        {
            times.sort_by(f64::total_cmp);
            println!(
                "  {label:8} {:10.6} ms · trials {times:?}",
                times[TRIALS / 2]
            );
        }
    }
    Ok(())
}
