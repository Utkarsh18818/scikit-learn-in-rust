//! Opt-in, single-worker experiments; see docs/knn-profile.md.
use super::*;
use std::{
    env, fs,
    hint::black_box,
    time::{Duration, Instant},
};

const ROWS: usize = 32;
const FEATURES: usize = 64;

// Experimental cache tiling, deliberately kept out of automatic dispatch until
// measured. Every lane still adds features left-to-right; no dot-product identity
// or reduction across features changes rounding or the extreme-norm fallback.
impl Panel {
    fn scan_tiled(
        &mut self,
        train: &[f64],
        queries: &Matrix,
        start: usize,
        exclude_self: bool,
        k: usize,
    ) -> Result<()> {
        for lane in 0..LANES {
            self.edges[lane].clear();
            for (column, &value) in self.columns.iter_mut().zip(queries.row(start + lane)) {
                column[lane] = value;
            }
        }
        let width = self.columns.len();
        let mut upper = [f64::INFINITY; LANES];
        for (block, rows) in train.chunks(ROWS * width).enumerate() {
            let mut squares = [[0.; LANES]; ROWS];
            for first in (0..width).step_by(FEATURES) {
                let end = (first + FEATURES).min(width);
                for (row, sums) in rows.chunks_exact(width).zip(&mut squares) {
                    for (&value, column) in row[first..end].iter().zip(&self.columns[first..end]) {
                        for lane in 0..LANES {
                            let delta = column[lane] - value;
                            sums[lane] += delta * delta;
                        }
                    }
                }
            }
            for (offset, (row, sums)) in rows.chunks_exact(width).zip(squares).enumerate() {
                let id = block * ROWS + offset;
                for lane in 0..LANES {
                    let sq = sums[lane];
                    if sq.is_normal() && sq > upper[lane] || exclude_self && id == start + lane {
                        continue;
                    }
                    let distance = if sq.is_normal() {
                        sq.sqrt()
                    } else {
                        euclidean(queries.row(start + lane), ArrayView1::from(row))
                    };
                    if !distance.is_finite() {
                        return Err("distance overflow; rescale input features");
                    }
                    if let Some(bound) = push_neighbor(&mut self.edges[lane], (id, distance), k) {
                        upper[lane] = bound.next_up().powi(2);
                    }
                }
            }
        }
        Ok(())
    }
}

#[test]
fn tiled_scan_matches_full_sort_for_layouts_ties_and_extremes() -> Result<()> {
    for width in [13, 19, 63, 64, 65, 512, 513, 784, 3072] {
        let mut train =
            Matrix::from_shape_fn((67, width), |(i, j)| ((i % 19) * (j + 3) % 13) as f64);
        for (i, value) in [1e-200, 2e-200, 1e200, -1e200].into_iter().enumerate() {
            train.row_mut(i).fill(value);
        }
        let queries = train.t().as_standard_layout().into_owned().reversed_axes();
        for k in [1, 5, 32, 66] {
            for exclude in [false, true] {
                let mut panel = Panel::new(width);
                // Includes the final partial training tile and the first/last
                // full query panels. Strided queries are copied into columns.
                for start in [0, 56] {
                    panel.scan_tiled(train.as_slice().unwrap(), &queries, start, exclude, k)?;
                    let mut untiled = Panel::new(width);
                    untiled.scan(train.as_slice().unwrap(), &queries, start, exclude, k)?;
                    for (lane, edges) in panel.edges.iter_mut().enumerate() {
                        let mut expected: Vec<_> = train
                            .rows()
                            .into_iter()
                            .enumerate()
                            .filter(|(id, _)| !exclude || *id != start + lane)
                            .map(|(id, row)| (id, euclidean(queries.row(start + lane), row)))
                            .collect();
                        expected.sort_unstable_by(order);
                        finish_neighbors(edges, k);
                        finish_neighbors(&mut untiled.edges[lane], k);
                        assert_eq!(*edges, expected[..k], "width={width}, k={k}");
                        assert_eq!(*edges, untiled.edges[lane], "untiled width={width}, k={k}");
                    }
                }
            }
        }
        train.row_mut(66).fill(f64::MAX);
        assert!(
            Panel::new(width)
                .scan_tiled(train.as_slice().unwrap(), &queries, 0, false, 1)
                .is_err()
        );
        assert!(Panel::new(width).scan(train.as_slice().unwrap(), &queries, 0, false, 1).is_err());
    }
    Ok(())
}

struct Input {
    train: Matrix,
    queries: Matrix,
    labels: Vec<usize>,
    truth: Vec<usize>,
}

fn input(path: &str) -> Input {
    let bytes = fs::read(path).expect("read KNN_PROFILE_INPUT");
    assert_eq!(&bytes[..8], b"KNNPROF1");
    let mut words = bytes[8..]
        .as_chunks::<8>().0.iter()
        .map(|b| u64::from_le_bytes(*b));
    let n = words.next().unwrap() as usize;
    let q = words.next().unwrap() as usize;
    let d = words.next().unwrap() as usize;
    let train = Matrix::from_shape_vec(
        (n, d),
        words.by_ref().take(n * d).map(f64::from_bits).collect(),
    )
    .unwrap();
    let queries = Matrix::from_shape_vec(
        (q, d),
        words.by_ref().take(q * d).map(f64::from_bits).collect(),
    )
    .unwrap();
    let labels: Vec<_> = words.by_ref().take(n).map(|v| v as usize).collect();
    let truth: Vec<_> = words.by_ref().take(q).map(|v| v as usize).collect();
    assert_eq!(labels.len(), n);
    assert_eq!(truth.len(), q);
    assert!(words.next().is_none());
    assert_eq!(bytes.len() % 8, 0);
    assert!(labels.iter().chain(&truth).all(|&v| v < 10));
    Input {
        train,
        queries,
        labels,
        truth,
    }
}

fn vote(edges: &[Edge], labels: &[usize]) -> usize {
    let mut counts = [0usize; 10];
    for &(id, _) in edges {
        counts[labels[id]] += 1;
    }
    (0..10)
        .max_by_key(|&id| (counts[id], std::cmp::Reverse(id)))
        .unwrap()
}

fn run(
    index: &Index,
    queries: &Matrix,
    labels: &[usize],
    mode: &str,
) -> Result<(Graph, Vec<usize>)> {
    let mut graph = Vec::with_capacity(queries.nrows());
    let mut predictions = Vec::with_capacity(queries.nrows());
    let mut panel = Panel::new(queries.ncols());
    let mut start = 0;
    while mode != "scalar" && start + LANES <= queries.nrows() {
        if mode == "tiled" {
            panel.scan_tiled(index.train.as_slice().unwrap(), queries, start, false, 5)?;
        } else {
            panel.scan(index.train.as_slice().unwrap(), queries, start, false, 5)?;
        }
        for edges in &mut panel.edges {
            finish_neighbors(edges, 5);
            predictions.push(vote(edges, labels));
            graph.push(edges.clone());
        }
        start += LANES;
    }
    for i in start..queries.nrows() {
        let mut edges = Vec::new();
        index.collect(queries.row(i), None, (5, f64::INFINITY), &mut edges)?;
        predictions.push(vote(&edges, labels));
        graph.push(edges);
    }
    Ok((graph, predictions))
}

fn status_kib(field: &str) -> usize {
    fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|line| {
            line.strip_prefix(field)
                .and_then(|s| s.split_whitespace().next()?.parse().ok())
        })
        .unwrap_or(0)
}

// Stage isolation uses only one query's distances at a time. These costs do
// not add up to panel wall time: distance-only has no top-k bound, and selection
// replays retained distances from memory. No pairwise matrix is allocated.
fn stages(index: &Index, queries: &Matrix, labels: &[usize]) -> Result<[Duration; 3]> {
    let mut elapsed = [Duration::ZERO; 3];
    let mut distances = vec![0.; index.train.nrows()];
    let mut edges = Vec::new();
    for query in queries.rows() {
        let start = Instant::now();
        for (d, row) in distances.iter_mut().zip(index.train.rows()) {
            *d = euclidean(query, row);
        }
        elapsed[0] += start.elapsed();
        let start = Instant::now();
        edges.clear();
        let mut cutoff = f64::INFINITY;
        for (id, &d) in distances.iter().enumerate() {
            if !d.is_finite() {
                return Err("distance overflow; rescale input features");
            }
            if d <= cutoff
                && let Some(bound) = push_neighbor(&mut edges, (id, d), 5)
            {
                cutoff = bound;
            }
        }
        finish_neighbors(&mut edges, 5);
        elapsed[1] += start.elapsed();
        let start = Instant::now();
        for _ in 0..128 {
            black_box(vote(black_box(&edges), black_box(labels)));
        }
        elapsed[2] += start.elapsed() / 128;
    }
    Ok(elapsed)
}

#[test]
#[ignore = "requires an explicit real-image input and release build; see docs/knn-profile.md"]
fn real_images() -> Result<()> {
    let data = input(&env::var("KNN_PROFILE_INPUT").expect("set KNN_PROFILE_INPUT"));
    let mode = env::var("KNN_PROFILE_MODE").unwrap_or_else(|_| "panel".into());
    assert!(["scalar", "panel", "tiled"].contains(&mode.as_str()));
    let repeats: usize = env::var("KNN_PROFILE_REPEATS")
        .unwrap_or_else(|_| "3".into())
        .parse()
        .unwrap();
    assert!(repeats > 0);
    let before_fit = status_kib("VmRSS:");
    let index = NearestNeighbors::new().fit(&data.train)?;
    let after_fit = status_kib("VmRSS:");
    let expected = run(&index, &data.queries, &data.labels, "scalar")?;
    let reference = fs::read(format!(
        "{}.sklearn",
        env::var("KNN_PROFILE_INPUT").unwrap()
    ))
    .expect("prepare scikit-learn reference labels");
    let reference: Vec<_> = reference
        .as_chunks::<8>().0.iter()
        .map(|b| u64::from_le_bytes(*b) as usize)
        .collect();
    assert_eq!(reference.len(), expected.1.len());
    let reference_matches = reference
        .iter()
        .zip(&expected.1)
        .filter(|(a, b)| a == b)
        .count();
    assert_eq!(run(&index, &data.queries, &data.labels, &mode)?, expected);
    let mut samples = Vec::new();
    for _ in 0..repeats {
        let start = Instant::now();
        let output = black_box(run(&index, black_box(&data.queries), &data.labels, &mode)?);
        samples.push(start.elapsed().as_secs_f64());
        assert_eq!(output, expected);
    }
    let peak = status_kib("VmHWM:");
    samples.sort_by(f64::total_cmp);
    let phases = stages(&index, &data.queries, &data.labels)?;
    let correct = expected
        .1
        .iter()
        .zip(&data.truth)
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "PROFILE mode={mode} train={} queries={} features={} repeats={repeats} seconds={samples:?} median_s={} fit_rss_delta_kib={} process_peak_kib={peak} distance_s={} selection_s={} voting_s={} correct={correct} scalar_agreement=1.0 sklearn_agreement={}",
        data.train.nrows(),
        data.queries.nrows(),
        data.train.ncols(),
        samples[repeats / 2],
        after_fit.saturating_sub(before_fit),
        phases[0].as_secs_f64(),
        phases[1].as_secs_f64(),
        phases[2].as_secs_f64(),
        reference_matches as f64 / reference.len() as f64
    );
    Ok(())
}
