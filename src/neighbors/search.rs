use super::Graph;
use crate::{Matrix, Result, check, euclidean};
use ndarray::ArrayView1;
use rayon::prelude::*;

type Edge = (usize, f64);
const LEAF: usize = 32;
const LANES: usize = 8;

#[cfg(test)]
mod profile;

/// Exact Euclidean queries. A median-split KD-tree prunes low-dimensional
/// data; small or wide matrices use a scan with the same tie breaking.
#[derive(Clone, Copy, Debug)]
pub struct NearestNeighbors {
    pub n_neighbors: usize,
    pub radius: f64,
}

impl Default for NearestNeighbors {
    fn default() -> Self {
        Self {
            n_neighbors: 5,
            radius: 1.,
        }
    }
}

impl NearestNeighbors {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_neighbors(mut self, k: usize) -> Self {
        self.n_neighbors = k;
        self
    }
    pub fn with_radius(mut self, r: f64) -> Self {
        self.radius = r;
        self
    }
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        self.fit_owned(x.clone())
    }
    pub fn fit_owned(&self, train: Matrix) -> Result<Index> {
        check(&train, train.ncols())?;
        Index::build(train, *self, false)
    }
}

pub struct Index {
    pub(crate) train: Matrix,
    order: Vec<usize>,
    defaults: NearestNeighbors,
    by_radius: bool,
}

// Store only a permutation of row IDs. The midpoint of each slice is
// the pivot, and its two subslices are the children, with logarithmic depth.
fn partition(x: &Matrix, ids: &mut [usize], axis: usize) {
    if ids.len() <= LEAF {
        return;
    }
    let (left, _, right) = ids.select_nth_unstable_by(ids.len() / 2, |&i, &j| {
        x[[i, axis]].total_cmp(&x[[j, axis]]).then(i.cmp(&j))
    });
    let next = (axis + 1) % x.ncols();
    if left.len() > 4096 {
        rayon::join(|| partition(x, left, next), || partition(x, right, next));
    } else {
        partition(x, left, next);
        partition(x, right, next);
    }
}

fn order(a: &Edge, b: &Edge) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))
}

// Partition every k additional candidates instead of maintaining a sorted
// list. The new upper bound is also useful to prune KD-tree branches.
pub(crate) fn push_neighbor(edges: &mut Vec<Edge>, edge: Edge, k: usize) -> Option<f64> {
    edges.push(edge);
    if edges.len() != k.saturating_mul(2) {
        return None;
    }
    let cutoff = edges.select_nth_unstable_by(k - 1, order).1.1;
    edges.truncate(k);
    Some(cutoff)
}

pub(crate) fn finish_neighbors(edges: &mut Vec<Edge>, k: usize) {
    if edges.len() > k {
        edges.select_nth_unstable_by(k, order);
        edges.truncate(k);
    }
    edges.sort_unstable_by(order);
}

struct Search<'a, 'b> {
    train: &'a Matrix,
    row: ArrayView1<'a, f64>,
    exclude: Option<usize>,
    k: usize,
    cutoff: f64,
    edges: &'b mut Vec<Edge>,
}

impl Search<'_, '_> {
    fn visit(&mut self, i: usize) -> Result<()> {
        if self.exclude == Some(i) {
            return Ok(());
        }
        let d = euclidean(self.row, self.train.row(i));
        if !d.is_finite() {
            return Err("distance overflow; rescale input features");
        }
        if d <= self.cutoff
            && let Some(bound) = push_neighbor(self.edges, (i, d), self.k)
        {
            self.cutoff = bound;
        }
        Ok(())
    }
    fn descend(&mut self, ids: &[usize], axis: usize) -> Result<()> {
        if ids.len() <= LEAF {
            for &i in ids {
                self.visit(i)?;
            }
            return Ok(());
        }
        let (left, rest) = ids.split_at(ids.len() / 2);
        let (pivot, right) = rest.split_first().unwrap();
        let delta = self.row[axis] - self.train[[*pivot, axis]];
        let (near, far) = if delta <= 0. {
            (left, right)
        } else {
            (right, left)
        };
        let next = (axis + 1) % self.train.ncols();
        self.descend(near, next)?;
        // Keep the boundary: a row in the far child might win a tie by ID.
        if delta.abs() <= self.cutoff {
            self.visit(*pivot)?;
            self.descend(far, next)?;
        }
        Ok(())
    }
}

// A wide scan can reuse each training value across several queries. Lay out
// the queries by feature so the compiler can vectorize *across* queries,
// preserving the scalar summation order within every squared distance.
struct Panel {
    columns: Vec<[f64; LANES]>,
    edges: [Vec<Edge>; LANES],
}

impl Panel {
    fn new(width: usize) -> Self {
        Self {
            columns: vec![[0.; LANES]; width],
            edges: Default::default(),
        }
    }

    fn scan(
        &mut self,
        train: &[f64],
        queries: &Matrix,
        start: usize,
        exclude_self: bool,
        k: usize,
    ) -> Result<()> {
        for lane in 0..LANES {
            self.edges[lane].clear();
            for (column, &x) in self.columns.iter_mut().zip(queries.row(start + lane)) {
                column[lane] = x;
            }
        }
        let mut upper = [f64::INFINITY; LANES];
        for (i, row) in train.chunks_exact(self.columns.len()).enumerate() {
            let mut squares = [0.; LANES];
            for (&v, column) in row.iter().zip(&self.columns) {
                for lane in 0..LANES {
                    let delta = column[lane] - v;
                    squares[lane] += delta * delta;
                }
            }
            for lane in 0..LANES {
                let sq = squares[lane];
                if sq.is_normal() && sq > upper[lane] {
                    continue;
                }
                if exclude_self && i == start + lane {
                    continue;
                }
                let d = if sq.is_normal() {
                    sq.sqrt()
                } else {
                    // The scalar path recovers underflowed or overflowed norms.
                    euclidean(queries.row(start + lane), ArrayView1::from(row))
                };
                if !d.is_finite() {
                    return Err("distance overflow; rescale input features");
                }
                if let Some(bound) = push_neighbor(&mut self.edges[lane], (i, d), k) {
                    // A rounded square root can tie even if sq > bound².
                    // Reject only beyond the next representable distance.
                    upper[lane] = bound.next_up().powi(2);
                }
            }
        }
        Ok(())
    }
}

impl Index {
    fn build(train: Matrix, defaults: NearestNeighbors, by_radius: bool) -> Result<Self> {
        if train.is_empty() {
            return Err("expected nonempty training matrix");
        }
        if defaults.n_neighbors == 0 || defaults.radius < 0. || !defaults.radius.is_finite() {
            return Err("require positive k and finite nonnegative radius");
        }
        let mut order = Vec::new();
        if train.nrows() > 2 * LEAF && train.ncols() <= 12 {
            order.extend(0..train.nrows());
            partition(&train, &mut order, 0);
        }
        Ok(Self {
            train,
            order,
            defaults,
            by_radius,
        })
    }
    pub(super) fn knn(train: Matrix, k: usize) -> Result<Self> {
        if k > train.nrows() {
            return Err("n_neighbors exceeds number of samples");
        }
        Self::build(train, NearestNeighbors::new().with_n_neighbors(k), false)
    }
    pub(super) fn radius(train: Matrix, r: f64) -> Result<Self> {
        Self::build(train, NearestNeighbors::new().with_radius(r), true)
    }
    pub fn n_samples_fit(&self) -> usize {
        self.train.nrows()
    }
    pub(super) fn limits(&self) -> (usize, f64) {
        if self.by_radius {
            (self.train.nrows(), self.defaults.radius)
        } else {
            (self.defaults.n_neighbors, f64::INFINITY)
        }
    }
    fn gather(
        &self,
        row: ArrayView1<f64>,
        exclude: Option<usize>,
        (k, cutoff): (usize, f64),
        edges: &mut Vec<Edge>,
    ) -> Result<()> {
        edges.clear();
        let mut search = Search {
            train: &self.train,
            row,
            exclude,
            k,
            cutoff,
            edges,
        };
        if self.order.is_empty() {
            for i in 0..self.train.nrows() {
                search.visit(i)?;
            }
        } else {
            search.descend(&self.order, 0)?;
        }
        Ok(())
    }
    fn collect(
        &self,
        row: ArrayView1<f64>,
        exclude: Option<usize>,
        limits: (usize, f64),
        edges: &mut Vec<Edge>,
    ) -> Result<()> {
        self.gather(row, exclude, limits, edges)?;
        finish_neighbors(edges, limits.0);
        Ok(())
    }
    /// Internal radius queries can reuse a worker's buffer without sorting
    /// by distance or allocating an entire graph.
    pub(crate) fn within(
        &self,
        row: ArrayView1<f64>,
        radius: f64,
        edges: &mut Vec<Edge>,
    ) -> Result<()> {
        self.gather(row, None, (self.n_samples_fit(), radius), edges)
    }
    pub(crate) fn search(&self, row: ArrayView1<f64>, edges: &mut Vec<Edge>) -> Result<()> {
        self.collect(row, None, self.limits(), edges)
    }
    pub(crate) fn map<T: Send + Default>(
        &self,
        x: Option<&Matrix>,
        limits: (usize, f64),
        f: impl Fn(&[Edge]) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if let Some(x) = x {
            check(x, self.train.ncols())?;
        }
        let mut out = Vec::new();
        out.resize_with(x.unwrap_or(&self.train).nrows(), T::default);
        self.fill(x, limits, &mut out, |edges, row| {
            row[0] = f(edges)?;
            Ok(())
        })?;
        Ok(out)
    }

    // A checked query matrix maps to one output row per query: a label,
    // a list of edges or a full row of class probabilities. Write directly
    // into disjoint slices so even wide probability outputs need no copy.
    pub(super) fn fill<T: Send>(
        &self,
        x: Option<&Matrix>,
        limits: (usize, f64),
        out: &mut [T],
        write: impl Fn(&[Edge], &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        let queries = x.unwrap_or(&self.train);
        let width = out.len() / queries.nrows();
        debug_assert_eq!(width * queries.nrows(), out.len());
        let (k, cutoff) = limits;
        // Limit each worker to 32 KiB of query values and small top-k buffers.
        // Radius, tree and strided training queries retain the scalar search.
        if self.order.is_empty()
            && (13..=512).contains(&queries.ncols())
            && queries.nrows() >= LANES
            && k <= 128
            && cutoff == f64::INFINITY
            && let Some(train) = self.train.as_slice()
        {
            let mut blocks = out.par_chunks_exact_mut(LANES * width);
            let tail = blocks.take_remainder();
            blocks.enumerate().try_for_each_init(
                || Panel::new(queries.ncols()),
                |panel, (block, dst)| {
                    panel.scan(train, queries, block * LANES, x.is_none(), k)?;
                    for (edges, row) in panel.edges.iter_mut().zip(dst.chunks_exact_mut(width)) {
                        finish_neighbors(edges, k);
                        write(edges, row)?;
                    }
                    Ok(())
                },
            )?;
            let mut edges = Vec::new();
            let start = queries.nrows() / LANES * LANES;
            for (i, row) in (start..).zip(tail.chunks_exact_mut(width)) {
                self.collect(queries.row(i), x.is_none().then_some(i), limits, &mut edges)?;
                write(&edges, row)?;
            }
            return Ok(());
        }
        out.par_chunks_exact_mut(width)
            .enumerate()
            .try_for_each_init(Vec::new, |edges, (i, row)| {
                self.collect(queries.row(i), x.is_none().then_some(i), limits, edges)?;
                write(edges, row)
            })
    }
    pub(super) fn map_neighbors<T: Send + Default>(
        &self,
        x: &Matrix,
        f: impl Fn(&[Edge]) -> T + Sync,
    ) -> Result<Vec<T>> {
        self.map(Some(x), self.limits(), |edges| Ok(f(edges)))
    }
    pub(super) fn try_map_neighbors<T: Send + Default>(
        &self,
        x: &Matrix,
        f: impl Fn(&[Edge]) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        self.map(Some(x), self.limits(), f)
    }
    pub(super) fn leave_one_out<T: Send + Default>(
        &self,
        f: impl Fn(&[Edge]) -> T + Sync,
    ) -> Result<Vec<T>> {
        self.map(None, self.limits(), |edges| Ok(f(edges)))
    }
    /// Pass `None` to query all training rows with their own IDs excluded.
    pub fn kneighbors(&self, x: Option<&Matrix>, k: Option<usize>) -> Result<Graph> {
        let k = k.unwrap_or(self.defaults.n_neighbors);
        if k == 0 || k > self.n_samples_fit() - usize::from(x.is_none()) {
            return Err("n_neighbors must be positive and cannot exceed available neighbors");
        }
        self.map(x, (k, f64::INFINITY), |edges| Ok(edges.to_vec()))
    }
    /// Sorted neighbors at distance ≤ radius. As for `kneighbors`, implicit
    /// training queries exclude the row itself but keep all its duplicates.
    pub fn radius_neighbors(&self, x: Option<&Matrix>, radius: Option<f64>) -> Result<Graph> {
        let r = radius.unwrap_or(self.defaults.radius);
        if r < 0. || !r.is_finite() {
            return Err("radius must be finite and nonnegative");
        }
        self.map(x, (self.n_samples_fit(), r), |edges| Ok(edges.to_vec()))
    }
    pub fn transform(&self, x: &Matrix) -> Result<Graph> {
        if self.by_radius {
            self.radius_neighbors(Some(x), None)
        } else {
            self.kneighbors(Some(x), None)
        }
    }
}
