//! Unsupervised sparse leaf indicators from random axis-aligned partitions.
use super::random_partition::Tree;
use crate::{Array2, Matrix, Result, check, csr::CsrMatrix};
use rand::{SeedableRng, rngs::StdRng};

/// Random partitions of all training rows, stopped at `max_depth`.
/// Unlike scikit-learn's random-target ExtraTrees, split features are selected
/// uniformly among nonconstant features; exact seeded parity is not expected.
#[derive(Clone, Copy, Debug)]
pub struct RandomTreesEmbedding {
    pub n_estimators: usize,
    pub max_depth: usize,
    pub random_state: u64,
}
impl Default for RandomTreesEmbedding {
    fn default() -> Self {
        Self {
            n_estimators: 10,
            max_depth: 5,
            random_state: 0,
        }
    }
}
pub struct FittedRandomTreesEmbedding {
    trees: Vec<Tree>,
    offsets: Vec<usize>,
    width: usize,
}
impl RandomTreesEmbedding {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }
    pub fn with_max_depth(mut self, n: usize) -> Self {
        self.max_depth = n;
        self
    }
    pub fn with_random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }
    pub fn fit(&self, x: &Matrix) -> Result<FittedRandomTreesEmbedding> {
        check(x, x.ncols())?;
        if self.n_estimators == 0 {
            return Err("n_estimators must be positive");
        }
        let mut rng = StdRng::seed_from_u64(self.random_state);
        let mut trees = Vec::with_capacity(self.n_estimators);
        let mut offsets = vec![0usize];
        for _ in 0..self.n_estimators {
            let tree = Tree::fit(x, (0..x.nrows()).collect(), self.max_depth, &mut rng);
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(tree.leaves)
                    .ok_or("too many leaves")?,
            );
            trees.push(tree);
        }
        Ok(FittedRandomTreesEmbedding {
            trees,
            offsets,
            width: x.ncols(),
        })
    }
}
impl FittedRandomTreesEmbedding {
    pub fn n_features_out(&self) -> usize {
        *self.offsets.last().unwrap()
    }
    /// Local leaf IDs are stable and contiguous within each tree.
    pub fn apply(&self, x: &Matrix) -> Result<Array2<usize>> {
        check(x, self.width)?;
        Ok(Array2::from_shape_fn(
            (x.nrows(), self.trees.len()),
            |(i, j)| self.trees[j].apply(x, i).0,
        ))
    }
    /// One stored unit entry per tree and row, in canonical CSR order.
    pub fn transform(&self, x: &Matrix) -> Result<CsrMatrix> {
        let leaves = self.apply(x)?;
        let nnz = x
            .nrows()
            .checked_mul(self.trees.len())
            .ok_or("embedding too large")?;
        let mut indices = Vec::with_capacity(nnz);
        let mut offsets = Vec::with_capacity(x.nrows() + 1);
        offsets.push(0);
        for row in leaves.rows() {
            indices.extend(
                row.iter()
                    .enumerate()
                    .map(|(j, &leaf)| self.offsets[j] + leaf),
            );
            offsets.push(indices.len());
        }
        CsrMatrix::new(
            (x.nrows(), self.n_features_out()),
            offsets,
            indices,
            vec![1.; nnz],
        )
    }
}
