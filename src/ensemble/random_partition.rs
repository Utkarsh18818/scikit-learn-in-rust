use crate::Matrix;
use rand::{Rng, rngs::StdRng, seq::SliceRandom};

pub(super) enum Node {
    Leaf {
        count: usize,
        id: usize,
    },
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
}

pub(super) struct Tree {
    nodes: Vec<Node>,
    pub leaves: usize,
}

impl Tree {
    pub fn fit(x: &Matrix, rows: Vec<usize>, max_depth: usize, rng: &mut StdRng) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            leaves: 0,
        };
        tree.grow(x, rows, 0, max_depth, rng);
        tree
    }

    fn grow(
        &mut self,
        x: &Matrix,
        rows: Vec<usize>,
        depth: usize,
        max_depth: usize,
        rng: &mut StdRng,
    ) -> usize {
        let index = self.nodes.len();
        self.nodes.push(Node::Leaf {
            count: rows.len(),
            id: self.leaves,
        });
        let mut features: Vec<_> = (0..x.ncols()).collect();
        features.shuffle(rng);
        if depth < max_depth && rows.len() > 1 {
            for feature in features {
                let (min, max) = rows
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &i| {
                        (a.min(x[[i, feature]]), b.max(x[[i, feature]]))
                    });
                if min >= max {
                    continue;
                }
                let u: f64 = rng.random();
                let mut threshold = min * (1. - u) + max * u;
                // Rounding can put a threshold at the upper endpoint.
                if threshold >= max || threshold < min || !threshold.is_finite() {
                    threshold = min;
                }
                let (left, right): (Vec<_>, Vec<_>) = rows
                    .iter()
                    .copied()
                    .partition(|&i| x[[i, feature]] <= threshold);
                if left.is_empty() || right.is_empty() {
                    continue;
                }
                let left = self.grow(x, left, depth + 1, max_depth, rng);
                let right = self.grow(x, right, depth + 1, max_depth, rng);
                self.nodes[index] = Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                };
                return index;
            }
        }
        self.leaves += 1;
        index
    }

    pub fn apply(&self, x: &Matrix, row: usize) -> (usize, usize, usize) {
        let (mut index, mut depth) = (0, 0);
        loop {
            match self.nodes[index] {
                Node::Leaf { count, id } => return (id, depth, count),
                Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    index = if x[[row, feature]] <= threshold {
                        left
                    } else {
                        right
                    };
                    depth += 1;
                }
            }
        }
    }
}
