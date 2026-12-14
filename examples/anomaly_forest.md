# Isolation forest on a local dataset

Run `cargo run --locked --example anomaly_forest -- /path/to/numeric.csv` on
an existing local dataset. The CSV must have a header and only finite numeric
feature columns, with no labels, quoted fields, or missing values. Remove
identifiers and label columns beforehand. The example prints up to ten rows
with the lowest scores and uses the whole file in memory; use a small file.
It requires no network. Results are exploratory rankings, not verified anomaly
labels, and depend on the choice and representation of features.

Each isolation tree samples without replacement (default min(256, n)), chooses
a random nonconstant feature and a uniform split between its observed extremes,
and stops at ceil(log2(sample size)). The score is
`-2^(-mean(depth + c(leaf size))/c(sample size))`; for n > 2,
`c(n) = 2(ln(n-1) + Euler's constant) - 2(n-1)/n`, with c(1)=0 and c(2)=1.
The singleton score is defined as -0.5. Automatic contamination uses offset
-0.5; a specified contamination uses the linearly interpolated training-score
quantile. A decision below zero is an outlier; ties are inliers.

RandomTreesEmbedding uses all training rows and one CSR indicator per tree.
Its uniformly chosen random splits are not scikit-learn's random-target
ExtraTrees fitting procedure. Both algorithms use Rust's seeded RNG, so neither
is expected to reproduce scikit-learn's exact trees or numeric outputs.

Why is the dot product of two encoded rows a similarity measure? Each
tree's block contributes one if both points reach the same leaf and zero
otherwise. [`shared_leaf_count`](../proofs/Baselines.lean) checks that
count given the two leaf IDs per tree. [Rust tests](../tests/anomaly_forest.rs)
check the actual CSR offsets, paths and contamination ties. The proof does
not cover sampling, the path-length approximation or anomaly quality.

## Bundled digits reference

The ignored Rust/PyO3 reference test can be reproduced in the repository's
configured reference environment with `cargo xtask reference anomaly_reference`.
It uses scikit-learn's bundled digits data (no download): scanning a prefix in
dataset order, it trains on the first 300 non-9 rows, then evaluates the next
100 non-9 rows and 30 digit-9 rows, all disjoint from training. Digit 9 is
treated as the novelty class. With 100 trees, 128 samples per tree, and seed
42, a local run measured ROC AUC of **0.665667** for native and **0.729667**
for scikit-learn, using negative `score_samples` as the anomaly score. AUC is
the fraction of anomaly/normal pairs correctly ranked, counting ties as half.
This is one bounded, ordered split, not a general performance estimate.

On the same holdout, 10 depth-4 embedding trees produced native shape
130 × 143 and scikit-learn shape 130 × 141; each had 1,300 stored entries.
Different tree-building procedures need not produce the same columns or scores.
