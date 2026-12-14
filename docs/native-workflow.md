# Native mixed regression workflow

From the repository root:

```text
cargo test --locked -j 2 --features serde --test workflow_native
cargo run --locked --features serde --example native_workflow -- target/native-workflow.json
```

The example reads the small local TSV files in `tests/fixtures/`, fits only on
the training rows, scores the held-out rows, writes JSON, reloads it and checks
the predictions using `FeatureDataset` and `Workflow::predict_features` on a
file without target values. `Workflow::predict` also accepts labeled datasets
for evaluation. `serde_json` is a dev dependency used by the example; library
consumers select their own serde format. Persistence requires the `serde` feature
and is independent of other checkpoint formats.

The explicit schema requires a header and numerical columns followed by
categorical columns and, for labeled data, a finite numeric target. Feature-only
input omits the target header and values but uses the same complete schema.
Fields are unquoted and
tab-separated. Empty numeric fields are mean-imputed using training data;
all-missing numeric columns, missing categories, nonfinite values, malformed
rows and schema mismatches are rejected. Training-fitted standard scaling
precedes sorted full one-hot category blocks; unseen categories yield zero
blocks. The persisted version 1 includes the schema, fitted statistics,
categories and ridge coefficients. Loading validates their dimensions, order
and finite values before prediction. R² requires at least two nonconstant
targets. This is a deliberately narrow regression workflow, not a general CSV
reader or an arbitrary pipeline serializer.
