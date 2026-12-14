# Dense kernels and tree traversal (issue 22)

Run the [native example](../examples/profile_dense.rs) from the repository
root with the locked dependencies cached:

```sh
CARGO_INCREMENTAL=0 cargo run --locked --offline -j 2 --release --example profile_dense
```

The example creates local Rayon pools of one and two workers in turn.
Each gets the same synthetic inputs (seed 22, 16,384 rows). It warms each
case once, rotates the starting case for nine rounds, then counts allocations
in a separate invocation. Timings include constructing the result, exclude
dropping it and exclude fixture setup. The example prints median and quartiles
in milliseconds. The allocator counts process-wide Rust requests including
zeroed allocations, full new sizes on reallocation, result storage and
library scratch. Bytes are cumulative requests, **not peak memory**.

## Observations

Two release runs (A / B) on a shared `aarch64-apple-darwin` host, rustc
1.100.1, default features. Compare medians **within** each run: absolute
times varied considerably. B follows a lint cleanup of sample storage and
target construction. Allocation counts were identical across runs and pool
sizes for the controlled cases below.

| Kernel | 1 worker (ms) | 2 workers (ms) | Calls | Bytes |
| --- | ---: | ---: | ---: | ---: |
| Center + Gram, reuse 32 KiB | 9.512 / 5.688 | 4.962 / 3.193 | 377 | 20,836,288 |
| Center + Gram, reuse 64 KiB | 9.138 / 5.550 | 4.672 / 3.036 | 193 | 20,968,768 |
| Center + Gram, reuse 128 KiB | 9.024 / 5.595 | 4.715 / 3.030 | 101 | 21,230,848 |
| Center + Gram, fresh 128 KiB | 9.327 / 5.614 | 4.832 / 3.099 | 189 | 32,762,368 |
| SGD scores, check each class + temporary | 2.310 / 1.491 | 2.386 / 1.609 | 8 | 1,835,008 |
| SGD scores, check once + temporary | 1.537 / 0.943 | 1.537 / 1.024 | 8 | 1,835,008 |
| SGD scores, check once + direct output | 1.589 / 0.957 | 1.533 / 1.047 | 1 | 917,504 |
| Tree traversal, 1 query per tree visit | 19.353 / 12.445 | 11.115 / 6.320 | 1 | 2,097,152 |
| Tree traversal, 32 queries per visit | 19.867 / 12.671 | 10.362 / 6.531 | 1 | 2,097,152 |
| Tree traversal, 256 queries per visit | 19.444 / 12.844 | 10.816 / 6.653 | 1 | 2,097,152 |

For context, run B public API medians (one / two workers, ms) were 6.045 /
3.501 for Ridge fit, 22.086 / 13.778 for SGD fit, 1.030 / 1.107 for SGD
predict and 13.156 / 6.857 for forest apply. SGD scoring itself is serial.

### YearPredictionMSD shape: keep the current Ridge blocks

Use 90 continuous features and four 4,096-row shards. Hold shard means
fixed outside the timer and vary just the centered block size (45, 91 or
182 rows). Compare every Gram entry to the 128 KiB case within `1e-9`
absolute error; different block boundaries regroup sums. At 182 rows, also
compare fresh versus reused storage with exact equality. Reusing a block
per shard saved 88 requests and 11,531,520 cumulative bytes. Each active
shard needs at most 131,040 bytes for that block, plus its 90 × 90 Gram
and matrix multiplication workspace. Smaller blocks made more calls with
no consistent speedup. The separate `Ridge::fit` measurement includes the
offset-safe means, target products, ordered merge and solve at alpha 1.

### Covertype shape: validate once and write into the score matrix

Use ten continuous features and two one-hot groups of width 4 and 40.
Fit seven one-vs-rest log-loss models for one unshuffled epoch, averaging
from sample one with constant rate 0.01. Check the class count, epoch,
sample clock and `FixedEpochs` diagnostic. Reconstruct the former per-class
`LinearModel::predict` loop from the fitted weights and intercepts. In the
second control only the first call checks the input; subsequent columns
still allocate a vector. Both controls must match `decision_function`
exactly on every margin.

Checking once accounted for the time saving. Direct matrix-vector products
into output columns removed seven 128 KiB temporaries (one live at a time)
but were up to 3.4% slower than the check-once control. The dense
path retains the matrix-vector reduction and adds each intercept afterward.
Its only allocation here was the required 16,384 × 7 output.

### Tree traversal: keep query-major order

Train 16 classification trees (depth limit 12) on the first 4,096 cover
rows. Within fixed 256-query Rayon chunks, visit each tree for 1, 32 or
256 consecutive queries to test node locality against input and output
locality. All variants use the same depth-first nodes, float32 feature
rounding and output positions. They allocate only the leaf ID matrix.
Check every ID against `Forest::apply`, which also includes input validation.
In A the two-worker quartile ranges overlapped (10.458–11.499, 10.149–11.277
and 10.060–11.085 ms); in B both tiles were slower than query-major order.

See the [paired large-data runs](scaling.md) for Covertype prediction
time, YearPredictionMSD fit time and held-out checks on both real splits.
