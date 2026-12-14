# Exact image-neighbor profiling

This experiment addresses #21 and complements #36. It compares the existing
scalar search, the existing eight-query SIMD-friendly panel forced at image
widths, and an experimental cache-tiled panel. The experiment changes no public
API or automatic search dispatch. In particular, the production width gate is
left to #36 rather than duplicated here.

The tiled candidate processes 32 training rows at a time and 64 features at a
time. Each squared-distance accumulator still consumes features left-to-right.
It uses the same `(distance, original row ID)` order, bounded `2k` candidate
buffer, rounded-cutoff handling, and scalar recovery for underflow/overflow as
the existing panel. It remains test-only so an experiment cannot silently change
the library's path selection. A slower tiled implementation is a useful negative
result, not a reason to add an unconditional production optimization.

## Reproduce

Use a release build on an otherwise idle Linux host. Install the reference
packages in an isolated Python 3.12 environment, using the repository's existing
`benchmarks/requirements.txt` pins. Prepare the inputs explicitly:

```sh
python -m pip install -r benchmarks/requirements.txt
python benchmarks/knn_profile.py target/knn-profile --mnist
cargo test --release --locked --lib --no-run
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
for dataset in digits mnist; do
  for mode in scalar panel tiled; do
    KNN_PROFILE_INPUT="target/knn-profile/$dataset.bin" \
    KNN_PROFILE_MODE="$mode" KNN_PROFILE_REPEATS=5 \
      cargo test --release --locked --lib neighbors::search::profile::real_images \
      -- --exact --ignored --nocapture --test-threads=1
  done
done
```

Each command runs one experiment in a fresh test process. The scanner is called
sequentially, so this is one worker regardless of Rayon's pool size. The panel
and tiled candidates include a scalar tail. Every mode first verifies its exact
neighbor IDs, distances and predicted labels against the scalar path, then
checks the output again after every timed call. Timings include scanning,
candidate selection, final sorting, uniform voting and retaining the `q × k`
neighbors for verification. They exclude dataset preparation, fit, the reference
search and the correctness comparisons themselves. One untimed warm-up precedes
the five samples. Samples and their median are printed, without timing thresholds.

Digits uses the original first 1,437 rows for training and final 360 for queries;
pixels remain in their original 0–16 units. MNIST uses all 60,000 training images
and the first 257 official held-out images, with pixels divided by 255. MNIST
archives are verified against the byte counts and SHA-256 pins already in
`benchmarks/src/cache.rs`. Input hashes and package versions are printed. The
preparation script also writes independent scikit-learn brute-force predictions.
The Rust profiler reports actual agreement and held-out correct counts. These
fixed prefixes are profiling subsets, not claims about full-test accuracy or the
full 10,000-query timings reported in #36. No inputs are checked into Git.

## Distance, selection and voting

The profiler separately measures scalar Euclidean distance generation and
top-k selection plus final sorting, retaining only one query's `n` distances.
It replays uniform voting 128 times per query to reduce clock overhead, reporting
the per-call average. Stage isolation is diagnostic: the scalar distance pass
has no panel bound and selection reads saved distances, so these times must not
be added up or presented as a breakdown of the optimized panel's wall time.
This separation answers which operation merits further profiling without adding
timers to the library's inner loop.

## Memory and correctness

Linux `VmRSS` is sampled immediately before and after the ordinary copying fit;
the nonnegative difference is printed as `fit_rss_delta_kib`. `process_peak_kib`
is `VmHWM` after verification and timed inference, before stage isolation. It
includes input loading, the original and fitted training matrices, reference
results and allocator overhead. It is a process high-water mark, **not** extra
inference RSS. It is not reset between phases. Other platforms print zero for
these Linux-only fields.

Scanner scratch is bounded: the panel's feature columns cost `64 × features`
bytes per worker; candidate buffers retain at most `2k` pairs per lane. The tiled
candidate adds 32 × 8 × 8 = 2,048 bytes of squared accumulators. Verification
retains `O(queries × k)` output and stage isolation retains `O(training rows)`
distances. There is no training-by-query distance matrix. At 784 features the
query panel is 49 KiB; copying 60,000 × 784 f64 training values costs 358.89 MiB
independently of the scan algorithm.

Ordinary offline tests compare the tiled candidate with an independent full sort
at feature and tile boundaries, with duplicates, equal-distance ties,
self-exclusion, tiny and huge recoverable norms, and an unrepresentable distance
after top-k fills. Public API regression tests cover packed and column-major
training/query matrices and query counts immediately below, at and above eight.
None of these tests downloads data or has a performance threshold.

## Results

Results and validation evidence will be recorded after the controlled run.
