# Why update two support vectors at a time?

For the kernel SVM, write `a` and `b` for two **signed** coefficients.
An unregularized bias requires their total to stay fixed. Moving to
`a + t, b - t` preserves that total. Clip the nonnegative step to the
smaller of the room above `a` and the mass available below `b`. In
[`Kernels.smo_feasible`](../proofs/Kernels.lean), both box constraints
then hold after the update.

Twice the change in the minimized dual objective is
`(Kaa + Kbb - 2 Kab) t² - 2 gap t`, where `gap` is the difference
of the two negative gradient components. With positive curvature the
unconstrained minimum is `gap / curvature`. With zero curvature and a
positive gap, move to the bound. `Kernels.smo_change` proves the
expansion; [duplicate observations](../tests/svm_kernel.rs) exercise
the zero-curvature case in Rust. Neither identity proves convergence.

```rust
use sklearn_rust::{array, svm::SVC};
let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
let y = array![2, 7, 7, 2];
let mut svc = SVC::new(10.);
svc.options.cache_bytes = 32; // one row of four f64 entries
let fit = svc.fit(&x, &y)?;
assert!(fit.models[0].status.converged);
assert_eq!(fit.predict(&x)?, y);
# Ok::<(), sklearn_rust::Error>(())
```

Try `max_iter = 1` and inspect `status.violation` instead of assuming
the returned fit is stationary. `SVC` and `NuSVC` use pairwise models;
`SVR`, `NuSVR` and `OneClassSVM` use related dual constraints. Kernel
rows are cached within `cache_bytes` (default 8 MiB); too small a budget
streams values. This excludes model storage and linear-sized solver state.
Precomputed kernels require the caller to supply the Gram matrix.
`LinearSVC` and `LinearSVR` instead optimize one coordinate at a time and
regularize the synthetic intercept feature. All seven accept dense and
CSR input. Kernel probability calibration and the full libsvm/liblinear
option sets are outside this implementation.

```sh
cargo test --locked --test svm_linear --test svm_kernel --test svm_one_class --test svm_nu
cargo xtask reference svm_reference
```
