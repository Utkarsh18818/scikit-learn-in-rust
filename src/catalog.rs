//! Typed integrations with the FerroLearn Rust crates. Enable `full` with system OpenBLAS.
pub use ferrolearn_core::{Fit, FitTransform, PartialFit, Predict, Transform};
#[doc(inline)]
pub use ferrolearn_datasets as datasets;
#[doc(inline)]
pub use ferrolearn_sparse as sparse;
