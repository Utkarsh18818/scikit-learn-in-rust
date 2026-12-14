//! Run `cargo run --example histogram_boosting`.
//!
//! Six days at a bike stand. A broken sunshine sensor reports NaN.
//! We want both a rental count and the probability of a busy day.
//!
//! | hours of sun | 1 | 2 | 3 | 4 | NaN | NaN |
//! |--------------|---|---|---|---|-----|-----|
//! | rentals      | 2 | 2 | 8 | 8 |  2  |  2  |
//! | busy         | 0 | 0 | 1 | 1 |  0  |  0  |
//!
//! Two observed bins put the cut at 2.5. The split search tries the
//! missing bin on both sides; here its rentals match the cloudy days.
//! The regression baseline is 4, so the left leaf has gradient sum
//! G = 4*(4-2) = 8 and Hessian sum H = 4. With penalty 2 and learning
//! rate 0.75, its prediction becomes 4 - 0.75*8/(4+2) = 3. On the right
//! it becomes 4 + 0.75*8/(2+2) = 5.5. The classifier updates log odds
//! instead, with per-row gradient p-y and curvature p*(1-p).
use sklearn_rust::{
    Result, array,
    ensemble::{HistGradientBoostingClassifier, HistGradientBoostingRegressor},
};

fn main() -> Result<()> {
    let sun = array![[1.], [2.], [3.], [4.], [f64::NAN], [f64::NAN]];
    let rentals = array![2., 2., 8., 8., 2., 2.];
    let busy = rentals.mapv(|n| usize::from(n >= 6.));
    let reg = HistGradientBoostingRegressor::new()
        .with_max_bins(2)
        .with_min_samples_leaf(2)
        .with_max_iter(1)
        .with_learning_rate(0.75)
        .with_l2_regularization(2.);
    let counts = reg.fit(&sun, &rentals)?;
    let classifier = HistGradientBoostingClassifier {
        options: reg.options,
    };
    let days = classifier.fit(&sun, &busy)?;
    let query = array![[1.5], [3.5], [f64::NAN]];
    println!("Cuts: {:?}", counts.bin_thresholds());
    println!("First tree: {:?}", counts.trees()[0].nodes());
    println!("Mean half squared error: {:?}", counts.train_loss);
    println!("Predicted rentals: {}", counts.predict(&query)?);
    println!("P(busy): {}", days.predict_proba(&query)?.column(1));
    Ok(())
}
