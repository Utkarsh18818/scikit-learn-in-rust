use sklearn_rust::{
    Array2, Vector, array,
    model_selection::{Direction, GridSearchCV, time_series_split},
};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![0., 1., 2., 3., 4., 5.];
    let folds = time_series_split(&[0., 1., 2., 3., 4., 5.], 2, 0)?;
    let result = GridSearchCV::new(vec![0., 1.], Direction::Minimize, folds).fit(
        &x,
        &y,
        |offset: &f64, _: &Array2<f64>, y: &Vector| Ok(y.sum() / y.len() as f64 + offset),
        |mean: &f64, x: &Array2<f64>| Ok(Vector::from_elem(x.nrows(), *mean)),
        |y: &Vector, pred: &Vector| {
            Ok(y.iter()
                .zip(pred)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / y.len() as f64)
        },
    )?;
    println!(
        "best candidate: {}, refitted constant: {}",
        result.best_index, result.best_estimator
    );
    Ok(())
}
