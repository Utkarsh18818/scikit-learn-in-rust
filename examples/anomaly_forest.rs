//! Score a local numeric CSV (header required), with no network access.
//! Run: cargo run --locked --example anomaly_forest -- path/to/data.csv
//! Each row must contain the same number of finite numeric features, with no
//! labels or missing values. Inspect the lowest scores; they are not proof of
//! fraud or other ground truth. This fits the entire supplied file in memory.
use sklearn_rust::{Matrix, ensemble::IsolationForest};
use std::{env, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args()
        .nth(1)
        .ok_or("provide a path to a numeric CSV")?;
    let text = fs::read_to_string(path)?;
    let mut rows = text.lines();
    let width = rows.next().ok_or("missing header")?.split(',').count();
    let mut values = Vec::new();
    let mut count = 0;
    for row in rows {
        let fields = row
            .split(',')
            .map(|s| s.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()?;
        if fields.len() != width {
            return Err("inconsistent CSV width".into());
        }
        values.extend(fields);
        count += 1;
    }
    let x = Matrix::from_shape_vec((count, width), values)?;
    let model = IsolationForest::new().with_random_state(42).fit(&x)?;
    let scores = model.score_samples(&x)?;
    let mut order: Vec<_> = (0..count).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    for i in order.into_iter().take(10) {
        println!("CSV line {}: score {:.6}", i + 2, scores[i]);
    }
    Ok(())
}
