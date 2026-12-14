//! Run with `cargo run --locked --features serde --example native_workflow -- state.json`.
#[cfg(feature = "serde")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::workflow::{Dataset, FeatureDataset, Schema, Workflow};
    let path = std::env::args()
        .nth(1)
        .ok_or("provide a state output path")?;
    let schema = Schema {
        numerical: vec!["age".into()],
        categorical: vec!["sector".into()],
        target: "target".into(),
    };
    let train = Dataset::from_tsv(
        schema.clone(),
        &std::fs::read_to_string("tests/fixtures/workflow_train.tsv")?,
    )?;
    let test = Dataset::from_tsv(
        schema.clone(),
        &std::fs::read_to_string("tests/fixtures/workflow_test.tsv")?,
    )?;
    let features = FeatureDataset::from_tsv(
        schema,
        &std::fs::read_to_string("tests/fixtures/workflow_predict.tsv")?,
    )?;
    let model = Workflow::fit(&train, 0.1)?;
    let original = model.predict(&test)?;
    std::fs::write(&path, serde_json::to_vec(&model)?)?;
    let loaded: Workflow = serde_json::from_slice(&std::fs::read(&path)?)?;
    assert_eq!(original, loaded.predict_features(&features)?);
    println!("predictions: {original:?}; R²: {}", loaded.score(&test)?);
    Ok(())
}

#[cfg(not(feature = "serde"))]
fn main() {
    eprintln!("Enable the serde feature to run this example.");
}
