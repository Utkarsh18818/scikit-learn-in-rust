use sklearn_rust::{
    array,
    neural_network::{MLPClassifier, MLPRegressor, MlpOptions},
};

fn main() -> sklearn_rust::Result<()> {
    let x = array![[-2.], [-1.], [0.], [1.], [2.]];
    let options = MlpOptions {
        hidden_layer_sizes: vec![],
        max_iter: 500,
        learning_rate: 0.05,
        tol: None,
        ..Default::default()
    };
    let regressor = MLPRegressor {
        options: options.clone(),
    }
    .fit(&x, &array![-3., -1., 1., 3., 5.])?;
    let classifier = MLPClassifier { options }.fit(&x, &array![0, 0, 1, 1, 1])?;
    println!("regression predictions: {:?}", regressor.predict(&x)?);
    println!("class predictions: {:?}", classifier.predict(&x)?);
    println!("class probabilities: {:?}", classifier.predict_proba(&x)?);
    Ok(())
}
