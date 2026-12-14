//! A tiny Adult-like train/test split; no data download is needed.
use sklearn_rust::{
    Array2, Result, array,
    compose::{Column, ColumnTransformer, MixedData, Output},
    impute::Strategy,
    linear_model::LogisticRegression,
    pipeline::Pipeline,
    preprocessing::DropCategory,
};

fn main() -> Result<()> {
    let train = MixedData {
        numerical: array![[20.], [30.], [40.], [f64::NAN]],
        categorical: array![["private"], ["public"], ["private"], ["public"]],
    };
    let test = MixedData {
        numerical: array![[50.]],
        categorical: Array2::from_shape_vec((1, 1), vec!["unseen"]).unwrap(),
    };
    let preprocessing = ColumnTransformer::new(
        vec![
            Column::Numerical {
                columns: vec![0],
                impute: Some(Strategy::Median),
                scale: true,
            },
            Column::Categorical {
                columns: vec![0],
                drop: DropCategory::None,
                ignore_unknown: true,
            },
        ],
        Output::Sparse,
    );
    let model = Pipeline::new(preprocessing, LogisticRegression::default())
        .fit(&train, &array![0, 0, 1, 1])?;
    println!("prediction: {:?}", model.predict(&test)?);
    Ok(())
}
