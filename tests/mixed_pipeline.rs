use sklearn_rust::{
    Array2, array,
    compose::{Column, ColumnTransformer, MixedData, Output, Transformed},
    impute::Strategy,
    linear_model::{LogisticRegression, Ridge},
    pipeline::Pipeline,
    preprocessing::DropCategory,
};

fn data() -> MixedData<&'static str> {
    MixedData {
        numerical: array![[1., 10.], [3., 20.], [f64::NAN, 30.]],
        categorical: array![["b", "x"], ["a", "y"], ["b", "x"]],
    }
}

fn columns(output: Output) -> ColumnTransformer {
    ColumnTransformer::new(
        vec![
            Column::Categorical {
                columns: vec![1, 0],
                drop: DropCategory::None,
                ignore_unknown: true,
            },
            Column::Numerical {
                columns: vec![1, 0],
                impute: Some(Strategy::Mean),
                scale: true,
            },
        ],
        output,
    )
}

#[test]
fn mixed_reference_and_isolation() {
    // sklearn: ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"),
    // [1, 0]), ("num", Pipeline([("impute", SimpleImputer()),
    // ("scale", StandardScaler())]), [1, 0])]); fitted on these three rows.
    let train = data();
    let test = MixedData {
        numerical: array![[40., 50.]],
        categorical: array![["new", "y"]],
    };
    let reference = array![[0., 1., 0., 0., 3.6742346141747673, 46.54030511288038]];
    let training_reference = array![
        [1., 0., 0., 1., -1.224744871391589, -1.224744871391589],
        [0., 1., 1., 0., 0., 1.224744871391589],
        [1., 0., 0., 1., 1.224744871391589, 0.]
    ];
    for output in [Output::Dense, Output::Sparse] {
        let fitted = columns(output).fit(&train).unwrap();
        let z = fitted.transform(&test).unwrap();
        assert!(matches!(
            (&z, output),
            (Transformed::Dense(_), Output::Dense) | (Transformed::Sparse(_), Output::Sparse)
        ));
        for (actual, expected) in z.to_dense().iter().zip(reference.iter()) {
            assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
        }
        for (actual, expected) in fitted
            .transform(&train)
            .unwrap()
            .to_dense()
            .iter()
            .zip(training_reference.iter())
        {
            assert!((actual - expected).abs() < 1e-10);
        }
        assert_eq!(
            fitted.transform(&train).unwrap().to_dense(),
            columns(output)
                .fit(&train)
                .unwrap()
                .transform(&train)
                .unwrap()
                .to_dense()
        );
    }
}

#[test]
fn models_reuse_fitted_preprocessing_and_sparse_matches_dense() {
    let train = data();
    let y = array![0, 1, 0];
    let test = MixedData {
        numerical: array![[2., 15.]],
        categorical: array![["unknown", "x"]],
    };
    let dense = Pipeline::new(columns(Output::Dense), LogisticRegression::default())
        .fit(&train, &y)
        .unwrap();
    let sparse = Pipeline::new(columns(Output::Sparse), LogisticRegression::default())
        .fit(&train, &y)
        .unwrap();
    assert_eq!(
        dense.predict(&test).unwrap(),
        sparse.predict(&test).unwrap()
    );
    let transformed = sparse.transformer.transform(&test).unwrap();
    assert_eq!(
        sparse.predict(&test).unwrap(),
        sparse.estimator.predict(transformed.features()).unwrap()
    );
    let ridge = Pipeline::new(columns(Output::Sparse), Ridge::new(1.))
        .fit(&train, &array![1., 2., 3.])
        .unwrap();
    assert!(ridge.predict(&test).unwrap()[0].is_finite());
}

#[test]
fn rejects_bad_inputs_and_unknown_categories() {
    let train = data();
    let strict = ColumnTransformer::new(
        vec![Column::Categorical {
            columns: vec![0],
            drop: DropCategory::None,
            ignore_unknown: false,
        }],
        Output::Dense,
    )
    .fit(&train)
    .unwrap();
    let unknown = MixedData {
        numerical: array![[1., 2.]],
        categorical: array![["new", "x"]],
    };
    assert!(strict.transform(&unknown).is_err());
    let wrong_width = MixedData {
        numerical: array![[1.]],
        categorical: array![["a", "x"]],
    };
    assert!(strict.transform(&wrong_width).is_err());
    let misaligned = MixedData {
        numerical: array![[1.], [2.]],
        categorical: array![["a"]],
    };
    assert!(columns(Output::Dense).fit(&misaligned).is_err());
    let invalid = ColumnTransformer::new(
        vec![Column::Numerical {
            columns: vec![2],
            impute: None,
            scale: false,
        }],
        Output::Dense,
    );
    assert!(invalid.fit(&train).is_err());
    let empty: MixedData<&str> = MixedData {
        numerical: Array2::zeros((0, 2)),
        categorical: Array2::from_shape_vec((0, 2), vec![]).unwrap(),
    };
    assert!(columns(Output::Dense).fit(&empty).is_err());
}

#[test]
fn empty_branch_outputs_and_strict_unknowns() {
    let x = MixedData {
        numerical: array![[f64::NAN, 1.], [f64::NAN, 2.]],
        categorical: array![["only"], ["only"]],
    };
    let config = ColumnTransformer::new(
        vec![
            Column::Numerical {
                columns: vec![0],
                impute: Some(Strategy::Mean),
                scale: true,
            },
            Column::Categorical {
                columns: vec![0],
                drop: DropCategory::First,
                ignore_unknown: false,
            },
            Column::Numerical {
                columns: vec![1],
                impute: None,
                scale: false,
            },
        ],
        Output::Sparse,
    );
    let fitted = config.fit(&x).unwrap();
    assert_eq!(fitted.transform(&x).unwrap().to_dense(), array![[1.], [2.]]);
    let unknown = MixedData {
        numerical: array![[0., 3.]],
        categorical: array![["new"]],
    };
    assert!(fitted.transform(&unknown).is_err());
}
