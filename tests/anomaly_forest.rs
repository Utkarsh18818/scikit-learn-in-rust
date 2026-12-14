use sklearn_rust::{
    Matrix, Result, array,
    ensemble::{IsolationForest, RandomTreesEmbedding},
};

#[test]
fn known_paths_and_degenerate_samples() -> Result<()> {
    // Two duplicate pairs always split at the root, leaving two observations
    // per leaf. Their path length is 1 + c(2) = 2 independently of the seed.
    let x = array![[0.], [0.], [1.], [1.]];
    let model = IsolationForest::new().with_n_estimators(7).fit(&x)?;
    let c4 = 2. * (3_f64.ln() + statrs::consts::EULER_MASCHERONI) - 1.5;
    let expected = -2_f64.powf(-2. / c4);
    for score in model.score_samples(&x)? {
        assert!((score - expected).abs() < 1e-14);
    }
    let one = IsolationForest::new().fit(&array![[4.]])?;
    assert_eq!(one.score_samples(&array![[4.], [9.]])?, array![-0.5, -0.5]);
    assert_eq!(one.predict(&array![[4.]])?, array![1]);
    Ok(())
}

#[test]
fn ranking_seeded_subsampling_and_thresholds() -> Result<()> {
    let x = Matrix::from_shape_fn((101, 2), |(i, j)| {
        if i == 100 {
            20.
        } else {
            ((i * (j + 3) % 29) as f64 - 14.) / 20.
        }
    });
    let config = IsolationForest::new()
        .with_n_estimators(80)
        .with_max_samples(Some(32))
        .with_random_state(9);
    let fit = config.fit(&x)?;
    let scores = fit.score_samples(&x)?;
    assert!(
        scores[100]
            < scores
                .iter()
                .take(100)
                .copied()
                .fold(f64::INFINITY, f64::min)
    );
    assert_eq!(scores, config.fit(&x)?.score_samples(&x)?);
    assert_ne!(
        scores,
        config.with_random_state(10).fit(&x)?.score_samples(&x)?
    );
    assert_eq!(fit.max_samples, 32);
    assert_eq!(fit.offset, -0.5);
    let fitted = config.with_contamination(Some(0.1)).fit(&x)?;
    let values = fitted.score_samples(&x)?;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(fitted.offset, sorted[10]);
    let labels = fitted.predict(&x)?;
    for (score, label) in values.iter().zip(labels.iter()) {
        assert_eq!(*label, if *score < fitted.offset { -1 } else { 1 });
    }
    let interpolated = config.with_contamination(Some(0.105)).fit(&x)?;
    assert!((interpolated.offset - (sorted[10] + sorted[11]) / 2.).abs() < 1e-14);
    assert!(config.with_max_samples(Some(102)).fit(&x).is_err());
    assert!(config.with_contamination(Some(f64::NAN)).fit(&x).is_err());
    assert!(fit.score_samples(&array![[1.]]).is_err());
    Ok(())
}

#[test]
fn sparse_leaf_encoding_is_stable_for_new_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.], [1., 1.]];
    let config = RandomTreesEmbedding::new()
        .with_n_estimators(8)
        .with_max_depth(3)
        .with_random_state(42);
    let model = config.fit(&x)?;
    let leaves = model.apply(&x)?;
    let encoded = model.transform(&x)?;
    assert_eq!(leaves.dim(), (5, 8));
    assert_eq!(encoded.shape(), (5, model.n_features_out()));
    assert_eq!(encoded.nnz(), 40);
    assert_eq!(
        encoded.to_dense(),
        config.fit(&x)?.transform(&x)?.to_dense()
    );
    for i in 0..5 {
        let cols: Vec<_> = encoded.row(i).collect();
        assert_eq!(cols.len(), 8);
        assert!(cols.iter().all(|&(_, v)| v == 1.));
        for j in 0..5 {
            let matches = (0..8).filter(|&t| leaves[[i, t]] == leaves[[j, t]]).count();
            let dot: f64 = encoded
                .to_dense()
                .row(i)
                .iter()
                .zip(encoded.to_dense().row(j))
                .map(|(a, b)| a * b)
                .sum();
            assert_eq!(dot, matches as f64);
        }
    }
    assert_eq!(
        model
            .transform(&array![[1., 1.]])?
            .row(0)
            .collect::<Vec<_>>(),
        encoded.row(3).collect::<Vec<_>>()
    );
    let constant = RandomTreesEmbedding::new()
        .with_n_estimators(3)
        .with_max_depth(0)
        .fit(&x)?;
    assert_eq!(constant.transform(&x)?.shape(), (5, 3));
    assert!(
        RandomTreesEmbedding::new()
            .with_n_estimators(0)
            .fit(&x)
            .is_err()
    );
    Ok(())
}
