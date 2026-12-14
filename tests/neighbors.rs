use sklearn_rust::{neighbors::*, *};

#[test]
fn nearest_mean_keeps_sparse_ids_and_resolves_ties() -> Result<()> {
    let m = NearestCentroid::fit(&array![[7.], [0.], [9.], [4.]], &array![90, 2, 90, 2])?;
    assert_eq!(m.classes(), &[2, 90]);
    assert_eq!(m.centroids(), &array![[2.], [8.]]);
    assert_eq!(m.predict(&array![[5.], [5.01]])?, array![2, 90]);
    assert!(NearestCentroid::fit(&array![[0.]], &array![0]).is_err());
    Ok(())
}

#[test]
fn exact_matches_override_distant_rows_and_ties_use_original_ids() -> Result<()> {
    let x = array![[1.], [1.], [2.], [3.]];
    let q = array![[1.]];
    let model = KNeighborsClassifier::new()
        .with_n_neighbors(4)
        .with_weights(Weights::Distance)
        .fit(&x, &array![90, 7, 90, 4])?;
    assert_eq!(model.classes(), &[4, 7, 90]);
    assert_eq!(model.predict_proba(&q)?, array![[0., 0.5, 0.5]]);
    assert_eq!(model.predict(&q)?, array![7]);
    let y = array![1., 3., 50., 100.];
    let fit = KNeighborsRegressor::new()
        .with_n_neighbors(4)
        .with_weights(Weights::Distance)
        .fit(&x, &y)?;
    assert_eq!(fit.predict(&q)?, array![2.]);
    assert!(KNeighborsRegressor::new().fit(&x, &y).is_err());
    assert!(fit.predict(&array![[1., 2.]]).is_err());
    Ok(())
}

#[test]
fn top_k_matches_full_sort_across_many_cutoffs() -> Result<()> {
    let train = Matrix::from_shape_fn((1001, 1), |(i, _)| ((1000 - i) % 317) as f64);
    for k in [1, 3, 20, 501, 1001] {
        let index = KNeighborsTransformer(k).fit(&train)?;
        let queries = array![[3.5], [90.], [0.], [400.]];
        for (row, edges) in queries.rows().into_iter().zip(index.transform(&queries)?) {
            let mut all: Vec<_> = train
                .iter()
                .enumerate()
                .map(|(i, x)| (i, (row[0] - x).abs()))
                .collect();
            all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            assert_eq!(edges, &all[..k]);
        }
    }
    Ok(())
}

#[test]
fn wide_query_panels_match_individual_searches_including_ties_and_extreme_norms() -> Result<()> {
    let mut x = Matrix::from_shape_fn((83, 19), |(i, j)| ((i % 17) * (j + 3) % 13) as f64);
    for (i, value) in [1e-200, 2e-200, 1e200, -1e200].into_iter().enumerate() {
        x.row_mut(i).fill(value);
    }
    let index = NearestNeighbors::new().fit(&x)?;
    let queries = x.t().as_standard_layout().into_owned().reversed_axes();
    assert!(queries.as_slice().is_none());
    for k in [1, 5, 32] {
        let batched = index.kneighbors(Some(&queries), Some(k))?;
        let without_self = index.kneighbors(None, Some(k))?;
        for (i, row) in queries.rows().into_iter().enumerate() {
            let q = row.to_owned().insert_axis(Axis(0));
            let mut expected = index.kneighbors(Some(&q), Some(k + 1))?.remove(0);
            assert_eq!(batched[i], expected[..k]);
            expected.retain(|&(id, _)| id != i);
            assert_eq!(without_self[i], expected[..k]);
        }
    }
    // An unrepresentable distance must still be reported after the top-k fills.
    x.row_mut(82).fill(f64::MAX);
    assert!(
        NearestNeighbors::new()
            .fit(&x)?
            .kneighbors(Some(&queries), Some(1))
            .is_err()
    );
    Ok(())
}

#[test]
fn image_panels_keep_scalar_rounding_and_check_the_last_partial_panel() -> Result<()> {
    let pixels = 28 * 28;
    let mut x = Matrix::from_shape_fn((33, pixels), |(i, j)| {
        ((i * 31 + j * 7) % 256) as f64 / 255.
    });
    // The first two squared distances from zero differ by one ulp, but
    // their square roots tie. The earlier row must win even at k = 1.
    for i in 0..2 {
        x.row_mut(i).fill(0.);
        x[[i, 0]] = 1.;
    }
    x[[0, pixels - 1]] = 2_f64.powi(-26);
    let mut q = Matrix::from_shape_fn((pixels, 15), |(j, i)| x[[i + 2, j]]).reversed_axes();
    q.row_mut(14).fill(0.);
    let index = NearestNeighbors::new().fit(&x)?;
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    let scalar = NearestNeighbors::new().fit_owned(strided)?;
    for k in [1, 5] {
        let graph = index.kneighbors(Some(&q), Some(k))?;
        assert_eq!(graph, scalar.kneighbors(Some(&q), Some(k))?);
        assert_eq!(graph[14][0], (0, 1.));
    }
    q.row_mut(14).fill(f64::MAX);
    assert!(index.kneighbors(Some(&q), Some(1)).is_err());
    Ok(())
}

#[test]
fn wide_votes_match_single_queries_for_small_and_large_class_sets() -> Result<()> {
    let x = Matrix::from_shape_fn((113, 23), |(i, j)| ((i * (j + 11)) as f64).cos());
    let mut q = Matrix::from_shape_fn((19, 23), |(i, j)| ((i * j) as f64).sin());
    q.row_mut(8).assign(&x.row(40));
    for count in [3, 47] {
        let y = Labels::from_shape_fn(x.nrows(), |i| 100 + (i % count) * 7);
        for weights in [Weights::Uniform, Weights::Distance] {
            let fit = KNeighborsClassifier::new()
                .with_weights(weights)
                .fit(&x, &y)?;
            let probs = fit.predict_proba(&q)?;
            let labels = fit.predict(&q)?;
            for (i, row) in q.rows().into_iter().enumerate() {
                let one = row.to_owned().insert_axis(Axis(0));
                assert_eq!(probs.row(i), fit.predict_proba(&one)?.row(0));
                assert!((probs.row(i).sum() - 1.).abs() < 1e-12);
                let best = probs.row(i).iter().copied().fold(0., f64::max);
                let winner = probs.row(i).iter().position(|&v| v == best).unwrap();
                assert_eq!(labels[i], fit.classes()[winner]);
            }
        }
    }
    Ok(())
}

#[test]
fn image_search_matches_full_sort_across_layouts_and_panel_tails() -> Result<()> {
    for width in [13, 64, 513, 784] {
        let train = Matrix::from_shape_fn((41, width), |(i, j)| ((i % 17) * (j + 3) % 13) as f64);
        for train_layout in 0..3 {
            let x = match train_layout {
                0 => train.clone(),
                1 => train.t().as_standard_layout().into_owned().reversed_axes(),
                _ => train
                    .slice(ndarray::s![..;-1, ..])
                    .as_standard_layout()
                    .into_owned()
                    .slice_move(ndarray::s![..;-1, ..]),
            };
            if train_layout == 2 {
                assert!(
                    x.strides()[0] < 0,
                    "training layout 2 must have a negative row stride"
                );
            }
            let index = NearestNeighbors::new().fit_owned(x)?;
            for count in [7, 8, 9, 17] {
                let packed = Matrix::from_shape_fn((count, width), |(i, j)| {
                    ((i % 11) * (j + 5) % 13) as f64
                });
                for query_layout in 0..3 {
                    let queries = match query_layout {
                        0 => packed.clone(),
                        1 => packed.t().as_standard_layout().into_owned().reversed_axes(),
                        _ => packed
                            .slice(ndarray::s![..;-1, ..])
                            .as_standard_layout()
                            .into_owned()
                            .slice_move(ndarray::s![..;-1, ..]),
                    };
                    if query_layout == 2 {
                        assert!(
                            queries.strides()[0] < 0,
                            "query layout 2 must have a negative row stride"
                        );
                    }
                    for k in [1, 5, 40] {
                        let found = index.kneighbors(Some(&queries), Some(k))?;
                        for (query, actual) in queries.rows().into_iter().zip(found) {
                            let mut all: Vec<_> = train
                                .rows()
                                .into_iter()
                                .enumerate()
                                .map(|(id, row)| {
                                    let squared = query
                                        .iter()
                                        .zip(row)
                                        .fold(0., |sum, (&a, &b)| sum + (a - b) * (a - b));
                                    (id, squared.sqrt())
                                })
                                .collect();
                            all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                            assert_eq!(actual, all[..k]);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn extreme_but_representable_distances_are_not_exact_matches() -> Result<()> {
    for scale in [1e-200, 1e200] {
        let fit = KNeighborsRegressor::new()
            .with_n_neighbors(2)
            .with_weights(Weights::Distance)
            .fit(&array![[scale], [2. * scale]], &array![0., 3.])?;
        assert!((fit.predict(&array![[0.]])?[0] - 1.).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn ties_radius_boundary_and_distant_log_density() -> Result<()> {
    let x = array![[1.], [-1.], [3.]];
    let q = array![[0.]];
    assert_eq!(
        KNeighborsTransformer(1).fit(&x)?.transform(&q)?[0],
        vec![(0, 1.)]
    );
    assert_eq!(
        RadiusNeighborsTransformer(1.).fit(&x)?.transform(&q)?[0].len(),
        2
    );
    let kde = KernelDensity::fit(&q, 1.)?;
    let log = kde.score_samples(&array![[0.], [100.]])?;
    assert!((log[0] + 0.9189385332046727).abs() < 1e-12);
    assert!((log[0] - log[1] - 5000.).abs() < 1e-10);
    Ok(())
}

#[test]
fn nca_separates_neighboring_classes() -> Result<()> {
    let x = array![[-0.3], [-0.2], [0.2], [0.3]];
    let projection = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 40,
    }
    .fit(&x, &array![0, 0, 1, 1])?;
    assert!(projection.transform(&x)?[[3, 0]] > 0.3);
    Ok(())
}

#[test]
fn kd_tree_matches_full_order_with_self_exclusion_duplicates_and_ties() -> Result<()> {
    let x = Matrix::from_shape_fn((305, 3), |(i, j)| ((i % 150) * (j * 11 + 7) % 37) as f64);
    let index = NearestNeighbors::new()
        .with_n_neighbors(7)
        .with_radius(5.)
        .fit(&x)?;
    let nearest = index.kneighbors(None, None)?;
    let within = index.radius_neighbors(None, None)?;
    for i in 0..x.nrows() {
        let mut all: Vec<_> = (0..x.nrows())
            .filter(|&j| i != j)
            .map(|j| {
                let d = (&x.row(i) - &x.row(j)).mapv(|v| v * v).sum().sqrt();
                (j, d)
            })
            .collect();
        all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        assert_eq!(nearest[i], all[..7]);
        all.retain(|v| v.1 <= 5.);
        assert_eq!(within[i], all);
    }
    assert!(index.kneighbors(None, Some(x.nrows())).is_err());
    let duplicates = index.radius_neighbors(Some(&x), Some(0.))?;
    assert_eq!(
        duplicates[0].len(),
        x.rows().into_iter().filter(|r| *r == x.row(0)).count()
    );
    Ok(())
}

#[test]
fn local_density_compares_training_rows_and_novel_observations() -> Result<()> {
    let x = array![[0.], [0.1], [0.2], [0.4], [6.]];
    let cfg = LocalOutlierFactor::new().with_n_neighbors(2);
    let m = cfg.fit(&x)?;
    assert_eq!(m.training_labels(), array![1, 1, 1, 1, -1]);
    assert!((m.negative_outlier_factor[4] + 30.4).abs() < 1e-6);
    let q = array![[0.15], [4.]];
    assert_eq!(m.predict(&q)?, array![1, -1]);
    assert!((m.score_samples(&q)?[0] + 0.875).abs() < 1e-8);
    let duplicates = cfg.fit(&Matrix::zeros((200, 2)))?;
    assert_eq!(
        duplicates.negative_outlier_factor,
        Vector::from_elem(200, -1.)
    );
    assert!(cfg.with_contamination(0.6).fit(&x).is_err());
    Ok(())
}

#[test]
fn radius_models_handle_empty_balls_boundaries_and_exact_matches() -> Result<()> {
    let x = array![[0.], [0.], [1.], [2.]];
    let y = array![7, 9, 7, 9];
    let q = array![[0.], [1.], [20.]];
    let cfg = RadiusNeighborsClassifier::new().with_weights(Weights::Distance);
    assert!(cfg.fit(&x, &y)?.predict(&q).is_err());
    let model = cfg.with_outlier_label(Some(15)).fit(&x, &y)?;
    assert_eq!(model.predict(&q)?, array![7, 7, 15]);
    assert_eq!(
        model.predict_proba(&q)?,
        array![[0.5, 0.5], [1., 0.], [0., 0.]]
    );
    assert_eq!(model.radius_neighbors(&q)?[1].len(), 4);
    let reg = RadiusNeighborsRegressor::new()
        .with_radius(0.)
        .fit(&x, &array![0., 2., 7., 9.])?;
    let pred = reg.predict(&q)?;
    assert_eq!([pred[0], pred[1]], [1., 7.]);
    assert!(pred[2].is_nan());
    assert!(cfg.with_radius(-1.).fit(&x, &y).is_err());
    Ok(())
}
