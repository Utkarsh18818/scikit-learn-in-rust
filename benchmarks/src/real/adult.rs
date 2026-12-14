use super::Split;
use anyhow::{Error, Result, bail, ensure};
use sklearn_rust::{
    Array2, Matrix, Vector,
    compose::{Column, ColumnTransformer, MixedData, Output, Transformed},
    preprocessing::DropCategory,
};
use std::io::Read;

struct Table {
    features: MixedData<String>,
    labels: Vector,
}

fn read(input: impl Read) -> Result<Table> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .comment(Some(b'|'))
        .trim(csv::Trim::All)
        .from_reader(input);
    let mut numbers = Vec::new();
    let mut categories = Vec::new();
    let mut labels = Vec::new();
    let mut row = csv::StringRecord::new();
    while reader.read_record(&mut row)? {
        ensure!(row.len() == 15, "expected 15 Adult fields");
        for j in [0, 2, 4, 10, 11, 12] {
            let value: f64 = row[j].parse()?;
            ensure!(value.is_finite(), "non-finite Adult feature");
            numbers.push(value);
        }
        for j in [1, 3, 5, 6, 7, 8, 9, 13] {
            ensure!(!row[j].is_empty(), "empty Adult category");
            // '?' is an explicit missing level, learned only if present in training.
            categories.push(row[j].to_owned());
        }
        labels.push(match row[14].strip_suffix('.').unwrap_or(&row[14]) {
            "<=50K" => 0.,
            ">50K" => 1.,
            _ => bail!("unknown Adult income label"),
        });
    }
    Ok(Table {
        features: MixedData {
            numerical: Matrix::from_shape_vec((labels.len(), 6), numbers)?,
            categorical: Array2::from_shape_vec((labels.len(), 8), categories)?,
        },
        labels: Vector::from_vec(labels),
    })
}

pub(super) fn load(train: impl Read, test: impl Read) -> Result<Split> {
    let train = read(train)?;
    let columns = ColumnTransformer::new(
        vec![
            Column::Numerical {
                columns: (0..6).collect(),
                impute: None,
                scale: true,
            },
            Column::Categorical {
                columns: (0..8).collect(),
                drop: DropCategory::None,
                ignore_unknown: true,
            },
        ],
        Output::Dense,
    )
    .fit(&train.features)
    .map_err(Error::msg)?;
    let transform = |table: Table| -> Result<(Matrix, Vector)> {
        let Transformed::Dense(x) = columns.transform(&table.features).map_err(Error::msg)? else {
            bail!("expected dense Adult features")
        };
        Ok((x, table.labels))
    };
    let (x, y) = transform(train)?;
    let (test, truth) = transform(read(test)?)?;
    Ok(Split { x, y, test, truth })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_levels_and_extremes_do_not_leak_into_training() -> Result<()> {
        let train = "20, ?, 1, HS, 9, Single, Tech, A, B, C, 0, 0, 40, US, <=50K\n\
                     40, Private, 1, HS, 9, Single, Tech, A, B, C, 0, 0, 40, US, >50K\n";
        let test =
            "|1x3 Cross validator\n90, New, 1, HS, 9, Single, Tech, A, B, C, 0, 0, 40, US, >50K.\n";
        let a = load(train.as_bytes(), test.as_bytes())?;
        assert_eq!(a.x.dim(), (2, 15));
        assert_eq!(a.x.column(0).to_vec(), [-1., 1.]);
        assert_eq!(a.x[[0, 6]], 1.); // the missing level
        assert_eq!(a.test[[0, 0]], 6.);
        assert_eq!((a.test[[0, 6]], a.test[[0, 7]]), (0., 0.));
        assert_eq!(a.truth.to_vec(), [1.]);
        let b = load(
            train.as_bytes(),
            test.replace("90, New", "10, ?").as_bytes(),
        )?;
        assert_eq!(a.x, b.x);
        assert_eq!(a.y, b.y);
        assert_eq!(b.test[[0, 6]], 1.);

        let fit_a = sklearn_rust::linear_model::Ridge::new(1.)
            .fit(&a.x, &a.y)
            .map_err(Error::msg)?;
        let fit_b = sklearn_rust::linear_model::Ridge::new(1.)
            .fit(&b.x, &b.y)
            .map_err(Error::msg)?;
        assert_eq!(fit_a.coef, fit_b.coef);
        assert_eq!(fit_a.intercept, fit_b.intercept);
        let predictions_a = fit_a.predict(&a.test).map_err(Error::msg)?;
        let predictions_b = fit_b.predict(&a.test).map_err(Error::msg)?;
        let perturbed_a = fit_a.predict(&b.test).map_err(Error::msg)?;
        let perturbed_b = fit_b.predict(&b.test).map_err(Error::msg)?;
        assert!(
            (&predictions_a - &predictions_b).mapv(f64::abs).sum() < 1e-12,
            "changing only the parsed test partition changed predictions on the original test"
        );
        assert!(
            (&perturbed_a - &perturbed_b).mapv(f64::abs).sum() < 1e-12,
            "changing only the parsed test partition changed predictions on the perturbed test"
        );
        Ok(())
    }
}
