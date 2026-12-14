//! A small, typed mixed-data regression workflow with a strict TSV schema.
//!
//! Persistence is format-independent through the `serde` feature. Deserialization
//! validates the entire fitted state before it can be used for prediction.
use crate::{
    Array2, Matrix, Result, Vector,
    compose::MixedData,
    impute::{SimpleImputer, Strategy},
    linear_model::{LinearModel, Ridge},
    pipeline::{FitTransform, Pipeline, Transform},
    preprocessing::{OneHotEncoder, StandardScaler},
};

/// Exact input column order, including the numeric target column.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Schema {
    pub numerical: Vec<String>,
    pub categorical: Vec<String>,
    pub target: String,
}

impl Schema {
    fn validate(&self) -> Result<()> {
        let names: Vec<_> = self
            .numerical
            .iter()
            .chain(&self.categorical)
            .chain(std::iter::once(&self.target))
            .collect();
        if self.numerical.is_empty()
            || self.categorical.is_empty()
            || names
                .iter()
                .any(|n| n.is_empty() || n.contains(['\t', '\n', '\r']))
            || names
                .iter()
                .enumerate()
                .any(|(i, n)| names[..i].contains(n))
        {
            return Err("invalid workflow schema");
        }
        Ok(())
    }
}

/// Parsed rows and their schema; targets are required and finite.
pub struct Dataset {
    pub schema: Schema,
    pub features: MixedData<String>,
    pub target: Vector,
}

/// Parsed prediction rows with the same schema as training, but no target column.
pub struct FeatureDataset {
    pub schema: Schema,
    pub features: MixedData<String>,
}

impl Dataset {
    /// Parse unquoted TSV: numerical columns, categorical columns, then target.
    /// Empty numerical fields are missing; empty categories and targets are errors.
    pub fn from_tsv(schema: Schema, input: &str) -> Result<Self> {
        let (features, targets) = parse_tsv(&schema, input, true)?;
        Ok(Self {
            features,
            schema,
            target: Vector::from_vec(targets),
        })
    }
}

impl FeatureDataset {
    /// Parse unquoted TSV with numerical then categorical columns and no target.
    pub fn from_tsv(schema: Schema, input: &str) -> Result<Self> {
        let (features, _) = parse_tsv(&schema, input, false)?;
        Ok(Self { schema, features })
    }
}

fn parse_tsv(schema: &Schema, input: &str, labeled: bool) -> Result<(MixedData<String>, Vec<f64>)> {
    schema.validate()?;
    let mut lines = input.lines();
    let header = lines.next().ok_or("missing header")?;
    let mut expected: Vec<_> = schema
        .numerical
        .iter()
        .chain(&schema.categorical)
        .map(String::as_str)
        .collect();
    let feature_count = expected.len();
    if labeled {
        expected.push(&schema.target);
    }
    if header.split('\t').ne(expected.iter().copied()) {
        return Err("header does not match schema");
    }
    let (mut nums, mut cats, mut targets, mut n) = (Vec::new(), Vec::new(), Vec::new(), 0);
    for line in lines {
        let fields: Vec<_> = line.split('\t').collect();
        if fields.len() != expected.len() {
            return Err("row width mismatch");
        }
        for field in &fields[..schema.numerical.len()] {
            let value = if field.is_empty() {
                f64::NAN
            } else {
                field.parse::<f64>().map_err(|_| "invalid number")?
            };
            if !field.is_empty() && !value.is_finite() {
                return Err("invalid number");
            }
            nums.push(value);
        }
        for field in &fields[schema.numerical.len()..feature_count] {
            if field.is_empty() {
                return Err("missing category");
            }
            cats.push((*field).to_owned());
        }
        if labeled {
            let y = fields[feature_count]
                .parse::<f64>()
                .map_err(|_| "invalid target")?;
            if !y.is_finite() {
                return Err("invalid target");
            }
            targets.push(y);
        }
        n += 1;
    }
    if n == 0 {
        return Err("empty dataset");
    }
    Ok((
        MixedData {
            numerical: Matrix::from_shape_vec((n, schema.numerical.len()), nums)
                .map_err(|_| "invalid shape")?,
            categorical: Array2::from_shape_vec((n, schema.categorical.len()), cats)
                .map_err(|_| "invalid shape")?,
        },
        targets,
    ))
}

/// Mean imputation, standard scaling and full one-hot encoding.
pub struct MixedRegression;

#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
struct Preprocessor {
    impute: Vec<f64>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    categories: Vec<Vec<String>>,
}

impl FitTransform<MixedData<String>> for MixedRegression {
    type Output = Matrix;
    type Fitted = WorkflowTransform;
    fn fit(&self, x: &MixedData<String>) -> Result<Self::Fitted> {
        if x.numerical.nrows() == 0
            || x.numerical.nrows() != x.categorical.nrows()
            || x.categorical.ncols() == 0
        {
            return Err("expected aligned mixed data");
        }
        if x.categorical.iter().any(String::is_empty) {
            return Err("missing category");
        }
        if x.numerical
            .columns()
            .into_iter()
            .any(|c| c.iter().all(|v| v.is_nan()))
        {
            return Err("all-missing numerical column");
        }
        let imp = SimpleImputer::new(Strategy::Mean).fit(&x.numerical)?;
        if imp.statistics().iter().any(|v| !v.is_finite()) {
            return Err("all-missing numerical column");
        }
        let values = imp.transform(&x.numerical)?;
        let scaler = StandardScaler::fit(&values)?;
        let encoder = OneHotEncoder::fit(&x.categorical)?;
        let state = Preprocessor {
            impute: imp.statistics().to_vec(),
            mean: scaler.mean().to_vec(),
            scale: scaler.scale().to_vec(),
            categories: encoder.categories().map(|c| c.to_vec()).collect(),
        };
        state.validate()?;
        Ok(WorkflowTransform(state))
    }
}

/// Fitted training-only preprocessing.
pub struct WorkflowTransform(Preprocessor);

impl Preprocessor {
    fn validate(&self) -> Result<usize> {
        let n = self.impute.len();
        if n == 0
            || self.mean.len() != n
            || self.scale.len() != n
            || self.impute.iter().chain(&self.mean).any(|v| !v.is_finite())
            || self.scale.iter().any(|v| !v.is_finite() || *v <= 0.)
            || self.categories.is_empty()
            || self.categories.iter().any(|c| {
                c.is_empty() || c.iter().any(String::is_empty) || c.windows(2).any(|w| w[0] >= w[1])
            })
        {
            return Err("invalid preprocessing state");
        }
        self.categories.iter().try_fold(n, |width, c| {
            width.checked_add(c.len()).ok_or("feature width overflow")
        })
    }
}

impl Transform<MixedData<String>> for WorkflowTransform {
    type Output = Matrix;
    fn transform(&self, x: &MixedData<String>) -> Result<Matrix> {
        self.0.transform(x)
    }
}

impl Preprocessor {
    fn transform(&self, x: &MixedData<String>) -> Result<Matrix> {
        let state = self;
        let width = state.validate()?;
        let rows = x.numerical.nrows();
        if rows == 0
            || rows != x.categorical.nrows()
            || x.numerical.ncols() != state.impute.len()
            || x.categorical.ncols() != state.categories.len()
        {
            return Err("input feature count mismatch");
        }
        let mut out = Matrix::zeros((rows, width));
        for i in 0..rows {
            for j in 0..state.impute.len() {
                let v = x.numerical[[i, j]];
                if v.is_infinite() {
                    return Err("invalid number");
                }
                let value = if v.is_nan() { state.impute[j] } else { v };
                let z = (value - state.mean[j]) / state.scale[j];
                if !z.is_finite() {
                    return Err("nonfinite transformed value");
                }
                out[[i, j]] = z;
            }
            let mut offset = state.impute.len();
            for (j, categories) in state.categories.iter().enumerate() {
                let value = &x.categorical[[i, j]];
                if value.is_empty() {
                    return Err("missing category");
                }
                // Unknown categories map to an all-zero block.
                if let Ok(k) = categories.binary_search(value) {
                    out[[i, offset + k]] = 1.;
                }
                offset += categories.len();
            }
        }
        Ok(out)
    }
}

/// Fitted mixed-data ridge regression, including its input schema.
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Workflow {
    version: u32,
    schema: Schema,
    preprocessing: Preprocessor,
    coef: Vec<f64>,
    intercept: f64,
}

impl Workflow {
    pub fn fit(data: &Dataset, alpha: f64) -> Result<Self> {
        data.schema.validate()?;
        if data.features.numerical.ncols() != data.schema.numerical.len()
            || data.features.categorical.ncols() != data.schema.categorical.len()
        {
            return Err("schema feature count mismatch");
        }
        let fitted = Pipeline::new(MixedRegression, WorkflowRidge(alpha))
            .fit(&data.features, &data.target)?;
        let state = Self {
            version: 1,
            schema: data.schema.clone(),
            preprocessing: fitted.transformer.0,
            coef: fitted.estimator.coef.to_vec(),
            intercept: fitted.estimator.intercept,
        };
        state.validate()?;
        Ok(state)
    }
    fn validate(&self) -> Result<()> {
        self.schema.validate()?;
        let width = self.preprocessing.validate()?;
        if self.version != 1
            || self.preprocessing.impute.len() != self.schema.numerical.len()
            || self.preprocessing.categories.len() != self.schema.categorical.len()
            || self.coef.len() != width
            || self.coef.iter().any(|v| !v.is_finite())
            || !self.intercept.is_finite()
        {
            return Err("invalid workflow state");
        }
        Ok(())
    }
    pub fn predict(&self, data: &Dataset) -> Result<Vector> {
        self.predict_inner(&data.schema, &data.features)
    }
    /// Predict from feature-only rows; the schema still identifies the training target.
    pub fn predict_features(&self, data: &FeatureDataset) -> Result<Vector> {
        self.predict_inner(&data.schema, &data.features)
    }
    fn predict_inner(&self, schema: &Schema, features: &MixedData<String>) -> Result<Vector> {
        self.validate()?;
        if *schema != self.schema {
            return Err("schema mismatch");
        }
        let x = self.preprocessing.transform(features)?;
        let predictions = x.dot(&ndarray::ArrayView1::from(&self.coef)) + self.intercept;
        if predictions.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite prediction");
        }
        Ok(predictions)
    }
    /// Coefficient of determination; requires at least two nonconstant targets.
    pub fn score(&self, data: &Dataset) -> Result<f64> {
        let predictions = self.predict(data)?;
        if data.target.len() != predictions.len()
            || data.target.len() < 2
            || data.target.iter().any(|v| !v.is_finite())
        {
            return Err("invalid targets");
        }
        let mean = data.target.mean().ok_or("invalid targets")?;
        let total: f64 = data.target.iter().map(|v| (v - mean).powi(2)).sum();
        if total == 0. || !total.is_finite() {
            return Err("undefined score");
        }
        let score = crate::metrics::native::r2_score(&data.target, &predictions)?;
        if !score.is_finite() {
            return Err("undefined score");
        }
        Ok(score)
    }
}

struct WorkflowRidge(f64);
impl crate::pipeline::FitEstimator<Matrix, Vector> for WorkflowRidge {
    type Fitted = LinearModel;
    fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        Ridge::new(self.0).fit(x, y)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Workflow {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct State {
            version: u32,
            schema: Schema,
            preprocessing: Preprocessor,
            coef: Vec<f64>,
            intercept: f64,
        }
        let s = State::deserialize(deserializer)?;
        let workflow = Self {
            version: s.version,
            schema: s.schema,
            preprocessing: s.preprocessing,
            coef: s.coef,
            intercept: s.intercept,
        };
        workflow.validate().map_err(serde::de::Error::custom)?;
        Ok(workflow)
    }
}
