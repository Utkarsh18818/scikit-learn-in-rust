//! Dense Bernoulli RBM trained with persistent contrastive divergence (PCD-1).
//!
//! Input is a nonempty finite `Matrix` of samples by visible features. Values
//! are conventionally binary or probabilities in [0, 1]; they are not clipped
//! or range-checked, matching scikit-learn. Sparse data, pseudo-likelihood,
//! and serialization are not supported. The backend remains available via
//! [`super::backend`] with the `full` feature.
//!
//! Defaults: 256 hidden units, learning rate 0.1, batch size 10, 10 epochs,
//! seed 0. `fit` starts afresh and uses ordered minibatches; `partial_fit`
//! processes its entire input as one batch, regardless of configured batch
//! size, and preserves the persistent chain and RNG. The chain always has
//! `batch_size` rows, including on a short minibatch, as in scikit-learn.

use super::BernoulliRBM;
use crate::{Axis, Matrix, Result, Vector, check, mt19937::Mt19937};

/// Training parameters for a Bernoulli RBM.
#[derive(Clone, Debug)]
pub struct RbmOptions {
    pub n_components: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub n_iter: usize,
    pub seed: u32,
}

impl Default for RbmOptions {
    fn default() -> Self {
        Self {
            n_components: 256,
            learning_rate: 0.1,
            batch_size: 10,
            n_iter: 10,
            seed: 0,
        }
    }
}

/// Fitted parameters and persistent Markov chain.
#[derive(Clone)]
pub struct RbmFit {
    components: Matrix,
    hidden_bias: Vector,
    visible_bias: Vector,
    chain: Matrix,
    rng: Mt19937,
    learning_rate: f64,
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}

impl BernoulliRBM {
    fn initialize(&self, x: &Matrix) -> Result<RbmFit> {
        check(x, x.ncols())?;
        let o = &self.options;
        if o.n_components == 0
            || o.batch_size == 0
            || o.n_iter == 0
            || !o.learning_rate.is_finite()
            || o.learning_rate <= 0.
        {
            return Err("invalid RBM options");
        }
        let mut rng = Mt19937::new(o.seed);
        let components =
            Matrix::from_shape_fn((o.n_components, x.ncols()), |_| 0.01 * rng.normal());
        Ok(RbmFit {
            components,
            hidden_bias: Vector::zeros(o.n_components),
            visible_bias: Vector::zeros(x.ncols()),
            chain: Matrix::zeros((o.batch_size, o.n_components)),
            rng,
            learning_rate: o.learning_rate,
        })
    }

    /// Fit from scratch, consuming ordered minibatches for each epoch.
    pub fn fit(&self, x: &Matrix) -> Result<RbmFit> {
        let mut model = self.initialize(x)?;
        for _ in 0..self.options.n_iter {
            for batch in x.axis_chunks_iter(Axis(0), self.options.batch_size) {
                model.update(&batch.to_owned())?;
            }
        }
        Ok(model)
    }

    /// Initialize and train on one batch; later calls use [`RbmFit::partial_fit`].
    pub fn partial_fit(&self, x: &Matrix) -> Result<RbmFit> {
        let mut model = self.initialize(x)?;
        model.update(x)?;
        Ok(model)
    }
}

impl RbmFit {
    fn hidden(&self, x: &Matrix) -> Matrix {
        (x.dot(&self.components.t()) + &self.hidden_bias).mapv(sigmoid)
    }
    fn sample(p: &Matrix, rng: &mut Mt19937) -> Matrix {
        Matrix::from_shape_fn(p.raw_dim(), |i| if rng.uniform() < p[i] { 1. } else { 0. })
    }
    fn update(&mut self, x: &Matrix) -> Result<()> {
        let hp = self.hidden(x);
        let vp = (self.chain.dot(&self.components) + &self.visible_bias).mapv(sigmoid);
        let vn = Self::sample(&vp, &mut self.rng);
        let hn = self.hidden(&vn);
        let rate = self.learning_rate / x.nrows() as f64;
        self.components += &((hp.t().dot(x) - hn.t().dot(&vn)) * rate);
        self.hidden_bias += &((hp.sum_axis(Axis(0)) - hn.sum_axis(Axis(0))) * rate);
        self.visible_bias += &((x.sum_axis(Axis(0)) - vn.sum_axis(Axis(0))) * rate);
        self.chain = Self::sample(&hn, &mut self.rng);
        if self
            .components
            .iter()
            .chain(self.hidden_bias.iter())
            .chain(self.visible_bias.iter())
            .any(|v| !v.is_finite())
        {
            return Err("non-finite RBM parameters during training");
        }
        Ok(())
    }

    /// Continue with one entire minibatch. On error the model remains unchanged.
    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        check(x, self.components.ncols())?;
        let mut next = self.clone();
        next.update(x)?;
        *self = next;
        Ok(())
    }

    /// Hidden activation probabilities for each input row.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.components.ncols())?;
        let p = self.hidden(x);
        if p.iter().any(|v| !v.is_finite()) {
            return Err("non-finite RBM activation");
        }
        Ok(p)
    }

    /// One Gibbs step, advancing the same random state used for training.
    pub fn gibbs(&mut self, x: &Matrix) -> Result<Matrix> {
        let p = self.transform(x)?;
        let h = Self::sample(&p, &mut self.rng);
        let p = (h.dot(&self.components) + &self.visible_bias).mapv(sigmoid);
        Ok(Self::sample(&p, &mut self.rng))
    }

    /// Weight matrix, with shape (hidden units, visible features).
    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn hidden_bias(&self) -> &Vector {
        &self.hidden_bias
    }
    pub fn visible_bias(&self) -> &Vector {
        &self.visible_bias
    }
    pub fn chain(&self) -> &Matrix {
        &self.chain
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn continuation_sampling_and_validation() {
        let x = array![[1., 0.], [0., 1.], [1., 1.]];
        let rbm = BernoulliRBM {
            options: RbmOptions {
                n_components: 3,
                batch_size: 2,
                n_iter: 2,
                ..Default::default()
            },
        };
        let a = rbm.fit(&x).unwrap();
        let mut b = rbm
            .partial_fit(&x.slice(ndarray::s![0..2, ..]).to_owned())
            .unwrap();
        b.partial_fit(&x.slice(ndarray::s![2..3, ..]).to_owned())
            .unwrap();
        b.partial_fit(&x.slice(ndarray::s![0..2, ..]).to_owned())
            .unwrap();
        b.partial_fit(&x.slice(ndarray::s![2..3, ..]).to_owned())
            .unwrap();
        assert_eq!(a.components(), b.components());
        assert_eq!(a.chain(), b.chain());
        let mut c = b.clone();
        assert_eq!(b.gibbs(&x).unwrap(), c.gibbs(&x).unwrap());
        assert!(b.partial_fit(&array![[f64::NAN, 0.]]).is_err());
        assert!(b.transform(&array![[0.]]).is_err());
        assert!(rbm.fit(&Matrix::zeros((0, 2))).is_err());
        assert!(rbm.fit(&Matrix::zeros((2, 0))).is_err());
        let invalid = BernoulliRBM {
            options: RbmOptions {
                batch_size: 0,
                ..Default::default()
            },
        };
        assert!(invalid.fit(&x).is_err());
        assert!(
            b.partial_fit(&array![[f64::MAX, f64::MAX], [f64::MAX, f64::MAX]])
                .is_err()
        );
        assert_eq!(b.components(), c.components());
    }
}
