use super::{ClassWeight, Kernel, KernelOptions, SVC, SVCFit, SVR, SVRFit};
use crate::{Labels, Result, Vector, csr::Features};

/// Nu classification. Each class in a pair must supply half of nu
/// times the pair's total weight. The solver tolerance and reported
/// violation refer to the fixed-mass dual, before margin normalization.
#[derive(Clone, Debug)]
pub struct NuSVC {
    pub nu: f64,
    pub class_weight: ClassWeight,
    pub options: KernelOptions,
}

impl Default for NuSVC {
    fn default() -> Self {
        Self {
            nu: 0.5,
            class_weight: ClassWeight::Uniform,
            options: KernelOptions::default(),
        }
    }
}

impl NuSVC {
    pub fn new(nu: f64) -> Self {
        Self {
            nu,
            ..Default::default()
        }
    }

    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.options.kernel = Some(kernel);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<SVCFit> {
        self.train(x.into(), y, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<SVCFit> {
        self.train(x.into(), y, Some(w))
    }

    fn train(&self, x: Features<'_>, y: &Labels, w: Option<&Vector>) -> Result<SVCFit> {
        SVC {
            c: 1.,
            class_weight: self.class_weight.clone(),
            options: self.options,
        }
        .train(x, y, w, Some(self.nu))
    }
}

/// Nu regression learns the epsilon tube. The two dual blocks each
/// have total mass C * nu * sum(weights) / 2. Opposing coefficients
/// on the same observation cancel in the returned expansion.
#[derive(Clone, Copy, Debug)]
pub struct NuSVR {
    pub nu: f64,
    pub c: f64,
    pub options: KernelOptions,
}

impl Default for NuSVR {
    fn default() -> Self {
        Self {
            nu: 0.5,
            c: 1.,
            options: KernelOptions::default(),
        }
    }
}

impl NuSVR {
    pub fn new(nu: f64) -> Self {
        Self {
            nu,
            ..Default::default()
        }
    }

    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.options.kernel = Some(kernel);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<SVRFit> {
        self.train(x.into(), y, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<SVRFit> {
        self.train(x.into(), y, Some(w))
    }

    fn train(&self, x: Features<'_>, y: &Vector, w: Option<&Vector>) -> Result<SVRFit> {
        SVR {
            c: self.c,
            epsilon: 0.,
            options: self.options,
        }
        .train(x, y, w, Some(self.nu))
    }
}
