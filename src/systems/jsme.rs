use crate::solver::{StochasticSystem, System};
use crate::utils::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

#[derive(Debug)]
pub struct JSME {
    h: types::Operator<na::Dyn>,
    l: types::Operator<na::Dyn>,
    rng: StdRng,
    uniform: random::Uniform,
    eta: f64,
}

impl JSME {
    pub fn new(
        h: types::Operator<na::Dyn>,
        l: types::Operator<na::Dyn>,
        eta: f64,
        seed: Option<u64>,
    ) -> Self {
        Self {
            h,
            l,
            rng: StdRng::seed_from_u64(seed.unwrap_or(0)),
            uniform: random::Uniform::new(),
            eta,
        }
    }
}

impl StochasticSystem<types::State<na::Dyn>> for JSME {
    fn system(
        &mut self,
        _: f64,
        dt: f64,
        rho: &types::State<na::Dyn>,
        drho: &mut types::State<na::Dyn>,
        dn: &Vec<f64>,
    ) {
        *drho = quantum::counting_step(dt, &rho, &self.h, &self.l, dn[0], self.eta);
    }

    fn generate_noises(&mut self, _: f64, dn: &mut Vec<f64>) {
        *dn = self.uniform.sample_vector(1, &mut self.rng);
    }

    fn measurement(&self, rho: &types::State<na::Dyn>, dt: f64, dn: f64) -> f64 {
        quantum::counting_output(dt, rho, &self.l, dn, self.eta)
    }
}
