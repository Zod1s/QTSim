use crate::solver::{StochasticSystem, System};
use crate::utils::*;
use crate::wiener;
use rand::rngs::StdRng;
use rand::SeedableRng;

#[derive(Debug)]
pub struct LINSSE {
    h: types::Operator<na::Dyn>,
    l: types::Operator<na::Dyn>,
    rng: StdRng,
    wiener: wiener::Wiener,
    eta: f64,
}

impl LINSSE {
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
            wiener: wiener::Wiener::new(),
            eta,
        }
    }
}

impl StochasticSystem<types::State<na::Dyn>> for LINSSE {
    fn system(
        &mut self,
        _: f64,
        dt: f64,
        rho: &types::State<na::Dyn>,
        drho: &mut types::State<na::Dyn>,
        dw: &Vec<f64>,
    ) {
        *drho = (quantum::hamiltonian_term(&self.h, rho) + quantum::measurement_term(&self.l, rho))
            .scale(dt)
            + (&self.l * rho + rho * self.l.adjoint()).scale(dw[0]);
    }

    fn generate_noises(&mut self, dt: f64, dw: &mut Vec<f64>) {
        *dw = self.wiener.sample_vector(dt, 1, &mut self.rng);
    }

    fn measurement(&self, rho: &types::State<na::Dyn>, dt: f64, dw: f64) -> f64 {
        quantum::output(dt, rho, &self.l, dw, self.eta)
    }
}
