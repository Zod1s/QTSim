use crate::checks;
use crate::solver::{StochasticSystem, System};
use crate::utils::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

#[derive(Debug)]
pub struct DSME {
    h: types::OperatorD,
    l: types::OperatorD,
    rng: StdRng,
    wiener: random::Wiener,
    eta: f64,
}

impl DSME {
    pub fn new(h: types::OperatorD, l: types::OperatorD, eta: f64, seed: Option<u64>) -> Self {
        if let Err(e) = checks::check_dimensions(&h) {
            eprintln!("{e}");
            panic!("");
        }

        if let Err(e) = checks::check_dimensions(&l) {
            eprintln!("{e}");
            panic!("");
        }

        if let Err(e) = checks::check_hermiticity(&h) {
            eprintln!("{e}");
            panic!("");
        }

        assert!(eta >= 0. && eta <= 1.);

        Self {
            h,
            l,
            rng: StdRng::seed_from_u64(seed.unwrap_or(0)),
            wiener: random::Wiener::new(),
            eta,
        }
    }
}

impl StochasticSystem<types::StateD> for DSME {
    fn system(
        &mut self,
        _: f64,
        dt: f64,
        rho: &types::StateD,
        drho: &mut types::StateD,
        dw: &Vec<f64>,
    ) {
        *drho = quantum::rouchonstep(dt, &rho, &self.h, &self.l, dw[0], self.eta);
    }

    fn generate_noises(&mut self, dt: f64, dw: &mut Vec<f64>) {
        *dw = self.wiener.sample_vector(dt, 1, &mut self.rng);
    }

    fn measurement(&self, rho: &types::State<na::Dyn>, dt: f64, dw: f64) -> f64 {
        quantum::diffusive_output(dt, rho, &self.l, dw, self.eta)
    }
}
