use crate::solver::{StochasticSystem, System};
use crate::utils::*;
use crate::wiener;
use rand::rngs::StdRng;
use rand::SeedableRng;

#[derive(Debug)]
pub struct LINSSE<D>
where
    D: na::Dim + na::DimName + Sized + std::marker::Copy,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    <na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>>:
        std::marker::Copy,
{
    h: types::Operator<D>,
    l: types::Operator<D>,
    rng: StdRng,
    wiener: wiener::Wiener,
    eta: f64,
}

impl<D> LINSSE<D>
where
    D: na::Dim + na::DimName + Sized + std::marker::Copy,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    <na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>>:
        std::marker::Copy,
{
    pub fn new(h: types::Operator<D>, l: types::Operator<D>, eta: f64, seed: Option<u64>) -> Self {
        Self {
            h,
            l,
            rng: StdRng::seed_from_u64(seed.unwrap_or(0)),
            wiener: wiener::Wiener::new(),
            eta,
        }
    }
}

impl<D> StochasticSystem<types::State<D>> for LINSSE<D>
where
    D: na::Dim + na::DimName + Sized + std::marker::Copy,
    D: na::DimSub<na::Const<1>>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    <na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>>:
        std::marker::Copy,
{
    fn system(
        &mut self,
        _: f64,
        dt: f64,
        rho: &types::State<D>,
        drho: &mut types::State<D>,
        dw: &Vec<f64>,
    ) {
        *drho = (quantum::hamiltonian_term(&self.h, rho) + quantum::measurement_term(&self.l, rho))
            .scale(dt)
            + (self.l * rho + rho * self.l.adjoint()).scale(dw[0]);
    }

    fn generate_noises(&mut self, dt: f64, dw: &mut Vec<f64>) {
        *dw = self.wiener.sample_vector(dt, 1, &mut self.rng);
    }

    fn measurement(&self, rho: &types::State<D>, dt: f64, dw: f64) -> f64 {
        quantum::output(dt, rho, &self.l, dw, self.eta)
    }
}
