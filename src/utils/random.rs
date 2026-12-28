use crate::bloch;
use crate::types;
use nalgebra as na;
use rand::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use typenum::Max;

fn unpack_seed(seed: Option<u64>) -> StdRng {
    if let Some(seed) = seed {
        StdRng::seed_from_u64(seed)
    } else {
        StdRng::from_rng(&mut rand::rng())
    }
}

pub fn random_complex_vector(len: usize, seed: Option<u64>) -> types::Vector<na::Dyn> {
    let mut rng = unpack_seed(seed);
    types::Vector::<na::Dyn>::from_fn(len, |_, _| {
        na::Complex::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
    })
}

pub fn random_unit_complex_vector(len: usize, seed: Option<u64>) -> types::Vector<na::Dyn> {
    random_complex_vector(len, seed).normalize()
}

pub fn random_pure_state(len: usize, seed: Option<u64>) -> types::State<na::Dyn> {
    let x = random_unit_complex_vector(len, seed);
    let x = &x * x.adjoint();

    let mut decomp = x.symmetric_eigen();
    decomp.eigenvalues = decomp.eigenvalues.map(|e| e.max(0.));
    let x = decomp.recompose();
    let x = (&x + x.adjoint()).scale(0.5);
    x.scale(1. / x.trace().re)
}

pub fn random_vector_3(seed: Option<u64>) -> na::SVector<f64, 3> {
    let mut rng = unpack_seed(seed);

    na::Vector3::new(
        rng.random_range(-1.0..1.0),
        rng.random_range(-1.0..1.0),
        rng.random_range(-1.0..1.0),
    )
}

pub fn random_blochvector(seed: Option<u64>) -> types::BlochVector {
    loop {
        let vec = random_vector_3(seed);
        if vec.norm() <= 1. {
            return vec;
        }
    }
}

pub fn random_pure_blochvector(seed: Option<u64>) -> types::BlochVector {
    let vec = random_vector_3(seed);
    vec.normalize()
}

pub fn random_pure_qubitstate(seed: Option<u64>) -> types::QubitState {
    bloch::from_bloch(&random_pure_blochvector(seed)).expect("It should already have norm 1")
}

pub fn random_qubit_state(seed: Option<u64>) -> types::QubitState {
    bloch::from_bloch(&random_blochvector(seed))
        .expect("Cannot have norm larger than 1 by construction, this should never fail")
}

pub fn sample_space(
    basis: &[types::Operator<na::Dyn>],
    seed: Option<u64>,
) -> types::Operator<na::Dyn> {
    assert!(basis.len() > 0);

    let mut rng = unpack_seed(seed);

    let coeffs = (0..basis.len())
        .map(|_| rng.random_range(0.0..1.0))
        .collect::<Vec<f64>>();

    let coeffsnorm = coeffs.iter().map(|c| c.powi(2)).sum::<f64>().sqrt();

    let coeffs = coeffs.iter().map(|c| c / coeffsnorm).collect::<Vec<f64>>();

    basis.iter().zip(coeffs).map(|(b, c)| b.scale(c)).sum()
}

#[derive(Clone, Copy, Debug)]
pub struct Wiener {
    distr: rand_distr::Normal<f64>,
}

impl Wiener {
    pub fn new() -> Self {
        Self {
            distr: rand_distr::Normal::new(0.0, 1.0)
                .expect("Could not create a normal distribution"),
        }
    }

    pub fn sample_increment<R: Rng + ?Sized>(&self, dt: f64, rng: &mut R) -> f64 {
        self.distr.sample(rng) * dt.sqrt()
    }

    pub fn sample_vector<R: Rng + ?Sized>(&self, dt: f64, n: usize, rng: &mut R) -> Vec<f64> {
        (0..n).map(|_| self.sample_increment(dt, rng)).collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Uniform {
    distr: rand_distr::Uniform<f64>,
}

impl Uniform {
    pub fn new() -> Self {
        Self {
            distr: rand_distr::Uniform::new(0., 1.)
                .expect("Could not create a uniform distribution"),
        }
    }

    pub fn sample_increment<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        self.distr.sample(rng)
    }

    pub fn sample_vector<R: Rng + ?Sized>(&self, n: usize, rng: &mut R) -> Vec<f64> {
        (0..n).map(|_| self.sample_increment(rng)).collect()
    }
}
