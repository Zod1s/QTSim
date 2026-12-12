use crate::bloch;
use crate::types;
use nalgebra as na;
use rand::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

pub fn random_complex_vector<D>(seed: Option<u64>) -> na::OVector<na::Complex<f64>, D>
where
    D: na::Dim + na::DimName,
    na::DefaultAllocator: na::allocator::Allocator<D>,
{
    let mut rng = if let Some(seed) = seed {
        StdRng::seed_from_u64(seed)
    } else {
        StdRng::from_rng(&mut rand::rng())
    };

    na::OVector::from_fn(|_, _| {
        na::Complex::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
    })
}

pub fn random_unit_complex_vector<D>(seed: Option<u64>) -> na::OVector<na::Complex<f64>, D>
where
    D: na::Dim + na::DimName,
    na::DefaultAllocator: na::allocator::Allocator<D>,
{
    random_complex_vector::<D>(seed).normalize()
}

pub fn random_pure_state<D>(seed: Option<u64>) -> types::State<D>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1> + std::marker::Copy,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<na::U1, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    let x = random_unit_complex_vector::<D>(seed);
    let x = &x * x.adjoint();

    let mut decomp = x.symmetric_eigen();
    decomp.eigenvalues = decomp.eigenvalues.map(|e| e.max(0.));
    let x = decomp.recompose();
    let x = (&x + x.adjoint()).scale(0.5);
    x.scale(1. / x.trace().re)
}

pub fn random_vector_3(seed: Option<u64>) -> na::SVector<f64, 3> {
    let mut rng = if let Some(seed) = seed {
        StdRng::seed_from_u64(seed)
    } else {
        StdRng::from_rng(&mut rand::rng())
    };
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
