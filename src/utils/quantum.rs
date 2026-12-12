use crate::consts;
use crate::types;
use crate::utils;
use nalgebra as na;

pub fn hamiltonian_term<D>(h: &types::Operator<D>, rho: &types::State<D>) -> types::Operator<D>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    -utils::commutator(h, rho) * na::Complex::I
}

pub fn measurement_term<D>(l: &types::Operator<D>, rho: &types::State<D>) -> types::Operator<D>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    l * rho * l.adjoint() - utils::anticommutator(&(l.adjoint() * l), rho).scale(0.5)
}

pub fn noise_term<D>(l: &types::Operator<D>, rho: &types::State<D>) -> types::Operator<D>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    l * rho + rho * l.adjoint() - rho * ((l + l.adjoint()) * rho).trace()
}

pub fn corrected_hamiltonian<D>(
    h: &types::Operator<D>,
    l: &types::Operator<D>,
    f: &types::Operator<D>,
) -> types::Operator<D>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    h + (f * l + l.adjoint() * f).scale(0.5)
}

pub fn lindbladian<D>(
    h: &types::Operator<D>,
    l: &types::Operator<D>,
    x: &types::Operator<D>,
) -> types::Operator<D>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    hamiltonian_term(h, x) + measurement_term(l, x)
}

pub fn fidelity<D>(rho: &types::State<D>, sigma: &types::State<D>) -> f64
where
    D: na::Dim + na::DimName + na::DimSub<na::U1> + std::marker::Copy,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    let rhosqrt = utils::sqrthm(rho);
    utils::sqrthm(&(&rhosqrt * sigma * &rhosqrt))
        .trace()
        .re
        .powi(2)
}

pub fn fidelity_to_projector<D>(rho: &types::State<D>, sigma: &types::State<D>) -> f64
where
    D: na::Dim + na::DimName + na::DimSub<na::U1> + std::marker::Copy,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    let temp = sigma * rho * sigma;
    temp.symmetric_eigenvalues()
        .map(|e| if e > consts::TOL { f64::sqrt(e) } else { 0. })
        .sum()
        .powi(2)
}

pub fn rouchonstep<D>(
    dt: f64,
    rho: &types::State<D>,
    h: &types::Operator<D>,
    l: &types::Operator<D>,
    dw: f64,
    eta: f64,
) -> types::State<D>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1> + std::marker::Copy,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    let id = types::Operator::<D>::identity();
    let fst = (h * na::Complex::I + l.adjoint() * l.scale(0.5)).scale(dt);
    let snd = l.scale(eta.sqrt() * (((l + l.adjoint()) * rho).trace().re * dt * eta.sqrt() + dw));
    let thd = (l * l).scale(dw.powi(2) - dt).scale(0.5 * eta);

    let m = id - fst + snd + thd;

    let num = &m * rho * m.adjoint() + l * rho * l.adjoint().scale(dt * (1. - eta));
    num.scale(1. / num.trace().re) - rho
}

pub fn output<D>(dt: f64, rho: &types::State<D>, l: &types::Operator<D>, dw: f64, eta: f64) -> f64
where
    D: na::Dim + na::DimName,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    eta.sqrt() * ((l + l.adjoint()) * rho).trace().re * dt + dw
}

pub fn veclindblad<D>(
    h: &types::Operator<D>,
    l: &types::Operator<D>,
) -> types::Operator<na::DimProd<D, D>>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1> + std::marker::Copy + na::DimMul<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator:
        na::allocator::Allocator<<D as na::DimMul<D>>::Output, <D as na::DimMul<D>>::Output>,
{
    let id = types::Operator::<D>::identity();
    -(id.kronecker(h) - h.conjugate().kronecker(&id)) * na::Complex::I + l.conjugate().kronecker(&l)
        - (id.kronecker(&(l.adjoint() * l)) + (l.adjoint() * l).transpose().kronecker(&id))
            .scale(0.5)
}

pub fn veclindbladheis<D>(
    h: &types::Operator<D>,
    l: &types::Operator<D>,
) -> types::Operator<na::DimProd<D, D>>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1> + std::marker::Copy + na::DimMul<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator:
        na::allocator::Allocator<<D as na::DimMul<D>>::Output, <D as na::DimMul<D>>::Output>,
{
    let id = types::Operator::<D>::identity();
    (id.kronecker(h) - h.conjugate().kronecker(&id)) * na::Complex::I
        + l.transpose().kronecker(&l.adjoint())
        - (id.kronecker(&(l.adjoint() * l)) + (l.adjoint() * l).transpose().kronecker(&id))
            .scale(0.5)
}

#[inline(always)]
pub fn compute_fidelity<D>(states: &[types::State<D>], projector: &types::State<D>) -> Vec<f64>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1> + std::marker::Copy,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    states
        .iter()
        .map(|rho| fidelity_to_projector(rho, &projector))
        .collect::<Vec<f64>>()
}

#[inline(always)]
pub fn compute_prob<D>(states: &[types::State<D>], projector: &types::State<D>) -> Vec<f64>
where
    D: na::Dim,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    states
        .iter()
        .map(|rho| (rho * projector).trace().re)
        .collect()
}

#[inline(always)]
pub fn partialtrace<const D1: usize, const D2: usize>(
    state: &types::State<na::Const<D1>>,
    projectors: &[na::SMatrix<na::Complex<f64>, D1, D2>],
) -> types::State<na::Const<D2>>
where
    na::Const<D1>: na::Dim,
    na::Const<D2>: na::Dim,
    na::DefaultAllocator: na::allocator::Allocator<na::Const<D1>>,
    na::DefaultAllocator: na::allocator::Allocator<na::Const<D2>>,
    na::DefaultAllocator: na::allocator::Allocator<na::Const<D1>, na::Const<D1>>,
    na::DefaultAllocator: na::allocator::Allocator<na::Const<D2>, na::Const<D2>>,
{
    projectors
        .iter()
        .map(|proj| proj.adjoint() * state * proj)
        .sum::<types::State<na::Const<D2>>>()
}

pub fn ferromagnetictriangle(weights: &[f64]) -> types::Operator<na::U8> {
    let id = types::Operator::<na::U2>::identity();
    let s1 = consts::PAULIS
        .iter()
        .map(|pauli| pauli.kronecker(&id).kronecker(&id))
        .collect::<Vec<types::Operator<na::U8>>>();

    let s2 = consts::PAULIS
        .iter()
        .map(|pauli| id.kronecker(&pauli).kronecker(&id))
        .collect::<Vec<types::Operator<na::U8>>>();

    let s3 = consts::PAULIS
        .iter()
        .map(|pauli| id.kronecker(&id).kronecker(&pauli))
        .collect::<Vec<types::Operator<na::U8>>>();

    let h = -s1
        .iter()
        .zip(s2.iter())
        .zip(weights.iter())
        .map(|((p1, p2), w)| p1 * p2.scale(*w))
        .sum::<types::Operator<na::U8>>()
        - s2.iter()
            .zip(s3.iter())
            .zip(weights.iter())
            .map(|((p1, p2), w)| p1 * p2.scale(*w))
            .sum::<types::Operator<na::U8>>()
        - s3.iter()
            .zip(s1.iter())
            .zip(weights.iter())
            .map(|((p1, p2), w)| p1 * p2.scale(*w))
            .sum::<types::Operator<na::U8>>();

    h
}
