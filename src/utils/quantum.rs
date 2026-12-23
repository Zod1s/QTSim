use crate::consts;
use crate::types;
use crate::utils;
use nalgebra as na;

pub fn hamiltonian_term(
    h: &types::Operator<na::Dyn>,
    rho: &types::State<na::Dyn>,
) -> types::Operator<na::Dyn> {
    -utils::commutator(h, rho) * na::Complex::I
}

pub fn measurement_term(
    l: &types::Operator<na::Dyn>,
    rho: &types::State<na::Dyn>,
) -> types::Operator<na::Dyn> {
    l * rho * l.adjoint() - utils::anticommutator(&(l.adjoint() * l), rho).scale(0.5)
}

pub fn diffusive_noise_term(
    l: &types::Operator<na::Dyn>,
    rho: &types::State<na::Dyn>,
) -> types::Operator<na::Dyn> {
    l * rho + rho * l.adjoint() - rho * ((l + l.adjoint()) * rho).trace()
}

pub fn corrected_hamiltonian(
    h: &types::Operator<na::Dyn>,
    l: &types::Operator<na::Dyn>,
    f: &types::Operator<na::Dyn>,
) -> types::Operator<na::Dyn> {
    h + (f * l + l.adjoint() * f).scale(0.5)
}

pub fn lindbladian(
    h: &types::Operator<na::Dyn>,
    l: &types::Operator<na::Dyn>,
    x: &types::Operator<na::Dyn>,
) -> types::Operator<na::Dyn> {
    hamiltonian_term(h, x) + measurement_term(l, x)
}

pub fn fidelity(rho: &types::State<na::Dyn>, sigma: &types::State<na::Dyn>) -> f64 {
    let rhosqrt = utils::sqrthm(rho);
    utils::sqrthm(&(&rhosqrt * sigma * &rhosqrt))
        .trace()
        .re
        .powi(2)
}

pub fn fidelity_to_projector(rho: &types::State<na::Dyn>, sigma: &types::State<na::Dyn>) -> f64 {
    let temp = sigma * rho * sigma;
    temp.symmetric_eigenvalues()
        .map(|e| if e > consts::TOL { f64::sqrt(e) } else { 0. })
        .sum()
        .powi(2)
}

pub fn rouchonstep(
    dt: f64,
    rho: &types::State<na::Dyn>,
    h: &types::Operator<na::Dyn>,
    l: &types::Operator<na::Dyn>,
    dw: f64,
    eta: f64,
) -> types::State<na::Dyn> {
    let shape = h.nrows();
    let id = types::Operator::<na::Dyn>::identity(shape, shape);
    let fst = (h * na::Complex::I + l.adjoint() * l.scale(0.5)).scale(dt);
    let snd = l.scale(eta.sqrt() * (((l + l.adjoint()) * rho).trace().re * dt * eta.sqrt() + dw));
    let thd = (l * l).scale(dw.powi(2) - dt).scale(0.5 * eta);

    let m = id - fst + snd + thd;

    let num = &m * rho * m.adjoint() + l * rho * l.adjoint().scale(dt * (1. - eta));
    num.scale(1. / num.trace().re) - rho
}

pub fn counting_step(
    dt: f64,
    rho: &types::State<na::Dyn>,
    h: &types::Operator<na::Dyn>,
    c: &types::Operator<na::Dyn>,
    dn: f64,
    eta: f64,
) -> types::State<na::Dyn> {
    let shape = h.nrows();
    let id = types::Operator::<na::Dyn>::identity(shape, shape);
    let m = id - (h * na::Complex::I + c.adjoint() * c.scale(0.5)).scale(dt);

    let num = &m * rho * m.adjoint() + c * rho * c.adjoint().scale(dt);
    let num = num.scale(1. / num.trace().re);

    let output = counting_output(dt, rho, c, dn, eta);

    let num = if output == 1. {
        c * num * c.adjoint()
    } else {
        num
    };

    num.scale(1. / num.trace().re) - rho
}

#[inline(always)]
pub fn diffusive_output(
    dt: f64,
    rho: &types::State<na::Dyn>,
    l: &types::Operator<na::Dyn>,
    dw: f64,
    eta: f64,
) -> f64 {
    eta.sqrt() * ((l + l.adjoint()) * rho).trace().re * dt + dw
}

#[inline(always)]
pub fn counting_output(
    dt: f64,
    rho: &types::State<na::Dyn>,
    c: &types::Operator<na::Dyn>,
    dn: f64,
    eta: f64,
) -> f64 {
    if (c * rho * c.adjoint()).trace().re * dt > dn {
        1.
    } else {
        0.
    }
}

pub fn veclindblad(
    h: &types::Operator<na::Dyn>,
    l: &types::Operator<na::Dyn>,
) -> types::Operator<na::Dyn> {
    let shape = h.nrows();
    let id = types::Operator::<na::Dyn>::identity(shape, shape);
    -(id.kronecker(h) - h.conjugate().kronecker(&id)) * na::Complex::I + l.conjugate().kronecker(&l)
        - (id.kronecker(&(l.adjoint() * l)) + (l.adjoint() * l).transpose().kronecker(&id))
            .scale(0.5)
}

pub fn veclindbladheis(
    h: &types::Operator<na::Dyn>,
    l: &types::Operator<na::Dyn>,
) -> types::Operator<na::Dyn> {
    let shape = h.nrows();
    let id = types::Operator::<na::Dyn>::identity(shape, shape);
    (id.kronecker(h) - h.conjugate().kronecker(&id)) * na::Complex::I
        + l.transpose().kronecker(&l.adjoint())
        - (id.kronecker(&(l.adjoint() * l)) + (l.adjoint() * l).transpose().kronecker(&id))
            .scale(0.5)
}

#[inline(always)]
pub fn compute_fidelity(
    states: &[types::State<na::Dyn>],
    projector: &types::State<na::Dyn>,
) -> Vec<f64> {
    states
        .iter()
        .map(|rho| fidelity_to_projector(rho, &projector))
        .collect::<Vec<f64>>()
}

#[inline(always)]
pub fn compute_prob(
    states: &[types::State<na::Dyn>],
    projector: &types::State<na::Dyn>,
) -> Vec<f64> {
    states
        .iter()
        .map(|rho| (rho * projector).trace().re)
        .collect()
}

#[inline(always)]
pub fn partialtrace<const D1: usize, const D2: usize>(
    state: &types::State<na::Const<D1>>,
    projectors: &[na::SMatrix<na::Complex<f64>, D1, D2>],
) -> types::State<na::Const<D2>> {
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
