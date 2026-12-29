use crate::consts;
use crate::types;
use crate::utils;
use crate::utils::round_with_precision;
use nalgebra as na;

pub fn hamiltonian_term(h: &types::OperatorD, rho: &types::StateD) -> types::OperatorD {
    -utils::commutator(h, rho) * na::Complex::I
}

pub fn measurement_term(l: &types::OperatorD, rho: &types::StateD) -> types::OperatorD {
    l * rho * l.adjoint() - utils::anticommutator(&(l.adjoint() * l), rho).scale(0.5)
}

pub fn diffusive_noise_term(l: &types::OperatorD, rho: &types::StateD) -> types::OperatorD {
    l * rho + rho * l.adjoint() - rho * ((l + l.adjoint()) * rho).trace()
}

pub fn corrected_hamiltonian(
    h: &types::OperatorD,
    l: &types::OperatorD,
    f: &types::OperatorD,
) -> types::OperatorD {
    h + (f * l + l.adjoint() * f).scale(0.5)
}

pub fn lindbladian(
    h: &types::OperatorD,
    l: &types::OperatorD,
    x: &types::OperatorD,
) -> types::OperatorD {
    hamiltonian_term(h, x) + measurement_term(l, x)
}

pub fn fidelity(rho: &types::StateD, sigma: &types::StateD) -> f64 {
    let rhosqrt = utils::sqrthm(rho);
    utils::sqrthm(&(&rhosqrt * sigma * &rhosqrt))
        .trace()
        .re
        .powi(2)
}

pub fn fidelity_to_projector(rho: &types::StateD, sigma: &types::StateD) -> f64 {
    let temp = sigma * rho * sigma;
    temp.symmetric_eigenvalues()
        .map(|e| if e > consts::TOL { f64::sqrt(e) } else { 0. })
        .sum()
        .powi(2)
}

pub fn rouchonstep(
    dt: f64,
    rho: &types::StateD,
    h: &types::OperatorD,
    l: &types::OperatorD,
    dw: f64,
    eta: f64,
) -> types::StateD {
    let shape = h.nrows();
    let id = types::OperatorD::identity(shape, shape);
    let fst = (h * na::Complex::I + l.adjoint() * l.scale(0.5)).scale(dt);
    let snd = l.scale(eta.sqrt() * (((l + l.adjoint()) * rho).trace().re * dt * eta.sqrt() + dw));
    let thd = (l * l).scale(dw.powi(2) - dt).scale(0.5 * eta);

    let m = id - fst + snd + thd;

    let num = &m * rho * m.adjoint() + l * rho * l.adjoint().scale(dt * (1. - eta));
    num.scale(1. / num.trace().re) - rho
}

pub fn counting_step(
    dt: f64,
    rho: &types::StateD,
    h: &types::OperatorD,
    c: &types::OperatorD,
    dn: f64,
    eta: f64,
) -> types::StateD {
    let shape = h.nrows();
    let id = types::OperatorD::identity(shape, shape);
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
    rho: &types::StateD,
    l: &types::OperatorD,
    dw: f64,
    eta: f64,
) -> f64 {
    eta.sqrt() * ((l + l.adjoint()) * rho).trace().re * dt + dw
}

#[inline(always)]
pub fn counting_output(
    dt: f64,
    rho: &types::StateD,
    c: &types::OperatorD,
    dn: f64,
    eta: f64,
) -> f64 {
    if (c * rho * c.adjoint()).trace().re * dt > dn {
        1.
    } else {
        0.
    }
}

pub fn veclindblad(h: &types::OperatorD, l: &types::OperatorD) -> types::OperatorD {
    let shape = h.nrows();
    let id = types::OperatorD::identity(shape, shape);
    -(id.kronecker(h) - h.conjugate().kronecker(&id)) * na::Complex::I + l.conjugate().kronecker(&l)
        - (id.kronecker(&(l.adjoint() * l)) + (l.adjoint() * l).transpose().kronecker(&id))
            .scale(0.5)
}

pub fn veclindbladheis(h: &types::OperatorD, l: &types::OperatorD) -> types::OperatorD {
    let shape = h.nrows();
    let id = types::OperatorD::identity(shape, shape);
    (id.kronecker(h) - h.conjugate().kronecker(&id)) * na::Complex::I
        + l.transpose().kronecker(&l.adjoint())
        - (id.kronecker(&(l.adjoint() * l)) + (l.adjoint() * l).transpose().kronecker(&id))
            .scale(0.5)
}

#[inline(always)]
pub fn compute_fidelity(states: &[types::StateD], projector: &types::StateD) -> Vec<f64> {
    states
        .iter()
        .map(|rho| fidelity_to_projector(rho, &projector))
        .collect::<Vec<f64>>()
}

#[inline(always)]
pub fn compute_probabilities(
    states: &[types::StateD],
    projector: &types::StateD,
    precision: u16,
) -> Vec<f64> {
    states
        .iter()
        .map(|rho| round_with_precision((rho * projector).trace().re, precision))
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
