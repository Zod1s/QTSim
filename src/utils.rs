pub(crate) mod bloch;
pub(crate) mod checks;
pub(crate) mod consts;
pub(crate) mod errors;
pub(crate) mod quantum;
pub(crate) mod random;
pub(crate) mod types;

pub(crate) use nalgebra as na;
use std::ops::{Add, Mul, Sub};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastSet {
    NotSet,
    LeGammaSet,
    GeGamma2Set,
}

pub fn commutator<'c, T>(a: &'c T, b: &'c T) -> <types::TMul<&'c T> as Sub>::Output
where
    &'c T: Mul,
    types::TMul<&'c T>: Sub,
{
    a * b - b * a
}

pub fn anticommutator<'c, T>(a: &'c T, b: &'c T) -> <types::TMul<&'c T> as Add>::Output
where
    &'c T: Mul,
    types::TMul<&'c T>: Add,
{
    a * b + b * a
}

pub fn kroneckerdelta<A: Eq>(x: &A, y: &A) -> f64 {
    if x == y {
        1.
    } else {
        0.
    }
}

pub fn sqrthm(rho: &types::Operator<na::Dyn>) -> types::Operator<na::Dyn> {
    let mut decomp = rho.clone().symmetric_eigen();
    decomp.eigenvalues = decomp
        .eigenvalues
        .map(|e| if e > consts::TOL { f64::sqrt(e) } else { 0. });
    decomp.recompose()
}

pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);

    let mid = v.len() / 2;
    if v.len() % 2 == 0 {
        (v[mid - 1] + v[mid]) / 2.
    } else {
        v[mid]
    }
}

#[inline(always)]
pub fn sum_arrays(array1: &[f64], array2: &[f64]) -> Vec<f64> {
    array1
        .iter()
        .zip(array2)
        .map(|(x, y)| x + y)
        .collect::<Vec<f64>>()
}

#[inline(always)]
pub fn time_average(array: &[f64], n: u64) -> Vec<f64> {
    array.iter().map(|f| f / n as f64).collect::<Vec<f64>>()
}

#[inline(always)]
pub fn clean_up_python() {
    Command::new("rm").arg("Images/*.log").output();
    Command::new("rm").arg("Images/*.py").output();
}

pub fn round_with_precision(value: f64, precision: u16) -> f64 {
    if value.is_infinite()
        || value.is_nan()
        || value.abs() >= (1_i64 << f64::MANTISSA_DIGITS) as f64
        || precision >= f64::DIGITS as u16
    {
        return value;
    }
    let offset = 10.0_f64.powi(precision.into());

    assert!(
        (value * offset).is_finite(),
        "{value} * {offset} is not finite!"
    );
    (value * offset).round() / offset
}

pub fn ith_basis(i: usize, len: usize) -> types::Vector<na::Dyn> {
    types::Vector::<na::Dyn>::from_fn(len, |j, _| {
        if j == i {
            na::Complex::ONE
        } else {
            na::Complex::ZERO
        }
    })
}

pub fn tensor_swap(m: usize, n: usize) -> types::Operator<na::Dyn> {
    (0..m)
        .zip((0..n))
        .map(|(i, j)| {
            (ith_basis(i, m) * ith_basis(j, n).transpose())
                .kronecker(&(ith_basis(j, n) * ith_basis(i, m).transpose()))
        })
        .sum()
}
