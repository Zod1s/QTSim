pub(crate) mod bloch;
pub(crate) mod checks;
pub(crate) mod consts;
pub(crate) mod errors;
pub(crate) mod quantum;
pub(crate) mod random;
pub(crate) mod types;

pub(crate) use nalgebra as na;
use nalgebra::ComplexField;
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

pub fn sum_arrays_in_place(array1: &mut Vec<f64>, array2: &[f64]) {
    *array1 = array1
        .iter()
        .zip(array2)
        .map(|(x, y)| x + y)
        .collect::<Vec<f64>>();
}

#[inline(always)]
pub fn time_average(array: &[f64], n: u64) -> Vec<f64> {
    array.iter().map(|f| f / n as f64).collect::<Vec<f64>>()
}

#[inline(always)]
pub fn clean_up_python() {
    eprintln!("{:?}", Command::new("rm").arg("./Images/*.log").output());
    eprintln!("{:?}", Command::new("rm").arg("./Images/*.py").output());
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

/// Returns e_i \in \C^\len
pub fn ith_basis(i: usize, len: usize) -> types::Vector<na::Dyn> {
    types::Vector::<na::Dyn>::from_fn(len, |j, _| {
        if j == i {
            na::Complex::ONE
        } else {
            na::Complex::ZERO
        }
    })
}

pub fn tensor_swap(r: usize, m: usize) -> types::Operator<na::Dyn> {
    (0..r)
        .map(|i| {
            (0..m)
                .map(|j| {
                    (ith_basis(i, r) * ith_basis(j, m).transpose())
                        .kronecker(&(ith_basis(j, m) * ith_basis(i, r).transpose()))
                })
                .sum::<types::Operator<na::Dyn>>()
        })
        .sum()
}

pub fn multi_kron(operators: &[types::Operator<na::Dyn>]) -> types::Operator<na::Dyn> {
    assert!(operators.len() > 0);
    if operators.len() == 1 {
        operators[0].to_owned()
    } else {
        let mut operator = operators[0].to_owned();

        for i in 1..operators.len() {
            operator = operator.kronecker(&operators[i]);
        }

        operator
    }
}

pub fn ith_operator<D>(
    operator: &types::Operator<D>,
    i: usize,
    n: usize,
) -> types::Operator<na::Dyn>
where
    D: na::Dim,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    let d = operator.nrows();

    assert!(i < n);
    let generic_operator = operator
        .generic_view((0, 0), (na::Dyn(d), na::Dyn(d)))
        .clone_owned();

    if n == 1 {
        generic_operator
    } else {
        let mut list = Vec::new();
        let identity = types::Operator::<na::Dyn>::identity(d, d);
        for _ in 0..i {
            list.push(identity.clone());
        }
        list.push(generic_operator);

        for _ in i..n - 1 {
            list.push(identity.clone());
        }

        multi_kron(&list)
    }
}

pub fn to_2darray(operator: &types::ROperatorD) -> Vec<Vec<f64>> {
    let shape = operator.shape();

    let mut vector = Vec::new();

    for i in 0..shape.0 {
        let mut tempvector = Vec::new();
        for j in 0..shape.1 {
            tempvector.push(operator[(i, j)]);
        }
        vector.push(tempvector);
    }

    vector
}

pub fn to_2darray_complex(operator: &types::OperatorD) -> Vec<Vec<f64>> {
    let shape = operator.shape();

    let mut vector = Vec::new();

    for i in 0..shape.0 {
        let mut tempvector = Vec::new();
        for j in 0..shape.1 {
            tempvector.push(operator[(i, j)].norm());
        }
        vector.push(tempvector);
    }

    vector
}

pub fn plot_matrix(plot: &mut plotpy::Plot, operator: &types::OperatorD) {
    let mut img = plotpy::Image::new();
    img.draw(&to_2darray_complex(&operator));
    plot.add(&img);
}

pub fn plot_real_matrix(plot: &mut plotpy::Plot, operator: &types::ROperatorD) {
    let mut img = plotpy::Image::new();
    img.draw(&to_2darray(&operator));
    plot.add(&img);
}
