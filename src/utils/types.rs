use crate::errors;
use nalgebra as na;
use std::{
    num::ParseIntError,
    ops::{Add, Mul, Sub},
};

pub(crate) type TMul<T> = <T as Mul>::Output;

pub(crate) type Operator<D> = na::OMatrix<na::Complex<f64>, D, D>;
pub(crate) type Matrix<R, C> = na::OMatrix<na::Complex<f64>, R, C>;
pub(crate) type Vector<D> = na::OMatrix<na::Complex<f64>, D, na::Const<1>>;
pub(crate) type State<D> = Operator<D>;
pub(crate) type SolverResult<T> = Result<T, errors::SolverError>;
pub(crate) type BlochVector = na::SVector<f64, 3>;
pub(crate) type QubitState = State<na::Const<2>>;
pub(crate) type QubitOperator = Operator<na::Const<2>>;
