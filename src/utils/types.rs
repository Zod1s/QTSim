use crate::errors;
use nalgebra as na;
use std::{
    num::ParseIntError,
    ops::{Add, Mul, Sub},
};

pub(crate) type TMul<T> = <T as Mul>::Output;

pub(crate) type Operator<D> = na::OMatrix<na::Complex<f64>, D, D>;
pub(crate) type Vector<D> = na::OVector<na::Complex<f64>, D>;
pub(crate) type State<D> = Operator<D>;
pub(crate) type OperatorD = na::OMatrix<na::Complex<f64>, na::Dyn, na::Dyn>;
pub(crate) type ROperatorD = na::OMatrix<f64, na::Dyn, na::Dyn>;
pub(crate) type VectorD = na::OVector<na::Complex<f64>, na::Dyn>;
pub(crate) type RVectorD = na::OVector<f64, na::Dyn>;
pub(crate) type StateD = Operator<na::Dyn>;
pub(crate) type SolverResult<T> = Result<T, errors::SolverError>;
