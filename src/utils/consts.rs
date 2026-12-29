use crate::types;
use nalgebra as na;

pub(crate) const TOL: f64 = 1e-10_f64;

pub(crate) const ZERO: na::Complex<f64> = na::Complex::ZERO;
pub(crate) const ONE: na::Complex<f64> = na::Complex::ONE;
pub(crate) const SQRT2: na::Complex<f64> = na::Complex::new(1. / std::f64::consts::SQRT_2, 0.);
pub(crate) const I: na::Complex<f64> = na::Complex::I;
pub(crate) const ISQRT2: na::Complex<f64> = na::Complex::new(0., 1. / std::f64::consts::SQRT_2);
pub(crate) const MONE: na::Complex<f64> = na::Complex::new(-1., 0.);
pub(crate) const MSQRT2: na::Complex<f64> = na::Complex::new(-1. / std::f64::consts::SQRT_2, 0.);
pub(crate) const MI: na::Complex<f64> = na::Complex::new(0., -1.);
pub(crate) const MISQRT2: na::Complex<f64> = na::Complex::new(0., -1. / std::f64::consts::SQRT_2);
pub(crate) const FRAC_1_SQRT_3: f64 = 0.577350269189625764509148780501957456_f64;

pub(crate) const PAULI_X: types::Operator<na::U2> = na::Matrix2::new(ZERO, ONE, ONE, ZERO);
pub(crate) const PAULI_Y: types::Operator<na::U2> = na::Matrix2::new(ZERO, MI, I, ZERO);
pub(crate) const PAULI_Z: types::Operator<na::U2> = na::Matrix2::new(ONE, ZERO, ZERO, MONE);
pub(crate) const PAULI_P: types::Operator<na::U2> = na::Matrix2::new(ZERO, ONE, ZERO, ZERO);
pub(crate) const PAULI_M: types::Operator<na::U2> = na::Matrix2::new(ZERO, ZERO, ONE, ZERO);

pub fn paulix() -> types::OperatorD {
    PAULI_X
        .generic_view((0, 0), (na::Dyn(2), na::Dyn(2)))
        .clone_owned()
}

pub fn pauliy() -> types::OperatorD {
    PAULI_Y
        .generic_view((0, 0), (na::Dyn(2), na::Dyn(2)))
        .clone_owned()
}

pub fn pauliz() -> types::OperatorD {
    PAULI_Z
        .generic_view((0, 0), (na::Dyn(2), na::Dyn(2)))
        .clone_owned()
}

pub fn paulip() -> types::OperatorD {
    PAULI_P
        .generic_view((0, 0), (na::Dyn(2), na::Dyn(2)))
        .clone_owned()
}

pub fn paulim() -> types::OperatorD {
    PAULI_M
        .generic_view((0, 0), (na::Dyn(2), na::Dyn(2)))
        .clone_owned()
}

pub(crate) const GELLMANN1: types::Operator<na::Const<3>> =
    na::Matrix3::new(ZERO, SQRT2, ZERO, SQRT2, ZERO, ZERO, ZERO, ZERO, ZERO);
pub(crate) const GELLMANN2: types::Operator<na::Const<3>> =
    na::Matrix3::new(ZERO, MISQRT2, ZERO, ISQRT2, ZERO, ZERO, ZERO, ZERO, ZERO);
pub(crate) const GELLMANN3: types::Operator<na::Const<3>> =
    na::Matrix3::new(SQRT2, ZERO, ZERO, ZERO, MSQRT2, ZERO, ZERO, ZERO, ZERO);
pub(crate) const GELLMANN4: types::Operator<na::Const<3>> =
    na::Matrix3::new(ZERO, ZERO, SQRT2, ZERO, ZERO, ZERO, SQRT2, ZERO, ZERO);
pub(crate) const GELLMANN5: types::Operator<na::Const<3>> =
    na::Matrix3::new(ZERO, ZERO, MISQRT2, ZERO, ZERO, ZERO, ISQRT2, ZERO, ZERO);
pub(crate) const GELLMANN6: types::Operator<na::Const<3>> =
    na::Matrix3::new(ZERO, ZERO, ZERO, ZERO, ZERO, SQRT2, ZERO, SQRT2, ZERO);
pub(crate) const GELLMANN7: types::Operator<na::Const<3>> =
    na::Matrix3::new(ZERO, ZERO, ZERO, ZERO, ZERO, MISQRT2, ZERO, ISQRT2, ZERO);
pub(crate) const GELLMANN8: types::Operator<na::Const<3>> = na::Matrix3::new(
    na::Complex::new(FRAC_1_SQRT_3 / std::f64::consts::SQRT_2, 0.),
    ZERO,
    ZERO,
    ZERO,
    na::Complex::new(FRAC_1_SQRT_3 / std::f64::consts::SQRT_2, 0.),
    ZERO,
    ZERO,
    ZERO,
    na::Complex::new(-FRAC_1_SQRT_3 * std::f64::consts::SQRT_2, 0.),
);

pub(crate) const PAULIS: [types::Operator<na::U2>; 3] = [PAULI_X, PAULI_Y, PAULI_Z];

pub(crate) const GELLMANNMATRICES: [types::Operator<na::Const<3>>; 8] = [
    GELLMANN1, GELLMANN2, GELLMANN3, GELLMANN4, GELLMANN5, GELLMANN6, GELLMANN7, GELLMANN8,
];
