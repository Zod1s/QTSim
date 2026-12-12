use crate::consts;
use crate::errors;
use crate::types;
use nalgebra as na;

pub fn to_bloch(rho: &types::QubitState) -> types::SolverResult<types::BlochVector> {
    let bloch = na::vector![
        2. * rho[(0, 1)].re,
        2. * rho[(1, 0)].im,
        (rho[(0, 0)] - rho[(1, 1)]).re,
    ];
    if bloch.norm() > 1. {
        Err(errors::SolverError::BlochNormError(bloch.norm()))
    } else {
        Ok(bloch)
    }
}

pub fn to_bloch_unchecked(rho: &types::QubitState) -> types::BlochVector {
    let bloch = na::vector![
        2. * rho[(0, 1)].re,
        2. * rho[(1, 0)].im,
        (rho[(0, 0)] - rho[(1, 1)]).re,
    ];
    bloch
}

pub fn from_bloch(bloch: &types::BlochVector) -> types::SolverResult<types::QubitState> {
    if bloch.norm() > 1. {
        Err(errors::SolverError::BlochNormError(bloch.norm()))
    } else {
        Ok((types::QubitOperator::identity()
            + consts::PAULI_X.scale(bloch[0])
            + consts::PAULI_Y.scale(bloch[1])
            + consts::PAULI_Z.scale(bloch[2]))
        .scale(0.5))
    }
}

pub fn from_bloch_unchecked(bloch: &types::BlochVector) -> types::QubitState {
    (types::QubitOperator::identity()
        + consts::PAULI_X.scale(bloch[0])
        + consts::PAULI_Y.scale(bloch[1])
        + consts::PAULI_Z.scale(bloch[2]))
    .scale(0.5)
}
