use crate::consts;
use crate::errors;
use crate::types;
use nalgebra as na;

pub fn assertblochoperator(rho: &types::StateD) {
    assert!(rho.shape() == (2, 2), "Non-qubit state found");
}

pub fn assertblochvector(v: &types::RVectorD) {
    assert!(v.shape() == (3, 1), "Non-Bloch vector found");
}

pub fn to_bloch(rho: &types::StateD) -> types::SolverResult<types::RVectorD> {
    assertblochoperator(rho);
    let bloch = na::dvector![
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

pub fn to_bloch_unchecked(rho: &types::StateD) -> types::RVectorD {
    assertblochoperator(rho);
    na::dvector![
        2. * rho[(0, 1)].re,
        2. * rho[(1, 0)].im,
        (rho[(0, 0)] - rho[(1, 1)]).re,
    ]
}

pub fn from_bloch(bloch: &types::RVectorD) -> types::SolverResult<types::StateD> {
    assertblochvector(bloch);
    if bloch.norm() > 1. {
        Err(errors::SolverError::BlochNormError(bloch.norm()))
    } else {
        Ok((types::StateD::identity(2, 2)
            + consts::paulix().scale(bloch[0])
            + consts::pauliy().scale(bloch[1])
            + consts::pauliz().scale(bloch[2]))
        .scale(0.5))
    }
}

pub fn from_bloch_unchecked(bloch: &types::RVectorD) -> types::StateD {
    assertblochvector(bloch);
    (types::StateD::identity(2, 2)
        + consts::paulix().scale(bloch[0])
        + consts::pauliy().scale(bloch[1])
        + consts::pauliz().scale(bloch[2]))
    .scale(0.5)
}
