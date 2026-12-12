use crate::errors;
use crate::types;
use crate::utils;
use nalgebra as na;

pub fn check_hermiticity<D>(op: &types::Operator<D>) -> types::SolverResult<()>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    if op == &op.adjoint() {
        Ok(())
    } else {
        Err(errors::SolverError::NotHermitian)
    }
}

pub fn check_positivity<D>(op: &types::Operator<D>) -> types::SolverResult<()>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    check_hermiticity(op)?;
    if op.symmetric_eigenvalues().iter().all(|&e| e >= 0.) {
        Ok(())
    } else {
        Err(errors::SolverError::NotPositiveSemidefinite)
    }
}

pub fn check_state<D>(state: &types::State<D>) -> types::SolverResult<()>
where
    D: na::Dim + na::DimName + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    // if we know that the operator is positive semidefinite, surely the diagonal
    // is real, otherwise it would not be hermitian
    check_positivity(state)?;
    if state.trace().re == 1. {
        Ok(())
    } else {
        Err(errors::SolverError::NotUnitTrace(state.trace().re))
    }
}

pub fn check_qubit_feeback(
    h: &types::QubitOperator,
    l: &types::QubitOperator,
    f: &types::QubitOperator,
) {
    let rhod = na::Matrix2::new(0., 0., 0., 1.).cast::<na::Complex<f64>>();
    let comm_check = utils::commutator(&rhod, &(l + l.adjoint()));
    let lif = l - f * na::Complex::I;
    let htot = h + (f * l + l.adjoint() * f).scale(0.5);
    let ham_check = htot[(1, 0)] * na::Complex::I - 0.5 * lif[(1, 1)].conj() * lif[(1, 0)];

    println!("[rhod, L + L^\\dag] = {}", comm_check);
    println!("L - iF: {}", lif);
    println!("H + 0.5(FL + L^\\dag F): {}", htot);

    println!("lp: {}", lif[(1, 0)]);
    println!("lq: {}", lif[(0, 1)]);
    println!("ihp - 0.5 * ls^\\dag lp: {}", ham_check);

    let feed = lif[(1, 0)] != na::Complex::ZERO
        && lif[(0, 1)] == na::Complex::ZERO
        && ham_check == na::Complex::ZERO
        && comm_check != types::QubitOperator::zeros();

    println!("Valid feedback: {feed}")
}
