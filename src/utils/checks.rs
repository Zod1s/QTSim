use crate::bloch;
use crate::errors;
use crate::types;
use crate::utils;
use nalgebra as na;
use nalgebra::ComplexField;

pub fn check_dimensions<D>(op: &types::Operator<D>) -> types::SolverResult<()>
where
    D: na::Dim,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    if op.nrows() == op.ncols() {
        Ok(())
    } else {
        Err(errors::SolverError::NotSquareError(op.nrows(), op.ncols()))
    }
}

pub fn check_hermiticity<D>(op: &types::Operator<D>) -> types::SolverResult<()>
where
    D: na::Dim + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    if (op - &op.adjoint()).iter().any(|x| x.abs() > 1e-12) {
        Err(errors::SolverError::NotHermitian)
    } else {
        Ok(())
    }
}

pub fn check_positivity<D>(op: &types::Operator<D>) -> types::SolverResult<()>
where
    D: na::Dim + na::DimSub<na::U1>,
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
    D: na::Dim + na::DimSub<na::U1>,
    na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<<D as na::DimSub<na::U1>>::Output>,
{
    // if we know that the operator is positive semidefinite, surely the diagonal
    // is real, otherwise it would not be hermitian
    check_positivity(state)?;
    if (state.trace().re - 1.).abs() < 1e-12 {
        Ok(())
    } else {
        Err(errors::SolverError::NotUnitTrace(state.trace().re))
    }
}

pub fn check_qubit_feeback(h: &types::OperatorD, l: &types::OperatorD, f: &types::OperatorD) {
    bloch::assertblochoperator(h);
    bloch::assertblochoperator(l);
    bloch::assertblochoperator(f);
    let rhod = na::dmatrix![0., 0.; 0., 1.].cast();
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
        && comm_check != types::OperatorD::zeros(2, 2);

    println!("Valid feedback: {feed}")
}
