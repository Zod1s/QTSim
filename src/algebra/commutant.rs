use nalgebra::ComplexField;
use std::ops::Mul;
use typenum;

use crate::algebra;
use crate::utils::*;

pub fn commutant<D>(mats: &[&types::Operator<D>]) -> Vec<types::Operator<D>>
where
    D: na::Dim,
    D: na::DimName,
    na::DefaultAllocator: nalgebra::allocator::Allocator<D, D>,
    na::DefaultAllocator: na::allocator::Allocator<D>,
{
    let len = mats.len();
    assert!(len > 0);
    let baseshape = mats[0].nrows();
    let d2 = baseshape.pow(2);
    let d3 = len * d2;
    let one = types::Operator::<na::Dyn>::identity(baseshape, baseshape);
    let commutator_vectorised = mats
        .iter()
        .map(|a| one.kronecker(a) - a.transpose().kronecker(&one));

    let mut vcatmatrix = na::OMatrix::<na::Complex<f64>, na::Dyn, na::Dyn>::zeros(d3, d2);

    for (i, mat) in commutator_vectorised.enumerate() {
        let mut rows = vcatmatrix.rows_mut(i * d2, d2);
        types::Operator::<na::Dyn>::zeros(d2, d2).add_to(&mat, &mut rows);
    }

    algebra::nullspace(&vcatmatrix, f64::EPSILON * (d2 as f64))
        .iter()
        .map(|col| types::Operator::<D>::from_fn(|i, j| col[(i + j * baseshape)]))
        .collect()
}

pub fn is_commutative<D>(mats: &[&types::Operator<D>]) -> bool
where
    D: na::Dim,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    let mut flag = true;

    for mat1 in mats {
        for mat2 in mats {
            if commutator(*mat1, *mat2).iter().any(|x| x.abs() > 1e-12) {
                flag = false;
            }
        }
    }

    flag
}
