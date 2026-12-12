pub(crate) mod commutant;
pub(crate) mod wedderburn;

use crate::utils::*;
use nalgebra as na;

pub fn nullspace(
    matrix: &na::OMatrix<na::Complex<f64>, na::Dyn, na::Dyn>,
    tol: f64,
) -> Vec<na::OVector<na::Complex<f64>, na::Dyn>>
where
{
    let mut nullbasis = Vec::new();
    let svd = matrix.clone().svd(false, true);
    let rank = svd.rank(tol);
    let v_t = svd.v_t.unwrap().adjoint();
    let cols = v_t.ncols();
    let cols = v_t.columns(rank, cols - rank);

    for col in cols.column_iter() {
        nullbasis.push(col.clone_owned())
    }

    nullbasis
}

pub fn inner<D>(u: &types::Operator<D>, v: &types::Operator<D>) -> f64
where
    D: na::Dim,
    D: na::DimName,
    // na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    (u.adjoint() * v).trace().re
}

pub fn projection<D>(u: &types::Operator<D>, v: &types::Operator<D>) -> types::Operator<D>
where
    D: na::Dim,
    D: na::DimName,
    // na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    if inner(u, v) < 1e-12 {
        types::Operator::<D>::zeros()
    } else {
        u.clone_owned().scale(inner(u, v) / inner(u, u))
    }
}

pub fn is_in_operator_space<D>(
    vec: &types::Operator<D>,
    base: &[&types::Operator<D>],
    tol: f64,
) -> bool
where
    D: na::Dim,
    D: na::DimName,
    // na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    let mut u = vec.clone_owned();

    for b in base {
        u -= projection(&u, b);
    }
    return u.norm() < tol;
}

pub fn mult_vectorise<D>(operators: &[&types::Operator<D>]) -> Vec<types::Operator<na::Dyn>>
where
    D: na::Dim,
    D: na::DimName,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    <na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>>:
        na::ReshapableStorage<na::Complex<f64>, D, D, na::Dyn, na::Dyn>,
    <<na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>> as na::ReshapableStorage<na::Complex<f64>, D, D,na::Dyn,na::Dyn>>::Output: na::Storage<na::Complex<f64>,na::Dyn,na::Dyn>,
{
    assert!(operators.len() > 0);
    let mut vec = Vec::new();
    let d = operators[0].nrows();
    let d2 = d.pow(2);

    for &operator in operators {
        let vect = types::Operator::<na::Dyn>::from_fn(d2, 1, |i, j| operator[(i % d, i / d)]);
        vec.push(vect);
    }

    vec
}

pub fn orthonormal_base<D>(operators: &[&types::Operator<D>]) -> Vec<types::Operator<D>>
where
    D: na::Dim,
    D: na::DimName,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    <na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>>:
        na::ReshapableStorage<na::Complex<f64>, D, D, na::Dyn, na::Dyn>,
    <<na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>> as na::ReshapableStorage<na::Complex<f64>, D, D,na::Dyn,na::Dyn>>::Output: na::Storage<na::Complex<f64>,na::Dyn,na::Dyn>,
{
    let bigmatrix = types::Operator::<na::Dyn>::from_columns(operators);

    panic!("")
}

pub fn find_orthonormal_base<D>(operators: &[&types::Operator<D>]) -> Vec<types::Operator<D>>
where
    D: na::Dim,
    D: na::DimName,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    todo!("")
}

pub fn star_algebra<D>(algebra: &[&types::Operator<D>], max_iter: usize) -> Vec<types::Operator<D>>
where
    D: na::Dim,
    D: na::DimName,
    // na::DefaultAllocator: na::allocator::Allocator<D>,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
{
    todo!("")
}


pub fn center<D>(algebra: &[&types::Operator<D>], tol: f64) -> Vec<types::Operator<D>>
where
    D: na::Dim,
    D: na::DimName,
    na::DefaultAllocator: na::allocator::Allocator<D, D>,
    <na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>>:
        na::ReshapableStorage<na::Complex<f64>, D, D, na::Dyn, na::Dyn>,
    <<na::DefaultAllocator as na::allocator::Allocator<D, D>>::Buffer<na::Complex<f64>> as na::ReshapableStorage<na::Complex<f64>, D, D,na::Dyn,na::Dyn>>::Output: na::Storage<na::Complex<f64>,na::Dyn,na::Dyn>,
{
    if commutant::is_commutative(algebra) {
        return algebra.iter().map(|mat| mat.clone_owned()).collect();
    }

    let d = algebra.len();
    let n = algebra[0].nrows();
    let n2 = n.pow(2);

    let mut c = na::OMatrix::<na::Complex<f64>, na::Dyn, na::Dyn>::zeros(n2 * d, d);

    for (i, mat_i) in algebra.iter().enumerate() {
        let mut phi_i = na::OMatrix::<na::Complex<f64>, na::Dyn, na::Dyn>::zeros(n2, d);
        for (j, mat_j) in algebra.iter().enumerate() {
            let c_ij = (*mat_i * *mat_j - *mat_j * *mat_i).reshape_generic(na::Dyn(n2), na::Dyn(1));
            let mut col = phi_i.column_mut(j);
            types::Operator::<na::Dyn>::zeros(n2, 1).add_to(&c_ij, &mut col);
        }
        let mut c_view = c.view_mut((i * n2, 0), (n2, d));
        types::Operator::<na::Dyn>::zeros(n2, d).add_to(&phi_i, &mut c_view);
    }

    let c = c.view((0, 0), (n2 * d / 2, d)).clone_owned();
    let kernel = nullspace(&c, f64::EPSILON * (d as f64));
    assert!(kernel.len() > 0);
    let kernelshape = (d, kernel.len());

    let mut z = Vec::new();

    if is_in_operator_space(&types::Operator::<D>::identity(), algebra, 1e-12) {
        z.push(types::Operator::<D>::identity());
    }

    for i in 0..kernelshape.1 {
        let mut temp = types::Operator::<D>::zeros();

        for j in 0..d {
            temp += algebra[i] * kernel[j][i];
        }
        z.push(temp);
    }

    z
}
