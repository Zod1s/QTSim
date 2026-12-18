pub(crate) mod commutant;
pub(crate) mod wedderburn;

use crate::utils::*;
use nalgebra as na;

pub fn vectorise(operator: &types::Operator<na::Dyn>) -> types::Vector<na::Dyn> {
    let d = operator.nrows();
    let d2 = d.pow(2);

    types::Vector::<na::Dyn>::from_fn(d2, |i, _| operator[(i % d, i / d)])
}

pub fn mult_vectorise(operators: &[types::Operator<na::Dyn>]) -> Vec<types::Vector<na::Dyn>> {
    assert!(operators.len() > 0);
    let mut vec = Vec::new();

    for operator in operators {
        vec.push(vectorise(&operator));
    }

    vec
}

pub fn unvectorise(vector: &types::Vector<na::Dyn>) -> types::Operator<na::Dyn> {
    let d = vector.nrows();
    let sqrtd = (d as f64).sqrt() as usize;

    types::Operator::<na::Dyn>::from_fn(sqrtd, sqrtd, |i, j| vector[i + j * sqrtd])
}

pub fn mult_unvectorise(vectors: &[types::Vector<na::Dyn>]) -> Vec<types::Operator<na::Dyn>> {
    assert!(vectors.len() > 0);
    let mut vec = Vec::new();
    for vector in vectors {
        vec.push(unvectorise(vector));
    }

    vec
}

pub fn nullspace(matrix: &types::Operator<na::Dyn>) -> Vec<types::Vector<na::Dyn>> {
    let mut nullbasis = Vec::new();
    let matrixshape = matrix.shape();
    let svd = matrix.clone().svd(false, true);
    let tol = f64::EPSILON * (matrixshape.0.max(matrixshape.1) as f64) * svd.singular_values[0];
    let rank = svd.rank(tol);
    let v_t = svd.v_t.unwrap().adjoint();
    let cols = v_t.ncols();
    let cols = v_t.columns(rank, cols - rank);

    for col in cols.column_iter() {
        nullbasis.push(col.clone_owned())
    }

    nullbasis
}

pub fn vector_inner(u: &types::Vector<na::Dyn>, v: &types::Vector<na::Dyn>) -> f64 {
    (u.adjoint() * v).trace().re
}

pub fn matrix_inner(u: &types::Operator<na::Dyn>, v: &types::Operator<na::Dyn>) -> f64 {
    (u.adjoint() * v).trace().re
}

pub fn vector_projection(
    u: &types::Vector<na::Dyn>,
    v: &types::Vector<na::Dyn>,
) -> types::Vector<na::Dyn> {
    let ushape = u.nrows();
    if vector_inner(u, v) < 1e-12 {
        types::Vector::<na::Dyn>::zeros(ushape)
    } else {
        u.clone_owned()
            .scale(vector_inner(u, v) / vector_inner(u, u))
    }
}

pub fn matrix_projection(
    u: &types::Operator<na::Dyn>,
    v: &types::Operator<na::Dyn>,
) -> types::Operator<na::Dyn> {
    let ushape = u.nrows();
    if matrix_inner(u, v) < 1e-12 {
        types::Operator::<na::Dyn>::zeros(ushape, ushape)
    } else {
        u.clone_owned()
            .scale(matrix_inner(u, v) / matrix_inner(u, u))
    }
}

pub fn is_in_operator_space(
    vec: &types::Operator<na::Dyn>,
    base: &[types::Operator<na::Dyn>],
    tol: f64,
) -> bool {
    let mut u = vec.clone_owned();

    for b in base {
        u -= matrix_projection(&u, b);
    }
    return u.norm() < tol;
}

pub fn orthonormal_base(operators: &[types::Vector<na::Dyn>]) -> Vec<types::Vector<na::Dyn>> {
    let bigmatrix = types::Operator::<na::Dyn>::from_columns(operators);
    let bigmatrixshape = bigmatrix.shape();
    let svd = bigmatrix.svd(true, false);

    let rcond =
        f64::EPSILON * (bigmatrixshape.0.max(bigmatrixshape.1) as f64) * svd.singular_values[0];
    let rank = svd.rank(rcond);
    let mut basis = Vec::new();

    for column in svd.u.unwrap().column_iter() {
        basis.push(column.clone_owned())
    }

    basis
}

pub fn matrix_orthonormal_base(
    operators: &[types::Operator<na::Dyn>],
) -> Vec<types::Operator<na::Dyn>> {
    mult_unvectorise(&orthonormal_base(&mult_vectorise(operators)))
}

pub fn find_base_dimension(base: &[types::Operator<na::Dyn>]) -> usize {
    let bigmatrix = types::Operator::<na::Dyn>::from_columns(&mult_vectorise(base));
    let bigmatrixshape = bigmatrix.shape();

    let qr = bigmatrix.qr();

    qr.r()
        .rank(f64::EPSILON * (bigmatrixshape.0.max(bigmatrixshape.1) as f64))
}

pub fn star_algebra(
    algebra: &[types::Operator<na::Dyn>],
    max_iter: usize,
) -> Vec<types::Operator<na::Dyn>> {
    let mut staralgebra = Vec::new();

    algebra
        .to_vec()
        .append(&mut algebra.iter().map(|op| op.adjoint()).collect());
    staralgebra = matrix_orthonormal_base(&algebra);

    for i in 0..max_iter {
        let mut new_elements = Vec::new();

        for mat_1 in staralgebra.iter() {
            for mat_2 in staralgebra.iter() {
                new_elements.push(mat_1 * mat_2);
                new_elements.push(mat_2 * mat_1);
            }
        }
        new_elements.append(&mut new_elements.iter().map(|op| op.adjoint()).collect());
        let mut tempbase = staralgebra.clone();
        tempbase.append(&mut new_elements);
        if find_base_dimension(&staralgebra) == find_base_dimension(&tempbase) {
            break;
        } else {
            staralgebra = tempbase;
        }
    }

    staralgebra
}

pub fn center(algebra: &[types::Operator<na::Dyn>], tol: f64) -> Vec<types::Operator<na::Dyn>> {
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
            let c_ij = (mat_i * mat_j - mat_j * mat_i).reshape_generic(na::Dyn(n2), na::Dyn(1));
            let mut col = phi_i.column_mut(j);
            types::Vector::<na::Dyn>::zeros(n2).add_to(&c_ij, &mut col);
        }
        let mut c_view = c.view_mut((i * n2, 0), (n2, d));
        types::Operator::<na::Dyn>::zeros(n2, d).add_to(&phi_i, &mut c_view);
    }

    let c = c.view((0, 0), (n2 * d / 2, d)).clone_owned();
    let kernel = nullspace(&c);
    assert!(kernel.len() > 0);
    let kernelshape = (d, kernel.len());

    let mut z = Vec::new();

    if is_in_operator_space(&types::Operator::<na::Dyn>::identity(n, n), algebra, 1e-12) {
        z.push(types::Operator::<na::Dyn>::identity(n, n));
    }

    for i in 0..kernelshape.1 {
        let mut temp = types::Operator::<na::Dyn>::zeros(n, n);

        for j in 0..d {
            temp += algebra[i].clone() * kernel[j][i];
        }
        z.push(temp);
    }
    matrix_orthonormal_base(&star_algebra(&z, 100))
}

pub fn gramschmidt(
    vector_list: &[types::Operator<na::Dyn>],
    normalize: bool,
) -> Vec<types::Operator<na::Dyn>> {
    assert!(vector_list.len() > 0);

    let d = vector_list[0].nrows();

    let mut temp = Vec::new();
    for vector in vector_list.iter() {
        if vector.norm() > 1e-12 {
            temp.push(vector)
        }
    }

    if temp.len() == 0 {
        vec![types::Operator::<na::Dyn>::zeros(d, d)]
    } else {
        let vector_list = temp.clone();

        let mut new_basis = Vec::new();

        if normalize {
            new_basis.push(vector_list[0].normalize());
        } else {
            new_basis.push(vector_list[0].clone());
        }

        for v in vector_list {
            let mut u = v.clone();

            for b in &new_basis {
                u = &u - matrix_projection(&b, &u);
            }

            if u.norm() > 1e-12 {
                if normalize {
                    new_basis.push(u.normalize());
                } else {
                    new_basis.push(u);
                }
            }
        }

        new_basis
    }
}

pub fn change_basis(
    operator: &types::Operator<na::Dyn>,
    u: &types::Operator<na::Dyn>,
) -> types::Operator<na::Dyn> {
    u.adjoint() * operator * u
}
