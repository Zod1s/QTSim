use nalgebra::ComplexField;

use crate::algebra;
use crate::random;
use crate::types;
use crate::utils;
use crate::utils::*;

pub fn simple_decomposition(
    algebra: &[types::Operator<na::Dyn>],
) -> (types::Operator<na::Dyn>, Vec<usize>) {
    assert!(algebra.len() > 0);
    let dimension = algebra[0].nrows();
    let random_element = random::sample_space(algebra, None);
    let hermitian_random_element = &random_element * random_element.adjoint();

    let eigsval = hermitian_random_element.symmetric_eigen();
    let identity = types::Operator::<na::Dyn>::identity(dimension, dimension);

    if (&eigsval.eigenvectors * eigsval.eigenvectors.adjoint() - identity)
        .iter()
        .any(|x| x.abs() > 1e-12)
    {
        println!("Attention! Numerical approximation error, non orthogonal matrix")
    }

    let mut q = types::Operator::<na::Dyn>::zeros(dimension, dimension);

    let mut non_repeating_eigenvalues = eigsval
        .eigenvalues
        .map(|e| round_with_precision(e, 12))
        .clone()
        .as_slice()
        .to_owned();
    non_repeating_eigenvalues.sort_by(f64::total_cmp);
    non_repeating_eigenvalues.dedup();

    let mut multiplicities = Vec::new();
    let mut indices = Vec::new();

    for v_i in non_repeating_eigenvalues.iter() {
        indices.push(
            eigsval
                .eigenvalues
                .iter()
                .enumerate()
                .filter_map(|(index, &v)| ((v - v_i).abs() < 1e-10).then(|| index))
                .collect::<Vec<usize>>(),
        );

        multiplicities.push(indices[indices.len() - 1].len());
    }

    let mut sorted_indices = (0..multiplicities.len()).collect::<Vec<usize>>();

    sorted_indices.sort_by_key(|&i| multiplicities[i]);

    let mut temp_eigs = Vec::new();

    for i in sorted_indices.iter().rev() {
        temp_eigs.push(non_repeating_eigenvalues[*i]);
    }

    non_repeating_eigenvalues = temp_eigs;

    let mut last_index = 0;

    for (i, v_i) in non_repeating_eigenvalues.iter().enumerate() {
        for (i, index) in indices[i].iter().enumerate() {
            types::Vector::<na::Dyn>::zeros(dimension).add_to(
                &eigsval.eigenvectors.column(*index),
                &mut q.column_mut(last_index + i),
            );
        }
        last_index += multiplicities[i];
    }

    (q, multiplicities)
}

pub fn divide_simple_algebras(
    algebra: &[types::Operator<na::Dyn>],
    q: &types::Operator<na::Dyn>,
    dimension_list: Vec<usize>,
) -> Vec<Vec<types::Operator<na::Dyn>>> {
    let mut simple_algebras = Vec::new();

    let mut last_dimension = 0;

    for d in dimension_list.iter() {
        let mut temp = Vec::new();

        for b in algebra {
            let new_b = q.adjoint() * b * q;
            temp.push(
                new_b
                    .view((last_dimension, last_dimension), (*d, *d))
                    .clone_owned(),
            );
        }

        simple_algebras.push(algebra::gramschmidt(&temp, false));
        last_dimension += d;
    }

    simple_algebras
}

pub fn basic_decomposition(
    basis: &[types::Operator<na::Dyn>],
    max_iter: usize,
    block_diagonal: bool,
) -> (types::Operator<na::Dyn>, Vec<usize>) {
    assert!(basis.len() > 0);
    let d = basis[0].nrows();
    let identity = types::Operator::<na::Dyn>::identity(d, d);

    let mut t = 0;
    let mut s = 0;
    let mut n = d;

    let mut random_element = types::Operator::<na::Dyn>::zeros(d, d);

    let mut w = random_element.clone();

    let mut non_repeating_eigenvalues = Vec::new();
    let mut indices = Vec::new();
    let mut eigenvalues = na::OVector::<f64, na::Dyn>::zeros(d);
    let mut eigenvectors = random_element.clone();

    if basis.len() == 1 {
        if basis[0] == random_element {
            return (identity, vec![n, 0]);
        }
    }

    for i in 0..max_iter {
        indices = Vec::new();
        random_element = random::sample_space(basis, None);
        random_element = &random_element * random_element.adjoint();

        let eigsval = random_element.symmetric_eigen();

        if (&eigsval.eigenvectors * eigsval.eigenvectors.adjoint() - &identity)
            .iter()
            .any(|x| x.abs() > 1e-12)
        {
            println!("Attention! Numerical approximation error, non orthogonal matrix")
        }

        non_repeating_eigenvalues = eigsval
            .eigenvalues
            .map(|e| round_with_precision(e, 12))
            .clone()
            .as_slice()
            .to_owned();
        non_repeating_eigenvalues.sort_by(f64::total_cmp);
        non_repeating_eigenvalues.dedup();

        for v_i in non_repeating_eigenvalues.iter() {
            indices.push(
                eigsval
                    .eigenvalues
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &v)| ((v - v_i).abs() < 1e-10).then(|| index))
                    .collect::<Vec<usize>>(),
            );
        }

        s = non_repeating_eigenvalues.len();
        t = n / s;

        eigenvalues = eigsval.eigenvalues.clone();
        eigenvectors = eigsval.eigenvectors.clone();

        if s * t == n {
            break;
        }
    }

    if t == 1 {
        return (identity, vec![s, t]);
    }

    let mut q = types::Operator::<na::Dyn>::zeros(d, d);

    let mut last_index = 0;

    for (i, v_i) in non_repeating_eigenvalues.iter().enumerate() {
        for (i, index) in indices[i].iter().enumerate() {
            types::Vector::<na::Dyn>::zeros(d).add_to(
                &eigenvectors.column(*index),
                &mut q.column_mut(last_index + i),
            );
        }
        last_index += indices[i].len();
    }

    let new_random_element = q.adjoint() * random::sample_space(basis, None) * &q;

    let mut blocks = Vec::new();
    let mut i = 0;

    for j in 0..s {
        let block = new_random_element
            .view((i * t, j * t), ((i + 1) * t, (j + 1) * t))
            .clone_owned();

        let averaged = block.scale(1. / (&block * block.adjoint()).diagonal().mean().re.sqrt());

        blocks.push(averaged);
    }

    let mut q_prime = types::Operator::<na::Dyn>::zeros(d, d);

    for i in 0..s {
        q_prime += types::Operator::<na::Dyn>::from_diagonal(&utils::ith_basis(i, s))
            .kronecker(&blocks[i].adjoint());
    }

    if (&q_prime * q_prime.adjoint() - identity)
        .iter()
        .any(|x| x.abs() > 1e-12)
    {
        println!("Attention! Numerical approximation error, non orthogonal matrix")
    }

    let p = if block_diagonal {
        utils::tensor_swap(s, t)
    } else {
        types::Operator::<na::Dyn>::identity(n, n)
    };

    (&q * &q_prime * &p, vec![s, t])
}

pub fn decompose_simple_algebras(
    simple_algebras: &[Vec<types::Operator<na::Dyn>>],
    block_diagonal: bool,
) -> (types::Operator<na::Dyn>, Vec<Vec<usize>>) {
    let k = simple_algebras.len();
    assert!(k > 0);
    let mut qs = Vec::new();
    let mut dimension_list = Vec::new();
    let mut n = 0;

    for basic_basis in simple_algebras {
        let (q, dims) = basic_decomposition(basic_basis, 100, block_diagonal);

        if dims[1] == 0 {
            n += dims[0];
        } else {
            n += dims[0] * dims[1];
        }
        qs.push(q);
        dimension_list.push(dims);
    }

    let mut q_prime = types::Operator::<na::Dyn>::zeros(n, n);
    let mut last_dimension = 0;

    // There is an error in this loop, sometimes qs[i] is not m \times m
    for i in 0..k {
        let m = if dimension_list[i][1] == 0 {
            dimension_list[i][0]
        } else {
            dimension_list[i][0] * dimension_list[i][1]
        };
        types::Operator::<na::Dyn>::zeros(m, m).add_to(
            &qs[i],
            &mut q_prime.view_mut((last_dimension, last_dimension), (m, m)),
        );
        last_dimension += m;
    }

    (q_prime, dimension_list)
}

pub fn decomposition(
    algebra: &[types::Operator<na::Dyn>],
) -> (types::Operator<na::Dyn>, Vec<Vec<usize>>) {
    let zen = algebra::center(algebra, 1e-12);
    println!("Center computed");

    let (q, dimension_list) = simple_decomposition(&zen);
    println!("Simple decomposition computed");
    let simple_algebras = divide_simple_algebras(algebra, &q, dimension_list);
    println!("Simple algebras computed");

    let (q_prime, dims) = decompose_simple_algebras(&simple_algebras, true);
    println!("Simple algebras decomposed");

    (&q_prime * q_prime.adjoint(), dims)
}
