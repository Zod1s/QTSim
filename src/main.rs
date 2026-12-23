#![allow(unused)]

mod algebra;
mod dataplots;
mod examples;
mod plots;
mod solver;
mod systems;
mod utils;

// TODO Consider using na::linalg for the decompositions, should be much faster
use crate::algebra::{commutant, vector_projection, wedderburn};
use crate::utils::*;
use num_cpus;
use rand_distr::num_traits::ToPrimitive;
use rayon::prelude::*;
use std::str::FromStr;

const NUMTHREADS: usize = 8;

fn main() {
    // rayon::ThreadPoolBuilder::new()
    //     .num_threads(NUMTHREADS.min(num_cpus::get()).max(1))
    //     .build_global()
    //     .expect("Could not create threadpool");

    let n = 3;
    let p = 1;
    let j = vec![1., 1., 1.];
    let d = vec![0.3, 0.3, 0.3];
    let h = vec![0.2, 0.2, 0.2, 0.2];
    let gamma = 1.0_f64;
    let epsilon = 0.25;
    let g = [1. + epsilon, 1., 1. - epsilon];

    let sigma_xs = (0..n)
        .map(|i| ith_operator(&consts::PAULI_X, i, n))
        .collect::<Vec<types::Operator<na::Dyn>>>();
    let sigma_ys = (0..n)
        .map(|i| ith_operator(&consts::PAULI_Y, i, n))
        .collect::<Vec<types::Operator<na::Dyn>>>();
    let sigma_zs = (0..n)
        .map(|i| ith_operator(&consts::PAULI_Z, i, n))
        .collect::<Vec<types::Operator<na::Dyn>>>();

    let ham = (0..n - 1)
        .map(|i| {
            (&sigma_xs[i] * &sigma_xs[i + 1] + &sigma_ys[i] * &sigma_ys[i + 1]).scale(j[i])
                + (&sigma_zs[i] * &sigma_zs[i + 1]).scale(d[i])
        })
        .sum::<types::Operator<na::Dyn>>()
        + (0..n)
            .map(|i| sigma_zs[i].scale(h[i]))
            .sum::<types::Operator<na::Dyn>>();
    let l = (0..n)
        .map(|i| sigma_zs[i].scale(g[i]))
        .sum::<types::Operator<na::Dyn>>()
        .scale(gamma.sqrt());

    let algebrabase = vec![ham.clone(), l.clone(), l.adjoint()];
    let algebrabase2 = vec![ham.clone(), l.adjoint() + &l];

    let commutant = commutant::commutant(&algebrabase);
    let wedderburn = wedderburn::decomposition(&commutant);

    let u = wedderburn.0;
    println!("{u:.4}");
    println!("{:?}", wedderburn.1);

    let mut plot = plotpy::Plot::new();
    plot_matrix(&mut plot, &u);
    plot.show("./Images/temp.png");

    // let s = 3.;
    //
    // let ham = ham - (&l - l.adjoint()).scale(s / 2.) * na::Complex::I;
    // let l = l + types::Operator::<na::Dyn>::identity(8, 8).scale(s);

    // let mut buffer = Vec::new();
    // let ufile = std::fs::read_to_string("u.csv").unwrap();
    //
    // for line in ufile.lines() {
    //     for datum in line.split_terminator(",") {
    //         buffer.push(na::Complex::<f64>::from_str(datum.trim()).unwrap());
    //     }
    // }
    //
    // let u = types::Operator::<na::Dyn>::from_row_slice(
    //     2_usize.pow(n as u32),
    //     2_usize.pow(n as u32),
    //     &buffer,
    // );
    //
    //
    // let algebrabasechange = algebrabase2
    //     .iter()
    //     .map(|a| u.adjoint() * a * &u)
    //     .collect::<Vec<types::Operator<na::Dyn>>>();
    //
    // let projectors = vec![
    //     types::Operator::<na::Dyn>::from_diagonal(
    //         &na::dvector![1., 1., 1., 0., 0., 0., 0., 0.].cast(),
    //     ),
    //     types::Operator::<na::Dyn>::from_diagonal(
    //         &na::dvector![0., 0., 0., 1., 1., 1., 0., 0.].cast(),
    //     ),
    //     types::Operator::<na::Dyn>::from_diagonal(
    //         &na::dvector![0., 0., 0., 0., 0., 0., 1., 0.].cast(),
    //     ),
    //     types::Operator::<na::Dyn>::from_diagonal(
    //         &na::dvector![0., 0., 0., 0., 0., 0., 0., 1.].cast(),
    //     ),
    // ];
    //
    // let x0 = random::random_pure_state(8, Some(0));
    // let final_time: f64 = 10.;
    // let dt = 0.0001;
    // let t_out = (0..((final_time / dt).ceil()).to_usize().unwrap() + 1)
    //     .map(|n| (n as f64) * dt)
    //     .collect::<Vec<f64>>();
    // let num_tries = 20;
    //
    // let vc = (0..num_tries)
    //     .into_par_iter()
    //     .fold_with(vec![0.; t_out.len()], |mut v: Vec<f64>, i| {
    //         let mut system = systems::jse::JSE::new(
    //             algebra::change_basis(&ham, &u),
    //             algebra::change_basis(&l, &u),
    //             1.,
    //             Some(i),
    //         );
    //
    //         let mut temp_vc = vec![0.; t_out.len()];
    //
    //         let mut solver =
    //             solver::StochasticSolver::new(&mut system, 0.0, x0.clone(), final_time, dt);
    //         solver.integrate();
    //
    //         let rho_out = solver.state_out();
    //
    //         let observations = projectors
    //             .iter()
    //             .map(|p| {
    //                 rho_out
    //                     .iter()
    //                     .map(|rho| (p * rho).trace().re)
    //                     .collect::<Vec<f64>>()
    //             })
    //             .collect::<Vec<Vec<f64>>>();
    //
    //         for i in 0..observations.len() {
    //             for j in 0..observations.len() {
    //                 if i != j {
    //                     temp_vc = sum_arrays(
    //                         &temp_vc,
    //                         &observations[i]
    //                             .iter()
    //                             .zip(&observations[j])
    //                             .map(|(oi, oj)| (oi * oj).sqrt())
    //                             .collect::<Vec<f64>>(),
    //                     );
    //                 }
    //             }
    //         }
    //
    //         sum_arrays(&v, &temp_vc)
    //     })
    //     .reduce(
    //         || vec![0.; t_out.len()],
    //         |mut v: Vec<f64>, b: Vec<f64>| sum_arrays(&v, &b),
    //     );
    //
    // let vc = vc.iter().map(|v| v / num_tries as f64).collect();
    //
    // let mut plot = plotpy::Plot::new();
    // plot.extra("plt.rcParams.update({\"text.usetex\": True, \"font.family\": \"Helvetica\", \"font.size\": 14})\n")
    //     .extra("plt.rcParams['figure.constrained_layout.use'] = True\n")
    //     .set_figure_size_inches(7., 4.).set_log_y(true);
    //
    // let mut curve = plotpy::Curve::new();
    // curve.draw(&t_out, &vc);
    // plot.add(&curve);
    //
    // let rate = 1.0_f64.powi(2) / 2.;
    // let mut expcurve = plotpy::Curve::new();
    // let exp = t_out.iter().map(|t| (-rate * t).exp() * vc[0]).collect();
    // expcurve.draw(&t_out, &exp);
    // plot.add(&expcurve);
    //
    // plot.show("./Images/temp.png");
}
