#![allow(unused)]

mod algebra;
mod dataplots;
mod examples;
mod plots;
mod solver;
mod systems;
mod utils;

// TODO Consider using na::linalg for the decompositions, should be much faster
use crate::utils::*;
use num_cpus;
use polars::prelude::*;
use rand_distr::num_traits::ToPrimitive;
use rayon::prelude::*;
use std::fs::File;
use std::str::FromStr;

const NUMTHREADS: usize = 10;
fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(NUMTHREADS.min(num_cpus::get()).max(1))
        .build_global()
        .expect("Could not create threadpool");

    let n = 3;
    let dim = 2_usize.pow(n as u32);
    let p = 1;
    let j = vec![1., 1., 1.];
    let d = vec![0.3, 0.3, 0.3];
    let h = vec![0.2, 0.2, 0.2, 0.2];
    let gamma = 1.0_f64;
    let epsilon = 0.25;
    let g = [1. + epsilon, 1., 1. - epsilon];

    let scale_factor = 0.125;
    let simulator = systems::dsme::DSME::new;

    let sigma_xs = (0..n)
        .map(|i| ith_operator(&consts::PAULI_X, i, n))
        .collect::<Vec<types::OperatorD>>();
    let sigma_ys = (0..n)
        .map(|i| ith_operator(&consts::PAULI_Y, i, n))
        .collect::<Vec<types::OperatorD>>();
    let sigma_zs = (0..n)
        .map(|i| ith_operator(&consts::PAULI_Z, i, n))
        .collect::<Vec<types::OperatorD>>();

    let ham = (0..n - 1)
        .map(|i| {
            (&sigma_xs[i] * &sigma_xs[i + 1] + &sigma_ys[i] * &sigma_ys[i + 1]).scale(j[i])
                + (&sigma_zs[i] * &sigma_zs[i + 1]).scale(d[i])
        })
        .sum::<types::Operator<na::Dyn>>()
        + (0..n)
            .map(|i| sigma_zs[i].scale(h[i]))
            .sum::<types::OperatorD>();

    let l = (0..n)
        .map(|i| sigma_zs[i].scale(g[i]))
        .sum::<types::OperatorD>()
        .scale(gamma.sqrt());

    // let s = 3.;
    // let scale_factor = 0.5;
    // let simulator = systems::jsme::JSME::new;
    // let ham = ham - (&l - l.adjoint()).scale(s / 2.) * na::Complex::I;
    // let l = l + types::OperatorD::identity(dim, dim).scale(s);

    let algebrabase = vec![ham.clone(), l.clone(), l.adjoint()];
    let algebrabase2 = vec![ham.clone(), l.adjoint() + &l];
    // let algebrabase2 = vec![ham.clone(), &l * l.adjoint()];

    let commutant = algebra::commutant::commutant(&algebrabase);
    let wedderburn = algebra::wedderburn::decomposition(&commutant);

    let u = wedderburn.0;
    let dimensions = wedderburn.1;
    println!("{:?}", dimensions);

    let algebrabasechange = algebrabase2
        .iter()
        .map(|a| algebra::change_basis(a, &u))
        .collect::<Vec<types::Operator<na::Dyn>>>();

    let mut omegasdj = Vec::new();
    let mut offset = 0;

    for j in 0..dimensions.len() {
        let block =
            algebrabasechange[1].view((offset, offset), (dimensions[j][1], dimensions[j][1]));

        let eigenvalues = block.symmetric_eigenvalues();
        omegasdj.push((eigenvalues.min(), eigenvalues.max()));
        offset += dimensions[j][1];
    }

    let mut gapmatrix = types::ROperatorD::zeros(dimensions.len(), dimensions.len());

    for i in 0..dimensions.len() {
        for j in 0..dimensions.len() {
            if i != j {
                let diff1 = omegasdj[i].0 - omegasdj[j].1;
                let diff2 = omegasdj[i].1 - omegasdj[j].0;

                if diff1 * diff2 > 0. {
                    if diff1 > 0. {
                        gapmatrix[(i, j)] = diff1;
                    } else {
                        gapmatrix[(i, j)] = diff2.abs();
                    }
                } else if diff1 * diff2 <= 0. {
                    gapmatrix[(i, j)] = 0.;
                }
            }
        }
    }

    println!("{:?}", omegasdj);
    println!("{gapmatrix:.4}");

    let gap = (&gapmatrix
        + types::ROperatorD::identity(dimensions.len(), dimensions.len()).scale(gapmatrix.max()))
    .min();
    println!("{gap:.4}");

    // let mut plot = plotpy::Plot::new();
    // let colors = vec!["red", "sienna", "forestgreen", "teal", "blue"];
    // plot.set_horiz_line(0., "black", "--", 0.4);
    //
    // for j in 0..dimensions.len() {
    //     let xmin = omegasdj[j].0;
    //     let xmax = omegasdj[j].1;
    //
    //     let mut curve = plotpy::Curve::new();
    //     if xmin != xmax {
    //         curve
    //             .set_line_width(4.)
    //             .set_line_color(colors[j])
    //             .set_label(&format!("Sector {j}"))
    //             .draw(&vec![xmin, xmax], &vec![0., 0.]);
    //     } else {
    //         curve
    //             .set_line_width(4.)
    //             .set_line_color(colors[j])
    //             .set_marker_style("o")
    //             .set_label(&format!("Sector {j}"))
    //             .draw(&vec![xmin, xmax], &vec![0., 0.]);
    //     }
    //     plot.add(&curve);
    // }
    //
    // plot.legend();
    // plot.show("./Images/temp.png");

    let mut projectors = Vec::new();
    let mut last_dimension = 0;

    for dimension in dimensions {
        let diagonal = (0..dimension[1])
            .map(|i| utils::ith_basis(last_dimension + i, dim))
            .sum::<types::Vector<na::Dyn>>();

        projectors.push(types::OperatorD::from_diagonal(&diagonal));

        last_dimension += dimension[1];
    }

    let x0 = random::random_pure_state(dim, Some(0));
    let final_time: f64 = 10.;
    let dt = 0.0001;
    let t_out = (0..((final_time / dt).ceil()).to_usize().unwrap() + 1)
        .map(|n| (n as f64) * dt)
        .collect::<Vec<f64>>();
    let num_tries = 20;

    let vc = (0..num_tries)
        .into_par_iter()
        .fold_with(vec![0.; t_out.len()], |mut v: Vec<f64>, i| {
            let mut system = simulator(
                algebra::change_basis(&ham, &u),
                algebra::change_basis(&l, &u),
                1.,
                Some(i),
            );

            let mut temp_vc = vec![0.; t_out.len()];

            let mut solver =
                solver::StochasticSolver::new(&mut system, 0.0, x0.clone(), final_time, dt);
            solver.integrate();

            let rho_out = solver.state_out();

            let observations = projectors
                .iter()
                .map(|p| quantum::compute_probabilities(rho_out, p, 10))
                .collect::<Vec<Vec<f64>>>();

            for j in 0..observations.len() {
                for k in 0..observations.len() {
                    if j != k {
                        temp_vc = sum_arrays(
                            &temp_vc,
                            &observations[j]
                                .iter()
                                .zip(&observations[k])
                                .map(|(&oj, &ok)| (oj * ok).sqrt())
                                .collect::<Vec<f64>>(),
                        );
                    }
                }
            }

            sum_arrays(&v, &temp_vc)
        })
        .reduce(
            || vec![0.; t_out.len()],
            |mut v: Vec<f64>, b: Vec<f64>| sum_arrays(&v, &b),
        );

    let vc = vc.iter().map(|v| v / num_tries as f64).collect();

    let mut plot = plotpy::Plot::new();
    plot.extra("plt.rcParams.update({\"text.usetex\": True, \"font.family\": \"Helvetica\", \"font.size\": 14})\n")
        .extra("plt.rcParams['figure.constrained_layout.use'] = True\n")
        .set_figure_size_inches(7., 4.); //.set_log_y(true);

    let mut curve = plotpy::Curve::new();
    curve.set_label(r"$\mathcal{V}(\rho_t)$").draw(&t_out, &vc);
    plot.add(&curve);

    let rate = scale_factor * gap.powi(2);
    let mut expcurve = plotpy::Curve::new();
    let exp = t_out.iter().map(|t| (-rate * t).exp() * vc[0]).collect();
    expcurve
        .set_label(&format!("Exponential decay, with rate $r = {:.2}$", rate))
        .set_line_style("--")
        .draw(&t_out, &exp);
    plot.add(&expcurve);

    plot.set_save_tight(true).set_label_x("$t$").legend();
    plot.show("./Images/dsme3.svg");

    let mut file = File::create("./dvc.csv").expect("Could not create CSV file");

    let mut df: DataFrame = df!(
        "t_out" => t_out,
        "vc" => vc
    )
    .unwrap();

    CsvWriter::new(&mut file)
        .include_header(true)
        .with_separator(b',')
        .finish(&mut df);

    let mut system = simulator(
        algebra::change_basis(&ham, &u),
        algebra::change_basis(&l, &u),
        1.,
        Some(num_tries),
    );

    let mut solver = solver::StochasticSolver::new(&mut system, 0.0, x0.clone(), final_time, dt);
    solver.integrate();

    let t_out = solver.t_out();
    let rho_out = solver.state_out();

    let observations = projectors
        .iter()
        .map(|p| quantum::compute_probabilities(rho_out, p, 10))
        .collect::<Vec<Vec<f64>>>();

    let mut plot = plotpy::Plot::new();
    plot.extra("plt.rcParams.update({\"text.usetex\": True, \"font.family\": \"Helvetica\", \"font.size\": 14})\n")
        .extra("plt.rcParams['figure.constrained_layout.use'] = True\n")
        .set_figure_size_inches(7., 4.); //.set_log_y(true);

    for (i, observation) in observations.iter().enumerate() {
        let mut curve = plotpy::Curve::new();
        curve
            .set_label(&format!("Sector ${i}$"))
            .draw(t_out, observation);
        plot.add(&curve);
    }

    plot.set_save_tight(true).set_label_x("$t$").legend();
    plot.show("./Images/dsme3trajectory.svg");

    let mut file = File::create("./dtrajectory.csv").expect("Could not create CSV file");

    let mut df: DataFrame = df!(
        "t_out" => t_out,
        "sector1" => &observations[0],
        "sector2" => &observations[1],
        "sector3" => &observations[2],
        "sector4" => &observations[3],
    )
    .unwrap();

    CsvWriter::new(&mut file)
        .include_header(true)
        .with_separator(b',')
        .finish(&mut df);
}
