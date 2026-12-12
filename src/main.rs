#![allow(unused)]

mod algebra;
mod dataplots;
mod examples;
mod plots;
mod solver;
mod systems;
mod utils;
mod wiener;

use crate::algebra::commutant;
use crate::utils::*;
use rand::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use std::process::Command;
use std::thread;

// const NUMJOBS: usize = 1;
// const NUMSIMS: usize = 7;
// const NUMTHREADS: usize = NUMJOBS * NUMSIMS;

/*

fn main() {
    // let mut rng = StdRng::seed_from_u64(0);
    // let hs = Operator::<na::Const<2>>::from_fn(|i, j| {
    //     na::Complex::new(rand::random_range(-1.0..1.0), rand::random_range(-1.0..1.0))
    // });
    // let hs = hs.adjoint() + hs;
    //
    // let hr = Operator::<na::Const<2>>::from_fn(|i, j| {
    //     na::Complex::new(rand::random_range(-1.0..1.0), rand::random_range(-1.0..1.0))
    // });
    //
    // let hr = hr.adjoint() + hr;
    //
    // let hr = hs;
    //
    // let ls = Operator::<na::Const<2>>::from_fn(|i, j| {
    //     na::Complex::new(rand::random_range(-1.0..1.0), rand::random_range(-1.0..1.0))
    // });

    // let lr = Operator::<na::Const<2>>::from_fn(|i, j| {
    //     na::Complex::new(rand::random_range(-1.0..1.0), rand::random_range(-1.0..1.0))
    // });

    // let mut eigs = (ls + ls.adjoint()).symmetric_eigenvalues();
    // let mineig = (eigs[0] - eigs[1]).abs() + 0.1;

    // let lr = ls; // + Operator::<na::Const<2>>::identity().scale(mineig);

    // println!("ls: {:?}", (ls + ls.adjoint()).symmetric_eigenvalues());
    // println!("lr: {:?}", (lr + lr.adjoint()).symmetric_eigenvalues());

    let h = crate::utils::PAULI_X + crate::utils::PAULI_Z;

    let gamma = 1.;
    let l = crate::utils::PAULI_Z.scale(gamma);

    // println!("ls: {:?}", ls.eigenvalues());
    // println!("lr: {:?}", lr.eigenvalues());
    // println!("ls: {:?}", (ls + ls.adjoint()).symmetric_eigenvalues());
    // println!("lr: {:?}", (lr + lr.adjoint()).symmetric_eigenvalues());

    let h = na::stack![h, 0; 0, -h];
    let l = na::stack![l, 0; 0, l];

    let mut system = SSE::new(h, l, 1., Some(0));

    let p = 0.2;
    let x0 = na::stack![crate::utils::Operator::<na::Const<2>>::identity().scale(p / 2.), 0; 0, crate::utils::Operator::<na::Const<2>>::identity().scale((1. - p) / 2.)];

    let final_time = 20.;
    let dt = 0.0001;
    let num_tries = 20;
    let decimation = 20;

    let mut plot = plotpy::Plot::new();
    plot.extra("plt.rcParams.update({\"text.usetex\": True, \"font.family\": \"Helvetica\"})\n")
        .extra("plt.rcParams['figure.constrained_layout.use'] = True\n")
        .set_figure_size_inches(7., 4.)
        .set_save_tight(true);
    let bar = ProgressBar::new(num_tries).with_style(
        ProgressStyle::default_bar()
            .template("Simulating: [{eta_precise}] {bar:40.cyan/blue} {pos:>7}/{len:}")
            .unwrap(),
    );

    for i in 0..num_tries {
        let mut solver = StochasticSolver::new(&mut system, 0.0, x0, final_time, dt);
        solver.integrate();

        let (t_out, rho_out, _) = solver.results().get();

        let t_out_dec: Vec<f64> = (0..t_out.len() / decimation)
            .map(|i| t_out[i * decimation])
            .collect();
        let rho_out_dec = (0..rho_out.len() / decimation)
            .map(|i| rho_out[i * decimation])
            .collect::<Vec<State<na::Const<4>>>>();

        plot.set_subplot(2, 1, 1);
        let norms_dec = rho_out_dec
            .iter()
            .map(|rho| rho.fixed_view::<2, 2>(0, 0).trace().re)
            .collect::<Vec<f64>>();

        let mut line = plotpy::Curve::new();
        line.draw(&t_out_dec, &norms_dec);
        plot.add(&line);

        plot.set_subplot(2, 1, 2);
        let norms_dec = rho_out_dec
            .iter()
            .map(|rho| rho.fixed_view::<2, 2>(2, 2).trace().re)
            .collect::<Vec<f64>>();

        let mut line = plotpy::Curve::new();
        line.draw(&t_out_dec, &norms_dec);
        plot.add(&line);

        bar.inc(1);
        println!(
            "{i}: {}",
            rho_out[rho_out.len() - 1]
                .fixed_view::<2, 2>(0, 0)
                .trace()
                .re
        );
        println!("{i}: {}", rho_out[rho_out.len() - 1].trace().re)
    }
    bar.finish();

    plot.set_labels("$t$", r"$F(\rho_t)$").legend();
    plot.show("Images/temp.png");
}
*/

fn main() {
    // let matrix = na::matrix![2., 1.; 0., 1.].cast();
    let matrix = consts::PAULI_X;

    println!("{matrix}");

    let comm = commutant::commutant(&[&matrix]);

    println!("Commutant");
    for (i, mat) in comm.iter().enumerate() {
        println!("Matrix {i}: {mat:.2}");
        println!("Commutator {i}: {:.2}", matrix * mat - mat * matrix);
    }
}
