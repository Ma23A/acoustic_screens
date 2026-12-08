use screens_rust::distributed::checks::{compare_fields, max_budget_diff, max_history_diff};
use screens_rust::distributed::solver::DistributedSolver;
use screens_rust::flux::interface::split_observations;
use screens_rust::io::case::{CaseInput, Source};
use screens_rust::mesh::grid::{uniform_faces, Grid, ScreenSpec};
use screens_rust::parallel::cells::{split_fields, with_thread_count, DOFS_PER_CELL};
use screens_rust::solver::{project_pressure_field, pulse_source_value, Solver};
use std::f64::consts::PI;

const GAUSS8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
    (-0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (-0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];

fn input(name: &str) -> CaseInput {
    CaseInput::from_path(format!("inputs/r4/{name}_v1.case")).unwrap()
}

fn run(case: &CaseInput, threads: usize) -> Solver {
    with_thread_count(threads, || {
        let mut solver = Solver::from_case(case);
        solver.run();
        solver
    })
}

fn polynomials(x: f64) -> [f64; 3] {
    [1.0, x, 1.5 * x * x - 0.5]
}

fn field_error(grid: &Grid, state: &[f64], exact: impl Fn(f64, f64) -> [f64; 3]) -> f64 {
    grid.geometry
        .iter()
        .zip(&grid.materials)
        .zip(state.chunks_exact(DOFS_PER_CELL))
        .map(|((cell, mat), values)| {
            let hx = cell.x_max - cell.x_min;
            let hy = cell.y_max - cell.y_min;
            let weights = [mat.bulk_modulus.recip(), mat.density, mat.density];
            let mut error = 0.0;
            for (xi, wx) in GAUSS8 {
                for (eta, wy) in GAUSS8 {
                    let x = cell.x_min + hx * (1.0 + xi) / 2.0;
                    let y = cell.y_min + hy * (1.0 + eta) / 2.0;
                    let expected = exact(x, y);
                    for (k, coefficients) in values.chunks_exact(9).enumerate() {
                        let got: f64 = coefficients
                            .iter()
                            .enumerate()
                            .map(|(m, a)| a * polynomials(xi)[m / 3] * polynomials(eta)[m % 3])
                            .sum();
                        error += wx * wy * weights[k] * (got - expected[k]).powi(2);
                    }
                }
            }
            error * hx * hy / 4.0
        })
        .sum::<f64>()
        .sqrt()
}

fn cavity_error(solver: &Solver) -> f64 {
    let kx = PI / 4.0;
    let ky = PI / 2.0;
    let omega = kx.hypot(ky);
    field_error(&solver.grid, &solver.u, |x, y| {
        let (sx, cx) = (kx * x).sin_cos();
        let (sy, cy) = (ky * y).sin_cos();
        let (st, ct) = (omega * solver.t).sin_cos();
        [
            cx * cy * ct,
            kx / omega * sx * cy * st,
            ky / omega * cx * sy * st,
        ]
    })
}

fn assert_same(a: &Solver, b: &Solver, tolerance: f64) {
    assert_eq!((a.t, a.step_index), (b.t, b.step_index));
    let diff = compare_fields(&a.grid, &a.u, &b.u);
    assert!(
        diff.l2 <= tolerance && diff.max_abs <= tolerance,
        "{diff:?}"
    );
    assert!(max_budget_diff(&a.budget, &b.budget) <= tolerance);
    assert!(max_history_diff(&a.receiver_history, &b.receiver_history) <= tolerance);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "полные физические прогоны: cargo test --release --test acceptance_tests"
)]
fn cavity_converges_on_refinement_and_is_thread_invariant() {
    let mut case = input("cavity");
    case.time.subdivision = 2;
    let coarse = run(&case, 1);
    assert_same(&coarse, &run(&case, 4), 1e-12);
    case.xfaces = uniform_faces(32, 0.0, 4.0);
    case.yfaces = uniform_faces(16, 0.0, 2.0);
    let fine = run(&case, 1);
    assert_eq!(coarse.dt, fine.dt);
    let (a, b) = (cavity_error(&coarse), cavity_error(&fine));
    assert!(a <= 0.005 && b > 0.0 && a / b >= 3.0, "{a:e}, {b:e}");
    assert!(coarse.energy_defect() <= 1e-7 && fine.energy_defect() <= 1e-7);
    eprintln!("cavity: coarse={a:e} fine={b:e} ratio={:.4}", a / b);
}

fn rms(history: &[f64]) -> f64 {
    assert!(history.len() > 1);
    (history
        .windows(2)
        .map(|p| (p[0] * p[0] + p[1] * p[1]) / 2.0)
        .sum::<f64>()
        / (history.len() - 1) as f64)
        .sqrt()
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "полные физические прогоны: cargo test --release --test acceptance_tests"
)]
fn full_screen_pulse_with_and_without_screen() {
    let mut case = input("screen_pulse");
    let screen = run(&case, 1);
    assert_same(&screen, &run(&case, 4), 1e-12);
    case.screen = ScreenSpec::None;
    let free = run(&case, 1);
    assert_eq!(screen.dt, free.dt);
    for model in [&screen, &free] {
        assert_eq!(model.t, 6.0);
        assert_eq!(model.receiver_history[0].len(), 1025);
        assert!(model.budget.source_work > 0.0);
        assert!(model.budget.absorbing_outlet_loss > 0.0);
        assert_eq!(model.budget.coating_loss, 0.0);
        assert!(model.energy_defect() <= 1e-7);
    }
    let a = rms(&screen.receiver_history[0]);
    let b = rms(&free.receiver_history[0]);
    assert!(
        a >= 1e-6 && b >= 1e-6 && (a - b).abs() > 1e-6,
        "{a:e}, {b:e}"
    );
    eprintln!("screen pulse: RMS with={a:e} without={b:e}");
}

fn check_interface(case: &CaseInput, right_density: f64, right_bulk: f64) {
    let run = run(case, 1);
    let z = (right_density * right_bulk).sqrt();
    let c = (right_bulk / right_density).sqrt();
    let r = (z - 1.0) / (z + 1.0);
    let p = 2.0 * z / (1.0 + z);
    let te = p * p / z;
    let (r_obs, te_obs) = split_observations(&run.grid, &run.u, 0.0, 1.0, 0.5, 1.0);
    let error = field_error(&run.grid, &run.u, |x, _| {
        let (center, width, gain, velocity) = if x < 0.0 {
            (1.75 - run.t, 0.5, r, -1.0)
        } else {
            (c * (run.t - 1.75), c * 0.5, p, 1.0 / z)
        };
        let s = (x - center) / width;
        let pressure = gain * (1.0 - s * s).max(0.0).powi(2);
        [pressure, velocity * pressure, 0.0]
    });
    assert!(
        r_obs.signum() == r.signum() && (r_obs - r).abs() <= 0.01,
        "{r_obs}, {r}"
    );
    assert!((te_obs - te).abs() <= 0.01, "{te_obs}, {te}");
    assert!((r_obs * r_obs + te_obs - 1.0).abs() <= 0.015);
    assert!(error <= 0.03 && run.energy_defect() <= 1e-7, "L2={error:e}");
    eprintln!(
        "interface rho={right_density} K={right_bulk}: r={r_obs:.8} T_E={te_obs:.8} L2={error:e}"
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "полные физические прогоны: cargo test --release --test acceptance_tests"
)]
fn interface_packet_tests_both_reflection_signs_and_different_wave_speeds() {
    let mut case = input("interface");
    check_interface(&case, 2.0, 2.0);
    case.materials[1].density = 1.0;
    case.materials[1].bulk_modulus = 0.5;
    check_interface(&case, 1.0, 0.5);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "полные физические прогоны: cargo test --release --test acceptance_tests"
)]
fn two_material_screen_restarts_during_forcing() {
    let case = input("screen_two_material");
    let baseline = run(&case, 1);
    with_thread_count(2, || {
        let mut two = DistributedSolver::from_case(&case, 2).unwrap();
        two.run_steps(576);
        assert_eq!(two.t, 0.75);
        assert!(two.budget.source_work > 0.0);
        let prefix = two.budget.clone();
        let mut three =
            DistributedSolver::from_checkpoint(&case, &two.checkpoint_bytes().unwrap(), 3).unwrap();
        assert_eq!(three.t, two.t);
        assert_eq!(three.budget, prefix);
        three.run();
        assert_eq!(three.exchanges, 4 * (baseline.step_index - 576));
        assert_eq!(
            (baseline.t, baseline.step_index),
            (three.t, three.step_index)
        );
        let diff = compare_fields(&baseline.grid, &baseline.u, &three.gather_state());
        assert!(diff.l2 <= 1e-11 && diff.max_abs <= 1e-11, "{diff:?}");
        let budget = max_budget_diff(&baseline.budget, &three.budget);
        let tail = baseline
            .receiver_history
            .iter()
            .map(|h| h[576..].to_vec())
            .collect::<Vec<_>>();
        let pressure = max_history_diff(&tail, &three.receiver_history);
        assert!(budget <= 1e-11 && pressure <= 1e-11);
        assert!(three.energy_defect() <= 1e-7);
        eprintln!(
            "two material restart: L2={:e} max={:e} budget={budget:e} pressure={pressure:e}",
            diff.l2, diff.max_abs
        );
    });
}

#[test]
fn vertical_packet_moves_in_negative_y_in_the_initial_state() {
    use screens_rust::io::case::InitialCondition;
    let mut case = input("cavity");
    case.materials[0].density = 2.0;
    case.materials[0].bulk_modulus = 8.0;
    case.initial = InitialCondition::PlanarPacket {
        amplitude: 1.0,
        center: 1.0,
        width: 0.5,
        axis: 1,
        direction: -1.0,
    };
    let solver = Solver::from_case(&case);
    assert!(solver.u.iter().any(|v| v.abs() > 0.5));
    for cell in solver.u.chunks_exact(DOFS_PER_CELL) {
        let (p, vx, vy) = split_fields(cell);
        for m in 0..9 {
            assert_eq!(vx[m], 0.0);
            assert!((vy[m] + p[m] / 4.0).abs() < 1e-14);
            if m >= 3 {
                assert!(p[m].abs() < 1e-14);
            }
        }
    }
}

#[test]
fn two_material_source_projection_matches_higher_order_quadrature() {
    let case = input("screen_two_material");
    let grid = Grid::build(&case.to_grid_spec());
    let Source::Pulse {
        amplitude,
        x0,
        y0,
        width_x,
        width_y,
        duration,
        ..
    } = case.source
    else {
        panic!("expected pulse");
    };
    for t in [-duration, 0.0, duration, 2.0 * duration] {
        assert_eq!(pulse_source_value(&case.source, x0, y0, t), 0.0);
    }
    let q3 = project_pressure_field(&grid, |x, y| {
        pulse_source_value(&case.source, x, y, duration / 2.0)
    });
    let mut error2 = 0.0;
    for (cell, modal) in grid.geometry.iter().zip(q3.chunks_exact(DOFS_PER_CELL)) {
        let hx = cell.x_max - cell.x_min;
        let hy = cell.y_max - cell.y_min;
        let mut integrals = [0.0; 9];
        for (xi, wx) in GAUSS8 {
            for (eta, wy) in GAUSS8 {
                let x = cell.x_min + hx * (1.0 + xi) / 2.0;
                let y = cell.y_min + hy * (1.0 + eta) / 2.0;
                let px = (1.0 - ((x - x0) / width_x).powi(2)).max(0.0);
                let py = (1.0 - ((y - y0) / width_y).powi(2)).max(0.0);
                let w = amplitude * wx * wy * (px * py).powi(2) * hx * hy / 4.0;
                for (m, load) in integrals.iter_mut().enumerate() {
                    *load += w * polynomials(xi)[m / 3] * polynomials(eta)[m % 3];
                }
            }
        }
        for (m, load) in integrals.into_iter().enumerate() {
            let mass = hx * hy / ((2 * (m / 3) + 1) * (2 * (m % 3) + 1)) as f64;
            error2 += mass * (modal[m] - load / mass).powi(2);
        }
    }
    assert!(
        error2.sqrt() <= 0.003,
        "projection error={:e}",
        error2.sqrt()
    );
}

#[test]
fn nonuniform_grid_with_a_material_jump_preserves_constant_pressure() {
    use screens_rust::io::case::InitialCondition;
    use screens_rust::mesh::grid::BC_RIGID;
    let mut case = input("interface");
    case.xfaces = vec![-4.0, -2.0, -1.5, -1.0, 0.0, 0.125, 1.0, 1.5, 4.0];
    case.yfaces = vec![0.0, 0.125, 0.5, 1.0];
    case.outer_boundary = [BC_RIGID; 4];
    case.initial = InitialCondition::Cavity {
        amplitude: -2.0,
        mode_x: 0,
        mode_y: 0,
    };
    case.time.end_layer = 5;
    case.time.observe_end_layer = 5;
    let serial = run(&case, 1);
    for cell in serial.u.chunks_exact(DOFS_PER_CELL) {
        assert!((cell[0] + 2.0).abs() <= 1e-12);
        assert!(cell[1..].iter().all(|v| v.abs() <= 1e-12));
    }
    let mut strips = DistributedSolver::from_case(&case, 5).unwrap();
    strips.run();
    assert_eq!(strips.gather_state(), serial.u);
    assert!(serial.energy_defect() <= 1e-12);
}
