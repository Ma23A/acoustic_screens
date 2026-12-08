use screens_rust::element::mass::modal_mass;
use screens_rust::element::quadrature::volume_points;
use screens_rust::element::volume::evaluate_field;
use screens_rust::io::case::{CaseInput, Source};
use screens_rust::mesh::grid::{
    uniform_faces, Grid, GridSpec, MaterialRegion, ReceiverRect, ScreenSpec, BC_ABSORBING, BC_RIGID,
};
use screens_rust::parallel::cells::{
    cell_state, cell_state_mut, split_fields, with_thread_count, DOFS_PER_CELL, N_MODES,
};
use screens_rust::solver::{receiver_mean_pressure, Solver};

fn material_box(x0: f64, x1: f64, y0: f64, y1: f64) -> MaterialRegion {
    MaterialRegion {
        x_min: x0,
        x_max: x1,
        y_min: y0,
        y_max: y1,
        density: 1.0,
        bulk_modulus: 1.0,
    }
}

fn grid_of(nx: usize, ny: usize, lx: f64, ly: f64, outer: [u8; 4]) -> Grid {
    Grid::build(&GridSpec {
        xfaces: uniform_faces(nx, 0.0, lx),
        yfaces: uniform_faces(ny, 0.0, ly),
        screen: ScreenSpec::None,
        materials: vec![material_box(0.0, lx, 0.0, ly)],
        outer_boundary: outer,
        screen_boundary: [BC_RIGID; 4],
        outer_coat: [[0.0; 3]; 4],
        screen_coat: [[0.0; 3]; 4],
        receivers: Vec::new(),
    })
}

fn residual(grid: &Grid, u: &[f64]) -> (f64, f64, f64) {
    let case_source = Source::None;
    let mut solver = Solver::from_case(&CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap());
    solver.grid = grid.clone();
    solver.source = case_source;
    solver.u = u.to_vec();
    let mut du = vec![0.0; u.len()];
    let budget = solver.compute_rhs(0.0, u, &mut du);
    let mut edot = 0.0;
    let mut max_abs = 0.0_f64;
    for cell in 0..grid.n_active() {
        let geom = grid.geometry[cell];
        let mat = grid.materials[cell];
        let (p, vx, vy) = split_fields(cell_state(u, cell));
        let (pd, vxd, vyd) = split_fields(cell_state(&du, cell));
        for m in 0..N_MODES {
            let mass = modal_mass(m, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
            edot += mass
                * (p[m] * pd[m] / mat.bulk_modulus
                    + mat.density * (vx[m] * vxd[m] + vy[m] * vyd[m]));
            max_abs = max_abs.max(pd[m].abs()).max(vxd[m].abs()).max(vyd[m].abs());
        }
    }
    let rest = edot - budget.source_power
        + budget.interior_loss
        + budget.boundary_numeric_loss
        + budget.absorbing_outlet_loss
        + budget.coating_loss;
    (rest.abs(), max_abs, budget.interior_loss)
}

#[test]
fn constant_pressure_cancels_on_rigid_box() {
    let grid = grid_of(2, 2, 1.0, 1.0, [BC_RIGID; 4]);
    let mut u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    for cell in 0..grid.n_active() {
        cell_state_mut(&mut u, cell)[0] = 3.0;
    }
    let (rest, max_abs, di) = residual(&grid, &u);
    assert!(max_abs <= 1e-12, "rhs max {max_abs}");
    assert!(di.abs() <= 1e-12, "Di {di}");
    assert!(rest <= 1e-12, "residual {rest}");
}

#[test]
fn absorbing_face_splits_db_and_do() {
    let grid = grid_of(1, 1, 1.0, 2.0, [BC_ABSORBING, BC_RIGID, BC_RIGID, BC_RIGID]);
    let mut u = vec![0.0; DOFS_PER_CELL];
    u[0] = 2.0;
    let mut solver = Solver::from_case(&CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap());
    solver.grid = grid;
    solver.source = Source::None;
    let mut du = vec![0.0; u.len()];
    let budget = solver.compute_rhs(0.0, &u, &mut du);
    // длина левой стороны = 2, Z = 1, p = 2 → l p^2 / (4Z) = 2
    let expected = 2.0;
    assert!(
        (budget.boundary_numeric_loss - expected).abs() < 1e-12,
        "{}",
        budget.boundary_numeric_loss
    );
    assert!(
        (budget.absorbing_outlet_loss - expected).abs() < 1e-12,
        "{}",
        budget.absorbing_outlet_loss
    );
}

#[test]
fn rigid_wall_loss_is_l_z_un_squared() {
    let grid = grid_of(1, 1, 2.0, 1.0, [BC_RIGID; 4]);
    let mut u = vec![0.0; DOFS_PER_CELL];
    u[N_MODES] = 0.5;
    let mut solver = Solver::from_case(&CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap());
    solver.grid = grid;
    solver.source = Source::None;
    let mut du = vec![0.0; u.len()];
    let budget = solver.compute_rhs(0.0, &u, &mut du);
    // две вертикальные стороны длины 1, |u_n| = 0.5, Z = 1 → 2 * 1 * 0.25 = 0.5
    assert!(
        (budget.boundary_numeric_loss - 0.5).abs() < 1e-12,
        "{}",
        budget.boundary_numeric_loss
    );
    assert!(budget.absorbing_outlet_loss.abs() < 1e-15);
}

#[test]
fn receiver_mean_matches_area_weights() {
    let grid = Grid::build(&GridSpec {
        xfaces: vec![0.0, 0.5, 1.5],
        yfaces: vec![0.0, 0.5],
        screen: ScreenSpec::None,
        materials: vec![material_box(0.0, 1.5, 0.0, 0.5)],
        outer_boundary: [BC_RIGID; 4],
        screen_boundary: [BC_RIGID; 4],
        outer_coat: [[0.0; 3]; 4],
        screen_coat: [[0.0; 3]; 4],
        receivers: vec![ReceiverRect {
            x_min: 0.0,
            x_max: 1.5,
            y_min: 0.0,
            y_max: 0.5,
        }],
    });
    let mut u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    cell_state_mut(&mut u, 0)[0] = 2.0;
    cell_state_mut(&mut u, 1)[0] = 5.0;
    cell_state_mut(&mut u, 1)[1] = 9.0;
    let mean = receiver_mean_pressure(&grid, &u, 0);
    assert!((mean - 4.0).abs() <= 1e-12, "{mean}");
}

#[test]
fn face_rhs_is_thread_invariant() {
    let grid = grid_of(4, 4, 1.0, 1.0, [BC_RIGID; 4]);
    let mut u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    for cell in 0..grid.n_active() {
        cell_state_mut(&mut u, cell)[0] = cell as f64;
        cell_state_mut(&mut u, cell)[N_MODES] = 0.1 * cell as f64;
    }
    let mut solver = Solver::from_case(&CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap());
    solver.grid = grid;
    solver.source = Source::None;
    let mut a = vec![0.0; u.len()];
    let mut b = vec![0.0; u.len()];
    let ba = with_thread_count(1, || solver.compute_rhs(0.0, &u, &mut a));
    let bb = with_thread_count(4, || solver.compute_rhs(0.0, &u, &mut b));
    for (x, y) in a.iter().zip(b.iter()) {
        assert!((x - y).abs() <= 1e-12);
    }
    assert!((ba.interior_loss - bb.interior_loss).abs() <= 1e-12);
}

#[test]
fn pulse_source_semidiscrete_residual() {
    let case = CaseInput::from_path("inputs/r4/screen_pulse_v1.case").unwrap();
    let mut solver = Solver::from_case(&case);
    for cell in 0..solver.grid.n_active() {
        cell_state_mut(&mut solver.u, cell)[0] = 1.0;
    }
    let mut du = vec![0.0; solver.u.len()];
    let budget = solver.compute_rhs(0.5, &solver.u, &mut du);
    let mut edot = 0.0;
    for cell in 0..solver.grid.n_active() {
        let geom = solver.grid.geometry[cell];
        let mat = solver.grid.materials[cell];
        let (p, vx, vy) = split_fields(cell_state(&solver.u, cell));
        let (pd, vxd, vyd) = split_fields(cell_state(&du, cell));
        for m in 0..N_MODES {
            let mass = modal_mass(m, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
            edot += mass
                * (p[m] * pd[m] / mat.bulk_modulus
                    + mat.density * (vx[m] * vxd[m] + vy[m] * vyd[m]));
        }
    }
    let rest = (edot - budget.source_power
        + budget.interior_loss
        + budget.boundary_numeric_loss
        + budget.absorbing_outlet_loss
        + budget.coating_loss)
        .abs();
    assert!(rest <= 1e-10, "R_E = {rest}");
    assert!(budget.source_power.abs() > 0.0);
}

#[test]
fn standing_wave_error_at_final_time() {
    let case = CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap();
    let mut solver = Solver::from_case(&case);
    solver.run_steps(solver.n_steps);
    let t = solver.t;
    let (x0, x1, y0, y1) = solver.grid.domain_bounds();
    let lx = x1 - x0;
    let ly = y1 - y0;
    let kx = std::f64::consts::PI / lx;
    let ky = std::f64::consts::PI / ly;
    let omega = (kx * kx + ky * ky).sqrt();
    let mut err2 = 0.0;
    for cell in 0..solver.grid.n_active() {
        let geom = solver.grid.geometry[cell];
        let (p, vx, vy) = split_fields(cell_state(&solver.u, cell));
        let p9 = std::array::from_fn(|i| p[i]);
        let vx9 = std::array::from_fn(|i| vx[i]);
        let vy9 = std::array::from_fn(|i| vy[i]);
        for (xi, eta, w) in volume_points(geom.x_min, geom.x_max, geom.y_min, geom.y_max) {
            let x = 0.5 * (geom.x_min + geom.x_max) + 0.5 * (geom.x_max - geom.x_min) * xi;
            let y = 0.5 * (geom.y_min + geom.y_max) + 0.5 * (geom.y_max - geom.y_min) * eta;
            let spatial_p = (kx * (x - x0)).cos() * (ky * (y - y0)).cos();
            let spatial_vx = (kx * (x - x0)).sin() * (ky * (y - y0)).cos();
            let spatial_vy = (kx * (x - x0)).cos() * (ky * (y - y0)).sin();
            let p_ex = spatial_p * (omega * t).cos();
            let vx_ex = (kx / omega) * spatial_vx * (omega * t).sin();
            let vy_ex = (ky / omega) * spatial_vy * (omega * t).sin();
            let dp = evaluate_field(&p9, xi, eta) - p_ex;
            let dvx = evaluate_field(&vx9, xi, eta) - vx_ex;
            let dvy = evaluate_field(&vy9, xi, eta) - vy_ex;
            err2 += w * (dp * dp + dvx * dvx + dvy * dvy);
        }
    }
    let err = err2.sqrt();
    assert!(err < 0.005, "L2 error {err} at t={t}");
}
