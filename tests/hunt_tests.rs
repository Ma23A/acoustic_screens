use screens_rust::distributed::checks::compare_fields;
use screens_rust::distributed::solver::DistributedSolver;
use screens_rust::flux::interface::{incident_energy, incident_pressure_integral};
use screens_rust::io::case::CaseInput;
use screens_rust::mesh::grid::{
    uniform_faces, FaceKind, Grid, GridSpec, MaterialRegion, ScreenSpec, BC_ABSORBING, BC_RIGID,
};
use screens_rust::parallel::cells::{
    acoustic_energy, add_volume_rhs, apply_inverse_mass, cell_state_mut, split_fields,
    DOFS_PER_CELL, N_MODES,
};
use screens_rust::parallel::faces::add_face_rhs;
use screens_rust::solver::Solver;

fn box_grid(
    xfaces: Vec<f64>,
    yfaces: Vec<f64>,
    materials: Vec<MaterialRegion>,
    outer: [u8; 4],
    screen_boundary: [u8; 4],
    screen: ScreenSpec,
) -> Grid {
    Grid::build(&GridSpec {
        xfaces,
        yfaces,
        screen,
        materials,
        outer_boundary: outer,
        screen_boundary,
        outer_coat: [[0.0; 3]; 4],
        screen_coat: [[0.0; 3]; 4],
        receivers: Vec::new(),
    })
}

fn material(x0: f64, x1: f64, y0: f64, y1: f64, density: f64, bulk: f64) -> MaterialRegion {
    MaterialRegion {
        x_min: x0,
        x_max: x1,
        y_min: y0,
        y_max: y1,
        density,
        bulk_modulus: bulk,
    }
}

fn rates(grid: &Grid, u: &[f64]) -> Vec<f64> {
    let mut du = vec![0.0; u.len()];
    add_volume_rhs(u, &mut du, &grid.geometry, None);
    add_face_rhs(grid, u, &mut du, None);
    apply_inverse_mass(&mut du, &grid.geometry, &grid.materials, None);
    du
}

#[test]
fn linear_pressure_accelerates_only_the_mean_horizontal_velocity() {
    let grid = box_grid(
        vec![0.0, 2.0],
        vec![0.0, 1.0],
        vec![material(0.0, 2.0, 0.0, 1.0, 4.0, 9.0)],
        [BC_RIGID; 4],
        [BC_RIGID; 4],
        ScreenSpec::None,
    );
    let mut u = vec![0.0; DOFS_PER_CELL];
    u[0] = 1.0;
    u[3] = 1.0;
    let du = rates(&grid, &u);
    assert!((du[N_MODES] + 0.25).abs() < 1e-12, "vx0 {}", du[N_MODES]);
    for (index, value) in du.iter().enumerate() {
        if index == N_MODES {
            continue;
        }
        assert!(value.abs() < 1e-12, "dof {index} = {value}");
    }
}

#[test]
fn horizontal_pressure_jump_uses_the_vertical_normal() {
    let grid = box_grid(
        vec![0.0, 1.0],
        vec![0.0, 1.0, 2.0],
        vec![material(0.0, 1.0, 0.0, 2.0, 1.0, 1.0)],
        [BC_RIGID; 4],
        [BC_RIGID; 4],
        ScreenSpec::None,
    );
    assert_eq!(grid.interior_faces.len(), 1);
    assert!(!grid.interior_faces[0].vertical);

    let mut u = vec![0.0; 2 * DOFS_PER_CELL];
    cell_state_mut(&mut u, 0)[0] = 1.0;
    let mut rhs = vec![0.0; u.len()];
    let losses = add_face_rhs(&grid, &u, &mut rhs, None);
    assert!((rhs[0] + 0.5).abs() < 1e-12, "bottom {}", rhs[0]);
    assert!(
        (rhs[DOFS_PER_CELL] - 0.5).abs() < 1e-12,
        "top {}",
        rhs[DOFS_PER_CELL]
    );
    assert!(losses.interior > 0.0);
}

#[test]
fn tangential_jump_does_not_enter_the_normal_flux() {
    let grid = box_grid(
        vec![0.0, 1.0],
        vec![0.0, 1.0, 2.0],
        vec![material(0.0, 1.0, 0.0, 2.0, 1.0, 1.0)],
        [BC_RIGID; 4],
        [BC_RIGID; 4],
        ScreenSpec::None,
    );
    let mut both = vec![0.0; 2 * DOFS_PER_CELL];
    cell_state_mut(&mut both, 0)[N_MODES] = 1.0;
    cell_state_mut(&mut both, 1)[N_MODES] = 1.0;
    let mut jump = both.clone();
    cell_state_mut(&mut jump, 1)[N_MODES] = 0.0;
    let mut rhs_both = vec![0.0; both.len()];
    let mut rhs_jump = vec![0.0; both.len()];
    let continuous = add_face_rhs(&grid, &both, &mut rhs_both, None);
    let broken = add_face_rhs(&grid, &jump, &mut rhs_jump, None);
    assert!(continuous.interior.abs() < 1e-12);
    assert!(broken.interior.abs() < 1e-12, "{}", broken.interior);
    for (a, b) in rhs_both[..DOFS_PER_CELL]
        .iter()
        .zip(&rhs_jump[..DOFS_PER_CELL])
    {
        assert!(
            (a - b).abs() < 1e-12,
            "касательный скачок изменил нижнюю ячейку"
        );
    }

    let mut normal_both = vec![0.0; 2 * DOFS_PER_CELL];
    cell_state_mut(&mut normal_both, 0)[2 * N_MODES] = 1.0;
    cell_state_mut(&mut normal_both, 1)[2 * N_MODES] = 1.0;
    let mut normal_jump = normal_both.clone();
    cell_state_mut(&mut normal_jump, 1)[2 * N_MODES] = 0.0;
    rhs_both.fill(0.0);
    rhs_jump.fill(0.0);
    let _ = add_face_rhs(&grid, &normal_both, &mut rhs_both, None);
    let losses = add_face_rhs(&grid, &normal_jump, &mut rhs_jump, None);
    assert!(losses.interior > 0.1, "{}", losses.interior);
    let changed = rhs_both[..DOFS_PER_CELL]
        .iter()
        .zip(&rhs_jump[..DOFS_PER_CELL])
        .any(|(a, b)| (a - b).abs() > 1e-8);
    assert!(
        changed,
        "скачок нормальной скорости не дошёл до нижней ячейки"
    );
}

#[test]
fn boundary_code_follows_the_outward_normal_of_the_active_cell() {
    let upgoing = |absorbing_side: usize| {
        let mut outer = [BC_RIGID; 4];
        outer[absorbing_side] = BC_ABSORBING;
        let grid = box_grid(
            vec![0.0, 1.0],
            vec![0.0, 2.0],
            vec![material(0.0, 1.0, 0.0, 2.0, 1.0, 1.0)],
            outer,
            [BC_RIGID; 4],
            ScreenSpec::None,
        );
        let mut u = vec![0.0; DOFS_PER_CELL];
        u[0] = 1.0;
        u[2 * N_MODES] = 1.0;
        let mut rhs = vec![0.0; u.len()];
        add_face_rhs(&grid, &u, &mut rhs, None).absorbing_outlet
    };
    assert!(upgoing(3) > 0.5, "верхняя сторона должна быть выходной");
    assert!(
        upgoing(2).abs() < 1e-12,
        "нижняя выходная сторона не выпускает волну, идущую вверх"
    );

    let right_going = |absorbing_side: usize| {
        let mut outer = [BC_RIGID; 4];
        outer[absorbing_side] = BC_ABSORBING;
        let grid = box_grid(
            vec![0.0, 2.0],
            vec![0.0, 1.0],
            vec![material(0.0, 2.0, 0.0, 1.0, 1.0, 1.0)],
            outer,
            [BC_RIGID; 4],
            ScreenSpec::None,
        );
        let mut u = vec![0.0; DOFS_PER_CELL];
        u[0] = 1.0;
        u[N_MODES] = 1.0;
        let mut rhs = vec![0.0; u.len()];
        add_face_rhs(&grid, &u, &mut rhs, None).absorbing_outlet
    };
    assert!(right_going(1) > 0.5);
    assert!(right_going(0).abs() < 1e-12);
}

#[test]
fn screen_face_uses_the_outward_code_of_the_neighbor() {
    let grid = box_grid(
        vec![0.0, 1.0, 2.0],
        vec![0.0, 2.0],
        vec![material(0.0, 2.0, 0.0, 2.0, 1.0, 1.0)],
        [BC_RIGID; 4],
        [BC_RIGID, BC_ABSORBING, BC_RIGID, BC_RIGID],
        ScreenSpec::Rect {
            i_begin: 1,
            i_end: 2,
            j_begin: 0,
            j_end: 1,
        },
    );
    assert_eq!(grid.n_active(), 1);
    assert!(grid.interior_faces.is_empty());
    assert!(grid
        .boundary_faces
        .iter()
        .any(|face| face.kind == FaceKind::Screen && face.bc == BC_ABSORBING));
    let mut u = vec![0.0; DOFS_PER_CELL];
    u[0] = 2.0;
    let mut rhs = vec![0.0; u.len()];
    let losses = add_face_rhs(&grid, &u, &mut rhs, None);
    assert!(
        (losses.absorbing_outlet - 2.0).abs() < 1e-12,
        "{}",
        losses.absorbing_outlet
    );
}

#[test]
fn observation_window_keeps_both_ends_after_subdivision() {
    let mut full = CaseInput::parse(
        "\
version 1
id window
epoch one
xfaces 3 0 0.5 1
yfaces 2 0 1
screen none
materials 1 0 1 0 1 1 1
outer_boundary 1 1 1 1
screen_boundary 1 1 1 1
outer_coat 0 0 0 0 0 0 0 0 0 0 0 0
screen_coat 0 0 0 0 0 0 0 0 0 0 0 0
initial cavity 1 1 0
source none
units 3 length normalized_length time normalized_time pressure normalized_pressure
scales 1 1 1
omega 0
receivers 1 0 0.5 0 1
time 0.003 3 4 0 4
limits_abs 1 backend 1
limits_rel 1 backend 0
",
    )
    .unwrap();
    let mut reference = Solver::from_case(&full);
    assert_eq!(reference.dt, 0.001);
    reference.run();
    assert_eq!(reference.receiver_history[0].len(), 13);
    let first = reference.receiver_history[0][0];
    let last = *reference.receiver_history[0].last().unwrap();
    assert!(
        (first - last).abs() > 1e-6,
        "сигнал не меняется: {first}, {last}"
    );

    full.time.observe_begin_layer = 1;
    full.time.observe_end_layer = 2;
    let mut window = Solver::from_case(&full);
    assert_eq!((window.observe_begin_step, window.observe_end_step), (3, 6));
    window.run();
    assert!((window.t - 0.012).abs() < 1e-15);
    assert_eq!(
        window.receiver_history[0],
        reference.receiver_history[0][3..=6]
    );
}

#[test]
fn full_height_screen_splits_the_cavity_into_independent_parts() {
    let case = CaseInput::parse(
        "\
version 1
id split
epoch one
xfaces 4 0 1 2 3
yfaces 3 0 1 2
screen rect 1 2 0 2
materials 1 0 3 0 2 1 1
outer_boundary 1 1 1 1
screen_boundary 1 1 1 1
outer_coat 0 0 0 0 0 0 0 0 0 0 0 0
screen_coat 0 0 0 0 0 0 0 0 0 0 0 0
initial zero
source none
units 3 length normalized_length time normalized_time pressure normalized_pressure
scales 1 1 1
omega 0
receivers 0
time 0.01 1 10 0 10
limits_abs 1 backend 1
limits_rel 1 backend 0
",
    )
    .unwrap();
    let mut serial = Solver::from_case(&case);
    assert!(serial.grid.interior_faces.iter().all(|face| !face.vertical));
    for cell in 0..serial.grid.n_active() {
        let canonical = serial.grid.canonical_of_local[cell];
        serial.u[cell * DOFS_PER_CELL] = if canonical % serial.grid.nx == 0 {
            1.0
        } else {
            -2.0
        };
    }
    let mut parallel = DistributedSolver::from_case(&case, 3).unwrap();
    assert!(parallel.map.ranks[1].owned_local.is_empty());
    for rank in 0..3 {
        parallel.states[rank][..serial.u.len()].copy_from_slice(&serial.u);
    }
    serial.run();
    parallel.run();
    let diff = compare_fields(&serial.grid, &serial.u, &parallel.gather_state());
    assert!(diff.max_abs < 1e-12, "{diff:?}");
    for cell in 0..serial.grid.n_active() {
        let expected = if serial.grid.canonical_of_local[cell] % serial.grid.nx == 0 {
            1.0
        } else {
            -2.0
        };
        let state = &serial.u[cell * DOFS_PER_CELL..(cell + 1) * DOFS_PER_CELL];
        assert!((state[0] - expected).abs() < 1e-12, "{}", state[0]);
        assert!(state[1..].iter().all(|v| v.abs() < 1e-12));
    }
}

#[test]
fn left_going_packet_moves_toward_smaller_x() {
    let xfaces = uniform_faces(16, 0.0, 4.0)
        .iter()
        .map(|v| format!("{v:.16}"))
        .collect::<Vec<_>>()
        .join(" ");
    let text = format!(
        "\
version 1
id leftward
epoch one
xfaces 17 {xfaces}
yfaces 2 0 1
screen none
materials 1 0 4 0 1 1 1
outer_boundary 2 2 1 1
screen_boundary 1 1 1 1
outer_coat 0 0 0 0 0 0 0 0 0 0 0 0
screen_coat 0 0 0 0 0 0 0 0 0 0 0 0
initial planar_packet 1 2 0.3 0 -1
source none
units 3 length normalized_length time normalized_time pressure normalized_pressure
scales 1 1 1
omega 0
receivers 0
time 0.004 1 125 0 125
limits_abs 1 backend 1
limits_rel 1 backend 0
"
    );
    let mut solver = Solver::from_case(&CaseInput::parse(&text).unwrap());
    let start = pressure_center_x(&solver.grid, &solver.u);
    solver.run();
    let end = pressure_center_x(&solver.grid, &solver.u);
    assert!(
        (start - 2.0).abs() < 0.05 && end < start - 0.35,
        "центр {start} -> {end}"
    );
    assert!(solver.energy_defect() < 1e-6, "{}", solver.energy_defect());
}

#[test]
fn upward_packet_reflects_from_a_horizontal_interface() {
    let yfaces = uniform_faces(32, -4.0, 4.0)
        .iter()
        .map(|v| format!("{v:.16}"))
        .collect::<Vec<_>>()
        .join(" ");
    let text = format!(
        "\
version 1
id upward
epoch two
xfaces 3 0 0.5 1
yfaces 33 {yfaces}
screen none
materials 2 0 1 -4 0 1 1 0 1 0 4 2 2
outer_boundary 1 1 1 1
screen_boundary 1 1 1 1
outer_coat 0 0 0 0 0 0 0 0 0 0 0 0
screen_coat 0 0 0 0 0 0 0 0 0 0 0 0
initial planar_packet 1 -1 0.4 1 1
source none
units 3 length normalized_length time normalized_time pressure normalized_pressure
scales 1 1 1
omega 0
receivers 0
time 0.0032 1 500 0 500
limits_abs 1 backend 1
limits_rel 1 backend 0
"
    );
    let case = CaseInput::parse(&text).unwrap();
    let mut serial = Solver::from_case(&case);
    let mut parallel = DistributedSolver::from_case(&case, 2).unwrap();
    serial.run_steps(20);
    parallel.run_steps(20);
    let diff = compare_fields(&serial.grid, &serial.u, &parallel.gather_state());
    assert!(diff.l2 < 1e-12 && diff.max_abs < 1e-12, "{diff:?}");

    serial.run();
    assert!(serial.energy_defect() < 1e-6, "{}", serial.energy_defect());
    let (below, above) = side_masks(&serial.grid, 0.0);
    let pressure_below = pressure_integral(&serial.grid, &serial.u, &below);
    let energy_above = acoustic_energy(
        &serial.u,
        &serial.grid.geometry,
        &serial.grid.materials,
        Some(&above),
    );
    let height = 1.0;
    let amplitude = 1.0;
    let width = 0.4;
    let reflection = pressure_below / incident_pressure_integral(amplitude, width, height);
    let transmission = energy_above / incident_energy(amplitude, width, height, 1.0);
    assert!(
        (reflection - 1.0 / 3.0).abs() < 0.05,
        "r={reflection} T={transmission} outlet={}",
        serial.budget.absorbing_outlet_loss
    );
    assert!(
        (transmission - 8.0 / 9.0).abs() < 0.05,
        "r={reflection} T={transmission} outlet={}",
        serial.budget.absorbing_outlet_loss
    );
}

fn side_masks(grid: &Grid, y_split: f64) -> (Vec<bool>, Vec<bool>) {
    let mut below = vec![false; grid.n_active()];
    let mut above = vec![false; grid.n_active()];
    for (cell, geom) in grid.geometry.iter().enumerate() {
        if geom.y_max <= y_split {
            below[cell] = true;
        } else if geom.y_min >= y_split {
            above[cell] = true;
        } else {
            panic!("ячейка пересекает y={y_split}");
        }
    }
    (below, above)
}

fn pressure_center_x(grid: &Grid, u: &[f64]) -> f64 {
    let mut moment = 0.0;
    let mut mass = 0.0;
    for cell in 0..grid.n_active() {
        let geom = grid.geometry[cell];
        let area = (geom.x_max - geom.x_min) * (geom.y_max - geom.y_min);
        let (pressure, _, _) = split_fields(screens_rust::parallel::cells::cell_state(u, cell));
        let weight = area * pressure[0].abs();
        moment += 0.5 * (geom.x_min + geom.x_max) * weight;
        mass += weight;
    }
    moment / mass
}

fn pressure_integral(grid: &Grid, u: &[f64], mask: &[bool]) -> f64 {
    let mut sum = 0.0;
    for (cell, &take) in mask.iter().enumerate() {
        if !take {
            continue;
        }
        let geom = grid.geometry[cell];
        let area = (geom.x_max - geom.x_min) * (geom.y_max - geom.y_min);
        let (pressure, _, _) = split_fields(screens_rust::parallel::cells::cell_state(u, cell));
        sum += area * pressure[0];
    }
    sum
}
