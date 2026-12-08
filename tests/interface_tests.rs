use screens_rust::flux::acoustic::{impedance, sound_speed};
use screens_rust::flux::interface::{
    incident_energy, incident_pressure_integral, observed_reflection, observed_transmission,
    pressure_integral, reflected_center, reflection_pressure, split_observations,
    transmission_energy, transmission_pressure, transmitted_center, transmitted_width,
    BUMP_INTEGRAL, BUMP_SQUARE_INTEGRAL,
};
use screens_rust::io::case::CaseInput;
use screens_rust::mesh::grid::{
    uniform_faces, Grid, GridSpec, MaterialRegion, ScreenSpec, BC_RIGID,
};
use screens_rust::parallel::cells::{cell_state_mut, DOFS_PER_CELL};
use screens_rust::solver::{bump1d, Solver};

fn sample_integral(samples: usize, f: impl Fn(f64) -> f64) -> f64 {
    let mut acc = 0.0;
    for i in 0..samples {
        let s = -1.0 + (i as f64 + 0.5) * 2.0 / samples as f64;
        acc += f(s);
    }
    acc * 2.0 / samples as f64
}

#[test]
fn bump_integrals_match_the_closed_form() {
    let linear = sample_integral(200_000, bump1d);
    let square = sample_integral(200_000, |s| bump1d(s).powi(2));
    assert!((linear - BUMP_INTEGRAL).abs() < 1e-8, "{linear}");
    assert!((square - BUMP_SQUARE_INTEGRAL).abs() < 1e-8, "{square}");
}

#[test]
fn two_material_coefficients_of_the_reference_pair() {
    let z_left = impedance(1.0, 1.0);
    let z_right = impedance(2.0, 2.0);
    let rp = reflection_pressure(z_left, z_right);
    let tp = transmission_pressure(z_left, z_right);
    let te = transmission_energy(z_left, z_right);
    assert!((rp - 1.0 / 3.0).abs() < 1e-15);
    assert!((tp - 4.0 / 3.0).abs() < 1e-15);
    assert!((te - 8.0 / 9.0).abs() < 1e-15);
    assert!((rp * rp + te - 1.0).abs() < 1e-15);
    assert!((reflection_pressure(1.0, 1.0)).abs() < 1e-15);
    assert!((transmission_energy(1.0, 1.0) - 1.0).abs() < 1e-15);
}

#[test]
fn split_packet_centers_for_the_interface_case() {
    let x0 = -1.75;
    let t = 3.0;
    let c = sound_speed(1.0, 1.0);
    assert!((reflected_center(x0, c, t) + 1.25).abs() < 1e-15);
    assert!((transmitted_center(x0, c, c, t) - 1.25).abs() < 1e-15);
    assert!((transmitted_width(0.5, 1.0, 2.0) - 1.0).abs() < 1e-15);
}

#[test]
fn observers_recover_prescribed_integrals() {
    let amplitude = 1.0;
    let width = 0.5;
    let height = 1.0;
    let pressure = (1.0 / 3.0) * incident_pressure_integral(amplitude, width, height);
    let energy = (8.0 / 9.0) * incident_energy(amplitude, width, height, 1.0);
    let r = observed_reflection(pressure, amplitude, width, height);
    let t = observed_transmission(energy, amplitude, width, height, 1.0);
    assert!((r - 1.0 / 3.0).abs() < 1e-15);
    assert!((t - 8.0 / 9.0).abs() < 1e-15);
}

#[test]
fn pressure_integral_uses_only_the_mean_mode() {
    let grid = Grid::build(&GridSpec {
        xfaces: uniform_faces(2, -1.0, 1.0),
        yfaces: uniform_faces(1, 0.0, 1.0),
        screen: ScreenSpec::None,
        materials: vec![MaterialRegion {
            x_min: -1.0,
            x_max: 1.0,
            y_min: 0.0,
            y_max: 1.0,
            density: 1.0,
            bulk_modulus: 1.0,
        }],
        outer_boundary: [BC_RIGID; 4],
        screen_boundary: [BC_RIGID; 4],
        outer_coat: [[0.0; 3]; 4],
        screen_coat: [[0.0; 3]; 4],
        receivers: Vec::new(),
    });
    let mut u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    cell_state_mut(&mut u, 0)[0] = 2.0;
    cell_state_mut(&mut u, 0)[1] = 9.0;
    cell_state_mut(&mut u, 1)[0] = 4.0;
    let mut left = vec![false; 2];
    left[0] = true;
    let integral = pressure_integral(&grid, &u, &left);
    assert!((integral - 2.0).abs() < 1e-15, "{integral}");
}

#[test]
fn interface_packet_splits_with_the_expected_signs() {
    let case = two_material_case();
    let mut solver = Solver::from_case(&case);
    solver.run();
    let (reflection, transmission) =
        split_observations(&solver.grid, &solver.u, 0.0, 1.0, 0.35, 1.0);
    assert!((reflection - 1.0 / 3.0).abs() < 0.05, "r_obs={reflection}");
    assert!(
        (transmission - 8.0 / 9.0).abs() < 0.05,
        "T_obs={transmission}"
    );
    assert!(
        (reflection * reflection + transmission - 1.0).abs() < 0.05,
        "balance r={reflection} T={transmission}"
    );
    assert!(solver.energy_defect() < 1e-6, "{}", solver.energy_defect());
}

fn two_material_case() -> CaseInput {
    let xfaces = face_line(16, -2.0, 2.0);
    let yfaces = face_line(1, 0.0, 1.0);
    let text = format!(
        "\
version 1
id mini_interface
epoch two
xfaces {xfaces}
yfaces {yfaces}
screen none
materials 2 -2 0 0 1 1 1 0 2 0 1 2 2
outer_boundary 2 2 1 1
screen_boundary 1 1 1 1
outer_coat 0 0 0 0 0 0 0 0 0 0 0 0
screen_coat 0 0 0 0 0 0 0 0 0 0 0 0
initial planar_packet 1 -0.9 0.35 0 1
source none
units 3 length normalized_length time normalized_time pressure normalized_pressure
scales 1 1 1
omega 0
receivers 0
time 0.004 1 400 0 400
limits_abs 1 backend 1
limits_rel 1 backend 0
"
    );
    CaseInput::parse(&text).expect("мини-случай двух материалов")
}

fn face_line(n: usize, start: f64, end: f64) -> String {
    let h = (end - start) / n as f64;
    let mut text = format!("{}", n + 1);
    for k in 0..=n {
        text.push_str(&format!(" {}", start + k as f64 * h));
    }
    text
}
