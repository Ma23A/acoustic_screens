use screens_rust::flux::acoustic::{
    canonical_normal, impedance, interior_dissipation_density, interior_flux,
    interior_flux_from_velocity, normal_speed, orient_flux, oriented_normal_speed,
    oriented_pressure_vector, sound_speed, OWNER_LEFT, OWNER_RIGHT,
};

const EPS: f64 = 1e-15;

#[test]
fn impedance_and_sound_speed() {
    assert!((impedance(1.0, 1.0) - 1.0).abs() < EPS);
    assert!((impedance(4.0, 1.0) - 2.0).abs() < EPS);
    assert!((impedance(1.0, 9.0) - 3.0).abs() < EPS);
    assert!((sound_speed(4.0, 1.0) - 0.5).abs() < EPS);
    assert!((sound_speed(1.0, 9.0) - 3.0).abs() < EPS);
}

#[test]
fn description_example_constant_jump() {
    let flux = interior_flux(1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
    assert!((flux.p_star - 0.5).abs() < EPS);
    assert!((flux.u_star - 0.5).abs() < EPS);

    assert!((oriented_normal_speed(flux.u_star, OWNER_LEFT) - 0.5).abs() < EPS);
    assert!((oriented_normal_speed(flux.u_star, OWNER_RIGHT) + 0.5).abs() < EPS);

    let left = orient_flux(flux, true, OWNER_LEFT);
    assert!((left.u_e_star - 0.5).abs() < EPS);
    assert!((left.p_n_x - 0.5).abs() < EPS);
    assert!(left.p_n_y.abs() < EPS);

    let right = orient_flux(flux, true, OWNER_RIGHT);
    assert!((right.u_e_star + 0.5).abs() < EPS);
    assert!((right.p_n_x + 0.5).abs() < EPS);
    assert!(right.p_n_y.abs() < EPS);
}

#[test]
fn continuous_state_reproduces_itself() {
    let flux = interior_flux(2.0, -0.5, 1.5, 2.0, -0.5, 3.0);
    assert!((flux.p_star - 2.0).abs() < EPS);
    assert!((flux.u_star + 0.5).abs() < EPS);
    assert!(interior_dissipation_density(2.0, -0.5, 1.5, 2.0, -0.5, 3.0).abs() < EPS);
}

#[test]
fn normal_speed_and_canonical_normal() {
    assert_eq!(canonical_normal(true), (1.0, 0.0));
    assert_eq!(canonical_normal(false), (0.0, 1.0));
    assert!((normal_speed(1.0, 2.0, 1.0, 0.0) - 1.0).abs() < EPS);
    assert!((normal_speed(1.0, 2.0, 0.0, 1.0) - 2.0).abs() < EPS);
}

#[test]
fn interior_flux_from_velocity_projects_onto_normal() {
    let vertical = interior_flux_from_velocity(1.0, 0.0, 7.0, 1.0, 0.0, 0.0, 9.0, 1.0, true);
    let expected_v = interior_flux(1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
    assert!((vertical.p_star - expected_v.p_star).abs() < EPS);
    assert!((vertical.u_star - expected_v.u_star).abs() < EPS);

    let horizontal = interior_flux_from_velocity(0.0, 3.0, 1.0, 1.0, 0.0, 5.0, 0.0, 1.0, false);
    let expected_h = interior_flux(0.0, 1.0, 1.0, 0.0, 0.0, 1.0);
    assert!((horizontal.p_star - expected_h.p_star).abs() < EPS);
    assert!((horizontal.u_star - expected_h.u_star).abs() < EPS);
}

#[test]
fn oriented_pressure_vector_flips_with_owner() {
    let (lx, ly) = oriented_pressure_vector(2.0, 0.0, 1.0, OWNER_LEFT);
    let (rx, ry) = oriented_pressure_vector(2.0, 0.0, 1.0, OWNER_RIGHT);
    assert!(lx.abs() < EPS && (ly - 2.0).abs() < EPS);
    assert!(rx.abs() < EPS && (ry + 2.0).abs() < EPS);
}

#[test]
fn dissipation_positive_for_pressure_jump() {
    let d = interior_dissipation_density(1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
    assert!((d - 0.5).abs() < EPS);
}

#[test]
#[should_panic(expected = "импедансы")]
fn non_positive_impedance_panics() {
    let _ = interior_flux(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
}
