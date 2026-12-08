use screens_rust::element::mass::{
    apply_inverse_pressure_mass, apply_inverse_velocity_mass, modal_mass,
};
use screens_rust::element::material::rates_from_volume;

#[test]
fn pressure_rate_scales_with_bulk_and_velocity_with_inverse_density() {
    let volume_p = [1.5, -0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
    let volume_vx = [0.4, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0];
    let volume_vy = [0.0; 9];
    let slow = rates_from_volume(
        &volume_p, &volume_vx, &volume_vy, 1.0, 1.0, 0.0, 2.0, 0.0, 1.0,
    );
    let fast = rates_from_volume(
        &volume_p, &volume_vx, &volume_vy, 2.0, 4.0, 0.0, 2.0, 0.0, 1.0,
    );

    for m in 0..9 {
        let mass = modal_mass(m, 0.0, 2.0, 0.0, 1.0);
        assert!((slow.pressure[m] - 1.0 * volume_p[m] / mass).abs() < 1e-15);
        assert!((fast.pressure[m] - 4.0 * slow.pressure[m]).abs() < 1e-12);
        assert!((fast.velocity_x[m] - 0.5 * slow.velocity_x[m]).abs() < 1e-12);
        assert!(slow.velocity_y[m].abs() < 1e-15);
    }
}

#[test]
fn rates_match_inverse_physical_mass() {
    let volume_p = [2.0, 0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.25];
    let volume_vx = [0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let volume_vy = [-0.2, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let rates = rates_from_volume(
        &volume_p, &volume_vx, &volume_vy, 1.5, 2.5, 0.0, 1.0, -1.0, 1.0,
    );
    for m in 0..9 {
        let pressure = apply_inverse_pressure_mass(volume_p[m], m, 2.5, 0.0, 1.0, -1.0, 1.0);
        let vx = apply_inverse_velocity_mass(volume_vx[m], m, 1.5, 0.0, 1.0, -1.0, 1.0);
        let vy = apply_inverse_velocity_mass(volume_vy[m], m, 1.5, 0.0, 1.0, -1.0, 1.0);
        assert!((rates.pressure[m] - pressure).abs() < 1e-15);
        assert!((rates.velocity_x[m] - vx).abs() < 1e-15);
        assert!((rates.velocity_y[m] - vy).abs() < 1e-15);
    }
}
