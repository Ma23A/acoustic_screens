use screens_rust::element::mass::{
    all_modal_masses, apply_inverse_pressure_mass, apply_inverse_velocity_mass, modal_mass,
    pressure_mass, velocity_mass,
};

const EPS: f64 = 1e-12;
const CELL: (f64, f64, f64, f64) = (0.0, 2.0, 0.0, 3.0);

#[test]
fn modal_masses_match_reference_values() {
    let (x_min, x_max, y_min, y_max) = CELL;

    assert!((modal_mass(0, x_min, x_max, y_min, y_max) - 6.0).abs() < EPS);
    assert!((modal_mass(3, x_min, x_max, y_min, y_max) - 2.0).abs() < EPS);
    assert!((modal_mass(8, x_min, x_max, y_min, y_max) - 6.0 / 25.0).abs() < EPS);
}

#[test]
fn all_masses_use_mode_ordering() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let masses = all_modal_masses(x_min, x_max, y_min, y_max);

    for (m, mass) in masses.into_iter().enumerate() {
        assert!((mass - modal_mass(m, x_min, x_max, y_min, y_max)).abs() < EPS);
    }
}

#[test]
fn physical_masses_include_material_parameters() {
    let (x_min, x_max, y_min, y_max) = CELL;

    assert!((pressure_mass(0, 2.0, x_min, x_max, y_min, y_max) - 3.0).abs() < EPS);
    assert!((velocity_mass(0, 2.0, x_min, x_max, y_min, y_max) - 12.0).abs() < EPS);
}

#[test]
fn inverse_masses_divide_rhs_by_physical_mass() {
    let (x_min, x_max, y_min, y_max) = CELL;

    let pressure = apply_inverse_pressure_mass(6.0, 0, 2.0, x_min, x_max, y_min, y_max);
    let velocity = apply_inverse_velocity_mass(24.0, 0, 2.0, x_min, x_max, y_min, y_max);

    assert!((pressure - 2.0).abs() < EPS);
    assert!((velocity - 2.0).abs() < EPS);
}

#[test]
#[should_panic(expected = "номер должен")]
fn invalid_mode_panics() {
    let (x_min, x_max, y_min, y_max) = CELL;
    modal_mass(9, x_min, x_max, y_min, y_max);
}

#[test]
#[should_panic(expected = "размеры ячейки")]
fn degenerate_cell_panics() {
    modal_mass(0, 1.0, 1.0, 0.0, 3.0);
}
