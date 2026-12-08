use screens_rust::element::basis::basis;
use screens_rust::element::geometry::{basis_derivative_dfi_dx, basis_derivative_dfi_dy};
use screens_rust::element::mass::modal_mass;
use screens_rust::element::quadrature::integrate_volume;
use screens_rust::element::volume::{
    derivative_matrix_x, derivative_matrix_y, evaluate_field, pressure_volume_term,
    source_load_vector, velocity_volume_terms,
};

const EPS: f64 = 1e-12;
const CELL: (f64, f64, f64, f64) = (0.0, 2.0, 0.0, 3.0);

#[test]
fn evaluate_field_reconstructs_linear_combination() {
    let mut coeffs = [0.0; 9];
    coeffs[0] = 2.0;
    coeffs[4] = -1.5;

    let xi = 0.5;
    let eta = 0.25;
    let expected = 2.0 * basis(0, xi, eta) - 1.5 * basis(4, xi, eta);
    let actual = evaluate_field(&coeffs, xi, eta);

    assert!((actual - expected).abs() < EPS);
}

#[test]
fn derivative_matrices_match_direct_quadrature() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let dx = derivative_matrix_x(x_min, x_max, y_min, y_max);
    let dy = derivative_matrix_y(x_min, x_max, y_min, y_max);

    for m in 0..9 {
        for n in 0..9 {
            let expected_x = integrate_volume(x_min, x_max, y_min, y_max, |xi, eta| {
                basis_derivative_dfi_dx(m, xi, eta, x_min, x_max, y_min, y_max) * basis(n, xi, eta)
            });
            let expected_y = integrate_volume(x_min, x_max, y_min, y_max, |xi, eta| {
                basis_derivative_dfi_dy(m, xi, eta, x_min, x_max, y_min, y_max) * basis(n, xi, eta)
            });

            assert!((dx[m][n] - expected_x).abs() < EPS);
            assert!((dy[m][n] - expected_y).abs() < EPS);
        }
    }
}

#[test]
fn constant_test_mode_gives_zero_pressure_volume_term() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let mut vx = [0.0; 9];
    let mut vy = [0.0; 9];
    vx[0] = 1.0;
    vy[3] = 2.0;

    let bp = pressure_volume_term(&vx, &vy, x_min, x_max, y_min, y_max);
    // ∂φ_0 = 0 ⇒ (b_p)_0 = 0
    assert!(bp[0].abs() < EPS);
}

#[test]
fn velocity_volume_terms_match_matrix_product() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let mut pressure = [0.0; 9];
    pressure[0] = 4.0;
    pressure[5] = -1.0;

    let (bvx, bvy) = velocity_volume_terms(&pressure, x_min, x_max, y_min, y_max);
    let dx = derivative_matrix_x(x_min, x_max, y_min, y_max);
    let dy = derivative_matrix_y(x_min, x_max, y_min, y_max);

    // У постоянной тестовой функции градиент нулевой.
    assert!(bvx[0].abs() < EPS);
    assert!(bvy[0].abs() < EPS);

    for m in 0..9 {
        let expected_x: f64 = (0..9).map(|n| dx[m][n] * pressure[n]).sum();
        let expected_y: f64 = (0..9).map(|n| dy[m][n] * pressure[n]).sum();
        assert!((bvx[m] - expected_x).abs() < EPS);
        assert!((bvy[m] - expected_y).abs() < EPS);
    }
}

#[test]
fn source_load_for_constant_source_matches_mass() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let bf = source_load_vector(x_min, x_max, y_min, y_max, |_x, _y| 1.0);

    assert!((bf[0] - modal_mass(0, x_min, x_max, y_min, y_max)).abs() < EPS);
    for m in 1..9 {
        assert!(bf[m].abs() < EPS, "bf[{m}] = {}", bf[m]);
    }
}

#[test]
fn pressure_volume_term_matches_matrix_product() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let mut vx = [0.0; 9];
    let mut vy = [0.0; 9];
    vx[1] = 1.0;
    vy[2] = -0.5;

    let bp = pressure_volume_term(&vx, &vy, x_min, x_max, y_min, y_max);
    let dx = derivative_matrix_x(x_min, x_max, y_min, y_max);
    let dy = derivative_matrix_y(x_min, x_max, y_min, y_max);

    for m in 0..9 {
        let expected: f64 = (0..9).map(|n| dx[m][n] * vx[n] + dy[m][n] * vy[n]).sum();
        assert!((bp[m] - expected).abs() < EPS);
    }
}
