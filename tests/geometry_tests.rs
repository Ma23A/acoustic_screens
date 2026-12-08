use screens_rust::element::geometry::{
    basis_derivative_dfi_dx, basis_derivative_dfi_dy, basis_gradient, cell_center, cell_size,
    jacobian_determinant, physical_to_reference, reference_to_physical,
};

const EPS: f64 = 1e-12;

/// Ячейка [0, 2] × [1, 4]: hx = 2, hy = 3, центр (1, 2.5).
fn sample_cell() -> (f64, f64, f64, f64) {
    (0.0, 2.0, 1.0, 4.0)
}

#[test]
fn cell_size_basic() {
    let (x_min, x_max, y_min, y_max) = sample_cell();
    let (hx, hy) = cell_size(x_min, x_max, y_min, y_max);
    assert!((hx - 2.0).abs() < EPS);
    assert!((hy - 3.0).abs() < EPS);
}

#[test]
fn cell_center_basic() {
    let (x_min, x_max, y_min, y_max) = sample_cell();
    let (xc, yc) = cell_center(x_min, x_max, y_min, y_max);
    assert!((xc - 1.0).abs() < EPS);
    assert!((yc - 2.5).abs() < EPS);
}

#[test]
fn reference_to_physical_corners() {
    let (x_min, x_max, y_min, y_max) = sample_cell();

    let (x, y) = reference_to_physical(-1.0, -1.0, x_min, x_max, y_min, y_max);
    assert!((x - x_min).abs() < EPS);
    assert!((y - y_min).abs() < EPS);

    let (x, y) = reference_to_physical(1.0, 1.0, x_min, x_max, y_min, y_max);
    assert!((x - x_max).abs() < EPS);
    assert!((y - y_max).abs() < EPS);

    let (x, y) = reference_to_physical(0.0, 0.0, x_min, x_max, y_min, y_max);
    assert!((x - 1.0).abs() < EPS);
    assert!((y - 2.5).abs() < EPS);
}

#[test]
fn physical_to_reference_corners() {
    let (x_min, x_max, y_min, y_max) = sample_cell();

    let (xi, eta) = physical_to_reference(x_min, y_min, x_min, x_max, y_min, y_max);
    assert!((xi + 1.0).abs() < EPS);
    assert!((eta + 1.0).abs() < EPS);

    let (xi, eta) = physical_to_reference(x_max, y_max, x_min, x_max, y_min, y_max);
    assert!((xi - 1.0).abs() < EPS);
    assert!((eta - 1.0).abs() < EPS);
}

#[test]
fn mapping_roundtrip() {
    let (x_min, x_max, y_min, y_max) = sample_cell();
    let xi0 = 0.3;
    let eta0 = -0.7;

    let (x, y) = reference_to_physical(xi0, eta0, x_min, x_max, y_min, y_max);
    let (xi, eta) = physical_to_reference(x, y, x_min, x_max, y_min, y_max);

    assert!((xi - xi0).abs() < EPS);
    assert!((eta - eta0).abs() < EPS);
}

#[test]
fn jacobian_matches_formula() {
    let (x_min, x_max, y_min, y_max) = sample_cell();
    // J = hx * hy / 4 = 2 * 3 / 4 = 1.5
    let j = jacobian_determinant(x_min, x_max, y_min, y_max);
    assert!((j - 1.5).abs() < EPS);
}

#[test]
fn physical_derivatives_mode4() {
    // m = 4 → (i, j) = (1, 1), φ = ξ η
    // ∂φ/∂ξ = η, ∂φ/∂η = ξ
    // ∇φ = (2/hx · η, 2/hy · ξ)
    let (x_min, x_max, y_min, y_max) = sample_cell();
    let xi = 0.5;
    let eta = 0.25;
    let hx = 2.0;
    let hy = 3.0;

    let dfdx = basis_derivative_dfi_dx(4, xi, eta, x_min, x_max, y_min, y_max);
    let dfdy = basis_derivative_dfi_dy(4, xi, eta, x_min, x_max, y_min, y_max);

    assert!((dfdx - 2.0 / hx * eta).abs() < EPS);
    assert!((dfdy - 2.0 / hy * xi).abs() < EPS);

    let (gx, gy) = basis_gradient(4, xi, eta, x_min, x_max, y_min, y_max);
    assert!((gx - dfdx).abs() < EPS);
    assert!((gy - dfdy).abs() < EPS);
}

#[test]
fn constant_mode_has_zero_gradient() {
    let (x_min, x_max, y_min, y_max) = sample_cell();
    let (gx, gy) = basis_gradient(0, 0.4, -0.2, x_min, x_max, y_min, y_max);
    assert!(gx.abs() < EPS);
    assert!(gy.abs() < EPS);
}
