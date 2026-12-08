use screens_rust::element::basis::{basis, basis_derivative_eta, basis_derivative_xi};

#[test]
fn constant_mode() {
    let value = basis(0, 0.4, -0.2);
    assert!((value - 1.0).abs() < 1e-12);
}

#[test]
fn mixed_mode() {
    let value = basis(4, 0.5, 0.25);
    assert!((value - 0.125).abs() < 1e-12);
}

#[test]
fn test_basis_derivative_xi() {
    let result = basis_derivative_xi(4, 0.5, 0.25);
    assert!((result - 0.25).abs() < 1e-12);
}

#[test]
fn test_basis_derivative_eta() {
    let result = basis_derivative_eta(4, 0.5, 0.25);
    assert!((result - 0.5).abs() < 1e-12);
}
