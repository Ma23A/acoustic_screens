use screens_rust::flux::boundary::{
    absorbing_boundary, absorbing_outlet_loss, boundary_numerical_loss, rigid_boundary,
};

const EPS: f64 = 1e-15;

#[test]
fn rigid_sets_zero_outward_speed() {
    let state = rigid_boundary(2.0, 1.0, 1.0);
    assert!((state.u_b).abs() < EPS);
    assert!((state.p_b - 3.0).abs() < EPS);
}

#[test]
fn absorbing_halves_outgoing_characteristic() {
    let state = absorbing_boundary(2.0, 2.0, 1.0);
    assert!((state.p_b - 2.0).abs() < EPS);
    assert!((state.u_b - 2.0).abs() < EPS);
}

#[test]
fn boundary_loss_formulas() {
    assert!((boundary_numerical_loss(2.0, 1.0, 0.5) - 0.5).abs() < EPS);
    assert!((absorbing_outlet_loss(3.0, 2.0) - 12.0).abs() < EPS);
}
