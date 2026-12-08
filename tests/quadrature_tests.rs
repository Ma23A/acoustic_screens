use screens_rust::element::basis::basis;
use screens_rust::element::mass::modal_mass;
use screens_rust::element::quadrature::{
    face_weight, face_weight_horizontal, face_weight_vertical, gauss_1d, gauss_nodes,
    gauss_weights, integrate_volume, volume_points, volume_weight,
};

const EPS: f64 = 1e-12;
const CELL: (f64, f64, f64, f64) = (0.0, 2.0, 0.0, 3.0);

#[test]
fn gauss_nodes_and_weights_match_formula() {
    let nodes = gauss_nodes();
    let weights = gauss_weights();
    let s = (3.0_f64 / 5.0).sqrt();

    assert!((nodes[0] + s).abs() < EPS);
    assert!(nodes[1].abs() < EPS);
    assert!((nodes[2] - s).abs() < EPS);

    assert!((weights[0] - 5.0 / 9.0).abs() < EPS);
    assert!((weights[1] - 8.0 / 9.0).abs() < EPS);
    assert!((weights[2] - 5.0 / 9.0).abs() < EPS);

    let pairs = gauss_1d();
    for i in 0..3 {
        assert!((pairs[i].0 - nodes[i]).abs() < EPS);
        assert!((pairs[i].1 - weights[i]).abs() < EPS);
    }
}

#[test]
fn volume_weights_sum_to_cell_area() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let area: f64 = volume_points(x_min, x_max, y_min, y_max)
        .into_iter()
        .map(|(_, _, w)| w)
        .sum();

    assert!((area - 6.0).abs() < EPS);
}

#[test]
fn volume_weight_matches_product_formula() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let weights = gauss_weights();
    // J = hx * hy / 4 = 2 * 3 / 4 = 1.5
    let expected = weights[0] * weights[2] * 1.5;
    let actual = volume_weight(0, 2, x_min, x_max, y_min, y_max);
    assert!((actual - expected).abs() < EPS);
}

#[test]
fn face_weights_match_formula() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let w = gauss_weights();

    // vertical: |F| = hy = 3
    assert!((face_weight_vertical(1, y_min, y_max) - 3.0 * w[1] / 2.0).abs() < EPS);
    // horizontal: |F| = hx = 2
    assert!((face_weight_horizontal(0, x_min, x_max) - 2.0 * w[0] / 2.0).abs() < EPS);
    assert!((face_weight(2, 4.0) - 4.0 * w[2] / 2.0).abs() < EPS);
}

#[test]
fn integrate_constant_gives_area() {
    let (x_min, x_max, y_min, y_max) = CELL;
    let area = integrate_volume(x_min, x_max, y_min, y_max, |_xi, _eta| 1.0);
    assert!((area - 6.0).abs() < EPS);
}

#[test]
fn integrate_basis_squared_matches_modal_mass() {
    let (x_min, x_max, y_min, y_max) = CELL;

    for m in 0..9 {
        let quad = integrate_volume(x_min, x_max, y_min, y_max, |xi, eta| {
            let phi = basis(m, xi, eta);
            phi * phi
        });
        let exact = modal_mass(m, x_min, x_max, y_min, y_max);
        assert!(
            (quad - exact).abs() < EPS,
            "mode {m}: quad={quad}, exact={exact}"
        );
    }
}

#[test]
#[should_panic(expected = "номер точки Гаусса")]
fn invalid_gauss_index_panics() {
    let (x_min, x_max, y_min, y_max) = CELL;
    volume_weight(3, 0, x_min, x_max, y_min, y_max);
}
