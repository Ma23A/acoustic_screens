use screens_rust::element::mass::modal_mass;
use screens_rust::element::volume::{derivative_matrix_x, derivative_matrix_y, evaluate_field};
use screens_rust::parallel::faces::side_reference;
use screens_rust::solver::project_pressure_field;
use screens_rust::{io::case::CaseInput, mesh::grid::Grid};

const POLY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.5, 0.0, 1.5]];

fn poly(i: usize, x: f64) -> f64 {
    let [a, b, c] = POLY[i];
    a + x * (b + x * c)
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .enumerate()
        .flat_map(|(i, x)| b.iter().enumerate().map(move |(j, y)| (i + j, x * y)))
        .filter(|(k, _)| k % 2 == 0)
        .map(|(k, v)| 2.0 * v / (k + 1) as f64)
        .sum()
}

#[test]
fn all_mass_and_derivative_entries_match_exact_polynomial_integrals() {
    let (x0, x1, y0, y1) = (-1.0, 2.0, 0.25, 1.75);
    let dx = derivative_matrix_x(x0, x1, y0, y1);
    let dy = derivative_matrix_y(x0, x1, y0, y1);
    let (hx, hy) = (x1 - x0, y1 - y0);
    let derivative = |i: usize| [POLY[i][1], 2.0 * POLY[i][2]];
    for m in 0..9 {
        let (i, j) = (m / 3, m % 3);
        for n in 0..9 {
            let (k, l) = (n / 3, n % 3);
            let iy = inner(&POLY[j], &POLY[l]);
            let ix = inner(&POLY[i], &POLY[k]);
            let mass_entry = if m == n {
                modal_mass(m, x0, x1, y0, y1)
            } else {
                0.0
            };
            assert!((mass_entry - hx * hy * ix * iy / 4.0).abs() <= 1e-12);
            assert!((dx[m][n] - hy * inner(&derivative(i), &POLY[k]) * iy / 2.0).abs() <= 1e-12);
            assert!((dy[m][n] - hx * ix * inner(&derivative(j), &POLY[l]) / 2.0).abs() <= 1e-12);
        }
    }
}

#[test]
fn reproduces_all_nine_modes_and_their_ordered_side_traces() {
    let mut case = CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap();
    case.xfaces = vec![0.0, 4.0];
    case.yfaces = vec![0.0, 2.0];
    case.receivers.clear();
    let grid = Grid::build(&case.to_grid_spec());
    for m in 0..9 {
        let projected = project_pressure_field(&grid, |x, y| {
            poly(m / 3, x / 2.0 - 1.0) * poly(m % 3, y - 1.0)
        });
        let coefficients: [f64; 9] = projected[..9].try_into().unwrap();
        for (n, &value) in coefficients.iter().enumerate() {
            assert!((value - f64::from(m == n)).abs() <= 1e-12, "m={m} n={n}");
        }
        for g in [-(0.6_f64).sqrt(), 0.0, (0.6_f64).sqrt()] {
            let expected = [
                poly(m / 3, -1.0) * poly(m % 3, g),
                poly(m / 3, 1.0) * poly(m % 3, g),
                poly(m / 3, g) * poly(m % 3, -1.0),
                poly(m / 3, g) * poly(m % 3, 1.0),
            ];
            for (side, expected) in expected.into_iter().enumerate() {
                let (xi, eta) = side_reference(side, g);
                assert!((evaluate_field(&coefficients, xi, eta) - expected).abs() <= 1e-12);
            }
        }
    }
}
