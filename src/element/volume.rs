//! Объёмные вклады слабой формы на одной ячейке.
//!
//! Для давления: `(b_p)_m = ∫_E ∇φ_m · v dA`.
//! Для скорости: `(b_v)_m = ∫_E p ∇φ_m dA` (отдельно по x и y).
//! Матрицы производных: строка — тестовая функция, столбец — мода поля.

use super::basis::basis;
use super::geometry::{basis_derivative_dfi_dx, basis_derivative_dfi_dy, reference_to_physical};
use super::quadrature::{integrate_volume, volume_points};

fn validate_cell(x_min: f64, x_max: f64, y_min: f64, y_max: f64) {
    assert!(
        x_min.is_finite() && x_max.is_finite() && y_min.is_finite() && y_max.is_finite(),
        "координаты ячейки должны быть конечными"
    );
    assert!(
        x_max > x_min && y_max > y_min,
        "размеры ячейки должны быть положительными"
    );
}

/// Восстановление поля из 9 модальных коэффициентов: Σ u_n φ_n(ξ, η).
pub fn evaluate_field(coefficients: &[f64; 9], xi: f64, eta: f64) -> f64 {
    let mut value = 0.0;
    for (n, &coeff) in coefficients.iter().enumerate() {
        assert!(coeff.is_finite(), "коэффициенты поля должны быть конечными");
        value += coeff * basis(n, xi, eta);
    }
    value
}

/// Матрица D^x_{mn} = ∫_E (∂φ_m/∂x) φ_n dA.
/// Строка m — тестовая функция, столбец n — мода поля.
pub fn derivative_matrix_x(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> [[f64; 9]; 9] {
    validate_cell(x_min, x_max, y_min, y_max);

    let points = volume_points(x_min, x_max, y_min, y_max);
    let mut matrix = [[0.0; 9]; 9];

    for (xi, eta, w) in points {
        for m in 0..9 {
            let dphim_dx = basis_derivative_dfi_dx(m, xi, eta, x_min, x_max, y_min, y_max);
            for n in 0..9 {
                matrix[m][n] += w * dphim_dx * basis(n, xi, eta);
            }
        }
    }

    matrix
}

/// Матрица `D^y_{mn} = ∫_E (∂φ_m/∂y) φ_n dA`.
pub fn derivative_matrix_y(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> [[f64; 9]; 9] {
    validate_cell(x_min, x_max, y_min, y_max);

    let points = volume_points(x_min, x_max, y_min, y_max);
    let mut matrix = [[0.0; 9]; 9];

    for (xi, eta, w) in points {
        for m in 0..9 {
            let dphim_dy = basis_derivative_dfi_dy(m, xi, eta, x_min, x_max, y_min, y_max);
            for n in 0..9 {
                matrix[m][n] += w * dphim_dy * basis(n, xi, eta);
            }
        }
    }

    matrix
}

fn mat_vec(matrix: &[[f64; 9]; 9], vector: &[f64; 9]) -> [f64; 9] {
    let mut result = [0.0; 9];
    for m in 0..9 {
        let mut sum = 0.0;
        for n in 0..9 {
            assert!(
                vector[n].is_finite(),
                "модальные коэффициенты должны быть конечными"
            );
            sum += matrix[m][n] * vector[n];
        }
        result[m] = sum;
    }
    result
}

/// Объёмный вклад в уравнение давления: `D^x v_x + D^y v_y`.
pub fn pressure_volume_term(
    vx: &[f64; 9],
    vy: &[f64; 9],
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> [f64; 9] {
    let dx = derivative_matrix_x(x_min, x_max, y_min, y_max);
    let dy = derivative_matrix_y(x_min, x_max, y_min, y_max);

    let term_x = mat_vec(&dx, vx);
    let term_y = mat_vec(&dy, vy);

    std::array::from_fn(|m| term_x[m] + term_y[m])
}

/// Объёмные вклады в уравнения `v_x` и `v_y`: `(D^x p, D^y p)`.
pub fn velocity_volume_terms(
    pressure: &[f64; 9],
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> ([f64; 9], [f64; 9]) {
    let dx = derivative_matrix_x(x_min, x_max, y_min, y_max);
    let dy = derivative_matrix_y(x_min, x_max, y_min, y_max);

    (mat_vec(&dx, pressure), mat_vec(&dy, pressure))
}

/// Вектор нагрузки источника: `(b_f)_m = ∫_E φ_m f(x, y) dA`.
/// Дальше его ещё делят на массу давления (`K / M_m` снаружи).
pub fn source_load_vector<F>(x_min: f64, x_max: f64, y_min: f64, y_max: f64, source: F) -> [f64; 9]
where
    F: Fn(f64, f64) -> f64,
{
    validate_cell(x_min, x_max, y_min, y_max);

    std::array::from_fn(|m| {
        integrate_volume(x_min, x_max, y_min, y_max, |xi, eta| {
            let (x, y) = reference_to_physical(xi, eta, x_min, x_max, y_min, y_max);
            let f = source(x, y);
            assert!(f.is_finite(), "источник должен быть конечным");
            basis(m, xi, eta) * f
        })
    })
}
