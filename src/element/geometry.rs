//! Отображение эталонного квадрата `[-1, 1]²` на физическую прямоугольную ячейку
//! и производные базиса уже в физических координатах `(x, y)`.
//!
//! Связь координат: центр ячейки `(xc, yc)`, размеры `(hx, hy)`,
//! `x = xc + hx*ξ/2`, `y = yc + hy*η/2`. Якобиан постоянен: `|J| = hx*hy/4`.

use super::basis::{basis_derivative_eta, basis_derivative_xi};

/// Размеры ячейки `(hx, hy) = (x_max - x_min, y_max - y_min)`.
pub fn cell_size(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> (f64, f64) {
    let hx = x_max - x_min;
    let hy = y_max - y_min;

    (hx, hy)
}

/// Центр ячейки в физических координатах.
pub fn cell_center(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> (f64, f64) {
    let xc = (x_min + x_max) / 2.0;
    let yc = (y_min + y_max) / 2.0;

    (xc, yc)
}

/// Из эталонных `(ξ, η)` в физические `(x, y)`.
pub fn reference_to_physical(
    xi: f64,
    eta: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> (f64, f64) {
    let (hx, hy) = cell_size(x_min, x_max, y_min, y_max);
    let (xc, yc) = cell_center(x_min, x_max, y_min, y_max);

    let x = xc + hx * xi / 2.0;
    let y = yc + hy * eta / 2.0;

    (x, y)
}

/// Из физических `(x, y)` обратно в эталонные `(ξ, η)`.
pub fn physical_to_reference(
    x: f64,
    y: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> (f64, f64) {
    let (hx, hy) = cell_size(x_min, x_max, y_min, y_max);
    let (xc, yc) = cell_center(x_min, x_max, y_min, y_max);

    let xi = 2.0 * (x - xc) / hx;
    let eta = 2.0 * (y - yc) / hy;

    (xi, eta)
}

/// Определитель якобиана отображения эталон → физика.
pub fn jacobian_determinant(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> f64 {
    let (hx, hy) = cell_size(x_min, x_max, y_min, y_max);

    hx * hy / 4.0
}

/// Физическая производная `∂φ_m / ∂x = (2/hx) * ∂φ_m / ∂ξ`.
pub fn basis_derivative_dfi_dx(
    m: usize,
    xi: f64,
    eta: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> f64 {
    let (hx, _) = cell_size(x_min, x_max, y_min, y_max);

    2.0 / hx * basis_derivative_xi(m, xi, eta)
}

/// Физическая производная `∂φ_m / ∂y = (2/hy) * ∂φ_m / ∂η`.
pub fn basis_derivative_dfi_dy(
    m: usize,
    xi: f64,
    eta: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> f64 {
    let (_, hy) = cell_size(x_min, x_max, y_min, y_max);

    2.0 / hy * basis_derivative_eta(m, xi, eta)
}

/// Градиент базисной функции в физических координатах: `(∂φ/∂x, ∂φ/∂y)`.
pub fn basis_gradient(
    m: usize,
    xi: f64,
    eta: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> (f64, f64) {
    (
        basis_derivative_dfi_dx(m, xi, eta, x_min, x_max, y_min, y_max),
        basis_derivative_dfi_dy(m, xi, eta, x_min, x_max, y_min, y_max),
    )
}
