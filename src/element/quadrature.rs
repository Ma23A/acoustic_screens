//! Квадратуры Гаусса для объёма и граней (3 точки по каждому направлению).
//!
//! На эталоне узлы `±√(3/5), 0` и веса `5/9, 8/9, 5/9`.
//! Объёмный вес точки `(g, h)` — `w_g * w_h * |J|`.
//! Вес на грани длины `|F|` — `|F| * w_g / 2` (физический вес из задания).

use super::geometry::{cell_size, jacobian_determinant};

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

fn validate_gauss_index(g: usize) {
    assert!(g < 3, "номер точки Гаусса должен быть от 0 до 2");
}

/// Узлы 1D-квадратуры Гаусса на `[-1, 1]`.
pub fn gauss_nodes() -> [f64; 3] {
    let s = (3.0_f64 / 5.0).sqrt();
    [-s, 0.0, s]
}

/// Веса 1D-квадратуры Гаусса на `[-1, 1]`.
pub fn gauss_weights() -> [f64; 3] {
    [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
}

/// Пары `(узел, вес)` для трёх точек Гаусса.
pub fn gauss_1d() -> [(f64, f64); 3] {
    let nodes = gauss_nodes();
    let weights = gauss_weights();
    [
        (nodes[0], weights[0]),
        (nodes[1], weights[1]),
        (nodes[2], weights[2]),
    ]
}

/// Физический вес объёмной точки `(g, h)`: `w_g * w_h * |J|`.
pub fn volume_weight(g: usize, h: usize, x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> f64 {
    validate_gauss_index(g);
    validate_gauss_index(h);
    validate_cell(x_min, x_max, y_min, y_max);

    let weights = gauss_weights();
    weights[g] * weights[h] * jacobian_determinant(x_min, x_max, y_min, y_max)
}

/// Девять объёмных точек `(ξ, η, вес)` на ячейке.
pub fn volume_points(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> [(f64, f64, f64); 9] {
    validate_cell(x_min, x_max, y_min, y_max);

    let nodes = gauss_nodes();
    let mut points = [(0.0, 0.0, 0.0); 9];
    let mut k = 0;
    for g in 0..3 {
        for h in 0..3 {
            points[k] = (
                nodes[g],
                nodes[h],
                volume_weight(g, h, x_min, x_max, y_min, y_max),
            );
            k += 1;
        }
    }
    points
}

/// Физический вес точки Гаусса на грани длины `|F|`: `|F| * w_g / 2`.
pub fn face_weight(g: usize, face_length: f64) -> f64 {
    validate_gauss_index(g);
    assert!(
        face_length.is_finite() && face_length > 0.0,
        "длина грани должна быть конечной и положительной"
    );

    face_length * gauss_weights()[g] / 2.0
}

/// Вес на вертикальной грани (длина = `y_max - y_min`).
pub fn face_weight_vertical(g: usize, y_min: f64, y_max: f64) -> f64 {
    assert!(
        y_min.is_finite() && y_max.is_finite() && y_max > y_min,
        "вертикальная грань должна иметь положительную длину"
    );
    let hy = y_max - y_min;
    face_weight(g, hy)
}

/// Вес на горизонтальной грани (длина = `x_max - x_min`).
pub fn face_weight_horizontal(g: usize, x_min: f64, x_max: f64) -> f64 {
    assert!(
        x_min.is_finite() && x_max.is_finite() && x_max > x_min,
        "горизонтальная грань должна иметь положительную длину"
    );
    let hx = x_max - x_min;
    face_weight(g, hx)
}

/// Интеграл `f(ξ, η)` по ячейке квадратурой 3×3.
pub fn integrate_volume<F>(x_min: f64, x_max: f64, y_min: f64, y_max: f64, f: F) -> f64
where
    F: Fn(f64, f64) -> f64,
{
    volume_points(x_min, x_max, y_min, y_max)
        .into_iter()
        .map(|(xi, eta, w)| w * f(xi, eta))
        .sum()
}

/// Площадь прямоугольной ячейки `h_x * h_y`.
pub fn cell_area(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> f64 {
    validate_cell(x_min, x_max, y_min, y_max);
    let (hx, hy) = cell_size(x_min, x_max, y_min, y_max);
    hx * hy
}
