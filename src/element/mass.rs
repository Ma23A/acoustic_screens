//! Локальные массы мод на прямоугольной ячейке.
//!
//! Из ортогональности Лежандра матрица массы диагональна:
//! `M_m = h_x * h_y / ((2i+1)(2j+1))`, где `m = 3*i + j`.
//! Физическая масса давления — `M_m / K`, скорости — `ρ * M_m`.

use super::geometry::cell_size;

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

/// Геометрическая масса моды `m` (без ρ и K).
pub fn modal_mass(m: usize, x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> f64 {
    assert!(m < 9, "номер должен быть от 0 до 8");
    validate_cell(x_min, x_max, y_min, y_max);

    let (hx, hy) = cell_size(x_min, x_max, y_min, y_max);
    let i = m / 3;
    let j = m % 3;

    hx * hy / ((2 * i + 1) * (2 * j + 1)) as f64
}

/// Все девять геометрических масс ячейки.
pub fn all_modal_masses(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> [f64; 9] {
    std::array::from_fn(|m| modal_mass(m, x_min, x_max, y_min, y_max))
}

/// Физическая масса давления: `M_m / K`.
pub fn pressure_mass(
    m: usize,
    bulk_modulus: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> f64 {
    assert!(
        bulk_modulus.is_finite() && bulk_modulus > 0.0,
        "модуль объёмного сжатия должен быть конечным и положительным"
    );

    modal_mass(m, x_min, x_max, y_min, y_max) / bulk_modulus
}

/// Физическая масса компоненты скорости: `ρ * M_m`.
pub fn velocity_mass(
    m: usize,
    density: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> f64 {
    assert!(
        density.is_finite() && density > 0.0,
        "плотность должна быть конечной и положительной"
    );

    density * modal_mass(m, x_min, x_max, y_min, y_max)
}

/// Делит вклад правой части давления на его физическую массу → `ṗ_m`.
pub fn apply_inverse_pressure_mass(
    rhs: f64,
    m: usize,
    bulk_modulus: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> f64 {
    assert!(rhs.is_finite(), "правая часть должна быть конечной");

    rhs / pressure_mass(m, bulk_modulus, x_min, x_max, y_min, y_max)
}

/// Делит вклад правой части скорости на её физическую массу → `v̇_m`.
pub fn apply_inverse_velocity_mass(
    rhs: f64,
    m: usize,
    density: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> f64 {
    assert!(rhs.is_finite(), "правая часть должна быть конечной");

    rhs / velocity_mass(m, density, x_min, x_max, y_min, y_max)
}
