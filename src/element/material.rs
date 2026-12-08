//! Объёмные скорости мод с плотностью и модулем сжатия ячейки.
//!
//! Геометрические интегралы слабой формы не содержат ρ и K.
//! Физические производные коэффициентов получаются делением на массы
//! `M_m / K` для давления и `ρ M_m` для скорости:
//! `ṗ_m = K (b_p)_m / M_m`, `v̇_m = (b_v)_m / (ρ M_m)`.

use super::mass::modal_mass;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalRates {
    pub pressure: [f64; 9],
    pub velocity_x: [f64; 9],
    pub velocity_y: [f64; 9],
}

fn validate_material(density: f64, bulk_modulus: f64) {
    assert!(
        density.is_finite() && density > 0.0,
        "плотность должна быть конечной и положительной"
    );
    assert!(
        bulk_modulus.is_finite() && bulk_modulus > 0.0,
        "модуль объёмного сжатия должен быть конечным и положительным"
    );
}

/// Переводит геометрические объёмные вклады в скорости модальных коэффициентов.
pub fn rates_from_volume(
    pressure_volume: &[f64; 9],
    vx_volume: &[f64; 9],
    vy_volume: &[f64; 9],
    density: f64,
    bulk_modulus: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> ModalRates {
    validate_material(density, bulk_modulus);
    let mut pressure = [0.0; 9];
    let mut velocity_x = [0.0; 9];
    let mut velocity_y = [0.0; 9];
    for m in 0..9 {
        assert!(
            pressure_volume[m].is_finite() && vx_volume[m].is_finite() && vy_volume[m].is_finite(),
            "объёмные вклады должны быть конечными"
        );
        let mass = modal_mass(m, x_min, x_max, y_min, y_max);
        pressure[m] = bulk_modulus * pressure_volume[m] / mass;
        velocity_x[m] = vx_volume[m] / (density * mass);
        velocity_y[m] = vy_volume[m] / (density * mass);
    }
    ModalRates {
        pressure,
        velocity_x,
        velocity_y,
    }
}
