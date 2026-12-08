//! Плоская граница двух материалов: коэффициенты отражения и передачи.
//!
//! Для падения из материала L в материал R
//! `r_p = (Z_R - Z_L) / (Z_L + Z_R)`,
//! `t_p = 2 Z_R / (Z_L + Z_R)`,
//! `T_E = 4 Z_L Z_R / (Z_L + Z_R)^2`,
//! и `|r_p|^2 + T_E = 1`.

use crate::mesh::grid::Grid;
use crate::parallel::cells::{acoustic_energy, cell_state, split_fields, DOFS_PER_CELL};

/// Интеграл профиля `b(s)` по `s ∈ [-1, 1]`: `16/15`.
pub const BUMP_INTEGRAL: f64 = 16.0 / 15.0;

/// Интеграл `b(s)^2` по `s ∈ [-1, 1]`: `256/315`.
pub const BUMP_SQUARE_INTEGRAL: f64 = 256.0 / 315.0;

fn positive_pair(z_left: f64, z_right: f64) {
    assert!(
        z_left.is_finite() && z_left > 0.0 && z_right.is_finite() && z_right > 0.0,
        "импедансы должны быть конечными и положительными"
    );
}

pub fn reflection_pressure(z_left: f64, z_right: f64) -> f64 {
    positive_pair(z_left, z_right);
    (z_right - z_left) / (z_left + z_right)
}

pub fn transmission_pressure(z_left: f64, z_right: f64) -> f64 {
    positive_pair(z_left, z_right);
    2.0 * z_right / (z_left + z_right)
}

pub fn transmission_energy(z_left: f64, z_right: f64) -> f64 {
    positive_pair(z_left, z_right);
    let sum = z_left + z_right;
    4.0 * z_left * z_right / (sum * sum)
}

/// Центр отражённого пакета, идущего вправо из `x0 < 0`, в момент `t`.
pub fn reflected_center(x0: f64, c_left: f64, t: f64) -> f64 {
    assert!(c_left.is_finite() && c_left > 0.0 && t.is_finite() && t >= 0.0);
    -x0 - c_left * t
}

/// Центр переданного пакета.
pub fn transmitted_center(x0: f64, c_left: f64, c_right: f64, t: f64) -> f64 {
    assert!(c_left.is_finite() && c_left > 0.0);
    assert!(c_right.is_finite() && c_right > 0.0 && t.is_finite() && t >= 0.0);
    c_right * (t + x0 / c_left)
}

pub fn transmitted_width(width: f64, c_left: f64, c_right: f64) -> f64 {
    assert!(width.is_finite() && width > 0.0);
    assert!(c_left.is_finite() && c_left > 0.0 && c_right.is_finite() && c_right > 0.0);
    width * c_right / c_left
}

/// Нормирующий интеграл давления падающего пакета: `A w (16/15) H`.
pub fn incident_pressure_integral(amplitude: f64, width: f64, height: f64) -> f64 {
    assert!(amplitude.is_finite() && width > 0.0 && height > 0.0);
    amplitude * width * BUMP_INTEGRAL * height
}

/// Энергия начального пакета в левом материале: `A² w (256/315) H / K_L`.
pub fn incident_energy(amplitude: f64, width: f64, height: f64, bulk_left: f64) -> f64 {
    assert!(amplitude.is_finite() && width > 0.0 && height > 0.0);
    assert!(bulk_left.is_finite() && bulk_left > 0.0);
    amplitude * amplitude * width * BUMP_SQUARE_INTEGRAL * height / bulk_left
}

pub fn observed_reflection(
    pressure_integral_left: f64,
    amplitude: f64,
    width: f64,
    height: f64,
) -> f64 {
    pressure_integral_left / incident_pressure_integral(amplitude, width, height)
}

pub fn observed_transmission(
    energy_right: f64,
    amplitude: f64,
    width: f64,
    height: f64,
    bulk_left: f64,
) -> f64 {
    energy_right / incident_energy(amplitude, width, height, bulk_left)
}

fn side_masks(grid: &Grid, x_split: f64) -> (Vec<bool>, Vec<bool>) {
    let mut left = vec![false; grid.n_active()];
    let mut right = vec![false; grid.n_active()];
    for (cell, geom) in grid.geometry.iter().enumerate() {
        if geom.x_max <= x_split {
            left[cell] = true;
        } else if geom.x_min >= x_split {
            right[cell] = true;
        } else {
            panic!("ячейка пересекает материальную границу x={x_split}");
        }
    }
    (left, right)
}

/// Интеграл давления по ячейкам маски. Ненулевые моды в интеграл не входят.
pub fn pressure_integral(grid: &Grid, u: &[f64], mask: &[bool]) -> f64 {
    assert_eq!(u.len(), grid.n_active() * DOFS_PER_CELL);
    assert_eq!(mask.len(), grid.n_active());
    let mut sum = 0.0;
    for (cell, &take) in mask.iter().enumerate() {
        if !take {
            continue;
        }
        let geom = grid.geometry[cell];
        let area = (geom.x_max - geom.x_min) * (geom.y_max - geom.y_min);
        let (p, _, _) = split_fields(cell_state(u, cell));
        sum += area * p[0];
    }
    sum
}

/// Знаковый коэффициент отражения и доля энергии справа от `x_split`.
pub fn split_observations(
    grid: &Grid,
    u: &[f64],
    x_split: f64,
    amplitude: f64,
    width: f64,
    bulk_left: f64,
) -> (f64, f64) {
    let (left, right) = side_masks(grid, x_split);
    let (_, _, y0, y1) = grid.domain_bounds();
    let height = y1 - y0;
    let r = observed_reflection(pressure_integral(grid, u, &left), amplitude, width, height);
    let energy_right = acoustic_energy(u, &grid.geometry, &grid.materials, Some(&right));
    let t = observed_transmission(energy_right, amplitude, width, height, bulk_left);
    (r, t)
}
