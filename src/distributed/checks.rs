//! Сравнение полей, бюджета и историй приёмников.

use crate::element::mass::modal_mass;
use crate::mesh::grid::Grid;
use crate::parallel::cells::{cell_state, split_fields, DOFS_PER_CELL, N_MODES};
use crate::solver::IntegratedBudget;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldDiff {
    pub l2: f64,
    pub max_abs: f64,
}

pub fn compare_fields(grid: &Grid, left: &[f64], right: &[f64]) -> FieldDiff {
    assert_eq!(left.len(), grid.n_active() * DOFS_PER_CELL);
    assert_eq!(right.len(), left.len());
    let mut acc = 0.0;
    let mut max_abs = 0.0_f64;
    for cell in 0..grid.n_active() {
        let geom = grid.geometry[cell];
        let material = grid.materials[cell];
        let (pl, vxl, vyl) = split_fields(cell_state(left, cell));
        let (pr, vxr, vyr) = split_fields(cell_state(right, cell));
        for m in 0..N_MODES {
            let mass = modal_mass(m, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
            let dp = pl[m] - pr[m];
            let dvx = vxl[m] - vxr[m];
            let dvy = vyl[m] - vyr[m];
            if ![dp, dvx, dvy].iter().all(|d| d.is_finite()) {
                return FieldDiff {
                    l2: f64::INFINITY,
                    max_abs: f64::INFINITY,
                };
            }
            acc += mass
                * (dp * dp / material.bulk_modulus + material.density * (dvx * dvx + dvy * dvy));
            max_abs = max_abs.max(dp.abs()).max(dvx.abs()).max(dvy.abs());
        }
    }
    FieldDiff {
        l2: acc.sqrt(),
        max_abs,
    }
}

pub fn max_budget_diff(left: &IntegratedBudget, right: &IntegratedBudget) -> f64 {
    left.as_array()
        .into_iter()
        .zip(right.as_array())
        .map(|(x, y)| abs_or_infinite(x - y))
        .fold(0.0, f64::max)
}

pub fn max_history_diff(left: &[Vec<f64>], right: &[Vec<f64>]) -> f64 {
    assert_eq!(left.len(), right.len());
    let mut max_abs = 0.0_f64;
    for (a, b) in left.iter().zip(right.iter()) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            max_abs = max_abs.max(abs_or_infinite(x - y));
        }
    }
    max_abs
}

fn abs_or_infinite(value: f64) -> f64 {
    if value.is_finite() {
        value.abs()
    } else {
        f64::INFINITY
    }
}
