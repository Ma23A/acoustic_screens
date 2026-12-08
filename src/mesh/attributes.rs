//! Атрибуты активных ячеек в канонической нумерации.
//!
//! Геометрия, пара `(ρ, K)`, четыре кода сторон, коэффициенты покрытия
//! и 27 модальных чисел не зависят от порядка, в котором ячейки пришли
//! из сетки. Номер `g = j N_x + i` сохраняет пропуски экрана.

use thiserror::Error;

use crate::mesh::grid::Grid;
use crate::parallel::cells::{cell_state, DOFS_PER_CELL};

#[derive(Clone, Debug, PartialEq)]
pub struct CellRecord {
    pub canonical: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub density: f64,
    pub bulk_modulus: f64,
    pub side_bc: [u8; 4],
    pub side_coat: [[f64; 3]; 4],
    pub modes: [f64; DOFS_PER_CELL],
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum AttrError {
    #[error("повтор канонического номера {0}")]
    Duplicate(usize),
    #[error("неконечная геометрия, материал или поле")]
    NonFinite,
    #[error("неположительный размер ячейки {0}")]
    Degenerate(usize),
    #[error("неположительный материал ячейки {0}")]
    BadMaterial(usize),
    #[error("недопустимый код стороны {code} у ячейки {canonical}")]
    BadCode { canonical: usize, code: u8 },
    #[error("сторона {side} ячейки {canonical} не согласована с соседом")]
    Side { canonical: usize, side: usize },
    #[error("набор канонических номеров не совпал с активными ячейками")]
    ActiveSet,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalMesh {
    pub cells: Vec<CellRecord>,
}

impl CanonicalMesh {
    pub fn from_unordered(mut cells: Vec<CellRecord>) -> Result<Self, AttrError> {
        for cell in &cells {
            validate_record(cell)?;
        }
        cells.sort_by_key(|cell| cell.canonical);
        for pair in cells.windows(2) {
            if pair[0].canonical == pair[1].canonical {
                return Err(AttrError::Duplicate(pair[0].canonical));
            }
        }
        check_sides(&cells)?;
        Ok(Self { cells })
    }

    pub fn matches_active_set(&self, canonical_of_local: &[usize]) -> Result<(), AttrError> {
        if self.cells.len() != canonical_of_local.len() {
            return Err(AttrError::ActiveSet);
        }
        let mut expected = canonical_of_local.to_vec();
        expected.sort_unstable();
        for (cell, &canonical) in self.cells.iter().zip(expected.iter()) {
            if cell.canonical != canonical {
                return Err(AttrError::ActiveSet);
            }
        }
        Ok(())
    }
}

pub fn records_from_grid(grid: &Grid, u: &[f64]) -> Vec<CellRecord> {
    assert_eq!(u.len(), grid.n_active() * DOFS_PER_CELL);
    let mut records = Vec::with_capacity(grid.n_active());
    for (local, &canonical) in grid.canonical_of_local.iter().enumerate() {
        let geom = grid.geometry[local];
        let material = grid.materials[local];
        let mut modes = [0.0; DOFS_PER_CELL];
        modes.copy_from_slice(cell_state(u, local));
        records.push(CellRecord {
            canonical,
            x_min: geom.x_min,
            x_max: geom.x_max,
            y_min: geom.y_min,
            y_max: geom.y_max,
            density: material.density,
            bulk_modulus: material.bulk_modulus,
            side_bc: grid.side_bc[local],
            side_coat: grid.side_coat[local],
            modes,
        });
    }
    records
}

fn validate_record(cell: &CellRecord) -> Result<(), AttrError> {
    let geometry = [cell.x_min, cell.x_max, cell.y_min, cell.y_max];
    if geometry.iter().any(|v| !v.is_finite())
        || !cell.density.is_finite()
        || !cell.bulk_modulus.is_finite()
        || cell.modes.iter().any(|v| !v.is_finite())
        || cell.side_coat.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(AttrError::NonFinite);
    }
    if !(cell.x_max > cell.x_min && cell.y_max > cell.y_min) {
        return Err(AttrError::Degenerate(cell.canonical));
    }
    if !(cell.density > 0.0 && cell.bulk_modulus > 0.0) {
        return Err(AttrError::BadMaterial(cell.canonical));
    }
    for &code in &cell.side_bc {
        if code > 3 {
            return Err(AttrError::BadCode {
                canonical: cell.canonical,
                code,
            });
        }
    }
    Ok(())
}

fn opposite(side: usize) -> usize {
    match side {
        0 => 1,
        1 => 0,
        2 => 3,
        3 => 2,
        _ => panic!("номер стороны должен быть от 0 до 3"),
    }
}

fn shares_side(cell: &CellRecord, other: &CellRecord, side: usize) -> bool {
    match side {
        0 => {
            other.x_max.to_bits() == cell.x_min.to_bits()
                && other.y_min.to_bits() == cell.y_min.to_bits()
                && other.y_max.to_bits() == cell.y_max.to_bits()
        }
        1 => {
            other.x_min.to_bits() == cell.x_max.to_bits()
                && other.y_min.to_bits() == cell.y_min.to_bits()
                && other.y_max.to_bits() == cell.y_max.to_bits()
        }
        2 => {
            other.y_max.to_bits() == cell.y_min.to_bits()
                && other.x_min.to_bits() == cell.x_min.to_bits()
                && other.x_max.to_bits() == cell.x_max.to_bits()
        }
        3 => {
            other.y_min.to_bits() == cell.y_max.to_bits()
                && other.x_min.to_bits() == cell.x_min.to_bits()
                && other.x_max.to_bits() == cell.x_max.to_bits()
        }
        _ => false,
    }
}

fn check_sides(cells: &[CellRecord]) -> Result<(), AttrError> {
    for (index, cell) in cells.iter().enumerate() {
        let duplicate = cells.iter().enumerate().any(|(other, candidate)| {
            other != index
                && candidate.x_min.to_bits() == cell.x_min.to_bits()
                && candidate.y_min.to_bits() == cell.y_min.to_bits()
        });
        if duplicate {
            return Err(AttrError::Side {
                canonical: cell.canonical,
                side: 0,
            });
        }
        for side in 0..4 {
            let mut neighbor = None;
            for (other, candidate) in cells.iter().enumerate() {
                if other != index && shares_side(cell, candidate, side) {
                    if neighbor.is_some() {
                        return Err(AttrError::Side {
                            canonical: cell.canonical,
                            side,
                        });
                    }
                    neighbor = Some(other);
                }
            }
            let code = cell.side_bc[side];
            match neighbor {
                Some(other) => {
                    if code != 0 || cells[other].side_bc[opposite(side)] != 0 {
                        return Err(AttrError::Side {
                            canonical: cell.canonical,
                            side,
                        });
                    }
                }
                None => {
                    if code == 0 {
                        return Err(AttrError::Side {
                            canonical: cell.canonical,
                            side,
                        });
                    }
                }
            }
        }
    }
    Ok(())
}
