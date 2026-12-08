//! Граничные вклады одного ранга.
//!
//! Внутренняя грань обновляет только свои ячейки. Потеря `D_i` пишется
//! один раз — на ранге, которому принадлежит левая (или нижняя) ячейка.

use rayon::prelude::*;

use crate::mesh::grid::Grid;
use crate::parallel::cells::DOFS_PER_CELL;
use crate::parallel::faces::{boundary_face_packet, interior_face_packet, FaceLossRates};

fn accumulate(dst: &mut [f64], src: &[f64; DOFS_PER_CELL]) {
    for (out, &value) in dst.iter_mut().zip(src.iter()) {
        *out += value;
    }
}

pub fn add_owned_face_rhs(
    grid: &Grid,
    owned: &[bool],
    u: &[f64],
    rhs: &mut [f64],
) -> FaceLossRates {
    let n_cells = grid.n_active();
    assert_eq!(owned.len(), n_cells);
    assert_eq!(u.len(), n_cells * DOFS_PER_CELL);
    assert_eq!(rhs.len(), u.len());

    let interior: Vec<_> = grid
        .interior_faces
        .par_iter()
        .filter_map(|face| {
            let left_owned = owned[face.left_local];
            let right_owned = owned[face.right_local];
            if !left_owned && !right_owned {
                return None;
            }
            Some((
                left_owned,
                right_owned,
                interior_face_packet(face, u, &grid.materials),
            ))
        })
        .collect();

    let boundary: Vec<_> = grid
        .boundary_faces
        .par_iter()
        .filter_map(|face| {
            if !owned[face.local] {
                return None;
            }
            Some(boundary_face_packet(face, u, &grid.materials, None))
        })
        .collect();

    let mut losses = FaceLossRates::default();
    for (left_owned, right_owned, (left, left_rhs, right, right_rhs, di)) in interior {
        if left_owned {
            let start = left * DOFS_PER_CELL;
            accumulate(&mut rhs[start..start + DOFS_PER_CELL], &left_rhs);
            losses.interior += di;
        }
        if right_owned {
            let start = right * DOFS_PER_CELL;
            accumulate(&mut rhs[start..start + DOFS_PER_CELL], &right_rhs);
        }
    }
    for (local, cell_rhs, face_losses) in boundary {
        let start = local * DOFS_PER_CELL;
        accumulate(&mut rhs[start..start + DOFS_PER_CELL], &cell_rhs);
        losses.add_assign(face_losses);
    }
    losses
}
