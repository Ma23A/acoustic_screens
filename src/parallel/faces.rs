use rayon::prelude::*;

use crate::element::basis::basis;
use crate::element::quadrature::{face_weight, gauss_nodes};
use crate::element::volume::evaluate_field;
use crate::flux::acoustic::{
    impedance, interior_dissipation_density, interior_flux, orient_flux, OWNER_LEFT, OWNER_RIGHT,
};
use crate::flux::boundary::{
    absorbing_outlet_loss, boundary_flux, boundary_numerical_loss, BoundaryState,
};
use crate::mesh::grid::{
    BoundaryFace, Grid, InteriorFace, BC_ABSORBING, BC_COATING, SIDE_MINUS_X, SIDE_MINUS_Y,
    SIDE_PLUS_X, SIDE_PLUS_Y,
};
use crate::parallel::cells::{cell_state, split_fields, CellMaterial, DOFS_PER_CELL, N_MODES};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceLossRates {
    pub interior: f64,
    pub boundary_numeric: f64,
    pub absorbing_outlet: f64,
    pub coating: f64,
}

impl FaceLossRates {
    pub fn add_assign(&mut self, other: Self) {
        self.interior += other.interior;
        self.boundary_numeric += other.boundary_numeric;
        self.absorbing_outlet += other.absorbing_outlet;
        self.coating += other.coating;
    }
}

fn modes_from_slice(src: &[f64]) -> [f64; N_MODES] {
    assert_eq!(src.len(), N_MODES);
    std::array::from_fn(|i| {
        assert!(
            src[i].is_finite(),
            "модальные коэффициенты должны быть конечными"
        );
        src[i]
    })
}

pub fn side_reference(side: usize, gauss: f64) -> (f64, f64) {
    match side {
        SIDE_MINUS_X => (-1.0, gauss),
        SIDE_PLUS_X => (1.0, gauss),
        SIDE_MINUS_Y => (gauss, -1.0),
        SIDE_PLUS_Y => (gauss, 1.0),
        _ => panic!("номер стороны должен быть от 0 до 3"),
    }
}

pub fn interior_owner_sides(vertical: bool) -> (usize, usize) {
    if vertical {
        (SIDE_PLUS_X, SIDE_MINUS_X)
    } else {
        (SIDE_PLUS_Y, SIDE_MINUS_Y)
    }
}

fn lift_scalar(side: usize, face_length: f64, values: &[f64; 3]) -> [f64; N_MODES] {
    let nodes = gauss_nodes();
    let mut out = [0.0; N_MODES];
    for g in 0..3 {
        let w = face_weight(g, face_length);
        let (xi, eta) = side_reference(side, nodes[g]);
        for m in 0..N_MODES {
            out[m] += w * basis(m, xi, eta) * values[g];
        }
    }
    out
}

fn add_lifted_cell(
    cell_rhs: &mut [f64],
    side: usize,
    face_length: f64,
    u_e: &[f64; 3],
    p_nx: &[f64; 3],
    p_ny: &[f64; 3],
) {
    let (rp, rvx, rvy) = crate::parallel::cells::split_fields_mut(cell_rhs);
    let lp = lift_scalar(side, face_length, u_e);
    let lvx = lift_scalar(side, face_length, p_nx);
    let lvy = lift_scalar(side, face_length, p_ny);
    for m in 0..N_MODES {
        rp[m] -= lp[m];
        rvx[m] -= lvx[m];
        rvy[m] -= lvy[m];
    }
}

fn evaluate_traces(
    p: &[f64; N_MODES],
    vx: &[f64; N_MODES],
    vy: &[f64; N_MODES],
    side: usize,
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let nodes = gauss_nodes();
    let mut tp = [0.0; 3];
    let mut tvx = [0.0; 3];
    let mut tvy = [0.0; 3];
    for g in 0..3 {
        let (xi, eta) = side_reference(side, nodes[g]);
        tp[g] = evaluate_field(p, xi, eta);
        tvx[g] = evaluate_field(vx, xi, eta);
        tvy[g] = evaluate_field(vy, xi, eta);
    }
    (tp, tvx, tvy)
}

fn z_of(material: CellMaterial) -> f64 {
    impedance(material.density, material.bulk_modulus)
}

fn accumulate_cell_packet(dst: &mut [f64], src: &[f64; DOFS_PER_CELL]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

pub(crate) fn interior_face_packet(
    face: &InteriorFace,
    u: &[f64],
    materials: &[CellMaterial],
) -> (
    usize,
    [f64; DOFS_PER_CELL],
    usize,
    [f64; DOFS_PER_CELL],
    f64,
) {
    let (side_l, side_r) = interior_owner_sides(face.vertical);
    let left = cell_state(u, face.left_local);
    let right = cell_state(u, face.right_local);
    let (pl, vxl, vyl) = split_fields(left);
    let (pr, vxr, vyr) = split_fields(right);
    let pl = modes_from_slice(pl);
    let vxl = modes_from_slice(vxl);
    let vyl = modes_from_slice(vyl);
    let pr = modes_from_slice(pr);
    let vxr = modes_from_slice(vxr);
    let vyr = modes_from_slice(vyr);

    let (tp_l, tvx_l, tvy_l) = evaluate_traces(&pl, &vxl, &vyl, side_l);
    let (tp_r, tvx_r, tvy_r) = evaluate_traces(&pr, &vxr, &vyr, side_r);

    let z_l = z_of(materials[face.left_local]);
    let z_r = z_of(materials[face.right_local]);
    let len = face.length();

    let mut u_e_l = [0.0; 3];
    let mut p_nx_l = [0.0; 3];
    let mut p_ny_l = [0.0; 3];
    let mut u_e_r = [0.0; 3];
    let mut p_nx_r = [0.0; 3];
    let mut p_ny_r = [0.0; 3];
    let mut di = 0.0;

    for g in 0..3 {
        let u_l = if face.vertical { tvx_l[g] } else { tvy_l[g] };
        let u_r = if face.vertical { tvx_r[g] } else { tvy_r[g] };
        let flux = interior_flux(tp_l[g], u_l, z_l, tp_r[g], u_r, z_r);
        let left_or = orient_flux(flux, face.vertical, OWNER_LEFT);
        let right_or = orient_flux(flux, face.vertical, OWNER_RIGHT);
        u_e_l[g] = left_or.u_e_star;
        p_nx_l[g] = left_or.p_n_x;
        p_ny_l[g] = left_or.p_n_y;
        u_e_r[g] = right_or.u_e_star;
        p_nx_r[g] = right_or.p_n_x;
        p_ny_r[g] = right_or.p_n_y;
        di += face_weight(g, len)
            * interior_dissipation_density(tp_l[g], u_l, z_l, tp_r[g], u_r, z_r);
    }

    let mut left_rhs = [0.0; DOFS_PER_CELL];
    let mut right_rhs = [0.0; DOFS_PER_CELL];
    add_lifted_cell(&mut left_rhs, side_l, len, &u_e_l, &p_nx_l, &p_ny_l);
    add_lifted_cell(&mut right_rhs, side_r, len, &u_e_r, &p_nx_r, &p_ny_r);
    (face.left_local, left_rhs, face.right_local, right_rhs, di)
}

fn outward_normal_speed(side: usize, vx: f64, vy: f64) -> f64 {
    match side {
        SIDE_MINUS_X => -vx,
        SIDE_PLUS_X => vx,
        SIDE_MINUS_Y => -vy,
        SIDE_PLUS_Y => vy,
        _ => panic!("номер стороны должен быть от 0 до 3"),
    }
}

fn outward_normal(side: usize) -> (f64, f64) {
    match side {
        SIDE_MINUS_X => (-1.0, 0.0),
        SIDE_PLUS_X => (1.0, 0.0),
        SIDE_MINUS_Y => (0.0, -1.0),
        SIDE_PLUS_Y => (0.0, 1.0),
        _ => panic!("номер стороны должен быть от 0 до 3"),
    }
}

pub(crate) fn boundary_face_packet(
    face: &BoundaryFace,
    u: &[f64],
    materials: &[CellMaterial],
    memory: Option<&[f64]>,
) -> (usize, [f64; DOFS_PER_CELL], FaceLossRates) {
    let cell = cell_state(u, face.local);
    let (p, vx, vy) = split_fields(cell);
    let p = modes_from_slice(p);
    let vx = modes_from_slice(vx);
    let vy = modes_from_slice(vy);
    let (tp, tvx, tvy) = evaluate_traces(&p, &vx, &vy, face.side);
    let z = z_of(materials[face.local]);
    let len = face.length();
    let (n_x, n_y) = outward_normal(face.side);

    let mut u_e = [0.0; 3];
    let mut p_nx = [0.0; 3];
    let mut p_ny = [0.0; 3];
    let mut losses = FaceLossRates::default();

    for g in 0..3 {
        let u_n = outward_normal_speed(face.side, tvx[g], tvy[g]);
        let q = memory.map(|m| m[g]).unwrap_or(0.0);
        let state: BoundaryState = boundary_flux(face.bc, tp[g], u_n, z, q, face.coat);
        u_e[g] = state.u_b;
        p_nx[g] = state.p_b * n_x;
        p_ny[g] = state.p_b * n_y;

        let w = face_weight(g, len);
        losses.boundary_numeric += w * boundary_numerical_loss(z, u_n, state.u_b);
        if face.bc == BC_ABSORBING {
            losses.absorbing_outlet += w * absorbing_outlet_loss(z, state.u_b);
        }
        if face.bc == BC_COATING {
            losses.coating += w * crate::flux::boundary::coating_physical_loss(
                face.coat[0],
                face.coat[1],
                state.u_b,
                q,
            );
        }
    }

    let mut cell_rhs = [0.0; DOFS_PER_CELL];
    add_lifted_cell(&mut cell_rhs, face.side, len, &u_e, &p_nx, &p_ny);
    (face.local, cell_rhs, losses)
}

pub fn add_face_rhs(
    grid: &Grid,
    u: &[f64],
    rhs: &mut [f64],
    memory: Option<&[f64]>,
) -> FaceLossRates {
    let n_cells = grid.n_active();
    assert_eq!(u.len(), n_cells * DOFS_PER_CELL);
    assert_eq!(rhs.len(), u.len());

    let interior: Vec<_> = grid
        .interior_faces
        .par_iter()
        .map(|face| interior_face_packet(face, u, &grid.materials))
        .collect();

    let boundary: Vec<_> = grid
        .boundary_faces
        .par_iter()
        .enumerate()
        .map(|(face_id, face)| {
            let mem = memory.map(|all| {
                let start = face_id * 3;
                &all[start..start + 3]
            });
            boundary_face_packet(face, u, &grid.materials, mem)
        })
        .collect();

    let mut losses = FaceLossRates::default();
    for (left, left_rhs, right, right_rhs, di) in interior {
        accumulate_cell_packet(
            &mut rhs[left * DOFS_PER_CELL..(left + 1) * DOFS_PER_CELL],
            &left_rhs,
        );
        accumulate_cell_packet(
            &mut rhs[right * DOFS_PER_CELL..(right + 1) * DOFS_PER_CELL],
            &right_rhs,
        );
        losses.interior += di;
    }
    for (local, cell_rhs, face_losses) in boundary {
        accumulate_cell_packet(
            &mut rhs[local * DOFS_PER_CELL..(local + 1) * DOFS_PER_CELL],
            &cell_rhs,
        );
        losses.add_assign(face_losses);
    }
    losses
}

pub fn face_loss_rates(grid: &Grid, u: &[f64], memory: Option<&[f64]>) -> FaceLossRates {
    let mut dummy = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    add_face_rhs(grid, u, &mut dummy, memory)
}
