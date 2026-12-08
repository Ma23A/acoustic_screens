use rayon::prelude::*;

use crate::element::mass::{apply_inverse_pressure_mass, apply_inverse_velocity_mass, modal_mass};
use crate::element::volume::{pressure_volume_term, velocity_volume_terms};

pub const N_MODES: usize = 9;

pub const N_FIELDS: usize = 3;

pub const DOFS_PER_CELL: usize = N_MODES * N_FIELDS;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellBox {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

impl CellBox {
    pub fn new(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> Self {
        assert!(
            x_min.is_finite() && x_max.is_finite() && y_min.is_finite() && y_max.is_finite(),
            "координаты ячейки должны быть конечными"
        );
        assert!(
            x_max > x_min && y_max > y_min,
            "размеры ячейки должны быть положительными"
        );
        Self {
            x_min,
            x_max,
            y_min,
            y_max,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellMaterial {
    pub density: f64,
    pub bulk_modulus: f64,
}

impl CellMaterial {
    pub fn new(density: f64, bulk_modulus: f64) -> Self {
        assert!(
            density.is_finite() && density > 0.0,
            "плотность должна быть конечной и положительной"
        );
        assert!(
            bulk_modulus.is_finite() && bulk_modulus > 0.0,
            "модуль объёмного сжатия должен быть конечным и положительным"
        );
        Self {
            density,
            bulk_modulus,
        }
    }
}

pub fn cell_offset(cell: usize) -> usize {
    cell * DOFS_PER_CELL
}

pub fn cell_state(u: &[f64], cell: usize) -> &[f64] {
    let start = cell_offset(cell);
    let end = start + DOFS_PER_CELL;
    assert!(end <= u.len(), "выход за границы массива состояния");
    &u[start..end]
}

pub fn cell_state_mut(u: &mut [f64], cell: usize) -> &mut [f64] {
    let start = cell_offset(cell);
    let end = start + DOFS_PER_CELL;
    assert!(end <= u.len(), "выход за границы массива состояния");
    &mut u[start..end]
}

pub fn split_fields(cell_u: &[f64]) -> (&[f64], &[f64], &[f64]) {
    assert_eq!(
        cell_u.len(),
        DOFS_PER_CELL,
        "ожидался блок из {DOFS_PER_CELL} коэффициентов"
    );
    (
        &cell_u[0..N_MODES],
        &cell_u[N_MODES..2 * N_MODES],
        &cell_u[2 * N_MODES..3 * N_MODES],
    )
}

pub fn split_fields_mut(cell_u: &mut [f64]) -> (&mut [f64], &mut [f64], &mut [f64]) {
    assert_eq!(
        cell_u.len(),
        DOFS_PER_CELL,
        "ожидался блок из {DOFS_PER_CELL} коэффициентов"
    );
    let (p, rest) = cell_u.split_at_mut(N_MODES);
    let (vx, vy) = rest.split_at_mut(N_MODES);
    (p, vx, vy)
}

fn copy_modes(src: &[f64]) -> [f64; N_MODES] {
    assert_eq!(src.len(), N_MODES);
    std::array::from_fn(|i| {
        assert!(
            src[i].is_finite(),
            "модальные коэффициенты должны быть конечными"
        );
        src[i]
    })
}

pub fn with_thread_count<R>(threads: usize, f: impl FnOnce() -> R + Send) -> R
where
    R: Send,
{
    assert!(threads >= 1, "число потоков должно быть не меньше 1");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("не удалось создать пул потоков Rayon");
    pool.install(f)
}

pub fn for_each_cell_mut<F>(u: &[f64], rhs: &mut [f64], f: F)
where
    F: Fn(usize, &[f64], &mut [f64]) + Sync,
{
    assert_eq!(u.len(), rhs.len(), "состояние и правая часть разной длины");
    assert_eq!(
        u.len() % DOFS_PER_CELL,
        0,
        "длина массива должна делиться на {DOFS_PER_CELL}"
    );

    let n_cells = u.len() / DOFS_PER_CELL;
    u.par_chunks(DOFS_PER_CELL)
        .zip(rhs.par_chunks_mut(DOFS_PER_CELL))
        .enumerate()
        .for_each(|(cell, (cell_u, cell_rhs))| {
            assert!(cell < n_cells);
            f(cell, cell_u, cell_rhs)
        });
}

pub fn for_each_cell<F>(u: &[f64], f: F)
where
    F: Fn(usize, &[f64]) + Sync,
{
    assert_eq!(
        u.len() % DOFS_PER_CELL,
        0,
        "длина массива должна делиться на {DOFS_PER_CELL}"
    );

    u.par_chunks(DOFS_PER_CELL)
        .enumerate()
        .for_each(|(cell, cell_u)| f(cell, cell_u));
}

pub fn add_volume_rhs_cell(cell_u: &[f64], cell_rhs: &mut [f64], geom: CellBox) {
    let (p, vx, vy) = split_fields(cell_u);
    let (rp, rvx, rvy) = split_fields_mut(cell_rhs);

    let p9 = copy_modes(p);
    let vx9 = copy_modes(vx);
    let vy9 = copy_modes(vy);

    let bp = pressure_volume_term(&vx9, &vy9, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
    let (bvx, bvy) = velocity_volume_terms(&p9, geom.x_min, geom.x_max, geom.y_min, geom.y_max);

    for m in 0..N_MODES {
        rp[m] += bp[m];
        rvx[m] += bvx[m];
        rvy[m] += bvy[m];
    }
}

pub fn add_volume_rhs(u: &[f64], rhs: &mut [f64], geometry: &[CellBox], active: Option<&[bool]>) {
    let n_cells = u.len() / DOFS_PER_CELL;
    assert_eq!(
        geometry.len(),
        n_cells,
        "число геометрий должно совпадать с числом ячеек"
    );
    if let Some(mask) = active {
        assert_eq!(
            mask.len(),
            n_cells,
            "маска активности должна совпадать с числом ячеек"
        );
    }

    for_each_cell_mut(u, rhs, |cell, cell_u, cell_rhs| {
        if active.map(|mask| mask[cell]).unwrap_or(true) {
            add_volume_rhs_cell(cell_u, cell_rhs, geometry[cell]);
        }
    });
}

pub fn apply_inverse_mass_cell(cell_rhs: &mut [f64], geom: CellBox, material: CellMaterial) {
    let (rp, rvx, rvy) = split_fields_mut(cell_rhs);

    for m in 0..N_MODES {
        rp[m] = apply_inverse_pressure_mass(
            rp[m],
            m,
            material.bulk_modulus,
            geom.x_min,
            geom.x_max,
            geom.y_min,
            geom.y_max,
        );
        rvx[m] = apply_inverse_velocity_mass(
            rvx[m],
            m,
            material.density,
            geom.x_min,
            geom.x_max,
            geom.y_min,
            geom.y_max,
        );
        rvy[m] = apply_inverse_velocity_mass(
            rvy[m],
            m,
            material.density,
            geom.x_min,
            geom.x_max,
            geom.y_min,
            geom.y_max,
        );
    }
}

pub fn apply_inverse_mass(
    rhs: &mut [f64],
    geometry: &[CellBox],
    materials: &[CellMaterial],
    active: Option<&[bool]>,
) {
    assert_eq!(
        rhs.len() % DOFS_PER_CELL,
        0,
        "длина массива должна делиться на {DOFS_PER_CELL}"
    );
    let n_cells = rhs.len() / DOFS_PER_CELL;
    assert_eq!(geometry.len(), n_cells);
    assert_eq!(materials.len(), n_cells);
    if let Some(mask) = active {
        assert_eq!(mask.len(), n_cells);
    }

    rhs.par_chunks_mut(DOFS_PER_CELL)
        .enumerate()
        .for_each(|(cell, cell_rhs)| {
            if active.map(|mask| mask[cell]).unwrap_or(true) {
                apply_inverse_mass_cell(cell_rhs, geometry[cell], materials[cell]);
            }
        });
}

pub fn cell_acoustic_energy(cell_u: &[f64], geom: CellBox, material: CellMaterial) -> f64 {
    let (p, vx, vy) = split_fields(cell_u);
    let mut energy = 0.0;

    for m in 0..N_MODES {
        let mass = modal_mass(m, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
        let p_m = p[m];
        let vx_m = vx[m];
        let vy_m = vy[m];
        assert!(
            p_m.is_finite() && vx_m.is_finite() && vy_m.is_finite(),
            "коэффициенты поля должны быть конечными"
        );
        energy += mass
            * (p_m * p_m / material.bulk_modulus + material.density * (vx_m * vx_m + vy_m * vy_m));
    }

    0.5 * energy
}

pub fn acoustic_energy(
    u: &[f64],
    geometry: &[CellBox],
    materials: &[CellMaterial],
    active: Option<&[bool]>,
) -> f64 {
    assert_eq!(
        u.len() % DOFS_PER_CELL,
        0,
        "длина массива должна делиться на {DOFS_PER_CELL}"
    );
    let n_cells = u.len() / DOFS_PER_CELL;
    assert_eq!(geometry.len(), n_cells);
    assert_eq!(materials.len(), n_cells);
    if let Some(mask) = active {
        assert_eq!(mask.len(), n_cells);
    }

    u.par_chunks(DOFS_PER_CELL)
        .enumerate()
        .map(|(cell, cell_u)| {
            if active.map(|mask| mask[cell]).unwrap_or(true) {
                cell_acoustic_energy(cell_u, geometry[cell], materials[cell])
            } else {
                0.0
            }
        })
        .sum()
}
