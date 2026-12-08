use rayon::prelude::*;

use crate::element::mass::modal_mass;
use crate::element::volume::source_load_vector;
use crate::flux::acoustic::{impedance, sound_speed};
use crate::io::case::{CaseError, CaseInput, InitialCondition, Source, TimeSpec};
use crate::mesh::grid::Grid;
use crate::parallel::cells::{
    acoustic_energy, add_volume_rhs, apply_inverse_mass, cell_state, split_fields, DOFS_PER_CELL,
    N_MODES,
};
use crate::parallel::faces::{add_face_rhs, FaceLossRates};
use crate::time::rk4::{accumulate_stage, critical_dt, effective_dt, resolve_subdivision};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageBudget {
    pub source_power: f64,
    pub interior_loss: f64,
    pub boundary_numeric_loss: f64,
    pub absorbing_outlet_loss: f64,
    pub coating_loss: f64,
}

impl StageBudget {
    pub fn from_losses(source_power: f64, losses: FaceLossRates) -> Self {
        Self {
            source_power,
            interior_loss: losses.interior,
            boundary_numeric_loss: losses.boundary_numeric,
            absorbing_outlet_loss: losses.absorbing_outlet,
            coating_loss: losses.coating,
        }
    }

    pub fn as_array(self) -> [f64; 5] {
        [
            self.source_power,
            self.interior_loss,
            self.boundary_numeric_loss,
            self.absorbing_outlet_loss,
            self.coating_loss,
        ]
    }

    pub fn add_assign(&mut self, other: Self) {
        self.source_power += other.source_power;
        self.interior_loss += other.interior_loss;
        self.boundary_numeric_loss += other.boundary_numeric_loss;
        self.absorbing_outlet_loss += other.absorbing_outlet_loss;
        self.coating_loss += other.coating_loss;
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct IntegratedBudget {
    pub source_work: f64,
    pub interior_loss: f64,
    pub boundary_numeric_loss: f64,
    pub absorbing_outlet_loss: f64,
    pub coating_loss: f64,
}

impl IntegratedBudget {
    pub fn accumulate(&mut self, stage: usize, dt: f64, rates: StageBudget) {
        let values = rates.as_array();
        let mut buf = [
            self.source_work,
            self.interior_loss,
            self.boundary_numeric_loss,
            self.absorbing_outlet_loss,
            self.coating_loss,
        ];
        accumulate_stage(&mut buf, stage, dt, &values);
        self.source_work = buf[0];
        self.interior_loss = buf[1];
        self.boundary_numeric_loss = buf[2];
        self.absorbing_outlet_loss = buf[3];
        self.coating_loss = buf[4];
    }

    pub fn energy_defect(&self, e0: f64, e_t: f64) -> f64 {
        (e_t - e0 - self.source_work
            + self.interior_loss
            + self.boundary_numeric_loss
            + self.absorbing_outlet_loss
            + self.coating_loss)
            .abs()
    }

    pub fn as_array(&self) -> [f64; 5] {
        [
            self.source_work,
            self.interior_loss,
            self.boundary_numeric_loss,
            self.absorbing_outlet_loss,
            self.coating_loss,
        ]
    }

    pub fn from_array(values: [f64; 5]) -> Self {
        Self {
            source_work: values[0],
            interior_loss: values[1],
            boundary_numeric_loss: values[2],
            absorbing_outlet_loss: values[3],
            coating_loss: values[4],
        }
    }
}

pub fn bump1d(s: f64) -> f64 {
    if s.abs() <= 1.0 {
        let t = 1.0 - s * s;
        t * t
    } else {
        0.0
    }
}

pub fn planar_bump_value(
    amplitude: f64,
    center: f64,
    width: f64,
    axis: usize,
    x: f64,
    y: f64,
) -> f64 {
    assert!(
        width.is_finite() && width > 0.0,
        "полуширина пакета должна быть положительной"
    );
    assert!(axis == 0 || axis == 1, "ось пакета должна быть 0 или 1");
    assert!(
        amplitude.is_finite() && center.is_finite(),
        "амплитуда и центр пакета должны быть конечными"
    );
    let s = if axis == 0 {
        (x - center) / width
    } else {
        (y - center) / width
    };
    amplitude * bump1d(s)
}

pub fn pulse_source_value(source: &Source, x: f64, y: f64, t: f64) -> f64 {
    match source {
        Source::None => 0.0,
        Source::Pulse {
            amplitude,
            shape,
            x0,
            y0,
            width_x,
            width_y,
            duration,
        } => {
            if !(t > 0.0 && t < *duration) {
                return 0.0;
            }
            assert_eq!(shape, "bump", "на этапе 1 поддерживается только shape=bump");
            let bx = bump1d((x - x0) / width_x);
            let by = bump1d((y - y0) / width_y);
            let time = (std::f64::consts::PI * (t / duration)).sin().powi(2);
            amplitude * bx * by * time
        }
    }
}

pub fn project_pressure_field<F>(grid: &Grid, field: F) -> Vec<f64>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    let mut u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    u.par_chunks_mut(DOFS_PER_CELL)
        .zip(grid.geometry.par_iter())
        .for_each(|(chunk, geom)| {
            let load = source_load_vector(geom.x_min, geom.x_max, geom.y_min, geom.y_max, &field);
            for m in 0..N_MODES {
                let mass = modal_mass(m, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
                chunk[m] = load[m] / mass;
            }
        });
    u
}

pub fn initial_state(grid: &Grid, initial: &InitialCondition) -> Vec<f64> {
    match initial {
        InitialCondition::Zero => vec![0.0; grid.n_active() * DOFS_PER_CELL],
        InitialCondition::Cavity {
            amplitude,
            mode_x,
            mode_y,
        } => {
            let (x0, x1, y0, y1) = grid.domain_bounds();
            let lx = x1 - x0;
            let ly = y1 - y0;
            let ax = *mode_x as f64;
            let ay = *mode_y as f64;
            let amp = *amplitude;
            project_pressure_field(grid, move |x, y| {
                amp * (ax * std::f64::consts::PI * (x - x0) / lx).cos()
                    * (ay * std::f64::consts::PI * (y - y0) / ly).cos()
            })
        }
        InitialCondition::PlanarPacket {
            amplitude,
            center,
            width,
            axis,
            direction,
        } => project_planar_packet(grid, *amplitude, *center, *width, *axis, *direction),
    }
}

fn project_planar_packet(
    grid: &Grid,
    amplitude: f64,
    center: f64,
    width: f64,
    axis: usize,
    direction: f64,
) -> Vec<f64> {
    assert!(
        direction == 1.0 || direction == -1.0,
        "направление пакета должно быть +1 или -1"
    );
    let mut u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    u.par_chunks_mut(DOFS_PER_CELL)
        .zip(grid.geometry.par_iter())
        .zip(grid.materials.par_iter())
        .for_each(|((chunk, geom), material)| {
            let z = impedance(material.density, material.bulk_modulus);
            let profile = |x: f64, y: f64| planar_bump_value(amplitude, center, width, axis, x, y);
            let load_p =
                source_load_vector(geom.x_min, geom.x_max, geom.y_min, geom.y_max, &profile);
            let load_v =
                source_load_vector(geom.x_min, geom.x_max, geom.y_min, geom.y_max, |x, y| {
                    direction * profile(x, y) / z
                });
            let velocity_offset = if axis == 0 { N_MODES } else { 2 * N_MODES };
            for m in 0..N_MODES {
                let mass = modal_mass(m, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
                chunk[m] = load_p[m] / mass;
                chunk[velocity_offset + m] = load_v[m] / mass;
            }
        });
    u
}

pub fn add_source_rhs(grid: &Grid, source: &Source, t: f64, rhs: &mut [f64]) {
    add_source_rhs_masked(grid, source, t, rhs, None);
}

pub fn add_source_rhs_masked(
    grid: &Grid,
    source: &Source,
    t: f64,
    rhs: &mut [f64],
    active: Option<&[bool]>,
) {
    if matches!(source, Source::None) {
        return;
    }
    if let Some(mask) = active {
        assert_eq!(mask.len(), grid.n_active());
    }
    let loads: Vec<[f64; N_MODES]> = grid
        .geometry
        .par_iter()
        .map(|geom| {
            source_load_vector(geom.x_min, geom.x_max, geom.y_min, geom.y_max, |x, y| {
                pulse_source_value(source, x, y, t)
            })
        })
        .collect();
    for (cell, load) in loads.iter().enumerate() {
        if !active.map(|mask| mask[cell]).unwrap_or(true) {
            continue;
        }
        let start = cell * DOFS_PER_CELL;
        for m in 0..N_MODES {
            rhs[start + m] += load[m];
        }
    }
}

pub fn source_power(grid: &Grid, source: &Source, t: f64, u: &[f64]) -> f64 {
    source_power_masked(grid, source, t, u, None)
}

pub fn source_power_masked(
    grid: &Grid,
    source: &Source,
    t: f64,
    u: &[f64],
    active: Option<&[bool]>,
) -> f64 {
    if matches!(source, Source::None) {
        return 0.0;
    }
    if let Some(mask) = active {
        assert_eq!(mask.len(), grid.n_active());
    }
    grid.geometry
        .par_iter()
        .enumerate()
        .map(|(cell, geom)| {
            if !active.map(|mask| mask[cell]).unwrap_or(true) {
                return 0.0;
            }
            let load =
                source_load_vector(geom.x_min, geom.x_max, geom.y_min, geom.y_max, |x, y| {
                    pulse_source_value(source, x, y, t)
                });
            let (p, _, _) = split_fields(cell_state(u, cell));
            let mut w = 0.0;
            for m in 0..N_MODES {
                w += p[m] * load[m];
            }
            w
        })
        .sum()
}

pub fn receiver_mean_pressure(grid: &Grid, u: &[f64], receiver: usize) -> f64 {
    let recv = &grid.receivers[receiver];
    let mut sum = 0.0;
    for &cell in &recv.local_cells {
        let geom = grid.geometry[cell];
        let area = (geom.x_max - geom.x_min) * (geom.y_max - geom.y_min);
        let (p, _, _) = split_fields(cell_state(u, cell));
        sum += area * p[0];
    }
    sum / recv.area
}

pub fn grid_critical_dt(grid: &Grid) -> f64 {
    let mut max_c = 0.0_f64;
    let mut min_hx = f64::INFINITY;
    let mut min_hy = f64::INFINITY;
    for (geom, mat) in grid.geometry.iter().zip(grid.materials.iter()) {
        let c = sound_speed(mat.density, mat.bulk_modulus);
        max_c = max_c.max(c);
        min_hx = min_hx.min(geom.x_max - geom.x_min);
        min_hy = min_hy.min(geom.y_max - geom.y_min);
    }
    critical_dt(max_c, min_hx, min_hy, 0.0)
}

pub(crate) fn resolved_time(grid: &Grid, time: &TimeSpec) -> Result<(f64, usize), CaseError> {
    let dt_c = grid_critical_dt(grid);
    if !dt_c.is_finite() || dt_c <= 0.0 || time.dt_base / dt_c >= usize::MAX as f64 {
        return Err(CaseError::Invalid("непредставимый устойчивый шаг времени"));
    }
    let subdivision = resolve_subdivision(time.dt_base, dt_c, time.subdivision);
    let dt = effective_dt(time.dt_base, subdivision);
    if dt == 0.0 || time.end_layer.checked_mul(subdivision).is_none() {
        return Err(CaseError::Invalid(
            "непредставимое число шагов после уточнения",
        ));
    }
    Ok((dt, subdivision))
}

/// Начальное состояние и его энергия. Амплитуда, квадрат которой не
/// помещается в FP64, отклоняется до первого шага.
pub(crate) fn checked_initial_state(
    grid: &Grid,
    initial: &InitialCondition,
) -> Result<(Vec<f64>, f64), CaseError> {
    let unrepresentable =
        CaseError::Invalid("начальное поле или его энергия не представимы конечным числом");
    let u = initial_state(grid, initial);
    if !u.iter().all(|value| value.is_finite()) {
        return Err(unrepresentable);
    }
    let energy = acoustic_energy(&u, &grid.geometry, &grid.materials, None);
    if !energy.is_finite() {
        return Err(unrepresentable);
    }
    Ok((u, energy))
}

#[derive(Clone, Debug)]
pub struct Solver {
    pub grid: Grid,
    pub source: Source,
    pub dt: f64,
    pub n_steps: usize,
    pub observe_begin_step: usize,
    pub observe_end_step: usize,
    pub u: Vec<f64>,
    pub t: f64,
    pub step_index: usize,
    pub budget: IntegratedBudget,
    pub receiver_history: Vec<Vec<f64>>,
    energy0: f64,
}

impl Solver {
    pub fn from_case(case: &CaseInput) -> Self {
        Self::try_from_case(case).expect("неверные входные данные решателя")
    }

    pub fn try_from_case(case: &CaseInput) -> Result<Self, CaseError> {
        case.validate()?;
        let grid = Grid::build(&case.to_grid_spec());
        let (dt, subdivision) = resolved_time(&grid, &case.time)?;
        let (u, energy0) = checked_initial_state(&grid, &case.initial)?;
        let n_recv = grid.receivers.len();
        let mut solver = Self {
            grid,
            source: case.source.clone(),
            dt,
            n_steps: case.time.end_layer * subdivision,
            observe_begin_step: case.time.observe_begin_layer * subdivision,
            observe_end_step: case.time.observe_end_layer * subdivision,
            u,
            t: 0.0,
            step_index: 0,
            budget: IntegratedBudget::default(),
            receiver_history: vec![Vec::new(); n_recv],
            energy0,
        };
        solver.record_if_observed();
        Ok(solver)
    }

    pub fn acoustic_energy(&self) -> f64 {
        acoustic_energy(&self.u, &self.grid.geometry, &self.grid.materials, None)
    }

    pub fn energy0(&self) -> f64 {
        self.energy0
    }

    pub fn energy_defect(&self) -> f64 {
        self.budget
            .energy_defect(self.energy0, self.acoustic_energy())
    }

    pub fn compute_rhs(&self, t: f64, u: &[f64], du: &mut [f64]) -> StageBudget {
        du.fill(0.0);
        add_volume_rhs(u, du, &self.grid.geometry, None);
        let losses = add_face_rhs(&self.grid, u, du, None);
        add_source_rhs(&self.grid, &self.source, t, du);
        let power = source_power(&self.grid, &self.source, t, u);
        apply_inverse_mass(du, &self.grid.geometry, &self.grid.materials, None);
        StageBudget::from_losses(power, losses)
    }

    pub fn step_once(&mut self) {
        let n = self.u.len();
        let mut k1 = vec![0.0; n];
        let mut k2 = vec![0.0; n];
        let mut k3 = vec![0.0; n];
        let mut k4 = vec![0.0; n];
        let mut stage = vec![0.0; n];
        let dt = self.dt;
        let t = self.t;

        let b1 = self.compute_rhs(t, &self.u, &mut k1);
        self.budget.accumulate(0, dt, b1);

        for i in 0..n {
            stage[i] = self.u[i] + 0.5 * dt * k1[i];
        }
        let b2 = self.compute_rhs(t + 0.5 * dt, &stage, &mut k2);
        self.budget.accumulate(1, dt, b2);

        for i in 0..n {
            stage[i] = self.u[i] + 0.5 * dt * k2[i];
        }
        let b3 = self.compute_rhs(t + 0.5 * dt, &stage, &mut k3);
        self.budget.accumulate(2, dt, b3);

        for i in 0..n {
            stage[i] = self.u[i] + dt * k3[i];
        }
        let b4 = self.compute_rhs(t + dt, &stage, &mut k4);
        self.budget.accumulate(3, dt, b4);

        let w = dt / 6.0;
        for i in 0..n {
            self.u[i] += w * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        self.step_index += 1;
        self.t = self.step_index as f64 * dt;
        self.record_if_observed();
    }

    fn record_if_observed(&mut self) {
        if self.step_index < self.observe_begin_step || self.step_index > self.observe_end_step {
            return;
        }
        let expected = self.step_index - self.observe_begin_step;
        let already = self.receiver_history.first().map(|h| h.len()).unwrap_or(0);
        if already != expected {
            return;
        }
        for (r, hist) in self.receiver_history.iter_mut().enumerate() {
            hist.push(receiver_mean_pressure(&self.grid, &self.u, r));
        }
    }

    pub fn run_steps(&mut self, steps: usize) {
        for _ in 0..steps {
            if self.step_index >= self.n_steps {
                break;
            }
            self.step_once();
        }
    }

    pub fn run(&mut self) {
        self.run_steps(self.n_steps);
    }
}
