//! Расчёт по полосам: на каждой стадии RK4 следы соседей подставляются
//! в граничный поток, а правая часть пишется только в свои ячейки.

use thiserror::Error;

use crate::distributed::exchange::sync_ghosts;
use crate::distributed::faces::add_owned_face_rhs;
use crate::distributed::fault::{agree_faults, fault_flags, reduce_fault_flag, PhaseFault};
use crate::distributed::strips::{plan_strips, StripError, StripMap};
use crate::io::case::{CaseError, CaseInput, Epoch};
use crate::io::checkpoint::{
    case_signature, merge_rank_writes, rank_writes, sign, Checkpoint, CheckpointCell,
    CheckpointError, RankWrite,
};
use crate::mesh::grid::Grid;
use crate::parallel::cells::{
    acoustic_energy, add_volume_rhs, apply_inverse_mass, cell_state, cell_state_mut, split_fields,
    DOFS_PER_CELL,
};
use crate::parallel::first_touch::first_touch_zero;
use crate::solver::{
    add_source_rhs_masked, checked_initial_state, resolved_time, source_power_masked,
    IntegratedBudget, StageBudget,
};

const EXCHANGE_PHASES: [&str; 4] = [
    "обмен стадии 1",
    "обмен стадии 2",
    "обмен стадии 3",
    "обмен стадии 4",
];

#[derive(Debug, Error)]
pub enum DistributedError {
    #[error(transparent)]
    Case(#[from] CaseError),
    #[error(transparent)]
    Strips(#[from] StripError),
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
}

#[derive(Debug)]
pub struct DistributedSolver {
    pub grid: Grid,
    pub map: StripMap,
    pub states: Vec<Vec<f64>>,
    pub dt: f64,
    pub n_steps: usize,
    pub observe_begin_step: usize,
    pub observe_end_step: usize,
    pub t: f64,
    pub t0: f64,
    pub step_index: usize,
    pub budget: IntegratedBudget,
    pub receiver_history: Vec<Vec<f64>>,
    pub exchanges: usize,
    energy0: f64,
    history_base: usize,
    source: crate::io::case::Source,
    id: String,
    epoch: Epoch,
    case_signature: u64,
    fault: Option<PhaseFault>,
    k1: Vec<Vec<f64>>,
    k2: Vec<Vec<f64>>,
    k3: Vec<Vec<f64>>,
    k4: Vec<Vec<f64>>,
    stage: Vec<Vec<f64>>,
}

impl DistributedSolver {
    pub fn from_case(case: &CaseInput, n_ranks: usize) -> Result<Self, DistributedError> {
        case.validate()?;
        let grid = Grid::build(&case.to_grid_spec());
        let map = plan_strips(&grid, n_ranks)?;
        let (dt, subdivision) = resolved_time(&grid, &case.time)?;
        let (full, energy0) = checked_initial_state(&grid, &case.initial)?;
        let n = full.len();
        let threads = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1);
        let mut states = Vec::with_capacity(n_ranks);
        for ownership in &map.ranks {
            let (mut state, _) = first_touch_zero(n, threads);
            for &local in &ownership.owned_local {
                cell_state_mut(&mut state, local).copy_from_slice(cell_state(&full, local));
            }
            states.push(state);
        }
        sync_ghosts(&mut states, &map);
        let n_recv = grid.receivers.len();
        let mut solver = Self {
            grid,
            map,
            states,
            dt,
            n_steps: case.time.end_layer * subdivision,
            observe_begin_step: case.time.observe_begin_layer * subdivision,
            observe_end_step: case.time.observe_end_layer * subdivision,
            t: 0.0,
            t0: 0.0,
            step_index: 0,
            budget: IntegratedBudget::default(),
            receiver_history: vec![Vec::new(); n_recv],
            exchanges: 0,
            energy0,
            history_base: 0,
            source: case.source.clone(),
            id: case.id.clone(),
            epoch: case.epoch,
            case_signature: case_signature(case),
            fault: None,
            k1: blank(n_ranks, n),
            k2: blank(n_ranks, n),
            k3: blank(n_ranks, n),
            k4: blank(n_ranks, n),
            stage: blank(n_ranks, n),
        };
        solver.record_if_observed();
        Ok(solver)
    }

    pub fn from_checkpoint(
        case: &CaseInput,
        bytes: &[u8],
        n_ranks: usize,
    ) -> Result<Self, DistributedError> {
        let (checkpoint, signature) = Checkpoint::decode_with_signature(bytes)?;
        if checkpoint.id != case.id || checkpoint.epoch != case.epoch {
            return Err(CheckpointError::CaseMismatch {
                file: checkpoint.id,
                case: case.id.clone(),
            }
            .into());
        }
        // Файл без отпечатка расчёта обрезан ровно по концу таблицы полей:
        // совместимость физики по нему проверить нельзя.
        match signature {
            None => return Err(CheckpointError::Truncated.into()),
            Some(signature) if signature != case_signature(case) => {
                return Err(CheckpointError::Incompatible.into());
            }
            Some(_) => {}
        }
        let mut solver = Self::from_case(case, n_ranks)?;
        if checkpoint.nx as usize != solver.grid.nx
            || checkpoint.ny as usize != solver.grid.ny
            || checkpoint.cells.len() != solver.grid.n_active()
            || checkpoint.dt != solver.dt
            || !solver
                .dt
                .mul_add(solver.n_steps as f64, checkpoint.t0)
                .is_finite()
        {
            return Err(CheckpointError::Incompatible.into());
        }
        if checkpoint.step_index > solver.n_steps as u64 {
            return Err(CheckpointError::Incompatible.into());
        }
        for state in &mut solver.states {
            state.fill(0.0);
        }
        let mut seen = vec![false; solver.grid.n_logical()];
        for cell in &checkpoint.cells {
            let canonical = cell.canonical as usize;
            let local = solver
                .grid
                .local_of_canonical
                .get(canonical)
                .copied()
                .flatten()
                .ok_or(CheckpointError::UnknownCell(cell.canonical))?;
            let rank = solver.map.owner_of_local[local];
            cell_state_mut(&mut solver.states[rank], local).copy_from_slice(&cell.modes);
            seen[canonical] = true;
        }
        for &canonical in &solver.grid.canonical_of_local {
            if !seen[canonical] {
                return Err(CheckpointError::UnknownCell(canonical as u32).into());
            }
        }
        sync_ghosts(&mut solver.states, &solver.map);
        solver.step_index = checkpoint.step_index as usize;
        solver.t0 = checkpoint.t0;
        solver.t = checkpoint.t0 + checkpoint.step_index as f64 * solver.dt;
        solver.energy0 = checkpoint.energy0;
        solver.budget = IntegratedBudget::from_array(checkpoint.budget);
        solver.history_base = solver.step_index;
        for history in &mut solver.receiver_history {
            history.clear();
        }
        solver.record_if_observed();
        Ok(solver)
    }

    pub fn acoustic_energy(&self) -> f64 {
        self.map
            .ranks
            .iter()
            .enumerate()
            .map(|(rank, ownership)| {
                acoustic_energy(
                    &self.states[rank],
                    &self.grid.geometry,
                    &self.grid.materials,
                    Some(&ownership.owned),
                )
            })
            .sum()
    }

    pub fn energy0(&self) -> f64 {
        self.energy0
    }

    pub fn energy_defect(&self) -> f64 {
        self.budget
            .energy_defect(self.energy0, self.acoustic_energy())
    }

    pub fn gather_state(&self) -> Vec<f64> {
        let mut u = vec![0.0; self.grid.n_active() * DOFS_PER_CELL];
        for (rank, ownership) in self.map.ranks.iter().enumerate() {
            for &local in &ownership.owned_local {
                cell_state_mut(&mut u, local)
                    .copy_from_slice(cell_state(&self.states[rank], local));
            }
        }
        u
    }

    pub fn checkpoint(&self) -> Result<Checkpoint, CheckpointError> {
        if self.fault.is_some() {
            return Err(CheckpointError::NonFinite);
        }
        let mut cells = Vec::new();
        for (rank, ownership) in self.map.ranks.iter().enumerate() {
            for &local in &ownership.owned_local {
                let mut modes = [0.0; 27];
                modes.copy_from_slice(cell_state(&self.states[rank], local));
                cells.push(CheckpointCell {
                    canonical: u32::try_from(self.grid.canonical_of_local[local])
                        .map_err(|_| CheckpointError::Incompatible)?,
                    modes,
                });
            }
        }
        Checkpoint {
            version: crate::io::checkpoint::VERSION,
            id: self.id.clone(),
            epoch: self.epoch,
            nx: self.grid.nx as u32,
            ny: self.grid.ny as u32,
            step_index: self.step_index as u64,
            dt: self.dt,
            t0: self.t0,
            energy0: self.energy0,
            budget: self.budget.as_array(),
            cells,
        }
        .normalized()
    }

    pub fn write_checkpoint(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), CheckpointError> {
        std::fs::write(path, self.checkpoint_bytes()?)
            .map_err(|error| CheckpointError::Io(error.to_string()))
    }

    /// Что каждый ранг передал бы в коллективную запись: заголовок у
    /// нулевого ранга, свои интервалы таблицы полей у владельцев ячеек,
    /// пустой список у полосы без ячеек.
    pub fn rank_writes(&self) -> Result<Vec<RankWrite>, CheckpointError> {
        let checkpoint = self.checkpoint()?;
        let owners: Vec<usize> = checkpoint
            .cells
            .iter()
            .map(|cell| {
                let local = self.grid.local_of_canonical[cell.canonical as usize]
                    .expect("контрольная точка собрана из активных ячеек");
                self.map.owner_of_local[local]
            })
            .collect();
        rank_writes(&checkpoint, &owners, self.map.ranks.len())
    }

    pub fn checkpoint_bytes(&self) -> Result<Vec<u8>, CheckpointError> {
        let table = merge_rank_writes(&self.rank_writes()?)?;
        Ok(sign(table, self.case_signature))
    }

    /// Отказ, согласованный рангами перед обменом, если он был.
    pub fn fault(&self) -> Option<&PhaseFault> {
        self.fault.as_ref()
    }

    pub fn step_once(&mut self) {
        if let Err(fault) = self.try_step_once() {
            panic!("{fault}");
        }
    }

    /// Один шаг RK4. Перед каждым из четырёх обменов ранги проверяют свои
    /// ячейки; при нечисловом значении у любого владельца обмен не
    /// выполняется никем, а слой, бюджет и время остаются прежними.
    pub fn try_step_once(&mut self) -> Result<(), PhaseFault> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        let dt = self.dt;
        let t = self.t;
        self.agree_before_exchange(false, 0)?;
        self.sync_states();
        let b1 = self.assemble_into(t, false, 1);

        self.form_stage(0.5 * dt, 1);
        self.agree_before_exchange(true, 1)?;
        self.sync_stage();
        let b2 = self.assemble_into(t + 0.5 * dt, true, 2);

        self.form_stage(0.5 * dt, 2);
        self.agree_before_exchange(true, 2)?;
        self.sync_stage();
        let b3 = self.assemble_into(t + 0.5 * dt, true, 3);

        self.form_stage(dt, 3);
        self.agree_before_exchange(true, 3)?;
        self.sync_stage();
        let b4 = self.assemble_into(t + dt, true, 4);

        for (stage, budget) in [b1, b2, b3, b4].into_iter().enumerate() {
            self.budget.accumulate(stage, dt, budget);
        }

        let w = dt / 6.0;
        let n_ranks = self.states.len();
        for rank in 0..n_ranks {
            let k1 = self.k1[rank].clone();
            let k2 = self.k2[rank].clone();
            let k3 = self.k3[rank].clone();
            let k4 = self.k4[rank].clone();
            let owned = self.map.ranks[rank].owned.clone();
            for (cell, is_owned) in owned.iter().copied().enumerate() {
                if !is_owned {
                    continue;
                }
                let start = cell * DOFS_PER_CELL;
                for dof in 0..DOFS_PER_CELL {
                    self.states[rank][start + dof] += w
                        * (k1[start + dof]
                            + 2.0 * k2[start + dof]
                            + 2.0 * k3[start + dof]
                            + k4[start + dof]);
                }
            }
        }
        self.step_index += 1;
        self.t = self.t0 + self.step_index as f64 * dt;
        self.record_if_observed();
        Ok(())
    }

    pub fn run_steps(&mut self, steps: usize) {
        if let Err(fault) = self.try_run_steps(steps) {
            panic!("{fault}");
        }
    }

    pub fn try_run_steps(&mut self, steps: usize) -> Result<(), PhaseFault> {
        for _ in 0..steps {
            if self.step_index >= self.n_steps {
                break;
            }
            self.try_step_once()?;
        }
        Ok(())
    }

    pub fn run(&mut self) {
        self.run_steps(self.n_steps.saturating_sub(self.step_index));
    }

    /// Локальная проверка каждого владельца и общая редукция флага.
    fn agree_before_exchange(&mut self, from_stage: bool, stage: usize) -> Result<(), PhaseFault> {
        let buffers = if from_stage {
            &self.stage
        } else {
            &self.states
        };
        let local: Vec<Option<PhaseFault>> = self
            .map
            .ranks
            .iter()
            .enumerate()
            .map(|(rank, ownership)| {
                ownership.owned_local.iter().find_map(|&cell| {
                    let dof = cell_state(&buffers[rank], cell)
                        .iter()
                        .position(|value| !value.is_finite())?;
                    Some(PhaseFault {
                        rank,
                        phase: EXCHANGE_PHASES[stage],
                        diagnostic: format!(
                            "нечисловой коэффициент {dof} в ячейке {} на шаге {}",
                            self.grid.canonical_of_local[cell], self.step_index
                        ),
                    })
                })
            })
            .collect();
        if reduce_fault_flag(&fault_flags(&local)) == 0 {
            return Ok(());
        }
        let fault = agree_faults(&local).expect("флаг отказа поднят хотя бы одним рангом");
        self.fault = Some(fault.clone());
        Err(fault)
    }

    fn sync_states(&mut self) {
        sync_ghosts(&mut self.states, &self.map);
        self.exchanges += 1;
    }

    fn sync_stage(&mut self) {
        sync_ghosts(&mut self.stage, &self.map);
        self.exchanges += 1;
    }

    fn form_stage(&mut self, factor: f64, slot: usize) {
        let n_ranks = self.states.len();
        for rank in 0..n_ranks {
            let u = self.states[rank].clone();
            let k = self.stage_derivative(rank, slot);
            self.stage[rank].fill(0.0);
            let owned = self.map.ranks[rank].owned.clone();
            for (cell, is_owned) in owned.iter().copied().enumerate() {
                if !is_owned {
                    continue;
                }
                let start = cell * DOFS_PER_CELL;
                for dof in 0..DOFS_PER_CELL {
                    self.stage[rank][start + dof] = u[start + dof] + factor * k[start + dof];
                }
            }
        }
    }

    fn stage_derivative(&self, rank: usize, slot: usize) -> Vec<f64> {
        match slot {
            1 => self.k1[rank].clone(),
            2 => self.k2[rank].clone(),
            3 => self.k3[rank].clone(),
            4 => self.k4[rank].clone(),
            _ => panic!("номер стадии должен быть от 1 до 4"),
        }
    }

    fn assemble_into(&mut self, t: f64, from_stage: bool, slot: usize) -> StageBudget {
        let mut total = StageBudget::default();
        let n_ranks = self.states.len();
        for rank in 0..n_ranks {
            let u = if from_stage {
                self.stage[rank].clone()
            } else {
                self.states[rank].clone()
            };
            let owned = self.map.ranks[rank].owned.clone();
            let mut rhs = vec![0.0; u.len()];
            let budget = assemble_rank(&self.grid, &self.source, &owned, &u, &mut rhs, t);
            match slot {
                1 => self.k1[rank].copy_from_slice(&rhs),
                2 => self.k2[rank].copy_from_slice(&rhs),
                3 => self.k3[rank].copy_from_slice(&rhs),
                4 => self.k4[rank].copy_from_slice(&rhs),
                _ => panic!("номер стадии должен быть от 1 до 4"),
            }
            total.add_assign(budget);
        }
        total
    }

    fn record_if_observed(&mut self) {
        let origin = self.history_base.max(self.observe_begin_step);
        if self.step_index < origin || self.step_index > self.observe_end_step {
            return;
        }
        let expected = self.step_index - origin;
        let already = self
            .receiver_history
            .first()
            .map(|history| history.len())
            .unwrap_or(0);
        if already != expected {
            return;
        }
        let means: Vec<f64> = (0..self.grid.receivers.len())
            .map(|receiver| self.receiver_mean(receiver))
            .collect();
        for (history, mean) in self.receiver_history.iter_mut().zip(means) {
            history.push(mean);
        }
    }

    fn receiver_mean(&self, receiver: usize) -> f64 {
        let recv = &self.grid.receivers[receiver];
        let mut sum = 0.0;
        for &cell in &recv.local_cells {
            let rank = self.map.owner_of_local[cell];
            let geom = self.grid.geometry[cell];
            let area = (geom.x_max - geom.x_min) * (geom.y_max - geom.y_min);
            let (pressure, _, _) = split_fields(cell_state(&self.states[rank], cell));
            sum += area * pressure[0];
        }
        sum / recv.area
    }
}

pub fn assemble_rank(
    grid: &Grid,
    source: &crate::io::case::Source,
    owned: &[bool],
    u: &[f64],
    rhs: &mut [f64],
    t: f64,
) -> StageBudget {
    rhs.fill(0.0);
    add_volume_rhs(u, rhs, &grid.geometry, Some(owned));
    let losses = add_owned_face_rhs(grid, owned, u, rhs);
    add_source_rhs_masked(grid, source, t, rhs, Some(owned));
    let power = source_power_masked(grid, source, t, u, Some(owned));
    apply_inverse_mass(rhs, &grid.geometry, &grid.materials, Some(owned));
    StageBudget::from_losses(power, losses)
}

fn blank(n_ranks: usize, len: usize) -> Vec<Vec<f64>> {
    vec![vec![0.0; len]; n_ranks]
}
