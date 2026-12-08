//! Переносимая контрольная точка между шагами RK4.
//!
//! Файл в порядке little-endian. Заголовок пишет только ранг 0.
//! Поля лежат по смещению `H + 8 (27 a + 9 k + m)`: `a` — номер записи
//! в каноническом порядке, `k = 0,1,2` — давление и две скорости,
//! `m = 0..8` — мода. Ранг с пустым набором ячеек всё равно участвует
//! в коллективной записи, отдавая нулевой объём.
//!
//! Смещения совпадают с тем, что каждый ранг передал бы в
//! `MPI_File_write_at_all`: общий файл, свои интервалы, один и тот же
//! порядок вызовов.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use thiserror::Error;

use crate::io::case::{CaseInput, Epoch, InitialCondition, Source};
use crate::mesh::grid::ScreenSpec;

pub const VERSION: u32 = 1;
const MAGIC: &[u8; 4] = b"R4C2";
const CASE_TRAILER: &[u8; 4] = b"CASE";
const RECORD_BYTES: usize = 4 + 27 * 8;

fn logical_size(nx: u32, ny: u32, n_active: usize) -> Result<u64, CheckpointError> {
    let logical = u64::from(nx) * u64::from(ny);
    if n_active == 0 || n_active as u64 > logical {
        return Err(CheckpointError::Incompatible);
    }
    Ok(logical)
}

/// Stable fingerprint of the numerical input, excluding display labels and limits.
pub(crate) fn case_signature(case: &CaseInput) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut feed = |words: &[u64]| {
        for byte in words.iter().flat_map(|word| word.to_le_bytes()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    };
    for axis in [&case.xfaces, &case.yfaces, &case.omega] {
        feed(&[axis.len() as u64]);
        for v in axis {
            feed(&[v.to_bits()]);
        }
    }
    match case.screen {
        ScreenSpec::None => feed(&[0]),
        ScreenSpec::Rect {
            i_begin,
            i_end,
            j_begin,
            j_end,
        } => feed(&[
            1,
            i_begin as u64,
            i_end as u64,
            j_begin as u64,
            j_end as u64,
        ]),
    }
    feed(&[case.materials.len() as u64]);
    for m in &case.materials {
        feed(
            &[
                m.x_min,
                m.x_max,
                m.y_min,
                m.y_max,
                m.density,
                m.bulk_modulus,
            ]
            .map(f64::to_bits),
        );
    }
    feed(&case.outer_boundary.map(u64::from));
    feed(&case.screen_boundary.map(u64::from));
    for coat in case.outer_coat.iter().chain(&case.screen_coat) {
        feed(&coat.map(f64::to_bits));
    }
    feed(&case.scales.map(f64::to_bits));
    match case.initial {
        InitialCondition::Zero => feed(&[0]),
        InitialCondition::Cavity {
            amplitude,
            mode_x,
            mode_y,
        } => feed(&[1, amplitude.to_bits(), mode_x as u64, mode_y as u64]),
        InitialCondition::PlanarPacket {
            amplitude,
            center,
            width,
            axis,
            direction,
        } => feed(&[
            2,
            amplitude.to_bits(),
            center.to_bits(),
            width.to_bits(),
            axis as u64,
            direction.to_bits(),
        ]),
    }
    match &case.source {
        Source::None => feed(&[0]),
        Source::Pulse {
            amplitude,
            x0,
            y0,
            width_x,
            width_y,
            duration,
            ..
        } => {
            feed(&[1]);
            feed(&[*amplitude, *x0, *y0, *width_x, *width_y, *duration].map(f64::to_bits));
        }
    }
    feed(&[case.receivers.len() as u64]);
    for r in &case.receivers {
        feed(&[r.x_min, r.x_max, r.y_min, r.y_max].map(f64::to_bits));
    }
    let t = &case.time;
    feed(&[
        t.dt_base.to_bits(),
        t.subdivision as u64,
        t.end_layer as u64,
        t.observe_begin_layer as u64,
        t.observe_end_layer as u64,
    ]);
    hash
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointCell {
    pub canonical: u32,
    pub modes: [f64; 27],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub version: u32,
    pub id: String,
    pub epoch: Epoch,
    pub nx: u32,
    pub ny: u32,
    pub step_index: u64,
    pub dt: f64,
    pub t0: f64,
    pub energy0: f64,
    pub budget: [f64; 5],
    pub cells: Vec<CheckpointCell>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankWrite {
    pub rank: usize,
    pub n_ranks: usize,
    pub header: Vec<u8>,
    pub records: Vec<(usize, [f64; 27])>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CheckpointError {
    #[error("ошибка чтения или записи файла: {0}")]
    Io(String),
    #[error("файл контрольной точки оборван")]
    Truncated,
    #[error("в конце файла есть лишние байты")]
    Trailing,
    #[error("неверная сигнатура контрольной точки")]
    BadMagic,
    #[error("неподдерживаемая версия контрольной точки: {0}")]
    BadVersion(u32),
    #[error("в контрольной точке есть нечисловое значение")]
    NonFinite,
    #[error("повтор канонического номера {0}")]
    Duplicate(u32),
    #[error("канонический номер {0} не принадлежит активной сетке")]
    UnknownCell(u32),
    #[error("идентификатор случая не совпадает: файл `{file}`, расчёт `{case}`")]
    CaseMismatch { file: String, case: String },
    #[error("контрольная точка несовместима с сеткой, физикой или временем расчёта")]
    Incompatible,
    #[error("в коллективной записи нет ранга {0}")]
    MissingRank(usize),
    #[error("заголовок пишет только нулевой ранг")]
    HeaderRank,
    #[error("записи контрольной точки пересекаются")]
    Overlap,
    #[error("не все ячейки попали в коллективную запись")]
    Incomplete,
    #[error("пустой идентификатор случая")]
    EmptyId,
}

/// Дописывает после таблицы полей отпечаток расчёта: `CASE` и 8 байт.
/// Как и заголовок, эту запись делает нулевой ранг.
pub(crate) fn sign(mut bytes: Vec<u8>, signature: u64) -> Vec<u8> {
    bytes.extend_from_slice(CASE_TRAILER);
    bytes.extend_from_slice(&signature.to_le_bytes());
    bytes
}

pub fn header_len(id_len: usize, n_active: usize) -> usize {
    100 + id_len + 4 * n_active
}

pub fn coefficient_offset(header: usize, record: usize, field: usize, mode: usize) -> usize {
    assert!(field < 3 && mode < 9);
    header + 8 * (27 * record + 9 * field + mode)
}

impl Checkpoint {
    pub fn normalized(&self) -> Result<Self, CheckpointError> {
        if self.version != VERSION {
            return Err(CheckpointError::BadVersion(self.version));
        }
        if self.id.is_empty() {
            return Err(CheckpointError::EmptyId);
        }
        if !self.dt.is_finite()
            || self.dt <= 0.0
            || !self.t0.is_finite()
            || !self.energy0.is_finite()
        {
            return Err(CheckpointError::NonFinite);
        }
        if self.budget.iter().any(|v| !v.is_finite()) {
            return Err(CheckpointError::NonFinite);
        }
        let logical = logical_size(self.nx, self.ny, self.cells.len())?;
        let mut cells = self.cells.clone();
        cells.sort_by_key(|cell| cell.canonical);
        for pair in cells.windows(2) {
            if pair[0].canonical == pair[1].canonical {
                return Err(CheckpointError::Duplicate(pair[0].canonical));
            }
        }
        for cell in &cells {
            if u64::from(cell.canonical) >= logical {
                return Err(CheckpointError::UnknownCell(cell.canonical));
            }
            if cell.modes.iter().any(|v| !v.is_finite()) {
                return Err(CheckpointError::NonFinite);
            }
        }
        let mut out = self.clone();
        out.cells = cells;
        Ok(out)
    }

    pub fn encode(&self) -> Result<Vec<u8>, CheckpointError> {
        let cp = self.normalized()?;
        let mut buf =
            Vec::with_capacity(header_len(cp.id.len(), cp.cells.len()) + cp.cells.len() * 27 * 8);
        buf.extend_from_slice(MAGIC);
        push_u32(&mut buf, VERSION);
        push_u32(&mut buf, cp.epoch.code());
        push_u32(&mut buf, cp.nx);
        push_u32(&mut buf, cp.ny);
        push_u32(&mut buf, cp.cells.len() as u32);
        push_u64(&mut buf, cp.step_index);
        push_f64(&mut buf, cp.dt)?;
        push_f64(&mut buf, cp.t0)?;
        push_f64(&mut buf, cp.energy0)?;
        for value in cp.budget {
            push_f64(&mut buf, value)?;
        }
        push_u32(&mut buf, cp.id.len() as u32);
        buf.extend_from_slice(cp.id.as_bytes());
        for cell in &cp.cells {
            push_u32(&mut buf, cell.canonical);
        }
        debug_assert_eq!(buf.len(), header_len(cp.id.len(), cp.cells.len()));
        for cell in &cp.cells {
            for value in cell.modes {
                push_f64(&mut buf, value)?;
            }
        }
        Ok(buf)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, CheckpointError> {
        Self::decode_with_signature(bytes).map(|(checkpoint, _)| checkpoint)
    }

    pub(crate) fn decode_with_signature(
        bytes: &[u8],
    ) -> Result<(Self, Option<u64>), CheckpointError> {
        let mut cursor = Cursor { buf: bytes, pos: 0 };
        let magic = cursor.take(4)?;
        if magic != MAGIC {
            return Err(CheckpointError::BadMagic);
        }
        let version = cursor.u32()?;
        if version != VERSION {
            return Err(CheckpointError::BadVersion(version));
        }
        let epoch = Epoch::from_code(cursor.u32()?).ok_or(CheckpointError::Incompatible)?;
        let nx = cursor.u32()?;
        let ny = cursor.u32()?;
        let n_active = cursor.u32()? as usize;
        let logical = logical_size(nx, ny, n_active)?;
        let step_index = cursor.u64()?;
        let dt = cursor.f64()?;
        let t0 = cursor.f64()?;
        let energy0 = cursor.f64()?;
        let mut budget = [0.0; 5];
        for slot in &mut budget {
            *slot = cursor.f64()?;
        }
        let id_len = cursor.u32()? as usize;
        let id_bytes = cursor.take(id_len)?;
        let id = std::str::from_utf8(id_bytes)
            .map_err(|_| CheckpointError::Incompatible)?
            .to_string();
        if id.is_empty() {
            return Err(CheckpointError::EmptyId);
        }
        let required = n_active
            .checked_mul(RECORD_BYTES)
            .ok_or(CheckpointError::Incompatible)?;
        let remaining = &bytes[cursor.pos..];
        let trailer = remaining
            .get(required..)
            .ok_or(CheckpointError::Truncated)?;
        let signature = match trailer.strip_prefix(CASE_TRAILER) {
            Some(body) if body.len() < 8 => return Err(CheckpointError::Truncated),
            Some(body) if body.len() == 8 => Some(u64::from_le_bytes(body.try_into().unwrap())),
            _ if trailer.is_empty() => None,
            _ => return Err(CheckpointError::Trailing),
        };
        let mut cells = Vec::with_capacity(n_active);
        for _ in 0..n_active {
            let canonical = cursor.u32()?;
            if u64::from(canonical) >= logical {
                return Err(CheckpointError::UnknownCell(canonical));
            }
            cells.push(CheckpointCell {
                canonical,
                modes: [0.0; 27],
            });
        }
        for cell in &mut cells {
            for mode in &mut cell.modes {
                *mode = cursor.f64()?;
            }
        }
        if dt <= 0.0 {
            return Err(CheckpointError::NonFinite);
        }
        for pair in cells.windows(2) {
            if pair[1].canonical == pair[0].canonical {
                return Err(CheckpointError::Duplicate(pair[1].canonical));
            }
            if pair[1].canonical < pair[0].canonical {
                return Err(CheckpointError::Incompatible);
            }
        }
        Ok((
            Self {
                version,
                id,
                epoch,
                nx,
                ny,
                step_index,
                dt,
                t0,
                energy0,
                budget,
                cells,
            },
            signature,
        ))
    }

    pub fn write_path(&self, path: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let bytes = self.encode()?;
        fs::write(path, bytes).map_err(|err| CheckpointError::Io(err.to_string()))
    }

    pub fn read_path(path: impl AsRef<Path>) -> Result<Self, CheckpointError> {
        let bytes = fs::read(path).map_err(|err| CheckpointError::Io(err.to_string()))?;
        Self::decode(&bytes)
    }
}

pub fn rank_writes(
    checkpoint: &Checkpoint,
    owner_of_record: &[usize],
    n_ranks: usize,
) -> Result<Vec<RankWrite>, CheckpointError> {
    if n_ranks == 0 || owner_of_record.len() != checkpoint.cells.len() {
        return Err(CheckpointError::Incompatible);
    }
    if owner_of_record.iter().any(|&rank| rank >= n_ranks) {
        return Err(CheckpointError::Incompatible);
    }
    let mut paired: Vec<(CheckpointCell, usize)> = checkpoint
        .cells
        .iter()
        .cloned()
        .zip(owner_of_record.iter().copied())
        .collect();
    paired.sort_by_key(|(cell, _)| cell.canonical);
    let sorted = Checkpoint {
        cells: paired.iter().map(|(cell, _)| cell.clone()).collect(),
        ..checkpoint.clone()
    };
    let sorted = sorted.normalized()?;
    let header = sorted.encode()?;
    let header = header[..header_len(sorted.id.len(), sorted.cells.len())].to_vec();
    let mut writes = Vec::with_capacity(n_ranks);
    for rank in 0..n_ranks {
        let records = paired
            .iter()
            .enumerate()
            .filter_map(|(index, (cell, owner))| {
                if *owner == rank {
                    Some((index, cell.modes))
                } else {
                    None
                }
            })
            .collect();
        writes.push(RankWrite {
            rank,
            n_ranks,
            header: if rank == 0 {
                header.clone()
            } else {
                Vec::new()
            },
            records,
        });
    }
    Ok(writes)
}

pub fn merge_rank_writes(writes: &[RankWrite]) -> Result<Vec<u8>, CheckpointError> {
    if writes.is_empty() {
        return Err(CheckpointError::MissingRank(0));
    }
    let n_ranks = writes[0].n_ranks;
    if writes.len() != n_ranks || writes.iter().any(|write| write.n_ranks != n_ranks) {
        return Err(CheckpointError::Incompatible);
    }
    let mut seen_ranks = HashSet::new();
    for write in writes {
        if write.rank >= n_ranks || !seen_ranks.insert(write.rank) {
            return Err(CheckpointError::Incompatible);
        }
        if write.rank != 0 && !write.header.is_empty() {
            return Err(CheckpointError::HeaderRank);
        }
    }
    for rank in 0..n_ranks {
        if !seen_ranks.contains(&rank) {
            return Err(CheckpointError::MissingRank(rank));
        }
    }
    let header = writes
        .iter()
        .find(|write| write.rank == 0)
        .map(|write| write.header.as_slice())
        .filter(|header| !header.is_empty())
        .ok_or(CheckpointError::HeaderRank)?;
    let mut cursor = Cursor {
        buf: header,
        pos: 20,
    };
    let n_active = cursor.u32()? as usize;
    cursor.take(72)?;
    let id_len = cursor.u32()? as usize;
    cursor.take(id_len)?;
    cursor.take(
        n_active
            .checked_mul(4)
            .ok_or(CheckpointError::Incompatible)?,
    )?;
    if cursor.pos != header.len() {
        return Err(CheckpointError::Incompatible);
    }
    let size = n_active
        .checked_mul(27 * 8)
        .and_then(|n| n.checked_add(header.len()))
        .ok_or(CheckpointError::Incompatible)?;
    let record_count = writes.iter().map(|w| w.records.len()).sum::<usize>();
    if record_count < n_active {
        return Err(CheckpointError::Incomplete);
    }
    let mut file = vec![0_u8; size];
    file[..header.len()].copy_from_slice(header);
    let mut covered = vec![false; n_active];
    for write in writes {
        for &(index, modes) in &write.records {
            if index >= n_active {
                return Err(CheckpointError::Incompatible);
            }
            if covered[index] {
                return Err(CheckpointError::Overlap);
            }
            covered[index] = true;
            for (mode, value) in modes.iter().enumerate() {
                if !value.is_finite() {
                    return Err(CheckpointError::NonFinite);
                }
                let offset = coefficient_offset(header.len(), index, mode / 9, mode % 9);
                file[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    if covered.iter().any(|flag| !flag) {
        return Err(CheckpointError::Incomplete);
    }
    Checkpoint::decode(&file)?;
    Ok(file)
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CheckpointError> {
        let end = self.pos.checked_add(n).ok_or(CheckpointError::Truncated)?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(CheckpointError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, CheckpointError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, CheckpointError> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64, CheckpointError> {
        let bytes = self.take(8)?;
        let value = f64::from_le_bytes(bytes.try_into().unwrap());
        if !value.is_finite() {
            return Err(CheckpointError::NonFinite);
        }
        Ok(value)
    }
}

fn push_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_f64(buf: &mut Vec<u8>, value: f64) -> Result<(), CheckpointError> {
    if !value.is_finite() {
        return Err(CheckpointError::NonFinite);
    }
    buf.extend_from_slice(&value.to_le_bytes());
    Ok(())
}
