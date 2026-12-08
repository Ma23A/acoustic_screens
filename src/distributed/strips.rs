//! Разбиение логической сетки на непрерывные полосы по индексу `i`.
//!
//! Рангов больше, чем столбцов, до счёта не допускаем: иначе полоса пуста
//! из-за числа процессов, а не из-за экрана. Столбец, целиком закрытый
//! экраном, остаётся пустым рангом и участвует в обмене пустым сообщением.

use thiserror::Error;

use crate::mesh::grid::{Grid, SIDE_MINUS_X, SIDE_PLUS_X};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum StripError {
    #[error("число рангов должно быть положительным")]
    NoRanks,
    #[error("рангов {n_ranks} больше, чем столбцов сетки {nx}")]
    TooManyRanks { n_ranks: usize, nx: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankOwnership {
    pub rank: usize,
    pub n_ranks: usize,
    pub i_begin: usize,
    pub i_end: usize,
    pub owned_local: Vec<usize>,
    pub owned: Vec<bool>,
    pub send_left: Vec<usize>,
    pub send_right: Vec<usize>,
    pub recv_left: Vec<usize>,
    pub recv_right: Vec<usize>,
    pub left_rank: Option<usize>,
    pub right_rank: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripMap {
    pub ranks: Vec<RankOwnership>,
    pub owner_of_local: Vec<usize>,
}

pub fn strip_bounds(nx: usize, n_ranks: usize) -> Result<Vec<(usize, usize)>, StripError> {
    if n_ranks == 0 {
        return Err(StripError::NoRanks);
    }
    if nx == 0 || n_ranks > nx {
        return Err(StripError::TooManyRanks { n_ranks, nx });
    }
    let base = nx / n_ranks;
    let rem = nx % n_ranks;
    let mut bounds = Vec::with_capacity(n_ranks);
    let mut cursor = 0;
    for rank in 0..n_ranks {
        let len = base + usize::from(rank < rem);
        bounds.push((cursor, cursor + len));
        cursor += len;
    }
    debug_assert_eq!(cursor, nx);
    Ok(bounds)
}

fn sort_by_canonical(grid: &Grid, cells: &mut [usize]) {
    cells.sort_by_key(|&local| grid.canonical_of_local[local]);
}

pub fn plan_strips(grid: &Grid, n_ranks: usize) -> Result<StripMap, StripError> {
    let bounds = strip_bounds(grid.nx, n_ranks)?;
    let n_active = grid.n_active();
    let mut owner_of_local = vec![0; n_active];
    let mut owned_lists = vec![Vec::new(); n_ranks];

    for local in 0..n_active {
        let canonical = grid.canonical_of_local[local];
        let i = canonical % grid.nx;
        let rank = bounds
            .iter()
            .position(|(begin, end)| i >= *begin && i < *end)
            .expect("каждый столбец принадлежит одной полосе");
        owner_of_local[local] = rank;
        owned_lists[rank].push(local);
    }
    for list in &mut owned_lists {
        sort_by_canonical(grid, list);
    }

    let mut ranks = Vec::with_capacity(n_ranks);
    for (rank, (i_begin, i_end)) in bounds.iter().copied().enumerate() {
        let mut owned = vec![false; n_active];
        for &local in &owned_lists[rank] {
            owned[local] = true;
        }
        let mut send_left = Vec::new();
        let mut send_right = Vec::new();
        let mut recv_left = Vec::new();
        let mut recv_right = Vec::new();
        for &local in &owned_lists[rank] {
            if let Some(neighbor) = grid.neighbors[local][SIDE_MINUS_X] {
                if owner_of_local[neighbor] != rank {
                    send_left.push(local);
                    recv_left.push(neighbor);
                }
            }
            if let Some(neighbor) = grid.neighbors[local][SIDE_PLUS_X] {
                if owner_of_local[neighbor] != rank {
                    send_right.push(local);
                    recv_right.push(neighbor);
                }
            }
        }
        sort_by_canonical(grid, &mut send_left);
        sort_by_canonical(grid, &mut send_right);
        sort_by_canonical(grid, &mut recv_left);
        sort_by_canonical(grid, &mut recv_right);

        let left_rank = if recv_left.is_empty() {
            None
        } else {
            Some(
                rank.checked_sub(1)
                    .expect("у нулевой полосы нет левого соседа"),
            )
        };
        let right_rank = if recv_right.is_empty() {
            None
        } else {
            Some(rank + 1)
        };

        ranks.push(RankOwnership {
            rank,
            n_ranks,
            i_begin,
            i_end,
            owned_local: owned_lists[rank].clone(),
            owned,
            send_left,
            send_right,
            recv_left,
            recv_right,
            left_rank,
            right_rank,
        });
    }

    Ok(StripMap {
        ranks,
        owner_of_local,
    })
}
