//! Обмен следов на каждой стадии RK4.
//!
//! Сосед получает модальное состояние приграничной ячейки: по нему
//! восстанавливаются следы давления и скорости. Четыре стадии имеют
//! одинаковый список партнёров, но разные состояния, поэтому обмен
//! повторяется после формирования каждой стадии.

use crate::distributed::strips::{RankOwnership, StripMap};
use crate::parallel::cells::DOFS_PER_CELL;

pub const RK4_STAGES: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageLink {
    pub partner: usize,
    pub send_local: Vec<usize>,
    pub recv_local: Vec<usize>,
}

pub fn stage_links(rank: &RankOwnership) -> Vec<StageLink> {
    let mut links = Vec::new();
    if let Some(partner) = rank.left_rank {
        links.push(StageLink {
            partner,
            send_local: rank.send_left.clone(),
            recv_local: rank.recv_left.clone(),
        });
    }
    if let Some(partner) = rank.right_rank {
        links.push(StageLink {
            partner,
            send_local: rank.send_right.clone(),
            recv_local: rank.recv_right.clone(),
        });
    }
    links
}

pub fn stage_schedule(rank: &RankOwnership) -> [Vec<StageLink>; RK4_STAGES] {
    let links = stage_links(rank);
    std::array::from_fn(|_| links.clone())
}

pub fn exchanges_per_step() -> usize {
    RK4_STAGES
}

/// Копирует состояние ячейки-призрака из ранга-владельца.
pub fn sync_ghosts(states: &mut [Vec<f64>], map: &StripMap) {
    assert_eq!(states.len(), map.ranks.len());
    let mut pending = Vec::new();
    for (rank, ownership) in map.ranks.iter().enumerate() {
        for &local in ownership
            .recv_left
            .iter()
            .chain(ownership.recv_right.iter())
        {
            let src_rank = map.owner_of_local[local];
            assert_ne!(src_rank, rank, "призрак не может совпадать с владельцем");
            let start = local * DOFS_PER_CELL;
            let end = start + DOFS_PER_CELL;
            pending.push((rank, start, states[src_rank][start..end].to_vec()));
        }
    }
    for (rank, start, data) in pending {
        let end = start + DOFS_PER_CELL;
        states[rank][start..end].copy_from_slice(&data);
    }
}
