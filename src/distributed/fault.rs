//! Согласование отказа до следующей численной коллективной операции.
//!
//! Локальная ошибка одного владельца становится общей: все ранги получают
//! одну и ту же фазу и диагностику и не продолжают обмен.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseFault {
    pub rank: usize,
    pub phase: &'static str,
    pub diagnostic: String,
}

impl std::fmt::Display for PhaseFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "согласованный отказ, фаза «{}», ранг {}: {}",
            self.phase, self.rank, self.diagnostic
        )
    }
}

/// Возвращает отказ ранга с наименьшим номером, если он есть хотя бы у одного.
pub fn agree_faults(local: &[Option<PhaseFault>]) -> Option<PhaseFault> {
    local.iter().flatten().cloned().next()
}

pub fn fault_flags(local: &[Option<PhaseFault>]) -> Vec<u8> {
    local.iter().map(|item| u8::from(item.is_some())).collect()
}

/// Максимум флагов — результат коллективной редукции «есть ли отказ».
pub fn reduce_fault_flag(flags: &[u8]) -> u8 {
    flags.iter().copied().max().unwrap_or(0)
}
