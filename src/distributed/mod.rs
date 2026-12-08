//! Полосы MPI-процессов, обмен стадий RK4 и сборка по своим ячейкам.
//!
//! Численная часть не вызывает MPI: несколько рангов можно прогнать
//! в одном процессе. Коллективная запись контрольной точки описана
//! теми же смещениями, что `MPI_File_write_at_all`.

pub mod checks;
pub mod exchange;
pub mod faces;
pub mod fault;
pub mod solver;
pub mod strips;
