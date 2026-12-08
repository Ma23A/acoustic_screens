use screens_rust::io::case::CaseInput;
use screens_rust::mesh::attributes::{records_from_grid, AttrError, CanonicalMesh};
use screens_rust::mesh::grid::Grid;
use screens_rust::parallel::cells::DOFS_PER_CELL;

#[test]
fn permuted_records_keep_canonical_fields() {
    let case = CaseInput::from_path("inputs/r4/screen_pulse_v1.case").unwrap();
    let grid = Grid::build(&case.to_grid_spec());
    let u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    let mut records = records_from_grid(&grid, &u);
    for record in &mut records {
        record.modes[0] = record.canonical as f64;
        record.modes[9] = record.density;
        record.modes[18] = record.bulk_modulus;
    }
    let mut mixed = records.clone();
    mixed.reverse();
    let mesh = CanonicalMesh::from_unordered(mixed).unwrap();
    mesh.matches_active_set(&grid.canonical_of_local).unwrap();
    assert!(mesh.cells.len() < grid.n_logical());
    for cell in &mesh.cells {
        assert_eq!(cell.modes[0], cell.canonical as f64);
        assert!((cell.modes[9] - cell.density).abs() < 1e-15);
        assert!((cell.modes[18] - cell.bulk_modulus).abs() < 1e-15);
        assert!(cell.side_bc.iter().all(|code| *code <= 3));
    }
}

#[test]
fn interior_side_without_neighbor_is_rejected() {
    let case = CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap();
    let grid = Grid::build(&case.to_grid_spec());
    let u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    let mut records = records_from_grid(&grid, &u);
    let broken = records
        .iter_mut()
        .find(|record| record.side_bc[1] == 0)
        .unwrap();
    broken.side_bc[1] = 1;
    let err = CanonicalMesh::from_unordered(records).unwrap_err();
    assert!(matches!(err, AttrError::Side { .. }), "{err:?}");
}

#[test]
fn duplicate_canonical_is_rejected() {
    let case = CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap();
    let grid = Grid::build(&case.to_grid_spec());
    let u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    let mut records = records_from_grid(&grid, &u);
    records.push(records[0].clone());
    let err = CanonicalMesh::from_unordered(records).unwrap_err();
    assert!(matches!(err, AttrError::Duplicate(_)), "{err:?}");
}

#[test]
fn non_finite_mode_is_rejected() {
    let case = CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap();
    let grid = Grid::build(&case.to_grid_spec());
    let u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    let mut records = records_from_grid(&grid, &u);
    records[0].modes[4] = f64::NAN;
    let err = CanonicalMesh::from_unordered(records).unwrap_err();
    assert_eq!(err, AttrError::NonFinite);
}
