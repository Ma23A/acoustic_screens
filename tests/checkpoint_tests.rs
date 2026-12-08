use screens_rust::io::case::Epoch;
use screens_rust::io::checkpoint::{
    coefficient_offset, header_len, merge_rank_writes, rank_writes, Checkpoint, CheckpointCell,
    CheckpointError, VERSION,
};

fn sample() -> Checkpoint {
    Checkpoint {
        version: VERSION,
        id: "cavity".into(),
        epoch: Epoch::One,
        nx: 4,
        ny: 1,
        step_index: 4,
        dt: 0.1,
        t0: 0.0,
        energy0: 1.5,
        budget: [0.1, 0.2, 0.3, 0.4, 0.5],
        cells: vec![
            CheckpointCell {
                canonical: 3,
                modes: std::array::from_fn(|i| i as f64 + 0.25),
            },
            CheckpointCell {
                canonical: 1,
                modes: std::array::from_fn(|i| -(i as f64)),
            },
        ],
    }
}

#[test]
fn canonical_index_outside_grid_is_rejected() {
    let mut invalid = sample();
    invalid.cells[0].canonical = 4;
    assert_eq!(invalid.encode(), Err(CheckpointError::UnknownCell(4)));

    let mut bytes = sample().encode().unwrap();
    let start = header_len(sample().id.len(), 0);
    bytes[start..start + 4].copy_from_slice(&4_u32.to_le_bytes());
    assert_eq!(
        Checkpoint::decode(&bytes),
        Err(CheckpointError::UnknownCell(4))
    );
}

#[test]
fn canonical_numbers_must_increase_and_a_repeat_is_not_the_same_error() {
    let mut bytes = sample().encode().unwrap();
    let start = header_len(sample().id.len(), 0);
    let first = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
    let second = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
    assert!(first < second);
    bytes[start..start + 4].copy_from_slice(&second.to_le_bytes());
    bytes[start + 4..start + 8].copy_from_slice(&first.to_le_bytes());
    assert_eq!(
        Checkpoint::decode(&bytes),
        Err(CheckpointError::Incompatible)
    );

    bytes[start..start + 4].copy_from_slice(&first.to_le_bytes());
    bytes[start + 4..start + 8].copy_from_slice(&first.to_le_bytes());
    assert_eq!(
        Checkpoint::decode(&bytes),
        Err(CheckpointError::Duplicate(first))
    );
}

#[test]
fn encode_roundtrip_sorts_by_canonical_number() {
    let bytes = sample().encode().unwrap();
    let back = Checkpoint::decode(&bytes).unwrap();
    assert_eq!(back.cells[0].canonical, 1);
    assert_eq!(back.cells[1].canonical, 3);
    assert_eq!(back.step_index, 4);
    assert!((back.budget[3] - 0.4).abs() < 1e-15);
    let header = header_len(back.id.len(), back.cells.len());
    let offset = coefficient_offset(header, 1, 1, 2);
    let stored = f64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    assert!((stored - back.cells[1].modes[9 + 2]).abs() < 1e-15);
}

#[test]
fn collective_writes_cover_an_empty_rank() {
    let checkpoint = sample();
    let owners = [0_usize, 2];
    let writes = rank_writes(&checkpoint, &owners, 3).unwrap();
    assert_eq!(writes.len(), 3);
    assert!(writes
        .iter()
        .any(|write| write.rank == 1 && write.records.is_empty()));
    assert!(writes
        .iter()
        .any(|write| write.rank == 0 && !write.header.is_empty()));
    let merged = merge_rank_writes(&writes).unwrap();
    let back = Checkpoint::decode(&merged).unwrap();
    let direct = Checkpoint::decode(&checkpoint.encode().unwrap()).unwrap();
    assert_eq!(back, direct);
}

#[test]
fn missing_rank_is_an_incomplete_collective_call() {
    let checkpoint = sample();
    let mut writes = rank_writes(&checkpoint, &[0, 0], 2).unwrap();
    writes.pop();
    let err = merge_rank_writes(&writes).unwrap_err();
    assert!(matches!(
        err,
        CheckpointError::MissingRank(_) | CheckpointError::Incompatible
    ));
}

#[test]
fn bad_magic_truncation_and_nan_are_rejected() {
    assert_eq!(
        Checkpoint::decode(&[0, 1, 2, 3]).unwrap_err(),
        CheckpointError::BadMagic
    );
    let mut bytes = sample().encode().unwrap();
    bytes.pop();
    assert_eq!(
        Checkpoint::decode(&bytes).unwrap_err(),
        CheckpointError::Truncated
    );
    bytes = sample().encode().unwrap();
    bytes.extend_from_slice(&[1]);
    assert_eq!(
        Checkpoint::decode(&bytes).unwrap_err(),
        CheckpointError::Trailing
    );
    let mut nan = sample();
    nan.cells[0].modes[0] = f64::NAN;
    assert_eq!(nan.encode().unwrap_err(), CheckpointError::NonFinite);
    bytes = sample().encode().unwrap();
    bytes[4] = 9;
    assert!(matches!(
        Checkpoint::decode(&bytes).unwrap_err(),
        CheckpointError::BadVersion(9)
    ));
}
