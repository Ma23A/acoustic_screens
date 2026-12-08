use screens_rust::distributed::fault::{agree_faults, fault_flags, reduce_fault_flag, PhaseFault};

#[test]
fn one_rank_fault_is_shared() {
    let local = vec![
        None,
        Some(PhaseFault {
            rank: 1,
            phase: "checkpoint",
            diagnostic: "усечённый файл".into(),
        }),
        None,
    ];
    let agreed = agree_faults(&local).unwrap();
    assert_eq!(agreed.rank, 1);
    assert_eq!(agreed.phase, "checkpoint");
    assert!(agreed.diagnostic.contains("усеч"));
    assert_eq!(reduce_fault_flag(&fault_flags(&local)), 1);
}

#[test]
fn clean_ranks_continue() {
    let local = vec![None, None];
    assert!(agree_faults(&local).is_none());
    assert_eq!(reduce_fault_flag(&fault_flags(&local)), 0);
}
