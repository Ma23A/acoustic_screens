use screens_rust::distributed::checks::{compare_fields, max_budget_diff, max_history_diff};
use screens_rust::distributed::exchange::exchanges_per_step;
use screens_rust::distributed::solver::DistributedSolver;
use screens_rust::io::case::{CaseInput, InitialCondition};
use screens_rust::solver::Solver;

fn cavity() -> CaseInput {
    CaseInput::from_path("inputs/r4/cavity_v1.case").unwrap()
}

#[test]
fn one_step_exchanges_once_per_rk4_stage() {
    let case = cavity();
    let mut solver = DistributedSolver::from_case(&case, 2).unwrap();
    assert_eq!(solver.exchanges, 0);
    solver.step_once();
    assert_eq!(solver.exchanges, exchanges_per_step());
}

#[test]
fn strips_match_the_serial_cavity() {
    let case = cavity();
    let mut serial = Solver::from_case(&case);
    serial.run_steps(4);
    for ranks in [1, 2, 3] {
        let mut parallel = DistributedSolver::from_case(&case, ranks).unwrap();
        parallel.run_steps(4);
        let diff = compare_fields(&serial.grid, &serial.u, &parallel.gather_state());
        assert!(
            diff.max_abs < 1e-12,
            "ranks={ranks} max={} l2={}",
            diff.max_abs,
            diff.l2
        );
        assert!(max_budget_diff(&serial.budget, &parallel.budget) < 1e-9);
        assert!(max_history_diff(&serial.receiver_history, &parallel.receiver_history) < 1e-12);
    }
}

#[test]
fn screen_pulse_matches_across_strips() {
    let case = CaseInput::from_path("inputs/r4/screen_pulse_v1.case").unwrap();
    let mut serial = Solver::from_case(&case);
    serial.run_steps(3);
    let mut parallel = DistributedSolver::from_case(&case, 2).unwrap();
    parallel.run_steps(3);
    let diff = compare_fields(&serial.grid, &serial.u, &parallel.gather_state());
    assert!(diff.max_abs < 1e-12, "{}", diff.max_abs);
}

#[test]
fn restart_from_two_ranks_to_three_matches_the_continuous_run() {
    let case = cavity();
    let mut serial = Solver::from_case(&case);
    serial.run_steps(6);

    let mut two = DistributedSolver::from_case(&case, 2).unwrap();
    two.run_steps(2);
    let bytes = two.checkpoint_bytes().unwrap();
    let mut three = DistributedSolver::from_checkpoint(&case, &bytes, 3).unwrap();
    assert_eq!(three.step_index, 2);
    three.run_steps(4);

    let diff = compare_fields(&serial.grid, &serial.u, &three.gather_state());
    assert!(diff.max_abs < 1e-12, "{}", diff.max_abs);
    assert!(diff.l2 < 1e-11, "{}", diff.l2);
    assert!(max_budget_diff(&serial.budget, &three.budget) < 1e-9);
    let serial_tail: Vec<Vec<f64>> = serial
        .receiver_history
        .iter()
        .map(|series| series[2..].to_vec())
        .collect();
    assert!(max_history_diff(&serial_tail, &three.receiver_history) < 1e-12);
}

#[test]
fn empty_strip_still_matches_the_serial_step() {
    let mut case = cavity();
    case.screen = screens_rust::mesh::grid::ScreenSpec::Rect {
        i_begin: 8,
        i_end: 16,
        j_begin: 0,
        j_end: case.yfaces.len() - 1,
    };
    case.initial = InitialCondition::Zero;
    case.receivers.clear();
    let mut serial = Solver::from_case(&case);
    serial.run_steps(2);
    let mut parallel = DistributedSolver::from_case(&case, 2).unwrap();
    assert!(parallel.map.ranks[1].owned_local.is_empty());
    parallel.run_steps(2);
    let diff = compare_fields(&serial.grid, &serial.u, &parallel.gather_state());
    assert!(diff.max_abs < 1e-12, "{}", diff.max_abs);
}

#[test]
fn too_many_ranks_fail_before_the_step() {
    let case = cavity();
    let err = DistributedSolver::from_case(&case, case.xfaces.len()).unwrap_err();
    let text = err.to_string();
    assert!(text.contains("рангов"), "{text}");
}
