use screens_rust::io::case::CaseInput;
use screens_rust::io::case::Source;
use screens_rust::parallel::cells::{acoustic_energy, with_thread_count};
use screens_rust::solver::{bump1d, pulse_source_value, receiver_mean_pressure, Solver};

#[test]
fn bump_and_pulse_source_formulas() {
    assert!((bump1d(0.0) - 1.0).abs() < 1e-15);
    assert!(bump1d(1.1).abs() < 1e-15);
    let source = Source::Pulse {
        amplitude: 1.0,
        shape: "bump".into(),
        x0: 0.5,
        y0: 1.0,
        width_x: 0.25,
        width_y: 0.25,
        duration: 1.0,
    };
    let f = pulse_source_value(&source, 0.5, 1.0, 0.5);
    assert!((f - 1.0).abs() < 1e-12);
    assert_eq!(pulse_source_value(&source, 0.5, 1.0, 1.5), 0.0);
}

#[test]
fn cavity_short_run_keeps_energy_and_threads_agree() {
    let case = CaseInput::from_path("inputs/r4/cavity_v1.case").expect("case");
    let mut solver = Solver::from_case(&case);
    let e0 = solver.energy0();
    assert!(e0 > 0.0);

    solver.run_steps(8);
    let e1 = solver.acoustic_energy();
    let defect = solver.energy_defect();
    assert!(
        defect < 1e-6,
        "дефект энергии слишком велик: {defect}, e0={e0}, e={e1}"
    );

    let mean = receiver_mean_pressure(&solver.grid, &solver.u, 0);
    assert!(mean.is_finite());

    let u = solver.u.clone();
    let grid = solver.grid.clone();
    let e_threads = with_thread_count(4, || {
        acoustic_energy(&u, &grid.geometry, &grid.materials, None)
    });
    assert!((e_threads - e1).abs() < 1e-12);
}

#[test]
fn screen_pulse_builds_and_advances() {
    let case = CaseInput::from_path("inputs/r4/screen_pulse_v1.case").expect("case");
    let mut solver = Solver::from_case(&case);
    assert_eq!(solver.grid.n_active(), 124);
    solver.run_steps(4);
    assert!(solver.acoustic_energy().is_finite());
    assert!(solver.t > 0.0);
}
