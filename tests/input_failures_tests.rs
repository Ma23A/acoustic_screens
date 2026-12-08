use screens_rust::distributed::solver::{DistributedError, DistributedSolver};
use screens_rust::io::case::{CaseError, CaseInput, Source};
use screens_rust::io::checkpoint::{merge_rank_writes, Checkpoint, CheckpointError, RankWrite};
use screens_rust::solver::Solver;
use std::process::{Command, Output};

const CAVITY: &str = include_str!("../inputs/r4/cavity_v1.case");
const SCREEN: &str = include_str!("../inputs/r4/screen_two_material_v1.case");

fn replace_line(text: &str, replacement: &str) -> String {
    let key = replacement.split_whitespace().next().unwrap();
    assert!(text
        .lines()
        .any(|line| line.starts_with(&format!("{key} "))));
    text.lines()
        .map(|line| {
            if line.split_whitespace().next() == Some(key) {
                replacement
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn malformed_case_returns_errors_instead_of_panicking_or_silently_truncating() {
    for replacement in [
        "outer_boundary 257 1 1 1",
        "outer_boundary 3 1 1 1",
        "xfaces 3 0 1 1",
        "xfaces 2 0 NaN",
        "materials 1 0 4 0 2 0 1",
        "materials 2 0 2.1 0 2 1 1 2.1 4 0 2 2 2",
        "materials 2 0 3 0 2 1 1 2 4 0 2 1 1",
        "materials 1 0 2 0 2 1 1",
        "screen rect 0 16 0 8",
        "screen rect 0 17 0 8",
        "screen rect 10 11 2 3",
        "receivers 1 2.6 3 0.5 1.5",
        "source pulse 1 bump 0 0 0 1 1",
        "source pulse 1 bump 0 0 1 1 0",
        "source pulse 1 gaussian 0 0 1 1 1",
        "initial planar_packet 1 0 1 2 -1",
        "time 0.001 1 12 10 9",
        "time 0.001 1 12 10 13",
    ] {
        let err = CaseInput::parse(&replace_line(CAVITY, replacement)).unwrap_err();
        assert!(
            matches!(err, CaseError::Invalid(_) | CaseError::Line { .. }),
            "{replacement}: {err}"
        );
    }
    for key in [
        "xfaces",
        "omega",
        "receivers",
        "materials",
        "units",
        "limits_abs",
        "limits_rel",
    ] {
        let bad = replace_line(CAVITY, &format!("{key} {}", usize::MAX));
        assert!(
            matches!(CaseInput::parse(&bad), Err(CaseError::Line { .. })),
            "{key}"
        );
    }
    assert!(matches!(
        CaseInput::parse(&format!("{CAVITY}\nid duplicate")),
        Err(CaseError::Line { .. })
    ));
}

#[test]
fn excessive_number_of_steps_is_rejected_after_cfl_refinement() {
    let bad = replace_line(CAVITY, &format!("time 0.01 1 {} 0 0", usize::MAX / 2));
    let case = CaseInput::parse(&bad).unwrap();
    assert!(matches!(
        Solver::try_from_case(&case),
        Err(CaseError::Invalid(_))
    ));
    assert!(matches!(
        DistributedSolver::from_case(&case, 2),
        Err(DistributedError::Case(CaseError::Invalid(_)))
    ));
}

#[test]
fn restored_checkpoint_rejects_changes_to_case_even_when_labels_and_grid_size_match() {
    let case = CaseInput::parse(SCREEN).unwrap();
    let mut solver = DistributedSolver::from_case(&case, 2).unwrap();
    solver.run_steps(1);
    let bytes = solver.checkpoint_bytes().unwrap();
    assert_eq!(Checkpoint::decode(&bytes).unwrap().step_index, 1);
    let changed = [
        {
            let mut c = case.clone();
            c.materials[1].density = 3.0;
            c
        },
        {
            let mut c = case.clone();
            c.xfaces[1] += 0.001;
            c
        },
        {
            let mut c = case.clone();
            c.time.observe_begin_layer = 1;
            c
        },
        {
            let mut c = case.clone();
            c.receivers.reverse();
            c
        },
        {
            let mut c = case.clone();
            c.source = Source::None;
            c
        },
    ];
    for changed in changed {
        assert!(matches!(
            DistributedSolver::from_checkpoint(&changed, &bytes, 3),
            Err(DistributedError::Checkpoint(CheckpointError::Incompatible))
        ));
    }
    let restored = DistributedSolver::from_checkpoint(&case, &bytes, 3).unwrap();
    assert_eq!(restored.gather_state(), solver.gather_state());

    // Обрезка ровно по концу таблицы полей даёт внешне целый файл без
    // отпечатка расчёта. Его нельзя принять даже для исходного входа.
    let unsigned = solver.checkpoint().unwrap().encode().unwrap();
    assert_eq!(unsigned, bytes[..bytes.len() - 12]);
    for target in [&case, &{
        let mut c = case.clone();
        c.materials[1].density = 3.0;
        c
    }] {
        assert!(matches!(
            DistributedSolver::from_checkpoint(target, &unsigned, 3),
            Err(DistributedError::Checkpoint(CheckpointError::Truncated))
        ));
    }
}

#[test]
fn checkpoint_rejects_self_inconsistent_sizes_and_numeric_payload() {
    let case = CaseInput::parse(CAVITY).unwrap();
    let solver = DistributedSolver::from_case(&case, 1).unwrap();
    let mut bytes = solver.checkpoint_bytes().unwrap();
    bytes[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        Checkpoint::decode(&bytes),
        Err(CheckpointError::Truncated | CheckpointError::Incompatible)
    ));

    let mut bytes = solver.checkpoint_bytes().unwrap();
    bytes.truncate(bytes.len() - 3);
    assert_eq!(Checkpoint::decode(&bytes), Err(CheckpointError::Truncated));

    let mut bytes = solver.checkpoint().unwrap().encode().unwrap();
    let n = bytes.len();
    bytes[n - 8..].copy_from_slice(&f64::INFINITY.to_le_bytes());
    assert_eq!(Checkpoint::decode(&bytes), Err(CheckpointError::NonFinite));

    let mut checkpoint = solver.checkpoint().unwrap();
    checkpoint.version = 42;
    assert_eq!(checkpoint.encode(), Err(CheckpointError::BadVersion(42)));

    let broken = RankWrite {
        rank: 0,
        n_ranks: 1,
        header: vec![1],
        records: vec![],
    };
    assert_eq!(
        merge_rank_writes(&[broken]),
        Err(CheckpointError::Truncated)
    );
}

fn cli(case: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_screens_rust"))
        .env("RAYON_NUM_THREADS", "1")
        .arg(case)
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn cli_fails_cleanly_on_bad_options_and_unsupported_cases() {
    let cavity = "inputs/r4/cavity_v1.case";
    for (case, args, expected) in [
        (cavity, &["--ranks", "0"][..], "число полос"),
        (cavity, &["--ranks", "17"][..], "рангов"),
        (cavity, &["--checkpoint-step", "1"][..], "--checkpoint"),
        (
            cavity,
            &["--checkpoint", "unused.bin"][..],
            "--checkpoint-step",
        ),
        ("inputs/r4/screen_coated_v1.case", &[][..], "этап 3"),
        ("inputs/r4/coating_planar_v1.case", &[][..], "этап 3"),
        (
            "inputs/r4/does_not_exist.case",
            &[][..],
            "не удалось прочитать",
        ),
    ] {
        let output = cli(case, args);
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && error.contains(expected) && !error.contains("panicked"),
            "{case} {args:?}: {error}"
        );
    }
}

#[test]
fn cli_checkpoint_file_resumes_at_the_correct_absolute_step() {
    let path = std::env::temp_dir().join(format!("screens-rust-test-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0.join("state.bin"));
            let _ = std::fs::remove_dir(&self.0);
        }
    }
    let scratch = Scratch(path);
    let path = scratch.0.join("state.bin");
    let file = path.to_str().unwrap();
    let case = "inputs/r4/screen_two_material_v1.case";
    let saved = cli(
        case,
        &[
            "--ranks",
            "2",
            "--checkpoint",
            file,
            "--checkpoint-step",
            "3",
            "--steps",
            "7",
        ],
    );
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    assert!(String::from_utf8_lossy(&saved.stdout).contains("steps=7"));
    assert_eq!(Checkpoint::read_path(&path).unwrap().step_index, 3);
    let outside = cli(
        case,
        &[
            "--checkpoint",
            file,
            "--checkpoint-step",
            "3",
            "--steps",
            "1",
        ],
    );
    let outside_error = String::from_utf8_lossy(&outside.stderr);
    assert!(
        !outside.status.success()
            && outside_error.contains("не попадает")
            && !outside_error.contains("panicked"),
        "{outside_error}"
    );
    let resumed = cli(case, &["--ranks", "3", "--restart", file, "--steps", "4"]);
    let continuous = cli(case, &["--steps", "7"]);
    for output in [&resumed, &continuous] {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert_eq!(resumed.stdout, continuous.stdout);
    assert!(String::from_utf8_lossy(&resumed.stdout).contains("steps=7"));

    let data = std::fs::read(&path).unwrap();
    std::fs::write(&path, &data[..data.len() / 2]).unwrap();
    let broken = cli(case, &["--ranks", "3", "--restart", file]);
    let message = String::from_utf8_lossy(&broken.stderr);
    assert!(
        !broken.status.success() && message.contains("оборван") && !message.contains("panicked"),
        "{message}"
    );
}

#[test]
fn non_finite_diagnostics_cannot_look_like_agreement() {
    use screens_rust::distributed::checks::{compare_fields, max_budget_diff, max_history_diff};
    use screens_rust::solver::IntegratedBudget;

    let case = CaseInput::parse(CAVITY).unwrap();
    let solver = Solver::from_case(&case);
    let mut broken = solver.u.clone();
    broken[0] = f64::NAN;
    let diff = compare_fields(&solver.grid, &solver.u, &broken);
    assert_eq!((diff.l2, diff.max_abs), (f64::INFINITY, f64::INFINITY));
    assert_eq!(
        max_history_diff(&[vec![1.0, f64::NAN]], &[vec![1.0, f64::NAN]]),
        f64::INFINITY
    );
    let damaged = IntegratedBudget::from_array([0.0, f64::INFINITY, 0.0, 0.0, 0.0]);
    assert_eq!(max_budget_diff(&damaged, &damaged), f64::INFINITY);
}
