use clap::Parser;
use screens_rust::distributed::solver::DistributedSolver;
use screens_rust::io::case::CaseInput;
use screens_rust::solver::Solver;

#[derive(Parser, Debug)]
#[command(name = "screens_rust")]
struct Args {
    /// Путь к файлу .case
    case: String,
    /// Сколько шагов выполнить; 0 = все шаги из case
    #[arg(long, default_value_t = 0)]
    steps: usize,
    /// Число полос в одном процессе. Число потоков Rayon задаёт RAYON_NUM_THREADS.
    #[arg(long, default_value_t = 1, value_parser = positive_usize)]
    ranks: usize,
    /// Куда записать контрольную точку
    #[arg(long, requires = "checkpoint_step")]
    checkpoint: Option<String>,
    /// Номер шага, после которого пишется контрольная точка
    #[arg(long, requires = "checkpoint")]
    checkpoint_step: Option<usize>,
    /// Продолжить расчёт из контрольной точки
    #[arg(long)]
    restart: Option<String>,
}

fn positive_usize(raw: &str) -> Result<usize, &'static str> {
    raw.parse::<usize>()
        .ok()
        .filter(|&value| value > 0)
        .ok_or("число полос должно быть положительным")
}

fn main() {
    let args = Args::parse();
    let case = CaseInput::from_path(&args.case).unwrap_or_else(|err| {
        eprintln!("не удалось прочитать {}: {err}", args.case);
        std::process::exit(1);
    });
    if args.restart.is_some() || args.ranks > 1 || args.checkpoint.is_some() {
        run_distributed(&args, &case);
    } else {
        let mut solver = Solver::try_from_case(&case).unwrap_or_else(|err| {
            eprintln!("{err}");
            std::process::exit(1);
        });
        if args.steps == 0 {
            solver.run();
        } else {
            solver.run_steps(args.steps);
        }
        print_summary(
            &case.id,
            solver.t,
            solver.acoustic_energy(),
            solver.energy_defect(),
            solver.step_index,
            receiver_last(&solver.receiver_history),
        );
    }
}

fn run_distributed(args: &Args, case: &CaseInput) {
    let mut solver = if let Some(path) = &args.restart {
        let bytes = std::fs::read(path).unwrap_or_else(|err| {
            eprintln!("не удалось прочитать контрольную точку {path}: {err}");
            std::process::exit(1);
        });
        DistributedSolver::from_checkpoint(case, &bytes, args.ranks).unwrap_or_else(|err| {
            eprintln!("контрольная точка не подошла к расчёту: {err}");
            std::process::exit(1);
        })
    } else {
        DistributedSolver::from_case(case, args.ranks).unwrap_or_else(|err| {
            eprintln!("не удалось разбить сетку: {err}");
            std::process::exit(1);
        })
    };

    if let Some(path) = &args.checkpoint {
        let step = args.checkpoint_step.unwrap_or_else(|| {
            eprintln!("для --checkpoint нужен --checkpoint-step внутри расчёта");
            std::process::exit(1);
        });
        if step == 0 || step >= solver.n_steps {
            eprintln!("шаг контрольной точки должен быть строго между началом и концом расчёта");
            std::process::exit(1);
        }
        let target = planned_step(solver.step_index, solver.n_steps, args.steps);
        if step <= solver.step_index || step > target {
            eprintln!(
                "контрольная точка на шаге {step} не попадает в запрошенные шаги {}..{target}",
                solver.step_index
            );
            std::process::exit(1);
        }
        advance_to(&mut solver, step);
        if let Err(err) = solver.write_checkpoint(path) {
            eprintln!("не удалось записать контрольную точку: {err}");
            std::process::exit(1);
        }
        advance_to(&mut solver, target);
    } else {
        let target = planned_step(solver.step_index, solver.n_steps, args.steps);
        advance_to(&mut solver, target);
    }
    print_summary(
        &case.id,
        solver.t,
        solver.acoustic_energy(),
        solver.energy_defect(),
        solver.step_index,
        receiver_last(&solver.receiver_history),
    );
}

fn advance_to(solver: &mut DistributedSolver, step: usize) {
    let steps = step.saturating_sub(solver.step_index);
    if let Err(fault) = solver.try_run_steps(steps) {
        eprintln!("{fault}");
        std::process::exit(1);
    }
}

fn planned_step(current: usize, n_steps: usize, requested: usize) -> usize {
    let room = n_steps.saturating_sub(current);
    let budget = if requested == 0 {
        room
    } else {
        requested.min(room)
    };
    current + budget
}

fn receiver_last(history: &[Vec<f64>]) -> Option<f64> {
    history.first().and_then(|series| series.last().copied())
}

fn print_summary(id: &str, t: f64, energy: f64, defect: f64, steps: usize, receiver: Option<f64>) {
    let values = [t, energy, defect, receiver.unwrap_or(0.0)];
    if !values.iter().all(|value| value.is_finite()) {
        eprintln!(
            "результат шага {steps} содержит нечисловое значение: \
             t={t}, энергия={energy}, дефект={defect}"
        );
        std::process::exit(1);
    }
    println!("id={id} t={t:.6} energy={energy:.10} defect={defect:.3e} steps={steps}");
    if let Some(last) = receiver {
        println!("receiver0_mean_p={last:.10}");
    }
}
