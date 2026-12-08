use screens_rust::time::rk4::{
    accumulate_stage, critical_dt, effective_dt, resolve_subdivision, stage_times, stage_weights,
    step, step_with_stages,
};

fn harmonic_rhs(t: f64, u: &[f64], du: &mut [f64]) {
    let _ = t;
    // a' = -b, b' = a
    du[0] = -u[1];
    du[1] = u[0];
}

fn integrate_harmonic(h: f64) -> (f64, f64) {
    let mut u = [1.0, 0.0];
    let mut t = 0.0;
    let steps = (1.0 / h).round() as usize;
    for _ in 0..steps {
        step(t, h, &mut u, harmonic_rhs);
        t += h;
    }
    (u[0], u[1])
}

fn state_error(a: f64, b: f64) -> f64 {
    let ea = a - 1.0_f64.cos();
    let eb = b - 1.0_f64.sin();
    (ea * ea + eb * eb).sqrt()
}

#[test]
fn stage_weights_match_classic_rk4() {
    let w = stage_weights();
    assert!((w[0] - 1.0 / 6.0).abs() < 1e-15);
    assert!((w[1] - 2.0 / 6.0).abs() < 1e-15);
    assert!((w[2] - 2.0 / 6.0).abs() < 1e-15);
    assert!((w[3] - 1.0 / 6.0).abs() < 1e-15);
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-15);
}

#[test]
fn stage_times_use_half_steps() {
    let times = stage_times(1.0, 0.5);
    assert!((times[0] - 1.0).abs() < 1e-15);
    assert!((times[1] - 1.25).abs() < 1e-15);
    assert!((times[2] - 1.25).abs() < 1e-15);
    assert!((times[3] - 1.5).abs() < 1e-15);
}

#[test]
fn temporal_refinement_harmonic_ode() {
    let (a8, b8) = integrate_harmonic(1.0 / 8.0);
    let (a16, b16) = integrate_harmonic(1.0 / 16.0);

    let e8 = state_error(a8, b8);
    let e16 = state_error(a16, b16);
    let ratio = e8 / e16;

    assert!(
        ratio >= 12.0,
        "ожидалось e(1/8)/e(1/16) ≥ 12, получено {ratio}"
    );
}

#[test]
fn stage_budget_matches_independent_rk4_weights() {
    // a' = -a, a(0) = 1, один шаг h = 1/8.
    // На стадиях «мощности» (a² + t)(1, 2, 3, 4, 5).
    let h = 1.0 / 8.0;
    let mut a = [1.0];
    let mut budget = [0.0; 5];
    let mut independent = [0.0; 5];

    step_with_stages(
        0.0,
        h,
        &mut a,
        |_t, u, du| {
            du[0] = -u[0];
        },
        |stage, t_stage, u_stage| {
            let scale = u_stage[0] * u_stage[0] + t_stage;
            let values = [
                scale * 1.0,
                scale * 2.0,
                scale * 3.0,
                scale * 4.0,
                scale * 5.0,
            ];
            accumulate_stage(&mut budget, stage, h, &values);

            let weight = h * [1.0, 2.0, 2.0, 1.0][stage] / 6.0;
            for (acc, value) in independent.iter_mut().zip(values) {
                *acc += weight * value;
            }
        },
    );

    for (got, expected) in budget.iter().zip(independent.iter()) {
        assert!(
            (got - expected).abs() <= 1e-15,
            "бюджет стадии: |{got} - {expected}| > 1e-15"
        );
    }

    // Независимый пересчёт четырёх состояний стадий.
    let a0 = 1.0;
    let k1 = -a0;
    let a1 = a0 + 0.5 * h * k1;
    let k2 = -a1;
    let a2 = a0 + 0.5 * h * k2;
    let k3 = -a2;
    let a3 = a0 + h * k3;

    let stages = [(0.0, a0), (0.5 * h, a1), (0.5 * h, a2), (h, a3)];
    let mut reference = [0.0; 5];
    for (s, &(t_s, a_s)) in stages.iter().enumerate() {
        let scale = a_s * a_s + t_s;
        let values = [scale, 2.0 * scale, 3.0 * scale, 4.0 * scale, 5.0 * scale];
        accumulate_stage(&mut reference, s, h, &values);
    }

    for (got, expected) in budget.iter().zip(reference.iter()) {
        assert!(
            (got - expected).abs() <= 1e-15,
            "отличие от ручного RK4: |{got} - {expected}| > 1e-15"
        );
    }
}

#[test]
fn critical_dt_and_subdivision_follow_description() {
    // Без покрытия: max_inv_tau_eff = 0.
    let dt_c = critical_dt(1.0, 0.25, 0.5, 0.0);
    let expected = 0.1 / (5.0 * 1.0 * (1.0 / 0.25 + 1.0 / 0.5));
    assert!((dt_c - expected).abs() < 1e-15);

    // dt_base / dt_c = 3.2 → ceil = 4; requested = 3 → берём 4.
    let sub = resolve_subdivision(3.2 * dt_c, dt_c, 3);
    assert_eq!(sub, 4);

    // Если входной subdivision больше минимума — не уменьшаем.
    let sub = resolve_subdivision(3.2 * dt_c, dt_c, 5);
    assert_eq!(sub, 5);

    assert!((effective_dt(1.0 / 256.0, 3) - 1.0 / 768.0).abs() < 1e-15);
}

#[test]
#[should_panic(expected = "шаг времени")]
fn non_positive_dt_panics() {
    let mut u = [1.0];
    step(0.0, 0.0, &mut u, |_t, _u, du| du[0] = 0.0);
}
