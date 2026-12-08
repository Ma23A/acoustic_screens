//! Классический метод Рунге — Кутты 4-го порядка.
//!
//! Состояние `U` — плоский массив; `rhs(t, u, du)` пишет `F(t, U)`.
//! Те же веса `(1, 2, 2, 1)/6` идут и в шаг, и в накопление энергий/приёмников.

/// Числители весов стадий до деления на 6: `(1, 2, 2, 1)`.
pub const STAGE_WEIGHT_NUMERATORS: [f64; 4] = [1.0, 2.0, 2.0, 1.0];

/// Доли шага для времён стадий: `0`, `1/2`, `1/2`, `1`.
pub const STAGE_TIME_FRACTIONS: [f64; 4] = [0.0, 0.5, 0.5, 1.0];

/// Нормированные веса стадий: `(1, 2, 2, 1) / 6`.
pub fn stage_weights() -> [f64; 4] {
    [1.0 / 6.0, 2.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0]
}

/// Абсолютные времена четырёх стадий шага `[t, t+Δt]`.
pub fn stage_times(t: f64, dt: f64) -> [f64; 4] {
    assert!(t.is_finite(), "время слоя должно быть конечным");
    assert!(
        dt.is_finite() && dt > 0.0,
        "шаг времени должен быть конечным и положительным"
    );

    [t, t + 0.5 * dt, t + 0.5 * dt, t + dt]
}

/// Добавляет вклад стадии в интеграл: `Δt * w_s * values`.
pub fn accumulate_stage(budget: &mut [f64], stage: usize, dt: f64, values: &[f64]) {
    assert!(stage < 4, "номер стадии должен быть от 0 до 3");
    assert!(
        dt.is_finite() && dt > 0.0,
        "шаг времени должен быть конечным и положительным"
    );
    assert_eq!(
        budget.len(),
        values.len(),
        "размер бюджета и значений стадии должен совпадать"
    );

    let weight = dt * STAGE_WEIGHT_NUMERATORS[stage] / 6.0;
    for (acc, &value) in budget.iter_mut().zip(values.iter()) {
        assert!(value.is_finite(), "значения стадии должны быть конечными");
        *acc += weight * value;
    }
}

/// Оценка устойчивого шага `Δt_c` из задания (без покрытия `max_inv_tau_eff = 0`).
pub fn critical_dt(max_c: f64, min_hx: f64, min_hy: f64, max_inv_tau_eff: f64) -> f64 {
    assert!(
        max_c.is_finite() && max_c > 0.0,
        "максимальная скорость должна быть конечной и положительной"
    );
    assert!(
        min_hx.is_finite() && min_hx > 0.0,
        "минимальный h_x должен быть конечным и положительным"
    );
    assert!(
        min_hy.is_finite() && min_hy > 0.0,
        "минимальный h_y должен быть конечным и положительным"
    );
    assert!(
        max_inv_tau_eff.is_finite() && max_inv_tau_eff >= 0.0,
        "max(1/τ_eff) должен быть конечным и неотрицательным"
    );

    let acoustic = 5.0 * max_c * (1.0 / min_hx + 1.0 / min_hy);
    let denom = acoustic + max_inv_tau_eff;
    assert!(
        denom > 0.0,
        "знаменатель оценки шага должен быть положительным"
    );

    0.1 / denom
}

/// Число частей базового шага: не меньше устойчивости и не меньше `requested`.
pub fn resolve_subdivision(dt_base: f64, dt_c: f64, requested: usize) -> usize {
    assert!(
        dt_base.is_finite() && dt_base > 0.0,
        "базовый шаг времени должен быть конечным и положительным"
    );
    assert!(
        dt_c.is_finite() && dt_c > 0.0,
        "критический шаг времени должен быть конечным и положительным"
    );

    let from_stability = ((dt_base / dt_c).ceil() as usize).max(1);
    from_stability.max(requested.max(1))
}

/// Фактический шаг: `Δt_base / subdivision`.
pub fn effective_dt(dt_base: f64, subdivision: usize) -> f64 {
    assert!(
        dt_base.is_finite() && dt_base > 0.0,
        "базовый шаг времени должен быть конечным и положительным"
    );
    assert!(subdivision >= 1, "subdivision должен быть не меньше 1");

    dt_base / subdivision as f64
}

fn validate_step(t: f64, dt: f64, u: &[f64]) {
    assert!(t.is_finite(), "время слоя должно быть конечным");
    assert!(
        dt.is_finite() && dt > 0.0,
        "шаг времени должен быть конечным и положительным"
    );
    assert!(!u.is_empty(), "состояние не должно быть пустым");
    assert!(
        u.iter().all(|v| v.is_finite()),
        "компоненты состояния должны быть конечными"
    );
}

fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += a * xi;
    }
}

fn scaled_add(out: &mut [f64], u: &[f64], a: f64, k: &[f64]) {
    debug_assert_eq!(out.len(), u.len());
    debug_assert_eq!(out.len(), k.len());
    for ((o, &ui), &ki) in out.iter_mut().zip(u.iter()).zip(k.iter()) {
        *o = ui + a * ki;
    }
}

/// Один шаг RK4 без наблюдателя.
pub fn step<F>(t: f64, dt: f64, u: &mut [f64], rhs: F)
where
    F: FnMut(f64, &[f64], &mut [f64]),
{
    step_with_stages(t, dt, u, rhs, |_stage, _t_stage, _u_stage| {});
}

/// Один шаг RK4; `observe(s, t_s, u_s)` вызывается в состоянии стадии `k_{s+1}`.
pub fn step_with_stages<F, O>(t: f64, dt: f64, u: &mut [f64], mut rhs: F, mut observe: O)
where
    F: FnMut(f64, &[f64], &mut [f64]),
    O: FnMut(usize, f64, &[f64]),
{
    validate_step(t, dt, u);

    let n = u.len();
    let mut k1 = vec![0.0; n];
    let mut k2 = vec![0.0; n];
    let mut k3 = vec![0.0; n];
    let mut k4 = vec![0.0; n];
    let mut stage = vec![0.0; n];

    let times = stage_times(t, dt);

    // Стадия 1: k₁ = F(t, U)
    observe(0, times[0], u);
    rhs(times[0], u, &mut k1);

    // Стадия 2: k₂ = F(t + Δt/2, U + Δt k₁/2)
    scaled_add(&mut stage, u, 0.5 * dt, &k1);
    observe(1, times[1], &stage);
    rhs(times[1], &stage, &mut k2);

    // Стадия 3: k₃ = F(t + Δt/2, U + Δt k₂/2)
    scaled_add(&mut stage, u, 0.5 * dt, &k2);
    observe(2, times[2], &stage);
    rhs(times[2], &stage, &mut k3);

    // Стадия 4: k₄ = F(t + Δt, U + Δt k₃)
    scaled_add(&mut stage, u, dt, &k3);
    observe(3, times[3], &stage);
    rhs(times[3], &stage, &mut k4);

    let w = dt / 6.0;
    axpy(u, w, &k1);
    axpy(u, 2.0 * w, &k2);
    axpy(u, 2.0 * w, &k3);
    axpy(u, w, &k4);
}
