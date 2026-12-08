//! Базис Q2 на эталонном квадрате.
//!
//! Мода `m = 0..8` раскладывается как `m = 3*i + j`, где `i` — степень по ξ,
//! `j` — по η. Базисные функции — произведения полиномов Лежандра:
//! `φ_m(ξ, η) = P_i(ξ) * P_j(η)`.

/// Полином Лежандра степени `n` (у нас нужны только 0, 1 и 2).
pub fn legendre(n: usize, x: f64) -> f64 {
    match n {
        0 => 1.0,
        1 => x,
        2 => (3.0 * x * x - 1.0) / 2.0,
        _ => panic!("неверная степень полинома Лежандра"),
    }
}

/// Производная полинома Лежандра по его аргументу.
pub fn legendre_derivative(n: usize, x: f64) -> f64 {
    match n {
        0 => 0.0,
        1 => 1.0,
        2 => 3.0 * x,
        _ => panic!("неверная степень полинома Лежандра"),
    }
}

/// Значение базисной функции `φ_m` в эталонных координатах `(ξ, η)`.
pub fn basis(m: usize, xi: f64, eta: f64) -> f64 {
    assert!(m < 9);

    let i = m / 3;
    let j = m % 3;

    legendre(i, xi) * legendre(j, eta)
}

/// Производная `∂φ_m / ∂ξ` на эталонном элементе.
pub fn basis_derivative_xi(m: usize, xi: f64, eta: f64) -> f64 {
    assert!(m < 9);

    let i = m / 3;
    let j = m % 3;

    legendre_derivative(i, xi) * legendre(j, eta)
}

/// Производная `∂φ_m / ∂η` на эталонном элементе.
pub fn basis_derivative_eta(m: usize, xi: f64, eta: f64) -> f64 {
    assert!(m < 9);

    let i = m / 3;
    let j = m % 3;

    legendre(i, xi) * legendre_derivative(j, eta)
}
