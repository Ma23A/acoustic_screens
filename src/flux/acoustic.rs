pub const OWNER_LEFT: f64 = 1.0;

pub const OWNER_RIGHT: f64 = -1.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericalFlux {
    pub p_star: f64,
    pub u_star: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientedFlux {
    pub p_star: f64,
    pub u_e_star: f64,
    pub p_n_x: f64,
    pub p_n_y: f64,
}

pub fn impedance(density: f64, bulk_modulus: f64) -> f64 {
    assert!(
        density.is_finite() && density > 0.0,
        "плотность должна быть конечной и положительной"
    );
    assert!(
        bulk_modulus.is_finite() && bulk_modulus > 0.0,
        "модуль объёмного сжатия должен быть конечным и положительным"
    );
    (density * bulk_modulus).sqrt()
}

pub fn sound_speed(density: f64, bulk_modulus: f64) -> f64 {
    assert!(
        density.is_finite() && density > 0.0,
        "плотность должна быть конечной и положительной"
    );
    assert!(
        bulk_modulus.is_finite() && bulk_modulus > 0.0,
        "модуль объёмного сжатия должен быть конечным и положительным"
    );
    (bulk_modulus / density).sqrt()
}

pub fn canonical_normal(vertical: bool) -> (f64, f64) {
    if vertical {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    }
}

pub fn normal_speed(vx: f64, vy: f64, n_x: f64, n_y: f64) -> f64 {
    assert!(
        vx.is_finite() && vy.is_finite() && n_x.is_finite() && n_y.is_finite(),
        "компоненты скорости и нормали должны быть конечными"
    );
    vx * n_x + vy * n_y
}

pub fn interior_flux(
    p_left: f64,
    u_left: f64,
    z_left: f64,
    p_right: f64,
    u_right: f64,
    z_right: f64,
) -> NumericalFlux {
    assert!(
        p_left.is_finite() && u_left.is_finite() && p_right.is_finite() && u_right.is_finite(),
        "следы давления и скорости должны быть конечными"
    );
    assert!(
        z_left.is_finite() && z_left > 0.0 && z_right.is_finite() && z_right > 0.0,
        "импедансы должны быть конечными и положительными"
    );

    let denom = z_left + z_right;
    let p_star =
        (z_right * p_left + z_left * p_right + z_left * z_right * (u_left - u_right)) / denom;
    let u_star = (p_left - p_right + z_left * u_left + z_right * u_right) / denom;

    NumericalFlux { p_star, u_star }
}

pub fn interior_flux_from_velocity(
    p_left: f64,
    vx_left: f64,
    vy_left: f64,
    z_left: f64,
    p_right: f64,
    vx_right: f64,
    vy_right: f64,
    z_right: f64,
    vertical: bool,
) -> NumericalFlux {
    let (n_x, n_y) = canonical_normal(vertical);
    let u_left = normal_speed(vx_left, vy_left, n_x, n_y);
    let u_right = normal_speed(vx_right, vy_right, n_x, n_y);
    interior_flux(p_left, u_left, z_left, p_right, u_right, z_right)
}

pub fn oriented_normal_speed(u_star: f64, owner_sign: f64) -> f64 {
    assert!(
        u_star.is_finite(),
        "численная скорость должна быть конечной"
    );
    assert!(
        owner_sign == OWNER_LEFT || owner_sign == OWNER_RIGHT,
        "знак владельца должен быть +1 или -1"
    );
    owner_sign * u_star
}

pub fn oriented_pressure_vector(p_star: f64, n_x: f64, n_y: f64, owner_sign: f64) -> (f64, f64) {
    assert!(
        p_star.is_finite() && n_x.is_finite() && n_y.is_finite(),
        "давление и нормаль должны быть конечными"
    );
    assert!(
        owner_sign == OWNER_LEFT || owner_sign == OWNER_RIGHT,
        "знак владельца должен быть +1 или -1"
    );
    (owner_sign * p_star * n_x, owner_sign * p_star * n_y)
}

pub fn orient_flux(flux: NumericalFlux, vertical: bool, owner_sign: f64) -> OrientedFlux {
    let (n_x, n_y) = canonical_normal(vertical);
    let u_e_star = oriented_normal_speed(flux.u_star, owner_sign);
    let (p_n_x, p_n_y) = oriented_pressure_vector(flux.p_star, n_x, n_y, owner_sign);
    OrientedFlux {
        p_star: flux.p_star,
        u_e_star,
        p_n_x,
        p_n_y,
    }
}

pub fn interior_dissipation_density(
    p_left: f64,
    u_left: f64,
    z_left: f64,
    p_right: f64,
    u_right: f64,
    z_right: f64,
) -> f64 {
    assert!(
        p_left.is_finite() && u_left.is_finite() && p_right.is_finite() && u_right.is_finite(),
        "следы давления и скорости должны быть конечными"
    );
    assert!(
        z_left.is_finite() && z_left > 0.0 && z_right.is_finite() && z_right > 0.0,
        "импедансы должны быть конечными и положительными"
    );

    let dp = p_left - p_right;
    let du = u_left - u_right;
    (dp * dp + z_left * z_right * du * du) / (z_left + z_right)
}
