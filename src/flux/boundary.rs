use crate::flux::acoustic::NumericalFlux;
use crate::mesh::grid::{BC_ABSORBING, BC_COATING, BC_RIGID};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryState {
    pub p_b: f64,
    pub u_b: f64,
    pub q_dot: f64,
}

pub fn outgoing_characteristic(pressure: f64, normal_speed: f64, impedance: f64) -> f64 {
    assert!(
        pressure.is_finite() && normal_speed.is_finite(),
        "следы на границе должны быть конечными"
    );
    assert!(
        impedance.is_finite() && impedance > 0.0,
        "импеданс должен быть конечным и положительным"
    );
    pressure + impedance * normal_speed
}

pub fn rigid_boundary(pressure: f64, normal_speed: f64, impedance: f64) -> BoundaryState {
    let h = outgoing_characteristic(pressure, normal_speed, impedance);
    BoundaryState {
        p_b: h,
        u_b: 0.0,
        q_dot: 0.0,
    }
}

pub fn absorbing_boundary(pressure: f64, normal_speed: f64, impedance: f64) -> BoundaryState {
    let h = outgoing_characteristic(pressure, normal_speed, impedance);
    BoundaryState {
        p_b: h / 2.0,
        u_b: h / (2.0 * impedance),
        q_dot: 0.0,
    }
}

pub fn coating_boundary(
    pressure: f64,
    normal_speed: f64,
    impedance: f64,
    q: f64,
    r_b: f64,
    b_b: f64,
    tau: f64,
) -> BoundaryState {
    assert!(q.is_finite(), "память покрытия должна быть конечной");
    assert!(
        r_b.is_finite()
            && r_b > 0.0
            && b_b.is_finite()
            && b_b > 0.0
            && tau.is_finite()
            && tau > 0.0,
        "коэффициенты покрытия должны быть конечными и положительными"
    );
    let h = outgoing_characteristic(pressure, normal_speed, impedance);
    let u_b = (h - q) / (impedance + r_b);
    let p_b = r_b * u_b + q;
    let q_dot = (b_b * u_b - q) / tau;
    BoundaryState { p_b, u_b, q_dot }
}

pub fn boundary_flux(
    bc: u8,
    pressure: f64,
    normal_speed: f64,
    impedance: f64,
    q: f64,
    coat: [f64; 3],
) -> BoundaryState {
    match bc {
        BC_RIGID => rigid_boundary(pressure, normal_speed, impedance),
        BC_ABSORBING => absorbing_boundary(pressure, normal_speed, impedance),
        BC_COATING => coating_boundary(
            pressure,
            normal_speed,
            impedance,
            q,
            coat[0],
            coat[1],
            coat[2],
        ),
        _ => panic!("код граничного условия должен быть 1, 2 или 3"),
    }
}

pub fn boundary_numerical_flux(state: BoundaryState) -> NumericalFlux {
    NumericalFlux {
        p_star: state.p_b,
        u_star: state.u_b,
    }
}

pub fn boundary_numerical_loss(impedance: f64, u_n: f64, u_b: f64) -> f64 {
    assert!(
        impedance.is_finite() && impedance > 0.0 && u_n.is_finite() && u_b.is_finite(),
        "вклад граничной потери должен быть конечным"
    );
    let du = u_n - u_b;
    impedance * du * du
}

pub fn absorbing_outlet_loss(impedance: f64, u_b: f64) -> f64 {
    assert!(
        impedance.is_finite() && impedance > 0.0 && u_b.is_finite(),
        "вклад выходной потери должен быть конечным"
    );
    impedance * u_b * u_b
}

pub fn coating_physical_loss(r_b: f64, b_b: f64, u_b: f64, q: f64) -> f64 {
    assert!(
        r_b.is_finite()
            && r_b > 0.0
            && b_b.is_finite()
            && b_b > 0.0
            && u_b.is_finite()
            && q.is_finite(),
        "вклад поглощения покрытия должен быть конечным"
    );
    r_b * u_b * u_b + q * q / b_b
}
