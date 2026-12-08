use screens_rust::element::mass::{
    apply_inverse_pressure_mass, apply_inverse_velocity_mass, modal_mass,
};
use screens_rust::element::volume::{pressure_volume_term, velocity_volume_terms};
use screens_rust::parallel::cells::{
    acoustic_energy, add_volume_rhs, add_volume_rhs_cell, apply_inverse_mass,
    apply_inverse_mass_cell, cell_acoustic_energy, cell_state, for_each_cell_mut, split_fields,
    with_thread_count, CellBox, CellMaterial, DOFS_PER_CELL, N_MODES,
};

const EPS: f64 = 1e-12;

fn sample_grid() -> (Vec<CellBox>, Vec<CellMaterial>, Vec<f64>) {
    let geometry = vec![
        CellBox::new(0.0, 1.0, 0.0, 1.0),
        CellBox::new(1.0, 2.0, 0.0, 1.0),
        CellBox::new(0.0, 1.0, 1.0, 2.0),
        CellBox::new(1.0, 2.0, 1.0, 2.0),
    ];
    let materials = vec![CellMaterial::new(1.0, 1.0); 4];
    let mut u = vec![0.0; 4 * DOFS_PER_CELL];

    // Ячейка 0: постоянное давление и линейные моды скорости.
    u[0] = 2.0;
    u[N_MODES] = 0.5;
    u[2 * N_MODES + 1] = -1.0;

    // Ячейка 1: другая постоянная.
    u[DOFS_PER_CELL] = -1.0;
    u[DOFS_PER_CELL + N_MODES + 2] = 0.25;

    // Ячейка 2: смесь мод.
    u[2 * DOFS_PER_CELL + 3] = 1.5;
    u[2 * DOFS_PER_CELL + N_MODES] = 0.75;

    // Ячейка 3 остаётся нулевой.
    (geometry, materials, u)
}

#[test]
fn volume_rhs_matches_element_reference() {
    let geom = CellBox::new(0.0, 2.0, 0.0, 3.0);
    let mut cell_u = [0.0; DOFS_PER_CELL];
    cell_u[0] = 4.0;
    cell_u[N_MODES + 1] = 1.0;
    cell_u[2 * N_MODES + 2] = -0.5;

    let mut cell_rhs = [0.0; DOFS_PER_CELL];
    add_volume_rhs_cell(&cell_u, &mut cell_rhs, geom);

    let (p, vx, vy) = split_fields(&cell_u);
    let p9 = std::array::from_fn(|i| p[i]);
    let vx9 = std::array::from_fn(|i| vx[i]);
    let vy9 = std::array::from_fn(|i| vy[i]);
    let bp = pressure_volume_term(&vx9, &vy9, geom.x_min, geom.x_max, geom.y_min, geom.y_max);
    let (bvx, bvy) = velocity_volume_terms(&p9, geom.x_min, geom.x_max, geom.y_min, geom.y_max);

    for m in 0..N_MODES {
        assert!((cell_rhs[m] - bp[m]).abs() < EPS);
        assert!((cell_rhs[N_MODES + m] - bvx[m]).abs() < EPS);
        assert!((cell_rhs[2 * N_MODES + m] - bvy[m]).abs() < EPS);
    }
}

#[test]
fn parallel_volume_assembly_matches_one_thread() {
    let (geometry, _materials, u) = sample_grid();

    let mut rhs_one = vec![0.0; u.len()];
    with_thread_count(1, || {
        add_volume_rhs(&u, &mut rhs_one, &geometry, None);
    });

    let mut rhs_many = vec![0.0; u.len()];
    with_thread_count(4, || {
        add_volume_rhs(&u, &mut rhs_many, &geometry, None);
    });

    for (a, b) in rhs_one.iter().zip(rhs_many.iter()) {
        assert!((a - b).abs() < EPS, "|{a} - {b}| слишком велико");
    }
}

#[test]
fn inactive_cells_are_skipped() {
    let (geometry, materials, u) = sample_grid();
    let active = [true, false, true, false];

    let mut rhs = vec![0.0; u.len()];
    add_volume_rhs(&u, &mut rhs, &geometry, Some(&active));
    apply_inverse_mass(&mut rhs, &geometry, &materials, Some(&active));

    assert!(cell_state(&rhs, 1).iter().all(|&v| v == 0.0));
    assert!(cell_state(&rhs, 3).iter().all(|&v| v == 0.0));
    assert!(cell_state(&rhs, 0).iter().any(|&v| v != 0.0));
}

#[test]
fn inverse_mass_matches_element_helpers() {
    let geom = CellBox::new(0.0, 2.0, 0.0, 3.0);
    let material = CellMaterial::new(2.0, 4.0);
    let mut rhs = [0.0; DOFS_PER_CELL];
    for m in 0..N_MODES {
        rhs[m] = (m + 1) as f64;
        rhs[N_MODES + m] = (m + 2) as f64;
        rhs[2 * N_MODES + m] = (m + 3) as f64;
    }
    let expected = rhs;

    apply_inverse_mass_cell(&mut rhs, geom, material);

    for m in 0..N_MODES {
        let ep = apply_inverse_pressure_mass(
            expected[m],
            m,
            material.bulk_modulus,
            geom.x_min,
            geom.x_max,
            geom.y_min,
            geom.y_max,
        );
        let evx = apply_inverse_velocity_mass(
            expected[N_MODES + m],
            m,
            material.density,
            geom.x_min,
            geom.x_max,
            geom.y_min,
            geom.y_max,
        );
        let evy = apply_inverse_velocity_mass(
            expected[2 * N_MODES + m],
            m,
            material.density,
            geom.x_min,
            geom.x_max,
            geom.y_min,
            geom.y_max,
        );
        assert!((rhs[m] - ep).abs() < EPS);
        assert!((rhs[N_MODES + m] - evx).abs() < EPS);
        assert!((rhs[2 * N_MODES + m] - evy).abs() < EPS);
    }
}

#[test]
fn acoustic_energy_matches_formula_and_is_thread_invariant() {
    let (geometry, materials, u) = sample_grid();

    let mut sequential = 0.0;
    for cell in 0..4 {
        sequential += cell_acoustic_energy(cell_state(&u, cell), geometry[cell], materials[cell]);
    }

    // Прямая формула для ячейки 0.
    let geom0 = geometry[0];
    let mat0 = materials[0];
    let (p, vx, vy) = split_fields(cell_state(&u, 0));
    let mut manual = 0.0;
    for m in 0..N_MODES {
        let mass = modal_mass(m, geom0.x_min, geom0.x_max, geom0.y_min, geom0.y_max);
        manual += mass
            * (p[m] * p[m] / mat0.bulk_modulus + mat0.density * (vx[m] * vx[m] + vy[m] * vy[m]));
    }
    manual *= 0.5;
    assert!((cell_acoustic_energy(cell_state(&u, 0), geom0, mat0) - manual).abs() < EPS);

    let e1 = with_thread_count(1, || acoustic_energy(&u, &geometry, &materials, None));
    let e4 = with_thread_count(4, || acoustic_energy(&u, &geometry, &materials, None));

    assert!((e1 - sequential).abs() < EPS);
    assert!((e4 - sequential).abs() < EPS);
}

#[test]
fn for_each_cell_mut_writes_only_owned_slices() {
    let u = vec![1.0; 3 * DOFS_PER_CELL];
    let mut rhs = vec![0.0; u.len()];

    for_each_cell_mut(&u, &mut rhs, |cell, cell_u, cell_rhs| {
        assert_eq!(cell_u.len(), DOFS_PER_CELL);
        for (i, slot) in cell_rhs.iter_mut().enumerate() {
            *slot = cell as f64 + i as f64 * 0.01;
        }
    });

    assert!((rhs[0] - 0.0).abs() < EPS);
    assert!((rhs[DOFS_PER_CELL] - 1.0).abs() < EPS);
    assert!((rhs[2 * DOFS_PER_CELL] - 2.0).abs() < EPS);
}
