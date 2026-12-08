use screens_rust::flux::acoustic::OWNER_LEFT;
use screens_rust::mesh::grid::{
    uniform_faces, Grid, GridSpec, MaterialRegion, ScreenSpec, BC_RIGID, SIDE_PLUS_X,
};
use screens_rust::parallel::cells::{cell_state_mut, DOFS_PER_CELL};
use screens_rust::parallel::faces::{add_face_rhs, interior_owner_sides, side_reference};

fn one_by_two_spec() -> GridSpec {
    GridSpec {
        xfaces: uniform_faces(2, 0.0, 2.0),
        yfaces: uniform_faces(1, 0.0, 1.0),
        screen: ScreenSpec::None,
        materials: vec![MaterialRegion {
            x_min: 0.0,
            x_max: 2.0,
            y_min: 0.0,
            y_max: 1.0,
            density: 1.0,
            bulk_modulus: 1.0,
        }],
        outer_boundary: [BC_RIGID; 4],
        screen_boundary: [BC_RIGID; 4],
        outer_coat: [[0.0; 3]; 4],
        screen_coat: [[0.0; 3]; 4],
        receivers: Vec::new(),
    }
}

#[test]
fn side_reference_matches_description() {
    assert_eq!(side_reference(0, 0.3), (-1.0, 0.3));
    assert_eq!(side_reference(1, -0.2), (1.0, -0.2));
    assert_eq!(side_reference(2, 0.5), (0.5, -1.0));
    assert_eq!(side_reference(3, 0.1), (0.1, 1.0));
    assert_eq!(interior_owner_sides(true), (SIDE_PLUS_X, 0));
}

#[test]
fn constant_pressure_jump_face_lift_matches_description() {
    let grid = Grid::build(&one_by_two_spec());
    assert_eq!(grid.n_active(), 2);
    assert_eq!(grid.interior_faces.len(), 1);

    let mut u = vec![0.0; 2 * DOFS_PER_CELL];
    cell_state_mut(&mut u, 0)[0] = 1.0;
    cell_state_mut(&mut u, 1)[0] = 0.0;

    let mut rhs = vec![0.0; u.len()];
    let losses = add_face_rhs(&grid, &u, &mut rhs, None);

    let face_len = 1.0;
    // p*=u*=1/2; вклад постоянной моды давления: -|F|/2 у L и +|F|/2 у R
    assert!((rhs[0] + face_len / 2.0).abs() < 1e-12);
    assert!((rhs[DOFS_PER_CELL] - face_len / 2.0).abs() < 1e-12);
    assert!(losses.interior > 0.0);
    let _ = OWNER_LEFT;
}
