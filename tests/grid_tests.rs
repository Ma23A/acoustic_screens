use screens_rust::mesh::grid::{
    uniform_faces, Grid, GridSpec, MaterialRegion, ReceiverRect, ScreenSpec, BC_INTERIOR, BC_RIGID,
    SIDE_MINUS_X, SIDE_MINUS_Y, SIDE_PLUS_X, SIDE_PLUS_Y,
};

fn cavity_spec() -> GridSpec {
    GridSpec {
        xfaces: uniform_faces(16, 0.0, 4.0),
        yfaces: uniform_faces(8, 0.0, 2.0),
        screen: ScreenSpec::None,
        materials: vec![MaterialRegion {
            x_min: 0.0,
            x_max: 4.0,
            y_min: 0.0,
            y_max: 2.0,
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

fn screen_pulse_spec() -> GridSpec {
    let mut spec = cavity_spec();
    spec.screen = ScreenSpec::Rect {
        i_begin: 6,
        i_end: 7,
        j_begin: 2,
        j_end: 6,
    };
    spec.receivers = vec![ReceiverRect {
        x_min: 2.5,
        x_max: 3.0,
        y_min: 0.5,
        y_max: 1.5,
    }];
    spec
}

#[test]
fn cavity_grid_counts_and_canonical_ids() {
    let grid = Grid::build(&cavity_spec());
    assert_eq!(grid.nx, 16);
    assert_eq!(grid.ny, 8);
    assert_eq!(grid.n_logical(), 128);
    assert_eq!(grid.n_active(), 128);
    assert_eq!(grid.interior_faces.len(), 120 + 112);
    assert_eq!(grid.boundary_faces.len(), 2 * 16 + 2 * 8);

    let corner = grid.local_of_canonical[Grid::canonical(16, 0, 0)].unwrap();
    assert_eq!(grid.side_bc[corner][SIDE_MINUS_X], BC_RIGID);
    assert_eq!(grid.side_bc[corner][SIDE_MINUS_Y], BC_RIGID);
    assert_eq!(grid.side_bc[corner][SIDE_PLUS_X], BC_INTERIOR);
    assert_eq!(grid.side_bc[corner][SIDE_PLUS_Y], BC_INTERIOR);
}

#[test]
fn narrow_cells_on_a_material_boundary_use_their_own_bounds() {
    let mut spec = cavity_spec();
    let x = 1.0;
    let mid = 1.0 + f64::EPSILON;
    let end = 1.0 + 2.0 * f64::EPSILON;
    spec.xfaces = vec![x, mid, end];
    spec.yfaces = vec![0.0, 2.0];
    spec.materials = vec![
        MaterialRegion {
            x_min: x,
            x_max: mid,
            ..spec.materials[0]
        },
        MaterialRegion {
            x_min: mid,
            x_max: end,
            density: 2.0,
            ..spec.materials[0]
        },
    ];
    spec.receivers = vec![ReceiverRect {
        x_min: x,
        x_max: mid,
        y_min: 0.0,
        y_max: 2.0,
    }];
    let grid = Grid::build(&spec);
    assert_eq!(grid.materials[0].density, 1.0);
    assert_eq!(grid.materials[1].density, 2.0);
    assert_eq!(grid.receivers[0].local_cells, vec![0]);
    assert_eq!(grid.receivers[0].area, 2.0 * f64::EPSILON);
}

#[test]
fn screen_excludes_four_cells_and_builds_faces() {
    let grid = Grid::build(&screen_pulse_spec());
    assert_eq!(grid.n_logical(), 128);
    assert_eq!(grid.n_active(), 124);

    for j in 2..6 {
        let g = Grid::canonical(16, 6, j);
        assert!(!grid.active_logical[g]);
        assert!(grid.local_of_canonical[g].is_none());
    }

    assert!(!grid.interior_faces.is_empty());
    assert!(!grid.boundary_faces.is_empty());
    assert_eq!(grid.receivers.len(), 1);
    assert!(!grid.receivers[0].local_cells.is_empty());

    let left_g = Grid::canonical(16, 5, 3);
    let right_g = Grid::canonical(16, 7, 3);
    let left = grid.local_of_canonical[left_g].unwrap();
    let right = grid.local_of_canonical[right_g].unwrap();
    assert_eq!(grid.side_bc[left][SIDE_PLUS_X], BC_RIGID);
    assert_eq!(grid.side_bc[right][SIDE_MINUS_X], BC_RIGID);
}

#[test]
fn active_mask_matches_active_count() {
    let grid = Grid::build(&screen_pulse_spec());
    let mask = grid.active_mask();
    assert_eq!(mask.len(), grid.n_active());
    assert!(mask.iter().all(|&a| a));
}

#[test]
#[should_panic(expected = "xfaces должен строго возрастать")]
fn non_increasing_xfaces_panics() {
    let mut spec = cavity_spec();
    spec.xfaces[3] = spec.xfaces[2];
    let _ = Grid::build(&spec);
}
