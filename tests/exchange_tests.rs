use screens_rust::distributed::exchange::{exchanges_per_step, stage_schedule, sync_ghosts};
use screens_rust::distributed::strips::plan_strips;
use screens_rust::mesh::grid::{
    uniform_faces, Grid, GridSpec, MaterialRegion, ScreenSpec, BC_RIGID,
};
use screens_rust::parallel::cells::{cell_state, cell_state_mut, DOFS_PER_CELL};

fn grid() -> Grid {
    Grid::build(&GridSpec {
        xfaces: uniform_faces(4, 0.0, 4.0),
        yfaces: uniform_faces(1, 0.0, 1.0),
        screen: ScreenSpec::None,
        materials: vec![MaterialRegion {
            x_min: 0.0,
            x_max: 4.0,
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
    })
}

#[test]
fn every_rk4_stage_has_the_same_partners() {
    let grid = grid();
    let map = plan_strips(&grid, 2).unwrap();
    let schedule = stage_schedule(&map.ranks[0]);
    assert_eq!(schedule.len(), exchanges_per_step());
    assert!(schedule.iter().all(|links| links == &schedule[0]));
    assert_eq!(schedule[0].len(), 1);
    assert_eq!(schedule[0][0].partner, 1);
    assert_eq!(schedule[0][0].send_local, map.ranks[0].send_right);
}

#[test]
fn sync_copies_owned_trace_into_the_neighbor() {
    let grid = grid();
    let map = plan_strips(&grid, 2).unwrap();
    let n = grid.n_active() * DOFS_PER_CELL;
    let mut states = vec![vec![0.0; n], vec![0.0; n]];
    let border = map.ranks[0].send_right[0];
    cell_state_mut(&mut states[0], border)[0] = 3.5;
    let ghost = map.ranks[1].recv_left[0];
    assert_eq!(border, ghost);
    sync_ghosts(&mut states, &map);
    assert!((cell_state(&states[1], ghost)[0] - 3.5).abs() < 1e-15);
    assert_eq!(cell_state(&states[0], border)[0], 3.5);
}
