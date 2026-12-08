use screens_rust::distributed::strips::{plan_strips, strip_bounds, StripError};
use screens_rust::mesh::grid::{
    uniform_faces, Grid, GridSpec, MaterialRegion, ScreenSpec, BC_RIGID,
};

fn grid(nx: usize, ny: usize, screen: ScreenSpec) -> Grid {
    Grid::build(&GridSpec {
        xfaces: uniform_faces(nx, 0.0, nx as f64),
        yfaces: uniform_faces(ny, 0.0, ny as f64),
        screen,
        materials: vec![MaterialRegion {
            x_min: 0.0,
            x_max: nx as f64,
            y_min: 0.0,
            y_max: ny as f64,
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
fn bounds_cover_the_columns_without_gaps() {
    assert_eq!(strip_bounds(4, 3).unwrap(), vec![(0, 2), (2, 3), (3, 4)]);
    assert_eq!(
        strip_bounds(4, 4).unwrap(),
        vec![(0, 1), (1, 2), (2, 3), (3, 4)]
    );
    assert_eq!(strip_bounds(4, 0), Err(StripError::NoRanks));
    assert!(matches!(
        strip_bounds(4, 5),
        Err(StripError::TooManyRanks { n_ranks: 5, nx: 4 })
    ));
}

#[test]
fn neighboring_strips_exchange_the_cut_column() {
    let grid = grid(4, 2, ScreenSpec::None);
    let map = plan_strips(&grid, 2).unwrap();
    assert_eq!(map.ranks[0].owned_local.len(), 4);
    assert_eq!(map.ranks[1].owned_local.len(), 4);
    assert_eq!(map.ranks[0].send_right, map.ranks[1].recv_left);
    assert_eq!(map.ranks[1].send_left, map.ranks[0].recv_right);
    assert!(map.ranks[0].send_left.is_empty());
    assert!(map.ranks[1].send_right.is_empty());
    assert_eq!(map.ranks[0].send_right.len(), 2);
    assert_eq!(map.ranks[0].right_rank, Some(1));
    assert_eq!(map.ranks[1].left_rank, Some(0));
}

#[test]
fn screen_can_leave_a_rank_without_cells() {
    let grid = grid(
        4,
        1,
        ScreenSpec::Rect {
            i_begin: 2,
            i_end: 4,
            j_begin: 0,
            j_end: 1,
        },
    );
    let map = plan_strips(&grid, 2).unwrap();
    assert_eq!(map.ranks[0].owned_local.len(), 2);
    assert!(map.ranks[1].owned_local.is_empty());
    assert!(map.ranks[1].send_left.is_empty());
    assert!(map.ranks[0].recv_right.is_empty());
}
