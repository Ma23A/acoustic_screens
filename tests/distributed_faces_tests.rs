use screens_rust::distributed::faces::add_owned_face_rhs;
use screens_rust::distributed::strips::plan_strips;
use screens_rust::mesh::grid::{
    uniform_faces, Grid, GridSpec, MaterialRegion, ScreenSpec, BC_RIGID,
};
use screens_rust::parallel::cells::{cell_state_mut, DOFS_PER_CELL};
use screens_rust::parallel::faces::{add_face_rhs, FaceLossRates};

fn two_cells() -> Grid {
    Grid::build(&GridSpec {
        xfaces: uniform_faces(2, 0.0, 2.0),
        yfaces: uniform_faces(1, 0.0, 1.0),
        screen: ScreenSpec::None,
        materials: vec![
            MaterialRegion {
                x_min: 0.0,
                x_max: 1.0,
                y_min: 0.0,
                y_max: 1.0,
                density: 1.0,
                bulk_modulus: 1.0,
            },
            MaterialRegion {
                x_min: 1.0,
                x_max: 2.0,
                y_min: 0.0,
                y_max: 1.0,
                density: 2.0,
                bulk_modulus: 2.0,
            },
        ],
        outer_boundary: [BC_RIGID; 4],
        screen_boundary: [BC_RIGID; 4],
        outer_coat: [[0.0; 3]; 4],
        screen_coat: [[0.0; 3]; 4],
        receivers: Vec::new(),
    })
}

fn loss_total(loss: FaceLossRates) -> f64 {
    loss.interior + loss.boundary_numeric + loss.absorbing_outlet + loss.coating
}

#[test]
fn split_ranks_reproduce_the_serial_face_rhs() {
    let grid = two_cells();
    let map = plan_strips(&grid, 2).unwrap();
    let mut u = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    cell_state_mut(&mut u, 0)[0] = 1.0;
    cell_state_mut(&mut u, 0)[DOFS_PER_CELL / 3] = 1.0;
    cell_state_mut(&mut u, 1)[0] = 0.25;

    let mut serial = vec![0.0; u.len()];
    let serial_loss = add_face_rhs(&grid, &u, &mut serial, None);

    let mut rank_sum = vec![0.0; u.len()];
    let mut owned_loss = FaceLossRates::default();
    for rank in &map.ranks {
        let mut rhs = vec![0.0; u.len()];
        owned_loss.add_assign(add_owned_face_rhs(&grid, &rank.owned, &u, &mut rhs));
        for (sum, value) in rank_sum.iter_mut().zip(rhs.iter()) {
            *sum += *value;
        }
        for (cell, is_owned) in rank.owned.iter().copied().enumerate() {
            if is_owned {
                continue;
            }
            let start = cell * DOFS_PER_CELL;
            assert!(rhs[start..start + DOFS_PER_CELL].iter().all(|v| *v == 0.0));
        }
    }

    for (got, expect) in rank_sum.iter().zip(serial.iter()) {
        assert!((got - expect).abs() < 1e-12, "{got} vs {expect}");
    }
    assert!((loss_total(owned_loss) - loss_total(serial_loss)).abs() < 1e-12);
    assert!(serial_loss.interior > 0.0);
}

#[test]
fn stale_ghost_changes_the_interface_flux() {
    let grid = two_cells();
    let map = plan_strips(&grid, 2).unwrap();
    let mut fresh = vec![0.0; grid.n_active() * DOFS_PER_CELL];
    cell_state_mut(&mut fresh, 0)[0] = 1.0;
    cell_state_mut(&mut fresh, 1)[0] = 0.5;
    let mut stale = fresh.clone();
    cell_state_mut(&mut stale, 1)[0] = 0.0;

    let mut rhs_fresh = vec![0.0; fresh.len()];
    let mut rhs_stale = vec![0.0; fresh.len()];
    add_owned_face_rhs(&grid, &map.ranks[0].owned, &fresh, &mut rhs_fresh);
    add_owned_face_rhs(&grid, &map.ranks[0].owned, &stale, &mut rhs_stale);
    let fresh_left = cell_state_slice(&rhs_fresh, 0);
    let stale_left = cell_state_slice(&rhs_stale, 0);
    assert!(fresh_left
        .iter()
        .zip(stale_left.iter())
        .any(|(a, b)| (a - b).abs() > 1e-8));
}

fn cell_state_slice(u: &[f64], cell: usize) -> &[f64] {
    let start = cell * DOFS_PER_CELL;
    &u[start..start + DOFS_PER_CELL]
}
