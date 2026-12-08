use screens_rust::io::case::{CaseError, CaseInput, Epoch, InitialCondition, Source};
use screens_rust::mesh::grid::{Grid, ScreenSpec, BC_ABSORBING, BC_RIGID};

#[test]
fn parses_cavity_v1_and_builds_grid() {
    let case = CaseInput::from_path("inputs/r4/cavity_v1.case").expect("cavity_v1.case");

    assert_eq!(case.version, 1);
    assert_eq!(case.id, "cavity");
    assert_eq!(case.epoch, Epoch::One);
    assert_eq!(case.xfaces.len(), 17);
    assert_eq!(case.yfaces.len(), 9);
    assert_eq!(case.screen, ScreenSpec::None);
    assert_eq!(case.materials.len(), 1);
    assert_eq!(case.outer_boundary, [BC_RIGID; 4]);
    assert_eq!(
        case.initial,
        InitialCondition::Cavity {
            amplitude: 1.0,
            mode_x: 1,
            mode_y: 1,
        }
    );
    assert_eq!(case.source, Source::None);
    assert_eq!(case.omega.len(), 2);
    assert_eq!(case.receivers.len(), 1);
    assert!((case.time.dt() - 0.001953125).abs() < 1e-15);
    assert_eq!(case.time.n_steps(), 512);

    let grid = Grid::build(&case.to_grid_spec());
    assert_eq!(grid.nx, 16);
    assert_eq!(grid.ny, 8);
    assert_eq!(grid.n_active(), 128);
    assert_eq!(grid.materials[0].density, 1.0);
    assert_eq!(grid.materials[0].bulk_modulus, 1.0);
}

#[test]
fn parses_screen_pulse_v1_and_excludes_screen() {
    let case = CaseInput::from_path("inputs/r4/screen_pulse_v1.case").expect("screen_pulse");

    assert_eq!(case.id, "screen_pulse_rigid");
    assert_eq!(
        case.screen,
        ScreenSpec::Rect {
            i_begin: 6,
            i_end: 7,
            j_begin: 2,
            j_end: 6,
        }
    );
    assert_eq!(case.outer_boundary, [BC_ABSORBING; 4]);
    assert_eq!(case.screen_boundary, [BC_RIGID; 4]);
    assert_eq!(case.initial, InitialCondition::Zero);
    assert_eq!(
        case.source,
        Source::Pulse {
            amplitude: 1.0,
            shape: "bump".into(),
            x0: 0.5,
            y0: 1.0,
            width_x: 0.25,
            width_y: 0.25,
            duration: 1.0,
        }
    );
    assert_eq!(case.time.n_steps(), 3072);
    assert_eq!(case.time.observe_begin_step(), 2048);
    assert_eq!(case.time.observe_end_step(), 3072);

    let grid = Grid::build(&case.to_grid_spec());
    assert_eq!(grid.n_logical(), 128);
    assert_eq!(grid.n_active(), 124);
}

#[test]
fn rejects_unknown_key() {
    let text = "\
version 1
id test
epoch one
bad_key 1
";
    let err = CaseInput::parse(text).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("неизвестный ключ"), "{msg}");
}

#[test]
fn parses_interface_and_two_material_cases() {
    let interface = CaseInput::from_path("inputs/r4/interface_v1.case").expect("interface");
    assert_eq!(interface.epoch, Epoch::Two);
    assert_eq!(interface.materials.len(), 2);
    assert_eq!(interface.materials[0].bulk_modulus, 1.0);
    assert_eq!(interface.materials[1].density, 2.0);
    assert_eq!(
        interface.initial,
        InitialCondition::PlanarPacket {
            amplitude: 1.0,
            center: -1.75,
            width: 0.5,
            axis: 0,
            direction: 1.0,
        }
    );
    assert_eq!(interface.time.n_steps(), 2304);

    let screen = CaseInput::from_path("inputs/r4/screen_two_material_v1.case").expect("screen");
    assert_eq!(screen.epoch, Epoch::Two);
    assert_eq!(screen.materials.len(), 2);
    assert!(matches!(
        screen.screen,
        screens_rust::mesh::grid::ScreenSpec::Rect { .. }
    ));
    assert!(matches!(screen.source, Source::Pulse { .. }));
}

#[test]
fn rejects_a_planar_packet_with_a_bad_direction() {
    let err = CaseInput::parse(
        "\
version 1
id probe
epoch one
initial planar_packet 1 0 1 0 2
",
    )
    .unwrap_err();
    assert!(matches!(err, CaseError::Line { .. }), "{err}");
}
