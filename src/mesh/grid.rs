use crate::parallel::cells::{CellBox, CellMaterial};

pub const SIDE_MINUS_X: usize = 0;
pub const SIDE_PLUS_X: usize = 1;
pub const SIDE_MINUS_Y: usize = 2;
pub const SIDE_PLUS_Y: usize = 3;

pub const BC_INTERIOR: u8 = 0;
pub const BC_RIGID: u8 = 1;
pub const BC_ABSORBING: u8 = 2;
pub const BC_COATING: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenSpec {
    None,
    Rect {
        i_begin: usize,
        i_end: usize,
        j_begin: usize,
        j_end: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialRegion {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub density: f64,
    pub bulk_modulus: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReceiverRect {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GridSpec {
    pub xfaces: Vec<f64>,
    pub yfaces: Vec<f64>,
    pub screen: ScreenSpec,
    pub materials: Vec<MaterialRegion>,
    pub outer_boundary: [u8; 4],
    pub screen_boundary: [u8; 4],
    pub outer_coat: [[f64; 3]; 4],
    pub screen_coat: [[f64; 3]; 4],
    pub receivers: Vec<ReceiverRect>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceKind {
    Interior,
    Outer,
    Screen,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorFace {
    pub left_local: usize,
    pub right_local: usize,
    pub left_canonical: usize,
    pub right_canonical: usize,
    pub vertical: bool,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

impl InteriorFace {
    pub fn length(&self) -> f64 {
        if self.vertical {
            self.y_max - self.y_min
        } else {
            self.x_max - self.x_min
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryFace {
    pub local: usize,
    pub canonical: usize,
    pub side: usize,
    pub kind: FaceKind,
    pub bc: u8,
    pub coat: [f64; 3],
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

impl BoundaryFace {
    pub fn length(&self) -> f64 {
        if self.side == SIDE_MINUS_X || self.side == SIDE_PLUS_X {
            self.y_max - self.y_min
        } else {
            self.x_max - self.x_min
        }
    }

    pub fn vertical(&self) -> bool {
        self.side == SIDE_MINUS_X || self.side == SIDE_PLUS_X
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Receiver {
    pub local_cells: Vec<usize>,
    pub area: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub xfaces: Vec<f64>,
    pub yfaces: Vec<f64>,
    pub active_logical: Vec<bool>,
    pub canonical_of_local: Vec<usize>,
    pub local_of_canonical: Vec<Option<usize>>,
    pub geometry: Vec<CellBox>,
    pub materials: Vec<CellMaterial>,
    pub side_bc: Vec<[u8; 4]>,
    pub side_coat: Vec<[[f64; 3]; 4]>,
    pub neighbors: Vec<[Option<usize>; 4]>,
    pub interior_faces: Vec<InteriorFace>,
    pub boundary_faces: Vec<BoundaryFace>,
    pub receivers: Vec<Receiver>,
}

impl Grid {
    pub fn n_logical(&self) -> usize {
        self.nx * self.ny
    }

    pub fn n_active(&self) -> usize {
        self.canonical_of_local.len()
    }

    pub fn canonical(nx: usize, i: usize, j: usize) -> usize {
        j * nx + i
    }

    pub fn ij(nx: usize, canonical: usize) -> (usize, usize) {
        (canonical % nx, canonical / nx)
    }

    pub fn domain_bounds(&self) -> (f64, f64, f64, f64) {
        (
            self.xfaces[0],
            *self.xfaces.last().unwrap(),
            self.yfaces[0],
            *self.yfaces.last().unwrap(),
        )
    }

    pub fn build(spec: &GridSpec) -> Self {
        validate_faces(&spec.xfaces, &spec.yfaces);
        validate_boundaries(&spec.outer_boundary, &spec.screen_boundary);
        validate_coats(&spec.outer_coat, &spec.screen_coat);
        assert!(
            !spec.materials.is_empty(),
            "нужна хотя бы одна материальная область"
        );

        let nx = spec.xfaces.len() - 1;
        let ny = spec.yfaces.len() - 1;
        let n_logical = nx * ny;

        let mut active_logical = vec![true; n_logical];
        match spec.screen {
            ScreenSpec::None => {}
            ScreenSpec::Rect {
                i_begin,
                i_end,
                j_begin,
                j_end,
            } => {
                assert!(
                    i_begin < i_end && i_end <= nx,
                    "неверный диапазон экрана по i"
                );
                assert!(
                    j_begin < j_end && j_end <= ny,
                    "неверный диапазон экрана по j"
                );
                for j in j_begin..j_end {
                    for i in i_begin..i_end {
                        active_logical[Self::canonical(nx, i, j)] = false;
                    }
                }
            }
        }

        let mut canonical_of_local = Vec::new();
        let mut local_of_canonical = vec![None; n_logical];
        for g in 0..n_logical {
            if active_logical[g] {
                let local = canonical_of_local.len();
                local_of_canonical[g] = Some(local);
                canonical_of_local.push(g);
            }
        }
        assert!(
            !canonical_of_local.is_empty(),
            "после исключения экрана не осталось активных ячеек"
        );

        let mut geometry = Vec::with_capacity(canonical_of_local.len());
        let mut materials = Vec::with_capacity(canonical_of_local.len());
        for &g in &canonical_of_local {
            let (i, j) = Self::ij(nx, g);
            let geom = CellBox::new(
                spec.xfaces[i],
                spec.xfaces[i + 1],
                spec.yfaces[j],
                spec.yfaces[j + 1],
            );
            let material = assign_material(&geom, &spec.materials);
            geometry.push(geom);
            materials.push(material);
        }

        let mut side_bc = vec![[BC_INTERIOR; 4]; canonical_of_local.len()];
        let mut side_coat = vec![[[0.0; 3]; 4]; canonical_of_local.len()];
        let mut neighbors = vec![[None; 4]; canonical_of_local.len()];
        let mut interior_faces = Vec::new();
        let mut boundary_faces = Vec::new();

        for (local, &g) in canonical_of_local.iter().enumerate() {
            let (i, j) = Self::ij(nx, g);
            let geom = geometry[local];

            let neighbor_logical = [
                i.checked_sub(1).map(|ii| Self::canonical(nx, ii, j)),
                if i + 1 < nx {
                    Some(Self::canonical(nx, i + 1, j))
                } else {
                    None
                },
                j.checked_sub(1).map(|jj| Self::canonical(nx, i, jj)),
                if j + 1 < ny {
                    Some(Self::canonical(nx, i, j + 1))
                } else {
                    None
                },
            ];

            for side in 0..4 {
                match neighbor_logical[side] {
                    Some(ng) if active_logical[ng] => {
                        let nlocal = local_of_canonical[ng].expect("активный сосед");
                        neighbors[local][side] = Some(nlocal);
                        side_bc[local][side] = BC_INTERIOR;
                    }
                    Some(_) => {
                        side_bc[local][side] = spec.screen_boundary[side];
                        side_coat[local][side] = spec.screen_coat[side];
                        boundary_faces.push(boundary_face(
                            local,
                            g,
                            side,
                            FaceKind::Screen,
                            side_bc[local][side],
                            side_coat[local][side],
                            geom,
                        ));
                    }
                    None => {
                        side_bc[local][side] = spec.outer_boundary[side];
                        side_coat[local][side] = spec.outer_coat[side];
                        boundary_faces.push(boundary_face(
                            local,
                            g,
                            side,
                            FaceKind::Outer,
                            side_bc[local][side],
                            side_coat[local][side],
                            geom,
                        ));
                    }
                }
            }
        }

        for j in 0..ny {
            for i in 0..nx.saturating_sub(1) {
                let gl = Self::canonical(nx, i, j);
                let gr = Self::canonical(nx, i + 1, j);
                if !(active_logical[gl] && active_logical[gr]) {
                    continue;
                }
                let left_local = local_of_canonical[gl].unwrap();
                let right_local = local_of_canonical[gr].unwrap();
                let x = spec.xfaces[i + 1];
                interior_faces.push(InteriorFace {
                    left_local,
                    right_local,
                    left_canonical: gl,
                    right_canonical: gr,
                    vertical: true,
                    x_min: x,
                    x_max: x,
                    y_min: spec.yfaces[j],
                    y_max: spec.yfaces[j + 1],
                });
            }
        }
        for j in 0..ny.saturating_sub(1) {
            for i in 0..nx {
                let gl = Self::canonical(nx, i, j);
                let gr = Self::canonical(nx, i, j + 1);
                if !(active_logical[gl] && active_logical[gr]) {
                    continue;
                }
                let left_local = local_of_canonical[gl].unwrap();
                let right_local = local_of_canonical[gr].unwrap();
                let y = spec.yfaces[j + 1];
                interior_faces.push(InteriorFace {
                    left_local,
                    right_local,
                    left_canonical: gl,
                    right_canonical: gr,
                    vertical: false,
                    x_min: spec.xfaces[i],
                    x_max: spec.xfaces[i + 1],
                    y_min: y,
                    y_max: y,
                });
            }
        }

        let receivers = spec
            .receivers
            .iter()
            .map(|rect| build_receiver(rect, &geometry))
            .collect();

        Self {
            nx,
            ny,
            xfaces: spec.xfaces.clone(),
            yfaces: spec.yfaces.clone(),
            active_logical,
            canonical_of_local,
            local_of_canonical,
            geometry,
            materials,
            side_bc,
            side_coat,
            neighbors,
            interior_faces,
            boundary_faces,
            receivers,
        }
    }

    pub fn active_mask(&self) -> Vec<bool> {
        vec![true; self.n_active()]
    }
}

fn boundary_face(
    local: usize,
    canonical: usize,
    side: usize,
    kind: FaceKind,
    bc: u8,
    coat: [f64; 3],
    geom: CellBox,
) -> BoundaryFace {
    assert!(
        bc == BC_RIGID || bc == BC_ABSORBING || bc == BC_COATING,
        "код граничного условия должен быть 1, 2 или 3"
    );
    let (x_min, x_max, y_min, y_max) = match side {
        SIDE_MINUS_X => (geom.x_min, geom.x_min, geom.y_min, geom.y_max),
        SIDE_PLUS_X => (geom.x_max, geom.x_max, geom.y_min, geom.y_max),
        SIDE_MINUS_Y => (geom.x_min, geom.x_max, geom.y_min, geom.y_min),
        SIDE_PLUS_Y => (geom.x_min, geom.x_max, geom.y_max, geom.y_max),
        _ => panic!("номер стороны должен быть от 0 до 3"),
    };
    BoundaryFace {
        local,
        canonical,
        side,
        kind,
        bc,
        coat,
        x_min,
        x_max,
        y_min,
        y_max,
    }
}

fn build_receiver(rect: &ReceiverRect, geometry: &[CellBox]) -> Receiver {
    assert!(
        rect.x_min.is_finite()
            && rect.x_max.is_finite()
            && rect.y_min.is_finite()
            && rect.y_max.is_finite(),
        "координаты приёмника должны быть конечными"
    );
    assert!(
        rect.x_max > rect.x_min && rect.y_max > rect.y_min,
        "приёмник должен иметь положительную площадь"
    );

    let mut local_cells = Vec::new();
    let mut area = 0.0;
    for (local, geom) in geometry.iter().enumerate() {
        let inside = geom.x_min >= rect.x_min
            && geom.x_max <= rect.x_max
            && geom.y_min >= rect.y_min
            && geom.y_max <= rect.y_max;
        if inside {
            local_cells.push(local);
            area += (geom.x_max - geom.x_min) * (geom.y_max - geom.y_min);
        }
    }
    assert!(
        !local_cells.is_empty(),
        "приёмник не содержит полных активных ячеек"
    );
    let expected = (rect.x_max - rect.x_min) * (rect.y_max - rect.y_min);
    assert!(
        (area - expected).abs() <= 1e-12 * expected.max(1.0),
        "площадь приёмника должна совпадать с суммой площадей полных ячеек"
    );
    Receiver { local_cells, area }
}

fn assign_material(geom: &CellBox, regions: &[MaterialRegion]) -> CellMaterial {
    let mut found = None;
    for region in regions {
        assert!(
            region.x_min.is_finite()
                && region.x_max.is_finite()
                && region.y_min.is_finite()
                && region.y_max.is_finite(),
            "границы материальной области должны быть конечными"
        );
        assert!(
            region.x_max > region.x_min && region.y_max > region.y_min,
            "материальная область должна иметь положительный размер"
        );
        let inside = geom.x_min >= region.x_min
            && geom.x_max <= region.x_max
            && geom.y_min >= region.y_min
            && geom.y_max <= region.y_max;
        if inside {
            assert!(
                found.is_none(),
                "ячейка принадлежит более чем одной материальной области"
            );
            found = Some(CellMaterial::new(region.density, region.bulk_modulus));
        }
    }
    found.expect("активная ячейка не попала ни в одну материальную область")
}

fn validate_faces(xfaces: &[f64], yfaces: &[f64]) {
    assert!(xfaces.len() >= 2, "xfaces должен содержать хотя бы 2 узла");
    assert!(yfaces.len() >= 2, "yfaces должен содержать хотя бы 2 узла");
    for window in xfaces.windows(2) {
        assert!(
            window[0].is_finite() && window[1].is_finite(),
            "координаты xfaces должны быть конечными"
        );
        assert!(window[1] > window[0], "xfaces должен строго возрастать");
    }
    for window in yfaces.windows(2) {
        assert!(
            window[0].is_finite() && window[1].is_finite(),
            "координаты yfaces должны быть конечными"
        );
        assert!(window[1] > window[0], "yfaces должен строго возрастать");
    }
}

fn validate_boundaries(outer: &[u8; 4], screen: &[u8; 4]) {
    for &code in outer.iter().chain(screen.iter()) {
        assert!(
            code == BC_RIGID || code == BC_ABSORBING || code == BC_COATING,
            "код границы должен быть 1, 2 или 3"
        );
    }
}

fn validate_coats(outer: &[[f64; 3]; 4], screen: &[[f64; 3]; 4]) {
    for triple in outer.iter().chain(screen.iter()) {
        assert!(
            triple.iter().all(|v| v.is_finite()),
            "коэффициенты покрытия должны быть конечными"
        );
    }
}

pub fn uniform_faces(n: usize, min: f64, max: f64) -> Vec<f64> {
    assert!(n >= 1, "число ячеек должно быть не меньше 1");
    assert!(
        min.is_finite() && max.is_finite() && max > min,
        "интервал граней должен быть конечным и положительным"
    );
    let h = (max - min) / n as f64;
    (0..=n).map(|k| min + k as f64 * h).collect()
}
