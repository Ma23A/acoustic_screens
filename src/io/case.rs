use std::collections::HashSet;
use std::fs;
use std::path::Path;

use thiserror::Error;

use crate::mesh::grid::{
    GridSpec, MaterialRegion, ReceiverRect, ScreenSpec, BC_ABSORBING, BC_COATING, BC_RIGID,
};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CaseError {
    #[error("не удалось прочитать файл: {0}")]
    Io(String),
    #[error("пустой или неполный файл .case")]
    Empty,
    #[error("строка {line}: {message}")]
    Line { line: usize, message: String },
    #[error("отсутствует обязательное поле `{0}`")]
    MissingField(&'static str),
    #[error("неподдерживаемая версия формата: {0}")]
    UnsupportedVersion(u32),
    #[error("недопустимый расчёт: {0}")]
    Invalid(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epoch {
    One,
    Two,
    Three,
}

impl Epoch {
    pub fn code(self) -> u32 {
        match self {
            Epoch::One => 1,
            Epoch::Two => 2,
            Epoch::Three => 3,
        }
    }

    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Epoch::One),
            2 => Some(Epoch::Two),
            3 => Some(Epoch::Three),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum InitialCondition {
    Zero,
    Cavity {
        amplitude: f64,
        mode_x: usize,
        mode_y: usize,
    },
    PlanarPacket {
        amplitude: f64,
        center: f64,
        width: f64,
        axis: usize,
        direction: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    None,
    Pulse {
        amplitude: f64,
        shape: String,
        x0: f64,
        y0: f64,
        width_x: f64,
        width_y: f64,
        duration: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct TimeSpec {
    pub dt_base: f64,
    pub subdivision: usize,
    pub end_layer: usize,
    pub observe_begin_layer: usize,
    pub observe_end_layer: usize,
}

impl TimeSpec {
    pub fn dt(&self) -> f64 {
        self.dt_base / self.subdivision as f64
    }

    pub fn n_steps(&self) -> usize {
        self.end_layer * self.subdivision
    }

    pub fn observe_begin_step(&self) -> usize {
        self.observe_begin_layer * self.subdivision
    }

    pub fn observe_end_step(&self) -> usize {
        self.observe_end_layer * self.subdivision
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NamedLimit {
    pub name: String,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CaseInput {
    pub version: u32,
    pub id: String,
    pub epoch: Epoch,
    pub xfaces: Vec<f64>,
    pub yfaces: Vec<f64>,
    pub screen: ScreenSpec,
    pub materials: Vec<MaterialRegion>,
    pub outer_boundary: [u8; 4],
    pub screen_boundary: [u8; 4],
    pub outer_coat: [[f64; 3]; 4],
    pub screen_coat: [[f64; 3]; 4],
    pub initial: InitialCondition,
    pub source: Source,
    pub units: Vec<(String, String)>,
    pub scales: [f64; 3],
    pub omega: Vec<f64>,
    pub receivers: Vec<ReceiverRect>,
    pub time: TimeSpec,
    pub limits_abs: Vec<NamedLimit>,
    pub limits_rel: Vec<NamedLimit>,
}

impl CaseInput {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, CaseError> {
        let text = fs::read_to_string(path.as_ref()).map_err(|e| CaseError::Io(e.to_string()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, CaseError> {
        let mut version = None;
        let mut id = None;
        let mut epoch = None;
        let mut xfaces = None;
        let mut yfaces = None;
        let mut screen = None;
        let mut materials = None;
        let mut outer_boundary = None;
        let mut screen_boundary = None;
        let mut outer_coat = None;
        let mut screen_coat = None;
        let mut initial = None;
        let mut source = None;
        let mut units = None;
        let mut scales = None;
        let mut omega = None;
        let mut receivers = None;
        let mut time = None;
        let mut limits_abs = None;
        let mut limits_rel = None;

        check_header(text)?;

        let mut keys = HashSet::new();
        for (line_no, raw) in text.lines().enumerate() {
            let line = strip_comment(raw).trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let key = parts.next().ok_or_else(|| CaseError::Line {
                line: line_no + 1,
                message: "ожидался ключ".into(),
            })?;
            if !keys.insert(key) {
                return Err(CaseError::Line {
                    line: line_no + 1,
                    message: format!("повтор ключа `{key}`"),
                });
            }
            let args: Vec<&str> = parts.collect();

            match key {
                "version" => {
                    version = Some(parse_u32(line_no, one_arg(line_no, &args)?)?);
                }
                "id" => {
                    id = Some(one_arg(line_no, &args)?.to_string());
                }
                "epoch" => {
                    epoch = Some(parse_epoch(line_no, one_arg(line_no, &args)?)?);
                }
                "xfaces" => {
                    xfaces = Some(parse_counted_f64(line_no, &args)?);
                }
                "yfaces" => {
                    yfaces = Some(parse_counted_f64(line_no, &args)?);
                }
                "screen" => {
                    screen = Some(parse_screen(line_no, &args)?);
                }
                "materials" => {
                    materials = Some(parse_materials(line_no, &args)?);
                }
                "outer_boundary" => {
                    outer_boundary = Some(parse_boundary_codes(line_no, &args)?);
                }
                "screen_boundary" => {
                    screen_boundary = Some(parse_boundary_codes(line_no, &args)?);
                }
                "outer_coat" => {
                    outer_coat = Some(parse_coat(line_no, &args)?);
                }
                "screen_coat" => {
                    screen_coat = Some(parse_coat(line_no, &args)?);
                }
                "initial" => {
                    initial = Some(parse_initial(line_no, &args)?);
                }
                "source" => {
                    source = Some(parse_source(line_no, &args)?);
                }
                "units" => {
                    units = Some(parse_units(line_no, &args)?);
                }
                "scales" => {
                    scales = Some(parse_scales(line_no, &args)?);
                }
                "omega" => {
                    omega = Some(parse_omega(line_no, &args)?);
                }
                "receivers" => {
                    receivers = Some(parse_receivers(line_no, &args)?);
                }
                "time" => {
                    time = Some(parse_time(line_no, &args)?);
                }
                "limits_abs" => {
                    limits_abs = Some(parse_limits(line_no, &args)?);
                }
                "limits_rel" => {
                    limits_rel = Some(parse_limits(line_no, &args)?);
                }
                other => {
                    return Err(CaseError::Line {
                        line: line_no + 1,
                        message: format!("неизвестный ключ `{other}`"),
                    });
                }
            }
        }

        let version = version.ok_or(CaseError::MissingField("version"))?;
        if version != 1 {
            return Err(CaseError::UnsupportedVersion(version));
        }

        let case = Self {
            version,
            id: id.ok_or(CaseError::MissingField("id"))?,
            epoch: epoch.ok_or(CaseError::MissingField("epoch"))?,
            xfaces: xfaces.ok_or(CaseError::MissingField("xfaces"))?,
            yfaces: yfaces.ok_or(CaseError::MissingField("yfaces"))?,
            screen: screen.ok_or(CaseError::MissingField("screen"))?,
            materials: materials.ok_or(CaseError::MissingField("materials"))?,
            outer_boundary: outer_boundary.ok_or(CaseError::MissingField("outer_boundary"))?,
            screen_boundary: screen_boundary.ok_or(CaseError::MissingField("screen_boundary"))?,
            outer_coat: outer_coat.ok_or(CaseError::MissingField("outer_coat"))?,
            screen_coat: screen_coat.ok_or(CaseError::MissingField("screen_coat"))?,
            initial: initial.ok_or(CaseError::MissingField("initial"))?,
            source: source.ok_or(CaseError::MissingField("source"))?,
            units: units.ok_or(CaseError::MissingField("units"))?,
            scales: scales.ok_or(CaseError::MissingField("scales"))?,
            omega: omega.ok_or(CaseError::MissingField("omega"))?,
            receivers: receivers.ok_or(CaseError::MissingField("receivers"))?,
            time: time.ok_or(CaseError::MissingField("time"))?,
            limits_abs: limits_abs.ok_or(CaseError::MissingField("limits_abs"))?,
            limits_rel: limits_rel.ok_or(CaseError::MissingField("limits_rel"))?,
        };
        case.validate()?;
        Ok(case)
    }

    pub fn validate(&self) -> Result<(), CaseError> {
        let invalid = CaseError::Invalid;
        if self.epoch == Epoch::Three {
            return Err(invalid("этап 3 пока не реализован"));
        }
        for axis in [&self.xfaces, &self.yfaces] {
            if axis.len() < 2
                || !axis.iter().all(|v| v.is_finite())
                || !axis
                    .windows(2)
                    .all(|p| p[0] < p[1] && (p[1] - p[0]).is_finite())
            {
                return Err(invalid(
                    "грани должны строго возрастать и задавать конечные размеры",
                ));
            }
        }
        let nx = self.xfaces.len() - 1;
        let ny = self.yfaces.len() - 1;
        if let ScreenSpec::Rect {
            i_begin,
            i_end,
            j_begin,
            j_end,
        } = self.screen
        {
            if i_begin >= i_end
                || i_end > nx
                || j_begin >= j_end
                || j_end > ny
                || (i_begin == 0 && i_end == nx && j_begin == 0 && j_end == ny)
            {
                return Err(invalid("экран вне сетки, пуст или закрывает всю область"));
            }
        }
        let active = |i, j| {
            !matches!(self.screen,
            ScreenSpec::Rect { i_begin, i_end, j_begin, j_end }
                if (i_begin..i_end).contains(&i) && (j_begin..j_end).contains(&j))
        };
        if self
            .outer_boundary
            .iter()
            .chain(&self.screen_boundary)
            .any(|&code| !matches!(code, BC_RIGID | BC_ABSORBING))
        {
            return Err(invalid(
                "для этапов 1 и 2 допустимы только жёсткие и выходные границы",
            ));
        }
        let index = |axis: &[f64], x: f64| {
            if !x.is_finite() {
                return None;
            }
            axis.binary_search_by(|v| v.partial_cmp(&x).unwrap()).ok()
        };
        let rect = |x0, x1, y0, y1| {
            let a = index(&self.xfaces, x0)?;
            let b = index(&self.xfaces, x1)?;
            let c = index(&self.yfaces, y0)?;
            let d = index(&self.yfaces, y1)?;
            (a < b && c < d).then_some((a..b, c..d))
        };
        let mut covered = vec![
            false;
            nx.checked_mul(ny).ok_or(invalid("слишком большая сетка"))?
        ];
        for m in &self.materials {
            if ![
                m.density,
                m.bulk_modulus,
                m.density * m.bulk_modulus,
                m.bulk_modulus / m.density,
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
            {
                return Err(invalid("недопустимые параметры материала"));
            }
            let (xs, ys) = rect(m.x_min, m.x_max, m.y_min, m.y_max).ok_or(invalid(
                "границы материала должны совпадать с гранями сетки",
            ))?;
            for j in ys {
                for i in xs.clone().filter(|&i| active(i, j)) {
                    if std::mem::replace(&mut covered[j * nx + i], true) {
                        return Err(invalid("материалы перекрываются в активной ячейке"));
                    }
                }
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                if active(i, j) && !covered[j * nx + i] {
                    return Err(invalid("активная ячейка не покрыта материалом"));
                }
            }
        }
        for r in &self.receivers {
            let (xs, ys) = rect(r.x_min, r.x_max, r.y_min, r.y_max).ok_or(invalid(
                "границы приёмника должны совпадать с гранями сетки",
            ))?;
            if ys.into_iter().any(|j| xs.clone().any(|i| !active(i, j))) {
                return Err(invalid("приёмник пересекает экран"));
            }
        }
        if let Source::Pulse {
            amplitude,
            shape,
            x0,
            y0,
            width_x,
            width_y,
            duration,
        } = &self.source
        {
            if shape != "bump"
                || ![amplitude, x0, y0].iter().all(|v| v.is_finite())
                || ![width_x, width_y, duration]
                    .iter()
                    .all(|v| v.is_finite() && **v > 0.0)
            {
                return Err(invalid("неверные параметры импульса"));
            }
        }
        match self.initial {
            InitialCondition::Cavity { amplitude, .. } if !amplitude.is_finite() => {
                return Err(invalid("амплитуда должна быть конечной"))
            }
            InitialCondition::PlanarPacket {
                amplitude,
                center,
                width,
                axis,
                direction,
            } if ![amplitude, center, width].iter().all(|v| v.is_finite())
                || width <= 0.0
                || axis > 1
                || !matches!(direction, -1.0 | 1.0) =>
            {
                return Err(invalid("неверные параметры плоского пакета"))
            }
            _ => {}
        }
        let t = &self.time;
        if !(t.dt_base.is_finite() && t.dt_base > 0.0)
            || t.subdivision == 0
            || t.observe_begin_layer > t.observe_end_layer
            || t.observe_end_layer > t.end_layer
            || t.end_layer.checked_mul(t.subdivision).is_none()
            || !((t.end_layer as f64) * t.dt_base).is_finite()
        {
            return Err(invalid("неверный интервал наблюдения или число шагов"));
        }
        Ok(())
    }

    pub fn to_grid_spec(&self) -> GridSpec {
        GridSpec {
            xfaces: self.xfaces.clone(),
            yfaces: self.yfaces.clone(),
            screen: self.screen,
            materials: self.materials.clone(),
            outer_boundary: self.outer_boundary,
            screen_boundary: self.screen_boundary,
            outer_coat: self.outer_coat,
            screen_coat: self.screen_coat,
            receivers: self.receivers.clone(),
        }
    }
}

fn strip_comment(line: &str) -> &str {
    line.split_once('#').map(|(head, _)| head).unwrap_or(line)
}

/// Версия, идентификатор и этап проверяются до разбора остальных записей:
/// файл другой версии или этапа может иметь другой синтаксис строк.
fn check_header(text: &str) -> Result<(), CaseError> {
    let mut version = None;
    let mut epoch = None;
    let mut has_id = false;
    for (line_no, raw) in text.lines().enumerate() {
        let mut parts = strip_comment(raw).split_whitespace();
        let key = parts.next();
        let args: Vec<&str> = parts.collect();
        match key {
            Some("version") if version.is_none() => {
                version = Some(parse_u32(line_no, one_arg(line_no, &args)?)?);
            }
            Some("epoch") if epoch.is_none() => {
                epoch = Some(parse_epoch(line_no, one_arg(line_no, &args)?)?);
            }
            Some("id") if !has_id => {
                one_arg(line_no, &args)?;
                has_id = true;
            }
            _ => {}
        }
    }
    let version = version.ok_or(CaseError::MissingField("version"))?;
    if version != 1 {
        return Err(CaseError::UnsupportedVersion(version));
    }
    if !has_id {
        return Err(CaseError::MissingField("id"));
    }
    if epoch.ok_or(CaseError::MissingField("epoch"))? == Epoch::Three {
        return Err(CaseError::Invalid("этап 3 пока не реализован"));
    }
    Ok(())
}

fn one_arg<'a>(line: usize, args: &[&'a str]) -> Result<&'a str, CaseError> {
    if args.len() != 1 {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!("ожидался 1 аргумент, получено {}", args.len()),
        });
    }
    Ok(args[0])
}

fn parse_u32(line: usize, raw: &str) -> Result<u32, CaseError> {
    raw.parse().map_err(|_| CaseError::Line {
        line: line + 1,
        message: format!("не удалось разобрать целое `{raw}`"),
    })
}

fn parse_usize(line: usize, raw: &str) -> Result<usize, CaseError> {
    raw.parse().map_err(|_| CaseError::Line {
        line: line + 1,
        message: format!("не удалось разобрать целое `{raw}`"),
    })
}

fn parse_f64(line: usize, raw: &str) -> Result<f64, CaseError> {
    let value: f64 = raw.parse().map_err(|_| CaseError::Line {
        line: line + 1,
        message: format!("не удалось разобрать число `{raw}`"),
    })?;
    if !value.is_finite() {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!("число `{raw}` должно быть конечным"),
        });
    }
    Ok(value)
}

fn parse_epoch(line: usize, raw: &str) -> Result<Epoch, CaseError> {
    match raw {
        "one" => Ok(Epoch::One),
        "two" => Ok(Epoch::Two),
        "three" => Ok(Epoch::Three),
        other => Err(CaseError::Line {
            line: line + 1,
            message: format!("неизвестная эпоха `{other}`"),
        }),
    }
}

fn parse_counted_f64(line: usize, args: &[&str]) -> Result<Vec<f64>, CaseError> {
    if args.is_empty() {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались count и значения".into(),
        });
    }
    let count = parse_usize(line, args[0])?;
    if args.len() - 1 != count {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!("ожидалось {count} значений, получено {}", args.len() - 1),
        });
    }
    args[1..].iter().map(|v| parse_f64(line, v)).collect()
}

fn parse_screen(line: usize, args: &[&str]) -> Result<ScreenSpec, CaseError> {
    match args.first().copied() {
        Some("none") if args.len() == 1 => Ok(ScreenSpec::None),
        Some("rect") if args.len() == 5 => Ok(ScreenSpec::Rect {
            i_begin: parse_usize(line, args[1])?,
            i_end: parse_usize(line, args[2])?,
            j_begin: parse_usize(line, args[3])?,
            j_end: parse_usize(line, args[4])?,
        }),
        _ => Err(CaseError::Line {
            line: line + 1,
            message: "ожидалось `screen none` или `screen rect a b c d`".into(),
        }),
    }
}

fn parse_materials(line: usize, args: &[&str]) -> Result<Vec<MaterialRegion>, CaseError> {
    if args.is_empty() {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались count и области материалов".into(),
        });
    }
    let count = parse_usize(line, args[0])?;
    let rest = &args[1..];
    if Some(rest.len()) != count.checked_mul(6) {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!(
                "число аргументов не соответствует {count} областям: {}",
                rest.len()
            ),
        });
    }
    let mut regions = Vec::with_capacity(count);
    for chunk in rest.chunks_exact(6) {
        regions.push(MaterialRegion {
            x_min: parse_f64(line, chunk[0])?,
            x_max: parse_f64(line, chunk[1])?,
            y_min: parse_f64(line, chunk[2])?,
            y_max: parse_f64(line, chunk[3])?,
            density: parse_f64(line, chunk[4])?,
            bulk_modulus: parse_f64(line, chunk[5])?,
        });
    }
    Ok(regions)
}

fn parse_bc_code(line: usize, raw: &str) -> Result<u8, CaseError> {
    let code = parse_u32(line, raw)?;
    if code == u32::from(BC_RIGID)
        || code == u32::from(BC_ABSORBING)
        || code == u32::from(BC_COATING)
    {
        Ok(code as u8)
    } else {
        Err(CaseError::Line {
            line: line + 1,
            message: format!("код границы должен быть 1, 2 или 3, получено {code}"),
        })
    }
}

fn parse_boundary_codes(line: usize, args: &[&str]) -> Result<[u8; 4], CaseError> {
    if args.len() != 4 {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались 4 кода границы".into(),
        });
    }
    Ok([
        parse_bc_code(line, args[0])?,
        parse_bc_code(line, args[1])?,
        parse_bc_code(line, args[2])?,
        parse_bc_code(line, args[3])?,
    ])
}

fn parse_coat(line: usize, args: &[&str]) -> Result<[[f64; 3]; 4], CaseError> {
    if args.len() != 12 {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались 12 коэффициентов покрытия (4 тройки)".into(),
        });
    }
    let mut coat = [[0.0; 3]; 4];
    for side in 0..4 {
        for k in 0..3 {
            coat[side][k] = parse_f64(line, args[side * 3 + k])?;
        }
    }
    Ok(coat)
}

fn parse_initial(line: usize, args: &[&str]) -> Result<InitialCondition, CaseError> {
    match args.first().copied() {
        Some("zero") if args.len() == 1 => Ok(InitialCondition::Zero),
        Some("cavity") if args.len() == 4 => Ok(InitialCondition::Cavity {
            amplitude: parse_f64(line, args[1])?,
            mode_x: parse_usize(line, args[2])?,
            mode_y: parse_usize(line, args[3])?,
        }),
        Some("planar_packet") if args.len() == 6 => {
            let width = parse_f64(line, args[3])?;
            let axis = parse_usize(line, args[4])?;
            let direction = parse_f64(line, args[5])?;
            if width <= 0.0 || axis > 1 || (direction != 1.0 && direction != -1.0) {
                return Err(CaseError::Line {
                    line: line + 1,
                    message: "planar_packet требует width > 0, axis 0 или 1 и direction ±1".into(),
                });
            }
            Ok(InitialCondition::PlanarPacket {
                amplitude: parse_f64(line, args[1])?,
                center: parse_f64(line, args[2])?,
                width,
                axis,
                direction,
            })
        }
        _ => Err(CaseError::Line {
            line: line + 1,
            message: "ожидалось `initial zero`, `initial cavity A m n` или `initial planar_packet`"
                .into(),
        }),
    }
}

fn parse_source(line: usize, args: &[&str]) -> Result<Source, CaseError> {
    match args.first().copied() {
        Some("none") if args.len() == 1 => Ok(Source::None),
        Some("pulse") if args.len() == 8 && args[2] == "bump" => {
            let width_x = parse_f64(line, args[5])?;
            let width_y = parse_f64(line, args[6])?;
            let duration = parse_f64(line, args[7])?;
            if width_x <= 0.0 || width_y <= 0.0 || duration <= 0.0 {
                return Err(CaseError::Line {
                    line: line + 1,
                    message: "полуширины и длительность импульса должны быть положительными".into(),
                });
            }
            Ok(Source::Pulse {
                amplitude: parse_f64(line, args[1])?,
                shape: args[2].to_string(),
                x0: parse_f64(line, args[3])?,
                y0: parse_f64(line, args[4])?,
                width_x,
                width_y,
                duration,
            })
        }
        _ => Err(CaseError::Line {
            line: line + 1,
            message: "ожидалось `source none` или `source pulse A bump x0 y0 wx wy duration`"
                .into(),
        }),
    }
}

fn parse_units(line: usize, args: &[&str]) -> Result<Vec<(String, String)>, CaseError> {
    if args.is_empty() {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались count и пары единиц".into(),
        });
    }
    let count = parse_usize(line, args[0])?;
    let rest = &args[1..];
    if Some(rest.len()) != count.checked_mul(2) {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!(
                "число аргументов не соответствует {count} парам: {}",
                rest.len()
            ),
        });
    }
    Ok(rest
        .chunks_exact(2)
        .map(|pair| (pair[0].to_string(), pair[1].to_string()))
        .collect())
}

fn parse_scales(line: usize, args: &[&str]) -> Result<[f64; 3], CaseError> {
    if args.len() != 3 {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались 3 масштаба: длина, время, давление".into(),
        });
    }
    let scales = [
        parse_f64(line, args[0])?,
        parse_f64(line, args[1])?,
        parse_f64(line, args[2])?,
    ];
    if scales.iter().any(|s| *s <= 0.0) {
        return Err(CaseError::Line {
            line: line + 1,
            message: "масштабы должны быть положительными".into(),
        });
    }
    Ok(scales)
}

fn parse_omega(line: usize, args: &[&str]) -> Result<Vec<f64>, CaseError> {
    if args.is_empty() {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались count и частоты".into(),
        });
    }
    let count = parse_usize(line, args[0])?;
    if count == 0 {
        if args.len() != 1 {
            return Err(CaseError::Line {
                line: line + 1,
                message: "`omega 0` не должен содержать частот".into(),
            });
        }
        return Ok(Vec::new());
    }
    if args.len() - 1 != count {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!("ожидалось {count} частот, получено {}", args.len() - 1),
        });
    }
    let mut values = Vec::with_capacity(count);
    for raw in &args[1..] {
        let omega = parse_f64(line, raw)?;
        if omega <= 0.0 {
            return Err(CaseError::Line {
                line: line + 1,
                message: "угловые частоты должны быть положительными".into(),
            });
        }
        values.push(omega);
    }
    Ok(values)
}

fn parse_receivers(line: usize, args: &[&str]) -> Result<Vec<ReceiverRect>, CaseError> {
    if args.is_empty() {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались count и прямоугольники приёмников".into(),
        });
    }
    let count = parse_usize(line, args[0])?;
    let rest = &args[1..];
    if Some(rest.len()) != count.checked_mul(4) {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!(
                "число аргументов не соответствует {count} приёмникам: {}",
                rest.len()
            ),
        });
    }
    let mut receivers = Vec::with_capacity(count);
    for chunk in rest.chunks_exact(4) {
        receivers.push(ReceiverRect {
            x_min: parse_f64(line, chunk[0])?,
            x_max: parse_f64(line, chunk[1])?,
            y_min: parse_f64(line, chunk[2])?,
            y_max: parse_f64(line, chunk[3])?,
        });
    }
    Ok(receivers)
}

fn parse_time(line: usize, args: &[&str]) -> Result<TimeSpec, CaseError> {
    if args.len() != 5 {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидалось `time dt_base subdivision end begin_obs end_obs`".into(),
        });
    }
    let dt_base = parse_f64(line, args[0])?;
    let subdivision = parse_usize(line, args[1])?;
    if dt_base <= 0.0 || subdivision == 0 {
        return Err(CaseError::Line {
            line: line + 1,
            message: "dt_base и subdivision должны быть положительными".into(),
        });
    }
    Ok(TimeSpec {
        dt_base,
        subdivision,
        end_layer: parse_usize(line, args[2])?,
        observe_begin_layer: parse_usize(line, args[3])?,
        observe_end_layer: parse_usize(line, args[4])?,
    })
}

fn parse_limits(line: usize, args: &[&str]) -> Result<Vec<NamedLimit>, CaseError> {
    if args.is_empty() {
        return Err(CaseError::Line {
            line: line + 1,
            message: "ожидались count и пары имя-значение".into(),
        });
    }
    let count = parse_usize(line, args[0])?;
    let rest = &args[1..];
    if Some(rest.len()) != count.checked_mul(2) {
        return Err(CaseError::Line {
            line: line + 1,
            message: format!(
                "число аргументов не соответствует {count} пределам: {}",
                rest.len()
            ),
        });
    }
    let mut limits = Vec::with_capacity(count);
    for chunk in rest.chunks_exact(2) {
        limits.push(NamedLimit {
            name: chunk[0].to_string(),
            value: parse_f64(line, chunk[1])?,
        });
    }
    Ok(limits)
}
