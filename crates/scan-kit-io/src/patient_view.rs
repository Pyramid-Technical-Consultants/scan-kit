//! Dose on a loaded CT. Planned and delivered spots share one Monte Carlo seed.

use std::path::Path;

use scan_kit_core::{
    gamma_index_norm, index, rbe, resample_linear, DataTable, McJob, McResult, Panel,
    PatientRequest, PlotScene, RbeModel, Volume, DEFAULT_ALPHA_BETA, RBE_CONSTANT,
};
use scan_kit_dicom::{load_study, structure_mask, write_rtdose, PatientStudy};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::beam::{beam_record_model, protons_per_mu_model, spot_record_model, BeamModel};
use super::calibration::CtCalibration;
use super::marks::{pick, pick_in, text};
use super::tables::spot_table;
use super::volumetric::McRunner;

const MARK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const SEED: u32 = 1;

/// Everything `options` resolves into for a patient run: the loaded study,
/// the fraction/delivery selection, the calibration, and the dose model.
pub struct PatientInputs {
    pub study: PatientStudy,
    pub segment: &'static str,
    pub fraction: String,
    pub deliveries: Vec<Delivery>,
    /// Session ids that produced no usable delivery — disclosed so the
    /// report can name them instead of silently renumbering.
    pub dropped: Vec<String>,
    pub groups: Vec<Vec<usize>>,
    pub names: Vec<String>,
    pub beam_filter: Option<usize>,
    pub bdl: &'static str,
    /// The resolved model — parsed once here instead of per spot. Label and
    /// digest feed provenance: bundled name or the registered file's label.
    pub beam_model: BeamModel,
    pub bdl_label: String,
    pub bdl_digest: String,
    pub histories: u32,
    pub calibration: CtCalibration,
    pub rbe_model: Option<RbeModel>,
    pub rbe_key: &'static str,
    pub alpha_beta: f64,
    pub scanner: String,
    pub registered: Vec<(String, String)>,
}

const RBE_PAIRS: &[(&str, &str)] = &[
    ("1", "1.0"),
    ("1.1", "1.1"),
    ("mcnamara", "McNamara 2015"),
    ("wedenberg", "Wedenberg 2013"),
    ("carabe", "Carabe 2012"),
    ("unkelbach", "Unkelbach 2016"),
];
const AB_PAIRS: &[(&str, &str)] = &[
    ("1.5", "1.5 Gy"),
    ("2", "2 Gy"),
    ("3", "3 Gy"),
    ("5", "5 Gy"),
    ("10", "10 Gy"),
];
const SCANNER_PAIRS: &[(&str, &str)] = &[
    ("default", "Default"),
    ("water", "Water"),
    ("solid", "Solid water"),
];

pub fn patient_inputs(
    root: &Path,
    session_ids: &[String],
    options: &Value,
) -> Result<PatientInputs, String> {
    let path = options.get("study").and_then(Value::as_str).unwrap_or("");
    let study = load_study(Path::new(path))?;
    let histories = pick(
        options,
        "histories",
        "10000000",
        &[
            ("1000000", "1e6"),
            ("3000000", "3e6"),
            ("10000000", "1e7"),
            ("50000000", "5e7"),
        ],
    )
    .parse::<u32>()
    .unwrap_or(10_000_000);
    let (deliveries, dropped) = deliveries(root, session_ids, &study);
    let groups = group_fractions(
        &deliveries
            .iter()
            .map(|hit| hit.matched.beam)
            .collect::<Vec<_>>(),
    );
    let mut names = vec!["Plan".into()];
    for index in 1..=groups.len() {
        names.push(index.to_string());
    }
    let segment = pick(
        options,
        "segment",
        if groups.is_empty() {
            "plan"
        } else {
            "delivered"
        },
        &[("plan", "Plan"), ("delivered", "Delivered")],
    );
    if segment == "delivered" && groups.is_empty() {
        return Err("no delivered sessions loaded - check the session data and retry".to_owned());
    }
    let sent = options.get("fraction").and_then(Value::as_str);
    let fraction = if segment == "plan" || groups.is_empty() {
        "Plan"
    } else {
        // "Plan" is the unset default, not a fraction name — an explicit name
        // the plan doesn't have must error rather than widen the export.
        match sent {
            None | Some("Plan") => "1",
            Some(name) if names.iter().any(|candidate| *candidate == name) => name,
            Some(name) => return Err(format!("the fraction {name:?} is not in the plan")),
        }
    }
    .to_owned();
    let beam_filter = match options.get("beams").and_then(Value::as_str) {
        None => None,
        Some("all") | Some("All") | Some("") | Some("0") => None,
        Some(text) => Some(
            text.parse::<usize>()
                .ok()
                .and_then(|index| index.checked_sub(1))
                .ok_or_else(|| format!("the beam {text:?} is not in the plan"))?,
        ),
    };
    // An out-of-range beam silently filters every spot — an all-zero dose
    // reads as a finished export.
    if beam_filter.is_some_and(|index| index >= study.beams.len()) {
        return Err("the selected beam is not in the plan".into());
    }
    const BUNDLED_BDLS: &[(&str, &str)] = &[
        ("un_rs", "UN + shifter"),
        ("un", "UN"),
        ("dn_rs", "DN + shifter"),
        ("dn", "DN"),
    ];
    let bdl = pick(options, "bdl", "un_rs", BUNDLED_BDLS);
    // Beam model resolution: the pick covers bundled ids; a `bdl` value
    // matching a registered label or a bare BDL file path reads that file
    // instead. Registered entries arrive as the caller's [{label, file}]
    // list in `bdls`, mirroring scanner registration.
    let bdl_entries = match options.get("bdls") {
        Some(Value::String(raw)) => serde_json::from_str::<Vec<Value>>(raw).unwrap_or_default(),
        Some(Value::Array(list)) => list.clone(),
        _ => Vec::new(),
    };
    let registered_bdls: Vec<(String, String)> = bdl_entries
        .iter()
        .filter_map(|entry| {
            let label = entry.get("label").and_then(Value::as_str)?;
            let file = entry.get("file").and_then(Value::as_str)?;
            Some((label.to_owned(), file.to_owned()))
        })
        .collect();
    let shown = text(options, "bdl", "");
    let registered_hit = registered_bdls
        .iter()
        .find(|(label, file)| *label == shown || *file == shown);
    // A bundled id OR its label ("UN + shifter") resolves to the bundled
    // model — the label must not fall through to read_to_string.
    let is_bundled = pick_in(options, "bdl", BUNDLED_BDLS).is_some();
    let custom_file = if !shown.is_empty() && !is_bundled {
        Some(
            registered_hit
                .map(|(_, file)| file.clone())
                .unwrap_or_else(|| shown.to_owned()),
        )
    } else {
        None
    };
    let (beam_model, bdl_label, bdl_digest) = match custom_file {
        None => {
            let text_src = super::beam::bdl_text(bdl);
            (
                BeamModel::parse_validated(text_src).expect("bundled BDL text validates"),
                super::beam::bdl_name(bdl).to_owned(),
                digest16(text_src.as_bytes()),
            )
        }
        Some(file) => {
            // Same capped read as BeamModel::read — a `bdl` option naming a
            // multi-GB file must error, not buffer it whole.
            let text_src = super::beam::read_bdl_text(Path::new(&file))
                .map_err(|err| format!("the beam model {shown:?}: {err}"))?;
            let model = BeamModel::parse_validated(&text_src)
                .map_err(|err| format!("the beam model {shown:?}: {err}"))?;
            let label = registered_hit
                .filter(|(_, f)| *f == file)
                .map(|(label, _)| label.clone())
                .unwrap_or_else(|| file.clone());
            (model, label, digest16(text_src.as_bytes()))
        }
    };
    // `scanners` is the caller's list of user-registered MCsquare scanner
    // folders: [{label, folder}]. A `scanner` value matching a label resolves
    // to that folder; a builtin id/label or a bare folder path work too.
    let scanner_entries = match options.get("scanners") {
        Some(Value::String(raw)) => serde_json::from_str::<Vec<Value>>(raw).unwrap_or_default(),
        Some(Value::Array(list)) => list.clone(),
        _ => Vec::new(),
    };
    let registered: Vec<(String, String)> = scanner_entries
        .iter()
        .filter_map(|entry| {
            let label = entry.get("label").and_then(Value::as_str)?;
            let folder = entry.get("folder").and_then(Value::as_str)?;
            Some((label.to_owned(), folder.to_owned()))
        })
        .collect();
    let scanner = pick_in(options, "scanner", SCANNER_PAIRS)
        .map(str::to_owned)
        .or_else(|| {
            let shown = text(options, "scanner", "");
            registered
                .iter()
                .find(|(label, folder)| label == shown || folder == shown)
                .map(|(_, folder)| folder.clone())
        })
        .or_else(|| {
            let shown = text(options, "scanner", "");
            (!shown.is_empty() && shown != "Default").then(|| shown.to_owned())
        })
        .unwrap_or_else(|| "default".to_owned());
    let calibration = CtCalibration::resolve(&scanner)?;
    let rbe_key = pick(options, "rbe", "1.1", RBE_PAIRS);
    let rbe_model = if rbe_key == "1" || rbe_key == "1.0" {
        None
    } else {
        Some(RbeModel::parse(rbe_key))
    };
    // An unlisted but physical value ("3.7") is legitimate for a continuum
    // parameter - only non-numeric or non-positive strings fall back. The
    // raw option must be read first: pick() maps every miss to a pair id (or
    // the "2" default) and every id parses as f64, so a pick-first chain
    // never reached the custom value. Labels ("10 Gy") fail the numeric
    // parse and still resolve through pick().
    let alpha_beta = options
        .get("alpha_beta")
        .and_then(Value::as_str)
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .or_else(|| {
            pick(options, "alpha_beta", "2", AB_PAIRS)
                .parse::<f64>()
                .ok()
        })
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(DEFAULT_ALPHA_BETA);
    Ok(PatientInputs {
        study,
        segment,
        fraction,
        deliveries,
        dropped,
        groups,
        names,
        beam_filter,
        bdl,
        beam_model,
        bdl_label,
        bdl_digest,
        histories,
        calibration,
        rbe_model,
        rbe_key,
        alpha_beta,
        scanner,
        registered,
    })
}

/// What one transport produced: the dose on the CT grid, the physical dose
/// when a variable RBE rewrote it, and whether the effective label applies.
pub struct Transport {
    pub ran: Option<McResult>,
    pub dose: Volume,
    pub physical: Option<Vec<f32>>,
    pub effective: bool,
}

/// Corner of the first CT voxel. Image position is that voxel's center.
fn dose_corner(center: [f32; 3], spacing: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| center[axis] - 0.5 * spacing[axis])
}

/// The GPU request one patient transport submits. A task stage drives the run
/// in slices and finishes the dose with `dose_from_result` afterwards.
pub fn patient_request(inputs: &PatientInputs) -> Result<PatientRequest, String> {
    let score_let = inputs.rbe_model.is_some_and(RbeModel::uses_let);
    let (spots, protons, beams) = records(
        &inputs.study,
        &inputs.fraction,
        &inputs.deliveries,
        &inputs.groups,
        inputs.beam_filter,
        &inputs.beam_model,
    )?;
    let (material, density) = inputs.calibration.voxels(&inputs.study.ct.hu);
    // Image position is the center of the first voxel. The kernel bins with
    // floor((x - origin) / spacing) and the picture centers voxel i at
    // origin + (i + 0.5) * spacing, so both want the corner.
    let origin_mm = dose_corner(inputs.study.ct.origin, inputs.study.ct.spacing);
    Ok(PatientRequest {
        spots,
        protons,
        beams,
        material,
        density,
        spacing_mm: inputs.study.ct.spacing,
        origin_mm,
        shape: inputs.study.ct.shape,
        histories: inputs.histories,
        seed: SEED,
        dose_to_water: true,
        score_let,
        let_water: score_let,
    })
}

/// The dose a finished transport produced: RBE weighting and the LET scoring
/// applied on top of the raw cube.
pub fn dose_from_result(inputs: &PatientInputs, ran: Option<McResult>) -> Transport {
    let nvox = inputs.study.ct.shape.iter().product();
    let origin_mm = dose_corner(inputs.study.ct.origin, inputs.study.ct.spacing);
    let mut dose = ran
        .as_ref()
        .map(|result| result.volume.clone())
        .unwrap_or(Volume {
            origin: origin_mm,
            shape: inputs.study.ct.shape,
            spacing: inputs.study.ct.spacing,
            values: vec![0.0; nvox],
        });
    let let_d = ran
        .as_ref()
        .map(|result| result.let_d.as_slice())
        .filter(|letd| letd.len() == nvox);
    // The physical dose stays for dose-weighted LETd and RBE statistics.
    let physical = match inputs.rbe_model {
        Some(model) if model.uses_let() && let_d.is_some() => Some(dose.values.clone()),
        _ => None,
    };
    match inputs.rbe_model {
        None => {}
        Some(RbeModel::Constant) => {
            for value in &mut dose.values {
                *value *= RBE_CONSTANT as f32;
            }
        }
        Some(model) => {
            if let Some(letd) = let_d {
                apply_rbe(model, &mut dose.values, letd, inputs.alpha_beta);
            }
        }
    };
    // The RBE-weighted label only applies when the weighting actually ran.
    let effective = matches!(inputs.rbe_model, Some(RbeModel::Constant))
        || (inputs.rbe_model.is_some_and(RbeModel::uses_let) && let_d.is_some());
    Transport {
        ran,
        dose,
        physical,
        effective,
    }
}

pub fn transport(inputs: &PatientInputs, mc: Option<McRunner<'_>>) -> Result<Transport, String> {
    let request = patient_request(inputs)?;
    // An Err means the transport failed — propagate it rather than painting
    // an all-zero dose that reads as "delivered nothing". None is the
    // legitimate "no runner" preview case.
    let ran = match mc {
        Some(run) => Some(run(&McJob::Patient(request.clone()))?),
        None => None,
    };
    Ok(dose_from_result(inputs, ran))
}

/// Write a finished transport's dose as an RTDOSE — the tail of
/// `scan_kit.dicom.dose.write_dose`, after the task stage ran the transport.
/// `gpu` is the caller's adapter label for provenance.
pub fn write_patient_dose(
    inputs: &PatientInputs,
    run: &Transport,
    session_ids: &[String],
    dest: &str,
    description: &str,
    gpu: &str,
) -> Result<Value, String> {
    let Some(result) = &run.ran else {
        return Err("the Monte Carlo transport did not run".into());
    };
    let provenance = provenance(inputs, result, session_ids, gpu);
    // The export is always one fraction's dose — PLAN/FRACTION are
    // course-covering types the reader divides by the fraction count.
    let summation = "FRACTION_SESSION";
    let dose_type = if run.effective {
        "EFFECTIVE"
    } else {
        "PHYSICAL"
    };
    let comment = serde_json::to_string(&provenance).unwrap_or_default();
    let path = write_rtdose(
        Path::new(dest),
        &run.dose.values,
        &inputs.study.ct,
        &inputs.study.plan_uid,
        summation,
        dose_type,
        description,
        &comment,
    )?;
    Ok(json!({
        "path": path.display().to_string(),
        "voxels": run.dose.values.len(),
        "summation": summation,
        "dose_type": dose_type,
        "provenance": provenance,
    }))
}

/// What an exported dose came from — `scan_kit.qa.analysis.provenance`.
pub fn provenance(
    inputs: &PatientInputs,
    result: &McResult,
    sessions: &[String],
    gpu: &str,
) -> Value {
    let study = &inputs.study;
    json!({
        "inputs": {
            "frame": study.frame,
            "ct_series": study.ct.series_uid,
            "ct_images": study.ct.sop_uids.len(),
            "ct_sop_digest": digest16(study.ct.sop_uids.join("\\").as_bytes()),
            "structures": study.structures_uid,
        },
        "kind": "patient",
        "engine": format!(
            "scan-kit {} GPU Monte Carlo (WebGPU port of MCsquare)",
            env!("CARGO_PKG_VERSION")
        ),
        "gpu": gpu,
        "plan": {
            "uid": study.plan_uid,
            "label": study.plan_label,
            "fractions": study.fractions,
        },
        "calibration": {
            "name": inputs.calibration.name,
            "digest": inputs.calibration.digest(),
        },
        "beam_model": {
            "name": inputs.bdl_label,
            "digest": inputs.bdl_digest,
            // Energies outside the measured table extrapolate with the edge
            // slope — physical approximation, disclosed rather than hidden.
            "extrapolated": extrapolated_energies(inputs),
        },
        "histories": result.histories,
        "seed": SEED,
        "uncertainty": result.uncertainty,
        "deliveries": sessions,
        "deliveries_dropped": inputs.dropped,
        "segment": inputs.segment,
        "fraction": inputs.fraction,
        "beams": inputs.beam_filter.map(|index| (index + 1).to_string()),
        "alpha_beta": inputs.alpha_beta,
        "dose": "dose-to-water, Gy per fraction",
        "rbe": inputs.rbe_key,
    })
}

/// Plan energies outside the beam model's measured table, for provenance.
fn extrapolated_energies(inputs: &PatientInputs) -> Vec<f32> {
    let (Some(first), Some(last)) = (
        inputs.beam_model.rows.first(),
        inputs.beam_model.rows.last(),
    ) else {
        return Vec::new();
    };
    let mut outside: Vec<f32> = inputs
        .study
        .beams
        .iter()
        .flat_map(|beam| beam.spots.iter().map(|spot| spot.energy))
        .filter(|energy| *energy < first[0] || *energy > last[0])
        .collect();
    outside.sort_by(f32::total_cmp);
    outside.dedup();
    outside
}

pub(crate) fn digest16(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(bytes);
    hash.finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
        .chars()
        .take(16)
        .collect()
}

/// The display name of the RBE model `key` selects.
pub fn rbe_label(key: &str) -> &'static str {
    RBE_PAIRS
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, label)| *label)
        .unwrap_or("1.1")
}

/// Everything the patient scene and the QA report need once the dose landed:
/// delivery matches, per-structure DVH/goals/LET, and the TPS gamma.
pub struct PatientMetrics {
    /// Delivery index and its match for the chosen fraction's group.
    pub matches: Vec<(usize, DeliveryMatch)>,
    /// Sessions that produced no usable delivery.
    pub dropped: Vec<String>,
    pub structures: Vec<StructureMetric>,
    pub gamma: Option<GammaMetric>,
}

pub struct StructureMetric {
    /// Index into `study.structures` — the label mark is `id + 1`.
    pub id: usize,
    pub name: String,
    pub mask: Vec<bool>,
    /// Half-open voxel bounds of the mask's filled region — scans restrict
    /// themselves to the box instead of walking the whole volume.
    pub lo: [usize; 3],
    pub hi: [usize; 3],
    pub dvh: Dvh,
    /// Parsed goal and its `(measured, passed)` outcome or the check error.
    pub goals: Vec<(Goal, Result<(f32, bool), String>)>,
    /// Dose-weighted LETd (keV/µm) and RBE, when the run scored LET.
    pub let_stats: Option<(f64, f64)>,
}

pub struct GammaMetric {
    /// Gamma indices on the dose grid, for the overlay.
    pub display: Volume,
    /// Passing fraction 0–100.
    pub rate: f32,
    pub passed: u32,
    pub scored: u32,
    pub dose_pct: f32,
    pub dta_mm: f32,
    pub cutoff_pct: f32,
}

/// Compute the analysis behind the scene and the QA report — `scene` renders
/// it into rows and series, the report into document sections.
pub fn metrics(inputs: &PatientInputs, run: &Transport, options: &Value) -> PatientMetrics {
    let study = &inputs.study;
    let [nx, ny, nz] = study.ct.shape;
    let nvox = nx * ny * nz;
    let dose = &run.dose;
    let mut matches = Vec::new();
    if inputs.fraction != "Plan" {
        let chosen = inputs
            .fraction
            .parse::<usize>()
            .unwrap_or(1)
            .saturating_sub(1);
        for hit in inputs.groups.get(chosen).into_iter().flatten() {
            let matched = inputs.deliveries[*hit].matched.clone();
            if inputs.beam_filter.is_none_or(|beam| matched.beam == beam) {
                matches.push((*hit, matched));
            }
        }
    }
    let dropped = inputs.dropped.clone();
    let goals_text = goal_text(options, study);
    let voxel_cc = study.ct.spacing.iter().product::<f32>() / 1000.0;
    let let_d = run
        .ran
        .as_ref()
        .map(|result| result.let_d.as_slice())
        .filter(|letd| letd.len() == nvox);
    // The histogram ceiling is structure-independent — one scan for the
    // whole loop instead of one per structure.
    let dose_peak = dose
        .values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(0.0f32, f32::max);
    let dose_hi = if dose_peak > 0.0 {
        (dose_peak * (1.0 + 1e-6)).min(f32::MAX)
    } else {
        1.0
    };
    let mut structures = Vec::new();
    for (id, structure) in study.structures.iter().enumerate() {
        if !structure_on(options, id, &structure.name) {
            continue;
        }
        let scan_kit_dicom::Mask {
            voxels: mask,
            lo,
            hi,
        } = structure_mask(study, structure);
        // An empty fill leaves hi at zero — the same skip the full scan
        // used to answer, without scanning anything.
        if hi[2] <= lo[2] {
            continue;
        }
        // The dose result lives on its own lattice — a short volume must not
        // silently truncate the curve (the LET-stat guard below agrees).
        if dose.values.len() != nvox {
            continue;
        }
        let structure_dvh = Dvh::of_in(&dose.values, &mask, voxel_cc, dose_hi, [nx, ny], lo, hi);
        // The DVH is per-fraction; the prescription is the whole course.
        // A % goal must compare against the same fraction basis.
        let rx_fx = study.prescription / study.fractions.max(1) as f32;
        let rx = rx_fx.is_finite().then_some(rx_fx);
        let goals = goals_text
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                if line.is_empty() {
                    return None;
                }
                match Goal::parse(line) {
                    Ok(goal) => structure
                        .name
                        .eq_ignore_ascii_case(&goal.roi)
                        .then_some(goal),
                    // A line that names this ROI but fails the grammar is a
                    // goal attempt — keep it so it renders fail, not absent.
                    Err(_) => line
                        .split_once(':')
                        .map(|(roi, _)| roi.trim())
                        .filter(|roi| structure.name.eq_ignore_ascii_case(roi))
                        .map(|_| Goal {
                            roi: structure.name.clone(),
                            metric: GoalMetric::Mean,
                            metric_text: line
                                .split_once(':')
                                .map(|(_, rest)| rest.trim())
                                .unwrap_or(line)
                                .to_owned(),
                            op: String::new(),
                            value: f32::NAN,
                            unit: String::new(),
                        }),
                }
            })
            .map(|goal| {
                let check = if structure_dvh.voxels() == 0.0 {
                    Err("no valid dose inside the structure".to_owned())
                } else {
                    goal.check(&structure_dvh, rx)
                };
                (goal, check)
            })
            .collect();
        // phys/dose.values index 0..nvox — a short volume would panic.
        let let_stats = if let (Some(letd), Some(phys)) = (let_d, run.physical.as_ref()) {
            if phys.len() == nvox && dose.values.len() == nvox {
                let mut dep = 0.0f64;
                let mut del = 0.0f64;
                let mut deff = 0.0f64;
                for z in lo[2]..hi[2] {
                    for y in lo[1]..hi[1] {
                        let base = z * nx * ny + y * nx;
                        for x in lo[0]..hi[0] {
                            let index = base + x;
                            if mask[index] {
                                let d = f64::from(phys[index]);
                                dep += d;
                                del += d * f64::from(letd[index]);
                                deff += f64::from(dose.values[index]);
                            }
                        }
                    }
                }
                (dep > 0.0).then_some((del / dep, deff / dep))
            } else {
                None
            }
        } else {
            None
        };
        structures.push(StructureMetric {
            id,
            name: structure.name.clone(),
            mask,
            lo,
            hi,
            dvh: structure_dvh,
            goals,
            let_stats,
        });
    }
    let gamma = run.ran.as_ref().and_then(|_| {
        // A one-beam MC dose cannot be gamma'd against the whole-plan TPS.
        if inputs.beam_filter.is_some() {
            return None;
        }
        let tps = study.tps.as_ref()?;
        // A partial-scope TPS export is a fraction of the plan's dose —
        // gamma'ing it against the whole-plan MC dose produces a plausible
        // but wrong rate. Only whole-scope summations are comparable.
        if matches!(
            tps.summation.to_ascii_uppercase().as_str(),
            "BEAM" | "BEAM_SESSION" | "BRACHY_SESSION" | "CONTROL_POINT"
        ) {
            return None;
        }
        let (dd, dta, cutoff) = gamma_criteria(options);
        // The TPS dose for one fraction, searched in the MC dose resampled to
        // its grid and expressed in the TPS dose's DoseType.
        let reference = tps_per_fraction(&tps.hu, &tps.summation, study.fractions);
        let norm = reference
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(0.0f32, f32::max);
        // A PHYSICAL TPS dose compares against the pre-RBE physical dose; the
        // constant scale only undoes the constant-RBE model, not a per-voxel
        // variable-RBE weighting.
        let physical_tps = !tps.dose_type.eq_ignore_ascii_case("effective");
        let source: &[f32] = if physical_tps {
            run.physical.as_deref().unwrap_or(&dose.values)
        } else {
            &dose.values
        };
        let scale = if physical_tps && run.physical.is_some() {
            1.0
        } else {
            (if tps.dose_type.eq_ignore_ascii_case("effective") {
                RBE_CONSTANT as f32
            } else {
                1.0
            }) / (if run.effective {
                RBE_CONSTANT as f32
            } else {
                1.0
            })
        };
        let same_grid = tps.shape == study.ct.shape
            && tps.spacing == study.ct.spacing
            && tps.origin == study.ct.origin;
        let evaluated: Vec<f32> = if same_grid {
            source.iter().map(|value| value * scale).collect()
        } else {
            resample_linear(
                source,
                study.ct.origin,
                study.ct.spacing,
                study.ct.shape,
                tps.origin,
                tps.spacing,
                tps.shape,
            )
            .into_iter()
            .map(|value| value * scale)
            .collect()
        };
        let (values, passed, scored) = gamma_index_norm(
            &reference,
            &evaluated,
            tps.shape,
            dd,
            dta,
            tps.spacing,
            cutoff,
            norm,
        );
        // Zero scored voxels is "not evaluated", not a 0% fail — the two
        // sibling gamma paths already report NaN for the same condition.
        let rate = if scored == 0 {
            f32::NAN
        } else {
            100.0 * passed as f32 / scored as f32
        };
        // The overlay draws on the dose grid; the score stays on the TPS grid.
        let display = if same_grid {
            values
        } else {
            resample_linear(
                &values,
                tps.origin,
                tps.spacing,
                tps.shape,
                study.ct.origin,
                study.ct.spacing,
                study.ct.shape,
            )
        };
        Some(GammaMetric {
            display: Volume {
                values: display,
                ..dose.clone()
            },
            rate,
            passed,
            scored,
            dose_pct: dd,
            dta_mm: dta,
            cutoff_pct: cutoff,
        })
    });
    PatientMetrics {
        matches,
        dropped,
        structures,
        gamma,
    }
}

/// Gamma table cell matching gamma_heading: unscored is "not evaluated",
/// and the percentage truncates at the TG-218 verdict boundary.
fn gamma_rate_cell(rate: f32) -> String {
    if rate.is_finite() {
        format!("{:.0}%", rate.floor())
    } else {
        "—".into()
    }
}

pub(crate) fn scene(
    root: &Path,
    session_ids: &[String],
    options: &Value,
    mc: Option<McRunner<'_>>,
) -> PlotScene {
    let inputs = match patient_inputs(root, session_ids, options) {
        Ok(inputs) => inputs,
        Err(err) => return note_scene(&err),
    };
    let run = match transport(&inputs, mc) {
        Ok(run) => run,
        Err(err) => return note_scene(&err),
    };
    let computed = metrics(&inputs, &run, options);
    let PatientInputs {
        study,
        segment,
        fraction,
        names,
        beam_filter,
        bdl,
        bdl_label,
        histories,
        rbe_model,
        rbe_key,
        alpha_beta,
        scanner,
        registered,
        ..
    } = inputs;
    let Transport {
        ran,
        dose,
        effective,
        ..
    } = run;
    let [nx, ny, nz] = study.ct.shape;
    let nvox = nx * ny * nz;
    let scan = scan_kit_core::scan_volume(&dose);
    let [cx, cy, cz] = scan.peak_at;
    let mut labels = vec![0u8; nvox];
    let mut dvh_lines = Vec::new();
    let mut rows = vec![
        vec!["Frame".into(), study.frame.clone()],
        vec!["Beams".into(), study.beams.len().to_string()],
    ];
    if let Some(result) = &ran {
        let incident = result.ledger[0];
        let left = if incident > 0.0 {
            100.0 * (result.ledger[2] + result.ledger[3]) / incident
        } else {
            0.0
        };
        rows.push(vec![
            "Uncertainty".into(),
            format!("{:.1}%", result.uncertainty * 100.0),
        ]);
        rows.push(vec!["Left grid".into(), format!("{left:.1}%")]);
    }
    for (_, matched) in &computed.matches {
        let label = format!("Beam {} delivered", matched.beam + 1);
        rows.push(vec![
            label.clone(),
            format!("{:.1} / {:.1} MU", matched.delivered_mu, matched.planned_mu),
        ]);
        rows.push(vec![
            format!("{label} unmatched"),
            matched.unmatched.to_string(),
        ]);
        rows.push(vec![
            format!("{label} energy error"),
            if matched.energy_error.is_finite() {
                format!("{:.2} MeV", matched.energy_error)
            } else {
                "n/a".into()
            },
        ]);
        rows.push(vec![
            format!("{label} position RMS"),
            if matched.position_rms.is_finite() {
                format!("{:.2} mm", matched.position_rms)
            } else {
                "n/a".into()
            },
        ]);
        let ratios: Vec<f32> = matched
            .layer_mu_ratio
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .collect();
        if !ratios.is_empty() {
            let low = ratios.iter().copied().fold(f32::INFINITY, f32::min);
            let high = ratios.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            rows.push(vec![
                format!("{label} MU ratio"),
                format!("{low:.2} – {high:.2}"),
            ]);
        }
    }
    for structure in &computed.structures {
        // ponytail: labels are u8 end-to-end (plot wire format + wasm), so a
        // study with 255+ structures shares mark 255 — still distinct from
        // background. Widening means a wire + GPU format change.
        let mark = u8::try_from(structure.id + 1).unwrap_or(u8::MAX);
        for z in structure.lo[2]..structure.hi[2] {
            for y in structure.lo[1]..structure.hi[1] {
                let base = z * nx * ny + y * nx;
                for x in structure.lo[0]..structure.hi[0] {
                    let index = base + x;
                    if structure.mask[index] && labels[index] == 0 {
                        labels[index] = mark;
                    }
                }
            }
        }
        if dose.values.len() != structure.mask.len() {
            continue;
        }
        let (edges, curve) = dvh_in(
            &dose.values,
            &structure.mask,
            16,
            [nx, ny],
            structure.lo,
            structure.hi,
        );
        let xs = edges.iter().take(curve.len()).copied().collect();
        dvh_lines.push(scan_kit_core::Series::Polyline {
            xs,
            ys: curve.clone(),
            color: MARK,
            thickness: 1.5,
        });
        for (goal, check) in &structure.goals {
            let body = match check {
                Ok((measured, pass)) => verdict(
                    *pass,
                    format!("{} {measured:.2} {}", goal.metric_text, goal.unit),
                ),
                Err(err) => format!("fail {err}"),
            };
            rows.push(vec![structure.name.clone(), body]);
        }
        rows.push(vec![
            format!("{} mean", structure.name),
            format!("{:.2} Gy", structure.dvh.mean()),
        ]);
        rows.push(vec![
            format!("{} volume", structure.name),
            format!("{:.1} cc", structure.dvh.volume_cc()),
        ]);
        if let Some((letd, rbe)) = structure.let_stats {
            rows.push(vec![
                format!("{} LETd", structure.name),
                format!("{:.2} keV/µm", letd),
            ]);
            rows.push(vec![
                format!("{} RBE", structure.name),
                format!("{:.3}", rbe),
            ]);
        }
        rows.push(vec!["DVH".into(), structure.name.clone()]);
        for (edge, volume) in edges.iter().zip(&curve) {
            rows.push(vec!["curve".into(), format!("{edge:.4},{volume:.4}")]);
        }
    }
    if dvh_lines.is_empty() {
        dvh_lines.push(crate::workspace::dvh_line(&dose));
    }
    let gamma = computed.gamma.map(|metric| {
        rows.push(vec!["Gamma".into(), gamma_rate_cell(metric.rate)]);
        (metric.display, metric.rate)
    });
    let cells = crate::workspace::cells_from(&[
        options.get("cell0").and_then(Value::as_str),
        options.get("cell1").and_then(Value::as_str),
        options.get("cell2").and_then(Value::as_str),
        options.get("cell3").and_then(Value::as_str),
    ]);
    let plots = crate::workspace::plots_from(
        [
            options.get("plot0").and_then(Value::as_str),
            options.get("plot1").and_then(Value::as_str),
        ],
        true,
    );
    let (panels, mut volume) = crate::workspace::assemble(crate::workspace::Workspace {
        dose,
        ct: study.ct.hu.clone(),
        labels,
        cursor: [cx, cy, cz],
        cells,
        plots,
        ramp: index("turbo"),
        lo: 0.0,
        hi: 0.0,
        gain: 1.0,
        opacity: 0.7,
        mode: 0,
        filter: 1,
        y_label: "Dose".into(),
        dvh: dvh_lines,
        gamma,
    });
    volume.unit = if effective {
        "Gy(RBE)".into()
    } else {
        "Gy".into()
    };
    if volume.spacing.iter().all(|mm| *mm > 0.0) {
        volume.prepared = Some(scan);
    }
    let (columns, column_weights, row_weights, row_splits) = crate::workspace::layout();
    let mut controls = vec![
        scan_kit_core::Control::plain(
            "segment",
            "Dose",
            ["Plan", "Delivered"],
            if segment == "plan" {
                "Plan"
            } else {
                "Delivered"
            },
        )
        .grouped("Study"),
        scan_kit_core::Control::plain("fraction", "Fraction", &names, fraction).grouped("Study"),
        beam_control(&study, beam_filter),
        scan_kit_core::Control::plain(
            "rbe",
            "RBE",
            RBE_PAIRS.iter().map(|(_, label)| *label),
            RBE_PAIRS
                .iter()
                .find(|(key, _)| *key == rbe_key)
                .map(|(_, label)| *label)
                .unwrap_or("1.1"),
        )
        .grouped("Study"),
        scan_kit_core::Control::plain(
            "scanner",
            "Scanner",
            SCANNER_PAIRS
                .iter()
                .map(|(_, label)| (*label).to_owned())
                .chain(registered.iter().map(|(label, _)| label.clone()))
                .collect::<Vec<_>>(),
            SCANNER_PAIRS
                .iter()
                .find(|(id, _)| *id == scanner)
                .map(|(_, label)| *label)
                .or_else(|| {
                    registered
                        .iter()
                        .find(|(_, folder)| *folder == scanner)
                        .map(|(label, _)| label.as_str())
                })
                .unwrap_or_else(|| text(options, "scanner", "Default")),
        )
        .grouped("Study"),
        scan_kit_core::Control::plain(
            "bdl",
            "Beam model",
            ["UN + shifter", "UN", "DN + shifter", "DN"],
            match bdl {
                "un" => "UN",
                "dn" => "DN",
                "dn_rs" => "DN + shifter",
                // A registered or bare-path model shows its resolved label;
                // the dropdown only carries the bundled four.
                _ if !text(options, "bdl", "").is_empty()
                    && !matches!(text(options, "bdl", ""), "un_rs") =>
                {
                    bdl_label.as_str()
                }
                _ => "UN + shifter",
            },
        )
        .grouped("Study"),
        history_control(histories),
        gamma_control(
            "dd",
            "Dose difference",
            "3",
            &[("2", "2%"), ("3", "3%"), ("5", "5%")],
            options,
        ),
        gamma_control(
            "dta",
            "Distance",
            "2",
            &[("2", "2 mm"), ("3", "3 mm")],
            options,
        ),
        gamma_control(
            "cutoff",
            "Low dose",
            "10",
            &[("5", "5%"), ("10", "10%"), ("20", "20%")],
            options,
        ),
    ];
    if rbe_model.is_some_and(RbeModel::uses_alpha_beta) {
        let at = controls.iter().position(|c| c.id == "rbe").unwrap_or(0) + 1;
        controls.insert(
            at,
            scan_kit_core::Control::plain(
                "alpha_beta",
                "(α/β)x",
                AB_PAIRS.iter().map(|(_, label)| *label),
                AB_PAIRS
                    .iter()
                    .find(|(key, _)| key.parse::<f64>() == Ok(alpha_beta))
                    .map(|(_, label)| (*label).to_owned())
                    // Custom values are accepted by patient_inputs — echo
                    // the value used, not the list default.
                    .unwrap_or_else(|| format!("{alpha_beta} Gy")),
            )
            .grouped("Study"),
        );
    }
    let goals_value = goal_text(options, &study);
    let mut goals =
        scan_kit_core::Control::plain("goals", "Goals", Vec::<&str>::new(), &goals_value);
    goals.kind = "text".into();
    controls.push(goals.grouped("Goals"));
    for (id, structure) in study.structures.iter().enumerate() {
        let on = structure_on(options, id, &structure.name);
        controls.push(
            scan_kit_core::Control::plain(
                format!("roi{id}"),
                &structure.name,
                ["On", "Off"],
                if on { "On" } else { "Off" },
            )
            .grouped("Structures")
            .checked(),
        );
    }
    for (index, cell) in cells.iter().enumerate() {
        controls.push(crate::workspace::cell_control(index, *cell));
    }
    controls.push(crate::workspace::plot_control(0, plots[0]));
    controls.push(crate::workspace::plot_control(1, plots[1]));
    PlotScene {
        title: "Volumetric".into(),
        panels,
        controls,
        table: Some(DataTable {
            columns: vec!["Item".into(), "Value".into()],
            rows,
        }),
        columns,
        column_weights,
        row_weights,
        side: 0,
        row_splits,
        volume,
    }
}

/// One measured spot snapped to its planned layer: the layer's nominal energy
/// and shifter settings, the measured isocenter-plane position, and the MU the
/// chambers counted.
#[derive(Clone)]
pub struct MatchedSpot {
    energy: f32,
    x: f32,
    y: f32,
    mu: f32,
    wet: f32,
    distance: f32,
}

/// How one delivered beam strayed from its plan, in plan terms.
#[derive(Clone)]
pub struct DeliveryMatch {
    pub beam: usize,
    spots: Vec<MatchedSpot>,
    pub planned_mu: f32,
    pub delivered_mu: f32,
    pub unmatched: usize,
    pub energy_error: f32,
    pub position_rms: f32,
    pub layer_mu_ratio: Vec<f32>,
}

pub struct Delivery {
    pub matched: DeliveryMatch,
}

const ENERGY_TOL: f32 = 0.5;

/// Association gate: a delivered spot counts as explained only when the
/// nearest planned spot in its energy layer sits within this distance.
/// Commanded positions reproduce the plan exactly and delivery accuracy is
/// sub-millimetre, while another patient's spot pattern lands tens of
/// millimetres away — the discrimination margin is wide either side of 2 mm.
const POSITION_TOL: f32 = 2.0;

/// How one session's delivered spots score against one plan beam.
pub struct AssociationScore {
    pub beam: usize,
    /// Usable delivered spots (finite position and positive MU).
    pub spots: usize,
    /// Spots a layer's energy reaches whose position lands within
    /// `POSITION_TOL` of a planned spot.
    pub explained: usize,
    /// RMS nearest-position distance over the explained spots.
    pub position_rms: f32,
}

/// Score a session's spot columns against every beam of the study — the
/// association guess. Energy snapping matches `match_delivery`, but a spot
/// only explains when its position also lands near a planned spot: a correct
/// session reproduces the plan's pattern almost exactly, and another
/// patient's plan effectively never does.
pub fn score_session(
    beams: &[scan_kit_dicom::Beam],
    energy: &[f32],
    x: &[f32],
    y: &[f32],
    mu: &[f32],
) -> Vec<AssociationScore> {
    beams
        .iter()
        .enumerate()
        .map(|(beam_index, beam)| {
            let layers = energy_layers(beam);
            let mut spots = 0usize;
            let mut explained = 0usize;
            let mut misses = Vec::new();
            for index in 0..energy.len() {
                let (mx, my, mm) = (
                    x.get(index).copied().unwrap_or(f32::NAN),
                    y.get(index).copied().unwrap_or(f32::NAN),
                    mu.get(index).copied().unwrap_or(f32::NAN),
                );
                if !(mx.is_finite() && my.is_finite() && mm.is_finite() && mm > 0.0) {
                    continue;
                }
                spots += 1;
                let Some((layer, _)) = layers
                    .iter()
                    .enumerate()
                    .map(|(layer, (e, _))| (layer, (energy[index] - e).abs()))
                    .filter(|(_, gap)| *gap <= ENERGY_TOL)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                else {
                    continue;
                };
                let nearest = layers[layer]
                    .1
                    .iter()
                    .map(|&spot| {
                        let planned = &beam.spots[spot];
                        (planned.x - mx).hypot(planned.y - my)
                    })
                    .fold(f32::INFINITY, f32::min);
                if nearest <= POSITION_TOL {
                    explained += 1;
                    misses.push(nearest);
                }
            }
            AssociationScore {
                beam: beam_index,
                spots,
                explained,
                position_rms: if misses.is_empty() {
                    f32::NAN
                } else {
                    (misses.iter().map(|d| d * d).sum::<f32>() / misses.len() as f32).sqrt()
                },
            }
        })
        .collect()
}

/// Plan spots at one nominal energy, in plan order. Control points that share
/// an energy (split or repainted layers) join one group; the measured spot
/// then finds its nearest planned spot inside it.
fn energy_layers(beam: &scan_kit_dicom::Beam) -> Vec<(f32, Vec<usize>)> {
    let mut layers: Vec<(f32, Vec<usize>)> = Vec::new();
    for (index, spot) in beam.spots.iter().enumerate() {
        match layers
            .iter_mut()
            .find(|(energy, _)| (*energy - spot.energy).abs() <= ENERGY_TOL)
        {
            Some((_, spots)) => spots.push(index),
            None => layers.push((spot.energy, vec![index])),
        }
    }
    layers
}

/// One session's spot columns in the shape matching and association both
/// consume — energy, isocenter-plane positions, delivered MU, and whether
/// chamber positions actually measured anything.
struct SpotColumns {
    energy: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    mu: Vec<f32>,
    has_ic: bool,
}

fn spot_columns(root: &Path, session: &str) -> Option<SpotColumns> {
    let table = spot_table(root, session);
    let energy = table.get("energy").cloned().unwrap_or_default();
    if energy.is_empty() {
        return None;
    }
    // Measured positions on the IC2 -> IC1 ray at the isocenter plane.
    // iso_positions falls back to the commanded plan positions when
    // the chamber columns are absent - fine for transport, but the
    // position-accuracy metric must not report a fabricated 0 mm.
    let has_ic = ["ic1_x", "ic1_y", "ic2_x", "ic2_y"].iter().all(|key| {
        table
            .get(*key)
            .is_some_and(|col| col.iter().any(|v| v.is_finite()))
    });
    let (x, y) = super::volumetric::iso_positions(&table);
    // Prefer the chamber with more finite readings — a single live
    // ic1 value must not suppress a complete ic2 column.
    let ic1 = table.get("ic1_dose").cloned().unwrap_or_default();
    let ic2 = table.get("ic2_dose").cloned().unwrap_or_default();
    // Count usable readings like pick_beam does — a column of
    // finite-but-nonpositive sentinels must not outrank a shorter
    // all-positive column.
    let n1 = ic1.iter().filter(|v| v.is_finite() && **v > 0.0).count();
    let n2 = ic2.iter().filter(|v| v.is_finite() && **v > 0.0).count();
    let mu = if n2 > n1 { ic2 } else { ic1 };
    Some(SpotColumns {
        energy,
        x,
        y,
        mu,
        has_ic,
    })
}

/// One scored session: the beam its spots best explain, and how many.
pub struct AssociationRow {
    pub session_id: String,
    /// Best-matching beam index into `study.beams`.
    pub beam: usize,
    pub explained: usize,
    pub spots: usize,
    pub position_rms: f32,
}

/// Score library sessions against the study's beams — the association
/// guess. Reads sessions in parallel; the parse dominates and scales with
/// core count. Rows come back best-first by explained count, so a correct
/// delivery (nearly every spot explained) outranks a coincidental overlap
/// of a few spots, and machine QA sessions sink to the bottom.
pub fn associate(root: &Path, study: &PatientStudy, sessions: &[String]) -> Vec<AssociationRow> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(sessions.len());
    let mut rows: Vec<AssociationRow> = if threads <= 1 {
        sessions
            .iter()
            .map(|session| score_one_session(root, study, session))
            .collect()
    } else {
        let chunk = sessions.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = sessions
                .chunks(chunk)
                .map(|group| {
                    scope.spawn(move || {
                        group
                            .iter()
                            .map(|session| score_one_session(root, study, session))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().unwrap_or_default())
                .collect()
        })
    };
    rows.sort_by(|a, b| {
        b.explained
            .cmp(&a.explained)
            .then_with(|| {
                let fa = a.explained as f32 / a.spots.max(1) as f32;
                let fb = b.explained as f32 / b.spots.max(1) as f32;
                fb.total_cmp(&fa)
            })
            .then_with(|| a.session_id.cmp(&b.session_id))
    });
    rows
}

fn score_one_session(root: &Path, study: &PatientStudy, session: &str) -> AssociationRow {
    let empty = || AssociationRow {
        session_id: session.to_owned(),
        beam: 0,
        explained: 0,
        spots: 0,
        position_rms: f32::NAN,
    };
    let Some(columns) = spot_columns(root, session) else {
        return empty();
    };
    let scores = score_session(
        &study.beams,
        &columns.energy,
        &columns.x,
        &columns.y,
        &columns.mu,
    );
    let Some(best) = scores.iter().max_by(|a, b| {
        a.explained
            .cmp(&b.explained)
            .then_with(|| a.spots.cmp(&b.spots))
    }) else {
        return empty();
    };
    AssociationRow {
        session_id: session.to_owned(),
        beam: best.beam,
        explained: best.explained,
        spots: best.spots,
        position_rms: best.position_rms,
    }
}

fn deliveries(
    root: &Path,
    sessions: &[String],
    study: &PatientStudy,
) -> (Vec<Delivery>, Vec<String>) {
    let mut out = Vec::new();
    // Sessions that can't match the plan still get disclosed — the report's
    // fraction numbering and provenance must agree about who was measured.
    let mut dropped = Vec::new();
    for session in sessions {
        let delivery = (|| {
            let columns = spot_columns(root, session)?;
            let SpotColumns {
                energy,
                x,
                y,
                mu,
                has_ic,
            } = columns;
            let beam = pick_beam(&study.beams, &energy, &mu)?;
            let mut matched = match_delivery(beam, &study.beams[beam], &energy, &x, &y, &mu);
            if !has_ic {
                matched.position_rms = f32::NAN;
            }
            Some(Delivery { matched })
        })();
        match delivery {
            Some(delivery) => out.push(delivery),
            None => dropped.push(session.clone()),
        }
    }
    (out, dropped)
}

/// The beam whose layers explain the most delivered spots (then the closest
/// total MU).
fn pick_beam(beams: &[scan_kit_dicom::Beam], energy: &[f32], mu: &[f32]) -> Option<usize> {
    // match_delivery rejects nonpositive MU — the beam pick must ignore the
    // same sentinel readings or it can prefer the wrong beam.
    let delivered_mu: f32 = mu
        .iter()
        .filter(|value| value.is_finite() && **value > 0.0)
        .copied()
        .sum();
    let mut best: Option<(usize, usize, f32)> = None;
    for (index, beam) in beams.iter().enumerate() {
        let energies = energy_layers(beam);
        let hits = energy
            .iter()
            .filter(|value| {
                energies
                    .iter()
                    .any(|(layer, _)| (**value - layer).abs() <= ENERGY_TOL)
            })
            .count();
        let planned_mu: f32 = beam.spots.iter().map(|spot| spot.mu).sum();
        let mu_gap = (planned_mu - delivered_mu).abs();
        if hits > 0
            && best.is_none_or(|(_, count, gap)| hits > count || (hits == count && mu_gap < gap))
        {
            best = Some((index, hits, mu_gap));
        }
    }
    best.map(|(index, _, _)| index)
}

/// Snap each measured spot to the plan layer nearest in energy, within
/// tolerance. A matched spot transports with the layer's nominal energy and
/// the nearest planned spot's range shifter settings; a spot no layer's energy
/// reaches within `ENERGY_TOL`, or whose measured position or MU is missing,
/// is dropped and counted as unmatched.
fn match_delivery(
    beam_index: usize,
    beam: &scan_kit_dicom::Beam,
    energy: &[f32],
    x: &[f32],
    y: &[f32],
    mu: &[f32],
) -> DeliveryMatch {
    let layers = energy_layers(beam);
    let mut delivered = vec![0.0f32; layers.len()];
    let mut spots = Vec::new();
    let mut unmatched = 0usize;
    let mut energy_error = f32::NAN;
    let mut misses = Vec::new();
    for index in 0..energy.len() {
        let (mx, my, mm) = (
            x.get(index).copied().unwrap_or(f32::NAN),
            y.get(index).copied().unwrap_or(f32::NAN),
            mu.get(index).copied().unwrap_or(f32::NAN),
        );
        let nearest = layers
            .iter()
            .enumerate()
            .map(|(layer, (e, _))| (layer, (energy[index] - e).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let usable = mx.is_finite() && my.is_finite() && mm.is_finite() && mm > 0.0;
        match nearest {
            Some((layer, gap)) if usable && gap <= ENERGY_TOL => {
                let near = layers[layer]
                    .1
                    .iter()
                    .map(|&spot| {
                        let planned = &beam.spots[spot];
                        (spot, (planned.x - mx).hypot(planned.y - my))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .expect("energy_layers only emits layers holding spots");
                misses.push(near.1);
                let planned = &beam.spots[near.0];
                spots.push(MatchedSpot {
                    energy: layers[layer].0,
                    x: mx,
                    y: my,
                    mu: mm,
                    wet: planned.wet_mm,
                    distance: planned.shifter_distance_mm,
                });
                delivered[layer] += mm;
                energy_error = if energy_error.is_nan() {
                    gap
                } else {
                    energy_error.max(gap)
                };
            }
            _ => unmatched += 1,
        }
    }
    let layer_mu_ratio = layers
        .iter()
        .enumerate()
        .map(|(layer, (_, indices))| {
            let planned: f32 = indices.iter().map(|&spot| beam.spots[spot].mu).sum();
            if delivered[layer] > 0.0 {
                delivered[layer] / planned
            } else {
                f32::NAN
            }
        })
        .collect();
    DeliveryMatch {
        beam: beam_index,
        planned_mu: beam.spots.iter().map(|spot| spot.mu).sum(),
        delivered_mu: spots.iter().map(|spot| spot.mu).sum(),
        spots,
        unmatched,
        energy_error,
        position_rms: if misses.is_empty() {
            f32::NAN
        } else {
            (misses.iter().map(|d| d * d).sum::<f32>() / misses.len() as f32).sqrt()
        },
        layer_mu_ratio,
    }
}

/// Beam deliveries in order. A beam that appears again starts the next fraction.
fn group_fractions(beams: &[usize]) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (index, beam) in beams.iter().enumerate() {
        if out
            .last()
            .is_none_or(|group| group.iter().any(|&prior| beams[prior] == *beam))
        {
            out.push(Vec::new());
        }
        out.last_mut().unwrap().push(index);
    }
    out
}

fn records(
    study: &PatientStudy,
    fraction: &str,
    deliveries: &[Delivery],
    groups: &[Vec<usize>],
    beam_filter: Option<usize>,
    model: &BeamModel,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let mut spots = Vec::new();
    let mut protons = Vec::new();
    let mut beams = Vec::new();
    for (index, beam) in study.beams.iter().enumerate() {
        // Spots index this array by study position — a skipped record would
        // shift every later beam's rotation lookup.
        let record = beam_record_model(
            model,
            beam.gantry,
            beam.couch,
            &beam.position,
            beam.isocenter,
        )?;
        beams.extend_from_slice(&record);
        if fraction == "Plan" {
            if beam_filter.is_some_and(|chosen| chosen != index) {
                continue;
            }
            for spot in &beam.spots {
                push_spot(
                    &mut spots,
                    &mut protons,
                    spot.energy,
                    spot.x,
                    spot.y,
                    spot.mu,
                    index,
                    spot.wet_mm,
                    spot.shifter_distance_mm,
                    model,
                )?;
            }
        }
    }
    if fraction != "Plan" {
        let chosen = fraction
            .parse::<usize>()
            .ok()
            .and_then(|number| number.checked_sub(1))
            .filter(|index| *index < groups.len())
            .ok_or_else(|| format!("fraction {fraction} is not a delivered fraction"))?;
        for hit in groups.get(chosen).into_iter().flatten() {
            let delivery = &deliveries[*hit];
            if beam_filter.is_some_and(|chosen| chosen != delivery.matched.beam) {
                continue;
            }
            for spot in &delivery.matched.spots {
                push_spot(
                    &mut spots,
                    &mut protons,
                    spot.energy,
                    spot.x,
                    spot.y,
                    spot.mu,
                    delivery.matched.beam,
                    spot.wet,
                    spot.distance,
                    model,
                )?;
            }
        }
    }
    Ok((spots, protons, beams))
}

fn push_spot(
    spots: &mut Vec<f32>,
    protons: &mut Vec<f32>,
    energy: f32,
    x: f32,
    y: f32,
    mu: f32,
    beam: usize,
    wet: f32,
    distance: f32,
    model: &BeamModel,
) -> Result<(), String> {
    let record = spot_record_model(model, energy, x, y, beam as f32, wet, distance)?;
    spots.extend_from_slice(&record);
    protons.push(mu * protons_per_mu_model(model, energy)?);
    Ok(())
}

fn beam_control(study: &PatientStudy, chosen: Option<usize>) -> scan_kit_core::Control {
    let mut labels = vec!["All".to_string()];
    for index in 1..=study.beams.len() {
        labels.push(index.to_string());
    }
    let value = chosen
        .map(|index| (index + 1).to_string())
        .filter(|text| labels.iter().any(|label| label == text))
        .unwrap_or_else(|| "All".into());
    let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
    scan_kit_core::Control::plain("beams", "Beams", refs, value).grouped("Study")
}

fn history_control(histories: u32) -> scan_kit_core::Control {
    const PAIRS: &[(&str, &str)] = &[
        ("1000000", "1e6"),
        ("3000000", "3e6"),
        ("10000000", "1e7"),
        ("50000000", "5e7"),
    ];
    let id = histories.to_string();
    let value = PAIRS
        .iter()
        .find(|(key, _)| *key == id)
        .map(|(_, label)| *label)
        .unwrap_or("1e7");
    scan_kit_core::Control::plain(
        "histories",
        "Histories",
        PAIRS.iter().map(|(_, label)| *label),
        value,
    )
    .grouped("Calculation")
    .radio()
    .icons(&["1e6", "3e6", "1e7", "5e7"])
}

fn note_scene(message: &str) -> PlotScene {
    PlotScene {
        title: "Volumetric".into(),
        panels: vec![Panel {
            title: message.into(),
            y_label: String::new(),
            x_label: String::new(),
            xmin: 0.0,
            xmax: 1.0,
            ymin: 0.0,
            ymax: 1.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        }],
        controls: Vec::new(),
        table: None,
        columns: 1,
        column_weights: Vec::new(),
        row_weights: Vec::new(),
        side: 0,
        row_splits: Vec::new(),
        volume: scan_kit_core::VolumeMark::default(),
    }
}

fn structure_on(options: &Value, id: usize, name: &str) -> bool {
    super::marks::flag(
        options,
        &format!("roi{id}"),
        !name.eq_ignore_ascii_case("EXTERNAL"),
    )
}

fn goal_text(options: &Value, study: &PatientStudy) -> String {
    let stored = options
        .get("goals")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if stored.is_empty() {
        default_goals(study)
    } else {
        stored.to_string()
    }
}

fn default_goals(study: &PatientStudy) -> String {
    let target = study
        .structures
        .iter()
        .find(|structure| structure.name.to_ascii_uppercase().contains("PTV"))
        .or_else(|| {
            study
                .structures
                .iter()
                .find(|structure| !structure.name.eq_ignore_ascii_case("EXTERNAL"))
        });
    match target {
        Some(structure) => format!(
            "{}: D95% >= 95%\n{}: D2% <= 107%",
            structure.name, structure.name
        ),
        None => String::new(),
    }
}

fn gamma_control(
    id: &str,
    label: &str,
    default: &'static str,
    pairs: &[(&'static str, &'static str)],
    options: &Value,
) -> scan_kit_core::Control {
    let shown = pick(options, id, default, pairs);
    let value = pairs
        .iter()
        .find(|(key, _)| *key == shown)
        .map(|(_, label)| *label)
        .unwrap_or(shown);
    let labels: Vec<&str> = pairs.iter().map(|(_, label)| *label).collect();
    scan_kit_core::Control::plain(id, label, labels, value).grouped("Gamma")
}

fn gamma_criteria(options: &Value) -> (f32, f32, f32) {
    (
        pick(options, "dd", "3", &[("2", "2%"), ("3", "3%"), ("5", "5%")])
            .parse()
            .unwrap_or(3.0),
        pick(options, "dta", "2", &[("2", "2 mm"), ("3", "3 mm")])
            .parse()
            .unwrap_or(2.0),
        pick(
            options,
            "cutoff",
            "10",
            &[("5", "5%"), ("10", "10%"), ("20", "20%")],
        )
        .parse()
        .unwrap_or(10.0),
    )
}

const DVH_BINS: usize = 4096;

/// Cumulative dose-volume histogram for one structure: `counts[i]` voxels sit
/// in `edges[i]..edges[i+1]` Gy, `voxel_cc` is one voxel's volume.
/// `scan_kit_core::dvh` restricted to the mask's filled box — same selection
/// and cumulative rules, without walking the whole volume per structure.
fn dvh_in(
    dose: &[f32],
    mask: &[bool],
    bins: usize,
    shape: [usize; 2],
    lo: [usize; 3],
    hi: [usize; 3],
) -> (Vec<f32>, Vec<f32>) {
    let [nx, ny] = shape;
    let mut selected = Vec::new();
    for z in lo[2]..hi[2] {
        for y in lo[1]..hi[1] {
            let base = z * nx * ny + y * nx;
            for x in lo[0]..hi[0] {
                let index = base + x;
                if let (Some(&value), Some(&keep)) = (dose.get(index), mask.get(index)) {
                    if keep && value.is_finite() && value >= 0.0 {
                        selected.push(value);
                    }
                }
            }
        }
    }
    let (edges, counts) = scan_kit_core::histogram(&selected, bins);
    let total = counts.iter().sum::<f32>();
    let mut cumulative = Vec::with_capacity(counts.len());
    let mut above = total;
    for count in &counts {
        cumulative.push(if total == 0.0 { 0.0 } else { above / total });
        above -= count;
    }
    (edges, cumulative)
}

pub struct Dvh {
    pub edges: Vec<f32>,
    counts: Vec<f64>,
    voxel_cc: f32,
    dmax: f32,
    dmin: f32,
}

impl Dvh {
    /// Histogram of `dose` inside `mask`, bins up to the whole-volume peak.
    /// Test-facing convenience — production scans the mask's fill box.
    #[cfg(test)]
    pub(crate) fn of(dose: &[f32], mask: &[bool], voxel_cc: f32) -> Dvh {
        // The binning loop skips non-finite voxels — the ceiling must too,
        // or an inf voxel produces NaN edges and identical curves report
        // "do not share the same dose bins".
        let peak = dose
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(0.0f32, f32::max);
        // A peak near f32::MAX overflows to +inf — that NaNs every edge
        // and every goal check. Clamp so the top bin still holds it.
        let hi = if peak > 0.0 {
            (peak * (1.0 + 1e-6)).min(f32::MAX)
        } else {
            1.0
        };
        // A whole-volume scan is the one-row box covering every voxel the
        // zip visited — shorter operands stop the count either way.
        let n = dose.len().min(mask.len());
        Self::of_in(dose, mask, voxel_cc, hi, [n, 1], [0, 0, 0], [n, 1, 1])
    }

    /// `of` restricted to the half-open voxel box — the structure's fill
    /// bounds instead of the whole volume. `shape` carries the row width and
    /// height so the box maps onto flat indices; `hi` is the precomputed
    /// whole-volume ceiling.
    pub(crate) fn of_in(
        dose: &[f32],
        mask: &[bool],
        voxel_cc: f32,
        hi: f32,
        shape: [usize; 2],
        lo: [usize; 3],
        hi_vox: [usize; 3],
    ) -> Dvh {
        let [nx, ny] = shape;
        let edges: Vec<f32> = (0..=DVH_BINS)
            .map(|i| hi * i as f32 / DVH_BINS as f32)
            .collect();
        let mut counts = vec![0.0f64; DVH_BINS];
        let mut dmax = 0.0f32;
        let mut dmin = f32::NAN;
        for z in lo[2]..hi_vox[2] {
            for y in lo[1]..hi_vox[1] {
                let base = z * nx * ny + y * nx;
                for x in lo[0]..hi_vox[0] {
                    let index = base + x;
                    let (Some(&value), Some(&keep)) = (dose.get(index), mask.get(index)) else {
                        continue;
                    };
                    if !keep || !value.is_finite() || value < 0.0 {
                        continue;
                    }
                    let bin = ((value / hi * DVH_BINS as f32) as usize).min(DVH_BINS - 1);
                    counts[bin] += 1.0;
                    dmax = dmax.max(value);
                    dmin = if dmin.is_nan() {
                        value
                    } else {
                        dmin.min(value)
                    };
                }
            }
        }
        Dvh {
            edges,
            counts,
            voxel_cc,
            dmax,
            dmin: if dmin.is_nan() { 0.0 } else { dmin },
        }
    }

    fn voxels(&self) -> f64 {
        self.counts.iter().sum()
    }

    pub fn volume_cc(&self) -> f32 {
        self.voxels() as f32 * self.voxel_cc
    }

    /// Volume fraction receiving at least `edges[i]`, one entry past the last.
    pub fn cumulative(&self) -> Vec<f32> {
        let n = (self.voxels() as f32).max(1.0);
        let mut out = vec![0.0f32; self.edges.len()];
        let mut acc = 0.0f64;
        for i in (0..self.edges.len() - 1).rev() {
            acc += self.counts[i];
            out[i] = (acc / f64::from(n)) as f32;
        }
        out
    }

    pub fn mean(&self) -> f32 {
        let n = (self.voxels() as f32).max(1.0);
        let sum: f64 = self
            .counts
            .iter()
            .enumerate()
            .map(|(i, count)| 0.5 * f64::from(self.edges[i + 1] + self.edges[i]) * count)
            .sum();
        (sum / f64::from(n)) as f32
    }

    /// D at a volume fraction (0.95 for D95%): the dose that much of the
    /// structure reaches.
    pub fn dose_at(&self, fraction: f32) -> f32 {
        if fraction <= 0.0 {
            return self.dmax;
        }
        if fraction >= 1.0 {
            return self.dmin;
        }
        dose_at_volume(&self.edges, &self.cumulative(), fraction)
    }

    pub fn dose_at_cc(&self, cc: f32) -> f32 {
        if self.volume_cc() > 0.0 {
            self.dose_at(cc / self.volume_cc())
        } else {
            0.0
        }
    }

    /// V at `dose` Gy, as a fraction of the structure.
    fn volume_at(&self, dose: f32) -> f32 {
        let curve = self.cumulative();
        let last = self.edges.len() - 1;
        if dose <= self.edges[0] {
            return curve[0];
        }
        if dose >= self.edges[last] {
            return curve[last];
        }
        let span = (self.edges[last] - self.edges[0]).max(1e-9);
        let pos = (dose - self.edges[0]) / span * last as f32;
        let i = (pos.floor() as usize).min(last - 1);
        let t = pos - i as f32;
        curve[i] + t * (curve[i + 1] - curve[i])
    }
}

/// One term of a clinical goal: `D95%`, `Dmax`, `D2cc`, `V20Gy`, `V50%`.
#[derive(Clone, Copy)]
enum GoalMetric {
    Mean,
    Max,
    Min,
    DoseAt(f32),
    DoseCc(f32),
    VolumeGy(f32),
    VolumePct(f32),
}

/// A clinical goal like `PTV: D95% >= 95%`, `Cord: Dmax < 45 Gy` or
/// `Lung: V20Gy < 30%`. Dose values in % are of the prescription; V goals in %
/// are of the structure's volume.
#[derive(Clone)]
pub struct Goal {
    pub roi: String,
    metric: GoalMetric,
    pub metric_text: String,
    pub op: String,
    pub value: f32,
    pub unit: String,
}

impl Goal {
    pub(crate) fn parse(text: &str) -> Result<Goal, String> {
        let (roi, rest) = text
            .split_once(':')
            .ok_or_else(|| format!("not a goal: {text:?}"))?;
        let rest = rest.trim();
        let boundary = rest
            .find(['<', '>'])
            .ok_or_else(|| format!("not a goal: {text:?}"))?;
        let metric_text = rest[..boundary].trim();
        let metric = parse_metric(metric_text).ok_or_else(|| format!("not a goal: {text:?}"))?;
        let rest = rest[boundary..].trim_start();
        let (op, rest) = ["<=", ">=", "<", ">"]
            .iter()
            .find_map(|op| rest.strip_prefix(op).map(|rest| (*op, rest)))
            .ok_or_else(|| format!("not a goal: {text:?}"))?;
        let rest = rest.trim_start();
        let (value, tail) = take_number(rest).ok_or_else(|| format!("not a goal: {text:?}"))?;
        let mut unit = tail.trim().to_string();
        if unit.is_empty() {
            unit = if matches!(metric, GoalMetric::VolumeGy(_) | GoalMetric::VolumePct(_)) {
                "%".into()
            } else {
                "Gy".into()
            };
        }
        let unit = match unit.to_ascii_lowercase().as_str() {
            "gy" => "Gy",
            "%" => "%",
            "cc" => "cc",
            _ => return Err(format!("not a goal: {text:?}")),
        };
        let volume = matches!(metric, GoalMetric::VolumeGy(_) | GoalMetric::VolumePct(_));
        if (volume && unit == "Gy") || (!volume && unit == "cc") {
            return Err(format!(
                "{text:?}: a {} goal can't be in {unit}",
                if volume { "volume" } else { "dose" }
            ));
        }
        Ok(Goal {
            roi: roi.trim().to_string(),
            metric,
            metric_text: metric_text.to_string(),
            op: op.to_string(),
            value,
            unit: unit.to_string(),
        })
    }

    /// The metric in the goal's own unit.
    fn measure(&self, dvh: &Dvh, rx: Option<f32>) -> Result<f32, String> {
        let need_rx = || {
            rx.filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| format!("{} needs the prescription dose", self.metric_text))
        };
        match self.metric {
            GoalMetric::VolumeGy(level) => {
                let frac = dvh.volume_at(level);
                Ok(if self.unit == "cc" {
                    frac * dvh.volume_cc()
                } else {
                    frac * 100.0
                })
            }
            GoalMetric::VolumePct(pct) => {
                let frac = dvh.volume_at(pct / 100.0 * need_rx()?);
                Ok(if self.unit == "cc" {
                    frac * dvh.volume_cc()
                } else {
                    frac * 100.0
                })
            }
            _ => {
                let gy = match self.metric {
                    GoalMetric::Mean => dvh.mean(),
                    GoalMetric::Max => dvh.dmax,
                    GoalMetric::Min => dvh.dmin,
                    GoalMetric::DoseCc(cc) => dvh.dose_at_cc(cc),
                    GoalMetric::DoseAt(fraction) => dvh.dose_at(fraction),
                    GoalMetric::VolumeGy(_) | GoalMetric::VolumePct(_) => unreachable!(),
                };
                Ok(if self.unit == "%" {
                    100.0 * gy / need_rx()?
                } else {
                    gy
                })
            }
        }
    }

    fn check(&self, dvh: &Dvh, rx: Option<f32>) -> Result<(f32, bool), String> {
        if self.op.is_empty() {
            // A line that didn't parse keeps its raw text as the verdict —
            // a measured number beside it would imply a real metric ran.
            return Err("unparseable goal".into());
        }
        let measured = self.measure(dvh, rx)?;
        Ok((measured, compare(measured, &self.op, self.value)))
    }
}

fn parse_metric(text: &str) -> Option<GoalMetric> {
    let low = text.to_ascii_lowercase();
    match low.as_str() {
        "dmean" => return Some(GoalMetric::Mean),
        "dmax" => return Some(GoalMetric::Max),
        "dmin" => return Some(GoalMetric::Min),
        _ => {}
    }
    if low.is_empty() {
        return None;
    }
    // get(..1) refuses a mid-char split — a metric starting with a
    // multi-byte char can never match d*/v* anyway.
    let kind = low.get(..1)?;
    let rest = &low[kind.len()..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(rest.len());
    let (number, unit) = rest.split_at(end);
    let level: f32 = number.parse().ok()?;
    match (kind, unit) {
        ("d", "%") => Some(GoalMetric::DoseAt(level / 100.0)),
        ("d", "cc") => Some(GoalMetric::DoseCc(level)),
        ("v", "gy") => Some(GoalMetric::VolumeGy(level)),
        ("v", "%") => Some(GoalMetric::VolumePct(level)),
        _ => None,
    }
}

/// Summation types covering every fraction (PS3.3 C.8.8.3): the dose divides
/// by the fraction count. FRACTION is the whole fraction group's delivery —
/// every fraction of the group, not one. The *_SESSION types and
/// CONTROL_POINT are per fraction already. Beam scopes are excluded from the
/// gamma comparison before this scaling applies.
const COURSE_SUMMATIONS: &[&str] = &["PLAN", "MULTI_PLAN", "PLAN_OVERVIEW", "FRACTION"];

/// The TPS dose for one fraction.
fn tps_per_fraction(dose: &[f32], summation: &str, fractions: i32) -> Vec<f32> {
    let course = COURSE_SUMMATIONS
        .iter()
        .any(|kind| kind.eq_ignore_ascii_case(summation.trim()));
    let scale = if course { fractions.max(1) as f32 } else { 1.0 };
    dose.iter().map(|value| value / scale).collect()
}

/// Weight each voxel's physical dose by the variable-RBE model's LETd response.
fn apply_rbe(model: RbeModel, dose: &mut [f32], letd: &[f32], alpha_beta: f64) {
    for (value, &let_v) in dose.iter_mut().zip(letd.iter()) {
        *value = (f64::from(*value) * rbe(model, f64::from(*value), f64::from(let_v), alpha_beta))
            as f32;
    }
}

fn dose_at_volume(edges: &[f32], curve: &[f32], fraction: f32) -> f32 {
    if curve.is_empty() {
        return 0.0;
    }
    for index in 0..curve.len().saturating_sub(1) {
        if curve[index] >= fraction && curve[index + 1] <= fraction {
            let span = (curve[index] - curve[index + 1]).max(1e-6);
            let t = (curve[index] - fraction) / span;
            return edges[index] + t * (edges[index + 1] - edges[index]);
        }
    }
    if curve[0] < fraction {
        edges[0]
    } else {
        edges[curve.len().min(edges.len()).saturating_sub(1)]
    }
}

fn take_number(text: &str) -> Option<(f32, &str)> {
    let end = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(text.len());
    let (head, rest) = text.split_at(end);
    head.parse().ok().map(|value| (value, rest))
}

fn compare(got: f32, op: &str, want: f32) -> bool {
    match op {
        ">=" => got + 1e-4 >= want,
        "<=" => got - 1e-4 <= want,
        ">" => got > want,
        "<" => got < want,
        _ => false,
    }
}

fn verdict(passed: bool, detail: String) -> String {
    format!("{} {detail}", if passed { "pass" } else { "fail" })
}

#[cfg(test)]
mod tests {
    use scan_kit_core::RbeModel;

    use super::{apply_rbe, dose_corner, group_fractions, tps_per_fraction, Dvh, Goal};

    fn association_beam() -> scan_kit_dicom::Beam {
        // Two energy layers with a spread-out spot pattern — coordinates
        // non-symmetric so a shifted or random pattern cannot accidentally
        // overlap it.
        let mut spots = Vec::new();
        for layer in 0..2 {
            let energy = 120.0 + layer as f32 * 20.0;
            for i in 0..12 {
                spots.push(scan_kit_dicom::Spot {
                    energy,
                    x: -28.0 + i as f32 * 4.7 + layer as f32 * 1.3,
                    y: -15.0 + (i % 5) as f32 * 7.1 - layer as f32 * 2.2,
                    mu: 0.02 + i as f32 * 0.001,
                    shifter: String::new(),
                    wet_mm: 0.0,
                    shifter_distance_mm: 0.0,
                    spot_size_mm: 0.0,
                });
            }
        }
        scan_kit_dicom::Beam {
            number: 1,
            name: "beam".into(),
            gantry: 90.0,
            couch: 0.0,
            isocenter: [0.0; 3],
            position: "HFS".into(),
            meterset: 1.0,
            spots,
        }
    }

    fn association_columns(
        beam: &scan_kit_dicom::Beam,
        jitter: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut energy = Vec::new();
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut mu = Vec::new();
        for (i, spot) in beam.spots.iter().enumerate() {
            energy.push(spot.energy);
            // Deterministic sub-tolerance jitter, alternating direction.
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            x.push(spot.x + sign * jitter);
            y.push(spot.y - sign * jitter * 0.5);
            mu.push(spot.mu);
        }
        (energy, x, y, mu)
    }

    // [req:SK-SFTW-042]
    #[test]
    fn a_matching_session_explains_every_spot() {
        let beam = association_beam();
        let (energy, x, y, mu) = association_columns(&beam, 0.3);
        let scores = super::score_session(&[beam], &energy, &x, &y, &mu);
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].spots, 24);
        assert_eq!(scores[0].explained, 24);
        assert!(scores[0].position_rms < 1.0);
    }

    #[test]
    fn another_patients_positions_explain_nothing() {
        let beam = association_beam();
        let (energy, _, _, mu) = association_columns(&beam, 0.0);
        // Same energies and metersets — only the position pattern differs,
        // shifted far past the gate like a different patient's plan would.
        let x: Vec<f32> = energy
            .iter()
            .enumerate()
            .map(|(i, _)| 40.0 + i as f32 * 3.0)
            .collect();
        let y: Vec<f32> = energy.iter().map(|_| 55.0).collect();
        let scores = super::score_session(&[beam], &energy, &x, &y, &mu);
        assert_eq!(scores[0].spots, 24);
        assert_eq!(scores[0].explained, 0);
    }

    #[test]
    fn wrong_energies_explain_nothing_even_at_plan_positions() {
        let beam = association_beam();
        let (mut energy, x, y, mu) = association_columns(&beam, 0.0);
        for value in &mut energy {
            *value += 5.0;
        }
        let scores = super::score_session(&[beam], &energy, &x, &y, &mu);
        assert_eq!(scores[0].explained, 0);
    }

    #[test]
    fn sentinel_spots_are_not_counted() {
        let beam = association_beam();
        let (energy, mut x, y, mut mu) = association_columns(&beam, 0.0);
        x[0] = f32::NAN;
        mu[1] = -1.0;
        let scores = super::score_session(&[beam], &energy, &x, &y, &mu);
        assert_eq!(scores[0].spots, 22);
        assert_eq!(scores[0].explained, 22);
    }

    // [req:SK-SFTW-037]
    #[test]
    fn the_scoring_picks_the_right_beam() {
        let beam = association_beam();
        // A second beam whose pattern lives nowhere near the first's.
        let mut other = association_beam();
        for spot in &mut other.spots {
            spot.x += 60.0;
        }
        let (energy, x, y, mu) = association_columns(&beam, 0.2);
        let scores = super::score_session(&[beam, other], &energy, &x, &y, &mu);
        assert_eq!(scores[0].explained, 24);
        assert_eq!(scores[1].explained, 0);
    }

    fn association_study(beam: scan_kit_dicom::Beam) -> scan_kit_dicom::PatientStudy {
        scan_kit_dicom::PatientStudy {
            frame: String::new(),
            ct: scan_kit_dicom::CtVolume {
                frame: String::new(),
                origin: [0.0; 3],
                spacing: [1.0; 3],
                shape: [2, 2, 2],
                hu: vec![0.0; 8],
                position: "HFS".into(),
                dose_type: String::new(),
                summation: String::new(),
                patient_id: String::new(),
                patient_name: String::new(),
                study_uid: String::new(),
                series_uid: String::new(),
                sop_uids: Vec::new(),
            },
            beams: vec![beam],
            fractions: 1,
            structures: Vec::new(),
            tps: None,
            prescription: f32::NAN,
            plan_uid: String::new(),
            plan_label: String::new(),
            structures_uid: String::new(),
        }
    }

    fn write_association_session(root: &std::path::Path, id: &str, rows: &[(f32, f32, f32)]) {
        let session = root.join(id);
        std::fs::create_dir_all(&session).unwrap();
        let mut map = String::from("energy,charge_req,x_position,y_position\n");
        let mut spots = String::from("ic1_total_dose_spot\n");
        for (energy, x, y) in rows {
            map.push_str(&format!("{energy},0.02,{x},{y}\n"));
            spots.push_str("0.02\n");
        }
        std::fs::write(session.join("input_map.csv"), map).unwrap();
        std::fs::write(session.join("spot_data.csv"), spots).unwrap();
    }

    // [req:SK-SFTW-042]
    #[test]
    fn associate_ranks_the_matching_session_first() {
        let beam = association_beam();
        let study = association_study(beam.clone());
        let root = std::env::temp_dir().join(format!("scan-kit-assoc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // The matching session reproduces the plan pattern with sub
        // millimetre delivery jitter.
        let matching: Vec<(f32, f32, f32)> = beam
            .spots
            .iter()
            .enumerate()
            .map(|(i, spot)| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                (spot.energy, spot.x + sign * 0.3, spot.y - sign * 0.2)
            })
            .collect();
        write_association_session(&root, "matching", &matching);
        // Another patient's pattern shares the energy ladder but none of
        // the positions.
        let foreign: Vec<(f32, f32, f32)> = beam
            .spots
            .iter()
            .enumerate()
            .map(|(i, spot)| (spot.energy, 40.0 + i as f32 * 3.0, 55.0))
            .collect();
        write_association_session(&root, "foreign", &foreign);
        // A session with no readable columns still reports a row.
        std::fs::create_dir_all(root.join("empty")).unwrap();

        let sessions = vec![
            "foreign".to_owned(),
            "matching".to_owned(),
            "empty".to_owned(),
        ];
        let rows = super::associate(&root, &study, &sessions);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].session_id, "matching");
        assert_eq!(rows[0].beam, 0);
        assert_eq!(rows[0].explained, 24);
        assert_eq!(rows[0].spots, 24);
        assert!(rows[0].position_rms < 1.0);
        // The zero-score tail order is a tiebreak detail — what matters is
        // that neither explains anything and the unreadable session still
        // reports a row.
        let tail: Vec<&str> = rows[1..]
            .iter()
            .map(|row| row.session_id.as_str())
            .collect();
        assert!(tail.contains(&"foreign"), "{tail:?}");
        assert!(tail.contains(&"empty"), "{tail:?}");
        for row in &rows[1..] {
            assert_eq!(row.explained, 0);
        }
        assert_eq!(
            rows.iter()
                .find(|row| row.session_id == "empty")
                .map(|row| row.spots),
            Some(0)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[ignore]
    fn probe_leo_metrics_breakdown() {
        use std::time::Instant;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data/dicom");
        let study_path = base.join("LEO-32");
        if !study_path.is_dir() {
            return;
        }
        let options = serde_json::json!({ "study": study_path.to_string_lossy() });
        let inputs = super::patient_inputs(&study_path, &[], &options).expect("inputs");
        let study = &inputs.study;
        let nvox: usize = study.ct.shape.iter().product();
        let dose = vec![1.0f32; nvox];
        eprintln!(
            "structures={} nvox={} contour_pts={}",
            study.structures.len(),
            nvox,
            study
                .structures
                .iter()
                .map(|st| st.contour.iter().map(Vec::len).sum::<usize>())
                .sum::<usize>()
        );
        let t_raster = Instant::now();
        let mut masks = Vec::new();
        for structure in &study.structures {
            masks.push(scan_kit_dicom::structure_mask(study, structure).voxels);
        }
        eprintln!("rasterize all: {:?}", t_raster.elapsed());
        let t_dvh = Instant::now();
        let mut total = 0.0f64;
        for mask in &masks {
            let dvh = Dvh::of(&dose, mask, 1.0);
            total += f64::from(dvh.volume_cc());
        }
        eprintln!(
            "dvh all (legacy full-scan): {:?} (total {total})",
            t_dvh.elapsed()
        );
        let run = super::transport(&inputs, None).expect("transport");
        let t_metrics = Instant::now();
        let metrics = super::metrics(&inputs, &run, &serde_json::json!({}));
        eprintln!(
            "production metrics: {:?} structures={}",
            t_metrics.elapsed(),
            metrics.structures.len()
        );
    }

    // [req:SK-SFTW-030]
    #[test]
    fn a_ct_voxel_center_is_the_dose_voxel_center() {
        let center = [10.0, -4.0, 2.5];
        let spacing = [1.0, 1.0, 2.5];
        let origin = dose_corner(center, spacing);
        let volume = scan_kit_core::Volume {
            origin,
            shape: [4, 4, 4],
            spacing,
            values: Vec::new(),
        };
        // The transport kernel bins with floor((x - origin) / spacing). A
        // point in the first half of a CT voxel used to fall in the previous
        // bin when the image position was used as that corner.
        for axis in 0..3 {
            let bin = |at: f32| ((at - origin[axis]) / spacing[axis]).floor();
            assert_eq!(bin(center[axis] - 0.25 * spacing[axis]), 0.0);
            assert_eq!(bin(center[axis] + 0.75 * spacing[axis]), 1.0);
            let at = center[axis] + 3.0 * spacing[axis];
            assert_eq!(bin(at), 3.0);
            assert!((volume.mm_of(axis, 3) - at).abs() < 1e-4);
        }
    }

    // [req:SK-SFTW-036]
    #[test]
    fn a_repeated_beam_starts_another_fraction() {
        assert_eq!(group_fractions(&[0, 1]), vec![vec![0, 1]]);
        assert_eq!(group_fractions(&[0, 0]), vec![vec![0], vec![1]]);
        assert_eq!(group_fractions(&[0, 1, 0]), vec![vec![0, 1], vec![2]]);
        // Beams 0,1,0,1,2,1: the beam-0 repeat opens fraction two, the beam-1
        // repeat inside it opens a third holding only its own delivery.
        assert_eq!(
            group_fractions(&[0, 1, 0, 1, 2, 1]),
            vec![vec![0, 1], vec![2, 3, 4], vec![5]]
        );
    }

    // [req:SK-SFTW-007]
    #[test]
    fn a_flat_dose_meets_d95_and_fails_a_tight_maximum() {
        let dose = vec![2.0; 8];
        let mask = vec![true; 8];
        let dvh = Dvh::of(&dose, &mask, 0.001);
        let check = |text: &str, rx| {
            Goal::parse(text)
                .and_then(|goal| goal.check(&dvh, rx))
                .map(|(_, pass)| pass)
        };
        assert_eq!(check("PTV: D95% >= 95%", Some(2.0)), Ok(true));
        assert_eq!(check("Cord: Dmax < 1 Gy", None), Ok(false));
        assert_eq!(check("Lung: V20Gy < 30%", None), Ok(true));
        // V just under the flat dose is the whole structure; V at it bins to the edge.
        assert_eq!(check("PTV: V1.9Gy >= 99%", None), Ok(true));
        assert_eq!(check("PTV: V2Gy >= 99%", None), Ok(false));
        // Percent metrics read the prescription, cc metrics read the volume.
        assert_eq!(check("PTV: Dmean >= 99%", Some(2.0)), Ok(true));
        assert_eq!(check("PTV: Dmean >= 60 Gy", Some(2.0)), Ok(false));
        let (got, _) = Goal::parse("PTV: V1.9Gy >= 0.008 cc")
            .unwrap()
            .check(&dvh, None)
            .unwrap();
        assert!((got - 0.008).abs() < 1e-6, "{got}");
        // A % goal without a prescription reports the missing input.
        assert!(Goal::parse("PTV: D95% >= 95%")
            .unwrap()
            .check(&dvh, None)
            .is_err());
        // The grammar's own rules: unit mismatches and malformed lines.
        assert!(Goal::parse("PTV: V20Gy < 30 Gy").is_err());
        assert!(Goal::parse("PTV: Dmax < 45 cc").is_err());
        assert!(Goal::parse("no goal here").is_err());
    }

    #[test]
    fn a_non_ascii_metric_does_not_panic() {
        // Goals are user-editable text — a metric starting with a
        // multi-byte char panicked on split_at(1) and unwound through
        // the scene render. It must fail the grammar instead.
        assert!(Goal::parse("PTV: Δ95% >= 95%").is_err());
        assert!(Goal::parse("PTV: µ5% >= 95%").is_err());
    }

    #[test]
    fn a_course_summation_divides_by_the_fractions() {
        let dose = vec![30.0f32; 4];
        // Course-scope summations divide. C.8.8.3: FRACTION is the entire
        // fraction group's delivery (all its fractions), FRACTION_SESSION is
        // one session, and BEAM is a sub-scope excluded upstream of gamma.
        assert_eq!(tps_per_fraction(&dose, "PLAN", 30), vec![1.0; 4]);
        assert_eq!(tps_per_fraction(&dose, "MULTI_PLAN", 30), vec![1.0; 4]);
        assert_eq!(tps_per_fraction(&dose, "FRACTION", 30), vec![1.0; 4]);
        assert_eq!(tps_per_fraction(&dose, "BEAM", 30), dose);
        assert_eq!(tps_per_fraction(&dose, "FRACTION_SESSION", 30), dose);
        assert_eq!(tps_per_fraction(&dose, "", 30), dose);
    }

    // [req:SK-SFTW-026]
    #[test]
    fn a_beam_pick_outside_the_plan_errors_instead_of_exporting_zeros() {
        let root = std::env::temp_dir().join(format!("scan-kit-beams-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        scan_kit_dicom::write_water_study(&root).unwrap();
        let one_beam = |beams: &str| {
            super::patient_inputs(
                &root,
                &[],
                &serde_json::json!({"study": root.to_string_lossy(), "beams": beams}),
            )
        };
        assert!(one_beam("1").is_ok());
        assert!(one_beam("0").is_ok());
        assert!(one_beam("2").is_err());
        assert!(one_beam("99").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn bundled_beam_model_labels_resolve_like_their_ids() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-bdl-labels-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        scan_kit_dicom::write_water_study(&root).unwrap();
        for label in ["UN + shifter", "UN", "DN + shifter", "DN"] {
            let result = super::patient_inputs(
                &root,
                &[],
                &serde_json::json!({
                    "study": root.to_string_lossy(),
                    "bdl": label,
                }),
            );
            assert!(
                result.is_ok(),
                "bundled label {label:?} must not read as a file: {:?}",
                result.err()
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-024]
    #[test]
    fn a_custom_alpha_beta_reaches_the_inputs() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-ab-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        scan_kit_dicom::write_water_study(&root).unwrap();
        let alpha_beta = |raw: &str| {
            super::patient_inputs(
                &root,
                &[],
                &serde_json::json!({
                    "study": root.to_string_lossy(),
                    "alpha_beta": raw,
                }),
            )
            .map(|inputs| inputs.alpha_beta)
        };
        // An unlisted physical value must survive — pick() maps every miss
        // to a pair id and every id parses as f64, so a pick-first chain
        // silently rewrote custom values to the "2" default.
        assert_eq!(alpha_beta("3.7"), Ok(3.7));
        assert_eq!(alpha_beta(" 3.7 "), Ok(3.7));
        // Pair ids, labels, and junk keep their fallbacks.
        assert_eq!(alpha_beta("5"), Ok(5.0));
        assert_eq!(alpha_beta("10 Gy"), Ok(10.0));
        assert_eq!(
            alpha_beta("nonsense"),
            Ok(scan_kit_core::DEFAULT_ALPHA_BETA)
        );
        assert_eq!(alpha_beta("-3"), Ok(scan_kit_core::DEFAULT_ALPHA_BETA));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_gamma_cell_truncates_and_marks_unscored() {
        assert_eq!(super::gamma_rate_cell(f32::NAN), "—");
        assert_eq!(super::gamma_rate_cell(94.9), "94%");
        assert_eq!(super::gamma_rate_cell(95.0), "95%");
        assert_eq!(super::gamma_rate_cell(89.9), "89%");
    }

    // [req:SK-SFTW-040]
    #[test]
    fn a_custom_beam_model_with_zero_protons_per_mu_is_rejected() {
        // A bare-path BDL must pass the same physics invariants as the
        // registered-file path; zero ProtonsMU otherwise yields silent zero dose.
        let root = std::env::temp_dir().join(format!(
            "scan-kit-bad-bdl-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        scan_kit_dicom::write_water_study(&root).unwrap();
        let row = |energy: &str| format!("{energy} 1 1 0 1 0 0 0 0 0 0 1 0 0 0 0 0 0");
        let text = format!(
            "Nozzle exit to Isocenter distance
100
SMX to Isocenter distance
50
SMY to Isocenter distance
50
Beam parameters
2
h
{}
{}
",
            row("100"),
            row("200")
        );
        let file = root.join("bad-bdl.txt");
        std::fs::write(&file, text).unwrap();
        let err = match super::patient_inputs(
            &root,
            &[],
            &serde_json::json!({
                "study": root.to_string_lossy(),
                "bdl": file.to_string_lossy(),
            }),
        ) {
            Ok(_) => panic!("a zero-ProtonsMU custom BDL must not run"),
            Err(err) => err,
        };
        assert!(err.contains("ProtonsMU"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-040]
    #[test]
    fn an_oversized_custom_beam_model_is_rejected_not_buffered() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-bdlcap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        scan_kit_dicom::write_water_study(&root).unwrap();
        let file = root.join("huge-bdl.txt");
        // One byte past the shared cap — the read must refuse instead of
        // buffering whatever a user-picked path points at.
        std::fs::write(&file, vec![b'#'; (crate::beam::MAX_BDL_BYTES + 1) as usize]).unwrap();
        let err = super::patient_inputs(
            &root,
            &[],
            &serde_json::json!({
                "study": root.to_string_lossy(),
                "bdl": file.to_string_lossy(),
            }),
        )
        .err()
        .expect("an over-cap BDL must not parse");
        assert!(err.contains("expands past"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_failed_transport_propagates_instead_of_painting_zeros() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-transporterr-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        scan_kit_dicom::write_water_study(&root).unwrap();
        let inputs = super::patient_inputs(
            &root,
            &[],
            &serde_json::json!({"study": root.to_string_lossy()}),
        )
        .unwrap();
        let err = super::transport(&inputs, Some(&|_| Err("gpu gone".into())))
            .map(|_| ())
            .expect_err("a runner Err must surface");
        assert!(err.contains("gpu gone"), "{err}");
        // None is the legitimate preview path — no runner, no error.
        assert!(super::transport(&inputs, None).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-024]
    #[test]
    fn a_variable_model_weights_each_voxel_by_its_let() {
        let mut dose = vec![2.0f32, 2.0, 0.0];
        apply_rbe(RbeModel::McNamara, &mut dose, &[2.0, 8.0, 0.0], 2.0);
        // 2 Gy at LETd 2 is near the clinical constant; LETd 8 is hotter.
        assert!(dose[0] > 2.0 && dose[0] < 3.0, "{}", dose[0]);
        assert!(dose[1] > dose[0]);
        // Zero dose takes RBEmax but stays zero.
        assert_eq!(dose[2], 0.0);
    }

    fn plan_spot(energy: f32, x: f32, y: f32, mu: f32) -> scan_kit_dicom::Spot {
        scan_kit_dicom::Spot {
            energy,
            x,
            y,
            mu,
            shifter: String::new(),
            wet_mm: 0.0,
            shifter_distance_mm: 0.0,
            spot_size_mm: 0.0,
        }
    }

    fn plan_beam(spots: Vec<scan_kit_dicom::Spot>) -> scan_kit_dicom::Beam {
        scan_kit_dicom::Beam {
            number: 1,
            name: "beam".into(),
            gantry: 0.0,
            couch: 0.0,
            isocenter: [0.0; 3],
            position: "HFS".into(),
            meterset: spots.iter().map(|spot| spot.mu).sum(),
            spots,
        }
    }

    // Two layers: three spots at 100 MeV, two at 150.
    fn plan() -> scan_kit_dicom::Beam {
        plan_beam(vec![
            plan_spot(100.0, -10.0, 0.0, 1.0),
            plan_spot(100.0, 0.0, 0.0, 1.0),
            plan_spot(100.0, 10.0, 0.0, 1.0),
            plan_spot(150.0, -5.0, 5.0, 2.0),
            plan_spot(150.0, 5.0, 5.0, 2.0),
        ])
    }

    // [req:SK-SFTW-008]
    #[test]
    fn an_exact_delivery_matches_every_layer() {
        let beam = plan();
        let energy: Vec<f32> = beam.spots.iter().map(|spot| spot.energy).collect();
        let x: Vec<f32> = beam.spots.iter().map(|spot| spot.x).collect();
        let y: Vec<f32> = beam.spots.iter().map(|spot| spot.y).collect();
        let mu: Vec<f32> = beam.spots.iter().map(|spot| spot.mu).collect();
        let matched = super::match_delivery(0, &beam, &energy, &x, &y, &mu);
        assert_eq!(matched.unmatched, 0);
        assert_eq!(matched.position_rms, 0.0);
        assert_eq!(matched.energy_error, 0.0);
        assert!(matched.layer_mu_ratio.iter().all(|r| *r == 1.0));
        assert_eq!(matched.spots.len(), 5);
        assert_eq!(matched.delivered_mu, matched.planned_mu);
        // Matched spots carry the layer's nominal energy, not the measured one.
        assert!(matched
            .spots
            .iter()
            .map(|spot| spot.energy)
            .eq([100.0, 100.0, 100.0, 150.0, 150.0]));
    }

    // [req:SK-SFTW-008]
    #[test]
    fn a_shifted_delivery_reports_its_errors() {
        let beam = plan();
        let mut energy: Vec<f32> = beam.spots.iter().map(|spot| spot.energy).collect();
        let mut x: Vec<f32> = beam.spots.iter().map(|spot| spot.x).collect();
        let y: Vec<f32> = beam.spots.iter().map(|spot| spot.y).collect();
        let mut mu: Vec<f32> = beam.spots.iter().map(|spot| spot.mu).collect();
        for i in 0..3 {
            energy[i] += 0.2;
            x[i] += 2.0;
            mu[i] *= 1.05;
        }
        for i in 3..5 {
            x[i] += 2.0;
        }
        // A stray spot no layer reaches within 0.5 MeV.
        energy.push(60.0);
        x.push(0.0);
        let mut y = y;
        y.push(0.0);
        mu.push(1.0);
        let matched = super::match_delivery(0, &beam, &energy, &x, &y, &mu);
        assert_eq!(matched.unmatched, 1);
        assert!((matched.energy_error - 0.2).abs() < 1e-4);
        assert!((matched.position_rms - 2.0).abs() < 1e-6);
        assert!((matched.layer_mu_ratio[0] - 1.05).abs() < 1e-4);
        assert!(matched.layer_mu_ratio[1..].iter().all(|r| *r == 1.0));
    }

    // [req:SK-SFTW-008]
    #[test]
    fn a_spot_with_no_measured_mu_is_unmatched() {
        let beam = plan();
        let energy: Vec<f32> = beam.spots.iter().map(|spot| spot.energy).collect();
        let x: Vec<f32> = beam.spots.iter().map(|spot| spot.x).collect();
        let y: Vec<f32> = beam.spots.iter().map(|spot| spot.y).collect();
        let mut mu: Vec<f32> = beam.spots.iter().map(|spot| spot.mu).collect();
        mu[0] = 0.0;
        let matched = super::match_delivery(0, &beam, &energy, &x, &y, &mu);
        assert_eq!(matched.unmatched, 1);
        assert!((matched.layer_mu_ratio[0] - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn the_closer_mu_breaks_a_beam_tie() {
        // Two beams share layer energies; the delivered MU sits nearer beam 1's plan.
        let a = plan_beam(vec![plan_spot(100.0, 0.0, 0.0, 1.0)]);
        let b = plan_beam(vec![plan_spot(100.0, 0.0, 0.0, 4.0)]);
        assert_eq!(super::pick_beam(&[a, b], &[100.0], &[3.5]), Some(1));
    }

    #[test]
    fn a_fraction_session_dose_is_not_divided_by_the_fraction_count() {
        // The export labels per-fraction doses FRACTION_SESSION — a course
        // type here would silently shrink the dose 30x on re-import.
        assert_eq!(
            tps_per_fraction(&[30.0, 60.0], "FRACTION_SESSION", 30),
            vec![30.0, 60.0]
        );
        assert_eq!(tps_per_fraction(&[30.0], "PLAN", 30), vec![1.0]);
    }
}
