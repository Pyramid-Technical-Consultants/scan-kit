//! Extend MCsquare's per-element ICRU nuclear data files past their 250 MeV
//! boundary, so beams up to 300 MeV nominal (plus energy-spread tail) transport
//! with nuclear physics instead of silently dropping it. Methodology and its
//! justification live in `docs/software/nuclear-data-extension.md` — read it
//! before changing the extrapolation rules.
//!
//! Writes a full mirror of `third_party/MCsquare/Materials` to
//! `third_party/mcsquare-extended/Materials` with the two ICRU files per
//! element extended. Everything else copies byte-for-byte, so the mirror is a
//! drop-in `Materials` directory for a stock MCsquare build (goldens) and for
//! `build-mc-tables` (the GPU pack). Run from the repo root:
//!
//! ```text
//! cargo run -p scan-kit-io --bin extend-mc-nuclear
//! ```

use std::fs;
use std::path::Path;

/// Extension grid points past the 250 MeV data boundary (MeV).
/// 5 MeV spacing — the original grid cadence near the boundary, so both
/// implementations' row-sampling interpolation behaves the same way in the
/// extension as it does in the measured region.
const EXTEND_TO: [f64; 16] = [
    255.0, 260.0, 265.0, 270.0, 275.0, 280.0, 285.0, 290.0, 295.0, 300.0, 305.0, 310.0, 315.0,
    320.0, 325.0, 330.0,
];
/// Recoil energy fraction never extrapolates below this floor.
const RECOIL_FLOOR: f64 = 0.005;

/// Non-comment tokens per line, `#` stripping trailing comments — same
/// convention as build-mc-tables.
fn tokens(text: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') {
            continue;
        }
        let body = line.split('#').next().unwrap_or("");
        let parts: Vec<String> = body.split_whitespace().map(str::to_string).collect();
        if !parts.is_empty() {
            out.push(parts);
        }
    }
    out
}

/// A missing field is a truncated table, not a panic.
fn field<'a>(t: &'a [String], i: usize) -> Result<&'a str, String> {
    t.get(i)
        .map(String::as_str)
        .ok_or_else(|| "truncated table".to_string())
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).or_else(|_| {
        let bytes = fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
        Ok::<String, String>(bytes.iter().map(|&b| b as char).collect())
    })
}

/// Least-squares linear extrapolation of the last `n` points, clamped so the
/// result never crosses below `floor` or changes sign versus the last value.
fn continue_linear(xs: &[f64], ys: &[f64], n: usize, x_new: f64, floor: f64) -> f64 {
    let start = xs.len().saturating_sub(n);
    let (xs, ys) = (&xs[start..], &ys[start..]);
    let (sx, sy, sxx, sxy) = xs
        .iter()
        .zip(ys)
        .fold((0.0, 0.0, 0.0, 0.0), |(sx, sy, sxx, sxy), (&x, &y)| {
            (sx + x, sy + y, sxx + x * x, sxy + x * y)
        });
    let m = xs.len() as f64;
    let denom = m * sxx - sx * sx;
    let last = *ys.last().unwrap_or(&0.0);
    if denom.abs() < 1e-12 {
        return last.max(floor);
    }
    let slope = (m * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / m;
    let v = slope * x_new + intercept;
    // A sign flip is an extrapolation artifact, not physics — hold the floor.
    if last >= 0.0 {
        v.max(floor)
    } else {
        v
    }
}

struct ElasticBlock {
    energy: f64,
    sigma: f64,
    /// 36 rows of (angle, value), shape-only downstream.
    angles: Vec<(f64, f64)>,
}

fn parse_elastic(text: &str) -> Result<Vec<ElasticBlock>, String> {
    let lines = tokens(text);
    let mut blocks: Vec<ElasticBlock> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        match lines[i][0].as_str() {
            "Energy" => blocks.push(ElasticBlock {
                energy: field(&lines[i], 1)?
                    .parse()
                    .map_err(|_| "bad Energy")?,
                sigma: 0.0,
                angles: Vec::new(),
            }),
            "Cross_section" => {
                if let Some(b) = blocks.last_mut() {
                    b.sigma = field(&lines[i], 1)?
                        .parse()
                        .map_err(|_| "bad Cross_section")?;
                }
            }
            "Differential_cross_section" => {
                if let Some(b) = blocks.last_mut() {
                    for k in 1..=36 {
                        let row = lines
                            .get(i + k)
                            .ok_or_else(|| "truncated elastic table".to_string())?;
                        b.angles.push((
                            field(row, 0)?.parse().map_err(|_| "bad angle")?,
                            field(row, 1)?
                                .parse()
                                .map_err(|_| "bad angle value")?,
                        ));
                    }
                    i += 36;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if blocks.len() < 2 {
        return Err("elastic table needs at least 2 energy rows".into());
    }
    Ok(blocks)
}

fn render_elastic(blocks: &[ElasticBlock]) -> String {
    let mut out = String::new();
    for b in blocks {
        out.push_str(&format!(
            "Energy {} \t\t\t# in MeV \nCross_section {:.6} \t\t# in barn\n\nDifferential_cross_section \t# in deg and b/sr\n",
            fmt_energy(b.energy),
            b.sigma
        ));
        for (angle, value) in &b.angles {
            out.push_str(&format!("{angle:.0} {value:.6}\n"));
        }
        out.push('\n');
    }
    out
}

/// Energy values print as integers when integral (the files' own style).
fn fmt_energy(e: f64) -> String {
    if e.fract() == 0.0 {
        format!("{}", e as i64)
    } else {
        format!("{e}")
    }
}

struct SpectrumRow {
    energy: f64,
    intensity: f64,
    angular: [f64; 13],
}

struct InelasticBlock {
    energy: f64,
    sigma: f64,
    mult: [f64; 3],
    recoil: f64,
    /// Per species: rows of the spectrum table.
    spectra: [Vec<SpectrumRow>; 3],
}

const SPECIES: [&str; 3] = ["proton", "deuteron", "alpha"];

fn parse_inelastic(text: &str) -> Result<Vec<InelasticBlock>, String> {
    let lines = tokens(text);
    let mut blocks: Vec<InelasticBlock> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let t = &lines[i];
        match t[0].as_str() {
            "Energy" => blocks.push(InelasticBlock {
                energy: field(t, 1)?.parse().map_err(|_| "bad Energy")?,
                sigma: 0.0,
                mult: [0.0; 3],
                recoil: 0.0,
                spectra: [Vec::new(), Vec::new(), Vec::new()],
            }),
            "Cross_section" => {
                if let Some(b) = blocks.last_mut() {
                    b.sigma = field(t, 1)?
                        .parse()
                        .map_err(|_| "bad Cross_section")?;
                }
            }
            "Multiplicity" => {
                if let Some(b) = blocks.last_mut() {
                    if let Some(s) = SPECIES
                        .iter()
                        .position(|&x| x == t.get(1).map_or("", String::as_str))
                    {
                        b.mult[s] = field(t, 2)?
                            .parse()
                            .map_err(|_| "bad Multiplicity")?;
                    }
                }
            }
            "Energy_fraction_recoils" => {
                if let Some(b) = blocks.last_mut() {
                    b.recoil = field(t, 1)?
                        .parse()
                        .map_err(|_| "bad recoil")?;
                }
            }
            "Differential_cross_section" => {
                let s = SPECIES
                    .iter()
                    .position(|&x| x == t.get(1).map_or("", String::as_str))
                    .ok_or_else(|| format!("unknown species in {t:?}"))?;
                let n: usize = field(t, 2)?.parse().map_err(|_| "bad row count")?;
                let mut rows = Vec::with_capacity(n);
                for r in 0..n {
                    let row = lines
                        .get(i + 1 + r)
                        .ok_or_else(|| "truncated inelastic table".to_string())?;
                    let mut angular = [0.0f64; 13];
                    for k in 0..13 {
                        angular[k] = field(row, 2 + k)?
                            .parse()
                            .map_err(|_| "bad angular value")?;
                    }
                    rows.push(SpectrumRow {
                        energy: field(row, 0)?
                            .parse()
                            .map_err(|_| "bad row energy")?,
                        intensity: field(row, 1)?
                            .parse()
                            .map_err(|_| "bad row intensity")?,
                        angular,
                    });
                }
                i += n;
                if let Some(b) = blocks.last_mut() {
                    b.spectra[s] = rows;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if blocks.len() < 2 {
        return Err("inelastic table needs at least 2 energy rows".into());
    }
    Ok(blocks)
}

fn render_inelastic(blocks: &[InelasticBlock]) -> String {
    let mut out = String::new();
    for b in blocks {
        out.push_str(&format!(
            "Energy {} \t\t\t# in MeV \nCross_section {:.6} \t\t# in barn\n\n",
            fmt_energy(b.energy),
            b.sigma
        ));
        for (s, name) in SPECIES.iter().enumerate() {
            out.push_str(&format!("Multiplicity {name} {:.6}\n", b.mult[s]));
            out.push_str(&format!(
                "Differential_cross_section {name} {} \t # Secondary particule & Nbr of rows (Energies) \n",
                b.spectra[s].len()
            ));
            out.push_str("# \t Energy(MeV)\t Int.(b/MeV)\t0°\t10°\t20°\t30°\t40°\t50°\t60°\t70°\t90°\t110°\t130°\t150°\t180°\t(b/MeV.Sr)\n");
            for row in &b.spectra[s] {
                out.push_str(&format!("\t {:.4} \t {:.4e}", row.energy, row.intensity));
                for a in row.angular {
                    out.push_str(&format!("\t{:.1e}", a));
                }
                out.push('\n');
            }
            out.push('\n');
        }
        out.push_str(&format!("Energy_fraction_recoils {:.6}\n\n", b.recoil));
        out.push_str("#################################################################################################################################################\n\n");
    }
    out
}

fn main() -> Result<(), String> {
    let mut dir = std::env::current_dir().map_err(|e| e.to_string())?;
    let root = loop {
        if dir.join("third_party/MCsquare/Materials").is_dir() {
            break dir.clone();
        }
        if !dir.pop() {
            return Err("missing third_party/MCsquare; run: git submodule update --init".into());
        }
    };
    let src = root.join("third_party/MCsquare/Materials");
    let dst = root.join("third_party/mcsquare-extended/Materials");
    let mut extended_count = 0usize;
    // Root-level files (list.dat and friends) copy as-is — the mirror only
    // rewrites the per-element ICRU tables.
    for entry in fs::read_dir(&src).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_file() {
            fs::create_dir_all(&dst).map_err(|e| format!("{dst:?}: {e}"))?;
            fs::copy(&path, dst.join(path.file_name().unwrap()))
                .map_err(|e| format!("copy {path:?}: {e}"))?;
        }
    }
    for entry in fs::read_dir(&src).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if !path.is_dir() {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let out_dir = dst.join(&name);
        fs::create_dir_all(&out_dir).map_err(|e| format!("{out_dir:?}: {e}"))?;
        // Copy every file byte-for-byte; the two ICRU files are overwritten
        // with the extended render below when present.
        for file in fs::read_dir(&path).map_err(|e| e.to_string())? {
            let file = file.map_err(|e| e.to_string())?.path();
            if file.is_file() {
                let target = out_dir.join(file.file_name().unwrap());
                fs::copy(&file, &target).map_err(|e| format!("copy {file:?}: {e}"))?;
            }
        }
        let elastic_path = path.join("ICRU_Nuclear_elastic.dat");
        let inelastic_path = path.join("ICRU_Nuclear_inelastic.dat");
        if !elastic_path.is_file() || !inelastic_path.is_file() {
            continue;
        }

        // Elastic: sigma continues the final slope, angular shapes copy the
        // last point verbatim (downstream they normalize to a shape-only CDF).
        let elastic = parse_elastic(&read_text(&elastic_path)?)
            .map_err(|e| format!("{name} elastic: {e}"))?;
        let (es, xs): (Vec<f64>, Vec<f64>) = elastic.iter().map(|b| (b.energy, b.sigma)).unzip();
        let last_angles = elastic.last().unwrap().angles.clone();
        let e_max = *es.last().unwrap();
        let mut new_elastic = Vec::new();
        for &e_new in EXTEND_TO.iter().filter(|&&e| e > e_max) {
            new_elastic.push(ElasticBlock {
                energy: e_new,
                sigma: continue_linear(&es, &xs, 3, e_new, 0.0),
                angles: last_angles.clone(),
            });
        }

        // Inelastic: sigma and multiplicities continue their trends, spectra
        // scale kinematically — energy axis by f, intensities by 1/f so the
        // integral is conserved.
        let inelastic = parse_inelastic(&read_text(&inelastic_path)?)
            .map_err(|e| format!("{name} inelastic: {e}"))?;
        let ie: Vec<f64> = inelastic.iter().map(|b| b.energy).collect();
        let ixs: Vec<f64> = inelastic.iter().map(|b| b.sigma).collect();
        let recoils: Vec<f64> = inelastic.iter().map(|b| b.recoil).collect();
        let mults: [Vec<f64>; 3] = [
            inelastic.iter().map(|b| b.mult[0]).collect(),
            inelastic.iter().map(|b| b.mult[1]).collect(),
            inelastic.iter().map(|b| b.mult[2]).collect(),
        ];
        let last_e = *ie.last().unwrap();
        let last_block = inelastic.last().unwrap();
        let mut extended_inelastic = Vec::new();
        for &e_new in EXTEND_TO.iter().filter(|&&e| e > last_e) {
            let f = e_new / last_e;
            let mut spectra: [Vec<SpectrumRow>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for s in 0..3 {
                for row in &last_block.spectra[s] {
                    let mut angular = [0.0f64; 13];
                    for k in 0..13 {
                        angular[k] = row.angular[k] / f;
                    }
                    spectra[s].push(SpectrumRow {
                        energy: row.energy * f,
                        intensity: row.intensity / f,
                        angular,
                    });
                }
            }
            extended_inelastic.push(InelasticBlock {
                energy: e_new,
                sigma: continue_linear(&ie, &ixs, 3, e_new, 0.0),
                mult: [
                    continue_linear(&ie, &mults[0], 5, e_new, 0.0),
                    continue_linear(&ie, &mults[1], 5, e_new, 0.0),
                    continue_linear(&ie, &mults[2], 5, e_new, 0.0),
                ],
                recoil: continue_linear(&ie, &recoils, 5, e_new, RECOIL_FLOOR),
                spectra,
            });
        }
        // The file keeps its original blocks verbatim; extended blocks append.
        let mut out = read_text(&inelastic_path)?;
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&render_inelastic(&extended_inelastic));
        fs::write(out_dir.join("ICRU_Nuclear_inelastic.dat"), out)
            .map_err(|e| format!("write inelastic {name}: {e}"))?;

        // Same verbatim-then-append structure for elastic.
        let mut out = read_text(&elastic_path)?;
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&render_elastic(&new_elastic));
        fs::write(out_dir.join("ICRU_Nuclear_elastic.dat"), out)
            .map_err(|e| format!("write elastic {name}: {e}"))?;
        extended_count += 1;
    }
    if extended_count == 0 {
        return Err("no elements with ICRU nuclear files found".into());
    }
    println!("extended {extended_count} elements into {}", dst.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_tables_error_instead_of_panicking() {
        // Each of these panicked on index-out-of-bounds before `field`.
        assert!(parse_elastic("Energy 100\nCross_section\nEnergy 200\n").is_err());
        assert!(parse_elastic("Energy 100\nDifferential_cross_section\n1.0\n").is_err());
        assert!(parse_inelastic("Energy 100\nMultiplicity proton\n").is_err());
        assert!(parse_inelastic("Energy 100\nDifferential_cross_section\n").is_err());
        assert!(
            parse_inelastic("Energy 100\nDifferential_cross_section proton 1\n1.0 1.0\n")
                .is_err()
        );
    }
}
