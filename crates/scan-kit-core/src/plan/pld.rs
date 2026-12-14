use super::ImportSpot;

pub fn parse_pld(text: &str, beam_size: f64) -> Result<Vec<ImportSpot>, String> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.is_empty() {
        return Err("PLD file is empty".into());
    }
    let header = parse_beam_header(lines[0])?;
    let mut spots = Vec::new();
    let mut plan_index = 0i32;
    let mut energy = None;
    let mut pending: Vec<(f64, f64, f64)> = Vec::new();
    let mut seen: std::collections::HashMap<(u64, u64), usize> = std::collections::HashMap::new();
    let flush = |energy: &Option<f64>,
                 pending: &mut Vec<(f64, f64, f64)>,
                 spots: &mut Vec<ImportSpot>,
                 plan_index: &mut i32|
     -> Result<(), String> {
        let Some(energy) = *energy else {
            return Ok(());
        };
        for (x, y, weight) in pending.drain(..) {
            // Divide before multiplying: weight is a fraction of cumulative,
            // so the ratio stays in [0, 1] and the product cannot overflow
            // when the true charge is representable. No operand order is
            // exact for every f64 extreme — a subnormal weight over a huge
            // cumulative still underflows the ratio — so a positive weight
            // whose charge computation failed is rejected, never skipped.
            let charge = if weight <= 0.0 || header.cumulative <= 0.0 {
                0.0
            } else {
                weight / header.cumulative * header.total_mu
            };
            if weight > 0.0
                && header.cumulative > 0.0
                && header.total_mu > 0.0
                && !(charge.is_finite() && charge > 0.0)
            {
                return Err(format!(
                    "PLD element weight {weight} of cumulative {} MU scaled to an unrepresentable charge",
                    header.cumulative
                ));
            }
            if !(charge.is_finite() && charge > 0.0) {
                continue;
            }
            spots.push(ImportSpot {
                x,
                y,
                energy,
                charge,
                beam_size,
                plan_index: *plan_index,
            });
            *plan_index += 1;
        }
        Ok(())
    };
    for line in &lines[1..] {
        if line.starts_with("Layer,") {
            flush(&energy, &mut pending, &mut spots, &mut plan_index)?;
            seen.clear();
            energy = Some(parse_layer_header(line)?.0);
            continue;
        }
        if !line.starts_with("Element,") {
            return Err(format!("Unexpected PLD line: {line:?}"));
        }
        if energy.is_none() {
            return Err("PLD Element line found before any Layer header".into());
        }
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 4 {
            return Err(format!("Invalid PLD element line: {line:?}"));
        }
        let x = parse_pld_float(parts[1], "element X position")?;
        let y = parse_pld_float(parts[2], "element Y position")?;
        let weight = parse_pld_float(parts[3], "element meterset weight")?;
        // Zero is a legitimate no-dose row, but a negative meterset weight is
        // corrupt input, not an instruction — same rule the DICOM reader applies.
        if weight < 0.0 {
            return Err(format!(
                "PLD element meterset weight must not be negative: {line:?}"
            ));
        }
        // Linear find is O(n^2) over a layer of unique positions. +0.0 and -0.0
        // are the same physical coordinate, so canonicalize before keying on bits.
        let canonical = |value: f64| if value == 0.0 { 0.0 } else { value };
        let key = (canonical(x).to_bits(), canonical(y).to_bits());
        if let Some(&slot) = seen.get(&key) {
            pending[slot].2 += weight;
        } else {
            seen.insert(key, pending.len());
            pending.push((x, y, weight));
        }
    }
    flush(&energy, &mut pending, &mut spots, &mut plan_index)?;
    seen.clear();
    if energy.is_none() {
        return Err("PLD file contains no Layer headers".into());
    }
    if spots.is_empty() {
        return Err("No planned spots with positive MU found in PLD plan".into());
    }
    Ok(spots)
}

pub(super) struct BeamHeader {
    total_mu: f64,
    cumulative: f64,
}

pub(super) fn parse_beam_header(line: &str) -> Result<BeamHeader, String> {
    let mut parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.first().copied() != Some("Beam") {
        return Err("PLD file must start with a Beam header line".into());
    }
    // A trailing comma leaves empty tokens that would shift the tail
    // anchors — the MU fields anchor on the last three real fields.
    while parts.last().is_some_and(|part| part.is_empty()) {
        parts.pop();
    }
    if parts.len() < 10 {
        return Err("PLD Beam header is missing required fields".into());
    }
    // The format defines total MU, cumulative weight, and layer count as the
    // last three fields — fixed indices misread any variant with extra
    // metadata columns. The count is the anchor's keystone and must be an
    // integer: appended columns fail loudly here instead of silently
    // scaling every spot's charge by a shifted ratio.
    // ponytail: a numeric column appended after the count still parses as a
    // count — cross-checking it against the Layer lines would close that,
    // but hand-written PLDs can carry a sloppy count.
    if parts[parts.len() - 1].parse::<u64>().is_err() {
        return Err("PLD Beam header layer count must be an integer".into());
    }
    let total_mu = parse_pld_float(parts[parts.len() - 3], "beam total MU")?;
    let cumulative = parse_pld_float(parts[parts.len() - 2], "cumulative meterset weight")?;
    if !total_mu.is_finite() || !cumulative.is_finite() || total_mu <= 0.0 || cumulative <= 0.0 {
        return Err("PLD beam total MU and cumulative meterset weight must be positive".into());
    }
    Ok(BeamHeader {
        total_mu,
        cumulative,
    })
}

pub(super) fn parse_layer_header(line: &str) -> Result<(f64,), String> {
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.first().copied() != Some("Layer") {
        return Err("Expected a Layer header line".into());
    }
    if parts.len() < 5 {
        return Err("PLD Layer header is missing required fields".into());
    }
    let energy = parse_pld_float(parts[2], "layer energy")?;
    // Same bound the DICOM writer enforces - a hand-edited PLD is a trust
    // boundary too.
    if !energy.is_finite() || energy <= 0.0 || energy > 330.0 {
        return Err("PLD layer energy must be greater than 0 and at most 330 MeV".into());
    }
    Ok((energy,))
}

pub(super) fn parse_pld_float(value: &str, label: &str) -> Result<f64, String> {
    let number: f64 = value
        .parse()
        .map_err(|_| format!("Invalid {label}: {value:?}"))?;
    if !number.is_finite() {
        return Err(format!("Invalid {label}: {value:?}"));
    }
    Ok(number)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pld(total_mu: &str, cumulative: &str, elements: &str) -> String {
        format!(
            "Beam,meta,meta,meta,meta,meta,meta,{total_mu},{cumulative},1
Layer,Spot1,100,10,4
{elements}"
        )
    }

    // [req:SK-SFTW-043]
    #[test]
    fn charge_scales_without_overflowing_the_intermediate() {
        // weight == cumulative == total means the true charge is exactly the
        // representable 1e308; multiplying before dividing overflows to inf.
        let text = pld("1e308", "1e308", "Element,0,0,1e308");
        let spots = parse_pld(&text, 4.0).unwrap();
        assert_eq!(spots.len(), 1);
        assert_eq!(spots[0].charge, 1e308);
    }

    #[test]
    fn an_unrepresentable_positive_charge_is_rejected_not_skipped() {
        // weight/cumulative underflows to zero even though the true charge
        // (5e-324) is representable — no operand order is exact here, so the
        // import must fail loudly rather than drop the spot silently.
        let text = pld("1e308", "1e308", "Element,0,0,5e-324");
        let error = parse_pld(&text, 4.0).unwrap_err();
        assert!(error.contains("unrepresentable"), "{error}");
    }

    #[test]
    fn a_negative_element_weight_is_rejected() {
        let text = pld("10", "5", "Element,0,0,-1");
        let error = parse_pld(&text, 4.0).unwrap_err();
        assert!(error.contains("negative"), "{error}");
    }

    #[test]
    fn signed_zeros_consolidate_to_one_position() {
        let text = pld(
            "10",
            "5",
            "Element,0,0,2
Element,-0,0,3",
        );
        let spots = parse_pld(&text, 4.0).unwrap();
        assert_eq!(spots.len(), 1);
        assert_eq!(spots[0].charge, 10.0);
    }

    #[test]
    fn a_trailing_comma_does_not_shift_the_beam_mu_anchors() {
        // A dangling comma leaves an empty last token; the anchors must
        // still land on total MU and cumulative weight — not the layer
        // count. weight 5 of cumulative 5 is the whole 10 MU.
        for suffix in [",", ",,"] {
            let text = format!(
                "Beam,meta,meta,meta,meta,meta,meta,10,5,1{suffix}\nLayer,Spot1,100,10,4\nElement,0,0,5"
            );
            let spots = parse_pld(&text, 4.0).unwrap();
            assert_eq!(spots.len(), 1);
            assert_eq!(spots[0].charge, 10.0);
        }
        // Appended text after the count fails loudly rather than scaling
        // every spot by a shifted ratio.
        let bad =
            "Beam,meta,meta,meta,meta,meta,meta,10,5,1,extra\nLayer,Spot1,100,10,4\nElement,0,0,5";
        assert!(parse_pld(bad, 4.0).is_err());
    }
}
