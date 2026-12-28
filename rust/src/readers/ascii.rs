use std::fs;
use std::path::Path;

use super::{sanitize_and_sort_asc, RawScan, SignalUnit, TempUnit};

pub fn read_ascii_scan(
    path: &Path,
    temp_unit: TempUnit,
    signal_unit: SignalUnit,
) -> Result<RawScan, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read file '{}': {e}", path.display()))?;

    let mut t_raw = Vec::new();
    let mut s_raw = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('"') {
            continue;
        }
        let parts: Vec<&str> = if trimmed.contains(';') {
            trimmed.split(';').collect()
        } else if trimmed.contains('\t') {
            trimmed.split('\t').collect()
        } else if trimmed.contains(',') {
            trimmed.split(',').collect()
        } else {
            trimmed.split_whitespace().collect()
        };
        if parts.len() < 2 {
            continue;
        }
        let x_str = parts[0].trim().replace(',', ".");
        let y_str = parts[1].trim().replace(',', ".");
        if let (Ok(xv), Ok(yv)) = (x_str.parse::<f64>(), y_str.parse::<f64>()) {
            let tc = match temp_unit {
                TempUnit::Celsius => xv,
                TempUnit::Kelvin => xv - 273.15,
            };
            t_raw.push(tc);
            s_raw.push(yv);
        }
    }

    if t_raw.len() < 2 {
        return Err(format!(
            "File '{}' does not contain valid numeric (Temperature, Signal) pairs.",
            path.display()
        ));
    }

    let is_heating = t_raw.last().unwrap_or(&0.0) >= t_raw.first().unwrap_or(&0.0);
    let (temp_c, signal, pressure_atm, time_s) = sanitize_and_sort_asc(&t_raw, &s_raw, &[], &[]);
    let lo = temp_c.first().copied();
    let hi = temp_c.last().copied();
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scan")
        .to_string();

    Ok(RawScan {
        label: name,
        source_path: path.to_string_lossy().into_owned(),
        step_index: 0,
        is_heating,
        rate_c_min: None,
        lower_temp: lo,
        upper_temp: hi,
        cell_volume_ul: None,
        conc_mg_ml: None,
        mol_weight_kda: None,
        comment: String::new(),
        temp_c,
        signal,
        pressure_atm,
        time_s,
        default_unit: signal_unit,
    })
}
