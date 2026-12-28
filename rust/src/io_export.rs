use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use chrono::Local;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};

use crate::models::{FitResult, ModelKind};
use crate::processing::{gibbs_helmholtz, BaselineMethod, ProcessedData};
use crate::readers::{RawScan, SignalUnit, TempUnit};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayCurve {
    pub name: String,
    pub y_unit_label: String,
    pub temp_c: Vec<f64>,
    pub y: Vec<f64>,
    pub visible: bool,
    pub y_offset: f64,
    pub color_idx: usize,
    #[serde(default)]
    pub mw_kda: Option<f64>,
    #[serde(default)]
    pub conc_mg_ml: Option<f64>,
    #[serde(default)]
    pub cell_volume_ul: Option<f64>,
    #[serde(default)]
    pub rate_c_min: Option<f64>,
    #[serde(default)]
    pub comment: String,
}

/// Self-contained pre-analysis DSC project (`.dscproj`, gzipped JSON).
/// Embeds raw scans, overlay curves, and experimental metadata without requiring
/// original `.dsc`/`.csc` files on disk or storing analysis results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DscProjectFile {
    pub version: String,
    pub sample_scans: Vec<RawScan>,
    pub sample_idx: usize,
    pub buffer_scans: Vec<RawScan>,
    pub buffer_idx: usize,
    pub use_sample_scan_as_buffer: bool,
    pub buffer_from_sample_idx: usize,
    pub sample_temp_unit: TempUnit,
    pub sample_signal_unit: SignalUnit,
    pub mw_kda: String,
    pub vol_ml: String,
    pub conc_mg_ml: String,
    pub rate_c_min: String,
    pub num_residues: String,
    pub q_water: String,
    #[serde(default)]
    pub overlay_curves: Vec<OverlayCurve>,
}

fn sanitize_scan_for_json(scan: &mut RawScan) {
    let finite_or_zero = |v: &mut [f64]| {
        for x in v.iter_mut() {
            if !x.is_finite() {
                *x = 0.0;
            }
        }
    };
    if scan.pressure_atm.iter().all(|v| !v.is_finite()) {
        scan.pressure_atm.clear();
    } else {
        finite_or_zero(&mut scan.pressure_atm);
    }
    if scan.time_s.iter().all(|v| !v.is_finite()) {
        scan.time_s.clear();
    } else {
        finite_or_zero(&mut scan.time_s);
    }
    finite_or_zero(&mut scan.temp_c);
    finite_or_zero(&mut scan.signal);
}

pub fn save_dsc_project(path: &Path, proj: &DscProjectFile) -> Result<(), String> {
    let mut clean = proj.clone();
    for s in &mut clean.sample_scans {
        sanitize_scan_for_json(s);
    }
    for s in &mut clean.buffer_scans {
        sanitize_scan_for_json(s);
    }
    for c in &mut clean.overlay_curves {
        for x in &mut c.temp_c {
            if !x.is_finite() {
                *x = 0.0;
            }
        }
        for y in &mut c.y {
            if !y.is_finite() {
                *y = 0.0;
            }
        }
        if !c.y_offset.is_finite() {
            c.y_offset = 0.0;
        }
    }
    let f = File::create(path).map_err(|e| e.to_string())?;
    let mut enc = GzEncoder::new(BufWriter::new(f), Compression::fast());
    serde_json::to_writer(&mut enc, &clean).map_err(|e| e.to_string())?;
    enc.finish().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn load_dsc_project(path: &Path) -> Result<DscProjectFile, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let mut dec = GzDecoder::new(f);
    let mut text = String::new();
    dec.read_to_string(&mut text)
        .map_err(|e| format!("Invalid .dscproj archive: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("Invalid .dscproj JSON: {e}"))
}

pub fn save_overlay_csv(path: &Path, curves: &[OverlayCurve]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    writeln!(w, "Curve,Temp [C],Signal,Offset,Signal+Offset,Unit").map_err(|e| e.to_string())?;
    for c in curves.iter().filter(|c| c.visible) {
        let cname = csv_escape(&c.name);
        let unit = csv_escape(&c.y_unit_label);
        for (&t, &y) in c.temp_c.iter().zip(c.y.iter()) {
            writeln!(
                w,
                "{cname},{t:.6},{y:.6},{:.6},{:.6},{unit}",
                c.y_offset,
                y + c.y_offset
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedResultRow {
    pub label: String,
    pub model: String,
    pub tm_c: f64,
    pub dh_cal_kj: f64,
    pub dh_vh_kj: f64,
    pub cu_ratio: f64,
    pub delta_cp_kj: f64,
    pub delta_s_tm_j: f64,
    pub r_squared: f64,
    pub rmse: f64,
    pub params_summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionState {
    pub version: String,
    pub sample_path: Option<String>,
    pub sample_scan_idx: usize,
    pub buffer_path: Option<String>,
    pub buffer_scan_idx: usize,
    pub use_sample_scan_as_buffer: bool,
    pub sample_temp_unit: TempUnit,
    pub sample_signal_unit: SignalUnit,
    pub mw_kda: String,
    pub vol_ml: String,
    pub conc_mg_ml: String,
    pub rate_c_min: String,
    pub num_residues: String,
    pub q_water: String,
    pub t_min: String,
    pub t_max: String,
    pub baseline_method: BaselineMethod,
    pub pre_t1: String,
    pub pre_t2: String,
    pub post_t1: String,
    pub post_t2: String,
    pub sg_window: String,
    pub excl_enabled: bool,
    pub excl_t1: String,
    pub excl_t2: String,
    pub model_kind: ModelKind,
    pub fast_fit: bool,
    pub results_table: Vec<SavedResultRow>,
}

pub fn save_session(path: &Path, state: &SessionState) -> Result<(), String> {
    let json = serde_json::to_string_pretty(state).map_err(|e| e.to_string())?;
    fs::write(path, json).map_err(|e| e.to_string())
}

pub fn load_session(path: &Path) -> Result<SessionState, String> {
    let content = fs::read_to_string(path).map_err(|e| e.to_string())?;
    serde_json::from_str(&content).map_err(|e| format!("Invalid session JSON: {e}"))
}

pub fn csv_escape(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn save_full_report(
    base_path: &Path,
    sample_label: &str,
    sample_path: &str,
    buffer_label: Option<&str>,
    processed: &ProcessedData,
    fit: Option<&FitResult>,
    mw_kda: f64,
    vol_ml: f64,
    conc_mg_ml: f64,
    rate_c_min: f64,
) -> Result<(), String> {
    let stem = base_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dsc_report");
    let parent = base_path.parent().unwrap_or_else(|| Path::new("."));
    let prefix = parent.join(stem);
    let p_str = prefix.to_string_lossy();

    // 1. Summary CSV
    {
        let f = File::create(format!("{p_str}_Summary.csv")).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        writeln!(w, "Key,Value").map_err(|e| e.to_string())?;
        writeln!(w, "Software,DSC Toolbox 2.2.0").map_err(|e| e.to_string())?;
        writeln!(w, "Date,{}", Local::now().format("%Y-%m-%d %H:%M:%S"))
            .map_err(|e| e.to_string())?;
        writeln!(w, "Sample,{}", csv_escape(sample_label)).map_err(|e| e.to_string())?;
        writeln!(w, "Sample path,{}", csv_escape(sample_path)).map_err(|e| e.to_string())?;
        writeln!(w, "Buffer,{}", csv_escape(buffer_label.unwrap_or("None")))
            .map_err(|e| e.to_string())?;
        writeln!(w, "MW [kDa],{mw_kda:.4}").map_err(|e| e.to_string())?;
        writeln!(w, "Cell volume [mL],{vol_ml:.4}").map_err(|e| e.to_string())?;
        writeln!(w, "Concentration [mg/mL],{conc_mg_ml:.4}").map_err(|e| e.to_string())?;
        writeln!(w, "Scan rate [C/min],{rate_c_min:.4}").map_err(|e| e.to_string())?;

        let th = &processed.thermo;
        writeln!(w, "Tm [C],{:.4}", th.tm_c).map_err(|e| e.to_string())?;
        writeln!(w, "Cp_ex max [J/(mol*K)],{:.2}", th.cp_max_j_molk).map_err(|e| e.to_string())?;
        writeln!(w, "dH_cal [kJ/mol],{:.4}", th.delta_h_cal_j_mol / 1000.0)
            .map_err(|e| e.to_string())?;
        writeln!(w, "dH_vH [kJ/mol],{:.4}", th.delta_h_vh_j_mol / 1000.0)
            .map_err(|e| e.to_string())?;
        writeln!(w, "CU (dH_vH / dH_cal),{:.4}", th.cooperativity_ratio)
            .map_err(|e| e.to_string())?;
        writeln!(w, "dCp [kJ/(mol*K)],{:.4}", th.delta_cp_j_molk / 1000.0)
            .map_err(|e| e.to_string())?;
        writeln!(w, "dS(Tm) [J/(mol*K)],{:.4}", th.delta_s_tm_j_molk)
            .map_err(|e| e.to_string())?;
        if let Some(tc) = th.t_cold_c {
            writeln!(w, "T_cold estimate [C],{tc:.2}").map_err(|e| e.to_string())?;
        }

        if let Some(fr) = fit {
            writeln!(w, ",").map_err(|e| e.to_string())?;
            writeln!(w, "Model,{}", csv_escape(fr.kind.label())).map_err(|e| e.to_string())?;
            writeln!(w, "R^2,{:.6}", fr.r_squared).map_err(|e| e.to_string())?;
            writeln!(w, "RMSE [J/(mol*K)],{:.2}", fr.rmse).map_err(|e| e.to_string())?;
            writeln!(w, "Reduced chi^2,{:.4}", fr.reduced_chi2).map_err(|e| e.to_string())?;
            writeln!(w, "Points used in fit,{}", fr.n_points_used).map_err(|e| e.to_string())?;
            for i in 0..fr.params.len() {
                let se_str = fr.std_errors[i]
                    .map(|v| format!("{v:.6}"))
                    .unwrap_or_else(|| "n/a".into());
                writeln!(
                    w,
                    "{},{} +/- {}",
                    csv_escape(&fr.param_names[i]),
                    format!("{:.6}", fr.params[i]),
                    se_str
                )
                .map_err(|e| e.to_string())?;
            }
        }
    }

    // 2. Curves CSV
    {
        let f = File::create(format!("{p_str}_Curves.csv")).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        let mut hdr = vec![
            "Temp [C]".to_string(),
            "Cp_molar [J/(mol*K)]".to_string(),
            "Baseline [J/(mol*K)]".to_string(),
            "Cp_excess [J/(mol*K)]".to_string(),
        ];
        if let Some(fr) = fit {
            hdr.push("Fit [J/(mol*K)]".to_string());
            hdr.push("Residual [J/(mol*K)]".to_string());
            for (name, _) in &fr.components_full {
                hdr.push(csv_escape(name));
            }
        }
        hdr.push("dG [kJ/mol]".to_string());
        writeln!(w, "{}", hdr.join(",")).map_err(|e| e.to_string())?;

        let th = &processed.thermo;
        for i in 0..processed.temp_cp.len() {
            let t = processed.temp_cp[i];
            let mut row = vec![
                format!("{t:.6}"),
                format!("{:.4}", processed.cp_molar[i]),
                format!("{:.4}", processed.baseline[i]),
                format!("{:.4}", processed.cp_excess[i]),
            ];
            if let Some(fr) = fit {
                row.push(format!("{:.4}", fr.curve_full[i]));
                row.push(format!("{:.4}", fr.residuals_full[i]));
                for (_, comp) in &fr.components_full {
                    row.push(format!("{:.4}", comp[i]));
                }
            }
            let dg = gibbs_helmholtz(t, th.tm_c, th.delta_h_cal_j_mol, th.delta_cp_j_molk) / 1000.0;
            row.push(format!("{dg:.4}"));
            writeln!(w, "{}", row.join(",")).map_err(|e| e.to_string())?;
        }
    }

    Ok(())
}

pub fn save_results_table(path: &Path, rows: &[SavedResultRow]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "Label,Model,Tm [C],dH_cal [kJ/mol],dH_vH [kJ/mol],CU,dCp [kJ/(mol*K)],dS(Tm) [J/(mol*K)],R^2,RMSE,Parameters"
    )
    .map_err(|e| e.to_string())?;
    for r in rows {
        writeln!(
            w,
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.6},{:.2},{}",
            csv_escape(&r.label),
            csv_escape(&r.model),
            r.tm_c,
            r.dh_cal_kj,
            r.dh_vh_kj,
            r.cu_ratio,
            r.delta_cp_kj,
            r.delta_s_tm_j,
            r.r_squared,
            r.rmse,
            csv_escape(&r.params_summary)
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dscproj_round_trip_handles_nan_ascii_metadata() {
        let scan = RawScan {
            label: "ASCII scan".into(),
            source_path: "sample.csv".into(),
            step_index: 0,
            is_heating: true,
            rate_c_min: Some(1.0),
            lower_temp: Some(20.0),
            upper_temp: Some(90.0),
            cell_volume_ul: Some(299.0),
            conc_mg_ml: Some(2.0),
            mol_weight_kda: Some(14.307),
            comment: "test".into(),
            temp_c: vec![20.0, 50.0, 90.0],
            signal: vec![0.1, 1.5, 0.2],
            pressure_atm: vec![f64::NAN, f64::NAN, f64::NAN],
            time_s: vec![f64::NAN, f64::NAN, f64::NAN],
            default_unit: SignalUnit::MicroWatt,
        };
        let proj = DscProjectFile {
            version: "2.2.0".into(),
            sample_scans: vec![scan],
            sample_idx: 0,
            buffer_scans: Vec::new(),
            buffer_idx: 0,
            use_sample_scan_as_buffer: false,
            buffer_from_sample_idx: 0,
            sample_temp_unit: TempUnit::Celsius,
            sample_signal_unit: SignalUnit::MicroWatt,
            mw_kda: "14.307".into(),
            vol_ml: "0.299".into(),
            conc_mg_ml: "2.0".into(),
            rate_c_min: "1.0".into(),
            num_residues: "129".into(),
            q_water: "16.0".into(),
            overlay_curves: vec![OverlayCurve {
                name: "Buffer 1".into(),
                y_unit_label: "µW".into(),
                temp_c: vec![20.0, 50.0],
                y: vec![0.0, 0.1],
                visible: true,
                y_offset: 0.5,
                color_idx: 0,
                mw_kda: None,
                conc_mg_ml: None,
                cell_volume_ul: Some(299.0),
                rate_c_min: Some(1.0),
                comment: String::new(),
            }],
        };
        let tmp = std::env::temp_dir().join("dsc_toolbox_roundtrip_test.dscproj");
        save_dsc_project(&tmp, &proj).expect("save .dscproj");
        let loaded = load_dsc_project(&tmp).expect("load .dscproj");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.sample_scans.len(), 1);
        assert!(loaded.sample_scans[0].pressure_atm.is_empty());
        assert!(loaded.sample_scans[0].time_s.is_empty());
        assert_eq!(loaded.overlay_curves.len(), 1);
        assert_eq!(loaded.overlay_curves[0].cell_volume_ul, Some(299.0));
        assert!((loaded.overlay_curves[0].y_offset - 0.5).abs() < 1e-12);
    }
}
