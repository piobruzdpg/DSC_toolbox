use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use chrono::Local;
use serde::{Deserialize, Serialize};

use crate::models::{FitResult, ModelKind};
use crate::processing::{gibbs_helmholtz, BaselineMethod, ProcessedData};
use crate::readers::{SignalUnit, TempUnit};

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
        writeln!(w, "Software,DSC Toolbox 2.0.3").map_err(|e| e.to_string())?;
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
