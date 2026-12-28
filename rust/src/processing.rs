use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::readers::{RawScan, SignalUnit};

pub const R_SI: f64 = 8.314_462_618; // J / (mol·K)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BaselineMethod {
    MinimumShift,
    Linear,
    SigmoidalProgress,
}

impl BaselineMethod {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        self.label_i18n(crate::i18n::Lang::En)
    }

    pub fn label_i18n(self, lang: crate::i18n::Lang) -> &'static str {
        match (lang, self) {
            (crate::i18n::Lang::En, BaselineMethod::MinimumShift) => "Minimum shift (Y − min)",
            (crate::i18n::Lang::En, BaselineMethod::Linear) => "Linear (pre -> post)",
            (crate::i18n::Lang::En, BaselineMethod::SigmoidalProgress) => "Sigmoidal progress (ΔCp)",
            (crate::i18n::Lang::Pl, BaselineMethod::MinimumShift) => "Przesunięcie minimum (Y − min)",
            (crate::i18n::Lang::Pl, BaselineMethod::Linear) => "Liniowa (pre -> post)",
            (crate::i18n::Lang::Pl, BaselineMethod::SigmoidalProgress) => "Sigmoidalna postępowa (ΔCp)",
        }
    }

    pub const ALL: [BaselineMethod; 3] = [
        BaselineMethod::MinimumShift,
        BaselineMethod::Linear,
        BaselineMethod::SigmoidalProgress,
    ];
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermoSummary {
    pub tm_c: f64,
    pub cp_max_j_molk: f64,
    pub delta_h_cal_j_mol: f64,
    pub delta_h_vh_j_mol: f64,
    pub cooperativity_ratio: f64, // ΔH_vH / ΔH_cal
    pub delta_cp_j_molk: f64,     // Cp_D(Tm) - Cp_N(Tm), signed!
    pub delta_s_tm_j_molk: f64,   // ΔH_cal / Tm_K
    pub t_cold_c: Option<f64>,    // Estimated cold denaturation T (if ΔCp > 0)
}

#[derive(Debug, Clone)]
pub struct ProcessedData {
    pub temp_sub: Vec<f64>,
    pub sig_sub: Vec<f64>,
    pub temp_cp: Vec<f64>,
    pub cp_molar: Vec<f64>,
    pub baseline: Vec<f64>,
    pub cp_excess: Vec<f64>,
    pub pre_line: Vec<f64>,
    pub post_line: Vec<f64>,
    pub thermo: ThermoSummary,
}

/// Largest-Triangle-Three-Buckets (LTTB) downsampling for responsive 60 FPS plotting
/// while faithfully preserving sharp calorimetric peaks even for 100k+ point scans.
pub fn downsample_lttb(x: &[f64], y: &[f64], max_points: usize) -> Vec<[f64; 2]> {
    let n = x.len().min(y.len());
    if n == 0 {
        return Vec::new();
    }
    if max_points < 3 || n <= max_points {
        return (0..n).map(|i| [x[i], y[i]]).collect();
    }

    let mut out = Vec::with_capacity(max_points);
    out.push([x[0], y[0]]);

    let bucket_size = (n - 2) as f64 / (max_points - 2) as f64;
    let mut prev_idx = 0usize;

    for i in 0..(max_points - 2) {
        let avg_start = ((i + 1) as f64 * bucket_size).floor() as usize + 1;
        let avg_end = (((i + 2) as f64 * bucket_size).floor() as usize + 1).min(n);
        let avg_len = (avg_end.saturating_sub(avg_start)).max(1) as f64;
        let mut avg_x = 0.0;
        let mut avg_y = 0.0;
        for j in avg_start..avg_end {
            avg_x += x[j];
            avg_y += y[j];
        }
        avg_x /= avg_len;
        avg_y /= avg_len;

        let range_start = (i as f64 * bucket_size).floor() as usize + 1;
        let range_end = (((i + 1) as f64 * bucket_size).floor() as usize + 1).min(n - 1);

        let ax = x[prev_idx];
        let ay = y[prev_idx];

        let mut max_area = -1.0;
        let mut best_idx = range_start;
        for j in range_start..range_end {
            let area = ((ax - avg_x) * (y[j] - ay) - (ax - x[j]) * (avg_y - ay)).abs();
            if area > max_area {
                max_area = area;
                best_idx = j;
            }
        }
        out.push([x[best_idx], y[best_idx]]);
        prev_idx = best_idx;
    }

    out.push([x[n - 1], y[n - 1]]);
    out
}

/// Linear interpolation of `(bx, by)` (sorted ascending by `bx`) onto query point `qx`.
/// Uses flat-clamped linear extrapolation outside bounds only when strictly needed.
pub fn interp_linear(bx: &[f64], by: &[f64], qx: f64) -> f64 {
    let n = bx.len().min(by.len());
    if n == 0 {
        return 0.0;
    }
    if n == 1 || qx <= bx[0] {
        return by[0];
    }
    if qx >= bx[n - 1] {
        return by[n - 1];
    }
    let idx = bx.partition_point(|&v| v < qx);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    let dx = bx[i1] - bx[i0];
    if dx.abs() < 1e-15 {
        return by[i0];
    }
    let t = (qx - bx[i0]) / dx;
    by[i0] + t * (by[i1] - by[i0])
}

/// Subtract reference/buffer scan interpolated onto the sample temperature grid.
pub fn subtract_buffer(sample: &RawScan, buffer: Option<&RawScan>) -> (Vec<f64>, Vec<f64>) {
    if let Some(buf) = buffer {
        // Restrict to overlapping temperature region when subtracting buffer
        let b_lo = buf.temp_c.first().copied().unwrap_or(f64::NEG_INFINITY);
        let b_hi = buf.temp_c.last().copied().unwrap_or(f64::INFINITY);
        let mut t_out = Vec::with_capacity(sample.temp_c.len());
        let mut s_out = Vec::with_capacity(sample.temp_c.len());
        for (&t, &s) in sample.temp_c.iter().zip(sample.signal.iter()) {
            if t >= b_lo && t <= b_hi {
                t_out.push(t);
                s_out.push(s - interp_linear(&buf.temp_c, &buf.signal, t));
            }
        }
        if t_out.len() >= 2 {
            return (t_out, s_out);
        }
    }
    (sample.temp_c.clone(), sample.signal.clone())
}

/// Convert power signal to molar heat capacity Cp [J/(mol·K)].
pub fn convert_to_molar_cp(
    signal: &[f64],
    unit: SignalUnit,
    mol_weight_kda: f64,
    cell_volume_ml: f64,
    conc_mg_ml: f64,
    rate_c_min: f64,
) -> Result<Vec<f64>, String> {
    let Some(watts_factor) = unit.watts_factor() else {
        return Ok(signal.to_vec());
    };
    if mol_weight_kda <= 0.0 || cell_volume_ml <= 0.0 || conc_mg_ml <= 0.0 || rate_c_min <= 0.0 {
        return Err("MW, cell volume, concentration, and scan rate must all be > 0.".into());
    }
    // moles = (conc [g/mL] * vol [mL]) / MW [g/mol]
    let moles = ((conc_mg_ml / 1000.0) * cell_volume_ml) / (mol_weight_kda * 1000.0);
    let rate_k_s = rate_c_min / 60.0;
    let scale = watts_factor / (rate_k_s * moles);
    Ok(signal.iter().map(|&v| v * scale).collect())
}

/// Apply partial specific volume (PSV) displaced-water correction to absolute molar Cp:
/// `offset = MW [g/mol] * PSV [mL/g] * (Cp_H2O * rho_H2O ≈ 4.184 J/(mL·K))`.
/// Shifts `cp_molar`, `baseline`, `pre_line`, and `post_line` uniformly; leaves
/// `cp_excess`, `ΔCp`, `ΔH_cal`, `ΔH_vH`, `Tm`, and `CU` unchanged.
pub fn apply_psv_correction(data: &mut ProcessedData, mol_weight_kda: f64, psv_ml_g: f64) {
    if !mol_weight_kda.is_finite() || !psv_ml_g.is_finite() || mol_weight_kda <= 0.0 || psv_ml_g <= 0.0 {
        return;
    }
    let offset = (mol_weight_kda * 1000.0) * psv_ml_g * 4.184;
    for v in &mut data.cp_molar {
        *v += offset;
    }
    for v in &mut data.baseline {
        *v += offset;
    }
    for v in &mut data.pre_line {
        *v += offset;
    }
    for v in &mut data.post_line {
        *v += offset;
    }
}

pub fn cumulative_trapezoid(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len().min(y.len());
    let mut out = vec![0.0; n];
    for i in 1..n {
        out[i] = out[i - 1] + 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]);
    }
    out
}

pub fn trapz(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let mut sum = 0.0;
    for i in 1..n {
        sum += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]);
    }
    sum
}

/// Ordinary least squares linear fit y = slope * x + intercept.
pub fn fit_line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len().min(y.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 {
        return (0.0, y[0]);
    }
    let xm = x[..n].iter().sum::<f64>() / (n as f64);
    let ym = y[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let dx = x[i] - xm;
        num += dx * (y[i] - ym);
        den += dx * dx;
    }
    let slope = if den.abs() > 1e-18 { num / den } else { 0.0 };
    let intercept = ym - slope * xm;
    (slope, intercept)
}

/// Savitzky-Golay smoothing filter (safe on short arrays).
pub fn savgol_smooth(data: &[f64], window: usize, polyorder: usize) -> Vec<f64> {
    let n = data.len();
    if n < 5 {
        return data.to_vec();
    }
    let mut w = if window % 2 == 1 { window } else { window + 1 };
    w = w.min(if n % 2 == 1 { n } else { n - 1 }).max(5);
    let poly = polyorder.min(w - 1);
    let half = (w / 2) as isize;
    let cols = poly + 1;

    let j_mat = DMatrix::from_fn(w, cols, |r, c| ((r as isize - half) as f64).powi(c as i32));
    let jt = j_mat.transpose();
    let Some(jtj_inv) = (jt.clone() * &j_mat).try_inverse() else {
        return data.to_vec();
    };
    let coeffs = jtj_inv * jt;
    let center = coeffs.row(0);
    let mut out = vec![0.0; n];

    let left_poly = &coeffs * DVector::from_column_slice(&data[0..w]);
    for i in 0..(half as usize) {
        let x = (i as isize - half) as f64;
        out[i] = (0..cols).map(|c| left_poly[c] * x.powi(c as i32)).sum();
    }
    for i in (half as usize)..(n - half as usize) {
        let start = i - half as usize;
        out[i] = (0..w).map(|k| center[k] * data[start + k]).sum();
    }
    let right_poly = &coeffs * DVector::from_column_slice(&data[(n - w)..n]);
    for i in (n - half as usize)..n {
        let x = (i - (n - w)) as isize - half;
        let xf = x as f64;
        out[i] = (0..cols).map(|c| right_poly[c] * xf.powi(c as i32)).sum();
    }
    out
}

fn line_slice(t: &[f64], y: &[f64], lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    let a = lo.min(hi);
    let b = lo.max(hi);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (&ti, &yi) in t.iter().zip(y.iter()) {
        if ti >= a && ti <= b {
            xs.push(ti);
            ys.push(yi);
        }
    }
    (xs, ys)
}

pub struct BaselineConfig {
    pub method: BaselineMethod,
    pub pre_range: (f64, f64),
    pub post_range: (f64, f64),
    pub sg_window: usize,
}

/// Full processing pipeline: subtract buffer -> trim -> convert to Cp -> baseline -> thermodynamics.
#[allow(clippy::too_many_arguments)]
pub fn process_scan(
    sample: &RawScan,
    buffer: Option<&RawScan>,
    unit: SignalUnit,
    mol_weight_kda: f64,
    cell_volume_ml: f64,
    conc_mg_ml: f64,
    rate_c_min: f64,
    t_min: f64,
    t_max: f64,
    bl_cfg: &BaselineConfig,
) -> Result<ProcessedData, String> {
    let (temp_sub, sig_sub) = subtract_buffer(sample, buffer);
    let lo = t_min.min(t_max);
    let hi = t_min.max(t_max);

    let mut temp_cp = Vec::new();
    let mut sig_trim = Vec::new();
    for (&t, &s) in temp_sub.iter().zip(sig_sub.iter()) {
        if t >= lo && t <= hi {
            temp_cp.push(t);
            sig_trim.push(s);
        }
    }
    if temp_cp.len() < 5 {
        return Err("Trimmed temperature range contains fewer than 5 points.".into());
    }

    let cp_molar = convert_to_molar_cp(
        &sig_trim,
        unit,
        mol_weight_kda,
        cell_volume_ml,
        conc_mg_ml,
        rate_c_min,
    )?;

    let (baseline, pre_line, post_line, delta_cp_signed_at) = match bl_cfg.method {
        BaselineMethod::MinimumShift => {
            let min_y = cp_molar.iter().copied().fold(f64::INFINITY, f64::min);
            let bl = vec![min_y; cp_molar.len()];
            (bl.clone(), bl.clone(), bl, 0.0)
        }
        BaselineMethod::Linear | BaselineMethod::SigmoidalProgress => {
            let (pre_x, pre_y) = line_slice(&temp_cp, &cp_molar, bl_cfg.pre_range.0, bl_cfg.pre_range.1);
            let (post_x, post_y) =
                line_slice(&temp_cp, &cp_molar, bl_cfg.post_range.0, bl_cfg.post_range.1);
            if pre_x.len() < 2 {
                return Err("Pre-transition baseline range has fewer than 2 points.".into());
            }
            if post_x.len() < 2 {
                return Err("Post-transition baseline range has fewer than 2 points.".into());
            }
            let (m1, b1) = fit_line(&pre_x, &pre_y);
            let (m2, b2) = fit_line(&post_x, &post_y);
            let pre_line: Vec<f64> = temp_cp.iter().map(|&t| m1 * t + b1).collect();
            let post_line: Vec<f64> = temp_cp.iter().map(|&t| m2 * t + b2).collect();

            if bl_cfg.method == BaselineMethod::Linear {
                let x_pre_mid = pre_x.iter().sum::<f64>() / (pre_x.len() as f64);
                let x_post_mid = post_x.iter().sum::<f64>() / (post_x.len() as f64);
                let y_pre_mid = m1 * x_pre_mid + b1;
                let y_post_mid = m2 * x_post_mid + b2;
                let (m_lin, b_lin) = fit_line(&[x_pre_mid, x_post_mid], &[y_pre_mid, y_post_mid]);
                let bl: Vec<f64> = temp_cp.iter().map(|&t| m_lin * t + b_lin).collect();
                (bl, pre_line, post_line, y_post_mid - y_pre_mid)
            } else {
                // Iterative chemical (progress) baseline preserving the true sign of ΔCp = Cp_D - Cp_N
                let mut bl = pre_line.clone();
                let t_span = (temp_cp.last().unwrap() - temp_cp.first().unwrap()).max(1e-9);
                let mut prev_frac = vec![0.0; temp_cp.len()];
                for _iter in 0..8 {
                    let excess: Vec<f64> = cp_molar
                        .iter()
                        .zip(bl.iter())
                        .map(|(&y, &b)| (y - b).max(0.0))
                        .collect();
                    let int_raw = cumulative_trapezoid(&temp_cp, &excess);
                    let int_y = if bl_cfg.sg_window >= 5 {
                        savgol_smooth(&int_raw, bl_cfg.sg_window, 3)
                    } else {
                        int_raw
                    };
                    let total = int_y.last().copied().unwrap_or(0.0) - int_y.first().copied().unwrap_or(0.0);
                    let frac: Vec<f64> = if total.abs() > 1e-12 {
                        let f0 = int_y[0];
                        int_y.iter().map(|&v| ((v - f0) / total).clamp(0.0, 1.0)).collect()
                    } else {
                        temp_cp
                            .iter()
                            .map(|&t| ((t - temp_cp[0]) / t_span).clamp(0.0, 1.0))
                            .collect()
                    };
                    bl = pre_line
                        .iter()
                        .zip(post_line.iter())
                        .zip(frac.iter())
                        .map(|((&b_pre, &b_post), &f)| b_pre + f * (b_post - b_pre))
                        .collect();
                    let max_diff = frac
                        .iter()
                        .zip(prev_frac.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    prev_frac = frac;
                    if max_diff < 1e-4 {
                        break;
                    }
                }
                let excess_tmp: Vec<f64> = cp_molar.iter().zip(bl.iter()).map(|(&y, &b)| y - b).collect();
                let tm_idx = excess_tmp
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                // Signed ΔCp = Cp_post(Tm) - Cp_pre(Tm)
                let dcp_signed = post_line[tm_idx] - pre_line[tm_idx];
                (bl, pre_line, post_line, dcp_signed)
            }
        }
    };

    let cp_excess: Vec<f64> = cp_molar
        .iter()
        .zip(baseline.iter())
        .map(|(&y, &b)| y - b)
        .collect();

    let (tm_idx, cp_max) = cp_excess
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, &v)| (i, v))
        .unwrap_or((0, 0.0));
    let tm_c = temp_cp[tm_idx];
    let tm_k = tm_c + 273.15;

    let delta_h_cal = trapz(&temp_cp, &cp_excess);
    // True van 't Hoff enthalpy: ΔH_vH = 4 * R * Tm^2 * Cp_ex,max / ΔH_cal
    let delta_h_vh = if delta_h_cal.abs() > 1e-6 && cp_max > 0.0 {
        4.0 * R_SI * tm_k * tm_k * cp_max / delta_h_cal
    } else {
        0.0
    };
    let cooperativity_ratio = if delta_h_cal.abs() > 1e-6 {
        delta_h_vh / delta_h_cal
    } else {
        0.0
    };
    let delta_s_tm = if tm_k > 0.0 { delta_h_cal / tm_k } else { 0.0 };
    let t_cold_c = estimate_cold_denaturation(tm_c, delta_h_cal, delta_cp_signed_at);

    Ok(ProcessedData {
        temp_sub,
        sig_sub,
        temp_cp,
        cp_molar,
        baseline,
        cp_excess,
        pre_line,
        post_line,
        thermo: ThermoSummary {
            tm_c,
            cp_max_j_molk: cp_max,
            delta_h_cal_j_mol: delta_h_cal,
            delta_h_vh_j_mol: delta_h_vh,
            cooperativity_ratio,
            delta_cp_j_molk: delta_cp_signed_at,
            delta_s_tm_j_molk: delta_s_tm,
            t_cold_c,
        },
    })
}

/// Gibbs-Helmholtz equation: ΔG(T) = ΔH(Tm)*(1 - T/Tm) + ΔCp*(T - Tm - T*ln(T/Tm))
pub fn gibbs_helmholtz(t_c: f64, tm_c: f64, delta_h_j_mol: f64, delta_cp_j_molk: f64) -> f64 {
    let t_k = (t_c + 273.15).max(1.0);
    let tm_k = (tm_c + 273.15).max(1.0);
    delta_h_j_mol * (1.0 - t_k / tm_k)
        + delta_cp_j_molk * (t_k - tm_k - t_k * (t_k / tm_k).ln())
}

/// Numerically find cold denaturation temperature T_cold < Tm where ΔG(T_cold) = 0.
pub fn estimate_cold_denaturation(
    tm_c: f64,
    delta_h_j_mol: f64,
    delta_cp_j_molk: f64,
) -> Option<f64> {
    if delta_h_j_mol <= 0.0 || delta_cp_j_molk <= 10.0 {
        return None;
    }
    let t_max_stab_k = (tm_c + 273.15) * (1.0 - delta_h_j_mol / (delta_cp_j_molk * (tm_c + 273.15)));
    let mut t_hi = (tm_c - 0.5).min(t_max_stab_k - 273.15 + 30.0);
    let mut g_hi = gibbs_helmholtz(t_hi, tm_c, delta_h_j_mol, delta_cp_j_molk);
    if g_hi <= 0.0 {
        t_hi = tm_c - 10.0;
        g_hi = gibbs_helmholtz(t_hi, tm_c, delta_h_j_mol, delta_cp_j_molk);
        if g_hi <= 0.0 {
            return None;
        }
    }
    // Search downwards to -80 °C (theoretical cold denaturation temperature)
    let mut prev_t = t_hi;
    let mut prev_g = g_hi;
    for step in 1..=200 {
        let t = t_hi - (step as f64) * 1.0;
        if t < -100.0 {
            break;
        }
        let g = gibbs_helmholtz(t, tm_c, delta_h_j_mol, delta_cp_j_molk);
        if g <= 0.0 && prev_g > 0.0 {
            let mut a = t;
            let mut b = prev_t;
            for _ in 0..40 {
                let mid = 0.5 * (a + b);
                if gibbs_helmholtz(mid, tm_c, delta_h_j_mol, delta_cp_j_molk) > 0.0 {
                    b = mid;
                } else {
                    a = mid;
                }
            }
            return Some(0.5 * (a + b));
        }
        prev_t = t;
        prev_g = g;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psv_correction_shifts_absolute_cp_without_changing_excess() {
        let mut data = ProcessedData {
            temp_sub: vec![20.0, 50.0, 80.0],
            sig_sub: vec![0.0, 1.0, 0.0],
            temp_cp: vec![20.0, 50.0, 80.0],
            cp_molar: vec![1000.0, 2000.0, 1500.0],
            baseline: vec![1000.0, 1250.0, 1500.0],
            cp_excess: vec![0.0, 750.0, 0.0],
            pre_line: vec![1000.0, 1000.0, 1000.0],
            post_line: vec![1500.0, 1500.0, 1500.0],
            thermo: ThermoSummary {
                tm_c: 50.0,
                cp_max_j_molk: 750.0,
                delta_h_cal_j_mol: 100_000.0,
                delta_h_vh_j_mol: 100_000.0,
                cooperativity_ratio: 1.0,
                delta_cp_j_molk: 500.0,
                delta_s_tm_j_molk: 300.0,
                t_cold_c: None,
            },
        };
        let expected_shift = 14.307 * 1000.0 * 0.703 * 4.184;
        apply_psv_correction(&mut data, 14.307, 0.703);
        assert!((data.cp_molar[0] - (1000.0 + expected_shift)).abs() < 1e-6);
        assert!((data.baseline[1] - (1250.0 + expected_shift)).abs() < 1e-6);
        assert!((data.cp_excess[1] - 750.0).abs() < 1e-12);
        assert!((data.post_line[0] - data.pre_line[0] - 500.0).abs() < 1e-6);
    }
}
