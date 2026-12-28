//! Thermodynamic and kinetic denaturation models + bounded Levenberg–Marquardt solver.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::processing::{cumulative_trapezoid, R_SI};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelKind {
    TwoState,
    TwoStateScaled,
    TwoStateDeltaCp,
    TwoStateScaledDeltaCp,
    MultiTwoState2,
    MultiTwoStateScaled2,
    MultiTwoState3,
    MultiTwoStateScaled3,
    ThreeStateSequential,
    ThreeStateSequentialScaled,
    DimerDissociation,
    DimerDissociationScaled,
    Irreversible,
    IrreversibleScaled,
    IrreversibleTwoStep,
    LumryEyring,
    LumryEyringScaled,
    ZimmBragg,
    ZimmBraggScaled,
}

impl ModelKind {
    pub fn label(self) -> &'static str {
        self.label_i18n(crate::i18n::Lang::En)
    }

    pub fn label_i18n(self, lang: crate::i18n::Lang) -> &'static str {
        use crate::i18n::Lang;
        match (lang, self) {
            (Lang::En, ModelKind::TwoState) => "Two-State Equilibrium (N <=> U)",
            (Lang::En, ModelKind::TwoStateScaled) => "Two-State Scaled (Aw, N <=> U)",
            (Lang::En, ModelKind::TwoStateDeltaCp) => "Two-State with ΔCp (N <=> U, ΔCp)",
            (Lang::En, ModelKind::TwoStateScaledDeltaCp) => "Two-State Scaled + ΔCp (Aw, ΔCp)",
            (Lang::En, ModelKind::MultiTwoState2) => "Deconvolution: 2 × Two-State",
            (Lang::En, ModelKind::MultiTwoStateScaled2) => "Deconvolution: 2 × Two-State Scaled (Aw)",
            (Lang::En, ModelKind::MultiTwoState3) => "Deconvolution: 3 × Two-State",
            (Lang::En, ModelKind::MultiTwoStateScaled3) => "Deconvolution: 3 × Two-State Scaled (Aw)",
            (Lang::En, ModelKind::ThreeStateSequential) => "Three-State Sequential (N <=> I <=> U)",
            (Lang::En, ModelKind::ThreeStateSequentialScaled) => "Three-State Sequential Scaled (Aw, N <=> I <=> U)",
            (Lang::En, ModelKind::DimerDissociation) => "Dimer Dissociation (N₂ <=> 2U)",
            (Lang::En, ModelKind::DimerDissociationScaled) => "Dimer Dissociation Scaled (Aw, N₂ <=> 2U)",
            (Lang::En, ModelKind::Irreversible) => "Irreversible Kinetic (N -> D)",
            (Lang::En, ModelKind::IrreversibleScaled) => "Irreversible Scaled (Aw, N -> D)",
            (Lang::En, ModelKind::IrreversibleTwoStep) => "Two-Step Irreversible (N -> I -> D)",
            (Lang::En, ModelKind::LumryEyring) => "Lumry–Eyring (N <=> U -> D)",
            (Lang::En, ModelKind::LumryEyringScaled) => "Lumry–Eyring Scaled (Aw, N <=> U -> D)",
            (Lang::En, ModelKind::ZimmBragg) => "Zimm–Bragg (in water)",
            (Lang::En, ModelKind::ZimmBraggScaled) => "Zimm–Bragg Scaled (Aw, in water)",
            (Lang::Pl, ModelKind::TwoState) => "Dwustanowy równowagowy (N <=> U)",
            (Lang::Pl, ModelKind::TwoStateScaled) => "Dwustanowy skalowany (Aw, N <=> U)",
            (Lang::Pl, ModelKind::TwoStateDeltaCp) => "Dwustanowy z ΔCp (N <=> U, ΔCp)",
            (Lang::Pl, ModelKind::TwoStateScaledDeltaCp) => "Dwustanowy skalowany + ΔCp (Aw, ΔCp)",
            (Lang::Pl, ModelKind::MultiTwoState2) => "Dekonwolucja: 2 × dwustanowy",
            (Lang::Pl, ModelKind::MultiTwoStateScaled2) => "Dekonwolucja: 2 × dwustanowy skal. (Aw)",
            (Lang::Pl, ModelKind::MultiTwoState3) => "Dekonwolucja: 3 × dwustanowy",
            (Lang::Pl, ModelKind::MultiTwoStateScaled3) => "Dekonwolucja: 3 × dwustanowy skal. (Aw)",
            (Lang::Pl, ModelKind::ThreeStateSequential) => "Trójstanowy sekwencyjny (N <=> I <=> U)",
            (Lang::Pl, ModelKind::ThreeStateSequentialScaled) => "Trójstanowy sekw. skalowany (Aw)",
            (Lang::Pl, ModelKind::DimerDissociation) => "Dysocjacja dimeru (N₂ <=> 2U)",
            (Lang::Pl, ModelKind::DimerDissociationScaled) => "Dysocjacja dimeru skal. (Aw, N₂ <=> 2U)",
            (Lang::Pl, ModelKind::Irreversible) => "Nieodwracalny kinetyczny (N -> D)",
            (Lang::Pl, ModelKind::IrreversibleScaled) => "Nieodwracalny skalowany (Aw, N -> D)",
            (Lang::Pl, ModelKind::IrreversibleTwoStep) => "Dwuetapowy nieodwracalny (N -> I -> D)",
            (Lang::Pl, ModelKind::LumryEyring) => "Lumry–Eyring (N <=> U -> D)",
            (Lang::Pl, ModelKind::LumryEyringScaled) => "Lumry–Eyring skalowany (Aw, N <=> U -> D)",
            (Lang::Pl, ModelKind::ZimmBragg) => "Zimm–Bragg (w wodzie)",
            (Lang::Pl, ModelKind::ZimmBraggScaled) => "Zimm–Bragg skalowany (Aw, w wodzie)",
        }
    }

    pub fn param_names(self) -> &'static [&'static str] {
        match self {
            ModelKind::TwoState => &["ΔH [kJ/mol]", "Tm [°C]"],
            ModelKind::TwoStateScaled => &["Aw [scale]", "ΔH_vH [kJ/mol]", "Tm [°C]"],
            ModelKind::TwoStateDeltaCp => &["ΔH₀ [kJ/mol]", "Tm [°C]", "ΔCp [kJ/(mol·K)]"],
            ModelKind::TwoStateScaledDeltaCp => {
                &["Aw [scale]", "ΔH₀ [kJ/mol]", "Tm [°C]", "ΔCp [kJ/(mol·K)]"]
            }
            ModelKind::MultiTwoState2 => &["ΔH₁ [kJ/mol]", "Tm₁ [°C]", "ΔH₂ [kJ/mol]", "Tm₂ [°C]"],
            ModelKind::MultiTwoStateScaled2 => &[
                "Aw₁ [scale]",
                "ΔH₁ [kJ/mol]",
                "Tm₁ [°C]",
                "Aw₂ [scale]",
                "ΔH₂ [kJ/mol]",
                "Tm₂ [°C]",
            ],
            ModelKind::MultiTwoState3 => &[
                "ΔH₁ [kJ/mol]",
                "Tm₁ [°C]",
                "ΔH₂ [kJ/mol]",
                "Tm₂ [°C]",
                "ΔH₃ [kJ/mol]",
                "Tm₃ [°C]",
            ],
            ModelKind::MultiTwoStateScaled3 => &[
                "Aw₁ [scale]",
                "ΔH₁ [kJ/mol]",
                "Tm₁ [°C]",
                "Aw₂ [scale]",
                "ΔH₂ [kJ/mol]",
                "Tm₂ [°C]",
                "Aw₃ [scale]",
                "ΔH₃ [kJ/mol]",
                "Tm₃ [°C]",
            ],
            ModelKind::ThreeStateSequential => {
                &["ΔH₁ [kJ/mol]", "Tm₁ [°C]", "ΔH₂ [kJ/mol]", "Tm₂ [°C]"]
            }
            ModelKind::ThreeStateSequentialScaled => &[
                "Aw [scale]",
                "ΔH₁ [kJ/mol]",
                "Tm₁ [°C]",
                "ΔH₂ [kJ/mol]",
                "Tm₂ [°C]",
            ],
            ModelKind::DimerDissociation => &["ΔH_d [kJ/mol]", "Tm [°C]"],
            ModelKind::DimerDissociationScaled => &["Aw [scale]", "ΔH_d [kJ/mol]", "Tm [°C]"],
            ModelKind::Irreversible => &["ΔH [kJ/mol]", "Ea [kJ/mol]", "T* [°C]"],
            ModelKind::IrreversibleScaled => {
                &["Aw [scale]", "ΔH [kJ/mol]", "Ea [kJ/mol]", "T* [°C]"]
            }
            ModelKind::IrreversibleTwoStep => &[
                "ΔH₁ [kJ/mol]",
                "Ea₁ [kJ/mol]",
                "T*₁ [°C]",
                "ΔH₂ [kJ/mol]",
                "Ea₂ [kJ/mol]",
                "T*₂ [°C]",
            ],
            ModelKind::LumryEyring => &["ΔH [kJ/mol]", "Tm [°C]", "Ea [kJ/mol]", "T* [°C]"],
            ModelKind::LumryEyringScaled => &[
                "Aw [scale]",
                "ΔH [kJ/mol]",
                "Tm [°C]",
                "Ea [kJ/mol]",
                "T* [°C]",
            ],
            ModelKind::ZimmBragg => &["t₀ [K]", "h [kJ/mol]", "h_ps [kJ/mol]", "Q (1/σ)"],
            ModelKind::ZimmBraggScaled => {
                &["Aw [scale]", "t₀ [K]", "h [kJ/mol]", "h_ps [kJ/mol]", "Q (1/σ)"]
            }
        }
    }

    pub const ALL: [ModelKind; 19] = [
        ModelKind::TwoState,
        ModelKind::TwoStateScaled,
        ModelKind::TwoStateDeltaCp,
        ModelKind::TwoStateScaledDeltaCp,
        ModelKind::MultiTwoState2,
        ModelKind::MultiTwoStateScaled2,
        ModelKind::MultiTwoState3,
        ModelKind::MultiTwoStateScaled3,
        ModelKind::ThreeStateSequential,
        ModelKind::ThreeStateSequentialScaled,
        ModelKind::DimerDissociation,
        ModelKind::DimerDissociationScaled,
        ModelKind::Irreversible,
        ModelKind::IrreversibleScaled,
        ModelKind::IrreversibleTwoStep,
        ModelKind::LumryEyring,
        ModelKind::LumryEyringScaled,
        ModelKind::ZimmBragg,
        ModelKind::ZimmBraggScaled,
    ];
}

#[derive(Debug, Clone)]
pub struct FitContext {
    pub rate_c_min: f64,
    pub num_residues: usize,
    pub q_water: f64, // Default 16.0 as in Zimm–Bragg reference script
}

#[derive(Debug, Clone)]
pub struct FitResult {
    pub kind: ModelKind,
    pub param_names: Vec<String>,
    pub params: Vec<f64>, // Display units (kJ/mol, °C, K, dimensionless)
    pub std_errors: Vec<Option<f64>>,
    pub r_squared: f64,
    pub rmse: f64,
    pub reduced_chi2: f64,
    pub iterations: usize,
    pub n_points_used: usize,
    pub curve_full: Vec<f64>,
    pub residuals_full: Vec<f64>,
    pub components_full: Vec<(String, Vec<f64>)>,
}

#[inline]
fn safe_exp(x: f64) -> f64 {
    x.clamp(-500.0, 500.0).exp()
}

/// Overflow-safe K / (1 + K)^2 where K = exp(u).
#[inline]
fn k_over_1pk_sq(u: f64) -> f64 {
    let e = (-u.abs()).exp();
    e / ((1.0 + e) * (1.0 + e))
}

/// Overflow-safe K / (1 + K) where K = exp(u).
#[inline]
fn logistic(u: f64) -> f64 {
    if u >= 0.0 {
        let e = (-u).exp();
        1.0 / (1.0 + e)
    } else {
        let e = u.exp();
        e / (1.0 + e)
    }
}

/// Model 1: Two-state equilibrium N ⇌ U (constant baseline subtracted).
/// Params: [dH_kJ_mol, Tm_C]
pub fn eval_two_state(t_c: &[f64], dh_kj: f64, tm_c: f64) -> Vec<f64> {
    let dh = dh_kj * 1000.0;
    let tm_k = tm_c + 273.15;
    t_c.iter()
        .map(|&tc| {
            let t_k = (tc + 273.15).max(1.0);
            let u = (dh / R_SI) * (1.0 / tm_k - 1.0 / t_k);
            (dh * dh) / (R_SI * t_k * t_k) * k_over_1pk_sq(u)
        })
        .collect()
}

/// Model 2: Two-state equilibrium N ⇌ U with heat capacity change ΔCp.
/// Params: [dH0_kJ_mol, Tm_C, dCp_kJ_molK]
/// Note: returns excess unfolding transition + ΔCp * f_U(T) baseline shift.
pub fn eval_two_state_dcp(t_c: &[f64], dh0_kj: f64, tm_c: f64, dcp_kj: f64) -> Vec<f64> {
    let dh0 = dh0_kj * 1000.0;
    let dcp = dcp_kj * 1000.0;
    let tm_k = (tm_c + 273.15).max(1.0);
    t_c.iter()
        .map(|&tc| {
            let t_k = (tc + 273.15).max(1.0);
            let dh_t = dh0 + dcp * (t_k - tm_k);
            let dg_t = dh0 * (1.0 - t_k / tm_k) + dcp * (t_k - tm_k - t_k * (t_k / tm_k).ln());
            let u = -dg_t / (R_SI * t_k);
            let peak = (dh_t * dh_t) / (R_SI * t_k * t_k) * k_over_1pk_sq(u);
            let f_u = logistic(u);
            peak + dcp * f_u
        })
        .collect()
}

/// Model 3/4: Sum of N independent two-state transitions.
pub fn eval_multi_two_state(t_c: &[f64], params: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; t_c.len()];
    for pair in params.chunks_exact(2) {
        let comp = eval_two_state(t_c, pair[0], pair[1]);
        for (o, c) in out.iter_mut().zip(comp.iter()) {
            *o += *c;
        }
    }
    out
}

/// Sum of N independent scaled two-state transitions: [Aw_i, dH_i, Tm_i].
pub fn eval_multi_two_state_scaled(t_c: &[f64], params: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; t_c.len()];
    for triple in params.chunks_exact(3) {
        let comp = eval_two_state(t_c, triple[1], triple[2]);
        for (o, c) in out.iter_mut().zip(comp.iter()) {
            *o += triple[0] * *c;
        }
    }
    out
}

/// Three-state sequential unfolding N <=> I <=> U (Freire–Biltonen partition function).
/// Params: [dH1_kJ, Tm1_C, dH2_kJ, Tm2_C].
/// Returns `(total_cp, step1_cp, step2_cp)` where `step1_cp + step2_cp == total_cp`.
pub fn eval_three_state_sequential_parts(
    t_c: &[f64],
    dh1_kj: f64,
    tm1_c: f64,
    dh2_kj: f64,
    tm2_c: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let dh1 = dh1_kj * 1000.0;
    let dh2 = dh2_kj * 1000.0;
    let tm1_k = (tm1_c + 273.15).max(1.0);
    let tm2_k = (tm2_c + 273.15).max(1.0);
    let n = t_c.len();
    let mut total = Vec::with_capacity(n);
    let mut c1 = Vec::with_capacity(n);
    let mut c2 = Vec::with_capacity(n);
    for &tc in t_c {
        let tk = (tc + 273.15).max(1.0);
        let u1 = (dh1 / R_SI) * (1.0 / tm1_k - 1.0 / tk);
        let u2 = (dh2 / R_SI) * (1.0 / tm2_k - 1.0 / tk);
        let u12 = u1 + u2;
        let m = 0.0_f64.max(u1).max(u12);
        let wn = safe_exp(-m);
        let wi = safe_exp(u1 - m);
        let wu = safe_exp(u12 - m);
        let z = (wn + wi + wu).max(1e-300);
        let pi = wi / z;
        let pu = wu / z;
        let dh12 = dh1 + dh2;
        let h_avg = pi * dh1 + pu * dh12;
        let inv_rt2 = 1.0 / (R_SI * tk * tk);
        let cp1 = dh1 * inv_rt2 * (pi * (dh1 - h_avg) + pu * (dh12 - h_avg));
        let cp2 = dh2 * inv_rt2 * (pu * (dh12 - h_avg));
        c1.push(cp1);
        c2.push(cp2);
        total.push(cp1 + cp2);
    }
    (total, c1, c2)
}

/// Homodimer dissociation equilibrium N₂ <=> 2U (per mole of dimer).
/// Params: [dH_d_kJ, Tm_C] where `Tm` is the midpoint temperature at monomer fraction α = 0.5.
pub fn eval_dimer_dissociation(t_c: &[f64], dh_kj: f64, tm_c: f64) -> Vec<f64> {
    let dh = dh_kj * 1000.0;
    let tm_k = (tm_c + 273.15).max(1.0);
    t_c.iter()
        .map(|&tc| {
            let tk = (tc + 273.15).max(1.0);
            let u = (dh / R_SI) * (1.0 / tm_k - 1.0 / tk);
            if u < -450.0 {
                return 0.0;
            }
            let (alpha, one_minus_alpha) = if u <= 0.0 {
                let k = u.exp();
                let sk = (0.5 * u).exp();
                let a = 2.0 * sk / (sk + (k + 8.0).sqrt());
                (a, 1.0 - a)
            } else {
                let inv_k = (-u).exp();
                let s = (1.0 + 8.0 * inv_k).sqrt();
                let a = 2.0 / (1.0 + s);
                let oma = 8.0 * inv_k / ((1.0 + s) * (1.0 + s));
                (a, oma)
            };
            (dh * dh) / (R_SI * tk * tk) * (alpha * one_minus_alpha) / (2.0 - alpha)
        })
        .collect()
}

/// Two-step consecutive irreversible model N -> I -> D (Lyubarev & Kurganov 1998).
/// Solved via exact-on-interval exponential propagation (unconditionally stable & enthalpy-conserving).
/// Returns `(total_cp, step1_cp, step2_cp)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_irreversible_two_step_parts(
    t_c: &[f64],
    dh1_kj: f64,
    ea1_kj: f64,
    tstar1_c: f64,
    dh2_kj: f64,
    ea2_kj: f64,
    tstar2_c: f64,
    rate_c_min: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = t_c.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let dh1 = dh1_kj * 1000.0;
    let ea1 = ea1_kj * 1000.0;
    let ta1_k = (tstar1_c + 273.15).max(1.0);
    let dh2 = dh2_kj * 1000.0;
    let ea2 = ea2_kj * 1000.0;
    let ta2_k = (tstar2_c + 273.15).max(1.0);
    let v_k_s = (rate_c_min / 60.0).max(1e-6);

    let t_k: Vec<f64> = t_c.iter().map(|&tc| (tc + 273.15).max(1.0)).collect();
    let k1: Vec<f64> = t_k
        .iter()
        .map(|&tk| safe_exp((-ea1 / R_SI) * (1.0 / tk - 1.0 / ta1_k)))
        .collect();
    let k2: Vec<f64> = t_k
        .iter()
        .map(|&tk| safe_exp((-ea2 / R_SI) * (1.0 / tk - 1.0 / ta2_k)))
        .collect();

    let mut total = Vec::with_capacity(n);
    let mut c1 = Vec::with_capacity(n);
    let mut c2 = Vec::with_capacity(n);
    let mut fn_cur = 1.0_f64;
    let mut fi_cur = 0.0_f64;
    for i in 0..n {
        if i > 0 {
            let dt = (t_k[i] - t_k[i - 1]).max(0.0);
            if dt > 0.0 {
                let a1 = 0.5 * (k1[i - 1] + k1[i]) / v_k_s;
                let a2 = 0.5 * (k2[i - 1] + k2[i]) / v_k_s;
                let e1 = safe_exp(-a1 * dt);
                let e2 = safe_exp(-a2 * dt);
                let fi_next = if (a2 - a1).abs() * dt > 1e-6 {
                    fi_cur * e2 + fn_cur * (a1 / (a2 - a1)) * (e1 - e2)
                } else {
                    (fi_cur + fn_cur * a1 * dt) * e2
                };
                fn_cur = (fn_cur * e1).clamp(0.0, 1.0);
                fi_cur = fi_next.clamp(0.0, 1.0);
            }
        }
        let cp1 = dh1 * (k1[i] / v_k_s) * fn_cur;
        let cp2 = dh2 * (k2[i] / v_k_s) * fi_cur;
        c1.push(cp1);
        c2.push(cp2);
        total.push(cp1 + cp2);
    }
    (total, c1, c2)
}

/// Model 5: Irreversible first-order kinetic model N → D.
/// Params: [dH_kJ_mol, Ea_kJ_mol, Tstar_C]
pub fn eval_irreversible(t_c: &[f64], dh_kj: f64, ea_kj: f64, tstar_c: f64, rate_c_min: f64) -> Vec<f64> {
    let dh = dh_kj * 1000.0;
    let ea = ea_kj * 1000.0;
    let ta_k = (tstar_c + 273.15).max(1.0);
    let v_k_s = (rate_c_min / 60.0).max(1e-6);

    let t_k: Vec<f64> = t_c.iter().map(|&tc| (tc + 273.15).max(1.0)).collect();
    let k: Vec<f64> = t_k
        .iter()
        .map(|&tk| safe_exp((-ea / R_SI) * (1.0 / tk - 1.0 / ta_k)))
        .collect();
    let integ = cumulative_trapezoid(&t_k, &k);

    (0..t_c.len())
        .map(|i| (k[i] / v_k_s) * dh * safe_exp((-1.0 / v_k_s) * integ[i]))
        .collect()
}

/// Model 6: Lumry–Eyring model N ⇌ U → D.
/// Params: [dH_kJ_mol, Tm_C, Ea_kJ_mol, Tstar_C]
pub fn eval_lumry_eyring(
    t_c: &[f64],
    dh_kj: f64,
    tm_c: f64,
    ea_kj: f64,
    tstar_c: f64,
    rate_c_min: f64,
) -> Vec<f64> {
    let dh = dh_kj * 1000.0;
    let ea = ea_kj * 1000.0;
    let tm_k = (tm_c + 273.15).max(1.0);
    let ta_k = (tstar_c + 273.15).max(1.0);
    let v_k_s = (rate_c_min / 60.0).max(1e-6);

    let t_k: Vec<f64> = t_c.iter().map(|&tc| (tc + 273.15).max(1.0)).collect();
    let u_eq: Vec<f64> = t_k
        .iter()
        .map(|&tk| (-dh / R_SI) * (1.0 / tk - 1.0 / tm_k))
        .collect();
    let k_rate: Vec<f64> = t_k
        .iter()
        .map(|&tk| safe_exp((-ea / R_SI) * (1.0 / tk - 1.0 / ta_k)))
        .collect();
    let kkk: Vec<f64> = (0..t_k.len())
        .map(|i| logistic(u_eq[i]) * k_rate[i])
        .collect();
    let integ = cumulative_trapezoid(&t_k, &kkk);

    (0..t_k.len())
        .map(|i| {
            let tk = t_k[i];
            let frac_term = k_over_1pk_sq(u_eq[i]);
            frac_term * dh * ((k_rate[i] / v_k_s) + dh / (R_SI * tk * tk))
                * safe_exp((-1.0 / v_k_s) * integ[i])
        })
        .collect()
}

/// Zimm–Bragg model in water (per repeat unit), matching `Zimm–Bragg model/fitting-data.py`.
/// Reference parameters: t0 [K], h [J/mol], h_ps [J/mol], Q = 1/sigma, q = 16.
#[inline]
fn zb_s(t_k: f64, t0_k: f64, h: f64, h_ps: f64, q_big: f64, q_water: f64) -> f64 {
    let dt = t_k - t0_k;
    if dt.abs() < 1e-6 {
        return 0.0;
    }
    let e_h = safe_exp(-(h / R_SI) / dt);
    let e_p = safe_exp((h_ps / R_SI) / dt);
    let inner = e_h + (e_p * e_h - e_h) / q_water;
    let inner_safe = inner.max(1e-30);
    (1.0 / q_big.max(1e-6)) * ((inner_safe * inner_safe).recip() - 1.0)
}

#[inline]
fn zb_theta(t_k: f64, t0_k: f64, h: f64, h_ps: f64, q_big: f64, q_water: f64) -> f64 {
    let sigma = 1.0 / q_big.max(1e-6);
    let s = zb_s(t_k, t0_k, h, h_ps, q_big, q_water);
    let disc = ((1.0 - s) * (1.0 - s) + 4.0 * sigma * s).max(1e-30).sqrt();
    ((s + sigma) / (1.0 + s + disc)) * (1.0 + (2.0 * sigma - 1.0 + s) / disc)
}

#[inline]
fn zb_u1(t_k: f64, t0_k: f64, h_ps: f64, q_water: f64) -> f64 {
    let dt = t_k - t0_k;
    if dt.abs() < 1e-6 {
        return 0.0;
    }
    let e = safe_exp(h_ps / (R_SI * dt));
    e / (e + q_water - 1.0)
}

/// Evaluate Zimm–Bragg molar excess heat capacity [J/(mol·K)] for a protein of `n_res` residues.
/// Params: [t0_K, h_kJ_mol, h_ps_kJ_mol, Q]
pub fn eval_zimm_bragg_molar(
    t_c: &[f64],
    t0_k: f64,
    h_kj: f64,
    h_ps_kj: f64,
    q_big: f64,
    n_res: usize,
    q_water: f64,
) -> Vec<f64> {
    let h = h_kj * 1000.0;
    let h_ps = h_ps_kj * 1000.0;
    let eps = 1e-3_f64;
    let scale = (n_res.max(1)) as f64;

    t_c.iter()
        .map(|&tc| {
            let tk = tc + 273.15;
            if tk <= t0_k + 0.05 {
                return 0.0;
            }
            let th = zb_theta(tk, t0_k, h, h_ps, q_big, q_water);
            let th_p = zb_theta(tk + eps, t0_k, h, h_ps, q_big, q_water);
            let th_m = zb_theta((tk - eps).max(t0_k + 1e-3), t0_k, h, h_ps, q_big, q_water);
            let dt_span = (tk + eps) - (tk - eps).max(t0_k + 1e-3);
            let dth_dt = (th_p - th_m) / dt_span;

            let u1 = zb_u1(tk, t0_k, h_ps, q_water);
            let u1_p = zb_u1(tk + eps, t0_k, h_ps, q_water);
            let u1_m = zb_u1((tk - eps).max(t0_k + 1e-3), t0_k, h_ps, q_water);
            let du1_dt = (u1_p - u1_m) / dt_span;

            let cp_res = -2.0 * h * dth_dt - 2.0 * h_ps * du1_dt * (1.0 - th)
                + 2.0 * h_ps * u1 * dth_dt;
            if cp_res.is_finite() {
                cp_res * scale
            } else {
                0.0
            }
        })
        .collect()
}

pub fn eval_model(kind: ModelKind, t_c: &[f64], params: &[f64], ctx: &FitContext) -> Vec<f64> {
    match kind {
        ModelKind::TwoState => eval_two_state(t_c, params[0], params[1]),
        ModelKind::TwoStateScaled => eval_two_state(t_c, params[1], params[2])
            .into_iter()
            .map(|v| params[0] * v)
            .collect(),
        ModelKind::TwoStateDeltaCp => eval_two_state_dcp(t_c, params[0], params[1], params[2]),
        ModelKind::TwoStateScaledDeltaCp => eval_two_state_dcp(t_c, params[1], params[2], params[3])
            .into_iter()
            .map(|v| params[0] * v)
            .collect(),
        ModelKind::MultiTwoState2 | ModelKind::MultiTwoState3 => eval_multi_two_state(t_c, params),
        ModelKind::MultiTwoStateScaled2 | ModelKind::MultiTwoStateScaled3 => {
            eval_multi_two_state_scaled(t_c, params)
        }
        ModelKind::ThreeStateSequential => {
            eval_three_state_sequential_parts(t_c, params[0], params[1], params[2], params[3]).0
        }
        ModelKind::ThreeStateSequentialScaled => {
            eval_three_state_sequential_parts(t_c, params[1], params[2], params[3], params[4])
                .0
                .into_iter()
                .map(|v| params[0] * v)
                .collect()
        }
        ModelKind::DimerDissociation => eval_dimer_dissociation(t_c, params[0], params[1]),
        ModelKind::DimerDissociationScaled => eval_dimer_dissociation(t_c, params[1], params[2])
            .into_iter()
            .map(|v| params[0] * v)
            .collect(),
        ModelKind::Irreversible => {
            eval_irreversible(t_c, params[0], params[1], params[2], ctx.rate_c_min)
        }
        ModelKind::IrreversibleScaled => {
            eval_irreversible(t_c, params[1], params[2], params[3], ctx.rate_c_min)
                .into_iter()
                .map(|v| params[0] * v)
                .collect()
        }
        ModelKind::IrreversibleTwoStep => eval_irreversible_two_step_parts(
            t_c,
            params[0],
            params[1],
            params[2],
            params[3],
            params[4],
            params[5],
            ctx.rate_c_min,
        )
        .0,
        ModelKind::LumryEyring => eval_lumry_eyring(
            t_c,
            params[0],
            params[1],
            params[2],
            params[3],
            ctx.rate_c_min,
        ),
        ModelKind::LumryEyringScaled => eval_lumry_eyring(
            t_c,
            params[1],
            params[2],
            params[3],
            params[4],
            ctx.rate_c_min,
        )
        .into_iter()
        .map(|v| params[0] * v)
        .collect(),
        ModelKind::ZimmBragg => eval_zimm_bragg_molar(
            t_c,
            params[0],
            params[1],
            params[2],
            params[3],
            ctx.num_residues,
            ctx.q_water,
        ),
        ModelKind::ZimmBraggScaled => eval_zimm_bragg_molar(
            t_c,
            params[1],
            params[2],
            params[3],
            params[4],
            ctx.num_residues,
            ctx.q_water,
        )
        .into_iter()
        .map(|v| params[0] * v)
        .collect(),
    }
}

/// Evaluate individual component curves for multi-peak/multi-step models (used for both fit and live p0 preview).
pub fn eval_components(
    kind: ModelKind,
    t_c: &[f64],
    params: &[f64],
    ctx: &FitContext,
) -> Vec<(String, Vec<f64>)> {
    let mut out = Vec::new();
    match kind {
        ModelKind::MultiTwoState2 | ModelKind::MultiTwoState3 => {
            for (idx, pair) in params.chunks_exact(2).enumerate() {
                out.push((
                    format!("Peak {} (Tm={:.2} °C)", idx + 1, pair[1]),
                    eval_two_state(t_c, pair[0], pair[1]),
                ));
            }
        }
        ModelKind::MultiTwoStateScaled2 | ModelKind::MultiTwoStateScaled3 => {
            for (idx, triple) in params.chunks_exact(3).enumerate() {
                let scaled: Vec<f64> = eval_two_state(t_c, triple[1], triple[2])
                    .into_iter()
                    .map(|v| triple[0] * v)
                    .collect();
                out.push((
                    format!(
                        "Peak {} (Aw={:.2}, Tm={:.2} °C)",
                        idx + 1,
                        triple[0],
                        triple[2]
                    ),
                    scaled,
                ));
            }
        }
        ModelKind::ThreeStateSequential => {
            let (_, c1, c2) =
                eval_three_state_sequential_parts(t_c, params[0], params[1], params[2], params[3]);
            out.push((format!("Step 1: N <=> I (Tm₁={:.2} °C)", params[1]), c1));
            out.push((format!("Step 2: I <=> U (Tm₂={:.2} °C)", params[3]), c2));
        }
        ModelKind::ThreeStateSequentialScaled => {
            let aw = params[0];
            let (_, c1, c2) =
                eval_three_state_sequential_parts(t_c, params[1], params[2], params[3], params[4]);
            out.push((
                format!("Step 1: N <=> I (Aw={:.2}, Tm₁={:.2} °C)", aw, params[2]),
                c1.into_iter().map(|v| aw * v).collect(),
            ));
            out.push((
                format!("Step 2: I <=> U (Aw={:.2}, Tm₂={:.2} °C)", aw, params[4]),
                c2.into_iter().map(|v| aw * v).collect(),
            ));
        }
        ModelKind::IrreversibleTwoStep => {
            let (_, c1, c2) = eval_irreversible_two_step_parts(
                t_c,
                params[0],
                params[1],
                params[2],
                params[3],
                params[4],
                params[5],
                ctx.rate_c_min,
            );
            out.push((format!("Step 1: N -> I (T*₁={:.2} °C)", params[2]), c1));
            out.push((format!("Step 2: I -> D (T*₂={:.2} °C)", params[5]), c2));
        }
        _ => {}
    }
    out
}

/// Compute Arrhenius reference temperature T* [°C] (where k(T*) = 1 s⁻¹) corresponding to a kinetic peak at `t_peak_c`.
#[inline]
fn tstar_from_tpeak(t_peak_c: f64, ea_kj: f64, rate_c_min: f64) -> f64 {
    let tp_k = (t_peak_c + 273.15).max(1.0);
    let ea = (ea_kj * 1000.0).max(1000.0);
    let v_k_s = (rate_c_min / 60.0).max(1e-6);
    let ratio = (v_k_s * ea / (R_SI * tp_k * tp_k)).max(1e-30);
    let inv_tstar = (1.0 / tp_k) + (R_SI / ea) * ratio.ln();
    if inv_tstar > 1e-4 {
        (1.0 / inv_tstar) - 273.15
    } else {
        t_peak_c + 10.0
    }
}

/// Detect prominent local peaks (temperature, height) in Cp_excess for smarter multi-peak guesses.
fn detect_peak_temperatures(t_c: &[f64], cp_ex: &[f64], want: usize) -> Vec<f64> {
    let n = t_c.len().min(cp_ex.len());
    if n < 5 || want == 0 {
        return Vec::new();
    }
    let smooth = crate::processing::savgol_smooth(cp_ex, (n / 30).max(5).min(31), 3);
    let max_val = smooth.iter().copied().fold(0.0_f64, f64::max);
    let mut cands: Vec<(f64, f64)> = Vec::new();
    let half = (n / 80).max(2);
    for i in half..(n - half) {
        let v = smooth[i];
        if v <= max_val * 0.08 {
            continue;
        }
        let is_max = (i - half..=i + half).all(|j| v >= smooth[j]);
        if is_max {
            cands.push((t_c[i], v));
        }
    }
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut chosen: Vec<f64> = Vec::new();
    for (tp, _) in cands {
        if chosen.iter().all(|&existing| (existing - tp).abs() >= 3.0) {
            chosen.push(tp);
            if chosen.len() == want {
                break;
            }
        }
    }

    // If fewer distinct peaks found (shoulder peak), place the extra guess on the heavier side of the main peak
    let t_min = t_c[0];
    let t_max = t_c[n - 1];
    let span = (t_max - t_min).max(10.0);
    if chosen.is_empty() {
        let tm_idx = smooth
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(n / 2);
        chosen.push(t_c[tm_idx]);
    }
    while chosen.len() < want {
        let main_t = chosen[0];
        let mut left_area = 0.0;
        let mut right_area = 0.0;
        for i in 1..n {
            let da = 0.5 * (smooth[i].max(0.0) + smooth[i - 1].max(0.0)) * (t_c[i] - t_c[i - 1]);
            if t_c[i] < main_t - 1.5 {
                left_area += da;
            } else if t_c[i] > main_t + 1.5 {
                right_area += da;
            }
        }
        let step = span * 0.16;
        let candidate = if chosen.len() == 1 {
            if left_area >= right_area {
                (main_t - step).clamp(t_min + 1.5, main_t - 2.5)
            } else {
                (main_t + step).clamp(main_t + 2.5, t_max - 1.5)
            }
        } else {
            let t_lo = chosen.iter().copied().fold(f64::INFINITY, f64::min);
            let t_hi = chosen.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if t_lo - t_min >= t_max - t_hi {
                (t_lo - step * 0.8).clamp(t_min + 1.0, t_max - 1.0)
            } else {
                (t_hi + step * 0.8).clamp(t_min + 1.0, t_max - 1.0)
            }
        };
        chosen.push(candidate);
    }
    chosen.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    chosen
}

pub fn default_guess_and_bounds(
    kind: ModelKind,
    t_c: &[f64],
    cp_ex: &[f64],
    ctx: &FitContext,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let t_min = t_c.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = t_c.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tm_idx = cp_ex
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let tm_guess = t_c.get(tm_idx).copied().unwrap_or(65.0);
    let cp_max = cp_ex.get(tm_idx).copied().unwrap_or(50_000.0).max(1000.0);
    let area_kj = (crate::processing::trapz(t_c, cp_ex) / 1000.0).max(50.0);
    let dh_est = area_kj.clamp(80.0, 2000.0);
    let tm_k = tm_guess + 273.15;
    let dh_vh_est = (4.0 * R_SI * tm_k * tm_k * cp_max / (area_kj * 1000.0) / 1000.0)
        .clamp(80.0, 2500.0);
    let aw_est = (area_kj / dh_vh_est).clamp(0.1, 5.0);

    match kind {
        ModelKind::TwoState => (
            vec![dh_est, tm_guess],
            vec![10.0, t_min - 5.0],
            vec![5000.0, t_max + 5.0],
        ),
        ModelKind::TwoStateScaled => (
            vec![aw_est, dh_vh_est, tm_guess],
            vec![0.01, 10.0, t_min - 5.0],
            vec![20.0, 5000.0, t_max + 5.0],
        ),
        ModelKind::TwoStateDeltaCp => (
            vec![dh_est, tm_guess, 5.0],
            vec![10.0, t_min - 5.0, -50.0],
            vec![5000.0, t_max + 5.0, 100.0],
        ),
        ModelKind::TwoStateScaledDeltaCp => (
            vec![aw_est, dh_vh_est, tm_guess, 5.0],
            vec![0.01, 10.0, t_min - 5.0, -50.0],
            vec![20.0, 5000.0, t_max + 5.0, 100.0],
        ),
        ModelKind::MultiTwoState2 => {
            let tms = detect_peak_temperatures(t_c, cp_ex, 2);
            (
                vec![dh_est * 0.45, tms[0], dh_est * 0.55, tms[1]],
                vec![50.0, t_min - 2.0, 50.0, t_min - 2.0],
                vec![5000.0, t_max + 5.0, 5000.0, t_max + 5.0],
            )
        }
        ModelKind::MultiTwoStateScaled2 => {
            let tms = detect_peak_temperatures(t_c, cp_ex, 2);
            (
                vec![aw_est * 0.45, 380.0, tms[0], aw_est * 0.55, 480.0, tms[1]],
                vec![0.01, 50.0, t_min - 2.0, 0.01, 50.0, t_min - 2.0],
                vec![20.0, 5000.0, t_max + 5.0, 20.0, 5000.0, t_max + 5.0],
            )
        }
        ModelKind::MultiTwoState3 => {
            let tms = detect_peak_temperatures(t_c, cp_ex, 3);
            (
                vec![
                    dh_est * 0.25,
                    tms[0],
                    dh_est * 0.50,
                    tms[1],
                    dh_est * 0.25,
                    tms[2],
                ],
                vec![50.0, t_min - 2.0, 50.0, t_min - 2.0, 50.0, t_min - 2.0],
                vec![5000.0, t_max + 5.0, 5000.0, t_max + 5.0, 5000.0, t_max + 5.0],
            )
        }
        ModelKind::MultiTwoStateScaled3 => {
            let tms = detect_peak_temperatures(t_c, cp_ex, 3);
            (
                vec![
                    aw_est * 0.25,
                    350.0,
                    tms[0],
                    aw_est * 0.50,
                    480.0,
                    tms[1],
                    aw_est * 0.25,
                    350.0,
                    tms[2],
                ],
                vec![
                    0.01,
                    50.0,
                    t_min - 2.0,
                    0.01,
                    50.0,
                    t_min - 2.0,
                    0.01,
                    50.0,
                    t_min - 2.0,
                ],
                vec![
                    20.0,
                    5000.0,
                    t_max + 5.0,
                    20.0,
                    5000.0,
                    t_max + 5.0,
                    20.0,
                    5000.0,
                    t_max + 5.0,
                ],
            )
        }
        ModelKind::ThreeStateSequential => {
            let tms = detect_peak_temperatures(t_c, cp_ex, 2);
            (
                vec![dh_est * 0.45, tms[0], dh_est * 0.55, tms[1]],
                vec![10.0, t_min - 5.0, 10.0, t_min - 5.0],
                vec![5000.0, t_max + 5.0, 5000.0, t_max + 5.0],
            )
        }
        ModelKind::ThreeStateSequentialScaled => {
            let tms = detect_peak_temperatures(t_c, cp_ex, 2);
            (
                vec![aw_est, dh_vh_est * 0.45, tms[0], dh_vh_est * 0.55, tms[1]],
                vec![0.01, 10.0, t_min - 5.0, 10.0, t_min - 5.0],
                vec![20.0, 5000.0, t_max + 5.0, 5000.0, t_max + 5.0],
            )
        }
        ModelKind::DimerDissociation => (
            vec![dh_est, tm_guess],
            vec![10.0, t_min - 5.0],
            vec![5000.0, t_max + 5.0],
        ),
        ModelKind::DimerDissociationScaled => (
            vec![aw_est, dh_vh_est, tm_guess],
            vec![0.01, 10.0, t_min - 5.0],
            vec![20.0, 5000.0, t_max + 5.0],
        ),
        ModelKind::Irreversible => {
            let ts = tstar_from_tpeak(tm_guess, 400.0, ctx.rate_c_min);
            (
                vec![dh_est, 400.0, ts],
                vec![10.0, 20.0, t_min - 5.0],
                vec![5000.0, 3000.0, t_max + 35.0],
            )
        }
        ModelKind::IrreversibleScaled => {
            let ts = tstar_from_tpeak(tm_guess, 400.0, ctx.rate_c_min);
            (
                vec![1.0, dh_est, 400.0, ts],
                vec![0.01, 10.0, 20.0, t_min - 5.0],
                vec![20.0, 5000.0, 3000.0, t_max + 35.0],
            )
        }
        ModelKind::IrreversibleTwoStep => {
            let tms = detect_peak_temperatures(t_c, cp_ex, 2);
            let ts1 = tstar_from_tpeak(tms[0], 320.0, ctx.rate_c_min);
            let ts2 = tstar_from_tpeak(tms[1], 380.0, ctx.rate_c_min);
            (
                vec![dh_est * 0.45, 320.0, ts1, dh_est * 0.55, 380.0, ts2],
                vec![10.0, 20.0, t_min - 5.0, 10.0, 20.0, t_min - 5.0],
                vec![5000.0, 3000.0, t_max + 35.0, 5000.0, 3000.0, t_max + 35.0],
            )
        }
        ModelKind::LumryEyring => (
            vec![dh_est, tm_guess, 400.0, tm_guess + 5.0],
            vec![10.0, t_min - 5.0, 20.0, t_min - 5.0],
            vec![5000.0, t_max + 10.0, 3000.0, t_max + 25.0],
        ),
        ModelKind::LumryEyringScaled => (
            vec![1.0, dh_est, tm_guess, 400.0, tm_guess + 5.0],
            vec![0.01, 10.0, t_min - 5.0, 20.0, t_min - 5.0],
            vec![20.0, 5000.0, t_max + 10.0, 3000.0, t_max + 25.0],
        ),
        ModelKind::ZimmBragg => {
            let _ = ctx;
            let t0_guess = (t_min + 273.15 - 1.0).max(200.0);
            (
                vec![t0_guess, 1.5, 4.5, 2500.0],
                vec![150.0, 0.05, 0.1, 10.0],
                vec![(t_min + 273.15 - 0.1).max(201.0), 50.0, 50.0, 1e7],
            )
        }
        ModelKind::ZimmBraggScaled => {
            let _ = ctx;
            let t0_guess = (t_min + 273.15 - 1.0).max(200.0);
            (
                vec![1.0, t0_guess, 1.5, 4.5, 2500.0],
                vec![0.01, 150.0, 0.05, 0.1, 10.0],
                vec![20.0, (t_min + 273.15 - 0.1).max(201.0), 50.0, 50.0, 1e7],
            )
        }
    }
}

fn uniform_subsample(t: &[f64], y: &[f64], max_pts: usize) -> (Vec<f64>, Vec<f64>) {
    let n = t.len().min(y.len());
    if max_pts == 0 || n <= max_pts {
        return (t[..n].to_vec(), y[..n].to_vec());
    }
    let mut tx = Vec::with_capacity(max_pts);
    let mut ty = Vec::with_capacity(max_pts);
    for i in 0..max_pts {
        let idx = (i * (n - 1)) / (max_pts - 1);
        tx.push(t[idx]);
        ty.push(y[idx]);
    }
    (tx, ty)
}

fn bounded_lm(
    kind: ModelKind,
    t: &[f64],
    y: &[f64],
    p0: &[f64],
    lower: &[f64],
    upper: &[f64],
    ctx: &FitContext,
    max_iter: usize,
) -> (Vec<f64>, Option<DMatrix<f64>>, usize) {
    let m = p0.len();
    let n = t.len();
    let clamp_vec = |v: &mut [f64]| {
        for i in 0..m {
            let lo = lower[i];
            let hi = upper[i].max(lo + 1e-9);
            v[i] = v[i].clamp(lo, hi);
        }
    };

    let mut p = p0.to_vec();
    clamp_vec(&mut p);

    let cost_fn = |params: &[f64]| -> (Vec<f64>, f64) {
        let pred = eval_model(kind, t, params, ctx);
        let mut r = Vec::with_capacity(n);
        let mut sse = 0.0;
        for i in 0..n {
            let d = y[i] - pred[i];
            r.push(d);
            sse += d * d;
        }
        if !sse.is_finite() {
            return (vec![0.0; n], f64::INFINITY);
        }
        (r, sse)
    };

    let (mut res, mut sse) = cost_fn(&p);
    let mut lambda = 1e-3_f64;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        // Numerical central Jacobian J_ij = d(pred_i)/d(p_j)
        let mut jac = DMatrix::zeros(n, m);
        for j in 0..m {
            let span = (upper[j] - lower[j]).max(1e-6);
            let h = (p[j].abs() * 1e-5).max(1e-6).min(span * 1e-4);
            let mut p_plus = p.clone();
            let mut p_minus = p.clone();
            p_plus[j] = (p[j] + h).min(upper[j]);
            p_minus[j] = (p[j] - h).max(lower[j]);
            let denom = p_plus[j] - p_minus[j];
            if denom.abs() < 1e-12 {
                continue;
            }
            let y_p = eval_model(kind, t, &p_plus, ctx);
            let y_m = eval_model(kind, t, &p_minus, ctx);
            for i in 0..n {
                let d = (y_p[i] - y_m[i]) / denom;
                jac[(i, j)] = if d.is_finite() { d } else { 0.0 };
            }
        }

        let jt = jac.transpose();
        let jtj = &jt * &jac;
        let g = &jt * DVector::from_column_slice(&res);

        let mut accepted = false;
        for _ in 0..12 {
            let mut lhs = jtj.clone();
            for j in 0..m {
                let diag = lhs[(j, j)].abs().max(1e-6);
                lhs[(j, j)] += lambda * diag;
            }
            let Some(step) = lhs.lu().solve(&g) else {
                lambda *= 10.0;
                continue;
            };
            let mut cand = p.clone();
            let mut max_rel = 0.0_f64;
            for j in 0..m {
                cand[j] += step[j];
                let rel = step[j].abs() / p[j].abs().max(1.0);
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            clamp_vec(&mut cand);
            let (cand_res, cand_sse) = cost_fn(&cand);
            if cand_sse < sse {
                let rel_imp = (sse - cand_sse) / sse.max(1e-18);
                p = cand;
                res = cand_res;
                sse = cand_sse;
                lambda = (lambda * 0.3).max(1e-10);
                accepted = true;
                if rel_imp < 1e-10 && max_rel < 1e-7 {
                    return (p, compute_cov(&jtj, sse, n, m), iters);
                }
                break;
            } else {
                lambda = (lambda * 5.0).min(1e12);
            }
        }
        if !accepted && lambda >= 1e11 {
            break;
        }
    }

    // Final Jacobian for standard errors
    let mut jac = DMatrix::zeros(n, m);
    for j in 0..m {
        let span = (upper[j] - lower[j]).max(1e-6);
        let h = (p[j].abs() * 1e-5).max(1e-6).min(span * 1e-4);
        let mut p_plus = p.clone();
        let mut p_minus = p.clone();
        p_plus[j] = (p[j] + h).min(upper[j]);
        p_minus[j] = (p[j] - h).max(lower[j]);
        let denom = p_plus[j] - p_minus[j];
        if denom.abs() < 1e-12 {
            continue;
        }
        let y_p = eval_model(kind, t, &p_plus, ctx);
        let y_m = eval_model(kind, t, &p_minus, ctx);
        for i in 0..n {
            let d = (y_p[i] - y_m[i]) / denom;
            jac[(i, j)] = if d.is_finite() { d } else { 0.0 };
        }
    }
    let jtj = jac.transpose() * &jac;
    (p, compute_cov(&jtj, sse, n, m), iters)
}

fn compute_cov(jtj: &DMatrix<f64>, sse: f64, n: usize, m: usize) -> Option<DMatrix<f64>> {
    if n <= m {
        return None;
    }
    let s2 = sse / ((n - m) as f64);
    jtj.clone().try_inverse().map(|inv| inv * s2)
}

/// Fit model with optional exclusion range and optional fast decimated pre-fit.
#[allow(clippy::too_many_arguments)]
pub fn fit_model(
    kind: ModelKind,
    t_full: &[f64],
    y_full: &[f64],
    exclusion: Option<(f64, f64)>,
    p0: &[f64],
    lower: &[f64],
    upper: &[f64],
    ctx: &FitContext,
    fast_mode: bool,
) -> Result<FitResult, String> {
    let mut t_fit = Vec::with_capacity(t_full.len());
    let mut y_fit = Vec::with_capacity(y_full.len());
    for (&t, &y) in t_full.iter().zip(y_full.iter()) {
        let excluded = exclusion
            .map(|(a, b)| t >= a.min(b) && t <= a.max(b))
            .unwrap_or(false);
        if !excluded && t.is_finite() && y.is_finite() {
            t_fit.push(t);
            y_fit.push(y);
        }
    }
    let m = kind.param_names().len();
    if t_fit.len() <= m + 2 {
        return Err("Too few unexcluded points to fit the selected model.".into());
    }

    // Two-stage fitting: fast coarse optimization on <= 600 points, then refinement
    let (t_stage1, y_stage1) = uniform_subsample(&t_fit, &y_fit, 600);
    let (p_coarse, _, iter1) = bounded_lm(kind, &t_stage1, &y_stage1, p0, lower, upper, ctx, 60);

    let (mut params, cov, iter2, n_used) = if fast_mode && t_fit.len() > 1000 {
        let (tf, yf) = uniform_subsample(&t_fit, &y_fit, 1000);
        let (pf, cf, it) = bounded_lm(kind, &tf, &yf, &p_coarse, lower, upper, ctx, 40);
        (pf, cf, it, tf.len())
    } else if t_fit.len() > 600 {
        let (pf, cf, it) = bounded_lm(kind, &t_fit, &y_fit, &p_coarse, lower, upper, ctx, 40);
        (pf, cf, it, t_fit.len())
    } else {
        let (pf, cf, it) = bounded_lm(kind, &t_fit, &y_fit, &p_coarse, lower, upper, ctx, 40);
        (pf, cf, it, t_fit.len())
    };

    // Sort multi-two-state components by ascending Tm for tidy reporting
    if matches!(kind, ModelKind::MultiTwoState2 | ModelKind::MultiTwoState3) {
        let mut pairs: Vec<(f64, f64)> = params.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        pairs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        for (idx, (dh, tm)) in pairs.into_iter().enumerate() {
            params[2 * idx] = dh;
            params[2 * idx + 1] = tm;
        }
    } else if matches!(
        kind,
        ModelKind::MultiTwoStateScaled2 | ModelKind::MultiTwoStateScaled3
    ) {
        let mut triples: Vec<(f64, f64, f64)> = params
            .chunks_exact(3)
            .map(|c| (c[0], c[1], c[2]))
            .collect();
        triples.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        for (idx, (aw, dh, tm)) in triples.into_iter().enumerate() {
            params[3 * idx] = aw;
            params[3 * idx + 1] = dh;
            params[3 * idx + 2] = tm;
        }
    }

    let std_errors: Vec<Option<f64>> = (0..m)
        .map(|i| {
            cov.as_ref()
                .map(|c| c[(i, i)])
                .filter(|&v| v.is_finite() && v >= 0.0)
                .map(f64::sqrt)
        })
        .collect();

    let curve_full = eval_model(kind, t_full, &params, ctx);
    let residuals_full: Vec<f64> = y_full
        .iter()
        .zip(curve_full.iter())
        .map(|(obs, pred)| obs - pred)
        .collect();

    // Metrics computed on unexcluded fit range
    let fit_pred = eval_model(kind, &t_fit, &params, ctx);
    let y_mean = y_fit.iter().sum::<f64>() / (y_fit.len() as f64);
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for i in 0..y_fit.len() {
        let r = y_fit[i] - fit_pred[i];
        ss_res += r * r;
        let dt = y_fit[i] - y_mean;
        ss_tot += dt * dt;
    }
    let r_squared = if ss_tot > 0.0 {
        1.0 - ss_res / ss_tot
    } else {
        0.0
    };
    let rmse = (ss_res / (y_fit.len() as f64)).sqrt();

    // Estimate noise variance from outer 10% wings of y_fit
    let wing = (y_fit.len() / 10).max(2).min(y_fit.len() / 2);
    let mut noise_pts = Vec::with_capacity(wing * 2);
    noise_pts.extend_from_slice(&y_fit[..wing]);
    noise_pts.extend_from_slice(&y_fit[y_fit.len() - wing..]);
    let nm = noise_pts.iter().sum::<f64>() / (noise_pts.len() as f64);
    let noise_var = noise_pts
        .iter()
        .map(|v| (v - nm) * (v - nm))
        .sum::<f64>()
        / ((noise_pts.len() - 1).max(1) as f64);
    let dof = (y_fit.len().saturating_sub(m)).max(1) as f64;
    let reduced_chi2 = if noise_var > 1e-18 {
        (ss_res / noise_var) / dof
    } else {
        f64::INFINITY
    };

    let components_full = eval_components(kind, t_full, &params, ctx);

    Ok(FitResult {
        kind,
        param_names: kind.param_names().iter().map(|s| s.to_string()).collect(),
        params,
        std_errors,
        r_squared,
        rmse,
        reduced_chi2,
        iterations: iter1 + iter2,
        n_points_used: n_used,
        curve_full,
        residuals_full,
        components_full,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processing::{
        downsample_lttb, estimate_cold_denaturation, gibbs_helmholtz, trapz,
    };

    #[test]
    fn two_state_fit_recovers_exact_parameters() {
        let t: Vec<f64> = (0..400).map(|i| 30.0 + (i as f64) * 0.15).collect();
        let y = eval_two_state(&t, 450.0, 68.5);
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let (p0, lo, hi) = default_guess_and_bounds(ModelKind::TwoState, &t, &y, &ctx);
        let res = fit_model(ModelKind::TwoState, &t, &y, None, &p0, &lo, &hi, &ctx, false).unwrap();
        assert!((res.params[0] - 450.0).abs() < 1e-2, "dH={}", res.params[0]);
        assert!((res.params[1] - 68.5).abs() < 1e-3, "Tm={}", res.params[1]);
        assert!(res.r_squared > 0.999999);
        // Calorimetric enthalpy matches model ΔH closely
        let dh_cal = trapz(&t, &y) / 1000.0;
        assert!((dh_cal - 450.0).abs() < 2.0, "dH_cal={dh_cal}");
    }

    #[test]
    fn multi_two_state_deconvolves_two_peaks() {
        let t: Vec<f64> = (0..500).map(|i| 30.0 + (i as f64) * 0.14).collect();
        let y = eval_multi_two_state(&t, &[220.0, 56.0, 420.0, 72.0]);
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let p0 = [200.0, 55.0, 400.0, 73.0];
        let lo = [10.0, 30.0, 10.0, 30.0];
        let hi = [2000.0, 100.0, 2000.0, 100.0];
        let res = fit_model(
            ModelKind::MultiTwoState2,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!(res.r_squared > 0.9999, "R2={}", res.r_squared);
        assert!((res.params[1] - 56.0).abs() < 0.05, "Tm1={}", res.params[1]);
        assert!((res.params[3] - 72.0).abs() < 0.05, "Tm2={}", res.params[3]);
    }

    #[test]
    fn irreversible_fit_recovers_parameters() {
        let t: Vec<f64> = (0..400).map(|i| 30.0 + (i as f64) * 0.15).collect();
        let y = eval_irreversible(&t, 480.0, 320.0, 64.0, 1.0);
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let (p0, lo, hi) = default_guess_and_bounds(ModelKind::Irreversible, &t, &y, &ctx);
        let res = fit_model(
            ModelKind::Irreversible,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!(res.r_squared > 0.9999, "R2={}", res.r_squared);
        assert!((res.params[0] - 480.0).abs() < 1.0, "dH={}", res.params[0]);
        assert!((res.params[2] - 64.0).abs() < 0.2, "T*={}", res.params[2]);
    }

    #[test]
    fn lttb_preserves_sharp_peak_and_bounds() {
        let n = 50_000;
        let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.002).collect();
        let mut y = vec![0.0; n];
        y[25_000] = 100.0;
        let ds = downsample_lttb(&x, &y, 1000);
        assert_eq!(ds.len(), 1000);
        let max_y = ds.iter().map(|p| p[1]).fold(0.0_f64, f64::max);
        assert!((max_y - 100.0).abs() < 1e-9, "Peak lost: {max_y}");
    }

    #[test]
    fn gibbs_helmholtz_zeros_at_tm_and_finds_cold_denat() {
        let g_tm = gibbs_helmholtz(75.0, 75.0, 480_000.0, 6_500.0);
        assert!(g_tm.abs() < 1e-9);
        let t_cold = estimate_cold_denaturation(75.0, 480_000.0, 6_500.0);
        assert!(t_cold.is_some());
        let tc = t_cold.unwrap();
        assert!(gibbs_helmholtz(tc, 75.0, 480_000.0, 6_500.0).abs() < 10.0);
    }

    #[test]
    fn two_state_never_overflows_for_extreme_params() {
        let t: Vec<f64> = (0..50).map(|i| 0.0 + i as f64 * 3.0).collect();
        let y = eval_two_state(&t, 50_000.0, 70.0);
        assert!(y.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn two_state_scaled_recovers_aw_and_vh_enthalpy() {
        let t: Vec<f64> = (0..400).map(|i| 30.0 + (i as f64) * 0.15).collect();
        let y: Vec<f64> = eval_two_state(&t, 520.0, 72.4)
            .into_iter()
            .map(|v| 0.82 * v)
            .collect();
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let (p0, lo, hi) = default_guess_and_bounds(ModelKind::TwoStateScaled, &t, &y, &ctx);
        let res = fit_model(
            ModelKind::TwoStateScaled,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!((res.params[0] - 0.82).abs() < 1e-3, "Aw={}", res.params[0]);
        assert!((res.params[1] - 520.0).abs() < 0.2, "dH_vH={}", res.params[1]);
        assert!((res.params[2] - 72.4).abs() < 1e-2, "Tm={}", res.params[2]);
        assert!(res.r_squared > 0.999999);
    }

    #[test]
    fn multi_two_state_scaled_deconvolves_components() {
        let t: Vec<f64> = (0..500).map(|i| 30.0 + (i as f64) * 0.14).collect();
        let y = eval_multi_two_state_scaled(&t, &[0.45, 360.0, 56.0, 0.78, 510.0, 72.0]);
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let p0 = [0.4, 340.0, 55.0, 0.8, 490.0, 73.0];
        let lo = [0.01, 10.0, 30.0, 0.01, 10.0, 30.0];
        let hi = [10.0, 2000.0, 100.0, 10.0, 2000.0, 100.0];
        let res = fit_model(
            ModelKind::MultiTwoStateScaled2,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!(res.r_squared > 0.9999, "R2={}", res.r_squared);
        assert!((res.params[0] - 0.45).abs() < 0.05, "Aw1={}", res.params[0]);
        assert!((res.params[3] - 0.78).abs() < 0.05, "Aw2={}", res.params[3]);
    }

    #[test]
    fn irreversible_scaled_recovers_aw() {
        let t: Vec<f64> = (0..400).map(|i| 30.0 + (i as f64) * 0.15).collect();
        let y: Vec<f64> = eval_irreversible(&t, 460.0, 310.0, 65.0, 1.0)
            .into_iter()
            .map(|v| 0.75 * v)
            .collect();
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let p0 = [0.8, 450.0, 300.0, 65.0];
        let lo = [0.05, 10.0, 20.0, 30.0];
        let hi = [10.0, 2000.0, 2000.0, 100.0];
        let res = fit_model(
            ModelKind::IrreversibleScaled,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!(res.r_squared > 0.9999, "R2={}", res.r_squared);
        assert!((res.params[0] - 0.75).abs() < 0.05, "Aw={}", res.params[0]);
    }

    #[test]
    fn peak_detector_finds_two_separated_peaks() {
        let t: Vec<f64> = (0..500).map(|i| 30.0 + (i as f64) * 0.14).collect();
        let y = eval_multi_two_state(&t, &[250.0, 56.0, 450.0, 74.0]);
        let peaks = detect_peak_temperatures(&t, &y, 2);
        assert_eq!(peaks.len(), 2);
        assert!((peaks[0] - 56.0).abs() < 1.5, "p0={}", peaks[0]);
        assert!((peaks[1] - 74.0).abs() < 1.5, "p1={}", peaks[1]);
    }

    #[test]
    fn three_state_sequential_recovers_params_and_conserves_enthalpy() {
        let t: Vec<f64> = (0..500).map(|i| 30.0 + (i as f64) * 0.14).collect();
        let (y, c1, c2) = eval_three_state_sequential_parts(&t, 260.0, 56.0, 380.0, 73.0);
        for i in 0..t.len() {
            assert!((y[i] - (c1[i] + c2[i])).abs() < 1e-6);
        }
        let dh_cal = trapz(&t, &y) / 1000.0;
        assert!((dh_cal - 640.0).abs() < 2.0, "dH_cal={dh_cal}");
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let (p0, lo, hi) = default_guess_and_bounds(ModelKind::ThreeStateSequential, &t, &y, &ctx);
        let res = fit_model(
            ModelKind::ThreeStateSequential,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!(res.r_squared > 0.9999, "R2={}", res.r_squared);
        assert!((res.params[1] - 56.0).abs() < 0.1, "Tm1={}", res.params[1]);
        assert!((res.params[3] - 73.0).abs() < 0.1, "Tm2={}", res.params[3]);
    }

    #[test]
    fn dimer_dissociation_fits_and_is_overflow_safe() {
        let t: Vec<f64> = (0..500).map(|i| 30.0 + (i as f64) * 0.14).collect();
        let y = eval_dimer_dissociation(&t, 520.0, 68.0);
        let dh_cal = trapz(&t, &y) / 1000.0;
        assert!((dh_cal - 520.0).abs() < 2.5, "dH_cal={dh_cal}");
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let (p0, lo, hi) = default_guess_and_bounds(ModelKind::DimerDissociation, &t, &y, &ctx);
        let res = fit_model(
            ModelKind::DimerDissociation,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!(res.r_squared > 0.9999, "R2={}", res.r_squared);
        assert!((res.params[0] - 520.0).abs() < 0.5, "dH={}", res.params[0]);
        assert!((res.params[1] - 68.0).abs() < 0.05, "Tm={}", res.params[1]);
        let ext = eval_dimer_dissociation(&[-50.0, 0.0, 70.0, 200.0, 500.0], 50_000.0, 68.0);
        assert!(ext.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn irreversible_two_step_conserves_enthalpy_and_fits() {
        let t: Vec<f64> = (0..500).map(|i| 30.0 + (i as f64) * 0.14).collect();
        let (y, c1, c2) =
            eval_irreversible_two_step_parts(&t, 240.0, 300.0, 54.0, 360.0, 360.0, 72.0, 1.0);
        for i in 0..t.len() {
            assert!((y[i] - (c1[i] + c2[i])).abs() < 1e-9);
        }
        let dh_cal = trapz(&t, &y) / 1000.0;
        assert!((dh_cal - 600.0).abs() < 3.0, "dH_cal={dh_cal}");
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let (p0, lo, hi) = default_guess_and_bounds(ModelKind::IrreversibleTwoStep, &t, &y, &ctx);
        let res = fit_model(
            ModelKind::IrreversibleTwoStep,
            &t,
            &y,
            None,
            &p0,
            &lo,
            &hi,
            &ctx,
            false,
        )
        .unwrap();
        assert!(res.r_squared > 0.9995, "R2={}", res.r_squared);
    }
}
