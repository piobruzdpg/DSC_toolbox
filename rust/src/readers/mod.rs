pub mod ascii;
pub mod dsc_nrbf;

use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SignalUnit {
    NanoWatt,
    MicroWatt,
    MilliWatt,
    MolarJPerMolK,
}

impl SignalUnit {
    pub fn label(self) -> &'static str {
        match self {
            SignalUnit::NanoWatt => "nW",
            SignalUnit::MicroWatt => "µW (Nano DSC raw)",
            SignalUnit::MilliWatt => "mW",
            SignalUnit::MolarJPerMolK => "J/(mol·K) (already molar Cp)",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            SignalUnit::NanoWatt => "nW",
            SignalUnit::MicroWatt => "µW",
            SignalUnit::MilliWatt => "mW",
            SignalUnit::MolarJPerMolK => "J/(mol·K)",
        }
    }

    /// Factor to convert power signal to Watts (None if already molar Cp).
    pub fn watts_factor(self) -> Option<f64> {
        match self {
            SignalUnit::NanoWatt => Some(1e-9),
            SignalUnit::MicroWatt => Some(1e-6),
            SignalUnit::MilliWatt => Some(1e-3),
            SignalUnit::MolarJPerMolK => None,
        }
    }

    pub const ALL: [SignalUnit; 4] = [
        SignalUnit::NanoWatt,
        SignalUnit::MicroWatt,
        SignalUnit::MilliWatt,
        SignalUnit::MolarJPerMolK,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TempUnit {
    Celsius,
    Kelvin,
}

impl TempUnit {
    pub fn label(self) -> &'static str {
        match self {
            TempUnit::Celsius => "°C",
            TempUnit::Kelvin => "K",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RawScan {
    pub label: String,
    #[allow(dead_code)]
    pub source_path: String,
    #[allow(dead_code)]
    pub step_index: usize,
    pub is_heating: bool,
    pub rate_c_min: Option<f64>,
    #[allow(dead_code)]
    pub lower_temp: Option<f64>,
    #[allow(dead_code)]
    pub upper_temp: Option<f64>,
    pub cell_volume_ul: Option<f64>,
    pub conc_mg_ml: Option<f64>,
    pub mol_weight_kda: Option<f64>,
    #[allow(dead_code)]
    pub comment: String,
    pub temp_c: Vec<f64>,
    pub signal: Vec<f64>,
    #[allow(dead_code)]
    pub pressure_atm: Vec<f64>,
    #[allow(dead_code)]
    pub time_s: Vec<f64>,
    pub default_unit: SignalUnit,
}

impl RawScan {
    pub fn direction_str(&self) -> &'static str {
        if self.is_heating {
            "↑ Heat"
        } else {
            "↓ Cool"
        }
    }

    pub fn temp_bounds(&self) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &t in &self.temp_c {
            if t < lo {
                lo = t;
            }
            if t > hi {
                hi = t;
            }
        }
        if lo.is_finite() && hi.is_finite() {
            (lo, hi)
        } else {
            (0.0, 0.0)
        }
    }
}

/// Sort data points by ascending temperature and drop non-finite values.
pub fn sanitize_and_sort_asc(
    temp: &[f64],
    signal: &[f64],
    pressure: &[f64],
    time: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = temp.len().min(signal.len());
    let mut idx: Vec<usize> = (0..n)
        .filter(|&i| temp[i].is_finite() && signal[i].is_finite())
        .collect();
    idx.sort_by(|&a, &b| temp[a].partial_cmp(&temp[b]).unwrap_or(std::cmp::Ordering::Equal));

    let mut t_out = Vec::with_capacity(idx.len());
    let mut s_out = Vec::with_capacity(idx.len());
    let mut p_out = Vec::with_capacity(idx.len());
    let mut tm_out = Vec::with_capacity(idx.len());
    for i in idx {
        t_out.push(temp[i]);
        s_out.push(signal[i]);
        p_out.push(pressure.get(i).copied().unwrap_or(f64::NAN));
        tm_out.push(time.get(i).copied().unwrap_or(f64::NAN));
    }
    (t_out, s_out, p_out, tm_out)
}

pub fn read_dsc_or_ascii<P: AsRef<Path>>(
    path: P,
    temp_unit_hint: TempUnit,
    signal_unit_hint: SignalUnit,
) -> Result<Vec<RawScan>, String> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "dsc" {
        dsc_nrbf::read_nano_dsc(p)
    } else if ext == "csc" {
        Err(
            "Files with .csc extension are NanoAnalyze project sessions (System.Data.DataSet). \
             Please open the raw .dsc measurement files directly — all scans and metadata are read natively."
                .into(),
        )
    } else {
        ascii::read_ascii_scan(p, temp_unit_hint, signal_unit_hint).map(|s| vec![s])
    }
}
