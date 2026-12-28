#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod i18n;
mod io_export;
mod models;
mod processing;
mod project_ui;
mod readers;

use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use eframe::egui;
use egui_plot::{Corner, HLine, Legend, Line, LineStyle, Plot, PlotPoints, VLine};
use rfd::FileDialog;

use i18n::{dir_label, tr, Lang};

use io_export::{
    load_dsc_project, load_session, save_dsc_project, save_full_report, save_overlay_csv,
    save_results_table, save_session, AnalysisRecord, DscProjectFile, OverlayCurve, OverlayTab,
    ProjectScanRecord, SavedResultRow, SessionState,
};
use models::{default_guess_and_bounds, eval_components, eval_model, fit_model, FitContext, FitResult, ModelKind};
use processing::{
    apply_psv_correction, downsample_lttb, gibbs_helmholtz, process_scan, BaselineConfig,
    BaselineMethod, ProcessedData,
};
use readers::csc_project::{parse_conc_hint_from_name, read_csc_project, CscProject};
use readers::{read_dsc_or_ascii, RawScan, SignalUnit, TempUnit};

const MAX_PLOT_POINTS: usize = 2500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewTab {
    Raw,
    Baseline,
    Fit,
    Gibbs,
    Table,
    Overlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickMode {
    None,
    AnalysisRange,
    Pre,
    Post,
    Exclude,
}

fn parse_f64_pl(s: &str) -> Option<f64> {
    s.trim().replace(',', ".").parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Compute pixel bounds for a full-height vertical temperature band inside the visible plot frame.
/// Painting after `Plot::show` keeps auto-bounds untouched and spans edge-to-edge vertically.
fn compute_band_rect(plot_ui: &egui_plot::PlotUi, x1: f64, x2: f64) -> Option<(egui::Rect, egui::Rect)> {
    let frame = *plot_ui.transform().frame();
    let px1 = plot_ui.screen_from_plot(egui_plot::PlotPoint::new(x1.min(x2), 0.0)).x;
    let px2 = plot_ui.screen_from_plot(egui_plot::PlotPoint::new(x1.max(x2), 0.0)).x;
    let left = px1.min(px2).clamp(frame.left(), frame.right());
    let right = px1.max(px2).clamp(frame.left(), frame.right());
    if right <= left && (px2 - px1).abs() < 1.0 {
        return None;
    }
    let band = egui::Rect::from_min_max(
        egui::pos2(left, frame.top()),
        egui::pos2(right, frame.bottom()),
    );
    Some((frame, band))
}

fn paint_band(
    ui: &egui::Ui,
    clip_frame: egui::Rect,
    band: egui::Rect,
    fill: egui::Color32,
    edge: egui::Color32,
) {
    let painter = ui.painter_at(clip_frame);
    painter.rect_filled(band, 0.0, fill);
    let stroke = egui::Stroke::new(1.0_f32, edge);
    painter.line_segment([band.left_top(), band.left_bottom()], stroke);
    painter.line_segment([band.right_top(), band.right_bottom()], stroke);
}

fn make_dsc_plot<'a>(id: &'a str, reset: bool, allow_box_zoom: bool) -> Plot<'a> {
    let mut p = Plot::new(id)
        .allow_drag(false)
        .allow_boxed_zoom(allow_box_zoom)
        .boxed_zoom_pointer_button(egui::PointerButton::Primary)
        .y_axis_min_width(54.0);
    if reset {
        p = p.reset();
    }
    p
}

fn handle_right_drag_pan(plot_ui: &mut egui_plot::PlotUi) {
    if plot_ui
        .response()
        .dragged_by(egui::PointerButton::Secondary)
    {
        let delta = plot_ui.pointer_coordinate_drag_delta();
        plot_ui.set_auto_bounds(egui::Vec2b::FALSE);
        plot_ui.translate_bounds(-delta);
    }
}

fn apply_theme(ctx: &egui::Context, dark_mode: bool) {
    let mut visuals = if dark_mode {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    if dark_mode {
        visuals.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(54, 61, 71);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(54, 61, 71);
        visuals.widgets.inactive.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(86, 96, 112));
        visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(68, 78, 92);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(68, 78, 92);
        visuals.widgets.hovered.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(125, 140, 160));
        visuals.widgets.active.weak_bg_fill = egui::Color32::from_rgb(82, 95, 112);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(82, 95, 112);
    } else {
        // Stronger button contrast in light mode so controls stand out cleanly from panel background
        visuals.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(212, 220, 229);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(212, 220, 229);
        visuals.widgets.inactive.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(148, 163, 180));
        visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(192, 204, 217);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(192, 204, 217);
        visuals.widgets.hovered.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(112, 130, 150));
        visuals.widgets.active.weak_bg_fill = egui::Color32::from_rgb(172, 188, 205);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(172, 188, 205);
    }
    ctx.set_visuals(visuals);
}

fn pick_button(ui: &mut egui::Ui, active: bool, label: &str) -> egui::Response {
    let mut btn = egui::Button::new(label);
    if active {
        btn = btn
            .fill(egui::Color32::from_rgb(217, 155, 38))
            .stroke(egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(255, 220, 120)));
    }
    ui.add(btn)
}

fn param_drag_speed(name: &str) -> f64 {
    if name.starts_with("Aw") {
        0.005
    } else if name.starts_with("Tm") || name.starts_with("T*") || name.starts_with("t₀") {
        0.05
    } else if name.starts_with("ΔCp") || name.starts_with("h ") || name.starts_with("h_") {
        0.05
    } else if name.starts_with('Q') {
        10.0
    } else {
        1.0
    }
}

/// Colorblind-friendly categorical palette for multi-curve overlay comparison.
fn overlay_color(idx: usize) -> egui::Color32 {
    const PALETTE: [egui::Color32; 8] = [
        egui::Color32::from_rgb(31, 119, 180),  // blue
        egui::Color32::from_rgb(230, 126, 34),  // orange
        egui::Color32::from_rgb(46, 160, 67),   // green
        egui::Color32::from_rgb(214, 64, 69),   // red
        egui::Color32::from_rgb(148, 103, 189), // purple
        egui::Color32::from_rgb(23, 162, 184),  // cyan
        egui::Color32::from_rgb(188, 143, 0),   // ochre
        egui::Color32::from_rgb(227, 119, 194), // magenta
    ];
    PALETTE[idx % PALETTE.len()]
}

fn interp_sorted(xs: &[f64], ys: &[f64], x: f64) -> Option<f64> {
    let n = xs.len().min(ys.len());
    if n < 2 || x < xs[0] || x > xs[n - 1] {
        return None;
    }
    let idx = xs[..n].partition_point(|&v| v < x);
    if idx == 0 {
        return Some(ys[0]);
    }
    if idx >= n {
        return Some(ys[n - 1]);
    }
    let x0 = xs[idx - 1];
    let x1 = xs[idx];
    let dx = x1 - x0;
    if dx.abs() < 1e-12 {
        Some(ys[idx])
    } else {
        let t = (x - x0) / dx;
        Some(ys[idx - 1] + t * (ys[idx] - ys[idx - 1]))
    }
}

struct DscApp {
    // Loaded files & scans
    sample_path: Option<String>,
    sample_scans: Vec<RawScan>,
    sample_idx: usize,
    sample_temp_unit: TempUnit,
    sample_signal_unit: SignalUnit,

    buffer_path: Option<String>,
    buffer_scans: Vec<RawScan>,
    buffer_idx: usize,
    use_sample_scan_as_buffer: bool,
    buffer_from_sample_idx: usize,

    // Experimental parameters
    mw_kda_str: String,
    vol_ml_str: String,
    conc_mg_ml_str: String,
    rate_c_min_str: String,
    num_residues_str: String,
    q_water_str: String,
    use_psv: bool,
    psv_ml_g_str: String,
    metadata_missing_mw: bool,
    metadata_missing_conc: bool,
    metadata_warning: Option<String>,
    conc_hint_mg_ml: Option<f64>,

    // Processing & baseline parameters
    t_min_str: String,
    t_max_str: String,
    baseline_method: BaselineMethod,
    pre_t1_str: String,
    pre_t2_str: String,
    post_t1_str: String,
    post_t2_str: String,
    sg_window_str: String,
    excl_enabled: bool,
    excl_t1_str: String,
    excl_t2_str: String,

    // Model parameters
    model_kind: ModelKind,
    fast_fit: bool,
    show_p0_preview: bool,
    p0_strs: Vec<String>,
    lo_strs: Vec<String>,
    hi_strs: Vec<String>,

    // Loaded CSC project (separate explorer window)
    csc_project: Option<CscProject>,
    show_csc_explorer: bool,
    csc_selected_folder_id: Option<i32>,

    // Computed state
    processed: Option<ProcessedData>,
    fit_result: Option<FitResult>,
    results_table: Vec<SavedResultRow>,

    // Multi-tab comparison overlay
    overlay_tabs: Vec<OverlayTab>,
    active_overlay_idx: usize,
    overlay_heat_only: bool,
    overlay_next_color: usize,

    // Project library & independent analyses (separate floating explorer)
    project_name: String,
    project_scans: Vec<ProjectScanRecord>,
    project_analyses: Vec<AnalysisRecord>,
    active_analysis_id: Option<u64>,
    show_project_explorer: bool,
    proj_selected_folder: Option<String>,
    proj_selected_analysis_id: Option<u64>,

    // UI state
    lang: Lang,
    active_tab: ViewTab,
    pick_mode: PickMode,
    pick_first_t: Option<f64>,
    dark_mode: bool,
    reset_plots: bool,
    show_about: bool,
    status_msg: String,
    error_msg: Option<String>,
    info_msg: Option<(String, String)>,
}

impl Default for DscApp {
    fn default() -> Self {
        let mut app = Self {
            sample_path: None,
            sample_scans: Vec::new(),
            sample_idx: 0,
            sample_temp_unit: TempUnit::Celsius,
            sample_signal_unit: SignalUnit::MicroWatt,
            buffer_path: None,
            buffer_scans: Vec::new(),
            buffer_idx: 0,
            use_sample_scan_as_buffer: false,
            buffer_from_sample_idx: 0,
            mw_kda_str: "14.307".into(),
            vol_ml_str: "0.299".into(),
            conc_mg_ml_str: "1.0".into(),
            rate_c_min_str: "1.0".into(),
            num_residues_str: "129".into(),
            q_water_str: "16.0".into(),
            use_psv: false,
            psv_ml_g_str: "0.73".into(),
            metadata_missing_mw: false,
            metadata_missing_conc: false,
            metadata_warning: None,
            conc_hint_mg_ml: None,
            t_min_str: "35.0".into(),
            t_max_str: "90.0".into(),
            baseline_method: BaselineMethod::SigmoidalProgress,
            pre_t1_str: "40.0".into(),
            pre_t2_str: "55.0".into(),
            post_t1_str: "82.0".into(),
            post_t2_str: "88.0".into(),
            sg_window_str: "51".into(),
            excl_enabled: false,
            excl_t1_str: "80.0".into(),
            excl_t2_str: "90.0".into(),
            model_kind: ModelKind::TwoState,
            fast_fit: true,
            show_p0_preview: true,
            p0_strs: Vec::new(),
            lo_strs: Vec::new(),
            hi_strs: Vec::new(),
            csc_project: None,
            show_csc_explorer: false,
            csc_selected_folder_id: None,
            processed: None,
            fit_result: None,
            results_table: Vec::new(),
            overlay_tabs: vec![OverlayTab::new("Zestaw 1")],
            active_overlay_idx: 0,
            overlay_heat_only: true,
            overlay_next_color: 0,
            project_name: "Projekt DSC".into(),
            project_scans: Vec::new(),
            project_analyses: Vec::new(),
            active_analysis_id: None,
            show_project_explorer: false,
            proj_selected_folder: None,
            proj_selected_analysis_id: None,
            lang: Lang::Pl,
            active_tab: ViewTab::Raw,
            pick_mode: PickMode::None,
            pick_first_t: None,
            dark_mode: true,
            reset_plots: false,
            show_about: false,
            status_msg: "Gotowe. Otwórz plik Nano DSC (.dsc), projekt .csc/.dscproj lub CSV/TXT.".into(),
            error_msg: None,
            info_msg: None,
        };
        app.reset_model_fields_defaults();
        app
    }
}

impl DscApp {
    fn reset_model_fields_defaults(&mut self) {
        let m = self.model_kind.param_names().len();
        self.p0_strs = vec!["0".into(); m];
        self.lo_strs = vec!["0".into(); m];
        self.hi_strs = vec!["1000".into(); m];
        if let Some(ref proc_data) = self.processed {
            let ctx = self.fit_context();
            let (p0, lo, hi) =
                default_guess_and_bounds(self.model_kind, &proc_data.temp_cp, &proc_data.cp_excess, &ctx);
            self.p0_strs = p0.iter().map(|v| format!("{v:.4}")).collect();
            self.lo_strs = lo.iter().map(|v| format!("{v:.4}")).collect();
            self.hi_strs = hi.iter().map(|v| format!("{v:.4}")).collect();
        }
    }

    fn fit_context(&self) -> FitContext {
        FitContext {
            rate_c_min: self
                .rate_c_min_str
                .trim()
                .parse::<f64>()
                .unwrap_or(1.0)
                .max(1e-4),
            num_residues: self.num_residues_str.trim().parse::<usize>().unwrap_or(129).max(1),
            q_water: self
                .q_water_str
                .trim()
                .parse::<f64>()
                .unwrap_or(16.0)
                .max(1.0),
        }
    }

    fn current_sample(&self) -> Option<&RawScan> {
        self.sample_scans.get(self.sample_idx)
    }

    fn current_buffer(&self) -> Option<&RawScan> {
        if self.use_sample_scan_as_buffer {
            if self.buffer_from_sample_idx != self.sample_idx {
                self.sample_scans.get(self.buffer_from_sample_idx)
            } else {
                None
            }
        } else {
            self.buffer_scans.get(self.buffer_idx)
        }
    }

    fn format_compact_f64(v: f64) -> String {
        let s = format!("{v:.4}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s.is_empty() {
            "0".into()
        } else {
            s.into()
        }
    }

    fn rebuild_metadata_warning(&mut self) {
        let lang = self.lang;
        let mut missing = Vec::new();
        if self.metadata_missing_mw {
            missing.push(match lang {
                Lang::En => format!("MW (now {} kDa)", self.mw_kda_str.trim()),
                Lang::Pl => format!("MW (obecnie {} kDa)", self.mw_kda_str.trim()),
            });
        }
        if self.metadata_missing_conc {
            missing.push(match lang {
                Lang::En => format!("Conc. (now {} mg/mL)", self.conc_mg_ml_str.trim()),
                Lang::Pl => format!("Stęż. (obecnie {} mg/mL)", self.conc_mg_ml_str.trim()),
            });
        }
        if missing.is_empty() {
            self.metadata_warning = None;
            return;
        }
        let mut msg = match lang {
            Lang::En => format!("⚠ Missing in file: {} — verify before fitting.", missing.join(", ")),
            Lang::Pl => format!("⚠ Brak w pliku: {} — sprawdź przed fitowaniem.", missing.join(", ")),
        };
        if let Some(hint) = self.conc_hint_mg_ml {
            let h = Self::format_compact_f64(hint);
            msg.push_str(&match lang {
                Lang::En => format!(" Name suggests ~{h} mg/mL."),
                Lang::Pl => format!(" Nazwa sugeruje ~{h} mg/mL."),
            });
        }
        self.metadata_warning = Some(msg);
    }

    fn apply_metadata_from_sample(&mut self) {
        if let Some(s) = self.current_sample().cloned() {
            if let Some(r) = s.rate_c_min.filter(|&v| v.is_finite() && v > 0.0) {
                self.rate_c_min_str = format!("{r:.3}");
            }
            if let Some(vol_ul) = s.cell_volume_ul.filter(|&v| v.is_finite() && v > 1.0) {
                self.vol_ml_str = format!("{:.4}", vol_ul / 1000.0);
            }
            if let Some(conc) = s.conc_mg_ml.filter(|&v| v.is_finite() && v > 0.0) {
                self.conc_mg_ml_str = format!("{conc:.4}");
                self.metadata_missing_conc = false;
                self.conc_hint_mg_ml = None;
            } else {
                self.metadata_missing_conc = true;
                self.conc_hint_mg_ml = parse_conc_hint_from_name(&s.label).or_else(|| {
                    Path::new(&s.source_path)
                        .file_name()
                        .and_then(|f| f.to_str())
                        .and_then(parse_conc_hint_from_name)
                });
            }
            if let Some(mw) = s.mol_weight_kda.filter(|&v| v.is_finite() && v > 0.0) {
                self.mw_kda_str = format!("{mw:.4}");
                self.metadata_missing_mw = false;
            } else {
                self.metadata_missing_mw = true;
            }
            self.rebuild_metadata_warning();
            self.sample_signal_unit = s.default_unit;
        }
    }

    fn suggest_temp_ranges_from_sample(&mut self) {
        if let Some(s) = self.current_sample() {
            let (lo, hi) = s.temp_bounds();
            let span = (hi - lo).max(10.0);
            let t_min = lo + span * 0.1;
            let t_max = hi - span * 0.02;
            self.t_min_str = format!("{t_min:.1}");
            self.t_max_str = format!("{t_max:.1}");
            self.suggest_pre_post_for_range(t_min, t_max);
        }
    }

    fn suggest_pre_post_for_range(&mut self, t_min: f64, t_max: f64) {
        let trim_span = (t_max - t_min).max(10.0);
        self.pre_t1_str = format!("{:.1}", t_min + trim_span * 0.05);
        self.pre_t2_str = format!("{:.1}", t_min + trim_span * 0.25);
        self.post_t1_str = format!("{:.1}", t_max - trim_span * 0.18);
        self.post_t2_str = format!("{:.1}", t_max - trim_span * 0.03);
    }

    fn ensure_pre_post_inside_range(&mut self, t_min: f64, t_max: f64) {
        let lo = t_min.min(t_max);
        let hi = t_min.max(t_max);
        let pre_ok = matches!(
            (parse_f64_pl(&self.pre_t1_str), parse_f64_pl(&self.pre_t2_str)),
            (Some(a), Some(b)) if a.max(b) > lo && a.min(b) < hi
        );
        let post_ok = matches!(
            (parse_f64_pl(&self.post_t1_str), parse_f64_pl(&self.post_t2_str)),
            (Some(a), Some(b)) if a.max(b) > lo && a.min(b) < hi
        );
        if !pre_ok || !post_ok {
            self.suggest_pre_post_for_range(lo, hi);
        }
    }

    fn set_full_analysis_range(&mut self) {
        if let Some(s) = self.current_sample() {
            let (mut lo, mut hi) = s.temp_bounds();
            if let Some(b) = self.current_buffer() {
                let (blo, bhi) = b.temp_bounds();
                lo = lo.max(blo);
                hi = hi.min(bhi);
            }
            if hi > lo + 1.0 {
                self.t_min_str = format!("{lo:.2}");
                self.t_max_str = format!("{hi:.2}");
                self.ensure_pre_post_inside_range(lo, hi);
                self.run_processing_soft(false);
                self.reset_plots = true;
            }
        }
    }

    fn open_file_dialog(title: &str) -> Option<PathBuf> {
        FileDialog::new()
            .set_title(title)
            .add_filter(
                "DSC, CSC & Text Files",
                &["dsc", "DSC", "csc", "CSC", "csv", "CSV", "txt", "TXT", "tsv", "TSV"],
            )
            .add_filter("All Files", &["*"])
            .pick_file()
    }

    #[allow(dead_code)]
    fn open_csc_dialog(&mut self) {
        if let Some(p) = FileDialog::new()
            .set_title("Open NanoAnalyze Project (.csc)")
            .add_filter("NanoAnalyze Project", &["csc", "CSC"])
            .add_filter("All Files", &["*"])
            .pick_file()
        {
            self.load_csc_from_path(p);
        }
    }

    fn load_csc_from_path(&mut self, path: PathBuf) {
        let t0 = Instant::now();
        match read_csc_project(&path) {
            Ok(proj) => {
                let nf = proj.folders.len();
                let ne = proj.entries.len();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.status_msg = match self.lang {
                    Lang::En => format!("Loaded .csc project '{}' ({nf} folders, {ne} scans) in {ms:.0} ms.", proj.name),
                    Lang::Pl => format!("Wczytano projekt .csc '{}' ({nf} kat., {ne} skanów) w {ms:.0} ms.", proj.name),
                };
                self.csc_project = Some(proj);
                self.csc_selected_folder_id = None;
                self.show_csc_explorer = true;
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn load_csc_entry_as_sample(&mut self, entry_idx: usize) {
        let Some(entry) = self
            .csc_project
            .as_ref()
            .and_then(|p| p.entries.get(entry_idx))
            .cloned()
        else {
            return;
        };
        let proj_path = self
            .csc_project
            .as_ref()
            .map(|p| p.source_path.clone())
            .unwrap_or_default();
        self.sample_path = Some(proj_path);
        self.sample_scans = vec![entry.scan];
        self.sample_idx = 0;
        self.use_sample_scan_as_buffer = false;
        self.apply_metadata_from_sample();
        self.suggest_temp_ranges_from_sample();
        if let Some((a, b)) = entry.last_pre_range {
            self.pre_t1_str = format!("{a:.2}");
            self.pre_t2_str = format!("{b:.2}");
            self.baseline_method = BaselineMethod::SigmoidalProgress;
        }
        if let Some((a, b)) = entry.last_post_range {
            self.post_t1_str = format!("{a:.2}");
            self.post_t2_str = format!("{b:.2}");
            self.baseline_method = BaselineMethod::SigmoidalProgress;
        }
        if let (Some((p1, _)), Some((_, q2))) = (entry.last_pre_range, entry.last_post_range) {
            let (s_lo, s_hi) = self.sample_scans[0].temp_bounds();
            let lo = (p1 - 5.0).max(s_lo);
            let hi = (q2 + 3.0).min(s_hi);
            self.t_min_str = format!("{lo:.2}");
            self.t_max_str = format!("{hi:.2}");
        }
        self.run_processing_soft(true);
        let lang = self.lang;
        self.status_msg = match (&self.metadata_warning, lang) {
            (Some(w), Lang::En) => format!("Loaded sample '{}' from .csc project. | {w}", entry.scan_name),
            (None, Lang::En) => format!("Loaded sample '{}' from .csc project.", entry.scan_name),
            (Some(w), Lang::Pl) => format!("Wczytano próbkę '{}' z pliku .csc. | {w}", entry.scan_name),
            (None, Lang::Pl) => format!("Wczytano próbkę '{}' z pliku .csc.", entry.scan_name),
        };
    }

    fn load_csc_entry_as_buffer(&mut self, entry_idx: usize) {
        let Some(entry) = self
            .csc_project
            .as_ref()
            .and_then(|p| p.entries.get(entry_idx))
            .cloned()
        else {
            return;
        };
        let proj_path = self
            .csc_project
            .as_ref()
            .map(|p| p.source_path.clone())
            .unwrap_or_default();
        self.buffer_path = Some(proj_path);
        self.buffer_scans = vec![entry.scan];
        self.buffer_idx = 0;
        self.use_sample_scan_as_buffer = false;
        if !self.sample_scans.is_empty() {
            self.run_processing_soft(false);
        }
        self.status_msg = match self.lang {
            Lang::En => format!("Loaded buffer '{}' from .csc project.", entry.scan_name),
            Lang::Pl => format!("Wczytano bufor '{}' z pliku .csc.", entry.scan_name),
        };
    }

    fn import_csc_saved_results(&mut self) {
        let Some(ref proj) = self.csc_project else {
            return;
        };
        let mut added = 0usize;
        for e in &proj.entries {
            if e.last_tm_c.is_none() && e.last_enthalpy.is_none() {
                continue;
            }
            let unit_note = if e.cal_units { "cal" } else { "SI (kJ)" };
            self.results_table.push(SavedResultRow {
                label: format!("{} / {}", e.folder_name, e.scan_name),
                model: format!("NanoAnalyze (.csc, {unit_note})"),
                tm_c: e.last_tm_c.unwrap_or(f64::NAN),
                dh_cal_kj: e.last_enthalpy.unwrap_or(f64::NAN),
                dh_vh_kj: f64::NAN,
                cu_ratio: f64::NAN,
                delta_cp_kj: f64::NAN,
                delta_s_tm_j: e.last_entropy.map(|s| s * 1000.0).unwrap_or(f64::NAN),
                r_squared: f64::NAN,
                rmse: f64::NAN,
                params_summary: format!("saved_fit_pts={}", e.saved_fit_points),
            });
            added += 1;
        }
        self.active_tab = ViewTab::Table;
        self.status_msg = match self.lang {
            Lang::En => format!("Imported {added} saved NanoAnalyze result row(s) into Results Table."),
            Lang::Pl => format!("Zaimportowano {added} zapisanych wyników NanoAnalyze do tabeli."),
        };
    }

    fn load_sample_from_path(&mut self, path: PathBuf) {
        if path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("csc"))
            .unwrap_or(false)
        {
            self.load_csc_from_path(path);
            return;
        }
        let t0 = Instant::now();
        match read_dsc_or_ascii(&path, self.sample_temp_unit, self.sample_signal_unit) {
            Ok(scans) => {
                let n_scans = scans.len();
                let n_pts: usize = scans.iter().map(|s| s.temp_c.len()).sum();
                self.sample_path = Some(path.to_string_lossy().into_owned());
                self.sample_scans = scans;
                // Default to first heating scan
                self.sample_idx = self
                    .sample_scans
                    .iter()
                    .position(|s| s.is_heating)
                    .unwrap_or(0);
                // Pick a sensible alternate scan for rescan subtraction (last heating scan if >1)
                self.buffer_from_sample_idx = self
                    .sample_scans
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(i, s)| *i != self.sample_idx && s.is_heating)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                self.apply_metadata_from_sample();
                self.suggest_temp_ranges_from_sample();
                self.processed = None;
                self.fit_result = None;
                self.active_tab = ViewTab::Raw;
                self.reset_plots = true;
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let base_msg = match self.lang {
                    Lang::En => format!("Loaded {fname} ({n_scans} scans, {n_pts} pts) in {ms:.1} ms."),
                    Lang::Pl => format!("Wczytano {fname} ({n_scans} skanów, {n_pts} pkt) w {ms:.1} ms."),
                };
                self.status_msg = match &self.metadata_warning {
                    Some(w) => format!("{base_msg} | {w}"),
                    None => base_msg,
                };
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn load_buffer_from_path(&mut self, path: PathBuf) {
        let t0 = Instant::now();
        match read_dsc_or_ascii(&path, self.sample_temp_unit, self.sample_signal_unit) {
            Ok(scans) => {
                let n_scans = scans.len();
                let n_pts: usize = scans.iter().map(|s| s.temp_c.len()).sum();
                self.buffer_path = Some(path.to_string_lossy().into_owned());
                self.buffer_scans = scans;
                self.use_sample_scan_as_buffer = false;
                // Prefer the last heating scan for buffer equilibration
                self.buffer_idx = self
                    .buffer_scans
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, s)| s.is_heating)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                self.reset_plots = true;
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.status_msg = match self.lang {
                    Lang::En => format!("Loaded buffer {fname} ({n_scans} scans, {n_pts} pts) in {ms:.1} ms."),
                    Lang::Pl => format!("Wczytano bufor {fname} ({n_scans} skanów, {n_pts} pkt) w {ms:.1} ms."),
                };
                if !self.sample_scans.is_empty() {
                    self.run_processing_soft(false);
                }
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    /// Subtract buffer and compute Cp without failing if user's pre/post ranges are not ready yet.
    /// Falls back cleanly to MinimumShift preview so the Cp curve is always visible for picking Pre/Post.
    fn run_processing_soft(&mut self, switch_tab: bool) {
        let Some(sample) = self.current_sample().cloned() else {
            return;
        };
        let buffer = self.current_buffer().cloned();
        let mw: f64 = self.mw_kda_str.trim().replace(',', ".").parse().unwrap_or(14.307);
        let vol: f64 = self.vol_ml_str.trim().replace(',', ".").parse().unwrap_or(0.299);
        let conc: f64 = self.conc_mg_ml_str.trim().replace(',', ".").parse().unwrap_or(1.0);
        let rate: f64 = self.rate_c_min_str.trim().replace(',', ".").parse().unwrap_or(1.0);
        let t_min: f64 = self
            .t_min_str
            .trim()
            .replace(',', ".")
            .parse()
            .unwrap_or_else(|_| sample.temp_bounds().0);
        let t_max: f64 = self
            .t_max_str
            .trim()
            .replace(',', ".")
            .parse()
            .unwrap_or_else(|_| sample.temp_bounds().1);
        let pre1: f64 = self.pre_t1_str.trim().replace(',', ".").parse().unwrap_or(t_min);
        let pre2: f64 = self.pre_t2_str.trim().replace(',', ".").parse().unwrap_or(t_min + 10.0);
        let post1: f64 = self.post_t1_str.trim().replace(',', ".").parse().unwrap_or(t_max - 10.0);
        let post2: f64 = self.post_t2_str.trim().replace(',', ".").parse().unwrap_or(t_max);
        let sg_window: usize = self.sg_window_str.trim().parse().unwrap_or(51);

        let cfg = BaselineConfig {
            method: self.baseline_method,
            pre_range: (pre1, pre2),
            post_range: (post1, post2),
            sg_window,
        };
        let mut fallback_reason: Option<String> = None;
        let res = match process_scan(
            &sample,
            buffer.as_ref(),
            self.sample_signal_unit,
            mw,
            vol,
            conc,
            rate,
            t_min,
            t_max,
            &cfg,
        ) {
            Ok(data) => Ok(data),
            Err(err) => {
                fallback_reason = Some(err);
                let fallback = BaselineConfig {
                    method: BaselineMethod::MinimumShift,
                    pre_range: (pre1, pre2),
                    post_range: (post1, post2),
                    sg_window,
                };
                process_scan(
                    &sample,
                    buffer.as_ref(),
                    self.sample_signal_unit,
                    mw,
                    vol,
                    conc,
                    rate,
                    t_min,
                    t_max,
                    &fallback,
                )
            }
        };

        match res {
            Ok(mut data) => {
                if self.use_psv {
                    if let Some(psv) = parse_f64_pl(&self.psv_ml_g_str) {
                        apply_psv_correction(&mut data, mw, psv);
                    }
                }
                let n = data.temp_cp.len();
                let tm = data.thermo.tm_c;
                let dh_cal = data.thermo.delta_h_cal_j_mol / 1000.0;
                self.processed = Some(data);
                self.fit_result = None;
                self.reset_model_fields_defaults();
                if switch_tab {
                    self.active_tab = ViewTab::Baseline;
                    self.reset_plots = true;
                }
                let lang = self.lang;
                if let Some(reason) = fallback_reason {
                    self.status_msg = match lang {
                        Lang::En => format!("⚠ Previewing flat baseline ({reason}) — adjust T range / Pre / Post on tab 2."),
                        Lang::Pl => format!("⚠ Podgląd płaskiej linii bazowej ({reason}) — ustaw zakres T / Pre / Post na karcie 2."),
                    };
                } else {
                    let bl_lbl = self.baseline_method.label_i18n(lang);
                    self.status_msg = match lang {
                        Lang::En => format!("Cp ready ({n} pts, {bl_lbl}) — Tm = {tm:.2} °C, ΔH_cal = {dh_cal:.1} kJ/mol."),
                        Lang::Pl => format!("Cp gotowe ({n} pkt, {bl_lbl}) — Tm = {tm:.2} °C, ΔH_cal = {dh_cal:.1} kJ/mol."),
                    };
                }
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn run_processing(&mut self, switch_tab: bool) {
        let Some(sample) = self.current_sample().cloned() else {
            self.error_msg = Some("Load a sample scan first.".into());
            return;
        };
        let buffer = self.current_buffer().cloned();
        let mw: f64 = self.mw_kda_str.trim().replace(',', ".").parse().unwrap_or(0.0);
        let vol: f64 = self.vol_ml_str.trim().replace(',', ".").parse().unwrap_or(0.0);
        let conc: f64 = self.conc_mg_ml_str.trim().replace(',', ".").parse().unwrap_or(0.0);
        let rate: f64 = self.rate_c_min_str.trim().replace(',', ".").parse().unwrap_or(0.0);
        let t_min: f64 = self
            .t_min_str
            .trim()
            .replace(',', ".")
            .parse()
            .unwrap_or_else(|_| sample.temp_bounds().0);
        let t_max: f64 = self
            .t_max_str
            .trim()
            .replace(',', ".")
            .parse()
            .unwrap_or_else(|_| sample.temp_bounds().1);
        let pre1: f64 = self.pre_t1_str.trim().replace(',', ".").parse().unwrap_or(t_min);
        let pre2: f64 = self.pre_t2_str.trim().replace(',', ".").parse().unwrap_or(t_min + 10.0);
        let post1: f64 = self.post_t1_str.trim().replace(',', ".").parse().unwrap_or(t_max - 10.0);
        let post2: f64 = self.post_t2_str.trim().replace(',', ".").parse().unwrap_or(t_max);
        let sg_window: usize = self.sg_window_str.trim().parse().unwrap_or(51);

        let cfg = BaselineConfig {
            method: self.baseline_method,
            pre_range: (pre1, pre2),
            post_range: (post1, post2),
            sg_window,
        };

        let t0 = Instant::now();
        match process_scan(
            &sample,
            buffer.as_ref(),
            self.sample_signal_unit,
            mw,
            vol,
            conc,
            rate,
            t_min,
            t_max,
            &cfg,
        ) {
            Ok(mut data) => {
                if self.use_psv {
                    if let Some(psv) = parse_f64_pl(&self.psv_ml_g_str) {
                        apply_psv_correction(&mut data, mw, psv);
                    }
                }
                let n = data.temp_cp.len();
                let tm = data.thermo.tm_c;
                let dh_cal = data.thermo.delta_h_cal_j_mol / 1000.0;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.processed = Some(data);
                self.fit_result = None;
                self.reset_model_fields_defaults();
                if switch_tab {
                    self.active_tab = ViewTab::Baseline;
                    self.reset_plots = true;
                }
                self.status_msg = match self.lang {
                    Lang::En => format!("Processed {n} pts in {ms:.1} ms — Tm = {tm:.2} °C, ΔH_cal = {dh_cal:.1} kJ/mol."),
                    Lang::Pl => format!("Przetworzono {n} pkt w {ms:.1} ms — Tm = {tm:.2} °C, ΔH_cal = {dh_cal:.1} kJ/mol."),
                };
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn run_fit(&mut self) {
        if self.processed.is_none() {
            self.run_processing(false);
        }
        let Some(ref proc_data) = self.processed else {
            return;
        };

        let m = self.model_kind.param_names().len();
        let ctx = self.fit_context();
        let (def_p0, def_lo, def_hi) =
            default_guess_and_bounds(self.model_kind, &proc_data.temp_cp, &proc_data.cp_excess, &ctx);

        let parse_vec = |strs: &[String], fallback: &[f64]| -> Vec<f64> {
            (0..m)
                .map(|i| {
                    strs.get(i)
                        .and_then(|s| s.trim().replace(',', ".").parse::<f64>().ok())
                        .filter(|v| v.is_finite())
                        .unwrap_or(fallback[i])
                })
                .collect()
        };

        let p0 = parse_vec(&self.p0_strs, &def_p0);
        let lo = parse_vec(&self.lo_strs, &def_lo);
        let hi = parse_vec(&self.hi_strs, &def_hi);

        let excl = if self.excl_enabled {
            let e1: f64 = self.excl_t1_str.trim().replace(',', ".").parse().unwrap_or(0.0);
            let e2: f64 = self.excl_t2_str.trim().replace(',', ".").parse().unwrap_or(0.0);
            if (e2 - e1).abs() > 1e-6 {
                Some((e1, e2))
            } else {
                None
            }
        } else {
            None
        };

        let t0 = Instant::now();
        match fit_model(
            self.model_kind,
            &proc_data.temp_cp,
            &proc_data.cp_excess,
            excl,
            &p0,
            &lo,
            &hi,
            &ctx,
            self.fast_fit,
        ) {
            Ok(res) => {
                let lang = self.lang;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mlabel = res.kind.label_i18n(lang);
                self.status_msg = match lang {
                    Lang::En => format!("Fitted {mlabel} in {ms:.1} ms ({} iters, {} pts, R² = {:.5}).", res.iterations, res.n_points_used, res.r_squared),
                    Lang::Pl => format!("Dopasowano {mlabel} w {ms:.1} ms ({} iter., {} pkt, R² = {:.5}).", res.iterations, res.n_points_used, res.r_squared),
                };
                self.fit_result = Some(res);
                self.active_tab = ViewTab::Fit;
                self.reset_plots = true;
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn add_current_to_table(&mut self) {
        let Some(ref proc_data) = self.processed else {
            self.error_msg = Some("Run processing first before adding to the results table.".into());
            return;
        };
        let label = self
            .current_sample()
            .map(|s| s.label.clone())
            .unwrap_or_else(|| "Scan".into());
        let th = &proc_data.thermo;
        let (model_name, r2, rmse, params_summary) = if let Some(ref fr) = self.fit_result {
            let ps: Vec<String> = fr
                .param_names
                .iter()
                .zip(fr.params.iter())
                .zip(fr.std_errors.iter())
                .map(|((nm, val), se)| {
                    let short = nm.split(' ').next().unwrap_or(nm);
                    match se {
                        Some(err) => format!("{short}={val:.2}±{err:.2}"),
                        None => format!("{short}={val:.2}"),
                    }
                })
                .collect();
            (fr.kind.label().to_string(), fr.r_squared, fr.rmse, ps.join("; "))
        } else {
            ("Model-independent".into(), f64::NAN, f64::NAN, String::new())
        };
        self.results_table.push(SavedResultRow {
            label,
            model: model_name,
            tm_c: th.tm_c,
            dh_cal_kj: th.delta_h_cal_j_mol / 1000.0,
            dh_vh_kj: th.delta_h_vh_j_mol / 1000.0,
            cu_ratio: th.cooperativity_ratio,
            delta_cp_kj: th.delta_cp_j_molk / 1000.0,
            delta_s_tm_j: th.delta_s_tm_j_molk,
            r_squared: r2,
            rmse,
            params_summary,
        });
        self.status_msg = match self.lang {
            Lang::En => format!("Added row #{} to Results Table.", self.results_table.len()),
            Lang::Pl => format!("Dodano wiersz #{} do tabeli wyników.", self.results_table.len()),
        };
    }

    fn export_report(&mut self) {
        let Some(ref proc_data) = self.processed else {
            self.error_msg = Some("Run processing first before exporting a report.".into());
            return;
        };
        let Some(path) = FileDialog::new()
            .add_filter("CSV Files", &["csv"])
            .set_file_name("dsc_report.csv")
            .save_file()
        else {
            return;
        };
        let sample_label = self
            .current_sample()
            .map(|s| s.label.as_str())
            .unwrap_or("Sample");
        let sample_path = self.sample_path.as_deref().unwrap_or("");
        let buffer_label = self.current_buffer().map(|b| b.label.as_str());
        let mw = self.mw_kda_str.trim().replace(',', ".").parse().unwrap_or(0.0);
        let vol = self.vol_ml_str.trim().replace(',', ".").parse().unwrap_or(0.0);
        let conc = self.conc_mg_ml_str.trim().replace(',', ".").parse().unwrap_or(0.0);
        let rate = self.rate_c_min_str.trim().replace(',', ".").parse().unwrap_or(0.0);

        match save_full_report(
            &path,
            sample_label,
            sample_path,
            buffer_label,
            proc_data,
            self.fit_result.as_ref(),
            mw,
            vol,
            conc,
            rate,
        ) {
            Ok(()) => {
                self.info_msg = Some((
                    "Report Saved".into(),
                    format!(
                        "Saved *_Summary.csv and *_Curves.csv next to:\n{}",
                        path.display()
                    ),
                ));
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn export_table_csv(&mut self) {
        if self.results_table.is_empty() {
            self.error_msg = Some("Results table is empty.".into());
            return;
        }
        let Some(path) = FileDialog::new()
            .add_filter("CSV Files", &["csv"])
            .set_file_name("dsc_results_table.csv")
            .save_file()
        else {
            return;
        };
        match save_results_table(&path, &self.results_table) {
            Ok(()) => {
                self.info_msg = Some(("Saved".into(), format!("Saved table to {}", path.display())));
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn save_session_dialog(&mut self) {
        let Some(path) = FileDialog::new()
            .add_filter("DSC Session JSON", &["json"])
            .set_file_name("dsc_session.json")
            .save_file()
        else {
            return;
        };
        let state = SessionState {
            version: "2.3.0".into(),
            sample_path: self.sample_path.clone(),
            sample_scan_idx: self.sample_idx,
            buffer_path: self.buffer_path.clone(),
            buffer_scan_idx: self.buffer_idx,
            use_sample_scan_as_buffer: self.use_sample_scan_as_buffer,
            sample_temp_unit: self.sample_temp_unit,
            sample_signal_unit: self.sample_signal_unit,
            mw_kda: self.mw_kda_str.clone(),
            vol_ml: self.vol_ml_str.clone(),
            conc_mg_ml: self.conc_mg_ml_str.clone(),
            rate_c_min: self.rate_c_min_str.clone(),
            num_residues: self.num_residues_str.clone(),
            q_water: self.q_water_str.clone(),
            use_psv: self.use_psv,
            psv_ml_g: self.psv_ml_g_str.clone(),
            t_min: self.t_min_str.clone(),
            t_max: self.t_max_str.clone(),
            baseline_method: self.baseline_method,
            pre_t1: self.pre_t1_str.clone(),
            pre_t2: self.pre_t2_str.clone(),
            post_t1: self.post_t1_str.clone(),
            post_t2: self.post_t2_str.clone(),
            sg_window: self.sg_window_str.clone(),
            excl_enabled: self.excl_enabled,
            excl_t1: self.excl_t1_str.clone(),
            excl_t2: self.excl_t2_str.clone(),
            model_kind: self.model_kind,
            fast_fit: self.fast_fit,
            results_table: self.results_table.clone(),
        };
        match save_session(&path, &state) {
            Ok(()) => {
                self.status_msg = match self.lang {
                    Lang::En => format!("Session saved to {}", path.display()),
                    Lang::Pl => format!("Zapisano sesję do {}", path.display()),
                };
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn load_session_dialog(&mut self) {
        let Some(path) = FileDialog::new()
            .add_filter("DSC Session JSON", &["json"])
            .pick_file()
        else {
            return;
        };
        match load_session(&path) {
            Ok(st) => {
                self.sample_temp_unit = st.sample_temp_unit;
                self.sample_signal_unit = st.sample_signal_unit;
                if let Some(sp) = st.sample_path {
                    self.load_sample_from_path(PathBuf::from(sp));
                    if st.sample_scan_idx < self.sample_scans.len() {
                        self.sample_idx = st.sample_scan_idx;
                    }
                }
                if let Some(bp) = st.buffer_path {
                    self.load_buffer_from_path(PathBuf::from(bp));
                    if st.buffer_scan_idx < self.buffer_scans.len() {
                        self.buffer_idx = st.buffer_scan_idx;
                    }
                }
                self.use_sample_scan_as_buffer = st.use_sample_scan_as_buffer;
                self.mw_kda_str = st.mw_kda;
                self.vol_ml_str = st.vol_ml;
                self.conc_mg_ml_str = st.conc_mg_ml;
                self.metadata_missing_mw = false;
                self.metadata_missing_conc = false;
                self.metadata_warning = None;
                self.conc_hint_mg_ml = None;
                self.rate_c_min_str = st.rate_c_min;
                self.num_residues_str = st.num_residues;
                self.q_water_str = st.q_water;
                self.use_psv = st.use_psv;
                self.psv_ml_g_str = st.psv_ml_g;
                self.t_min_str = st.t_min;
                self.t_max_str = st.t_max;
                self.baseline_method = st.baseline_method;
                self.pre_t1_str = st.pre_t1;
                self.pre_t2_str = st.pre_t2;
                self.post_t1_str = st.post_t1;
                self.post_t2_str = st.post_t2;
                self.sg_window_str = st.sg_window;
                self.excl_enabled = st.excl_enabled;
                self.excl_t1_str = st.excl_t1;
                self.excl_t2_str = st.excl_t2;
                self.model_kind = st.model_kind;
                self.fast_fit = st.fast_fit;
                self.results_table = st.results_table;
                self.reset_model_fields_defaults();
                if !self.sample_scans.is_empty() {
                    self.run_processing(true);
                }
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn handle_pick_click(&mut self, temp_clicked: f64) {
        if self.pick_mode == PickMode::None {
            return;
        }
        if let Some(t1) = self.pick_first_t.take() {
            let (lo, hi) = (t1.min(temp_clicked), t1.max(temp_clicked));
            match self.pick_mode {
                PickMode::AnalysisRange => {
                    self.t_min_str = format!("{lo:.2}");
                    self.t_max_str = format!("{hi:.2}");
                    self.ensure_pre_post_inside_range(lo, hi);
                    self.pick_mode = PickMode::None;
                    self.run_processing_soft(false);
                    self.reset_plots = true;
                    self.status_msg = match self.lang {
                        Lang::En => format!("Analysis range set: [{lo:.2}, {hi:.2}] °C"),
                        Lang::Pl => format!("Ustawiono zakres analizy: [{lo:.2}, {hi:.2}] °C"),
                    };
                }
                PickMode::Pre => {
                    self.pre_t1_str = format!("{lo:.2}");
                    self.pre_t2_str = format!("{hi:.2}");
                    if self.baseline_method == BaselineMethod::MinimumShift {
                        self.baseline_method = BaselineMethod::SigmoidalProgress;
                    }
                    self.pick_mode = PickMode::None;
                    self.run_processing_soft(false);
                    // Preserve any explicit warning from run_processing_soft
                    if !self.status_msg.starts_with('⚠') {
                        self.status_msg = match self.lang {
                            Lang::En => format!("Pre range updated: [{lo:.2}, {hi:.2}] °C — baseline recalculated."),
                            Lang::Pl => format!("Zakres Pre ustawiony: [{lo:.2}, {hi:.2}] °C — przeliczono linię bazową."),
                        };
                    }
                }
                PickMode::Post => {
                    self.post_t1_str = format!("{lo:.2}");
                    self.post_t2_str = format!("{hi:.2}");
                    if self.baseline_method == BaselineMethod::MinimumShift {
                        self.baseline_method = BaselineMethod::SigmoidalProgress;
                    }
                    self.pick_mode = PickMode::None;
                    self.run_processing_soft(false);
                    if !self.status_msg.starts_with('⚠') {
                        self.status_msg = match self.lang {
                            Lang::En => format!("Post range updated: [{lo:.2}, {hi:.2}] °C — baseline recalculated."),
                            Lang::Pl => format!("Zakres Post ustawiony: [{lo:.2}, {hi:.2}] °C — przeliczono linię bazową."),
                        };
                    }
                }
                PickMode::Exclude => {
                    self.excl_enabled = true;
                    self.excl_t1_str = format!("{lo:.2}");
                    self.excl_t2_str = format!("{hi:.2}");
                    self.pick_mode = PickMode::None;
                    self.status_msg = match self.lang {
                        Lang::En => format!("Fit exclusion range set: [{lo:.2}, {hi:.2}] °C (click Fit Model! to apply)."),
                        Lang::Pl => format!("Ustawiono wykluczenie z fitu: [{lo:.2}, {hi:.2}] °C (kliknij Dopasuj!)."),
                    };
                }
                PickMode::None => {}
            }
        } else {
            self.pick_first_t = Some(temp_clicked);
            self.status_msg = match self.lang {
                Lang::En => format!("First point: {temp_clicked:.2} °C — click second boundary."),
                Lang::Pl => format!("Pierwszy punkt: {temp_clicked:.2} °C — kliknij drugą granicę."),
            };
        }
    }
    pub(crate) fn active_overlay_tab_name(&self) -> String {
        let fallback = tr(self.lang, "Set 1", "Zestaw 1");
        self.overlay_tabs
            .get(self.active_overlay_idx)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| fallback.into())
    }

    fn ensure_active_overlay_tab(&mut self) -> usize {
        if self.overlay_tabs.is_empty() {
            let name = tr(self.lang, "Set 1", "Zestaw 1").to_string();
            self.overlay_tabs.push(OverlayTab::new(name));
            self.active_overlay_idx = 0;
        } else if self.active_overlay_idx >= self.overlay_tabs.len() {
            self.active_overlay_idx = self.overlay_tabs.len() - 1;
        }
        self.active_overlay_idx
    }

    pub(crate) fn push_overlay_curve(&mut self, curve: OverlayCurve) {
        let idx = self.ensure_active_overlay_tab();
        self.overlay_tabs[idx].curves.push(curve);
    }

    fn total_overlay_curves(&self) -> usize {
        self.overlay_tabs.iter().map(|t| t.curves.len()).sum()
    }

    pub(crate) fn add_raw_scan_to_overlay(&mut self, scan: &RawScan, prefix: &str) {
        let name = if prefix.is_empty() {
            format!("{} {}", scan.label, scan.direction_str())
        } else {
            format!("{prefix}: {} {}", scan.label, scan.direction_str())
        };
        let color_idx = self.overlay_next_color;
        self.overlay_next_color = self.overlay_next_color.wrapping_add(1);
        self.push_overlay_curve(OverlayCurve {
            name,
            y_unit_label: scan.default_unit.short().to_string(),
            temp_c: scan.temp_c.clone(),
            y: scan.signal.clone(),
            visible: true,
            y_offset: 0.0,
            color_idx,
            mw_kda: scan.mol_weight_kda,
            conc_mg_ml: scan.conc_mg_ml,
            cell_volume_ul: scan.cell_volume_ul,
            rate_c_min: scan.rate_c_min,
            comment: scan.comment.clone(),
        });
    }

    fn add_processed_cp_to_overlay(&mut self) {
        let Some(ref proc_data) = self.processed else {
            self.status_msg = tr(
                self.lang,
                "Subtract buffer first to add Cp_excess.",
                "Najpierw odejmij bufor, aby dodać Cp_ex.",
            )
            .into();
            return;
        };
        let base_lbl = self
            .current_sample()
            .map(|s| s.label.clone())
            .unwrap_or_else(|| "Sample".into());
        let color_idx = self.overlay_next_color;
        self.overlay_next_color = self.overlay_next_color.wrapping_add(1);
        let curve = OverlayCurve {
            name: format!("{base_lbl} (Cp_ex)"),
            y_unit_label: "J/(mol·K)".into(),
            temp_c: proc_data.temp_cp.clone(),
            y: proc_data.cp_excess.clone(),
            visible: true,
            y_offset: 0.0,
            color_idx,
            mw_kda: parse_f64_pl(&self.mw_kda_str),
            conc_mg_ml: parse_f64_pl(&self.conc_mg_ml_str),
            cell_volume_ul: parse_f64_pl(&self.vol_ml_str).map(|v| v * 1000.0),
            rate_c_min: parse_f64_pl(&self.rate_c_min_str),
            comment: String::new(),
        };
        self.push_overlay_curve(curve);
        self.active_tab = ViewTab::Overlay;
        self.reset_plots = true;
        let idx = self.ensure_active_overlay_tab();
        let n = self.overlay_tabs[idx].curves.len();
        let tname = self.overlay_tabs[idx].name.clone();
        self.status_msg = match self.lang {
            Lang::En => format!("Added Cp_excess to '{tname}' ({n} curve(s))."),
            Lang::Pl => format!("Dodano Cp_ex do '{tname}' (krzywych: {n})."),
        };
    }

    fn add_processed_fit_to_overlay(&mut self) {
        let (Some(ref proc_data), Some(ref fr)) = (&self.processed, &self.fit_result) else {
            self.status_msg = tr(
                self.lang,
                "Fit a model first to add the fit curve.",
                "Najpierw dopasuj model, aby dodać krzywą dopasowania.",
            )
            .into();
            return;
        };
        let base_lbl = self
            .current_sample()
            .map(|s| s.label.clone())
            .unwrap_or_else(|| "Sample".into());
        let color_idx = self.overlay_next_color;
        self.overlay_next_color = self.overlay_next_color.wrapping_add(1);
        let curve = OverlayCurve {
            name: format!("{base_lbl} (Fit)"),
            y_unit_label: "J/(mol·K)".into(),
            temp_c: proc_data.temp_cp.clone(),
            y: fr.curve_full.clone(),
            visible: true,
            y_offset: 0.0,
            color_idx,
            mw_kda: parse_f64_pl(&self.mw_kda_str),
            conc_mg_ml: parse_f64_pl(&self.conc_mg_ml_str),
            cell_volume_ul: parse_f64_pl(&self.vol_ml_str).map(|v| v * 1000.0),
            rate_c_min: parse_f64_pl(&self.rate_c_min_str),
            comment: fr.kind.label().to_string(),
        };
        self.push_overlay_curve(curve);
        self.active_tab = ViewTab::Overlay;
        self.reset_plots = true;
        let idx = self.ensure_active_overlay_tab();
        let n = self.overlay_tabs[idx].curves.len();
        let tname = self.overlay_tabs[idx].name.clone();
        self.status_msg = match self.lang {
            Lang::En => format!("Added Fit curve to '{tname}' ({n} curve(s))."),
            Lang::Pl => format!("Dodano krzywą dopasowania do '{tname}' (krzywych: {n})."),
        };
    }

    fn add_files_to_overlay_dialog(&mut self) {
        let Some(paths) = FileDialog::new()
            .set_title("Add Scans to Active Overlay Tab")
            .add_filter(
                "DSC, CSC & Text Files",
                &["dsc", "DSC", "csc", "CSC", "csv", "CSV", "txt", "TXT", "tsv", "TSV"],
            )
            .add_filter("All Files", &["*"])
            .pick_files()
        else {
            return;
        };
        let mut added = 0usize;
        let mut errors = Vec::new();
        let heat_only = self.overlay_heat_only;
        for p in paths {
            match read_dsc_or_ascii(&p, self.sample_temp_unit, self.sample_signal_unit) {
                Ok(scans) => {
                    let fname = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("file")
                        .to_string();
                    let chosen: Vec<RawScan> = if heat_only {
                        let h: Vec<RawScan> = scans.iter().filter(|s| s.is_heating).cloned().collect();
                        if h.is_empty() { scans } else { h }
                    } else {
                        scans
                    };
                    for s in &chosen {
                        self.add_raw_scan_to_overlay(s, &fname);
                        added += 1;
                    }
                }
                Err(e) => errors.push(e),
            }
        }
        if added > 0 {
            self.active_tab = ViewTab::Overlay;
            self.reset_plots = true;
            let idx = self.ensure_active_overlay_tab();
            let n = self.overlay_tabs[idx].curves.len();
            let tname = self.overlay_tabs[idx].name.clone();
            self.status_msg = match self.lang {
                Lang::En => format!("Added {added} curve(s) to '{tname}' ({n} total)."),
                Lang::Pl => format!("Dodano krzywych: {added} do '{tname}' (łącznie: {n})."),
            };
        }
        if !errors.is_empty() {
            self.error_msg = Some(errors.join("\n"));
        }
    }

    fn auto_stack_overlay(&mut self) {
        let tidx = self.ensure_active_overlay_tab();
        let spans: Vec<f64> = self.overlay_tabs[tidx]
            .curves
            .iter()
            .filter(|c| c.visible && !c.y.is_empty())
            .map(|c| {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for &v in &c.y {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
                (hi - lo).max(0.0)
            })
            .collect();
        if spans.is_empty() {
            return;
        }
        let max_span = spans.into_iter().fold(0.0_f64, f64::max);
        let step = if max_span > 1e-9 { max_span * 0.65 } else { 1.0 };
        let mut idx = 0usize;
        for c in &mut self.overlay_tabs[tidx].curves {
            if c.visible {
                c.y_offset = (idx as f64) * step;
                idx += 1;
            }
        }
        self.reset_plots = true;
        self.status_msg = match self.lang {
            Lang::En => format!("Auto-stacked {idx} visible curve(s) with step {step:.3}."),
            Lang::Pl => format!("Rozsunięto {idx} widocznych krzywych (krok {step:.3})."),
        };
    }

    fn export_overlay_dialog(&mut self) {
        let tidx = self.ensure_active_overlay_tab();
        if self.overlay_tabs[tidx].curves.iter().all(|c| !c.visible) {
            self.status_msg = tr(
                self.lang,
                "No visible curves to export.",
                "Brak widocznych krzywych do eksportu.",
            )
            .into();
            return;
        }
        let safe_name = self.overlay_tabs[tidx]
            .name
            .replace(['/', '\\', ':', ' '], "_");
        let Some(path) = FileDialog::new()
            .add_filter("CSV", &["csv"])
            .set_file_name(format!("{safe_name}.csv"))
            .save_file()
        else {
            return;
        };
        match save_overlay_csv(&path, &self.overlay_tabs[tidx].curves) {
            Ok(()) => {
                self.status_msg = match self.lang {
                    Lang::En => format!("Exported comparison CSV to {}", path.display()),
                    Lang::Pl => format!("Wyeksportowano CSV porównania do {}", path.display()),
                };
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn save_dsc_project_dialog(&mut self) {
        if self.sample_scans.is_empty()
            && self.buffer_scans.is_empty()
            && self.project_scans.is_empty()
            && self.project_analyses.is_empty()
            && self.total_overlay_curves() == 0
        {
            self.status_msg = tr(
                self.lang,
                "Nothing to save — load a scan or create an analysis first.",
                "Brak danych do zapisu — wczytaj skan lub utwórz analizę.",
            )
            .into();
            return;
        }
        let default_fname = format!(
            "{}.dscproj",
            self.project_name.trim().replace(['/', '\\', ':', ' '], "_")
        );
        let Some(path) = FileDialog::new()
            .add_filter("DSC Toolbox Project", &["dscproj"])
            .set_file_name(default_fname)
            .save_file()
        else {
            return;
        };
        let proj = DscProjectFile {
            version: "2.4.2".into(),
            project_name: self.project_name.clone(),
            scans: self.project_scans.clone(),
            analyses: self.project_analyses.clone(),
            active_analysis_id: self.active_analysis_id,
            results_table: self.results_table.clone(),
            overlay_tabs: self.overlay_tabs.clone(),
            active_overlay_idx: self.ensure_active_overlay_tab(),
            sample_scans: self.sample_scans.clone(),
            sample_idx: self.sample_idx,
            buffer_scans: self.buffer_scans.clone(),
            buffer_idx: self.buffer_idx,
            use_sample_scan_as_buffer: self.use_sample_scan_as_buffer,
            buffer_from_sample_idx: self.buffer_from_sample_idx,
            sample_temp_unit: self.sample_temp_unit,
            sample_signal_unit: self.sample_signal_unit,
            mw_kda: self.mw_kda_str.clone(),
            vol_ml: self.vol_ml_str.clone(),
            conc_mg_ml: self.conc_mg_ml_str.clone(),
            rate_c_min: self.rate_c_min_str.clone(),
            num_residues: self.num_residues_str.clone(),
            q_water: self.q_water_str.clone(),
            use_psv: self.use_psv,
            psv_ml_g: self.psv_ml_g_str.clone(),
            overlay_curves: Vec::new(),
        };
        let t0 = Instant::now();
        match save_dsc_project(&path, &proj) {
            Ok(()) => {
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("project.dscproj");
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.status_msg = match self.lang {
                    Lang::En => format!("Saved project {fname} ({} scans, {} analyses, {} tab(s)) in {ms:.0} ms.", proj.scans.len(), proj.analyses.len(), proj.overlay_tabs.len()),
                    Lang::Pl => format!("Zapisano projekt {fname} (skanów: {}, analiz: {}, kart: {}) w {ms:.0} ms.", proj.scans.len(), proj.analyses.len(), proj.overlay_tabs.len()),
                };
            }
            Err(e) => self.error_msg = Some(e),
        }
    }

    fn load_dsc_project_dialog(&mut self) {
        let Some(path) = FileDialog::new()
            .add_filter("DSC Toolbox Project", &["dscproj"])
            .pick_file()
        else {
            return;
        };
        let t0 = Instant::now();
        match load_dsc_project(&path) {
            Ok(proj) => {
                let n_lib = proj.scans.len();
                let n_an = proj.analyses.len();
                let n_b = proj.buffer_scans.len();
                self.project_name = proj.project_name;
                self.project_scans = proj.scans;
                self.project_analyses = proj.analyses;
                self.active_analysis_id = proj.active_analysis_id;
                self.proj_selected_analysis_id = proj
                    .active_analysis_id
                    .or_else(|| self.project_analyses.first().map(|a| a.id));
                self.proj_selected_folder = None;
                self.results_table = proj.results_table;

                self.sample_path = Some(path.to_string_lossy().into_owned());
                self.sample_scans = proj.sample_scans;
                self.sample_idx = proj.sample_idx.min(self.sample_scans.len().saturating_sub(1));
                self.buffer_path = if n_b > 0 {
                    Some(path.to_string_lossy().into_owned())
                } else {
                    None
                };
                self.buffer_scans = proj.buffer_scans;
                self.buffer_idx = proj.buffer_idx.min(self.buffer_scans.len().saturating_sub(1));
                self.use_sample_scan_as_buffer = proj.use_sample_scan_as_buffer;
                self.buffer_from_sample_idx = proj
                    .buffer_from_sample_idx
                    .min(self.sample_scans.len().saturating_sub(1));
                self.sample_temp_unit = proj.sample_temp_unit;
                self.sample_signal_unit = proj.sample_signal_unit;
                self.mw_kda_str = proj.mw_kda;
                self.vol_ml_str = proj.vol_ml;
                self.conc_mg_ml_str = proj.conc_mg_ml;
                self.rate_c_min_str = proj.rate_c_min;
                self.num_residues_str = proj.num_residues;
                self.q_water_str = proj.q_water;
                self.use_psv = proj.use_psv;
                self.psv_ml_g_str = proj.psv_ml_g;

                // Restore multi-tab overlay (migrating legacy v2.2.0 single list if present)
                if !proj.overlay_tabs.is_empty() {
                    self.overlay_tabs = proj.overlay_tabs;
                    self.active_overlay_idx = proj
                        .active_overlay_idx
                        .min(self.overlay_tabs.len().saturating_sub(1));
                } else if !proj.overlay_curves.is_empty() {
                    self.overlay_tabs = vec![OverlayTab {
                        name: "Overlay 1".into(),
                        curves: proj.overlay_curves,
                        subtract_first: false,
                    }];
                    self.active_overlay_idx = 0;
                } else {
                    self.overlay_tabs = vec![OverlayTab::new("Overlay 1")];
                    self.active_overlay_idx = 0;
                }
                self.overlay_next_color = self
                    .overlay_tabs
                    .iter()
                    .flat_map(|t| t.curves.iter().map(|c| c.color_idx + 1))
                    .max()
                    .unwrap_or(0);

                self.metadata_missing_mw = false;
                self.metadata_missing_conc = false;
                self.metadata_warning = None;
                self.conc_hint_mg_ml = None;
                self.processed = None;
                self.fit_result = None;
                if let Some(aid) = self.active_analysis_id {
                    self.open_analysis_in_workspace(aid);
                } else if !self.sample_scans.is_empty() {
                    self.suggest_temp_ranges_from_sample();
                    self.active_tab = ViewTab::Raw;
                } else if self.total_overlay_curves() > 0 {
                    self.active_tab = ViewTab::Overlay;
                }
                self.reset_plots = true;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.status_msg = match self.lang {
                    Lang::En => format!("Loaded project '{}' ({n_lib} scans, {n_an} analyses, {} tab(s)) in {ms:.0} ms.", self.project_name, self.overlay_tabs.len()),
                    Lang::Pl => format!("Wczytano projekt '{}' (skanów: {n_lib}, analiz: {n_an}, kart: {}) w {ms:.0} ms.", self.project_name, self.overlay_tabs.len()),
                };
            }
            Err(e) => self.error_msg = Some(e),
        }
    }
}

impl eframe::App for DscApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let lang = self.lang;
        if self.pick_mode != PickMode::None && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.pick_mode = PickMode::None;
            self.pick_first_t = None;
            self.status_msg = tr(lang, "Selection cancelled.", "Anulowano zaznaczanie.").into();
        }
        if let Some(err) = self.error_msg.clone() {
            egui::Window::new(tr(lang, "Error", "Błąd"))
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(&err);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        self.error_msg = None;
                    }
                });
        }
        if let Some((title, msg)) = self.info_msg.clone() {
            egui::Window::new(&title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(&msg);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        self.info_msg = None;
                    }
                });
        }
        if self.show_about {
            egui::Window::new(tr(lang, "About DSC Toolbox 2.4.2", "O programie DSC Toolbox 2.4.2"))
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(egui::RichText::new("DSC Toolbox v2.4.2 (Rust Edition)").strong());
                    ui.label(tr(
                        lang,
                        "Native reader for TA Instruments / CSC Nano DSC (.dsc), NanoAnalyze (.csc), .dscproj & ASCII",
                        "Natywny odczyt plików TA Instruments / CSC Nano DSC (.dsc), NanoAnalyze (.csc), .dscproj i ASCII",
                    ));
                    ui.label(tr(
                        lang,
                        "19 models: Two-State, Scaled (Aw), ΔCp, 2×/3× Deconv., 3-State Seq., Dimer, Irreversible, 2-Step Irrev., Lumry–Eyring, Zimm–Bragg",
                        "19 modeli: dwustanowy, skalowany (Aw), ΔCp, dekonwolucja 2×/3×, trójstanowy, dimer, nieodwracalny, 2-etapowy, Lumry–Eyring, Zimm–Bragg",
                    ));
                    ui.add_space(4.0);
                    ui.label(tr(
                        lang,
                        "Author: Piotr Bruździak, Gdańsk University of Technology",
                        "Autor: Piotr Bruździak, Politechnika Gdańska",
                    ));
                    ui.label(tr(
                        lang,
                        "Contact: piotr.bruzdziak@pg.edu.pl",
                        "Kontakt: piotr.bruzdziak@pg.edu.pl",
                    ));
                    ui.add_space(8.0);
                    if ui.button(tr(lang, "Close", "Zamknij")).clicked() {
                        self.show_about = false;
                    }
                });
        }

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lbl = if self.dark_mode {
                        tr(lang, "Light", "Jasny")
                    } else {
                        tr(lang, "Dark", "Ciemny")
                    };
                    if ui.small_button(lbl).clicked() {
                        self.dark_mode = !self.dark_mode;
                        apply_theme(ctx, self.dark_mode);
                    }
                    if ui.small_button(tr(lang, "About", "O programie")).clicked() {
                        self.show_about = true;
                    }
                    ui.separator();
                    ui.selectable_value(&mut self.lang, Lang::En, "EN");
                    ui.selectable_value(&mut self.lang, Lang::Pl, "PL");
                });
            });
        });

        // Left scrollable control panel
        egui::SidePanel::left("controls")
            .resizable(true)
            .default_width(325.0)
            .min_width(280.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("DSC Toolbox 2.4.2");
                    ui.separator();

                    // 1. Data Loading
                    egui::CollapsingHeader::new(
                        egui::RichText::new(tr(
                            lang,
                            "1. Data Loading (.dsc / CSV)",
                            "1. Wczytywanie danych (.dsc / CSV)",
                        ))
                        .strong(),
                    )
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.button(tr(lang, "Open Sample...", "Otwórz próbkę...")).clicked() {
                                if let Some(p) = Self::open_file_dialog(tr(
                                    lang,
                                    "Open Sample Scan",
                                    "Otwórz skan próbki",
                                )) {
                                    self.load_sample_from_path(p);
                                }
                            }
                            if ui.button(tr(lang, "Open Buffer...", "Otwórz bufor...")).clicked() {
                                if let Some(p) = Self::open_file_dialog(tr(
                                    lang,
                                    "Open Buffer Scan",
                                    "Otwórz skan buforu",
                                )) {
                                    self.load_buffer_from_path(p);
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui
                                .button(tr(lang, "Project Explorer", "Eksplorator projektu"))
                                .on_hover_text(tr(
                                    lang,
                                    "Open the separate Project Explorer window (folders, .dsc/.csc/CSV library, independent analyses, and .dscproj archive)",
                                    "Otwórz osobne okno Eksploratora projektu (katalogi, pliki .dsc/.csc/CSV, niezależne analizy i archiwum .dscproj)",
                                ))
                                .clicked()
                            {
                                self.show_project_explorer = true;
                            }
                            if self.csc_project.is_some()
                                && ui.small_button("CSC").clicked()
                            {
                                self.show_csc_explorer = true;
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.label(tr(lang, "Temp:", "Temp.:"))
                                .on_hover_text(tr(
                                    lang,
                                    "Temperature unit hint used when importing plain-text CSV/TXT files",
                                    "Jednostka temperatury używana przy imporcie plików tekstowych CSV/TXT",
                                ));
                            egui::ComboBox::from_id_salt("csv_temp_unit")
                                .width(50.0)
                                .selected_text(self.sample_temp_unit.label())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.sample_temp_unit, TempUnit::Celsius, "°C");
                                    ui.selectable_value(&mut self.sample_temp_unit, TempUnit::Kelvin, "K");
                                });
                            ui.label(tr(lang, "Unit:", "Jedn.:"));
                            egui::ComboBox::from_id_salt("sig_unit")
                                .width(105.0)
                                .selected_text(self.sample_signal_unit.short())
                                .show_ui(ui, |ui| {
                                    for u in SignalUnit::ALL {
                                        ui.selectable_value(&mut self.sample_signal_unit, u, u.label());
                                    }
                                });
                        });

                        if !self.sample_scans.is_empty() {
                            let cur_lbl = self
                                .current_sample()
                                .map(|s| format!("{} {} ({} pkt)", s.label, dir_label(lang, s.is_heating), s.temp_c.len()))
                                .unwrap_or_default();
                            egui::ComboBox::from_label(tr(lang, "Sample scan", "Skan próbki"))
                                .width(205.0)
                                .selected_text(cur_lbl)
                                .show_ui(ui, |ui| {
                                    for i in 0..self.sample_scans.len() {
                                        let s = &self.sample_scans[i];
                                        let (lo, hi) = s.temp_bounds();
                                        let txt = format!(
                                            "{} {} [{:.0}–{:.0}°C, {} pkt]",
                                            s.label,
                                            dir_label(lang, s.is_heating),
                                            lo,
                                            hi,
                                            s.temp_c.len()
                                        );
                                        if ui.selectable_value(&mut self.sample_idx, i, txt).clicked() {
                                            self.apply_metadata_from_sample();
                                            self.suggest_temp_ranges_from_sample();
                                            self.processed = None;
                                            self.fit_result = None;
                                        }
                                    }
                                });
                        }

                        if ui
                            .checkbox(
                                &mut self.use_sample_scan_as_buffer,
                                tr(
                                    lang,
                                    "Use another scan from sample as buffer / rescan",
                                    "Użyj innego skanu próbki jako bufor / reskan",
                                ),
                            )
                            .changed()
                            && !self.sample_scans.is_empty()
                        {
                            self.run_processing_soft(false);
                        }
                        if self.use_sample_scan_as_buffer && self.sample_scans.len() > 1 {
                            let cur_lbl = self
                                .sample_scans
                                .get(self.buffer_from_sample_idx)
                                .map(|s| format!("{} {}", s.label, dir_label(lang, s.is_heating)))
                                .unwrap_or_default();
                            egui::ComboBox::from_label(tr(lang, "Rescan ref", "Ref. reskanu"))
                                .width(195.0)
                                .selected_text(cur_lbl)
                                .show_ui(ui, |ui| {
                                    for i in 0..self.sample_scans.len() {
                                        if i == self.sample_idx {
                                            continue;
                                        }
                                        let s = &self.sample_scans[i];
                                        let txt = format!("{} {} ({} pkt)", s.label, dir_label(lang, s.is_heating), s.temp_c.len());
                                        if ui.selectable_value(&mut self.buffer_from_sample_idx, i, txt).clicked() {
                                            self.run_processing_soft(false);
                                        }
                                    }
                                });
                        } else if !self.buffer_scans.is_empty() {
                            let cur_lbl = self
                                .buffer_scans
                                .get(self.buffer_idx)
                                .map(|s| format!("{} {} ({} pkt)", s.label, dir_label(lang, s.is_heating), s.temp_c.len()))
                                .unwrap_or_default();
                            egui::ComboBox::from_label(tr(lang, "Buffer scan", "Skan buforu"))
                                .width(195.0)
                                .selected_text(cur_lbl)
                                .show_ui(ui, |ui| {
                                    for i in 0..self.buffer_scans.len() {
                                        let s = &self.buffer_scans[i];
                                        let (lo, hi) = s.temp_bounds();
                                        let txt = format!(
                                            "{} {} [{:.0}–{:.0}°C, {} pkt]",
                                            s.label,
                                            dir_label(lang, s.is_heating),
                                            lo,
                                            hi,
                                            s.temp_c.len()
                                        );
                                        if ui.selectable_value(&mut self.buffer_idx, i, txt).clicked() {
                                            self.run_processing_soft(false);
                                        }
                                    }
                                });
                        }

                        ui.add_space(4.0);
                        if ui
                            .add_enabled(
                                !self.sample_scans.is_empty(),
                                egui::Button::new(
                                    egui::RichText::new(tr(
                                        lang,
                                        "Subtract Buffer & Plot Cp",
                                        "Odejmij bufor i wykreśl Cp",
                                    ))
                                    .strong(),
                                )
                                .min_size(egui::vec2(280.0, 26.0)),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Subtract selected buffer/rescan, convert to molar Cp, and open tab 2 to pick Pre/Post",
                                "Odejmij wybrany bufor/reskan, przelicz na molowe Cp i przejdź do karty 2 (zakresy Pre/Post)",
                            ))
                            .clicked()
                        {
                            self.run_processing_soft(true);
                        }
                    });

                    ui.separator();

                    // 2. Experimental Parameters
                    egui::CollapsingHeader::new(
                        egui::RichText::new(tr(
                            lang,
                            "2. Experimental Parameters",
                            "2. Parametry eksperymentalne",
                        ))
                        .strong(),
                    )
                    .default_open(true)
                    .show(ui, |ui| {
                        egui::Grid::new("exp_params_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                            ui.label("MW [kDa]:");
                            if ui
                                .add(egui::TextEdit::singleline(&mut self.mw_kda_str).desired_width(80.0))
                                .changed()
                                && self.metadata_missing_mw
                            {
                                self.metadata_missing_mw = false;
                                self.rebuild_metadata_warning();
                            }
                            ui.end_row();
                            ui.label(tr(lang, "Cell vol. [mL]:", "Obj. celki [mL]:"));
                            ui.add(egui::TextEdit::singleline(&mut self.vol_ml_str).desired_width(80.0));
                            ui.end_row();
                            ui.label(tr(lang, "Conc. [mg/mL]:", "Stęż. [mg/mL]:"));
                            if ui
                                .add(egui::TextEdit::singleline(&mut self.conc_mg_ml_str).desired_width(80.0))
                                .changed()
                                && (self.metadata_missing_conc || self.conc_hint_mg_ml.is_some())
                            {
                                self.metadata_missing_conc = false;
                                self.conc_hint_mg_ml = None;
                                self.rebuild_metadata_warning();
                            }
                            ui.end_row();
                            ui.label(tr(lang, "Rate [°C/min]:", "Szybkość [°C/min]:"));
                            ui.add(egui::TextEdit::singleline(&mut self.rate_c_min_str).desired_width(80.0));
                            ui.end_row();
                            ui.label(tr(lang, "AA residues (N):", "Reszty AA (N):"));
                            ui.add(egui::TextEdit::singleline(&mut self.num_residues_str).desired_width(80.0));
                            ui.end_row();
                            ui.label(tr(lang, "Water q (ZB):", "Parametr q wody (ZB):"));
                            ui.add(egui::TextEdit::singleline(&mut self.q_water_str).desired_width(80.0));
                            ui.end_row();
                            ui.checkbox(
                                &mut self.use_psv,
                                tr(lang, "PSV [mL/g]:", "PSV [mL/g]:"),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Optional partial specific volume correction (displaced water: +MW·PSV·4.184 J/(mol·K), e.g. lysozyme ~0.703, typical proteins ~0.73). Shifts absolute Cp only; ΔH, Tm, ΔCp and Cp_ex remain unchanged.",
                                "Opcjonalna poprawka cząstkowej objętości właściwej (wyparta woda: +MW·PSV·4.184 J/(mol·K), np. lizozym ~0.703, typowe białka ~0.73). Przesuwa wyłącznie bezwzględne Cp; ΔH, Tm, ΔCp i Cp_ex pozostają bez zmian.",
                            ));
                            ui.add_enabled(
                                self.use_psv,
                                egui::TextEdit::singleline(&mut self.psv_ml_g_str).desired_width(80.0),
                            );
                            ui.end_row();
                        });
                        if let Some(ref warn) = self.metadata_warning {
                            let color = if self.dark_mode {
                                egui::Color32::from_rgb(240, 185, 70)
                            } else {
                                egui::Color32::from_rgb(165, 95, 0)
                            };
                            ui.add_space(3.0);
                            ui.label(egui::RichText::new(warn).small().color(color));
                        }
                        if let Some(hint) = self.conc_hint_mg_ml {
                            let lbl = match lang {
                                Lang::En => format!("Use {} mg/mL from name", Self::format_compact_f64(hint)),
                                Lang::Pl => format!("Użyj {} mg/mL z nazwy", Self::format_compact_f64(hint)),
                            };
                            if ui.small_button(lbl).clicked() {
                                self.conc_mg_ml_str = Self::format_compact_f64(hint);
                                self.metadata_missing_conc = false;
                                self.conc_hint_mg_ml = None;
                                self.rebuild_metadata_warning();
                                if self.processed.is_some() {
                                    self.run_processing_soft(false);
                                }
                            }
                        }
                        if ui
                            .small_button(tr(
                                lang,
                                "Reload metadata from file",
                                "Przeładuj metadane z pliku",
                            ))
                            .clicked()
                        {
                            self.apply_metadata_from_sample();
                        }
                    });

                    ui.separator();

                    // 3. Analysis Range & Baseline
                    egui::CollapsingHeader::new(
                        egui::RichText::new(tr(
                            lang,
                            "3. Analysis Range & Baseline",
                            "3. Zakres analizy i linia bazowa",
                        ))
                        .strong(),
                    )
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(tr(
                                lang,
                                "Step A — Analysis range (trim scan ends):",
                                "Krok A — Zakres analizy (przytnij końce skanu):",
                            ))
                            .small()
                            .weak(),
                        );
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut self.t_min_str).desired_width(50.0));
                            ui.label("–");
                            ui.add(egui::TextEdit::singleline(&mut self.t_max_str).desired_width(50.0));
                            ui.label("°C");
                            let active = self.pick_mode == PickMode::AnalysisRange;
                            if pick_button(ui, active, tr(lang, "Pick Range", "Wskaż zakres")).clicked() {
                                if active {
                                    self.pick_mode = PickMode::None;
                                    self.pick_first_t = None;
                                } else {
                                    self.pick_mode = PickMode::AnalysisRange;
                                    self.pick_first_t = None;
                                    if self.processed.is_none() && !self.sample_scans.is_empty() {
                                        self.run_processing_soft(false);
                                    }
                                    if !matches!(self.active_tab, ViewTab::Raw | ViewTab::Baseline) {
                                        self.active_tab = ViewTab::Raw;
                                    }
                                    self.status_msg = tr(
                                        lang,
                                        "Pick ANALYSIS RANGE: click 2 points (LMB) on Raw or Cp plot (Esc cancels).",
                                        "Wskaż ZAKRES ANALIZY: kliknij 2 punkty (LPM) na wykresie surowym lub Cp (Esc anuluje).",
                                    )
                                    .into();
                                }
                            }
                            if ui
                                .small_button(tr(lang, "Full", "Pełny"))
                                .on_hover_text(tr(
                                    lang,
                                    "Reset analysis range to full overlapping scan",
                                    "Przywróć pełny wspólny zakres temperatur",
                                ))
                                .clicked()
                            {
                                self.set_full_analysis_range();
                            }
                        });

                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(tr(
                                lang,
                                "Step B — Baseline:",
                                "Krok B — Linia bazowa:",
                            ))
                            .small()
                            .weak(),
                        );
                        let prev_bl = self.baseline_method;
                        egui::ComboBox::from_label(tr(lang, "Method", "Metoda"))
                            .width(195.0)
                            .selected_text(self.baseline_method.label_i18n(lang))
                            .show_ui(ui, |ui| {
                                for m in BaselineMethod::ALL {
                                    ui.selectable_value(&mut self.baseline_method, m, m.label_i18n(lang));
                                }
                            });
                        if self.baseline_method != prev_bl && !self.sample_scans.is_empty() {
                            self.run_processing_soft(false);
                        }

                        if self.baseline_method != BaselineMethod::MinimumShift {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Pre: ").color(egui::Color32::from_rgb(80, 200, 120)));
                                ui.add(egui::TextEdit::singleline(&mut self.pre_t1_str).desired_width(48.0));
                                ui.add(egui::TextEdit::singleline(&mut self.pre_t2_str).desired_width(48.0));
                                let active = self.pick_mode == PickMode::Pre;
                                if pick_button(ui, active, tr(lang, "Pick Pre", "Wskaż Pre")).clicked() {
                                    if active {
                                        self.pick_mode = PickMode::None;
                                        self.pick_first_t = None;
                                    } else {
                                        if self.processed.is_none() && !self.sample_scans.is_empty() {
                                            self.run_processing_soft(false);
                                        }
                                        self.pick_mode = PickMode::Pre;
                                        self.pick_first_t = None;
                                        self.active_tab = ViewTab::Baseline;
                                        self.status_msg = tr(
                                            lang,
                                            "Pick PRE: click 2 points (LMB) on tab 2 Cp plot (Esc cancels).",
                                            "Wskaż PRE: kliknij 2 punkty (LPM) na karcie 2 Cp (Esc anuluje).",
                                        )
                                        .into();
                                    }
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Post:").color(egui::Color32::from_rgb(230, 120, 120)));
                                ui.add(egui::TextEdit::singleline(&mut self.post_t1_str).desired_width(48.0));
                                ui.add(egui::TextEdit::singleline(&mut self.post_t2_str).desired_width(48.0));
                                let active = self.pick_mode == PickMode::Post;
                                if pick_button(ui, active, tr(lang, "Pick Post", "Wskaż Post")).clicked() {
                                    if active {
                                        self.pick_mode = PickMode::None;
                                        self.pick_first_t = None;
                                    } else {
                                        if self.processed.is_none() && !self.sample_scans.is_empty() {
                                            self.run_processing_soft(false);
                                        }
                                        self.pick_mode = PickMode::Post;
                                        self.pick_first_t = None;
                                        self.active_tab = ViewTab::Baseline;
                                        self.status_msg = tr(
                                            lang,
                                            "Pick POST: click 2 points (LMB) on tab 2 Cp plot (Esc cancels).",
                                            "Wskaż POST: kliknij 2 punkty (LPM) na karcie 2 Cp (Esc anuluje).",
                                        )
                                        .into();
                                    }
                                }
                            });
                            if self.baseline_method == BaselineMethod::SigmoidalProgress {
                                ui.horizontal(|ui| {
                                    ui.label(tr(lang, "SG smooth window:", "Okno wygł. SG:"));
                                    ui.add(egui::TextEdit::singleline(&mut self.sg_window_str).desired_width(48.0));
                                });
                            }
                        }
                        if ui
                            .add_sized(
                                [280.0, 26.0],
                                egui::Button::new(
                                    egui::RichText::new(tr(
                                        lang,
                                        "Update Baseline",
                                        "Odśwież linię bazową",
                                    ))
                                    .strong(),
                                ),
                            )
                            .clicked()
                        {
                            self.run_processing(true);
                        }
                    });

                    ui.separator();

                    // 4. Model Fitting
                    egui::CollapsingHeader::new(
                        egui::RichText::new(tr(lang, "4. Model Fitting", "4. Dopasowanie modelu"))
                            .strong(),
                    )
                    .default_open(true)
                    .show(ui, |ui| {
                        let prev_kind = self.model_kind;
                        egui::ComboBox::from_label("Model")
                            .width(215.0)
                            .selected_text(self.model_kind.label_i18n(lang))
                            .show_ui(ui, |ui| {
                                for k in ModelKind::ALL {
                                    ui.selectable_value(&mut self.model_kind, k, k.label_i18n(lang));
                                }
                            });
                        if self.model_kind != prev_kind {
                            self.reset_model_fields_defaults();
                        }
                        ui.horizontal(|ui| {
                            ui.checkbox(
                                &mut self.fast_fit,
                                tr(lang, "Fast fit (≤1000 pts)", "Szybki fit (≤1000 pkt)"),
                            );
                            ui.checkbox(
                                &mut self.show_p0_preview,
                                tr(lang, "Live p0 preview", "Podgląd p0 na żywo"),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Draw the initial guess (p0) and multi-peak components live on tab 3 while dragging parameters",
                                "Rysuj krzywą startową (p0) i składowe na żywo na karcie 3 podczas przeciągania parametrów",
                            ));
                        });

                        ui.horizontal(|ui| {
                            ui.checkbox(
                                &mut self.excl_enabled,
                                tr(lang, "Exclude from fit:", "Wyklucz z fitu:"),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Optional: ignore a corrupted/clipped region (e.g. high-T instrument drop or bubble spike) during model fitting without altering the baseline.",
                                "Opcjonalnie: pomiń zniekształcony zakres (np. ścięcie piku lub pęcherzyk) przy dopasowaniu modelu bez zmiany linii bazowej.",
                            ));
                            ui.add(egui::TextEdit::singleline(&mut self.excl_t1_str).desired_width(44.0));
                            ui.add(egui::TextEdit::singleline(&mut self.excl_t2_str).desired_width(44.0));
                            let active = self.pick_mode == PickMode::Exclude;
                            if pick_button(ui, active, tr(lang, "Pick Excl.", "Wskaż wykl."))
                                .on_hover_text(tr(
                                    lang,
                                    "Click 2 points on tab 3 Peak plot to exclude an artifact range from fitting",
                                    "Kliknij 2 punkty na karcie 3, aby wykluczyć zakres z dopasowania",
                                ))
                                .clicked()
                            {
                                if active {
                                    self.pick_mode = PickMode::None;
                                    self.pick_first_t = None;
                                } else {
                                    if self.processed.is_none() && !self.sample_scans.is_empty() {
                                        self.run_processing_soft(false);
                                    }
                                    self.pick_mode = PickMode::Exclude;
                                    self.pick_first_t = None;
                                    self.active_tab = ViewTab::Fit;
                                    self.status_msg = tr(
                                        lang,
                                        "Pick EXCLUDE: click 2 points (LMB) on tab 3 Peak plot to ignore in fit (Esc cancels).",
                                        "Wskaż WYKLUCZENIE: kliknij 2 punkty (LPM) na karcie 3 (Esc anuluje).",
                                    )
                                    .into();
                                }
                            }
                        });

                        let pnames = self.model_kind.param_names();
                        if self.p0_strs.len() != pnames.len() {
                            self.reset_model_fields_defaults();
                        }
                        let mut any_p0_changed = false;
                        egui::Grid::new("model_p0_grid").num_columns(4).spacing([4.0, 2.0]).show(ui, |ui| {
                            ui.label(egui::RichText::new("Param").small().strong());
                            ui.label(
                                egui::RichText::new(tr(lang, "p0 (drag)", "p0 (przec.)"))
                                    .small()
                                    .strong(),
                            );
                            ui.label(egui::RichText::new("min").small().strong());
                            ui.label(egui::RichText::new("max").small().strong());
                            ui.end_row();
                            for (i, nm) in pnames.iter().enumerate() {
                                let short = nm.split(' ').next().unwrap_or(nm);
                                ui.label(egui::RichText::new(short).small());
                                let lo_val = parse_f64_pl(&self.lo_strs[i]).unwrap_or(f64::NEG_INFINITY);
                                let hi_val = parse_f64_pl(&self.hi_strs[i]).unwrap_or(f64::INFINITY).max(lo_val);
                                let mut cur_val = parse_f64_pl(&self.p0_strs[i]).unwrap_or(0.0);
                                let drag_resp = ui
                                    .add(
                                        egui::DragValue::new(&mut cur_val)
                                            .speed(param_drag_speed(nm))
                                            .range(lo_val..=hi_val)
                                            .max_decimals(3),
                                    )
                                    .on_hover_text(tr(
                                        lang,
                                        "Drag left/right to tune live (Shift = fine), or click to type",
                                        "Przeciągnij lewo/prawo na żywo (Shift = dokładnie) lub kliknij, aby wpisać",
                                    ));
                                if drag_resp.changed() {
                                    self.p0_strs[i] = format!("{cur_val:.4}");
                                    any_p0_changed = true;
                                }
                                ui.add(egui::TextEdit::singleline(&mut self.lo_strs[i]).desired_width(54.0));
                                ui.add(egui::TextEdit::singleline(&mut self.hi_strs[i]).desired_width(54.0));
                                ui.end_row();
                            }
                        });
                        if any_p0_changed && self.processed.is_some() {
                            self.show_p0_preview = true;
                            self.active_tab = ViewTab::Fit;
                        }

                        ui.horizontal(|ui| {
                            if ui.button(tr(lang, "Auto Guess", "Auto-zgad.")).clicked() {
                                self.reset_model_fields_defaults();
                            }
                            if ui
                                .add_enabled(
                                    self.fit_result.is_some(),
                                    egui::Button::new("Fit -> p0"),
                                )
                                .on_hover_text(tr(
                                    lang,
                                    "Copy the latest fitted parameters into p0 for fine manual tuning",
                                    "Skopiuj dopasowane parametry do p0 w celu ręcznej korekty",
                                ))
                                .clicked()
                            {
                                if let Some(ref fr) = self.fit_result {
                                    self.p0_strs = fr.params.iter().map(|v| format!("{v:.4}")).collect();
                                    self.show_p0_preview = true;
                                }
                            }
                            if ui
                                .add_sized(
                                    [105.0, 26.0],
                                    egui::Button::new(
                                        egui::RichText::new(tr(lang, "Fit Model!", "Dopasuj!"))
                                            .strong(),
                                    ),
                                )
                                .clicked()
                            {
                                self.run_fit();
                            }
                        });
                        if ui
                            .button(tr(
                                lang,
                                "Add Current Result to Table",
                                "Dodaj wynik do tabeli",
                            ))
                            .clicked()
                        {
                            self.add_current_to_table();
                        }
                    });

                    ui.separator();

                    // 5. Export & Session
                    egui::CollapsingHeader::new(
                        egui::RichText::new(tr(lang, "5. Export & Session", "5. Eksport i sesja"))
                            .strong(),
                    )
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.button(tr(lang, "Save Report (CSV)", "Raport (CSV)")).clicked() {
                                self.export_report();
                            }
                            if ui.button(tr(lang, "Export Table", "Eksportuj tabelę")).clicked() {
                                self.export_table_csv();
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui.button(tr(lang, "Save Session", "Zapisz sesję")).clicked() {
                                self.save_session_dialog();
                            }
                            if ui.button(tr(lang, "Load Session", "Wczytaj sesję")).clicked() {
                                self.load_session_dialog();
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui
                                .button(tr(lang, "Save as Analysis", "Zapisz jako analizę"))
                                .on_hover_text(tr(
                                    lang,
                                    "Save current sample, buffer, parameters, baseline, fit, and curves as a new independent analysis in Project Explorer",
                                    "Zapisz bieżącą próbkę, bufor, parametry, linię bazową, fit i krzywe jako niezależną analizę w Eksploratorze projektu",
                                ))
                                .clicked()
                            {
                                let id = self.capture_current_analysis(None, None);
                                self.status_msg = match lang {
                                    Lang::En => format!(
                                        "Saved workspace as Analysis #{id} ({} total in project).",
                                        self.project_analyses.len()
                                    ),
                                    Lang::Pl => format!(
                                        "Zapisano jako analizę #{id} (łącznie {} w projekcie).",
                                        self.project_analyses.len()
                                    ),
                                };
                            }
                            if let Some(aid) = self.active_analysis_id {
                                if ui
                                    .button(tr(lang, "Update", "Aktualizuj"))
                                    .on_hover_text(tr(
                                        lang,
                                        "Update the active project analysis with current workspace settings & results",
                                        "Zaktualizuj aktywną analizę projektu bieżącymi ustawieniami i wynikami",
                                    ))
                                    .clicked()
                                {
                                    self.capture_current_analysis(Some(aid), None);
                                    self.status_msg = match lang {
                                        Lang::En => format!("Updated Analysis #{aid}."),
                                        Lang::Pl => format!("Zaktualizowano analizę #{aid}."),
                                    };
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui
                                .button(tr(lang, "Save Project (.dscproj)", "Zapisz projekt (.dscproj)"))
                                .on_hover_text(tr(
                                    lang,
                                    "Save self-contained gzipped project with scan folders, independent analyses, results table, and all overlay tabs",
                                    "Zapisz samodzielne archiwum projektu (.dscproj) ze skanami, analizami, tabelą wyników i wszystkimi kartami porównania",
                                ))
                                .clicked()
                            {
                                self.save_dsc_project_dialog();
                            }
                            if ui
                                .button(tr(lang, "Open Project", "Otwórz projekt"))
                                .on_hover_text(tr(
                                    lang,
                                    "Open a self-contained .dscproj project archive",
                                    "Otwórz archiwum projektu .dscproj",
                                ))
                                .clicked()
                            {
                                self.load_dsc_project_dialog();
                            }
                        });
                    });
                });
            });

        // Right main panel with tabs + thermodynamic summary bar
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.active_tab,
                    ViewTab::Raw,
                    tr(lang, "1. Raw / Buffer", "1. Surowe / Bufor"),
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    ViewTab::Baseline,
                    tr(lang, "2. Cp & Baseline", "2. Cp i linia baz."),
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    ViewTab::Fit,
                    tr(lang, "3. Peak & Fit", "3. Pik i fit"),
                );
                ui.selectable_value(&mut self.active_tab, ViewTab::Gibbs, "4. ΔG(T)");
                ui.selectable_value(
                    &mut self.active_tab,
                    ViewTab::Table,
                    format!(
                        "{} ({})",
                        tr(lang, "5. Results", "5. Wyniki"),
                        self.results_table.len()
                    ),
                );
                let overlay_total = self.total_overlay_curves();
                ui.selectable_value(
                    &mut self.active_tab,
                    ViewTab::Overlay,
                    format!(
                        "{} ({overlay_total})",
                        tr(lang, "6. Overlay", "6. Porównanie")
                    ),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button(tr(lang, "Reset Zoom", "Reset zoomu"))
                        .clicked()
                    {
                        self.reset_plots = true;
                    }
                    ui.label(
                        egui::RichText::new(tr(
                            lang,
                            "LMB: Box Zoom · RMB: Pan · Dbl-Click: Reset",
                            "LPM: Zoom · PPM: Przesuwanie · 2×Klik: Reset",
                        ))
                        .small()
                        .weak(),
                    );
                });
            });
            ui.separator();

            // Thermodynamic summary banner
            if let Some(ref proc_data) = self.processed {
                let th = &proc_data.thermo;
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new(format!("Tm = {:.2} °C", th.tm_c)).strong());
                    ui.separator();
                    ui.label(format!("ΔH_cal = {:.2} kJ/mol", th.delta_h_cal_j_mol / 1000.0));
                    ui.separator();
                    ui.label(format!("ΔH_vH = {:.2} kJ/mol", th.delta_h_vh_j_mol / 1000.0));
                    ui.separator();
                    ui.label(format!("CU = {:.3}", th.cooperativity_ratio));
                    ui.separator();
                    ui.label(format!("ΔCp = {:.2} kJ/(mol·K)", th.delta_cp_j_molk / 1000.0));
                    ui.separator();
                    ui.label(format!("ΔS(Tm) = {:.1} J/(mol·K)", th.delta_s_tm_j_molk));
                    if let Some(tc) = th.t_cold_c {
                        ui.separator();
                        ui.label(format!("T_cold ≈ {:.1} °C", tc));
                    }
                });
                ui.separator();
            }

            // Active selection banner (makes picking state unmistakable)
            if self.pick_mode != PickMode::None {
                let step = if self.pick_first_t.is_some() { "2/2" } else { "1/2" };
                let label = match self.pick_mode {
                    PickMode::AnalysisRange => tr(lang, "ANALYSIS RANGE", "ZAKRES ANALIZY"),
                    PickMode::Pre => tr(lang, "PRE BASELINE", "LINIA BAZOWA PRE"),
                    PickMode::Post => tr(lang, "POST BASELINE", "LINIA BAZOWA POST"),
                    PickMode::Exclude => tr(lang, "FIT EXCLUSION RANGE", "WYKLUCZENIE Z FITU"),
                    PickMode::None => "",
                };
                ui.horizontal(|ui| {
                    let msg = match lang {
                        Lang::En => format!("▶ Picking {label} (click {step} with LMB on plot — Esc to cancel)"),
                        Lang::Pl => format!("▶ Zaznaczanie: {label} (klik {step} LPM na wykresie — Esc anuluje)"),
                    };
                    ui.colored_label(
                        egui::Color32::from_rgb(255, 210, 70),
                        egui::RichText::new(msg).strong(),
                    );
                    if ui.small_button(tr(lang, "Cancel", "Anuluj")).clicked() {
                        self.pick_mode = PickMode::None;
                        self.pick_first_t = None;
                        self.status_msg = tr(lang, "Selection cancelled.", "Anulowano zaznaczanie.").into();
                    }
                });
                ui.separator();
            }

            let mut clicked_temp: Option<f64> = None;

            match self.active_tab {
                ViewTab::Raw => {
                    let picking_range = self.pick_mode == PickMode::AnalysisRange;
                    let p = make_dsc_plot("raw_plot", self.reset_plots, !picking_range)
                        .legend(Legend::default().position(Corner::LeftTop))
                        .x_axis_label(tr(lang, "Temperature (°C)", "Temperatura (°C)"))
                        .y_axis_label(format!(
                            "{} ({})",
                            tr(lang, "Signal", "Sygnał"),
                            self.sample_signal_unit.short()
                        ));
                    p.show(ui, |plot_ui| {
                        handle_right_drag_pan(plot_ui);
                        if let Some(s) = self.current_sample() {
                            let pts: PlotPoints = downsample_lttb(&s.temp_c, &s.signal, MAX_PLOT_POINTS).into();
                            plot_ui.line(Line::new(pts).name(format!("{}: {}", tr(lang, "Sample", "Próbka"), s.label)).width(1.6_f32));
                        }
                        if let Some(b) = self.current_buffer() {
                            let pts: PlotPoints = downsample_lttb(&b.temp_c, &b.signal, MAX_PLOT_POINTS).into();
                            plot_ui.line(
                                Line::new(pts)
                                    .name(format!("{}: {}", tr(lang, "Buffer", "Bufor"), b.label))
                                    .style(LineStyle::Dashed { length: 5.0 })
                                    .width(1.3_f32),
                            );
                        }
                        if let Some(ref pd) = self.processed {
                            let pts: PlotPoints = downsample_lttb(&pd.temp_sub, &pd.sig_sub, MAX_PLOT_POINTS).into();
                            plot_ui.line(Line::new(pts).name(tr(lang, "Sample − Buffer", "Próbka − Bufor")).width(1.8_f32));
                        }
                        // Highlight current analysis range on Raw tab
                        if let (Some(t1), Some(t2)) = (parse_f64_pl(&self.t_min_str), parse_f64_pl(&self.t_max_str)) {
                            let edge = egui::Color32::from_rgba_unmultiplied(100, 180, 255, 180);
                            plot_ui.vline(VLine::new(t1.min(t2)).color(edge).style(LineStyle::Dashed { length: 4.0 }));
                            plot_ui.vline(VLine::new(t1.max(t2)).color(edge).style(LineStyle::Dashed { length: 4.0 }));
                        }
                        if picking_range {
                            if let Some(t1) = self.pick_first_t {
                                plot_ui.vline(
                                    VLine::new(t1)
                                        .color(egui::Color32::from_rgb(255, 220, 80))
                                        .style(LineStyle::Dashed { length: 4.0 }),
                                );
                            }
                            if plot_ui.response().clicked() {
                                if let Some(pos) = plot_ui.pointer_coordinate() {
                                    clicked_temp = Some(pos.x);
                                }
                            }
                        }
                    });
                }
                ViewTab::Baseline => {
                    let picking = matches!(self.pick_mode, PickMode::Pre | PickMode::Post | PickMode::AnalysisRange);
                    let mut band_pre: Option<(egui::Rect, egui::Rect)> = None;
                    let mut band_post: Option<(egui::Rect, egui::Rect)> = None;
                    let p = make_dsc_plot("baseline_plot", self.reset_plots, !picking)
                        .legend(Legend::default().position(Corner::LeftTop))
                        .x_axis_label(tr(lang, "Temperature (°C)", "Temperatura (°C)"))
                        .y_axis_label("Cp [kJ/(mol·K)]");
                    p.show(ui, |plot_ui| {
                        handle_right_drag_pan(plot_ui);
                        if let Some(ref pd) = self.processed {
                            if self.baseline_method != BaselineMethod::MinimumShift {
                                if let (Some(a), Some(b)) = (parse_f64_pl(&self.pre_t1_str), parse_f64_pl(&self.pre_t2_str)) {
                                    band_pre = compute_band_rect(plot_ui, a, b);
                                }
                                if let (Some(a), Some(b)) = (parse_f64_pl(&self.post_t1_str), parse_f64_pl(&self.post_t2_str)) {
                                    band_post = compute_band_rect(plot_ui, a, b);
                                }
                            }

                            let cp_kj: Vec<f64> = pd.cp_molar.iter().map(|&v| v * 1e-3).collect();
                            let cp_pts: PlotPoints =
                                downsample_lttb(&pd.temp_cp, &cp_kj, MAX_PLOT_POINTS).into();
                            plot_ui.line(Line::new(cp_pts).name(tr(lang, "Molar Cp", "Molowe Cp")).width(1.6_f32));

                            let bl_kj: Vec<f64> = pd.baseline.iter().map(|&v| v * 1e-3).collect();
                            let bl_pts: PlotPoints =
                                downsample_lttb(&pd.temp_cp, &bl_kj, MAX_PLOT_POINTS).into();
                            plot_ui.line(
                                Line::new(bl_pts)
                                    .name(tr(lang, "Baseline", "Linia bazowa"))
                                    .width(1.8_f32)
                                    .color(egui::Color32::from_rgb(244, 162, 97)),
                            );
                            if self.baseline_method != BaselineMethod::MinimumShift {
                                let pre_kj: Vec<f64> = pd.pre_line.iter().map(|&v| v * 1e-3).collect();
                                let post_kj: Vec<f64> = pd.post_line.iter().map(|&v| v * 1e-3).collect();
                                let pre_pts: PlotPoints =
                                    downsample_lttb(&pd.temp_cp, &pre_kj, 200).into();
                                let post_pts: PlotPoints =
                                    downsample_lttb(&pd.temp_cp, &post_kj, 200).into();
                                plot_ui.line(
                                    Line::new(pre_pts)
                                        .name(tr(lang, "Pre fit", "Dopas. Pre"))
                                        .style(LineStyle::Dashed { length: 4.0 })
                                        .width(1.0_f32),
                                );
                                plot_ui.line(
                                    Line::new(post_pts)
                                        .name(tr(lang, "Post fit", "Dopas. Post"))
                                        .style(LineStyle::Dashed { length: 4.0 })
                                        .width(1.0_f32),
                                );
                            }
                            if picking {
                                if let Some(t1) = self.pick_first_t {
                                    plot_ui.vline(
                                        VLine::new(t1)
                                            .color(egui::Color32::from_rgb(255, 220, 80))
                                            .style(LineStyle::Dashed { length: 4.0 }),
                                    );
                                }
                            }
                        }
                        if picking && plot_ui.response().clicked() {
                            if let Some(pos) = plot_ui.pointer_coordinate() {
                                clicked_temp = Some(pos.x);
                            }
                        }
                    });
                    if let Some((frame, band)) = band_pre {
                        paint_band(
                            ui,
                            frame,
                            band,
                            egui::Color32::from_rgba_unmultiplied(80, 200, 120, 9),
                            egui::Color32::from_rgba_unmultiplied(80, 200, 120, 65),
                        );
                    }
                    if let Some((frame, band)) = band_post {
                        paint_band(
                            ui,
                            frame,
                            band,
                            egui::Color32::from_rgba_unmultiplied(230, 120, 120, 9),
                            egui::Color32::from_rgba_unmultiplied(230, 120, 120, 65),
                        );
                    }
                }
                ViewTab::Fit => {
                    let avail = ui.available_size();
                    let main_h = (avail.y * 0.62).max(200.0);
                    let res_h = (avail.y * 0.24).max(110.0);
                    let picking = self.pick_mode == PickMode::Exclude;

                    ui.allocate_ui(egui::vec2(avail.x, main_h), |ui| {
                        let mut band_excl: Option<(egui::Rect, egui::Rect)> = None;
                        let p = make_dsc_plot("fit_plot", self.reset_plots, !picking)
                            .legend(Legend::default().position(Corner::LeftTop))
                            .x_axis_label(tr(lang, "Temperature (°C)", "Temperatura (°C)"))
                            .y_axis_label("Cp_ex [kJ/(mol·K)]");
                        p.show(ui, |plot_ui| {
                            handle_right_drag_pan(plot_ui);
                            if let Some(ref pd) = self.processed {
                                let obs_kj: Vec<f64> = pd.cp_excess.iter().map(|&v| v * 1e-3).collect();
                                let obs_pts: PlotPoints =
                                    downsample_lttb(&pd.temp_cp, &obs_kj, MAX_PLOT_POINTS).into();
                                plot_ui.line(Line::new(obs_pts).name(tr(lang, "Cp_ex (obs)", "Cp_ex (pomiar)")).width(1.5_f32));
                                if self.excl_enabled {
                                    if let (Some(a), Some(b)) = (parse_f64_pl(&self.excl_t1_str), parse_f64_pl(&self.excl_t2_str)) {
                                        band_excl = compute_band_rect(plot_ui, a, b);
                                    }
                                }
                                if picking {
                                    if let Some(t1) = self.pick_first_t {
                                        plot_ui.vline(
                                            VLine::new(t1)
                                                .color(egui::Color32::from_rgb(255, 220, 80))
                                                .style(LineStyle::Dashed { length: 4.0 }),
                                        );
                                    }
                                }
                                if self.show_p0_preview {
                                    let p0_vals: Vec<f64> = self
                                        .p0_strs
                                        .iter()
                                        .map(|s| parse_f64_pl(s).unwrap_or(0.0))
                                        .collect();
                                    if p0_vals.len() == self.model_kind.param_names().len() {
                                        let ctx = self.fit_context();
                                        // Evaluate p0 on <= 400 evenly spaced points for crisp 60 FPS preview
                                        let n_prev = pd.temp_cp.len().min(400);
                                        let t_prev: Vec<f64> = (0..n_prev)
                                            .map(|i| {
                                                let idx = (i * (pd.temp_cp.len() - 1)) / (n_prev - 1).max(1);
                                                pd.temp_cp[idx]
                                            })
                                            .collect();
                                        let y_prev = eval_model(self.model_kind, &t_prev, &p0_vals, &ctx);
                                        let prev_pts: PlotPoints = t_prev
                                            .iter()
                                            .zip(y_prev.iter())
                                            .map(|(&x, &y)| [x, y * 1e-3])
                                            .collect();
                                        plot_ui.line(
                                            Line::new(prev_pts)
                                                .name(tr(lang, "Initial guess (p0)", "Krzywa start. (p0)"))
                                                .color(egui::Color32::from_rgba_unmultiplied(255, 209, 102, 220))
                                                .style(LineStyle::Dashed { length: 6.0 })
                                                .width(1.6_f32),
                                        );
                                        for (nm, comp) in eval_components(self.model_kind, &t_prev, &p0_vals, &ctx) {
                                            let cp_pts: PlotPoints = t_prev
                                                .iter()
                                                .zip(comp.iter())
                                                .map(|(&x, &y)| [x, y * 1e-3])
                                                .collect();
                                            plot_ui.line(
                                                Line::new(cp_pts)
                                                    .name(format!("p0 {nm}"))
                                                    .style(LineStyle::Dotted { spacing: 4.0 })
                                                    .width(1.2_f32),
                                            );
                                        }
                                    }
                                }
                                if let Some(ref fr) = self.fit_result {
                                    let fit_kj: Vec<f64> = fr.curve_full.iter().map(|&v| v * 1e-3).collect();
                                    let fit_pts: PlotPoints =
                                        downsample_lttb(&pd.temp_cp, &fit_kj, MAX_PLOT_POINTS).into();
                                    plot_ui.line(
                                        Line::new(fit_pts)
                                            .name(format!(
                                                "{}: {} (R²={:.5})",
                                                tr(lang, "Fit", "Dopas."),
                                                fr.kind.label_i18n(lang),
                                                fr.r_squared
                                            ))
                                            .color(egui::Color32::from_rgb(231, 111, 81))
                                            .width(2.0_f32),
                                    );
                                    for (nm, comp) in &fr.components_full {
                                        let comp_kj: Vec<f64> = comp.iter().map(|&v| v * 1e-3).collect();
                                        let c_pts: PlotPoints =
                                            downsample_lttb(&pd.temp_cp, &comp_kj, MAX_PLOT_POINTS).into();
                                        plot_ui.line(
                                            Line::new(c_pts)
                                                .name(nm)
                                                .style(LineStyle::Dashed { length: 5.0 })
                                                .width(1.3_f32),
                                        );
                                    }
                                }
                            }
                            if picking && plot_ui.response().clicked() {
                                if let Some(pos) = plot_ui.pointer_coordinate() {
                                    clicked_temp = Some(pos.x);
                                }
                            }
                        });
                        if let Some((frame, band)) = band_excl {
                            paint_band(
                                ui,
                                frame,
                                band,
                                egui::Color32::from_rgba_unmultiplied(230, 80, 80, 9),
                                egui::Color32::from_rgba_unmultiplied(230, 80, 80, 65),
                            );
                        }
                    });

                    ui.add_space(4.0);
                    ui.allocate_ui(egui::vec2(avail.x, res_h), |ui| {
                        make_dsc_plot("residuals_plot", self.reset_plots, true)
                            .x_axis_label(tr(lang, "Temperature (°C)", "Temperatura (°C)"))
                            .y_axis_label(tr(lang, "Residual [kJ/(mol·K)]", "Reszty [kJ/(mol·K)]"))
                            .show(ui, |plot_ui| {
                                handle_right_drag_pan(plot_ui);
                                plot_ui.hline(HLine::new(0.0).color(egui::Color32::from_gray(120)));
                                if let (Some(ref pd), Some(ref fr)) = (&self.processed, &self.fit_result) {
                                    let r_kj: Vec<f64> = fr.residuals_full.iter().map(|&v| v * 1e-3).collect();
                                    let r_pts: PlotPoints =
                                        downsample_lttb(&pd.temp_cp, &r_kj, MAX_PLOT_POINTS).into();
                                    plot_ui.line(
                                        Line::new(r_pts)
                                            .name("Obs − Fit")
                                            .color(egui::Color32::from_rgb(42, 157, 143))
                                            .width(1.2_f32),
                                    );
                                }
                            });
                    });

                    if let Some(ref fr) = self.fit_result {
                        ui.separator();
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new(format!("R² = {:.6}", fr.r_squared)).strong());
                            ui.label(format!("RMSE = {:.1} J/(mol·K)", fr.rmse));
                            ui.label(format!("χ²_red = {:.2}", fr.reduced_chi2));
                            for i in 0..fr.params.len() {
                                ui.separator();
                                let se = fr.std_errors[i]
                                    .map(|e| format!(" ± {e:.3}"))
                                    .unwrap_or_default();
                                ui.label(format!("{}: {:.3}{}", fr.param_names[i], fr.params[i], se));
                            }
                        });
                    }
                }
                ViewTab::Gibbs => {
                    let p = make_dsc_plot("gibbs_plot", self.reset_plots, true)
                        .legend(Legend::default().position(Corner::LeftTop))
                        .x_axis_label(tr(lang, "Temperature (°C)", "Temperatura (°C)"))
                        .y_axis_label("ΔG(T) [kJ/mol]");
                    p.show(ui, |plot_ui| {
                        handle_right_drag_pan(plot_ui);
                        plot_ui.hline(HLine::new(0.0).color(egui::Color32::from_gray(140)));
                        if let Some(ref pd) = self.processed {
                            let th = &pd.thermo;
                            let t_lo = th.t_cold_c.map(|tc| tc - 15.0).unwrap_or(-20.0).min(0.0);
                            let t_hi = th.tm_c + 20.0;
                            let pts: PlotPoints = (0..300)
                                .map(|i| {
                                    let t = t_lo + (t_hi - t_lo) * (i as f64) / 299.0;
                                    let dg = gibbs_helmholtz(t, th.tm_c, th.delta_h_cal_j_mol, th.delta_cp_j_molk) / 1000.0;
                                    [t, dg]
                                })
                                .collect();
                            plot_ui.line(Line::new(pts).name("ΔG(T) Gibbs–Helmholtz").width(2.0_f32));
                            plot_ui.vline(VLine::new(th.tm_c).color(egui::Color32::from_rgb(231, 111, 81)));
                            if let Some(tc) = th.t_cold_c {
                                plot_ui.vline(VLine::new(tc).color(egui::Color32::from_rgb(69, 123, 157)));
                            }
                        }
                    });
                }
                ViewTab::Table => {
                    egui::ScrollArea::both().show(ui, |ui| {
                        if self.results_table.is_empty() {
                            ui.label(tr(
                                lang,
                                "No entries yet. Click 'Add Current Result to Table' in the left panel.",
                                "Brak wpisów. Kliknij 'Dodaj wynik do tabeli' w lewym panelu.",
                            ));
                        } else {
                            let mut remove_idx: Option<usize> = None;
                            egui::Grid::new("results_table_grid")
                                .striped(true)
                                .spacing([12.0, 4.0])
                                .show(ui, |ui| {
                                    for h in [
                                        tr(lang, "Sample", "Próbka"),
                                        "Model",
                                        "Tm [°C]",
                                        "ΔH_cal",
                                        "ΔH_vH",
                                        "CU",
                                        "ΔCp",
                                        "ΔS(Tm)",
                                        "R²",
                                        tr(lang, "Parameters", "Parametry"),
                                        "",
                                    ] {
                                        ui.label(egui::RichText::new(h).strong());
                                    }
                                    ui.end_row();
                                    for (idx, r) in self.results_table.iter().enumerate() {
                                        ui.label(&r.label);
                                        ui.label(&r.model);
                                        ui.label(format!("{:.2}", r.tm_c));
                                        ui.label(format!("{:.1}", r.dh_cal_kj));
                                        ui.label(format!("{:.1}", r.dh_vh_kj));
                                        ui.label(format!("{:.3}", r.cu_ratio));
                                        ui.label(format!("{:.2}", r.delta_cp_kj));
                                        ui.label(format!("{:.1}", r.delta_s_tm_j));
                                        ui.label(if r.r_squared.is_finite() {
                                            format!("{:.5}", r.r_squared)
                                        } else {
                                            "—".into()
                                        });
                                        ui.label(&r.params_summary);
                                        if ui.small_button("×").clicked() {
                                            remove_idx = Some(idx);
                                        }
                                        ui.end_row();
                                    }
                                });
                            if let Some(i) = remove_idx {
                                self.results_table.remove(i);
                            }
                        }
                    });
                }
                ViewTab::Overlay => {
                    let tidx = self.ensure_active_overlay_tab();
                    // Multi-tab strip for independent comparison plots
                    let mut remove_tab_idx: Option<usize> = None;
                    ui.horizontal_wrapped(|ui| {
                        for i in 0..self.overlay_tabs.len() {
                            let label = format!(
                                "{} ({})",
                                self.overlay_tabs[i].name,
                                self.overlay_tabs[i].curves.len()
                            );
                            if ui
                                .selectable_label(i == tidx, label)
                                .clicked()
                            {
                                self.active_overlay_idx = i;
                                self.reset_plots = true;
                            }
                        }
                        if ui
                            .small_button(tr(lang, "+ Tab", "+ Karta"))
                            .on_hover_text(tr(
                                lang,
                                "Create a new independent Overlay comparison tab",
                                "Utwórz nową niezależną kartę porównania",
                            ))
                            .clicked()
                        {
                            let new_num = self.overlay_tabs.len() + 1;
                            let base = tr(lang, "Set", "Zestaw");
                            self.overlay_tabs
                                .push(OverlayTab::new(format!("{base} {new_num}")));
                            self.active_overlay_idx = self.overlay_tabs.len() - 1;
                            self.reset_plots = true;
                        }
                        ui.separator();
                        let cur_idx = self.ensure_active_overlay_tab();
                        ui.label(egui::RichText::new(tr(lang, "Tab:", "Karta:")).small().weak());
                        ui.add(
                            egui::TextEdit::singleline(&mut self.overlay_tabs[cur_idx].name)
                                .desired_width(130.0),
                        );
                        if self.overlay_tabs.len() > 1
                            && ui
                                .small_button("×")
                                .on_hover_text(tr(lang, "Close active overlay tab", "Zamknij aktywną kartę porównania"))
                                .clicked()
                        {
                            remove_tab_idx = Some(cur_idx);
                        }
                    });
                    if let Some(ri) = remove_tab_idx {
                        self.overlay_tabs.remove(ri);
                        self.active_overlay_idx = ri.min(self.overlay_tabs.len().saturating_sub(1));
                        self.reset_plots = true;
                    }
                    let tidx = self.ensure_active_overlay_tab();

                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut self.overlay_heat_only, tr(lang, "Heat only", "Tylko grzanie"))
                            .on_hover_text(tr(
                                lang,
                                "When adding multiple scans, include only heating scans",
                                "Przy dodawaniu wielu skanów uwzględniaj wyłącznie skany grzania",
                            ));
                        if ui
                            .add_enabled(
                                !self.sample_scans.is_empty(),
                                egui::Button::new(tr(lang, "+ All samples", "+ Wszystkie próbki")),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Add all scans from the current sample file to the active overlay tab",
                                "Dodaj wszystkie skany z bieżącego pliku próbki do aktywnej karty",
                            ))
                            .clicked()
                        {
                            let heat_only = self.overlay_heat_only;
                            let scans: Vec<RawScan> = self
                                .sample_scans
                                .iter()
                                .filter(|s| !heat_only || s.is_heating)
                                .cloned()
                                .collect();
                            let n = scans.len();
                            for s in &scans {
                                self.add_raw_scan_to_overlay(s, tr(lang, "Sample", "Próbka"));
                            }
                            if n > 0 {
                                self.reset_plots = true;
                                let tname = self.active_overlay_tab_name();
                                self.status_msg = match lang {
                                    Lang::En => format!("Added {n} sample scan(s) to '{tname}'."),
                                    Lang::Pl => format!("Dodano skany próbki ({n}) do '{tname}'."),
                                };
                            }
                        }
                        if ui
                            .add_enabled(
                                !self.buffer_scans.is_empty() || self.current_buffer().is_some(),
                                egui::Button::new(tr(lang, "+ All buffers", "+ Wszystkie bufory")),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Add all scans from the current buffer file (or selected rescan) to the active overlay tab",
                                "Dodaj wszystkie skany z bieżącego pliku buforu (lub wybranego reskanu) do aktywnej karty",
                            ))
                            .clicked()
                        {
                            let heat_only = self.overlay_heat_only;
                            let scans: Vec<RawScan> = if self.use_sample_scan_as_buffer {
                                self.current_buffer().cloned().into_iter().collect()
                            } else {
                                self.buffer_scans
                                    .iter()
                                    .filter(|s| !heat_only || s.is_heating)
                                    .cloned()
                                    .collect()
                            };
                            let n = scans.len();
                            for s in &scans {
                                self.add_raw_scan_to_overlay(s, tr(lang, "Buffer", "Bufor"));
                            }
                            if n > 0 {
                                self.reset_plots = true;
                                let tname = self.active_overlay_tab_name();
                                self.status_msg = match lang {
                                    Lang::En => format!("Added {n} buffer scan(s) to '{tname}'."),
                                    Lang::Pl => format!("Dodano skany buforu ({n}) do '{tname}'."),
                                };
                            }
                        }
                        if ui
                            .add_enabled(
                                !self.sample_scans.is_empty(),
                                egui::Button::new(tr(lang, "+ Sample", "+ Próbka")),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Add only the currently selected sample scan",
                                "Dodaj tylko aktualnie wybrany skan próbki",
                            ))
                            .clicked()
                        {
                            if let Some(s) = self.current_sample().cloned() {
                                self.add_raw_scan_to_overlay(&s, tr(lang, "Sample", "Próbka"));
                                self.reset_plots = true;
                            }
                        }
                        if ui
                            .add_enabled(
                                self.current_buffer().is_some(),
                                egui::Button::new(tr(lang, "+ Buffer", "+ Bufor")),
                            )
                            .on_hover_text(tr(
                                lang,
                                "Add only the currently selected buffer scan",
                                "Dodaj tylko aktualnie wybrany skan buforu",
                            ))
                            .clicked()
                        {
                            if let Some(b) = self.current_buffer().cloned() {
                                self.add_raw_scan_to_overlay(&b, tr(lang, "Buffer", "Bufor"));
                                self.reset_plots = true;
                            }
                        }
                        if ui
                            .add_enabled(self.processed.is_some(), egui::Button::new("+ Cp_ex"))
                            .clicked()
                        {
                            self.add_processed_cp_to_overlay();
                        }
                        if ui
                            .add_enabled(self.fit_result.is_some(), egui::Button::new("+ Fit"))
                            .clicked()
                        {
                            self.add_processed_fit_to_overlay();
                        }
                        if ui.button(tr(lang, "Add file(s)...", "Dodaj plik(i)...")).clicked() {
                            self.add_files_to_overlay_dialog();
                        }
                        ui.separator();
                        if ui.button(tr(lang, "Auto-stack", "Rozsuń (stos)")).clicked() {
                            self.auto_stack_overlay();
                        }
                        if ui.button(tr(lang, "Zero Y", "Wyzeruj Y")).clicked() {
                            for c in &mut self.overlay_tabs[tidx].curves {
                                c.y_offset = 0.0;
                            }
                            self.reset_plots = true;
                        }
                        ui.checkbox(
                            &mut self.overlay_tabs[tidx].subtract_first,
                            tr(lang, "Subtract 1st", "Odejmij 1."),
                        )
                        .on_hover_text(tr(
                            lang,
                            "Subtract the first visible curve in this tab (interpolated onto each curve's temperature grid)",
                            "Odejmij pierwszą widoczną krzywą z tej karty (interpolowaną na siatkę temperatur każdej krzywej)",
                        ));
                        if ui.button(tr(lang, "Export CSV", "Eksportuj CSV")).clicked() {
                            self.export_overlay_dialog();
                        }
                        if ui.button(tr(lang, "Clear", "Wyczyść")).clicked() {
                            self.overlay_tabs[tidx].curves.clear();
                            self.reset_plots = true;
                        }
                    });
                    ui.separator();

                    let plot_height = (ui.available_height() - 165.0).max(220.0);
                    let sub_first = self.overlay_tabs[tidx].subtract_first;
                    let ref_curve: Option<(Vec<f64>, Vec<f64>)> = if sub_first {
                        self.overlay_tabs[tidx]
                            .curves
                            .iter()
                            .find(|c| c.visible && c.temp_c.len() >= 2 && c.y.len() >= 2)
                            .map(|c| (c.temp_c.clone(), c.y.clone()))
                    } else {
                        None
                    };
                    let any_vis = self.overlay_tabs[tidx].curves.iter().any(|c| c.visible);
                    let all_molar_j = any_vis
                        && self.overlay_tabs[tidx]
                            .curves
                            .iter()
                            .filter(|c| c.visible)
                            .all(|c| c.y_unit_label == "J/(mol·K)");
                    let ov_scale = if all_molar_j { 1e-3 } else { 1.0 };
                    let y_lbl = match (sub_first, all_molar_j) {
                        (true, true) => tr(lang, "ΔCp [kJ/(mol·K)]", "ΔCp [kJ/(mol·K)]"),
                        (false, true) => tr(lang, "Cp [kJ/(mol·K)]", "Cp [kJ/(mol·K)]"),
                        (true, false) => tr(lang, "ΔSignal (vs 1st)", "ΔSygnał (wzgl. 1.)"),
                        (false, false) => tr(lang, "Signal + Offset", "Sygnał + Przes."),
                    };

                    make_dsc_plot("overlay_plot", self.reset_plots, true)
                        .height(plot_height)
                        .x_axis_label(tr(lang, "Temperature [°C]", "Temperatura [°C]"))
                        .y_axis_label(y_lbl)
                        .legend(Legend::default().position(Corner::LeftTop))
                        .show(ui, |plot_ui| {
                            handle_right_drag_pan(plot_ui);
                            for c in &self.overlay_tabs[tidx].curves {
                                if !c.visible || c.temp_c.len() < 2 || c.y.len() < 2 {
                                    continue;
                                }
                                let (tx, ty): (Vec<f64>, Vec<f64>) =
                                    if let Some((ref rx, ref ry)) = ref_curve {
                                        let mut ox = Vec::with_capacity(c.temp_c.len());
                                        let mut oy = Vec::with_capacity(c.y.len());
                                        for (&t, &v) in c.temp_c.iter().zip(c.y.iter()) {
                                            if let Some(rv) = interp_sorted(rx, ry, t) {
                                                ox.push(t);
                                                oy.push(((v - rv) + c.y_offset) * ov_scale);
                                            }
                                        }
                                        (ox, oy)
                                    } else {
                                        (
                                            c.temp_c.clone(),
                                            c.y.iter().map(|&v| (v + c.y_offset) * ov_scale).collect(),
                                        )
                                    };
                                if tx.len() < 2 {
                                    continue;
                                }
                                let ds = downsample_lttb(&tx, &ty, MAX_PLOT_POINTS);
                                plot_ui.line(
                                    Line::new(PlotPoints::new(ds))
                                        .name(&c.name)
                                        .color(overlay_color(c.color_idx))
                                        .width(1.5_f32),
                                );
                            }
                        });

                    ui.separator();
                    if self.overlay_tabs[tidx].curves.is_empty() {
                        ui.label(
                            egui::RichText::new(tr(
                                lang,
                                "No curves in this tab yet. Use '+ All samples', '+ All buffers', 'Add file(s)...', or '+ Overlay' from Project / CSC Explorer.",
                                "Brak krzywych w tej karcie. Użyj '+ Wszystkie próbki', '+ Wszystkie bufory', 'Dodaj plik(i)...' lub '+ Porównanie' z Eksploratora projektu / CSC.",
                            ))
                            .weak(),
                        );
                    } else {
                        let mut remove_idx: Option<usize> = None;
                        egui::ScrollArea::vertical()
                            .id_salt("overlay_list_scroll")
                            .max_height(145.0)
                            .show(ui, |ui| {
                                egui::Grid::new("overlay_curves_grid")
                                    .striped(true)
                                    .spacing([10.0, 3.0])
                                    .show(ui, |ui| {
                                        for h in [
                                            tr(lang, "Show", "Pokaż"),
                                            "",
                                            tr(lang, "Name", "Nazwa"),
                                            tr(lang, "Pts / Unit", "Pkt / Jedn."),
                                            "Meta",
                                            tr(lang, "Y Offset", "Przes. Y"),
                                            "",
                                        ] {
                                            ui.label(egui::RichText::new(h).strong().small());
                                        }
                                        ui.end_row();
                                        for (idx, c) in self.overlay_tabs[tidx].curves.iter_mut().enumerate() {
                                            ui.checkbox(&mut c.visible, "");
                                            let (rect, _) = ui.allocate_exact_size(
                                                egui::vec2(12.0, 12.0),
                                                egui::Sense::hover(),
                                            );
                                            ui.painter().rect_filled(
                                                rect,
                                                2.0,
                                                overlay_color(c.color_idx),
                                            );
                                            ui.add(
                                                egui::TextEdit::singleline(&mut c.name)
                                                    .desired_width(240.0),
                                            );
                                            ui.label(format!("{} · {}", c.temp_c.len(), c.y_unit_label));
                                            let mut meta_parts = Vec::new();
                                            if let Some(mw) = c.mw_kda {
                                                meta_parts.push(format!("{mw:.2} kDa"));
                                            }
                                            if let Some(conc) = c.conc_mg_ml {
                                                meta_parts.push(format!("{conc:.2} mg/mL"));
                                            }
                                            if let Some(vol) = c.cell_volume_ul {
                                                meta_parts.push(format!("{:.3} mL", vol / 1000.0));
                                            }
                                            if let Some(r) = c.rate_c_min {
                                                meta_parts.push(format!("{r:.2} °C/m"));
                                            }
                                            ui.label(if meta_parts.is_empty() {
                                                "—".into()
                                            } else {
                                                meta_parts.join(" · ")
                                            });
                                            ui.add(
                                                egui::DragValue::new(&mut c.y_offset)
                                                    .speed(0.5)
                                                    .max_decimals(3),
                                            );
                                            if ui.small_button("×").clicked() {
                                                remove_idx = Some(idx);
                                            }
                                            ui.end_row();
                                        }
                                    });
                            });
                        if let Some(i) = remove_idx {
                            self.overlay_tabs[tidx].curves.remove(i);
                        }
                    }
                }
            }

            if let Some(t) = clicked_temp {
                self.handle_pick_click(t);
            }
            self.reset_plots = false;
        });

        // Dedicated floating window for NanoAnalyze `.csc` project exploration
        if self.show_csc_explorer && self.csc_project.is_some() {
            let mut action_load_sample: Option<usize> = None;
            let mut action_load_buffer: Option<usize> = None;
            let mut action_add_overlay: Option<usize> = None;
            let mut action_add_folder_heating_overlay = false;
            let mut action_import_results = false;
            let mut action_import_to_project = false;
            let mut action_save_project = false;
            let mut close_win = false;

            let title = self
                .csc_project
                .as_ref()
                .map(|p| format!("CSC Project Explorer — {} ({} scans)", p.name, p.entries.len()))
                .unwrap_or_else(|| "CSC Project Explorer".into());

            ctx.show_viewport_immediate(
                egui::ViewportId::from_hash_of("csc_project_explorer_viewport"),
                egui::ViewportBuilder::default()
                    .with_title(title)
                    .with_inner_size([1080.0, 560.0]),
                |ctx, _class| {
                    if ctx.input(|i| i.viewport().close_requested()) {
                        close_win = true;
                    }
                    egui::TopBottomPanel::top("csc_top_bar").show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            if let Some(ref proj) = self.csc_project {
                                ui.label(egui::RichText::new(&proj.name).strong());
                                ui.separator();
                                ui.label(format!(
                                    "{} folders · {} scans",
                                    proj.folders.len(),
                                    proj.entries.len()
                                ));
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button(tr(lang, "Save Project (.dscproj)", "Zapisz projekt (.dscproj)")).clicked() {
                                    action_save_project = true;
                                }
                                if ui
                                    .button(tr(lang, "Import -> Project", "Importuj -> Projekt"))
                                    .on_hover_text(tr(
                                        lang,
                                        "Copy all folders & scans from this .csc archive into your DSC Toolbox Project Explorer",
                                        "Skopiuj wszystkie katalogi i skany z pliku .csc do Eksploratora projektu",
                                    ))
                                    .clicked()
                                {
                                    action_import_to_project = true;
                                }
                                if ui
                                    .button(tr(lang, "+ Heating -> Overlay", "+ Grzanie -> Porównanie"))
                                    .on_hover_text(tr(
                                        lang,
                                        "Add all heating scans from the selected folder (or all folders) to the active Overlay tab",
                                        "Dodaj wszystkie skany grzania z wybranego katalogu (lub całości) do aktywnej karty Porównania",
                                    ))
                                    .clicked()
                                {
                                    action_add_folder_heating_overlay = true;
                                }
                                if ui
                                    .button(tr(lang, "Import Saved Results -> Table", "Importuj wyniki -> Tabela"))
                                    .on_hover_text(tr(
                                        lang,
                                        "Copy all saved NanoAnalyze Tm / dH / dS values into tab 5 Results",
                                        "Skopiuj zapisane w NanoAnalyze wartości Tm / dH / dS do karty 5 Wyniki",
                                    ))
                                    .clicked()
                                {
                                    action_import_results = true;
                                }
                            });
                        });
                    });

                    egui::SidePanel::left("csc_folders_panel")
                        .resizable(true)
                        .default_width(240.0)
                        .show(ctx, |ui| {
                            ui.label(
                                egui::RichText::new(tr(
                                    lang,
                                    "Folders (.dsc sources)",
                                    "Katalogi (źródła .dsc)",
                                ))
                                .strong(),
                            );
                            ui.separator();
                            egui::ScrollArea::vertical().show(ui, |ui| {
                                if let Some(ref proj) = self.csc_project {
                                    let total = proj.entries.len();
                                    let all_sel = self.csc_selected_folder_id.is_none();
                                    if ui
                                        .selectable_label(
                                            all_sel,
                                            format!(
                                                "{} ({total})",
                                                tr(lang, "All folders", "Wszystkie katalogi")
                                            ),
                                        )
                                        .clicked()
                                    {
                                        self.csc_selected_folder_id = None;
                                    }
                                    for f in &proj.folders {
                                        let count = proj
                                            .entries
                                            .iter()
                                            .filter(|e| e.folder_id == f.id)
                                            .count();
                                        let sel = self.csc_selected_folder_id == Some(f.id);
                                        if ui
                                            .selectable_label(sel, format!("{} ({count})", f.name))
                                            .clicked()
                                        {
                                            self.csc_selected_folder_id = Some(f.id);
                                        }
                                    }
                                }
                            });
                        });

                    egui::CentralPanel::default().show(ctx, |ui| {
                        egui::ScrollArea::both().show(ui, |ui| {
                            if let Some(ref proj) = self.csc_project {
                                egui::Grid::new("csc_entries_grid")
                                    .striped(true)
                                    .spacing([10.0, 4.0])
                                    .show(ui, |ui| {
                                        for h in [
                                            tr(lang, "Actions", "Akcje"),
                                            tr(lang, "Folder", "Katalog"),
                                            tr(lang, "Scan", "Skan"),
                                            tr(lang, "Dir", "Kier."),
                                            tr(lang, "Pts", "Pkt"),
                                            tr(lang, "T range [°C]", "Zakres T [°C]"),
                                            tr(lang, "Rate", "Szybkość"),
                                            "MW",
                                            tr(lang, "Conc", "Stęż."),
                                            tr(lang, "Vol [mL]", "Obj. [mL]"),
                                            tr(lang, "Saved Tm", "Zapis. Tm"),
                                            tr(lang, "Saved ΔH", "Zapis. ΔH"),
                                            tr(lang, "Saved ΔS", "Zapis. ΔS"),
                                            tr(lang, "Fit pts", "Pkt fitu"),
                                        ] {
                                            ui.label(egui::RichText::new(h).strong());
                                        }
                                        ui.end_row();

                                        for (idx, e) in proj.entries.iter().enumerate() {
                                            if let Some(fid) = self.csc_selected_folder_id {
                                                if e.folder_id != fid {
                                                    continue;
                                                }
                                            }
                                            ui.horizontal(|ui| {
                                                if ui.small_button(tr(lang, "Sample", "Próbka")).clicked() {
                                                    action_load_sample = Some(idx);
                                                }
                                                if ui.small_button(tr(lang, "Buffer", "Bufor")).clicked() {
                                                    action_load_buffer = Some(idx);
                                                }
                                                if ui.small_button(tr(lang, "+ Overlay", "+ Porównanie")).clicked() {
                                                    action_add_overlay = Some(idx);
                                                }
                                            });
                                            ui.label(&e.folder_name);
                                            ui.label(&e.scan_name);
                                            ui.label(dir_label(lang, e.scan.is_heating));
                                            ui.label(format!("{}", e.scan.temp_c.len()));
                                            let (t0, t1) = e.scan.temp_bounds();
                                            ui.label(format!("{t0:.0}–{t1:.0}"));
                                            ui.label(
                                                e.scan
                                                    .rate_c_min
                                                    .map(|v| format!("{v:.2}"))
                                                    .unwrap_or_else(|| "—".into()),
                                            );
                                            ui.label(
                                                e.scan
                                                    .mol_weight_kda
                                                    .map(|v| format!("{v:.3}"))
                                                    .unwrap_or_else(|| "—".into()),
                                            );
                                            ui.label(
                                                e.scan
                                                    .conc_mg_ml
                                                    .map(|v| format!("{v:.3}"))
                                                    .unwrap_or_else(|| "—".into()),
                                            );
                                            ui.label(
                                                e.scan
                                                    .cell_volume_ul
                                                    .map(|v| format!("{:.3}", v / 1000.0))
                                                    .unwrap_or_else(|| "—".into()),
                                            );
                                            ui.label(
                                                e.last_tm_c
                                                    .map(|v| format!("{v:.2}"))
                                                    .unwrap_or_else(|| "—".into()),
                                            );
                                            ui.label(
                                                e.last_enthalpy
                                                    .map(|v| format!("{v:.2}"))
                                                    .unwrap_or_else(|| "—".into()),
                                            );
                                            ui.label(
                                                e.last_entropy
                                                    .map(|v| format!("{v:.4}"))
                                                    .unwrap_or_else(|| "—".into()),
                                            );
                                            ui.label(if e.saved_fit_points > 0 {
                                                format!("{}", e.saved_fit_points)
                                            } else {
                                                "—".into()
                                            });
                                            ui.end_row();
                                        }
                                    });
                            }
                        });
                    });
                },
            );

            if close_win {
                self.show_csc_explorer = false;
            }
            if let Some(idx) = action_load_sample {
                self.load_csc_entry_as_sample(idx);
            }
            if let Some(idx) = action_load_buffer {
                self.load_csc_entry_as_buffer(idx);
            }
            if let Some(idx) = action_add_overlay {
                if let Some(scan) = self
                    .csc_project
                    .as_ref()
                    .and_then(|p| p.entries.get(idx))
                    .map(|e| e.scan.clone())
                {
                    self.add_raw_scan_to_overlay(&scan, "CSC");
                    self.active_tab = ViewTab::Overlay;
                    self.reset_plots = true;
                    let idx = self.ensure_active_overlay_tab();
                    let tname = self.overlay_tabs[idx].name.clone();
                    let n_tot = self.overlay_tabs[idx].curves.len();
                    self.status_msg = match self.lang {
                        Lang::En => format!("Added '{}' to '{tname}' ({n_tot} total).", scan.label),
                        Lang::Pl => format!("Dodano '{}' do '{tname}' (łącznie: {n_tot}).", scan.label),
                    };
                }
            }
            if action_add_folder_heating_overlay {
                let fid = self.csc_selected_folder_id;
                let heat_only = self.overlay_heat_only;
                let scans: Vec<RawScan> = self
                    .csc_project
                    .as_ref()
                    .map(|p| {
                        p.entries
                            .iter()
                            .filter(|e| {
                                fid.map(|f| e.folder_id == f).unwrap_or(true)
                                    && (!heat_only || e.scan.is_heating)
                            })
                            .map(|e| e.scan.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                let n = scans.len();
                for s in &scans {
                    self.add_raw_scan_to_overlay(s, "CSC");
                }
                if n > 0 {
                    self.active_tab = ViewTab::Overlay;
                    self.reset_plots = true;
                    let idx = self.ensure_active_overlay_tab();
                    let tname = self.overlay_tabs[idx].name.clone();
                    let n_tot = self.overlay_tabs[idx].curves.len();
                    self.status_msg = match self.lang {
                        Lang::En => format!("Added {n} scan(s) from .csc to '{tname}' ({n_tot} total)."),
                        Lang::Pl => format!("Dodano skany z .csc ({n}) do '{tname}' (łącznie: {n_tot})."),
                    };
                }
            }
            if action_import_results {
                self.import_csc_saved_results();
            }
            if action_import_to_project {
                self.import_current_csc_into_project();
            }
            if action_save_project {
                self.save_dsc_project_dialog();
            }
        }

        // Dedicated floating window for DSC Toolbox Project Explorer (folders & independent analyses)
        self.show_project_explorer_window(ctx);
    }
}

fn run_verify_cli(dir: &Path) -> Result<(), String> {
    let mut dsc_paths = Vec::new();
    fn visit(p: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let path = e.path();
                if path.is_dir() {
                    visit(&path, out);
                } else if path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("dsc"))
                    .unwrap_or(false)
                {
                    out.push(path);
                }
            }
        }
    }
    visit(dir, &mut dsc_paths);
    dsc_paths.sort();

    let t0 = Instant::now();
    let mut ok = 0usize;
    let mut fail = Vec::new();
    let mut total_pts = 0usize;
    for p in &dsc_paths {
        match readers::dsc_nrbf::read_nano_dsc(p) {
            Ok(scans) => {
                ok += 1;
                total_pts += scans.iter().map(|s| s.temp_c.len()).sum::<usize>();
            }
            Err(e) => fail.push((p.display().to_string(), e)),
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "Rust .dsc batch test: {ok}/{} files OK ({total_pts} total data points) in {elapsed:.2} s ({:.1} ms/file)",
        dsc_paths.len(),
        (elapsed * 1000.0) / (dsc_paths.len().max(1) as f64)
    );
    for (p, e) in fail.iter().take(10) {
        println!("  FAIL {p}: {e}");
    }
    if !fail.is_empty() {
        return Err(format!("{} files failed", fail.len()));
    }

    // End-to-end thermodynamic check on lysozyme + water if present
    let w_path = dir.join("20201124-woda.dsc");
    let l_path = dir.join("20201125-lizozym-woda.dsc");
    if w_path.exists() && l_path.exists() {
        let water = readers::dsc_nrbf::read_nano_dsc(&w_path)?;
        let lys = readers::dsc_nrbf::read_nano_dsc(&l_path)?;
        let cfg = BaselineConfig {
            method: BaselineMethod::SigmoidalProgress,
            pre_range: (45.0, 60.0),
            post_range: (82.0, 88.0),
            sg_window: 51,
        };
        let proc1 = process_scan(
            &lys[0],
            Some(&water[6]),
            SignalUnit::MicroWatt,
            14.307,
            0.300,
            1.0,
            1.0,
            40.0,
            89.0,
            &cfg,
        )?;
        let ctx = FitContext {
            rate_c_min: 1.0,
            num_residues: 129,
            q_water: 16.0,
        };
        let (p0, lo, hi) = default_guess_and_bounds(ModelKind::TwoState, &proc1.temp_cp, &proc1.cp_excess, &ctx);
        let fit1 = fit_model(ModelKind::TwoState, &proc1.temp_cp, &proc1.cp_excess, None, &p0, &lo, &hi, &ctx, true)?;
        println!(
            "Lysozyme scan 1: Tm={:.2} C, dH_cal={:.1} kJ/mol, dH_vH={:.1} kJ/mol, CU={:.3}, dCp={:.2} kJ/(mol*K), Fit dH={:.1} kJ/mol Tm={:.2} C R2={:.5}",
            proc1.thermo.tm_c,
            proc1.thermo.delta_h_cal_j_mol / 1000.0,
            proc1.thermo.delta_h_vh_j_mol / 1000.0,
            proc1.thermo.cooperativity_ratio,
            proc1.thermo.delta_cp_j_molk / 1000.0,
            fit1.params[0],
            fit1.params[1],
            fit1.r_squared
        );
        // Rescan deconvolution check (step 2 = second heating scan)
        if lys.len() >= 3 {
            let proc2 = process_scan(
                &lys[2],
                Some(&water[6]),
                SignalUnit::MicroWatt,
                14.307,
                0.300,
                1.0,
                1.0,
                40.0,
                89.0,
                &cfg,
            )?;
            let (p0_2, lo_2, hi_2) = default_guess_and_bounds(ModelKind::MultiTwoState2, &proc2.temp_cp, &proc2.cp_excess, &ctx);
            let fit2 = fit_model(ModelKind::MultiTwoState2, &proc2.temp_cp, &proc2.cp_excess, None, &p0_2, &lo_2, &hi_2, &ctx, true)?;
            println!(
                "Lysozyme rescan (2x Two-State): Tm1={:.2} C (dH1={:.1}), Tm2={:.2} C (dH2={:.1}), R2={:.5}",
                fit2.params[1], fit2.params[0], fit2.params[3], fit2.params[2], fit2.r_squared
            );
        }
    }
    // Also verify any `.csc` NanoAnalyze project files found in `dir`
    let mut csc_paths = Vec::new();
    fn visit_csc(p: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let path = e.path();
                if path.is_dir() {
                    visit_csc(&path, out);
                } else if path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("csc"))
                    .unwrap_or(false)
                {
                    out.push(path);
                }
            }
        }
    }
    visit_csc(dir, &mut csc_paths);
    csc_paths.sort();
    for cp in &csc_paths {
        let tc = Instant::now();
        let proj = read_csc_project(cp)?;
        let n_with_tm = proj.entries.iter().filter(|e| e.last_tm_c.is_some()).count();
        let n_with_fit = proj.entries.iter().filter(|e| e.saved_fit_points > 0).count();
        println!(
            "Rust .csc test '{}': {} folders, {} scans ({} with saved Tm, {} with saved fit curve) in {:.0} ms",
            proj.name,
            proj.folders.len(),
            proj.entries.len(),
            n_with_tm,
            n_with_fit,
            tc.elapsed().as_secs_f64() * 1000.0
        );
        for e in proj.entries.iter().filter(|e| e.last_tm_c.is_some()) {
            println!(
                "  -> {} / {}: Tm={:?} C, dH={:?}, dS={:?}, pre={:?}, post={:?}, MW={:?}, conc={:?}",
                e.folder_name, e.scan_name, e.last_tm_c, e.last_enthalpy, e.last_entropy,
                e.last_pre_range, e.last_post_range, e.scan.mol_weight_kda, e.scan.conc_mg_ml
            );
        }
    }

    Ok(())
}

fn load_app_icon() -> egui::IconData {
    egui::IconData {
        rgba: include_bytes!("../assets/icon_64.rgba").to_vec(),
        width: 64,
        height: 64,
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--verify-dir" {
        match run_verify_cli(Path::new(&args[2])) {
            Ok(()) => return Ok(()),
            Err(e) => {
                eprintln!("Verification failed: {e}");
                std::process::exit(1);
            }
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 840.0])
            .with_title("DSC Toolbox 2.4.2 — Analizator kalorymetrii DSC / Calorimetry Analyzer")
            .with_icon(load_app_icon()),
        ..Default::default()
    };

    eframe::run_native(
        "DSC Toolbox 2.4.2",
        options,
        Box::new(|cc| {
            apply_theme(&cc.egui_ctx, true);
            Ok(Box::new(DscApp::default()))
        }),
    )
}
