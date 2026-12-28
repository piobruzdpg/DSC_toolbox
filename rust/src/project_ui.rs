use std::collections::BTreeMap;
use std::path::Path;

use eframe::egui;
use rfd::FileDialog;

use crate::i18n::{dir_label, tr, Lang};
use crate::io_export::{AnalysisRecord, OverlayCurve, ProjectScanRecord};
use crate::models::{eval_components, eval_model, FitResult};
use crate::readers::{read_dsc_or_ascii, RawScan};
use crate::{DscApp, ViewTab};

fn folder_label_for_scan(scan: &RawScan, fallback: &str) -> String {
    Path::new(&scan.source_path)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| fallback.to_string())
}

impl DscApp {
    pub(crate) fn next_scan_id(&self) -> u64 {
        self.project_scans.iter().map(|s| s.id).max().unwrap_or(0) + 1
    }

    pub(crate) fn next_analysis_id(&self) -> u64 {
        self.project_analyses
            .iter()
            .map(|a| a.id)
            .max()
            .unwrap_or(0)
            + 1
    }

    pub(crate) fn ensure_scan_in_library(&mut self, folder: &str, scan: &RawScan) -> u64 {
        let (s_lo, s_hi) = scan.temp_bounds();
        if let Some(existing) = self.project_scans.iter().find(|r| {
            if r.folder != folder || r.scan.label != scan.label || r.scan.temp_c.len() != scan.temp_c.len() {
                return false;
            }
            let (e_lo, e_hi) = r.scan.temp_bounds();
            (e_lo - s_lo).abs() < 1e-6 && (e_hi - s_hi).abs() < 1e-6
        }) {
            return existing.id;
        }
        let id = self.next_scan_id();
        self.project_scans.push(ProjectScanRecord {
            id,
            folder: folder.to_string(),
            scan: scan.clone(),
        });
        id
    }

    pub(crate) fn find_library_scan(&self, id: u64) -> Option<&ProjectScanRecord> {
        self.project_scans.iter().find(|r| r.id == id)
    }

    pub(crate) fn capture_current_analysis(
        &mut self,
        existing_id: Option<u64>,
        explicit_name: Option<String>,
    ) -> u64 {
        let sample_scan_id = self.current_sample().cloned().map(|s| {
            let folder = folder_label_for_scan(&s, "Sample");
            self.ensure_scan_in_library(&folder, &s)
        });
        let buffer_scan_id = self.current_buffer().cloned().map(|b| {
            let folder = folder_label_for_scan(&b, "Buffer");
            self.ensure_scan_in_library(&folder, &b)
        });

        let (prev_name, prev_note) = existing_id
            .and_then(|id| self.project_analyses.iter().find(|a| a.id == id))
            .map(|a| (a.name.clone(), a.note.clone()))
            .unwrap_or_else(|| {
                let default_name = self
                    .current_sample()
                    .map(|s| s.label.clone())
                    .unwrap_or_else(|| format!("Analysis {}", self.next_analysis_id()));
                (default_name, String::new())
            });
        let id = existing_id.unwrap_or_else(|| self.next_analysis_id());
        let name = explicit_name.unwrap_or(prev_name);

        let (tm_c, dh_cal_kj, dh_vh_kj, cu_ratio, delta_cp_kj, delta_s_tm_j, temp_cp, cp_excess) =
            if let Some(ref p) = self.processed {
                let th = &p.thermo;
                (
                    Some(th.tm_c),
                    Some(th.delta_h_cal_j_mol / 1000.0),
                    Some(th.delta_h_vh_j_mol / 1000.0),
                    Some(th.cooperativity_ratio),
                    Some(th.delta_cp_j_molk / 1000.0),
                    Some(th.delta_s_tm_j_molk),
                    p.temp_cp.clone(),
                    p.cp_excess.clone(),
                )
            } else {
                (None, None, None, None, None, None, Vec::new(), Vec::new())
            };

        let (
            fit_r_squared,
            fit_rmse,
            fit_chi2,
            fit_iterations,
            fit_n_points,
            fit_param_names,
            fit_params,
            fit_std_errors,
            fit_curve,
        ) = if let Some(ref fr) = self.fit_result {
            (
                Some(fr.r_squared),
                Some(fr.rmse),
                Some(fr.reduced_chi2),
                fr.iterations,
                fr.n_points_used,
                fr.param_names.clone(),
                fr.params.clone(),
                fr.std_errors.clone(),
                fr.curve_full.clone(),
            )
        } else {
            (
                None,
                None,
                None,
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let rec = AnalysisRecord {
            id,
            name,
            sample_scan_id,
            buffer_scan_id,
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
            p0_strs: self.p0_strs.clone(),
            lo_strs: self.lo_strs.clone(),
            hi_strs: self.hi_strs.clone(),
            note: prev_note,
            tm_c,
            dh_cal_kj,
            dh_vh_kj,
            cu_ratio,
            delta_cp_kj,
            delta_s_tm_j,
            fit_r_squared,
            fit_rmse,
            fit_chi2,
            fit_iterations,
            fit_n_points,
            fit_param_names,
            fit_params,
            fit_std_errors,
            temp_cp,
            cp_excess,
            fit_curve,
        };

        if let Some(pos) = self.project_analyses.iter().position(|a| a.id == id) {
            self.project_analyses[pos] = rec;
        } else {
            self.project_analyses.push(rec);
        }
        self.active_analysis_id = Some(id);
        self.proj_selected_analysis_id = Some(id);
        id
    }

    pub(crate) fn open_analysis_in_workspace(&mut self, analysis_id: u64) {
        let Some(rec) = self
            .project_analyses
            .iter()
            .find(|a| a.id == analysis_id)
            .cloned()
        else {
            return;
        };

        if let Some(sid) = rec.sample_scan_id {
            if let Some(sr) = self.find_library_scan(sid).cloned() {
                self.sample_path = Some(sr.scan.source_path.clone());
                self.sample_scans = vec![sr.scan];
                self.sample_idx = 0;
            }
        }
        if let Some(bid) = rec.buffer_scan_id {
            if let Some(br) = self.find_library_scan(bid).cloned() {
                self.buffer_path = Some(br.scan.source_path.clone());
                self.buffer_scans = vec![br.scan];
                self.buffer_idx = 0;
                self.use_sample_scan_as_buffer = false;
            }
        } else {
            self.buffer_scans.clear();
            self.buffer_path = None;
            self.use_sample_scan_as_buffer = false;
        }

        self.sample_temp_unit = rec.sample_temp_unit;
        self.sample_signal_unit = rec.sample_signal_unit;
        self.mw_kda_str = rec.mw_kda;
        self.vol_ml_str = rec.vol_ml;
        self.conc_mg_ml_str = rec.conc_mg_ml;
        self.rate_c_min_str = rec.rate_c_min;
        self.num_residues_str = rec.num_residues;
        self.q_water_str = rec.q_water;
        self.use_psv = rec.use_psv;
        self.psv_ml_g_str = rec.psv_ml_g;
        self.t_min_str = rec.t_min;
        self.t_max_str = rec.t_max;
        self.baseline_method = rec.baseline_method;
        self.pre_t1_str = rec.pre_t1;
        self.pre_t2_str = rec.pre_t2;
        self.post_t1_str = rec.post_t1;
        self.post_t2_str = rec.post_t2;
        self.sg_window_str = rec.sg_window;
        self.excl_enabled = rec.excl_enabled;
        self.excl_t1_str = rec.excl_t1;
        self.excl_t2_str = rec.excl_t2;
        self.model_kind = rec.model_kind;
        self.fast_fit = rec.fast_fit;
        self.metadata_missing_mw = false;
        self.metadata_missing_conc = false;
        self.metadata_warning = None;
        self.conc_hint_mg_ml = None;
        self.active_analysis_id = Some(rec.id);
        self.proj_selected_analysis_id = Some(rec.id);

        if !self.sample_scans.is_empty() {
            self.run_processing_soft(false);
        } else {
            self.processed = None;
        }

        let m = self.model_kind.param_names().len();
        if rec.p0_strs.len() == m && rec.lo_strs.len() == m && rec.hi_strs.len() == m {
            self.p0_strs = rec.p0_strs;
            self.lo_strs = rec.lo_strs;
            self.hi_strs = rec.hi_strs;
        } else {
            self.reset_model_fields_defaults();
        }

        self.fit_result = None;
        if rec.fit_params.len() == m {
            if let Some(ref proc_data) = self.processed {
                let ctx = self.fit_context();
                let curve_full = eval_model(self.model_kind, &proc_data.temp_cp, &rec.fit_params, &ctx);
                let residuals_full: Vec<f64> = proc_data
                    .cp_excess
                    .iter()
                    .zip(curve_full.iter())
                    .map(|(o, p)| o - p)
                    .collect();
                let components_full =
                    eval_components(self.model_kind, &proc_data.temp_cp, &rec.fit_params, &ctx);
                let names = if rec.fit_param_names.len() == m {
                    rec.fit_param_names
                } else {
                    self.model_kind
                        .param_names()
                        .iter()
                        .map(|s| s.to_string())
                        .collect()
                };
                let ses = if rec.fit_std_errors.len() == m {
                    rec.fit_std_errors
                } else {
                    vec![None; m]
                };
                self.fit_result = Some(FitResult {
                    kind: self.model_kind,
                    param_names: names,
                    params: rec.fit_params,
                    std_errors: ses,
                    r_squared: rec.fit_r_squared.unwrap_or(0.0),
                    rmse: rec.fit_rmse.unwrap_or(0.0),
                    reduced_chi2: rec.fit_chi2.unwrap_or(f64::INFINITY),
                    iterations: rec.fit_iterations,
                    n_points_used: rec.fit_n_points,
                    curve_full,
                    residuals_full,
                    components_full,
                });
                self.active_tab = ViewTab::Fit;
            }
        } else if self.processed.is_some() {
            self.active_tab = ViewTab::Baseline;
        } else {
            self.active_tab = ViewTab::Raw;
        }
        self.reset_plots = true;
        self.status_msg = match self.lang {
            Lang::En => format!("Opened analysis '{}' in workspace.", rec.name),
            Lang::Pl => format!("Otwarto analizę '{}' w przestrzeni roboczej.", rec.name),
        };
    }

    pub(crate) fn add_files_to_project_library_dialog(&mut self) {
        let Some(paths) = FileDialog::new()
            .set_title("Add Files to Project Library")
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
        for p in paths {
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "csc" {
                match crate::readers::csc_project::read_csc_project(&p) {
                    Ok(proj) => {
                        for e in &proj.entries {
                            let before = self.project_scans.len();
                            self.ensure_scan_in_library(&e.folder_name, &e.scan);
                            if self.project_scans.len() > before {
                                added += 1;
                            }
                        }
                    }
                    Err(e) => errors.push(e),
                }
            } else {
                match read_dsc_or_ascii(&p, self.sample_temp_unit, self.sample_signal_unit) {
                    Ok(scans) => {
                        let folder = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Imported")
                            .to_string();
                        for s in &scans {
                            let before = self.project_scans.len();
                            self.ensure_scan_in_library(&folder, s);
                            if self.project_scans.len() > before {
                                added += 1;
                            }
                        }
                    }
                    Err(e) => errors.push(e),
                }
            }
        }
        if added > 0 {
            let total = self.project_scans.len();
            self.status_msg = match self.lang {
                Lang::En => format!("Added {added} scan(s) to Project Library ({total} total)."),
                Lang::Pl => format!("Dodano skany ({added}) do biblioteki projektu (łącznie: {total})."),
            };
        }
        if !errors.is_empty() {
            self.error_msg = Some(errors.join("\n"));
        }
    }

    pub(crate) fn import_current_csc_into_project(&mut self) {
        let Some(entries) = self.csc_project.as_ref().map(|p| {
            p.entries
                .iter()
                .map(|e| (e.folder_name.clone(), e.scan.clone()))
                .collect::<Vec<_>>()
        }) else {
            return;
        };
        let mut added = 0usize;
        for (folder, scan) in &entries {
            let before = self.project_scans.len();
            self.ensure_scan_in_library(folder, scan);
            if self.project_scans.len() > before {
                added += 1;
            }
        }
        self.show_project_explorer = true;
        let total = self.project_scans.len();
        self.status_msg = match self.lang {
            Lang::En => format!("Imported {added} new scan(s) from .csc into Project Library ({total} total)."),
            Lang::Pl => format!("Zaimportowano nowe skany z .csc ({added}) do biblioteki (łącznie: {total})."),
        };
    }

    pub(crate) fn show_project_explorer_window(&mut self, ctx: &egui::Context) {
        if !self.show_project_explorer {
            return;
        }

        let mut close_win = false;
        let mut act_add_files = false;
        let mut act_import_csc = false;
        let mut act_save = false;
        let mut act_open = false;
        let mut act_new_analysis = false;
        let mut act_open_analysis: Option<u64> = None;
        let mut act_update_analysis: Option<u64> = None;
        let mut act_dup_analysis: Option<u64> = None;
        let mut act_del_analysis: Option<u64> = None;
        let mut act_overlay_analysis_cp: Option<u64> = None;
        let mut act_overlay_analysis_fit: Option<u64> = None;
        let mut act_load_sample: Option<u64> = None;
        let mut act_load_buffer: Option<u64> = None;
        let mut act_overlay_scan: Option<u64> = None;
        let mut act_del_scan: Option<u64> = None;
        let mut act_overlay_folder_heat = false;

        let lang = self.lang;
        let title = format!(
            "{} — {} ({} {} · {} {})",
            tr(lang, "Project Explorer", "Eksplorator projektu"),
            self.project_name,
            self.project_scans.len(),
            tr(lang, "scans", "skanów"),
            self.project_analyses.len(),
            tr(lang, "analyses", "analiz"),
        );

        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("dsc_project_explorer_viewport"),
            egui::ViewportBuilder::default()
                .with_title(title)
                .with_inner_size([1120.0, 620.0]),
            |ctx, _class| {
                if ctx.input(|i| i.viewport().close_requested()) {
                    close_win = true;
                }

                egui::TopBottomPanel::top("proj_top_bar").show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(tr(lang, "Project:", "Projekt:")).strong());
                        ui.add(
                            egui::TextEdit::singleline(&mut self.project_name).desired_width(190.0),
                        );
                        ui.separator();
                        if ui.button(tr(lang, "Add File(s)...", "Dodaj plik(i)...")).clicked() {
                            act_add_files = true;
                        }
                        if ui
                            .add_enabled(
                                self.csc_project.is_some(),
                                egui::Button::new(tr(lang, "Import open .csc", "Importuj otwarty .csc")),
                            )
                            .clicked()
                        {
                            act_import_csc = true;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button(tr(lang, "Open Project", "Otwórz projekt")).clicked() {
                                act_open = true;
                            }
                            if ui
                                .button(tr(lang, "Save Project (.dscproj)", "Zapisz projekt (.dscproj)"))
                                .clicked()
                            {
                                act_save = true;
                            }
                        });
                    });
                });

                egui::SidePanel::left("proj_left_panel")
                    .resizable(true)
                    .default_width(260.0)
                    .show(ctx, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} ({})",
                                        tr(lang, "Analyses", "Analizy"),
                                        self.project_analyses.len()
                                    ))
                                    .strong(),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button(tr(lang, "Add Current", "Dodaj bieżącą"))
                                            .on_hover_text(tr(
                                                lang,
                                                "Add the current workspace state as a saved analysis in this project",
                                                "Dodaj aktualny stan przestrzeni roboczej jako zapisaną analizę w tym projekcie",
                                            ))
                                            .clicked()
                                        {
                                            act_new_analysis = true;
                                        }
                                    },
                                );
                            });
                            if self.project_analyses.is_empty() {
                                ui.label(
                                    egui::RichText::new(tr(
                                        lang,
                                        "No saved analyses yet.",
                                        "Brak zapisanych analiz.",
                                    ))
                                    .small()
                                    .weak(),
                                );
                            } else {
                                for a in &self.project_analyses {
                                    let is_sel = self.proj_selected_analysis_id == Some(a.id);
                                    let is_act = self.active_analysis_id == Some(a.id);
                                    let badge = if let Some(tm) = a.tm_c {
                                        if let Some(r2) = a.fit_r_squared {
                                            format!(" [{tm:.1}°C · R²={r2:.3}]")
                                        } else {
                                            format!(" [{tm:.1}°C]")
                                        }
                                    } else {
                                        String::new()
                                    };
                                    let prefix = if is_act { "▶ " } else { "" };
                                    if ui
                                        .selectable_label(is_sel, format!("{prefix}{}{badge}", a.name))
                                        .clicked()
                                    {
                                        self.proj_selected_analysis_id = Some(a.id);
                                    }
                                }
                            }

                            ui.separator();
                            ui.label(egui::RichText::new(tr(lang, "Data Folders", "Katalogi danych")).strong());
                            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                            for r in &self.project_scans {
                                *counts.entry(r.folder.clone()).or_insert(0) += 1;
                            }
                            if ui
                                .selectable_label(
                                    self.proj_selected_folder.is_none(),
                                    format!(
                                        "{} ({})",
                                        tr(lang, "All folders", "Wszystkie katalogi"),
                                        self.project_scans.len()
                                    ),
                                )
                                .clicked()
                            {
                                self.proj_selected_folder = None;
                            }
                            for (folder, cnt) in counts {
                                let sel = self.proj_selected_folder.as_deref() == Some(folder.as_str());
                                if ui
                                    .selectable_label(sel, format!("{folder} ({cnt})"))
                                    .clicked()
                                {
                                    self.proj_selected_folder = Some(folder);
                                }
                            }
                            ui.add_space(6.0);
                            if ui
                                .add_enabled(
                                    !self.project_scans.is_empty(),
                                    egui::Button::new(tr(
                                        lang,
                                        "+ Folder -> Active Overlay",
                                        "+ Katalog -> Porównanie",
                                    )),
                                )
                                .on_hover_text(tr(
                                    lang,
                                    "Add scans from the selected folder to the active Overlay tab (respects 'Heat only')",
                                    "Dodaj skany z wybranego katalogu do aktywnej karty Porównania (uwzględnia 'Tylko grzanie')",
                                ))
                                .clicked()
                            {
                                act_overlay_folder_heat = true;
                            }
                        });
                    });

                egui::CentralPanel::default().show(ctx, |ui| {
                    // Selected Analysis details card
                    if let Some(sel_id) = self.proj_selected_analysis_id {
                        if let Some(pos) =
                            self.project_analyses.iter().position(|a| a.id == sel_id)
                        {
                            let s_name = self.project_analyses[pos]
                                .sample_scan_id
                                .and_then(|id| self.project_scans.iter().find(|r| r.id == id))
                                .map(|r| r.scan.label.clone())
                                .unwrap_or_else(|| "—".into());
                            let b_name = self.project_analyses[pos]
                                .buffer_scan_id
                                .and_then(|id| self.project_scans.iter().find(|r| r.id == id))
                                .map(|r| r.scan.label.clone())
                                .unwrap_or_else(|| "—".into());

                            let a = &mut self.project_analyses[pos];
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(egui::RichText::new(tr(lang, "Analysis:", "Analiza:")).strong());
                                    ui.add(
                                        egui::TextEdit::singleline(&mut a.name)
                                            .desired_width(210.0),
                                    );
                                    if ui.button(tr(lang, "Open", "Otwórz")).clicked() {
                                        act_open_analysis = Some(sel_id);
                                    }
                                    if ui
                                        .button(tr(lang, "Update from Workspace", "Aktualizuj z bieżącej"))
                                        .on_hover_text(tr(
                                            lang,
                                            "Overwrite this analysis with current workspace settings & results",
                                            "Nadpisz tę analizę bieżącymi ustawieniami i wynikami z głównego okna",
                                        ))
                                        .clicked()
                                    {
                                        act_update_analysis = Some(sel_id);
                                    }
                                    if ui.button(tr(lang, "Duplicate", "Duplikuj")).clicked() {
                                        act_dup_analysis = Some(sel_id);
                                    }
                                    if ui
                                        .add_enabled(
                                            !a.temp_cp.is_empty() && a.temp_cp.len() == a.cp_excess.len(),
                                            egui::Button::new(tr(lang, "+ Cp_ex -> Overlay", "+ Cp_ex -> Porównanie")),
                                        )
                                        .clicked()
                                    {
                                        act_overlay_analysis_cp = Some(sel_id);
                                    }
                                    if ui
                                        .add_enabled(
                                            !a.temp_cp.is_empty() && a.temp_cp.len() == a.fit_curve.len(),
                                            egui::Button::new(tr(lang, "+ Fit -> Overlay", "+ Fit -> Porównanie")),
                                        )
                                        .clicked()
                                    {
                                        act_overlay_analysis_fit = Some(sel_id);
                                    }
                                    if ui.button(tr(lang, "Delete", "Usuń")).clicked() {
                                        act_del_analysis = Some(sel_id);
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(format!("{}: {s_name}", tr(lang, "Sample", "Próbka")));
                                    ui.separator();
                                    ui.label(format!("{}: {b_name}", tr(lang, "Buffer", "Bufor")));
                                    ui.separator();
                                    ui.label(format!(
                                        "MW={} kDa · {}={} mg/mL · {}={} mL",
                                        a.mw_kda,
                                        tr(lang, "Conc", "Stęż."),
                                        a.conc_mg_ml,
                                        tr(lang, "Vol", "Obj."),
                                        a.vol_ml
                                    ));
                                    if let Some(tm) = a.tm_c {
                                        ui.separator();
                                        ui.label(format!("Tm={tm:.2} °C"));
                                    }
                                    if let Some(dh) = a.dh_cal_kj {
                                        ui.separator();
                                        ui.label(format!("ΔH={dh:.1} kJ/mol"));
                                    }
                                    if let Some(r2) = a.fit_r_squared {
                                        ui.separator();
                                        ui.label(format!("R²={r2:.4}"));
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label(tr(lang, "Note:", "Notatka:"));
                                    ui.add(
                                        egui::TextEdit::singleline(&mut a.note)
                                            .desired_width(f32::INFINITY),
                                    );
                                });
                            });
                            ui.add_space(6.0);
                        }
                    }

                    ui.label(egui::RichText::new(tr(lang, "Project Scan Library", "Biblioteka skanów projektu")).strong());
                    ui.separator();
                    if self.project_scans.is_empty() {
                        ui.label(
                            egui::RichText::new(tr(
                                lang,
                                "Library is empty. Click 'Add File(s)...', 'Import open .csc', or 'Add Current' from the main window.",
                                "Biblioteka jest pusta. Kliknij 'Dodaj plik(i)...', 'Importuj otwarty .csc' lub 'Dodaj bieżącą'.",
                            ))
                            .weak(),
                        );
                    } else {
                        egui::ScrollArea::both().show(ui, |ui| {
                            egui::Grid::new("proj_scans_grid")
                                .striped(true)
                                .spacing([10.0, 4.0])
                                .show(ui, |ui| {
                                    for h in [
                                        tr(lang, "Actions", "Akcje"),
                                        tr(lang, "Folder", "Katalog"),
                                        tr(lang, "Scan", "Skan"),
                                        tr(lang, "Dir", "Kier."),
                                        tr(lang, "Pts", "Pkt"),
                                        "T [°C]",
                                        tr(lang, "Rate", "Szybkość"),
                                        "MW",
                                        tr(lang, "Conc", "Stęż."),
                                        tr(lang, "Vol [mL]", "Obj. [mL]"),
                                        "",
                                    ] {
                                        ui.label(egui::RichText::new(h).strong());
                                    }
                                    ui.end_row();
                                    for rec in &self.project_scans {
                                        if let Some(ref f) = self.proj_selected_folder {
                                            if &rec.folder != f {
                                                continue;
                                            }
                                        }
                                        ui.horizontal(|ui| {
                                            if ui.small_button(tr(lang, "Sample", "Próbka")).clicked() {
                                                act_load_sample = Some(rec.id);
                                            }
                                            if ui.small_button(tr(lang, "Buffer", "Bufor")).clicked() {
                                                act_load_buffer = Some(rec.id);
                                            }
                                            if ui.small_button(tr(lang, "+ Overlay", "+ Porównanie")).clicked() {
                                                act_overlay_scan = Some(rec.id);
                                            }
                                        });
                                        ui.label(&rec.folder);
                                        ui.label(&rec.scan.label);
                                        ui.label(dir_label(lang, rec.scan.is_heating));
                                        ui.label(format!("{}", rec.scan.temp_c.len()));
                                        let (t0, t1) = rec.scan.temp_bounds();
                                        ui.label(format!("{t0:.0}–{t1:.0}"));
                                        ui.label(
                                            rec.scan
                                                .rate_c_min
                                                .map(|v| format!("{v:.2}"))
                                                .unwrap_or_else(|| "—".into()),
                                        );
                                        ui.label(
                                            rec.scan
                                                .mol_weight_kda
                                                .map(|v| format!("{v:.3}"))
                                                .unwrap_or_else(|| "—".into()),
                                        );
                                        ui.label(
                                            rec.scan
                                                .conc_mg_ml
                                                .map(|v| format!("{v:.3}"))
                                                .unwrap_or_else(|| "—".into()),
                                        );
                                        ui.label(
                                            rec.scan
                                                .cell_volume_ul
                                                .map(|v| format!("{:.3}", v / 1000.0))
                                                .unwrap_or_else(|| "—".into()),
                                        );
                                        if ui.small_button("×").clicked() {
                                            act_del_scan = Some(rec.id);
                                        }
                                        ui.end_row();
                                    }
                                });
                        });
                    }
                });
            },
        );

        if close_win {
            self.show_project_explorer = false;
        }
        if act_add_files {
            self.add_files_to_project_library_dialog();
        }
        if act_import_csc {
            self.import_current_csc_into_project();
        }
        if act_save {
            self.save_dsc_project_dialog();
        }
        if act_open {
            self.load_dsc_project_dialog();
        }
        if act_new_analysis {
            let id = self.capture_current_analysis(None, None);
            let total = self.project_analyses.len();
            self.status_msg = match lang {
                Lang::En => format!("Saved current workspace as Analysis #{id} ({total} total)."),
                Lang::Pl => format!("Dodano bieżący stan jako analizę #{id} (łącznie: {total})."),
            };
        }
        if let Some(id) = act_open_analysis {
            self.open_analysis_in_workspace(id);
        }
        if let Some(id) = act_update_analysis {
            self.capture_current_analysis(Some(id), None);
            self.status_msg = match lang {
                Lang::En => format!("Updated Analysis #{id} from current workspace."),
                Lang::Pl => format!("Zaktualizowano analizę #{id} bieżącymi danymi."),
            };
        }
        if let Some(id) = act_dup_analysis {
            if let Some(mut clone) = self.project_analyses.iter().find(|a| a.id == id).cloned() {
                let new_id = self.next_analysis_id();
                clone.id = new_id;
                let suffix = tr(lang, " (copy)", " (kopia)");
                clone.name = format!("{}{suffix}", clone.name);
                self.project_analyses.push(clone);
                self.proj_selected_analysis_id = Some(new_id);
                self.status_msg = match lang {
                    Lang::En => format!("Duplicated analysis as #{new_id}."),
                    Lang::Pl => format!("Zduplikowano analizę jako #{new_id}."),
                };
            }
        }
        if let Some(id) = act_del_analysis {
            self.project_analyses.retain(|a| a.id != id);
            if self.active_analysis_id == Some(id) {
                self.active_analysis_id = None;
            }
            if self.proj_selected_analysis_id == Some(id) {
                self.proj_selected_analysis_id = self.project_analyses.first().map(|a| a.id);
            }
        }
        if let Some(id) = act_overlay_analysis_cp {
            if let Some(a) = self.project_analyses.iter().find(|a| a.id == id).cloned() {
                let color_idx = self.overlay_next_color;
                self.overlay_next_color = self.overlay_next_color.wrapping_add(1);
                let curve = OverlayCurve {
                    name: format!("{} (Cp_ex)", a.name),
                    y_unit_label: "J/(mol·K)".into(),
                    temp_c: a.temp_cp,
                    y: a.cp_excess,
                    visible: true,
                    y_offset: 0.0,
                    color_idx,
                    mw_kda: crate::parse_f64_pl(&a.mw_kda),
                    conc_mg_ml: crate::parse_f64_pl(&a.conc_mg_ml),
                    cell_volume_ul: crate::parse_f64_pl(&a.vol_ml).map(|v| v * 1000.0),
                    rate_c_min: crate::parse_f64_pl(&a.rate_c_min),
                    comment: a.note,
                };
                self.push_overlay_curve(curve);
                self.active_tab = ViewTab::Overlay;
                self.reset_plots = true;
                let tname = self.active_overlay_tab_name();
                self.status_msg = match lang {
                    Lang::En => format!("Added '{} (Cp_ex)' to '{tname}'.", a.name),
                    Lang::Pl => format!("Dodano '{} (Cp_ex)' do '{tname}'.", a.name),
                };
            }
        }
        if let Some(id) = act_overlay_analysis_fit {
            if let Some(a) = self.project_analyses.iter().find(|a| a.id == id).cloned() {
                let color_idx = self.overlay_next_color;
                self.overlay_next_color = self.overlay_next_color.wrapping_add(1);
                let curve = OverlayCurve {
                    name: format!("{} (Fit)", a.name),
                    y_unit_label: "J/(mol·K)".into(),
                    temp_c: a.temp_cp,
                    y: a.fit_curve,
                    visible: true,
                    y_offset: 0.0,
                    color_idx,
                    mw_kda: crate::parse_f64_pl(&a.mw_kda),
                    conc_mg_ml: crate::parse_f64_pl(&a.conc_mg_ml),
                    cell_volume_ul: crate::parse_f64_pl(&a.vol_ml).map(|v| v * 1000.0),
                    rate_c_min: crate::parse_f64_pl(&a.rate_c_min),
                    comment: a.note,
                };
                self.push_overlay_curve(curve);
                self.active_tab = ViewTab::Overlay;
                self.reset_plots = true;
                let tname = self.active_overlay_tab_name();
                self.status_msg = match lang {
                    Lang::En => format!("Added '{} (Fit)' to '{tname}'.", a.name),
                    Lang::Pl => format!("Dodano '{} (Fit)' do '{tname}'.", a.name),
                };
            }
        }
        if let Some(id) = act_load_sample {
            if let Some(sr) = self.find_library_scan(id).cloned() {
                self.sample_path = Some(sr.scan.source_path.clone());
                self.sample_scans = vec![sr.scan];
                self.sample_idx = 0;
                self.use_sample_scan_as_buffer = false;
                self.apply_metadata_from_sample();
                self.suggest_temp_ranges_from_sample();
                self.processed = None;
                self.fit_result = None;
                self.active_tab = ViewTab::Raw;
                self.reset_plots = true;
            }
        }
        if let Some(id) = act_load_buffer {
            if let Some(br) = self.find_library_scan(id).cloned() {
                self.buffer_path = Some(br.scan.source_path.clone());
                self.buffer_scans = vec![br.scan];
                self.buffer_idx = 0;
                self.use_sample_scan_as_buffer = false;
                self.run_processing_soft(false);
            }
        }
        if let Some(id) = act_overlay_scan {
            if let Some(sr) = self.find_library_scan(id).cloned() {
                self.add_raw_scan_to_overlay(&sr.scan, &sr.folder);
                self.active_tab = ViewTab::Overlay;
                self.reset_plots = true;
                let tname = self.active_overlay_tab_name();
                self.status_msg = match lang {
                    Lang::En => format!("Added '{}' to '{tname}'.", sr.scan.label),
                    Lang::Pl => format!("Dodano '{}' do '{tname}'.", sr.scan.label),
                };
            }
        }
        if let Some(id) = act_del_scan {
            self.project_scans.retain(|r| r.id != id);
        }
        if act_overlay_folder_heat {
            let sel_folder = self.proj_selected_folder.clone();
            let heat_only = self.overlay_heat_only;
            let scans: Vec<(String, RawScan)> = self
                .project_scans
                .iter()
                .filter(|r| {
                    sel_folder
                        .as_deref()
                        .map(|f| r.folder == f)
                        .unwrap_or(true)
                        && (!heat_only || r.scan.is_heating)
                })
                .map(|r| (r.folder.clone(), r.scan.clone()))
                .collect();
            let n = scans.len();
            for (folder, s) in &scans {
                self.add_raw_scan_to_overlay(s, folder);
            }
            if n > 0 {
                self.active_tab = ViewTab::Overlay;
                self.reset_plots = true;
                let tname = self.active_overlay_tab_name();
                self.status_msg = match lang {
                    Lang::En => format!("Added {n} scan(s) to '{tname}'."),
                    Lang::Pl => format!("Dodano skany ({n}) do '{tname}'."),
                };
            }
        }
    }
}
