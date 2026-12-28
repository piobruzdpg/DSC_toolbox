# DSC Toolbox 2.0

Lightweight, native **Differential Scanning Calorimetry (DSC)** analysis tool for protein thermal denaturation thermodynamics — built in **Rust** (`eframe`/`egui_plot` + `nalgebra` + `flate2`) as a fast, modern replacement for the legacy CSC / TA Instruments NanoAnalyze workflow.

- **~6–8 MB native binary** (vs. ~1.5 GB NanoAnalyze), launches in < 0.2 s
- **Direct native `.dsc` file import** (no NanoAnalyze, Windows, or .NET required!)
- **Smooth on large scans (50 000–100 000+ pts)** using LTTB downsampling for 60 FPS plotting and two-stage bounded Levenberg–Marquardt fitting

---

## Features

### Native File Import
- **TA Instruments / CSC Nano DSC (`.dsc`)**: directly decodes `gzip`-compressed `.NET BinaryFormatter (MS-NRBF)` streams (`CSC.DSCRun3Data`), listing every heating/cooling scan together with metadata (`_Rate`, `_LowerTemp`, `_UpperTemp`, `cellVolume`, `concentration`, `molWeight`, `_Pressure`, `_Time`, `_Comments`). Verified against **291 real `.dsc` files (2014–2022)** spanning up to 20 scans and 96 000+ points per file.
- **CSV / TXT / TSV**: automatic delimiter detection (`;`, tab, `,`, whitespace, Polish decimal comma), selectable temperature (`°C` / `K`) and signal units (`nW`, `µW`, `mW`, or already-converted molar `J/(mol·K)`).
- **TA Instruments / CSC NanoAnalyze (`.csc`)**: directly decodes `gzip`-compressed `System.Data.DataSet` (`MS-NRBF`) project files into a dedicated **`CSC Project Explorer`** floating window (folders, all scans, saved `Tm`/`ΔH`/`ΔS`, `Pre`/`Post` ranges, `MW`/`Conc`/`Vol`, one-click load as Sample or Buffer, bulk import of saved results into the Results Table, and save to lightweight `.json` session). Verified on `tau-ubi-0.05.csc` (14 ms) and `pepk.csc` (22 MB, 34 ms).

### Processing & Model-Independent Thermodynamics
- Buffer subtraction (linearly interpolated onto the sample temperature axis) **or** direct subtraction of another scan from the same `.dsc` file (e.g., lysozyme rescan)
- Explicit signal-unit handling (`µW` default for Nano DSC `.dsc` raw heat flow)
- Baselines: **Minimum shift**, **Linear (`pre → post`)**, and **Iterative Sigmoidal Progress** (preserving the true sign of $\Delta C_p = C_{p,\text{D}}(T_m) - C_{p,\text{N}}(T_m)$)
- Interactive two-click range picking (`Pre`, `Post`, and artifact `Exclude` region for clipped high-temperature tails) with **LMB box zoom**, **RMB pan**, and **double-click / Reset Zoom**
- Clear step-by-step button **`Subtract Buffer & Plot Cp`** (auto-updates when loading a buffer or changing scans)
- Exact thermodynamic summary: $T_m$, $\Delta H_{\text{cal}}$, $\Delta H_{\text{vH}} = 4 R T_m^2 C_{p,\max} / \Delta H_{\text{cal}}$, cooperativity unit $\text{CU} = \Delta H_{\text{vH}} / \Delta H_{\text{cal}}$, signed $\Delta C_p$, $\Delta S(T_m)$, and **Gibbs–Helmholtz $\Delta G(T)$** curve with cold denaturation temperature estimate $T_{\text{cold}}$

### Denaturation Models (with Standard Errors, $R^2$, RMSE, $\chi^2_{\text{red}}$)
1. **Two-State Equilibrium** ($N \rightleftharpoons U$)
2. **Two-State Scaled ($A_w$)** — adds concentration/active-fraction scaling factor $A_w$ matching TA NanoAnalyze
3. **Two-State with $\Delta C_p$** ($N \rightleftharpoons U$, temperature-dependent $\Delta H(T)$ and $\Delta G(T)$)
4. **Two-State Scaled + $\Delta C_p$** ($A_w$, $\Delta H_0$, $T_m$, $\Delta C_p$)
5. **Deconvolution: $2 \times$ Two-State**, **$2 \times$ Two-State Scaled ($A_w$)**, and **$3 \times$ Two-State** (smart peak/shoulder detection + individual component curves — ideal for multi-domain proteins and lysozyme rescans)
6. **Irreversible Kinetic** ($N \to D$) & **Irreversible Scaled ($A_w$)**
7. **Lumry–Eyring** ($N \rightleftharpoons U \to D$) & **Lumry–Eyring Scaled ($A_w$)**
8. **Zimm–Bragg (in water)** (per residue $\times N$, $q = 16$) & **Zimm–Bragg Scaled ($A_w$)**

All models feature **draggable `p0` controls (`DragValue`)**, **live `p0` preview** (including multi-peak starting components), and **`Fit → p0`** for effortless manual seeding before fitting.

### Comparison & Export
- **Results Table** tab for accumulating and comparing multiple scans (e.g., scan 1 vs. rescan, cosolute concentration series)
- CSV export: `*_Summary.csv`, `*_Curves.csv` (molar $C_p$, baseline, excess $C_p$, model fit, residuals, deconvolution components, $\Delta G(T)$), results table CSV, and overlay CSV
- Multi-tab **Overlay / Porównanie** (`+ All samples`, `+ All buffers`, `Heat only`, `+ Cp_ex`, `+ Fit`, per-curve Y offset, auto-stacking, `Subtract 1st` difference view, CSV export)
- 19 denaturation models including `Two-State`, `Scaled (Aw)`, `ΔCp`, `2×`/`3× Deconvolution`, `Three-State Sequential (N <=> I <=> U)`, `Dimer Dissociation (N₂ <=> 2U)`, `Irreversible`, `Two-Step Irreversible (N -> I -> D)`, `Lumry–Eyring`, and `Zimm–Bragg`
- Full **PL / EN** interface (Polish by default, instant switch in the bottom status bar)
- Separate **Project Explorer** window with data folders, independent saved analyses (full settings, notes, thermodynamic outputs, and cached curves), `.csc` import into the project library, and self-contained gzipped `.dscproj` archives
- Dark / Light theme toggle

---

## Quick Start

### Precompiled macOS Apps (Releases)
Download the matching archive from [Releases](https://github.com/piobruzdpg/DSC_toolbox/releases):
- **Apple Silicon (M1–M4):** `DSC_Toolbox_2.4.1_macOS_AppleSilicon_arm64.zip`
- **Intel Mac:** `DSC_Toolbox_2.4.1_macOS_Intel_x86_64.zip`

Because the apps are ad-hoc signed rather than notarized, if macOS Gatekeeper blocks the first launch run:
```bash
xattr -cr /path/to/DSC_Toolbox.app
```

### Build & Run from Source (Rust)
```bash
cd rust
cargo test
cargo build --release
./target/release/dsc_toolbox
```

To batch-verify a directory of `.dsc` files from the command line:
```bash
./target/release/dsc_toolbox --verify-dir /path/to/dsc_folder
```

### Legacy Python Scripts
The original prototype scripts (`analyzer_gui.py`, `data_generator_gui.py`, `dsc_experiment.py`, `dsc_models.py`) are preserved in the repository root for reference.

---

## Author

**Piotr Bruździak**  
Department of Physical Chemistry, Gdańsk University of Technology  
Contact: *piotr.bruzdziak@pg.edu.pl*
