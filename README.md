# DSC Toolbox

[![Latest Release](https://img.shields.io/github/v/release/piobruzdpg/DSC_toolbox?label=Download%20Latest&color=2ea043)](https://github.com/piobruzdpg/DSC_toolbox/releases/latest)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-blue)](https://github.com/piobruzdpg/DSC_toolbox/releases/latest)

## Downloads (Latest Release: `v2.4.2`)

**[-> Open Releases Page](https://github.com/piobruzdpg/DSC_toolbox/releases/latest)**

| Platform | Direct Download | Notes |
|---|---|---|
| **macOS Apple Silicon (M1–M4+)** | [DSC_Toolbox_2.4.2_macOS_AppleSilicon_arm64.zip](https://github.com/piobruzdpg/DSC_toolbox/releases/download/v2.4.2/DSC_Toolbox_2.4.2_macOS_AppleSilicon_arm64.zip) | Ad-hoc signed `.app` (`xattr -cr` if blocked) |
| **macOS Intel (`x86_64`)** | [DSC_Toolbox_2.4.2_macOS_Intel_x86_64.zip](https://github.com/piobruzdpg/DSC_toolbox/releases/download/v2.4.2/DSC_Toolbox_2.4.2_macOS_Intel_x86_64.zip) | Ad-hoc signed `.app` (`xattr -cr` if blocked) |
| **Windows (`x86_64`)** | [DSC_Toolbox_2.4.2_Windows_x86_64.zip](https://github.com/piobruzdpg/DSC_toolbox/releases/download/v2.4.2/DSC_Toolbox_2.4.2_Windows_x86_64.zip) | Single `.exe`, no console window |
| **Linux (`x86_64`)** | [DSC_Toolbox_2.4.2_Linux_x86_64.tar.gz](https://github.com/piobruzdpg/DSC_toolbox/releases/download/v2.4.2/DSC_Toolbox_2.4.2_Linux_x86_64.tar.gz) | Built on Ubuntu 22.04 (`libgtk-3-0`, OpenGL) |

> **First launch tip:**  
> - **macOS:** If Gatekeeper blocks an unsigned app, run `xattr -cr /path/to/DSC_Toolbox.app`.  
> - **Windows:** If SmartScreen warns about an unrecognized app, click *More info -> Run anyway*.  
> - **Linux:** Extract with `tar -xzf DSC_Toolbox_2.4.2_Linux_x86_64.tar.gz` and run `./DSC_Toolbox`.

## Documentation & Manuals

| Audience | Language | PDF Guide |
|---|---|---|
| **Professionals / Technical Reference** (19 models, formats, benchmarks, troubleshooting) | EN | [DSC_Toolbox_Professional_Manual_EN.pdf](docs/DSC_Toolbox_Professional_Manual_EN.pdf) |
| **Students — Chemistry** ($A \rightleftharpoons B$, Kirchhoff & Gibbs–Helmholtz) | PL / EN | [PL](docs/DSC_Toolbox_Student_Guide_Chemistry_PL.pdf) · [EN](docs/DSC_Toolbox_Student_Guide_Chemistry_EN.pdf) |
| **Students — Biotechnology** (protein denaturation, $N \rightleftharpoons U$, $\Delta C_p$, rescans) | PL / EN | [PL](docs/DSC_Toolbox_Student_Guide_Biotech_PL.pdf) · [EN](docs/DSC_Toolbox_Student_Guide_Biotech_EN.pdf) |

---

Lightweight, native **Differential Scanning Calorimetry (DSC)** analysis tool for protein thermal denaturation thermodynamics — built in **Rust** (`eframe`/`egui_plot` + `nalgebra` + `flate2`) as a fast, modern replacement for the legacy CSC / TA Instruments NanoAnalyze workflow.

- **~3 MB zipped / ~7 MB binary** (vs. ~1.5 GB NanoAnalyze), launches in < 0.2 s
- **Direct native `.dsc` and `.csc` file import** (no NanoAnalyze, Windows, or .NET required)
- **Full PL / EN interface** (Polish by default, instant switch in the bottom status bar)
- **Smooth on large scans (50 000–100 000+ pts)** using LTTB downsampling for 60 FPS plotting and two-stage bounded Levenberg–Marquardt fitting

---

## Features

### Native File Import & Project Management
- **TA Instruments / CSC Nano DSC (`.dsc`)**: directly decodes `gzip`-compressed `.NET BinaryFormatter (MS-NRBF)` streams (`CSC.DSCRun3Data`), listing every heating/cooling scan together with metadata (`_Rate`, `_LowerTemp`, `_UpperTemp`, `cellVolume`, `concentration`, `molWeight`, `_Pressure`, `_Time`, `_Comments`). Verified against **291 real `.dsc` files (2014–2022)**.
- **TA Instruments / CSC NanoAnalyze (`.csc`)**: imports `System.Data.DataSet` (`MS-NRBF`) projects including fallback metadata parsing from embedded `DSCConverterSettings` blobs (>64 KB supported while skipping multi-MB `Baseline` blobs).
- **CSV / TXT / TSV**: automatic delimiter detection (`;`, tab, `,`, whitespace, Polish decimal comma), selectable temperature (`°C` / `K`) and signal units (`nW`, `µW`, `mW`, or molar `J/(mol·K)`).
- **Missing-metadata warnings**: warns when `MW` or `Conc.` is absent instead of silently reusing previous values, and offers filename concentration hints (`2mgml`, `4mgmL`, etc.).
- **Project Explorer & `.dscproj` archives**: separate floating window with data folders, deduplicated scan library, independent saved analyses (settings, notes, thermodynamic & fit outputs, cached curves), and gzip-compressed self-contained `.dscproj` files.

### Processing & Model-Independent Thermodynamics
- Buffer subtraction (linearly interpolated) or direct subtraction of another scan from the same `.dsc` file (e.g., lysozyme rescan)
- Optional **PSV `[mL/g]`** partial specific volume correction (displaced-water offset on absolute molar `Cp`)
- Baselines: **Minimum shift**, **Linear (`pre -> post`)**, and **Iterative Sigmoidal Progress** (preserving signed $\Delta C_p$)
- Interactive two-click range picking (`Analysis Range`, `Pre`, `Post`, and fit `Exclude`) with **LMB box zoom**, **RMB pan**, and **double-click / Reset Zoom**
- Plots displayed in **`kJ/(mol·K)`** with top-left legends and non-overlapping Y-axis margins
- Summary: $T_m$, $\Delta H_{\text{cal}}$, $\Delta H_{\text{vH}}$, $\text{CU} = \Delta H_{\text{vH}} / \Delta H_{\text{cal}}$, signed $\Delta C_p$, $\Delta S(T_m)$, and **Gibbs–Helmholtz $\Delta G(T)$** with cold denaturation estimate $T_{\text{cold}}$

### 19 Denaturation Models (with SE, $R^2$, RMSE, $\chi^2_{\text{red}}$)
- **Two-State** (`N <=> U`), **Scaled (`Aw`)**, **`+ ΔCp`**, **`Scaled + ΔCp`**
- **Deconvolution:** `2 ×` and `3 ×` Two-State (unscaled & scaled `Aw`) with smart peak/shoulder detection
- **Three-State Sequential** (`N <=> I <=> U`) & **Scaled (`Aw`)** (Freire–Biltonen partition function)
- **Dimer Dissociation** (`N₂ <=> 2U`) & **Scaled (`Aw`)** (Takahashi–Sturtevant equilibrium)
- **Irreversible Kinetic** (`N -> D`) & **Scaled (`Aw`)**
- **Two-Step Irreversible** (`N -> I -> D`) (Lyubarev–Kurganov exponential integrator)
- **Lumry–Eyring** (`N <=> U -> D`) & **Scaled (`Aw`)**
- **Zimm–Bragg (in water)** & **Scaled (`Aw`)**

All models include **draggable `p0` controls**, **live `p0` preview** with multi-peak/step components, and **`Fit -> p0`**.

### Comparison & Export
- Multi-tab **Comparison (`Porównanie` / `Overlay`)** with `+ All samples`, `+ All buffers`, `Heat only`, `+ Cp_ex`, `+ Fit`, per-curve Y offset, `Auto-stack`, `Subtract 1st` difference view, and tidy CSV export
- **Results Table** + CSV export (`*_Summary.csv`, `*_Curves.csv`, results table CSV)
- Dark / Light theme toggle

---

## Build from Source (Rust)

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

*(Earlier prototype Python scripts remain available in git history up to tag `v2.4.1`.)*

---

## Author

**Piotr Bruździak**  
Department of Physical Chemistry, Gdańsk University of Technology  
Contact: *piotr.bruzdziak@pg.edu.pl*
