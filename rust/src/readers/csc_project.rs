//! Native reader for TA Instruments / CSC NanoAnalyze `.csc` project files.
//!
//! Structure verified against real NanoAnalyze `.csc` projects (`tau-ubi-0.05.csc`, `pepk.csc`):
//!   gzip stream -> .NET BinaryFormatter (MS-NRBF) `CSC.CSCDataSet.CSCDataSet` (`System.Data.DataSet`)
//!     - `DataSet.Tables_i`: nested MS-NRBF `byte[]` describing `System.Data.DataTable` schema
//!     - `DataTable_i.Records`: `ArrayList` whose first `_size` items are column arrays
//!     - `treeFoldersx`: `[FolderID, Name, ChildItemID]`
//!     - `treeItemsx`: `[ItemID, Name, Type, FolderID, Value]`
//!     - `<table_name>`: `[temp(°C), power, time(seconds), pressure(A), scan rate(°C/min), AnalysisData]`
//!     - `<table_name>KVP`: `[Key, Value]` (metadata + `lastPre*`/`lastPost*`/`lastTmax`/`lastEnthalpy`/`lastEntropy` + optional `dscConverter`)
//!     - `<table_name>CONST`: `[Key, Value]` (`Volume`, `Mass`, `Conc`, `MW`, `PSV`, `CalUnits`)
//!     - `<table_name>FIT`: `[X, Y, Residual, Excluded]` (optional saved fitted curve)
//!
//! When `*CONST` lacks conversion parameters, falls back to the embedded
//! `CSC.DSCAnalysis.DSCConverterSettings` MS-NRBF blob inside `KVP["dscConverter"]`.
//! Huge internal GUI blobs inside `*KVP` (e.g., 5+ MB `Baseline`) are skipped
//! without allocating strings so even 20+ MB `.csc` projects load in a fraction of a second.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;

use super::{sanitize_and_sort_asc, RawScan, SignalUnit};

const MAX_RETAINED_STRING_BYTES: usize = 65_536;
const MAX_CONVERTER_STRING_BYTES: usize = 4 * 1024 * 1024;

/// Returns true for oversized KVP strings that contain a nested MS-NRBF
/// `CSC.DSCAnalysis.DSCConverterSettings` stream (e.g., `tau-ubi-0.05.csc`
/// stores a 165 KB `dscConverter` blob alongside a 5.6 MB `Baseline` blob).
fn is_converter_nrbf(bytes: &[u8]) -> bool {
    if bytes.len() > MAX_CONVERTER_STRING_BYTES || !bytes.starts_with(&[0, 1, 0, 0, 0]) {
        return false;
    }
    let needle = b"DSCConverterSettings";
    let head_len = bytes.len().min(2048);
    bytes[..head_len]
        .windows(needle.len())
        .any(|w| w == needle)
}

#[derive(Debug, Clone)]
pub struct CscFolder {
    pub id: i32,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct CscSavedFit {
    #[allow(dead_code)]
    pub x: Vec<f64>,
    #[allow(dead_code)]
    pub y: Vec<f64>,
    #[allow(dead_code)]
    pub residual: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct CscScanEntry {
    pub folder_id: i32,
    pub folder_name: String,
    pub scan_name: String,
    #[allow(dead_code)]
    pub table_name: String,
    pub scan: RawScan,
    pub last_pre_range: Option<(f64, f64)>,
    pub last_post_range: Option<(f64, f64)>,
    pub last_tm_c: Option<f64>,
    pub last_enthalpy: Option<f64>,
    pub last_entropy: Option<f64>,
    pub saved_fit_points: usize,
    #[allow(dead_code)]
    pub saved_fit: Option<CscSavedFit>,
    pub cal_units: bool,
}

#[derive(Debug, Clone)]
pub struct CscProject {
    pub name: String,
    pub source_path: String,
    pub folders: Vec<CscFolder>,
    pub entries: Vec<CscScanEntry>,
}

#[derive(Debug, Clone)]
struct ClassDef {
    name: String,
    members: Vec<String>,
    btypes: Vec<u8>,
    add_info: Vec<u8>,
}

#[derive(Debug, Clone)]
enum Val {
    #[allow(dead_code)]
    Bool(bool),
    I32(i32),
    F64(f64),
    Str(String),
    SkippedStr,
    Ref(i32),
    Null,
}

#[derive(Debug, Clone)]
enum Obj {
    Bytes(Vec<u8>),
    Doubles(Vec<f64>),
    I32s(Vec<i32>),
    Str(String),
    Arr(Vec<Val>),
    ArrayList {
        items_ref: Option<i32>,
        size: usize,
    },
    GenericObj {
        class_name: String,
        fields: HashMap<String, Val>,
    },
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let b = *self.data.get(self.pos).ok_or("Unexpected EOF reading u8")?;
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("Offset overflow")?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or("Unexpected EOF reading slice")?;
        self.pos = end;
        Ok(s)
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_7bit_len(&mut self) -> Result<usize, String> {
        let mut val: usize = 0;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            val |= ((b & 0x7F) as usize) << shift;
            if (b & 0x80) == 0 {
                return Ok(val);
            }
            shift += 7;
        }
        Err("Invalid 7-bit string length".into())
    }

    fn read_lp_string(&mut self, max_keep: usize) -> Result<Option<String>, String> {
        let n = self.read_7bit_len()?;
        let bytes = self.read_bytes(n)?;
        if n <= max_keep || (max_keep >= MAX_RETAINED_STRING_BYTES && is_converter_nrbf(bytes)) {
            Ok(Some(String::from_utf8_lossy(bytes).into_owned()))
        } else {
            Ok(None)
        }
    }

    fn read_prim(&mut self, pt: u8, max_keep_str: usize) -> Result<Val, String> {
        match pt {
            1 => Ok(Val::Bool(self.read_u8()? != 0)),
            2 | 10 => {
                self.read_u8()?;
                Ok(Val::Null)
            }
            3 => {
                let b0 = self.read_u8()?;
                let extra = if (b0 & 0x80) == 0 {
                    0
                } else if (b0 & 0xE0) == 0xC0 {
                    1
                } else if (b0 & 0xF0) == 0xE0 {
                    2
                } else {
                    3
                };
                self.read_bytes(extra)?;
                Ok(Val::Null)
            }
            5 | 18 => match self.read_lp_string(max_keep_str)? {
                Some(s) => Ok(Val::Str(s)),
                None => Ok(Val::SkippedStr),
            },
            6 => Ok(Val::F64(self.read_f64()?)),
            7 | 14 => {
                self.read_bytes(2)?;
                Ok(Val::Null)
            }
            8 => Ok(Val::I32(self.read_i32()?)),
            11 => {
                let b = self.read_bytes(4)?;
                Ok(Val::F64(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64))
            }
            9 | 12 | 13 | 15 | 16 => {
                let len = if pt == 15 { 4 } else { 8 };
                self.read_bytes(len)?;
                Ok(Val::Null)
            }
            other => Err(format!("Unsupported MS-NRBF primitive type: {other}")),
        }
    }

    fn read_class_info(&mut self) -> Result<(i32, String, Vec<String>), String> {
        let oid = self.read_i32()?;
        let name = self.read_lp_string(1024)?.unwrap_or_default();
        let mc = self.read_i32()?.max(0) as usize;
        let mut members = Vec::with_capacity(mc);
        for _ in 0..mc {
            members.push(self.read_lp_string(1024)?.unwrap_or_default());
        }
        Ok((oid, name, members))
    }

    fn read_type_info(&mut self, mc: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        let btypes = self.read_bytes(mc)?.to_vec();
        let mut add_info = vec![0u8; mc];
        for (i, &bt) in btypes.iter().enumerate() {
            match bt {
                0 | 7 => add_info[i] = self.read_u8()?,
                1 | 2 | 5 | 6 => {}
                3 => {
                    let _ = self.read_lp_string(512)?;
                }
                4 => {
                    let _ = self.read_lp_string(512)?;
                    let _ = self.read_i32()?;
                }
                other => return Err(format!("Unsupported MS-NRBF binary type: {other}")),
            }
        }
        Ok((btypes, add_info))
    }
}

struct NrbfStore {
    root_id: Option<i32>,
    cdefs: HashMap<i32, ClassDef>,
    objs: HashMap<i32, Obj>,
    keep_bytes: bool,
    max_str_bytes: usize,
}

impl NrbfStore {
    fn parse(data: &[u8], keep_bytes: bool, max_str_bytes: usize) -> Result<Self, String> {
        let mut store = Self {
            root_id: None,
            cdefs: HashMap::new(),
            objs: HashMap::new(),
            keep_bytes,
            max_str_bytes,
        };
        let mut cur = Cursor::new(data);
        while cur.remaining() > 0 {
            let val = store.read_record(&mut cur)?;
            if matches!(val, Val::Null) && cur.pos >= data.len() {
                break;
            }
            if store.root_id.is_some() && cur.pos < data.len() && data[cur.pos] == 11 {
                break;
            }
        }
        Ok(store)
    }

    fn read_record(&mut self, cur: &mut Cursor) -> Result<Val, String> {
        let rt = cur.read_u8()?;
        match rt {
            0 => {
                self.root_id = Some(cur.read_i32()?);
                let _ = cur.read_i32()?;
                let _ = cur.read_i32()?;
                let _ = cur.read_i32()?;
                Ok(Val::Null)
            }
            12 => {
                let _ = cur.read_i32()?;
                let _ = cur.read_lp_string(1024)?;
                Ok(Val::Null)
            }
            4 | 5 => {
                let (oid, name, members) = cur.read_class_info()?;
                let (btypes, add_info) = cur.read_type_info(members.len())?;
                if rt == 5 {
                    let _ = cur.read_i32()?;
                }
                let cd = ClassDef {
                    name,
                    members,
                    btypes,
                    add_info,
                };
                self.cdefs.insert(oid, cd.clone());
                self.read_class_body(cur, oid, &cd)?;
                Ok(Val::Ref(oid))
            }
            1 => {
                let oid = cur.read_i32()?;
                let mid = cur.read_i32()?;
                let cd = self
                    .cdefs
                    .get(&mid)
                    .ok_or_else(|| format!("Unknown ClassWithId metadata id {mid}"))?
                    .clone();
                self.read_class_body(cur, oid, &cd)?;
                Ok(Val::Ref(oid))
            }
            6 => {
                let oid = cur.read_i32()?;
                if let Some(s) = cur.read_lp_string(self.max_str_bytes)? {
                    self.objs.insert(oid, Obj::Str(s));
                    Ok(Val::Ref(oid))
                } else {
                    Ok(Val::SkippedStr)
                }
            }
            8 => {
                let pt = cur.read_u8()?;
                cur.read_prim(pt, self.max_str_bytes)
            }
            9 => Ok(Val::Ref(cur.read_i32()?)),
            10 => Ok(Val::Null),
            13 => {
                let n = cur.read_u8()? as i32;
                Ok(Val::I32(-n - 10_000_000)) // sentinel handled inside arrays only
            }
            14 => {
                let n = cur.read_i32()?;
                Ok(Val::I32(-n - 10_000_000))
            }
            15 => {
                // ArraySinglePrimitive
                let oid = cur.read_i32()?;
                let cnt = cur.read_i32()?.max(0) as usize;
                let pt = cur.read_u8()?;
                match pt {
                    2 => {
                        let b = cur.read_bytes(cnt)?;
                        if self.keep_bytes {
                            self.objs.insert(oid, Obj::Bytes(b.to_vec()));
                        }
                    }
                    6 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            v.push(cur.read_f64()?);
                        }
                        self.objs.insert(oid, Obj::Doubles(v));
                    }
                    8 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            v.push(cur.read_i32()?);
                        }
                        self.objs.insert(oid, Obj::I32s(v));
                    }
                    1 => {
                        cur.read_bytes(cnt)?;
                    }
                    11 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            let b = cur.read_bytes(4)?;
                            v.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64);
                        }
                        self.objs.insert(oid, Obj::Doubles(v));
                    }
                    _ => {
                        for _ in 0..cnt {
                            let _ = cur.read_prim(pt, 0)?;
                        }
                    }
                }
                Ok(Val::Ref(oid))
            }
            7 | 16 | 17 => {
                let oid = cur.read_i32()?;
                let total = if rt == 7 {
                    let at = cur.read_u8()?;
                    let rank = cur.read_i32()?.max(0) as usize;
                    let mut prod = 1usize;
                    for _ in 0..rank {
                        prod = prod.saturating_mul(cur.read_i32()?.max(0) as usize);
                    }
                    if matches!(at, 3 | 4 | 5) {
                        for _ in 0..rank {
                            let _ = cur.read_i32()?;
                        }
                    }
                    let ebt = cur.read_u8()?;
                    match ebt {
                        0 | 7 => {
                            let _ = cur.read_u8()?;
                        }
                        3 => {
                            let _ = cur.read_lp_string(512)?;
                        }
                        4 => {
                            let _ = cur.read_lp_string(512)?;
                            let _ = cur.read_i32()?;
                        }
                        _ => {}
                    }
                    prod
                } else {
                    cur.read_i32()?.max(0) as usize
                };

                let mut items = Vec::with_capacity(total.min(100_000));
                while items.len() < total {
                    let next_rt = *cur
                        .data
                        .get(cur.pos)
                        .ok_or("Unexpected EOF inside array")?;
                    if next_rt == 13 {
                        cur.pos += 1;
                        let n = cur.read_u8()? as usize;
                        items.resize(items.len() + n, Val::Null);
                    } else if next_rt == 14 {
                        cur.pos += 1;
                        let n = cur.read_i32()?.max(0) as usize;
                        items.resize(items.len() + n, Val::Null);
                    } else {
                        let it = self.read_record(cur)?;
                        items.push(it);
                    }
                }
                self.objs.insert(oid, Obj::Arr(items));
                Ok(Val::Ref(oid))
            }
            11 => {
                // MessageEnd — jump to end cleanly
                cur.pos = cur.data.len();
                Ok(Val::Null)
            }
            other => Err(format!(
                "Unsupported MS-NRBF record {other} in .csc at offset {}",
                cur.pos.saturating_sub(1)
            )),
        }
    }

    fn read_class_body(&mut self, cur: &mut Cursor, oid: i32, cd: &ClassDef) -> Result<(), String> {
        let is_al = cd.name == "System.Collections.ArrayList";
        let is_ds = cd.name == "CSC.CSCDataSet.CSCDataSet" || cd.name == "System.Data.DataSet";
        let is_dt = cd.name == "System.Data.DataTable";
        let is_conv = cd.name == "CSC.DSCAnalysis.DSCConverterSettings";

        if is_al {
            let mut items_ref = None;
            let mut size = 0usize;
            for i in 0..cd.members.len() {
                let v = if cd.btypes[i] == 0 {
                    cur.read_prim(cd.add_info[i], self.max_str_bytes)?
                } else {
                    self.read_record(cur)?
                };
                match cd.members[i].as_str() {
                    "_items" => {
                        if let Val::Ref(r) = v {
                            items_ref = Some(r);
                        }
                    }
                    "_size" => {
                        if let Val::I32(n) = v {
                            size = n.max(0) as usize;
                        }
                    }
                    _ => {}
                }
            }
            self.objs.insert(oid, Obj::ArrayList { items_ref, size });
            return Ok(());
        }

        if is_ds || is_dt || is_conv {
            let mut fields = HashMap::with_capacity(cd.members.len());
            for i in 0..cd.members.len() {
                let v = if cd.btypes[i] == 0 {
                    cur.read_prim(cd.add_info[i], self.max_str_bytes)?
                } else {
                    self.read_record(cur)?
                };
                fields.insert(cd.members[i].clone(), v);
            }
            self.objs.insert(
                oid,
                Obj::GenericObj {
                    class_name: cd.name.clone(),
                    fields,
                },
            );
            return Ok(());
        }

        // Skip fields of unneeded auxiliary classes
        for i in 0..cd.members.len() {
            if cd.btypes[i] == 0 {
                let _ = cur.read_prim(cd.add_info[i], 0)?;
            } else {
                let _ = self.read_record(cur)?;
            }
        }
        Ok(())
    }

    fn resolve_str(&self, v: &Val) -> Option<String> {
        match v {
            Val::Str(s) => Some(s.clone()),
            Val::Ref(id) => match self.objs.get(id) {
                Some(Obj::Str(s)) => Some(s.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    fn resolve_i32(&self, v: &Val) -> Option<i32> {
        match v {
            Val::I32(n) => Some(*n),
            _ => None,
        }
    }

    fn resolve_f64(&self, v: &Val) -> Option<f64> {
        match v {
            Val::F64(x) if x.is_finite() => Some(*x),
            _ => None,
        }
    }

    fn resolve_bool(&self, v: &Val) -> Option<bool> {
        match v {
            Val::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn get_table_columns(&self, ds_fields: &HashMap<String, Val>, idx: usize) -> Vec<Val> {
        let key = format!("DataTable_{idx}.Records");
        let Some(Val::Ref(al_id)) = ds_fields.get(&key) else {
            return Vec::new();
        };
        let Some(Obj::ArrayList {
            items_ref: Some(items_id),
            size,
        }) = self.objs.get(al_id)
        else {
            return Vec::new();
        };
        let Some(Obj::Arr(arr)) = self.objs.get(items_id) else {
            return Vec::new();
        };
        arr.iter().take(*size).cloned().collect()
    }

    fn col_as_f64(&self, col_val: &Val, nrows: usize) -> Vec<f64> {
        let Val::Ref(cid) = col_val else {
            return Vec::new();
        };
        match self.objs.get(cid) {
            Some(Obj::Doubles(v)) => v.iter().take(nrows).copied().collect(),
            Some(Obj::I32s(v)) => v.iter().take(nrows).map(|&x| x as f64).collect(),
            Some(Obj::Arr(items)) => items
                .iter()
                .take(nrows)
                .map(|it| match it {
                    Val::F64(x) => *x,
                    Val::I32(x) => *x as f64,
                    _ => f64::NAN,
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    fn col_as_i32(&self, col_val: &Val, nrows: usize) -> Vec<i32> {
        let Val::Ref(cid) = col_val else {
            return Vec::new();
        };
        match self.objs.get(cid) {
            Some(Obj::I32s(v)) => v.iter().take(nrows).copied().collect(),
            Some(Obj::Arr(items)) => items
                .iter()
                .take(nrows)
                .map(|it| match it {
                    Val::I32(x) => *x,
                    _ => 0,
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    fn col_as_str(&self, col_val: &Val, nrows: usize) -> Vec<Option<String>> {
        let Val::Ref(cid) = col_val else {
            return Vec::new();
        };
        match self.objs.get(cid) {
            Some(Obj::Arr(items)) => items
                .iter()
                .take(nrows)
                .map(|it| self.resolve_str(it))
                .collect(),
            _ => Vec::new(),
        }
    }
}

fn parse_table_schema(bytes: &[u8]) -> Option<(String, Vec<String>)> {
    let store = NrbfStore::parse(bytes, false, 4096).ok()?;
    let dt_fields = store.objs.values().find_map(|o| match o {
        Obj::GenericObj { class_name, fields } if class_name == "System.Data.DataTable" => {
            Some(fields)
        }
        _ => None,
    })?;
    let tname = dt_fields
        .get("DataTable.TableName")
        .and_then(|v| store.resolve_str(v))?;
    let ncols = dt_fields
        .get("DataTable.Columns.Count")
        .and_then(|v| store.resolve_i32(v))
        .unwrap_or(0)
        .max(0) as usize;
    let mut cols = Vec::with_capacity(ncols);
    for c in 0..ncols {
        let cn = dt_fields
            .get(&format!("DataTable.DataColumn_{c}.ColumnName"))
            .and_then(|v| store.resolve_str(v))
            .unwrap_or_default();
        cols.push(cn);
    }
    Some((tname, cols))
}

fn parse_kv_map(store: &NrbfStore, ds_fields: &HashMap<String, Val>, idx: usize, nrows: usize) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let cols = store.get_table_columns(ds_fields, idx);
    if cols.len() < 2 {
        return map;
    }
    let ks = store.col_as_str(&cols[0], nrows);
    let vs = store.col_as_str(&cols[1], nrows);
    for (k_opt, v_opt) in ks.into_iter().zip(vs.into_iter()) {
        if let (Some(k), Some(v)) = (k_opt, v_opt) {
            map.insert(k, v);
        }
    }
    map
}

#[derive(Debug, Clone, Default)]
struct ConverterSettings {
    volume_ml: Option<f64>,
    conc_mg_ml: Option<f64>,
    mw_kda: Option<f64>,
    cal_units: Option<bool>,
}

/// NanoAnalyze stores nested MS-NRBF byte streams inside `KVP["dscConverter"]`
/// by mapping each raw byte `0x00..=0xFF` to the matching Latin-1 Unicode scalar
/// (UTF-8 encoded inside the outer .NET string).
fn decode_latin1_bytes(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let code = ch as u32;
        if code > 0xFF {
            return None;
        }
        out.push(code as u8);
    }
    Some(out)
}

fn parse_dsc_converter_settings(s: &str) -> Option<ConverterSettings> {
    let bytes = decode_latin1_bytes(s)?;
    if bytes.len() < 17 || bytes[0] != 0 {
        return None;
    }
    let store = NrbfStore::parse(&bytes, false, 4096).ok()?;
    let fields = store.objs.values().find_map(|o| match o {
        Obj::GenericObj { class_name, fields }
            if class_name == "CSC.DSCAnalysis.DSCConverterSettings" =>
        {
            Some(fields)
        }
        _ => None,
    })?;

    let pos = |k: &str| {
        fields
            .get(k)
            .and_then(|v| store.resolve_f64(v))
            .filter(|&x| x > 0.0)
    };
    let volume_ml = pos("p_volume");
    let mass_mg = pos("p_mass");
    let conc_mg_ml = pos("p_concentration").or_else(|| match (mass_mg, volume_ml) {
        (Some(m), Some(v)) => Some(m / v),
        _ => None,
    });
    let mw_kda = pos("p_molecularWeight");
    let cal_units = fields.get("p_bCalUnits").and_then(|v| store.resolve_bool(v));

    Some(ConverterSettings {
        volume_ml,
        conc_mg_ml,
        mw_kda,
        cal_units,
    })
}

/// Extract a concentration hint (in mg/mL) from a filename or scan label
/// such as `2021.03.09.-woda-2mgmlpepk.dsc` or `bufor_oct-4mgmLpepK.dsc`.
/// Intended strictly as a user-visible suggestion, never as silent auto-fill.
pub fn parse_conc_hint_from_name(name: &str) -> Option<f64> {
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find("mg") {
        let mg_idx = search_from + rel;
        search_from = mg_idx + 2;

        // Verify "ml" follows after an optional separator ('/', ' ', '_', '-')
        let mut after_mg = mg_idx + 2;
        if after_mg < bytes.len() && matches!(bytes[after_mg], b'/' | b' ' | b'_' | b'-') {
            after_mg += 1;
        }
        if after_mg + 2 > bytes.len() || &bytes[after_mg..after_mg + 2] != b"ml" {
            continue;
        }

        // Skip optional separator immediately before "mg"
        let mut end = mg_idx;
        if end > 0 && matches!(bytes[end - 1], b' ' | b'_' | b'-') {
            end -= 1;
        }
        // Scan backwards for number (digits with at most one '.' or ',')
        let mut start = end;
        let mut seen_sep = false;
        let mut seen_digit = false;
        while start > 0 {
            let b = bytes[start - 1];
            if b.is_ascii_digit() {
                seen_digit = true;
                start -= 1;
            } else if (b == b'.' || b == b',') && !seen_sep && seen_digit {
                seen_sep = true;
                start -= 1;
            } else {
                break;
            }
        }
        if !seen_digit {
            continue;
        }
        // Trim leading '.' or ',' (e.g. ".2mgml" unlikely, keep only if followed by digit)
        let num_str = lower[start..end].replace(',', ".");
        if let Ok(val) = num_str.parse::<f64>() {
            if val.is_finite() && val > 0.0 && val <= 500.0 {
                return Some(val);
            }
        }
    }
    None
}

fn opt_f64(map: &HashMap<String, String>, key: &str) -> Option<f64> {
    map.get(key)
        .map(|s| s.trim().replace(',', "."))
        .and_then(|s| if s.is_empty() { None } else { s.parse::<f64>().ok() })
        .filter(|v| v.is_finite())
}

pub fn read_csc_project<P: AsRef<Path>>(path: P) -> Result<CscProject, String> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| format!("Failed to open .csc file '{}': {e}", path_ref.display()))?;
    let mut dec = GzDecoder::new(file);
    let mut decompressed = Vec::new();
    dec.read_to_end(&mut decompressed).map_err(|e| {
        format!(
            "File '{}' is not a valid gzip-compressed NanoAnalyze (.csc) file: {e}",
            path_ref.display()
        )
    })?;

    if decompressed.len() < 17 || decompressed[0] != 0 {
        return Err(format!("Invalid MS-NRBF stream in '{}'.", path_ref.display()));
    }

    let store = NrbfStore::parse(&decompressed, true, MAX_RETAINED_STRING_BYTES)?;
    let ds_id = store
        .root_id
        .ok_or("Missing root DataSet header in .csc file")?;
    let ds_fields = match store.objs.get(&ds_id) {
        Some(Obj::GenericObj { fields, .. }) => fields,
        _ => return Err("Root object in .csc file is not a CSCDataSet".into()),
    };

    let n_tables = ds_fields
        .get("DataSet.Tables.Count")
        .and_then(|v| store.resolve_i32(v))
        .unwrap_or(0)
        .max(0) as usize;

    // Index all tables by name
    let mut table_index: HashMap<String, (usize, usize, Vec<String>)> = HashMap::new();
    for i in 0..n_tables {
        let Some(Val::Ref(sb_id)) = ds_fields.get(&format!("DataSet.Tables_{i}")) else {
            continue;
        };
        let Some(Obj::Bytes(schema_bytes)) = store.objs.get(sb_id) else {
            continue;
        };
        let Some((tname, cols)) = parse_table_schema(schema_bytes) else {
            continue;
        };
        let nrows = ds_fields
            .get(&format!("DataTable_{i}.Rows.Count"))
            .and_then(|v| store.resolve_i32(v))
            .unwrap_or(0)
            .max(0) as usize;
        table_index.insert(tname, (i, nrows, cols));
    }

    // 1. Folders (`treeFoldersx`: FolderID, Name, ChildItemID)
    let mut folders = Vec::new();
    let mut folder_names: HashMap<i32, String> = HashMap::new();
    if let Some(&(ti, nrows, _)) = table_index.get("treeFoldersx") {
        let cols = store.get_table_columns(ds_fields, ti);
        if cols.len() >= 2 {
            let ids = store.col_as_i32(&cols[0], nrows);
            let names = store.col_as_str(&cols[1], nrows);
            for (id, nm_opt) in ids.into_iter().zip(names.into_iter()) {
                let nm = nm_opt.unwrap_or_else(|| format!("Folder {id}"));
                folder_names.insert(id, nm.clone());
                if id != 0 {
                    folders.push(CscFolder { id, name: nm });
                }
            }
        }
    }

    // 2. Tree items (`treeItemsx`: ItemID, Name, Type, FolderID, Value)
    let mut entries = Vec::new();
    let path_str = path_ref.to_string_lossy().into_owned();
    if let Some(&(ti, nrows, _)) = table_index.get("treeItemsx") {
        let cols = store.get_table_columns(ds_fields, ti);
        if cols.len() >= 5 {
            let names = store.col_as_str(&cols[1], nrows);
            let types = store.col_as_i32(&cols[2], nrows);
            let folder_ids = store.col_as_i32(&cols[3], nrows);
            let values = store.col_as_str(&cols[4], nrows);

            for r in 0..nrows {
                if types.get(r).copied().unwrap_or(0) != 2 {
                    continue;
                }
                let Some(table_name) = values.get(r).and_then(|o| o.clone()) else {
                    continue;
                };
                let scan_name = names
                    .get(r)
                    .and_then(|o| o.clone())
                    .unwrap_or_else(|| table_name.clone());
                let folder_id = folder_ids.get(r).copied().unwrap_or(0);
                let folder_name = folder_names
                    .get(&folder_id)
                    .cloned()
                    .unwrap_or_else(|| "Root".into());

                let Some(&(data_ti, data_rows, ref data_cols)) = table_index.get(&table_name) else {
                    continue;
                };
                if data_rows < 2 {
                    continue;
                }
                let dcols = store.get_table_columns(ds_fields, data_ti);
                let find_col = |needle: &str| -> Option<usize> {
                    data_cols
                        .iter()
                        .position(|c| c.to_ascii_lowercase().contains(needle))
                };
                let t_idx = find_col("temp").unwrap_or(0);
                let p_idx = find_col("power").unwrap_or(1);
                let tm_idx = find_col("time");
                let pr_idx = find_col("pressure");

                let t_raw = dcols
                    .get(t_idx)
                    .map(|c| store.col_as_f64(c, data_rows))
                    .unwrap_or_default();
                let y_raw = dcols
                    .get(p_idx)
                    .map(|c| store.col_as_f64(c, data_rows))
                    .unwrap_or_default();
                let time_raw = tm_idx
                    .and_then(|ci| dcols.get(ci))
                    .map(|c| store.col_as_f64(c, data_rows))
                    .unwrap_or_default();
                let pres_raw = pr_idx
                    .and_then(|ci| dcols.get(ci))
                    .map(|c| store.col_as_f64(c, data_rows))
                    .unwrap_or_default();

                if t_raw.len() < 2 || y_raw.len() < 2 {
                    continue;
                }

                // Read KVP and CONST tables
                let kvp = table_index
                    .get(&format!("{table_name}KVP"))
                    .map(|&(ki, kr, _)| parse_kv_map(&store, ds_fields, ki, kr))
                    .unwrap_or_default();
                let const_map = table_index
                    .get(&format!("{table_name}CONST"))
                    .map(|&(ki, kr, _)| parse_kv_map(&store, ds_fields, ki, kr))
                    .unwrap_or_default();

                // Fallback conversion settings embedded inside KVP["dscConverter"]
                let conv = kvp
                    .get("dscConverter")
                    .and_then(|s| parse_dsc_converter_settings(s));

                let is_heating = kvp
                    .get("bIsHeating")
                    .map(|s| s.eq_ignore_ascii_case("true"))
                    .unwrap_or_else(|| t_raw.last().unwrap_or(&0.0) >= t_raw.first().unwrap_or(&0.0));
                let rate = opt_f64(&kvp, "ScanRate");
                let lower_temp = opt_f64(&kvp, "LowerTemp");
                let upper_temp = opt_f64(&kvp, "UpperTemp");
                // In NanoAnalyze CONST/DSCConverterSettings/KVP, volume is in mL (e.g. 0.299/0.3) -> store as µL in RawScan
                let vol_ml = opt_f64(&const_map, "Volume")
                    .filter(|&v| v > 0.0)
                    .or_else(|| conv.as_ref().and_then(|c| c.volume_ml))
                    .or_else(|| opt_f64(&kvp, "cellVolume").filter(|&v| v > 0.0));
                let cell_volume_ul = vol_ml.map(|v| if v < 5.0 { v * 1000.0 } else { v });
                let conc_mg_ml = opt_f64(&const_map, "Conc")
                    .filter(|&v| v > 0.0)
                    .or_else(|| conv.as_ref().and_then(|c| c.conc_mg_ml))
                    .or_else(|| opt_f64(&kvp, "concentration").filter(|&v| v > 0.0));
                let mol_weight_kda = opt_f64(&const_map, "MW")
                    .filter(|&v| v > 0.0)
                    .or_else(|| conv.as_ref().and_then(|c| c.mw_kda))
                    .or_else(|| opt_f64(&kvp, "molWeight").filter(|&v| v > 0.0));
                let comment = kvp.get("comments").cloned().unwrap_or_default();

                let last_pre_range = match (
                    opt_f64(&kvp, "lastPreStartTemp"),
                    opt_f64(&kvp, "lastPreEndTemp"),
                ) {
                    (Some(a), Some(b)) if (b - a).abs() > 1e-6 => Some((a.min(b), a.max(b))),
                    _ => None,
                };
                let last_post_range = match (
                    opt_f64(&kvp, "lastPostStartTemp"),
                    opt_f64(&kvp, "lastPostEndTemp"),
                ) {
                    (Some(a), Some(b)) if (b - a).abs() > 1e-6 => Some((a.min(b), a.max(b))),
                    _ => None,
                };
                let last_tm_c = opt_f64(&kvp, "lastTmax");
                let last_enthalpy = opt_f64(&kvp, "lastEnthalpy");
                let last_entropy = opt_f64(&kvp, "lastEntropy");
                let cal_units = const_map
                    .get("CalUnits")
                    .map(|s| s.eq_ignore_ascii_case("true"))
                    .or_else(|| conv.as_ref().and_then(|c| c.cal_units))
                    .unwrap_or(false);

                // Read optional saved FIT table
                let saved_fit = table_index
                    .get(&format!("{table_name}FIT"))
                    .and_then(|&(fi, frows, _)| {
                        if frows < 2 {
                            return None;
                        }
                        let fcols = store.get_table_columns(ds_fields, fi);
                        if fcols.len() < 2 {
                            return None;
                        }
                        let x = store.col_as_f64(&fcols[0], frows);
                        let y = store.col_as_f64(&fcols[1], frows);
                        let residual = fcols
                            .get(2)
                            .map(|c| store.col_as_f64(c, frows))
                            .unwrap_or_default();
                        Some(CscSavedFit { x, y, residual })
                    });
                let saved_fit_points = saved_fit.as_ref().map(|f| f.x.len()).unwrap_or(0);

                let (temp_c, signal, pressure_atm, time_s) =
                    sanitize_and_sort_asc(&t_raw, &y_raw, &pres_raw, &time_raw);

                let scan = RawScan {
                    label: format!("{} · {}", folder_name, scan_name),
                    source_path: path_str.clone(),
                    step_index: entries.len(),
                    is_heating,
                    rate_c_min: rate,
                    lower_temp,
                    upper_temp,
                    cell_volume_ul,
                    conc_mg_ml,
                    mol_weight_kda,
                    comment,
                    temp_c,
                    signal,
                    pressure_atm,
                    time_s,
                    default_unit: SignalUnit::MicroWatt,
                };

                entries.push(CscScanEntry {
                    folder_id,
                    folder_name,
                    scan_name,
                    table_name,
                    scan,
                    last_pre_range,
                    last_post_range,
                    last_tm_c,
                    last_enthalpy,
                    last_entropy,
                    saved_fit_points,
                    saved_fit,
                    cal_units,
                });
            }
        }
    }

    if entries.is_empty() {
        return Err(format!(
            "No DSC scan entries found inside '{}'.",
            path_ref.display()
        ));
    }

    let proj_name = path_ref
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project.csc")
        .to_string();

    Ok(CscProject {
        name: proj_name,
        source_path: path_str,
        folders,
        entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_lp_str(out: &mut Vec<u8>, s: &str) {
        let mut n = s.len();
        loop {
            let mut b = (n & 0x7F) as u8;
            n >>= 7;
            if n != 0 {
                b |= 0x80;
            }
            out.push(b);
            if n == 0 {
                break;
            }
        }
        out.extend_from_slice(s.as_bytes());
    }

    fn build_mock_converter_nrbf(vol: f64, conc: f64, mass: f64, mw: f64, cal_units: bool) -> String {
        let mut b = Vec::new();
        // SerializedStreamHeader (record 0)
        b.push(0);
        b.extend_from_slice(&1i32.to_le_bytes()); // rootId
        b.extend_from_slice(&(-1i32).to_le_bytes()); // headerId
        b.extend_from_slice(&1i32.to_le_bytes()); // major
        b.extend_from_slice(&0i32.to_le_bytes()); // minor

        // ClassWithMembersAndTypes (record 4)
        b.push(4);
        b.extend_from_slice(&1i32.to_le_bytes()); // oid
        push_lp_str(&mut b, "CSC.DSCAnalysis.DSCConverterSettings");
        let members = [
            "p_bCalUnits",
            "p_volume",
            "p_concentration",
            "p_mass",
            "p_molecularWeight",
        ];
        b.extend_from_slice(&(members.len() as i32).to_le_bytes());
        for m in members {
            push_lp_str(&mut b, m);
        }
        // BinaryTypeEnum::Primitive (0) for all 5 fields
        b.extend_from_slice(&[0u8; 5]);
        // PrimitiveTypeEnum: Boolean(1), Double(6) x4
        b.extend_from_slice(&[1, 6, 6, 6, 6]);
        // Field values
        b.push(if cal_units { 1 } else { 0 });
        b.extend_from_slice(&vol.to_le_bytes());
        b.extend_from_slice(&conc.to_le_bytes());
        b.extend_from_slice(&mass.to_le_bytes());
        b.extend_from_slice(&mw.to_le_bytes());
        // MessageEnd (record 11)
        b.push(11);

        // Encode raw bytes as Latin-1 chars inside Rust String (same as .NET UTF-8 wrapping)
        b.into_iter().map(|byte| byte as char).collect()
    }

    #[test]
    fn parses_converter_settings_values_and_mass_fallback() {
        let blob = build_mock_converter_nrbf(0.299, 1.51793, 0.45386107, 8.565, true);
        let parsed = parse_dsc_converter_settings(&blob).expect("should parse");
        assert!((parsed.volume_ml.unwrap() - 0.299).abs() < 1e-12);
        assert!((parsed.conc_mg_ml.unwrap() - 1.51793).abs() < 1e-12);
        assert!((parsed.mw_kda.unwrap() - 8.565).abs() < 1e-12);
        assert_eq!(parsed.cal_units, Some(true));

        let by_mass = build_mock_converter_nrbf(0.3, f64::NAN, 0.6, 5.0, false);
        let p2 = parse_dsc_converter_settings(&by_mass).expect("should parse mass fallback");
        assert!((p2.conc_mg_ml.unwrap() - 2.0).abs() < 1e-12);
        assert!((p2.mw_kda.unwrap() - 5.0).abs() < 1e-12);
        assert_eq!(p2.cal_units, Some(false));

        let empty = build_mock_converter_nrbf(0.3, f64::NAN, f64::NAN, f64::NAN, false);
        let p3 = parse_dsc_converter_settings(&empty).expect("should parse NaNs");
        assert_eq!(p3.volume_ml, Some(0.3));
        assert_eq!(p3.conc_mg_ml, None);
        assert_eq!(p3.mw_kda, None);

        // Oversized (>64 KB) converter blob must still be recognized by is_converter_nrbf
        let mut padded_blob = blob.clone();
        padded_blob.push_str(&"x".repeat(170_000));
        assert!(is_converter_nrbf(&decode_latin1_bytes(&padded_blob).unwrap()));
        let mut fake_baseline = vec![0u8, 1, 0, 0, 0];
        fake_baseline.extend_from_slice(b"BaselineData");
        fake_baseline.resize(170_000, b'x');
        assert!(!is_converter_nrbf(&fake_baseline));
    }

    #[test]
    fn extracts_conc_hints_from_filenames() {
        assert_eq!(parse_conc_hint_from_name("2021.03.09.-woda-2mgmlpepk.dsc"), Some(2.0));
        assert_eq!(parse_conc_hint_from_name("2021.03.18-bufor_oct-4mgmLpepK.dsc"), Some(4.0));
        assert_eq!(parse_conc_hint_from_name("lysozyme_1.5_mg_ml.dsc"), Some(1.5));
        assert_eq!(parse_conc_hint_from_name("sample 1,25 mg/mL.txt"), Some(1.25));
        assert_eq!(parse_conc_hint_from_name("tau-ubi-0.05.csc"), None);
        assert_eq!(parse_conc_hint_from_name("20201125-lizozym-woda.dsc"), None);
        assert_eq!(parse_conc_hint_from_name("no_number_mgml.dsc"), None);
    }
}
