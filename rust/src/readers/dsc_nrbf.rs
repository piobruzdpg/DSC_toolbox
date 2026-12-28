//! Native reader for TA Instruments / CSC Nano DSC `.dsc` files.
//!
//! Structure verified across 291 real `.dsc` files (2014–2022):
//!   gzip stream -> .NET BinaryFormatter (MS-NRBF)
//!   root: `CSC.DSCRun3Data.ExperimentList` -> `StepArray` (`ArrayList`)
//!   items: `CSC.DSCRun3Data.StepData` -> `_DataPoints` (`CSC.DSCRun3Data.DataPoint[]`)
//!   each DataPoint: `_Time` (f64 s), `_Heat` (f64 nW), `_Pressure` (f64 atm), `_Temp` (f64 °C)

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;

use super::{sanitize_and_sort_asc, RawScan, SignalUnit};

#[derive(Debug, Clone)]
struct ClassDef {
    name: String,
    members: Vec<String>,
    btypes: Vec<u8>,
    add_info: Vec<u8>, // primitive type code for bt == 0
}

#[derive(Debug, Clone)]
enum FieldVal {
    PrimF64(f64),
    PrimI32(i32),
    PrimBool(bool),
    Str(String),
    Ref(i32),
    Null,
}

#[derive(Debug, Clone)]
struct StepMeta {
    is_scan: bool,
    is_heating: bool,
    rate: Option<f64>,
    lower_temp: Option<f64>,
    upper_temp: Option<f64>,
    comments_ref: Option<FieldVal>,
    cell_volume_ref: Option<FieldVal>,
    conc_ref: Option<FieldVal>,
    mw_ref: Option<FieldVal>,
    dp_array_id: Option<i32>,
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
        let b = *self
            .data
            .get(self.pos)
            .ok_or("Unexpected EOF while reading u8")?;
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or("Integer overflow reading bytes")?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or("Unexpected EOF while reading slice")?;
        self.pos = end;
        Ok(slice)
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
        let mut shift: u32 = 0;
        for _ in 0..5 {
            let b = self.read_u8()?;
            val |= ((b & 0x7F) as usize) << shift;
            if (b & 0x80) == 0 {
                return Ok(val);
            }
            shift += 7;
        }
        Err("Invalid 7-bit length-prefixed string encoding".into())
    }

    fn read_lp_string(&mut self) -> Result<String, String> {
        let n = self.read_7bit_len()?;
        let bytes = self.read_bytes(n)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_primitive(&mut self, code: u8) -> Result<FieldVal, String> {
        match code {
            1 => Ok(FieldVal::PrimBool(self.read_u8()? != 0)),
            2 | 10 => {
                self.read_u8()?;
                Ok(FieldVal::Null)
            }
            3 => {
                // UTF-8 char in MS-NRBF (1–4 bytes)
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
                Ok(FieldVal::Null)
            }
            6 => Ok(FieldVal::PrimF64(self.read_f64()?)),
            7 | 14 => {
                self.read_bytes(2)?;
                Ok(FieldVal::Null)
            }
            8 => Ok(FieldVal::PrimI32(self.read_i32()?)),
            15 => {
                self.read_bytes(4)?;
                Ok(FieldVal::Null)
            }
            11 => {
                let b = self.read_bytes(4)?;
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
                Ok(FieldVal::PrimF64(v))
            }
            9 | 12 | 13 | 16 => {
                self.read_bytes(8)?;
                Ok(FieldVal::Null)
            }
            other => Err(format!("Unsupported MS-NRBF primitive type code: {other}")),
        }
    }

    fn read_class_info(&mut self) -> Result<(i32, String, Vec<String>), String> {
        let obj_id = self.read_i32()?;
        let name = self.read_lp_string()?;
        let count = self.read_i32()?.max(0) as usize;
        let mut members = Vec::with_capacity(count);
        for _ in 0..count {
            members.push(self.read_lp_string()?);
        }
        Ok((obj_id, name, members))
    }

    fn read_type_info(&mut self, count: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        let btypes = self.read_bytes(count)?.to_vec();
        let mut add_info = vec![0u8; count];
        for (i, &bt) in btypes.iter().enumerate() {
            match bt {
                0 | 7 => {
                    add_info[i] = self.read_u8()?;
                }
                1 | 2 | 5 | 6 => {}
                3 => {
                    let _ = self.read_lp_string()?;
                }
                4 => {
                    let _ = self.read_lp_string()?;
                    let _lib_id = self.read_i32()?;
                }
                other => {
                    return Err(format!("Unsupported MS-NRBF binary type enum: {other}"));
                }
            }
        }
        Ok((btypes, add_info))
    }

    fn read_member_ref_or_inline(
        &mut self,
        strings: &mut HashMap<i32, String>,
    ) -> Result<FieldVal, String> {
        let srt = self.read_u8()?;
        match srt {
            9 => Ok(FieldVal::Ref(self.read_i32()?)),
            6 => {
                let soid = self.read_i32()?;
                let s = self.read_lp_string()?;
                strings.insert(soid, s.clone());
                Ok(FieldVal::Str(s))
            }
            10 => Ok(FieldVal::Null),
            other => Err(format!("Unexpected inline member record type: {other}")),
        }
    }
}

fn resolve_string(val: &Option<FieldVal>, strings: &HashMap<i32, String>) -> String {
    match val {
        Some(FieldVal::Str(s)) => s.clone(),
        Some(FieldVal::Ref(id)) => strings.get(id).cloned().unwrap_or_default(),
        _ => String::new(),
    }
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    let trimmed = s.trim().replace(',', ".");
    if trimmed.is_empty() {
        None
    } else {
        trimmed.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

pub fn read_nano_dsc<P: AsRef<Path>>(path: P) -> Result<Vec<RawScan>, String> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| format!("Failed to open .dsc file '{}': {e}", path_ref.display()))?;

    let mut decoder = GzDecoder::new(file);
    let mut decompressed = Vec::new();
    decoder.read_to_end(&mut decompressed).map_err(|e| {
        format!(
            "File '{}' is not a valid gzip-compressed Nano DSC (.dsc) file: {e}",
            path_ref.display()
        )
    })?;

    if decompressed.len() < 17 || decompressed[0] != 0 {
        return Err(format!(
            "File '{}' does not contain a valid MS-NRBF header.",
            path_ref.display()
        ));
    }

    let mut cur = Cursor::new(&decompressed);
    let mut class_defs: HashMap<i32, ClassDef> = HashMap::new();
    let mut strings: HashMap<i32, String> = HashMap::new();
    let mut arrays: HashMap<i32, Vec<Option<i32>>> = HashMap::new();
    let mut data_points: HashMap<i32, (f64, f64, f64, f64)> = HashMap::new(); // (time, heat, pressure, temp)
    let mut steps_map: HashMap<i32, StepMeta> = HashMap::new();
    let mut step_order: Vec<i32> = Vec::new();
    let mut array_lists: HashMap<i32, (Option<i32>, usize)> = HashMap::new();
    let mut exp_step_array_ref: Option<i32> = None;

    let read_class_instance = |cur: &mut Cursor,
                               obj_id: i32,
                               cdef: &ClassDef,
                               strings: &mut HashMap<i32, String>,
                               data_points: &mut HashMap<i32, (f64, f64, f64, f64)>,
                               steps_map: &mut HashMap<i32, StepMeta>,
                               step_order: &mut Vec<i32>,
                               array_lists: &mut HashMap<i32, (Option<i32>, usize)>,
                               exp_step_array_ref: &mut Option<i32>|
     -> Result<(), String> {
        match cdef.name.as_str() {
            "CSC.DSCRun3Data.DataPoint" => {
                // Fast path: 4 IEEE 754 doubles (_Time, _Heat, _Pressure, _Temp)
                if cdef.members.len() == 4
                    && cdef.btypes.iter().all(|&bt| bt == 0)
                    && cdef.add_info.iter().all(|&ai| ai == 6)
                {
                    let mut time = 0.0;
                    let mut heat = 0.0;
                    let mut pressure = 0.0;
                    let mut temp = 0.0;
                    for nm in &cdef.members {
                        let v = cur.read_f64()?;
                        match nm.as_str() {
                            "_Time" => time = v,
                            "_Heat" => heat = v,
                            "_Pressure" => pressure = v,
                            "_Temp" => temp = v,
                            _ => {}
                        }
                    }
                    data_points.insert(obj_id, (time, heat, pressure, temp));
                } else {
                    let mut time = 0.0;
                    let mut heat = 0.0;
                    let mut pressure = 0.0;
                    let mut temp = 0.0;
                    for i in 0..cdef.members.len() {
                        let val = if cdef.btypes[i] == 0 {
                            cur.skip_primitive(cdef.add_info[i])?
                        } else {
                            cur.read_member_ref_or_inline(strings)?
                        };
                        if let FieldVal::PrimF64(v) = val {
                            match cdef.members[i].as_str() {
                                "_Time" => time = v,
                                "_Heat" => heat = v,
                                "_Pressure" => pressure = v,
                                "_Temp" => temp = v,
                                _ => {}
                            }
                        }
                    }
                    data_points.insert(obj_id, (time, heat, pressure, temp));
                }
            }
            "CSC.DSCRun3Data.StepData" => {
                let mut meta = StepMeta {
                    is_scan: true,
                    is_heating: true,
                    rate: None,
                    lower_temp: None,
                    upper_temp: None,
                    comments_ref: None,
                    cell_volume_ref: None,
                    conc_ref: None,
                    mw_ref: None,
                    dp_array_id: None,
                };
                for i in 0..cdef.members.len() {
                    let val = if cdef.btypes[i] == 0 {
                        cur.skip_primitive(cdef.add_info[i])?
                    } else {
                        cur.read_member_ref_or_inline(strings)?
                    };
                    match cdef.members[i].as_str() {
                        "_IsScan" => match val {
                            FieldVal::PrimI32(v) => meta.is_scan = v != 0,
                            FieldVal::PrimBool(b) => meta.is_scan = b,
                            _ => {}
                        },
                        "_IsHeating" => match val {
                            FieldVal::PrimI32(v) => meta.is_heating = v != 0,
                            FieldVal::PrimBool(b) => meta.is_heating = b,
                            _ => {}
                        },
                        "_Rate" => {
                            if let FieldVal::PrimF64(v) = val {
                                if v.is_finite() && v > 0.0 {
                                    meta.rate = Some(v);
                                }
                            }
                        }
                        "_LowerTemp" => {
                            if let FieldVal::PrimF64(v) = val {
                                if v.is_finite() {
                                    meta.lower_temp = Some(v);
                                }
                            }
                        }
                        "_UpperTemp" => {
                            if let FieldVal::PrimF64(v) = val {
                                if v.is_finite() {
                                    meta.upper_temp = Some(v);
                                }
                            }
                        }
                        "_DataPoints" => {
                            if let FieldVal::Ref(id) = val {
                                meta.dp_array_id = Some(id);
                            }
                        }
                        "_Comments" => meta.comments_ref = Some(val),
                        "cellVolume" => meta.cell_volume_ref = Some(val),
                        "concentration" => meta.conc_ref = Some(val),
                        "molWeight" => meta.mw_ref = Some(val),
                        _ => {}
                    }
                }
                step_order.push(obj_id);
                steps_map.insert(obj_id, meta);
            }
            "System.Collections.ArrayList" => {
                let mut items_id = None;
                let mut size = 0usize;
                for i in 0..cdef.members.len() {
                    let val = if cdef.btypes[i] == 0 {
                        cur.skip_primitive(cdef.add_info[i])?
                    } else {
                        cur.read_member_ref_or_inline(strings)?
                    };
                    match cdef.members[i].as_str() {
                        "_items" => {
                            if let FieldVal::Ref(id) = val {
                                items_id = Some(id);
                            }
                        }
                        "_size" => {
                            if let FieldVal::PrimI32(n) = val {
                                size = n.max(0) as usize;
                            }
                        }
                        _ => {}
                    }
                }
                array_lists.insert(obj_id, (items_id, size));
            }
            "CSC.DSCRun3Data.ExperimentList" => {
                for i in 0..cdef.members.len() {
                    let val = if cdef.btypes[i] == 0 {
                        cur.skip_primitive(cdef.add_info[i])?
                    } else {
                        cur.read_member_ref_or_inline(strings)?
                    };
                    if cdef.members[i] == "StepArray" {
                        if let FieldVal::Ref(id) = val {
                            *exp_step_array_ref = Some(id);
                        }
                    }
                }
            }
            _ => {
                for i in 0..cdef.members.len() {
                    if cdef.btypes[i] == 0 {
                        cur.skip_primitive(cdef.add_info[i])?;
                    } else {
                        cur.read_member_ref_or_inline(strings)?;
                    }
                }
            }
        }
        Ok(())
    };

    while cur.remaining() > 0 {
        let rt = cur.read_u8()?;
        match rt {
            0 => {
                // SerializedStreamHeader
                let _root_id = cur.read_i32()?;
                let _header_id = cur.read_i32()?;
                let _major = cur.read_i32()?;
                let _minor = cur.read_i32()?;
            }
            1 => {
                // ClassWithId
                let obj_id = cur.read_i32()?;
                let meta_id = cur.read_i32()?;
                let cdef = class_defs
                    .get(&meta_id)
                    .ok_or_else(|| format!("Unknown ClassWithId metadata id: {meta_id}"))?
                    .clone();
                read_class_instance(
                    &mut cur,
                    obj_id,
                    &cdef,
                    &mut strings,
                    &mut data_points,
                    &mut steps_map,
                    &mut step_order,
                    &mut array_lists,
                    &mut exp_step_array_ref,
                )?;
            }
            4 | 5 => {
                // SystemClassWithMembersAndTypes (4) / ClassWithMembersAndTypes (5)
                let (obj_id, name, members) = cur.read_class_info()?;
                let (btypes, add_info) = cur.read_type_info(members.len())?;
                if rt == 5 {
                    let _lib_id = cur.read_i32()?;
                }
                let cdef = ClassDef {
                    name,
                    members,
                    btypes,
                    add_info,
                };
                class_defs.insert(obj_id, cdef.clone());
                read_class_instance(
                    &mut cur,
                    obj_id,
                    &cdef,
                    &mut strings,
                    &mut data_points,
                    &mut steps_map,
                    &mut step_order,
                    &mut array_lists,
                    &mut exp_step_array_ref,
                )?;
            }
            6 => {
                // BinaryObjectString
                let obj_id = cur.read_i32()?;
                let s = cur.read_lp_string()?;
                strings.insert(obj_id, s);
            }
            7 | 16 => {
                // BinaryArray (7) / ArraySingleObject (16)
                let obj_id = cur.read_i32()?;
                let total: usize = if rt == 7 {
                    let arr_type = cur.read_u8()?;
                    let rank = cur.read_i32()?.max(0) as usize;
                    let mut prod: usize = 1;
                    for _ in 0..rank {
                        let len = cur.read_i32()?.max(0) as usize;
                        prod = prod.saturating_mul(len);
                    }
                    if matches!(arr_type, 3 | 4 | 5) {
                        for _ in 0..rank {
                            let _lower = cur.read_i32()?;
                        }
                    }
                    let elem_bt = cur.read_u8()?;
                    match elem_bt {
                        0 | 7 => {
                            let _ = cur.read_u8()?;
                        }
                        3 => {
                            let _ = cur.read_lp_string()?;
                        }
                        4 => {
                            let _ = cur.read_lp_string()?;
                            let _ = cur.read_i32()?;
                        }
                        _ => {}
                    }
                    prod
                } else {
                    cur.read_i32()?.max(0) as usize
                };

                let mut items: Vec<Option<i32>> = Vec::with_capacity(total.min(1_000_000));
                let mut count = 0usize;
                while count < total {
                    let srt = cur.read_u8()?;
                    match srt {
                        9 => {
                            let ref_id = cur.read_i32()?;
                            items.push(Some(ref_id));
                            count += 1;
                        }
                        6 => {
                            let soid = cur.read_i32()?;
                            let s = cur.read_lp_string()?;
                            strings.insert(soid, s);
                            items.push(Some(soid));
                            count += 1;
                        }
                        10 => {
                            items.push(None);
                            count += 1;
                        }
                        13 => {
                            let n = cur.read_u8()? as usize;
                            items.resize(items.len() + n, None);
                            count += n;
                        }
                        14 => {
                            let n = cur.read_i32()?.max(0) as usize;
                            items.resize(items.len() + n, None);
                            count += n;
                        }
                        other => {
                            return Err(format!("Unexpected array item record type: {other}"));
                        }
                    }
                }
                arrays.insert(obj_id, items);
            }
            12 => {
                // BinaryLibrary
                let _lib_id = cur.read_i32()?;
                let _lib_name = cur.read_lp_string()?;
            }
            11 => {
                // MessageEnd
                break;
            }
            other => {
                return Err(format!(
                    "Unsupported MS-NRBF record type {other} at offset {}",
                    cur.pos.saturating_sub(1)
                ));
            }
        }
    }

    // Reconstruct ordered step IDs from ExperimentList.StepArray if available
    let ordered_step_ids: Vec<i32> = if let Some(al_id) = exp_step_array_ref {
        if let Some((Some(items_id), size)) = array_lists.get(&al_id) {
            if let Some(items) = arrays.get(items_id) {
                items
                    .iter()
                    .take(*size)
                    .filter_map(|&opt| opt)
                    .filter(|id| steps_map.contains_key(id))
                    .collect()
            } else {
                step_order
            }
        } else {
            step_order
        }
    } else {
        step_order
    };

    let base_name = path_ref
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dsc_file")
        .to_string();
    let path_str = path_ref.to_string_lossy().into_owned();

    // Inherit first non-empty cellVolume / concentration / molWeight across steps in file
    let mut inherited_vol: Option<f64> = None;
    let mut inherited_conc: Option<f64> = None;
    let mut inherited_mw: Option<f64> = None;
    for &sid in &ordered_step_ids {
        if let Some(meta) = steps_map.get(&sid) {
            if inherited_vol.is_none() {
                inherited_vol = parse_opt_f64(&resolve_string(&meta.cell_volume_ref, &strings));
            }
            if inherited_conc.is_none() {
                inherited_conc = parse_opt_f64(&resolve_string(&meta.conc_ref, &strings));
            }
            if inherited_mw.is_none() {
                inherited_mw = parse_opt_f64(&resolve_string(&meta.mw_ref, &strings));
            }
        }
    }

    let mut scans = Vec::new();
    for (idx, sid) in ordered_step_ids.into_iter().enumerate() {
        let Some(meta) = steps_map.get(&sid) else {
            continue;
        };
        if !meta.is_scan {
            continue;
        }
        let Some(arr_id) = meta.dp_array_id else {
            continue;
        };
        let Some(dp_refs) = arrays.get(&arr_id) else {
            continue;
        };

        let mut t_raw = Vec::with_capacity(dp_refs.len());
        let mut h_raw = Vec::with_capacity(dp_refs.len());
        let mut p_raw = Vec::with_capacity(dp_refs.len());
        let mut tm_raw = Vec::with_capacity(dp_refs.len());
        for &opt_ref in dp_refs {
            if let Some(dp_id) = opt_ref {
                if let Some(&(time, heat, pressure, temp)) = data_points.get(&dp_id) {
                    t_raw.push(temp);
                    h_raw.push(heat);
                    p_raw.push(pressure);
                    tm_raw.push(time);
                }
            }
        }
        if t_raw.len() < 2 {
            continue;
        }

        let (temp_c, signal, pressure_atm, time_s) =
            sanitize_and_sort_asc(&t_raw, &h_raw, &p_raw, &tm_raw);

        let dir_tag = if meta.is_heating { "Heat" } else { "Cool" };
        let vol = parse_opt_f64(&resolve_string(&meta.cell_volume_ref, &strings)).or(inherited_vol);
        let conc = parse_opt_f64(&resolve_string(&meta.conc_ref, &strings)).or(inherited_conc);
        let mw = parse_opt_f64(&resolve_string(&meta.mw_ref, &strings)).or(inherited_mw);
        let comment = resolve_string(&meta.comments_ref, &strings);

        scans.push(RawScan {
            label: format!("{} · S{} ({})", base_name, idx + 1, dir_tag),
            source_path: path_str.clone(),
            step_index: idx,
            is_heating: meta.is_heating,
            rate_c_min: meta.rate,
            lower_temp: meta.lower_temp,
            upper_temp: meta.upper_temp,
            cell_volume_ul: vol,
            conc_mg_ml: conc,
            mol_weight_kda: mw,
            comment,
            temp_c,
            signal,
            pressure_atm,
            time_s,
            // Verified end-to-end against lysozyme DSC enthalpy:
            // ΔH_cal ≈ 586 kJ/mol, ΔH_vH ≈ 590 kJ/mol (CU ≈ 1.0) -> raw _Heat is in µW
            default_unit: SignalUnit::MicroWatt,
        });
    }

    if scans.is_empty() {
        return Err(format!(
            "No scan steps with data points found in '{}'.",
            path_ref.display()
        ));
    }

    Ok(scans)
}
