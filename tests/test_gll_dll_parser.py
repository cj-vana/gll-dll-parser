"""Self-contained synthetic test suite for gll-dll-parser.

Builds synthetic binary EGLL v6 containers and PE32/ECMA-335 .NET DLL buffers
entirely in memory (zero proprietary binaries required) to verify:
  1. AFMG BitCompression LSB-first 4-bit-depth group-of-8 delta round-trip
  2. SourceDefinition sver>=1 16-byte padding + sqrt(8) V & flight-delay calibration
  3. PeakSym boost/cut reciprocal symmetry (< 1e-14) and all IIR filter families
  4. High-latency (7 ms) FIR 2-bin local-unwrap & time-domain DTFT evaluation
  5. LogSpectrumFilter v0/v1 and GenericFilterBank controls
  6. 3D balloon symmetry mapping, bilinear interpolation, and Euler orientations
  7. 2-source Cardioid subwoofer rear cancellation (>= 15 dB at 180 deg) + 5 sanity gates
  8. Static PE32 + ECMA-335 .NET CLR metadata / ImplMap P/Invoke inspection
  9. CLI subcommands: inspect, extract, box, dll
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest

from gll_dll_parser import (
    AFMG_HIGHRES_241_HZ,
    FIRData,
    FilterBank,
    FilterStage,
    IIRParams,
    LogSpectrumDef,
    ResolutionDescriptor,
    TransferFunction,
    calculate_egll_checksum,
    check_physical_sanity,
    decompress_bit_array,
    evaluate_filter_bank,
    evaluate_fir_data,
    evaluate_iir_function,
    evaluate_log_spectrum,
    inspect_pe_bytes,
    local_vec_to_par_mer,
    parse_gll_bytes,
    reconstruct_raw_gll_box,
    sample_balloon_bilinear,
    source_local_orientation_matrix,
    summarize_dll_report,
    verify_egll_checksum,
)
from gll_dll_parser.cli import main as cli_main, parse_angles_arg


# ---------------------------------------------------------------------------
# Synthetic binary builders (AFMG BitCompression, EGLL v6, PE32 + ECMA-335)
# ---------------------------------------------------------------------------

def _pack_block(payload: bytes, vcheck: int = 0, sver: int = 0) -> bytes:
    inner = struct.pack("<hh", vcheck, sver) + payload
    return struct.pack("<i", len(inner) + 4) + inner


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<H", len(raw)) + raw


def _compress_bit_array(
    samples: np.ndarray,
    differentiated: bool = True,
    fixed_step_size: int = 8,
) -> bytes:
    """Reference encoder for AFMG BitCompression (padded to 16-bit word boundary)."""
    arr = np.asarray(samples, dtype=np.int16)
    if arr.size == 0:
        return b""
    if differentiated:
        deltas = np.empty_like(arr)
        deltas[0] = arr[0]
        if arr.size > 1:
            # Exact 16-bit wraparound difference matching np.cumsum(..., dtype=np.int16)
            deltas[1:] = (arr[1:].astype(np.int32) - arr[:-1].astype(np.int32)).astype(np.int16)
    else:
        deltas = arr.copy()

    bits = 0
    bit_pos = 0
    n = int(deltas.size)
    idx = 0
    while idx < n:
        group = [int(v) for v in deltas[idx : min(idx + fixed_step_size, n)]]
        # Find minimal bit_depth in 1..16 where every v fits in [-2^(d-1), 2^(d-1)-1]
        bit_depth = 1
        for d in range(1, 17):
            lo = -(1 << (d - 1))
            hi = (1 << (d - 1)) - 1
            if all(lo <= v <= hi for v in group):
                bit_depth = d
                break
        bits |= (bit_depth - 1) << bit_pos
        bit_pos += 4
        mask = (1 << bit_depth) - 1
        for v in group:
            bits |= (v & mask) << bit_pos
            bit_pos += bit_depth
        idx += len(group)

    n_bytes = (bit_pos + 7) // 8
    if n_bytes % 2 == 1:
        n_bytes += 1
    return bits.to_bytes(n_bytes, "little")


def _pack_record_compressed(arr_i16: np.ndarray) -> bytes:
    comp = _compress_bit_array(arr_i16, differentiated=True, fixed_step_size=8)
    assert len(comp) % 2 == 0
    payload = struct.pack("<iii", 1, int(arr_i16.size), len(comp) // 2) + comp
    return _pack_block(payload, vcheck=0, sver=0)


def _pack_tf_lsps(
    bpo: int,
    lowest_hz: float,
    level_db: np.ndarray,
    phase_rad: np.ndarray,
    delay_s: float = 0.0,
) -> bytes:
    lvl_i16 = np.round(np.asarray(level_db, dtype=np.float64) * 100.0).astype(np.int16)
    phs_i16 = np.round(np.asarray(phase_rad, dtype=np.float64) * 1000.0).astype(np.int16)
    defn = struct.pack("<idi", bpo, float(lowest_hz), int(lvl_i16.size))
    cseq = _pack_block(_pack_record_compressed(lvl_i16) + _pack_record_compressed(phs_i16))
    return _pack_block(defn + cseq + struct.pack("<d", float(delay_s)), vcheck=0, sver=0)


def _pack_balloon_axial(
    bpo: int,
    lowest_hz: float,
    levels_by_par: list[np.ndarray],
    phases_by_par: list[np.ndarray],
    par_step_deg: float = 90.0,
    front_half_only: bool = False,
) -> bytes:
    res_desc = _pack_block(
        struct.pack("<iidd", 0, 1 if front_half_only else 0, 360.0, float(par_step_deg)),
        vcheck=0,
        sver=0,
    )
    resps = b"".join(
        _pack_tf_lsps(bpo, lowest_hz, lv, ph, delay_s=0.0)
        for lv, ph in zip(levels_by_par, phases_by_par)
    )
    payload = struct.pack("<i", 0) + res_desc + struct.pack("<i", len(levels_by_par)) + resps
    return _pack_block(payload, vcheck=1, sver=0)


def _pack_source_def_item(
    key: str,
    label: str,
    bpo: int,
    lowest_hz: float,
    on_axis_db: np.ndarray,
    on_axis_rad: np.ndarray,
    *,
    on_axis_delay_s: float = 0.0,
    balloon_levels_by_par: list[np.ndarray] | None = None,
    balloon_phases_by_par: list[np.ndarray] | None = None,
    rated_impedance_ohm: float = 8.0,
    measured_voltage_v: float = math.sqrt(8.0),
    measured_distance_m: float = 1.0,
    measured_gain_db: float = 0.0,
    compensate_level: bool = False,
    compensate_delay: bool = False,
    temperature_c: float = 20.0,
    humidity_pct: float = 50.0,
    pressure_kpa: float = 101.325,
) -> bytes:
    n = on_axis_db.size
    if balloon_levels_by_par is None:
        balloon_levels_by_par = [np.zeros(n), np.zeros(n), np.zeros(n)]
    if balloon_phases_by_par is None:
        balloon_phases_by_par = [np.zeros(n), np.zeros(n), np.zeros(n)]
    balloon_blk = _pack_balloon_axial(bpo, lowest_hz, balloon_levels_by_par, balloon_phases_by_par, par_step_deg=90.0)
    oa_tf = _pack_tf_lsps(bpo, lowest_hz, on_axis_db, on_axis_rad, delay_s=on_axis_delay_s)

    empty_blk = _pack_block(b"", vcheck=0, sver=0)
    env_flags = (1 if compensate_level else 0) | (2 if compensate_delay else 0)

    inner_payload = (
        _pack_string(label)
        + _pack_string("Synthetic Acoustics")
        + _pack_string("Synthetic test source")
        + struct.pack("<ddi", 20.0, 20000.0, 0)  # HighRes
        + balloon_blk
        + struct.pack("<id", 0, 94.0)  # oa_flags=0, ref_level=94 dB
        + oa_tf
        + struct.pack("<id", 0, rated_impedance_ohm)  # imp_flags=0, rated_impedance
        + empty_blk  # Impedance TF
        + empty_blk  # BroadbandMaxVolts
        + struct.pack("<dd", 123.456, 789.012)  # sver >= 1 mandatory 16-byte padding!
        + struct.pack("<ddd", measured_voltage_v, measured_distance_m, measured_gain_db)
        + struct.pack("<iddd", env_flags, temperature_c, humidity_pct, pressure_kpa)
    )
    inner_blk = _pack_block(inner_payload, vcheck=5, sver=3)
    return _pack_block(_pack_string(key) + inner_blk, vcheck=0, sver=0)


def _pack_filter_base(
    key: str,
    label: str,
    *,
    bypass: bool = False,
    invert_polarity: bool = False,
    gain_db: float = 0.0,
    delay_s: float = 0.0,
) -> bytes:
    payload = (
        struct.pack("<iiidd", 0, int(bypass), int(invert_polarity), float(gain_db), float(delay_s))
        + _pack_string(label)
        + _pack_string(key)
    )
    return _pack_block(payload, vcheck=0, sver=0)


def _pack_iir_stage(
    key: str,
    label: str,
    ftype: int,
    fshape: int,
    order: int,
    fc_hz: float,
    align: int = 1,
    q_factor: float = 0.7071067811865476,
    pgain_db: float = 0.0,
    *,
    bypass: bool = False,
    invert_polarity: bool = False,
    gain_db: float = 0.0,
    delay_s: float = 0.0,
) -> bytes:
    base = _pack_filter_base(key, label, bypass=bypass, invert_polarity=invert_polarity, gain_db=gain_db, delay_s=delay_s)
    fn_blk = _pack_block(
        struct.pack("<iiididdd", ftype, fshape, order, fc_hz, align, 0.0, q_factor, pgain_db),
        vcheck=0,
        sver=0,
    )
    return struct.pack("<i", 1) + _pack_block(base + fn_blk, vcheck=0, sver=0)


def _pack_filter_group(
    group_key: str,
    group_label: str,
    *,
    stages_bytes: list[bytes],
    bank_gain_db: float = 0.0,
    bank_delay_s: float = 0.0,
    bank_invert: bool = False,
    bank_bypass: bool = False,
    bank_mute: bool = False,
) -> bytes:
    stages_buf = _pack_block(struct.pack("<i", len(stages_bytes)) + b"".join(stages_bytes), vcheck=0, sver=0)
    bank_payload = (
        struct.pack("<iiidd", 0, int(bank_bypass), int(bank_invert), float(bank_gain_db), float(bank_delay_s))
        + stages_buf
        + struct.pack("<i", int(bank_mute))
    )
    bank_blk = _pack_block(bank_payload, vcheck=0, sver=1)
    fdef_blk = _pack_block(_pack_string("Default") + _pack_string("default") + bank_blk, vcheck=0, sver=0)
    fdefs_buf = _pack_block(struct.pack("<i", 1) + fdef_blk, vcheck=0, sver=0)
    grp_payload = _pack_string(group_label) + _pack_string(group_key) + fdefs_buf + struct.pack("<h", 0)
    return _pack_block(grp_payload, vcheck=0, sver=1)


def _build_synthetic_pe_dotnet_dll() -> bytes:
    """Build a minimal valid PE32 + ECMA-335 .NET CLI DLL buffer completely in memory."""
    text_rva = 0x1000
    text_raw_ptr = 0x200

    # Assemble #Strings heap (index 0 must be NUL)
    str_heap = bytearray(b"\x00")

    def add_str(s: str) -> int:
        off = len(str_heap)
        str_heap.extend(s.encode("utf-8") + b"\x00")
        return off

    s_module = add_str("<Module>")
    s_ns = add_str("SyntheticAudio")
    s_type = add_str("DspFilter")
    s_m1 = add_str("EvaluateBank")
    s_m2 = add_str("NativeFftKernel")
    s_modref = add_str("native_dsp.dll")
    s_imp_entry = add_str("dsp_fft_forward")
    s_asm_name = add_str("SyntheticAudioPlugin")
    s_asmref_name = add_str("mscorlib")
    s_res_name = add_str("SyntheticAudio.presets.bin")
    while len(str_heap) % 4 != 0:
        str_heap.append(0)

    # Assemble #~ metadata table stream (heap_sizes=0 => all heap/table indices are 2 bytes)
    # Tables: TypeDef(0x02), MethodDef(0x06), ModuleRef(0x1A), ImplMap(0x1C),
    #         Assembly(0x20), AssemblyRef(0x23), ManifestResource(0x28)
    valid_mask = (
        (1 << 0x02)
        | (1 << 0x06)
        | (1 << 0x1A)
        | (1 << 0x1C)
        | (1 << 0x20)
        | (1 << 0x23)
        | (1 << 0x28)
    )
    row_counts = struct.pack("<7I", 2, 2, 1, 1, 1, 1, 1)

    # TypeDef rows: Flags(4), TypeName(2), TypeNamespace(2), Extends(2), FieldList(2), MethodList(2)
    typedef_rows = (
        struct.pack("<IHHHHH", 0, s_module, 0, 0, 1, 1)
        + struct.pack("<IHHHHH", 0x00100001, s_type, s_ns, 0, 1, 1)
    )
    # MethodDef rows: RVA(4), ImplFlags(2), Flags(2), Name(2), Signature(2), ParamList(2)
    methoddef_rows = (
        struct.pack("<IHHHHH", 0, 0, 0x0006, s_m1, 0, 1)
        + struct.pack("<IHHHHH", 0, 0, 0x2016, s_m2, 0, 1)
    )
    # ModuleRef row: Name(2)
    modref_rows = struct.pack("<H", s_modref)
    # ImplMap row: MappingFlags(2), MemberForwarded(2: MethodDef tag=1, row=2 => (2<<1)|1=5), ImportName(2), ImportScope(2)
    implmap_rows = struct.pack("<HHHH", 0x0001, (2 << 1) | 1, s_imp_entry, 1)
    # Assembly row: HashAlg(4), Maj(2), Min(2), Bld(2), Rev(2), Flags(4), PubKey(2), Name(2), Culture(2)
    assembly_rows = struct.pack("<IHHHHIHHH", 0x8004, 2, 4, 1, 0, 0, 0, s_asm_name, 0)
    # AssemblyRef row: Maj(2), Min(2), Bld(2), Rev(2), Flags(4), PubKey(2), Name(2), Culture(2), HashVal(2)
    asmref_rows = struct.pack("<HHHHIHHHH", 4, 0, 0, 0, 0, 0, s_asmref_name, 0, 0)
    # ManifestResource row: Offset(4), Flags(4), Name(2), Implementation(2)
    res_rows = struct.pack("<IIHH", 0, 1, s_res_name, 0)

    tilde_stream = bytearray(
        struct.pack("<IBBBBQQ", 0, 2, 0, 0, 1, valid_mask, 0)
        + row_counts
        + typedef_rows
        + methoddef_rows
        + modref_rows
        + implmap_rows
        + assembly_rows
        + asmref_rows
        + res_rows
    )
    while len(tilde_stream) % 4 != 0:
        tilde_stream.append(0)

    # Assemble BSJB metadata root
    ver_str = b"v4.0.30319\x00\x00"  # 12 bytes (4-byte aligned)
    meta_hdr_prefix = struct.pack("<IHHII", 0x424A5342, 1, 1, 0, len(ver_str)) + ver_str + struct.pack("<HH", 0, 2)
    # Stream headers: "#~\0\0" (8+4=12 bytes) and "#Strings\0\0\0\0" (8+12=20 bytes)
    stream_hdrs_size = 12 + 20
    tilde_off = len(meta_hdr_prefix) + stream_hdrs_size
    strings_off = tilde_off + len(tilde_stream)
    meta_root = (
        meta_hdr_prefix
        + struct.pack("<II", tilde_off, len(tilde_stream))
        + b"#~\x00\x00"
        + struct.pack("<II", strings_off, len(str_heap))
        + b"#Strings\x00\x00\x00\x00"
        + bytes(tilde_stream)
        + bytes(str_heap)
    )

    # Build .text section layout: Exports + Imports + CLR header + Metadata root
    sec = bytearray()

    def cur_rva() -> int:
        return text_rva + len(sec)

    # 1. Exports (2 native exported functions)
    export_rva = cur_rva()
    export_dir_off = len(sec)
    sec.extend(b"\x00" * 40)
    fn_rvas_rva = cur_rva()
    sec.extend(struct.pack("<II", text_rva + 0x400, text_rva + 0x420))
    name_ptrs_off = len(sec)
    name_ptrs_rva = cur_rva()
    sec.extend(b"\x00" * 8)
    ords_rva = cur_rva()
    sec.extend(struct.pack("<HH", 0, 1))
    exp1_rva = cur_rva()
    sec.extend(b"CI_GetCompFR\x00")
    exp2_rva = cur_rva()
    sec.extend(b"CI_GetCompSPL1m\x00")
    struct.pack_into("<II", sec, name_ptrs_off, exp1_rva, exp2_rva)
    struct.pack_into(
        "<IIHHIIIIIII",
        sec,
        export_dir_off,
        0,
        0,
        0,
        0,
        0,
        1,
        2,
        2,
        fn_rvas_rva,
        name_ptrs_rva,
        ords_rva,
    )
    export_size = len(sec) - export_dir_off

    while len(sec) % 4 != 0:
        sec.append(0)

    # 2. Imports (KERNEL32.dll!LoadLibraryA)
    import_rva = cur_rva()
    import_dir_off = len(sec)
    sec.extend(b"\x00" * 40)  # 1 descriptor + 1 null terminator
    dll_name_rva = cur_rva()
    sec.extend(b"KERNEL32.dll\x00")
    while len(sec) % 2 != 0:
        sec.append(0)
    hint_name_rva = cur_rva()
    sec.extend(struct.pack("<H", 0) + b"LoadLibraryA\x00")
    while len(sec) % 4 != 0:
        sec.append(0)
    thunk_rva = cur_rva()
    sec.extend(struct.pack("<II", hint_name_rva, 0))
    struct.pack_into("<IIIII", sec, import_dir_off, thunk_rva, 0, 0, dll_name_rva, thunk_rva)
    import_size = len(sec) - import_dir_off

    while len(sec) % 4 != 0:
        sec.append(0)

    # 3. CLR Runtime Header (72 bytes) + BSJB Metadata Root
    clr_rva = cur_rva()
    clr_hdr_off = len(sec)
    sec.extend(b"\x00" * 72)
    meta_rva = cur_rva()
    sec.extend(meta_root)
    struct.pack_into("<IHHIII", sec, clr_hdr_off, 72, 2, 5, meta_rva, len(meta_root), 0x00000001)

    # Assemble full PE32 image
    pe_off = 0x80
    dos = bytearray(pe_off)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, pe_off)

    opt_size = 224
    coff = b"PE\x00\x00" + struct.pack("<HHIIIHH", 0x014C, 1, 1700000000, 0, 0, opt_size, 0x2102)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x010B)   # PE32 magic
    struct.pack_into("<I", opt, 92, 16)      # NumberOfRvaAndSizes
    struct.pack_into("<II", opt, 96 + 0 * 8, export_rva, export_size)
    struct.pack_into("<II", opt, 96 + 1 * 8, import_rva, import_size)
    struct.pack_into("<II", opt, 96 + 14 * 8, clr_rva, 72)

    sec_hdr = (
        b".text\x00\x00\x00"
        + struct.pack("<IIII", len(sec), text_rva, len(sec), text_raw_ptr)
        + b"\x00" * 16
    )

    headers = bytes(dos) + coff + bytes(opt) + sec_hdr
    assert len(headers) <= text_raw_ptr
    return headers + b"\x00" * (text_raw_ptr - len(headers)) + bytes(sec)


def _build_synthetic_cardioid_gll(embedded_dll: bytes | None = None) -> bytes:
    """Build a complete in-memory EGLL v6 cardioid subwoofer + calibration + embedded DLL file."""
    bpo = 12
    lowest_hz = 20.0
    n_bands = 108  # 20 Hz .. 9.6 kHz
    freqs = lowest_hz * (2.0 ** (np.arange(n_bands, dtype=np.float64) / bpo))

    # Realistic subwoofer magnitude profile (~100 dB passband 40-100 Hz, smooth rolloff above)
    sub_db = 100.0 - 18.0 * np.log10(1.0 + (freqs / 140.0) ** 4) - 12.0 * np.log10(1.0 + (32.0 / freqs) ** 4)
    sub_db = np.clip(sub_db, -190.0, 120.0)
    sub_rad = np.zeros(n_bands, dtype=np.float64)

    # Second source specifically testing sver>=1 16-byte padding + sqrt(8) V & flight-delay compensation
    raw_cal_db = sub_db.copy()
    raw_cal_db[0] = -200.0  # sentinel floor must remain -200.00 dB after calibration!

    # Cardioid front/rear geometry: d = 0.60 m along Y axis (front at y=-0.30, rear at y=+0.30)
    c0 = 343.0
    d_sep = 0.60
    tau_cardioid = d_sep / c0  # ~1.74927 ms

    src_front_def = _pack_source_def_item(
        "src_front",
        "Front 18in Driver",
        bpo,
        lowest_hz,
        sub_db,
        sub_rad,
        rated_impedance_ohm=4.0,
    )
    src_rear_def = _pack_source_def_item(
        "src_rear",
        "Rear 18in Cardioid Driver",
        bpo,
        lowest_hz,
        raw_cal_db,
        sub_rad,
        on_axis_delay_s=0.015,
        rated_impedance_ohm=4.0,           # 4 ohm nominal, yet AFMG normalizes to sqrt(8) V!
        measured_voltage_v=2.0 * math.sqrt(8.0),  # +6.02 dB hotter drive -> -6.02 dB compensation
        measured_distance_m=4.0,           # 4 m measurement -> +12.04 dB compensation
        measured_gain_db=-6.0206,          # cancels net shift back to ~0.00 dB so cardioid matches!
        compensate_level=True,
        compensate_delay=True,
        temperature_c=20.0,                # c_air = 343.5 m/s => flight delay = 4.0/343.5 = 0.01164483 s
    )
    src_defs_buf = _pack_block(struct.pack("<i", 2) + src_front_def + src_rear_def, vcheck=0, sver=0)

    # Adjust front source delay to equal rear's calibrated residual delay so cardioid delay is exact!
    rear_residual_delay = 0.015 - (4.0 / (331.5 + 0.6 * 20.0))

    # FilterGroups: Front gets 100 Hz LR4 lowpass + rear_residual_delay; Rear gets same LP + invert + tau_cardioid
    lp_stage = _pack_iir_stage("lp1", "LP 120Hz", ftype=0, fshape=1, order=4, fc_hz=120.0, align=2)
    fg_front = _pack_filter_group("fg_front", "Front Filter", stages_bytes=[lp_stage], bank_delay_s=rear_residual_delay)
    fg_rear = _pack_filter_group(
        "fg_rear",
        "Rear Cardioid Filter",
        stages_bytes=[lp_stage],
        bank_delay_s=tau_cardioid,
        bank_invert=True,
    )
    fgroups_buf = _pack_block(struct.pack("<i", 2) + fg_front + fg_rear, vcheck=0, sver=0)

    # BoxType with 2 placed sources + 1 BoxInputConfig
    bs_front = _pack_block(
        _pack_string("src_front")
        + struct.pack("<3d3d", 0.0, -d_sep / 2.0, 0.0, 0.0, 0.0, 0.0)
        + _pack_string("Front")
        + _pack_string("bs_front")
    )
    bs_rear = _pack_block(
        _pack_string("src_rear")
        + struct.pack("<3d3d", 0.0, +d_sep / 2.0, 0.0, 0.0, 0.0, 0.0)
        + _pack_string("Rear")
        + _pack_string("bs_rear")
    )
    box_srcs = _pack_block(struct.pack("<i", 2) + bs_front + bs_rear)

    inp_links = (
        _pack_string("bs_front") + _pack_string("fg_front")
        + _pack_string("bs_rear") + _pack_string("fg_rear")
    )
    inp_item = _pack_block(_pack_string("In1") + struct.pack("<i", 2) + inp_links + struct.pack("<d", 4.0), sver=1)
    inp_buf = _pack_block(struct.pack("<i", 1) + inp_item)
    cfg_item = _pack_block(_pack_string("Cardioid Mode") + _pack_string("cardioid") + inp_buf)
    cfgs_buf = _pack_block(struct.pack("<i", 1) + cfg_item)

    # Minimal symmetric CaseGeometry (1 vertex at x=0.4, y=0.35, z=0.55)
    vtx_item = _pack_block(struct.pack("<i3d", 0, 0.4, 0.35, 0.55))
    vtx_buf = _pack_block(struct.pack("<i", 1) + vtx_item)
    geom_blk = _pack_block(struct.pack("<id", 1, 0.0) + vtx_buf)

    box_item = _pack_block(
        _pack_string("Cardioid 18 Sub")
        + _pack_string("cardioid_18")
        + box_srcs
        + cfgs_buf
        + geom_blk
        + struct.pack("<3d3d3dddd", 0.0, 0.0, -0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 48.5, 0.0, 360.0),
        vcheck=0,
        sver=1,
    )
    box_types_buf = _pack_block(struct.pack("<i", 1) + box_item)

    # Embedded DataFiles (1 small text readme) & IncludeFiles (optional synthetic PE/.NET DLL)
    note_bytes = b"Synthetic GLL embedded metadata note\n"
    df_entry_inner = struct.pack("<i", 0) + _pack_string("notes.txt") + struct.pack("<i", len(note_bytes)) + note_bytes
    df_entry = struct.pack("<i", len(df_entry_inner) + 4) + df_entry_inner
    data_files_unwrapped = struct.pack("<i", 1) + df_entry

    inc_items: list[bytes] = []
    if embedded_dll is not None:
        inc_items.append(
            _pack_block(
                _pack_string("Plugin DLL")
                + _pack_string("plugin_dll")
                + _pack_string("SyntheticAudioPlugin.dll")
                + struct.pack("<i", len(embedded_dll))
                + embedded_dll
            )
        )
    include_files_buf = _pack_block(struct.pack("<i", len(inc_items)) + b"".join(inc_items))
    author_files_buf = _pack_block(struct.pack("<i", 0))

    empty_blk = _pack_block(b"")
    db_payload = (
        struct.pack("<ii", 0, 0)
        + data_files_unwrapped
        + box_types_buf
        + empty_blk  # Frames
        + empty_blk  # Connectors
        + empty_blk  # Limits
        + src_defs_buf
        + empty_blk  # Warnings
        + fgroups_buf
        + empty_blk  # ClusterSetups
        + empty_blk  # Presets (db_sv >= 1)
        + include_files_buf  # IncludeFiles (db_sv >= 2)
        + author_files_buf   # AuthorFiles (db_sv >= 2)
    )
    db_blk = _pack_block(db_payload, vcheck=0, sver=2)

    gs_payload = (
        _pack_string("Synthetic Cardioid System")
        + struct.pack("<d", 1.25)
        + _pack_string("synth_cardioid")
        + struct.pack("<i", 2)  # Loudspeaker
        + _pack_string("Synthetic Acoustics")
        + _pack_string("In-memory test fixture")
        + _pack_string("MIT")
        + _pack_string("")
        + _pack_string("https://example.invalid")
        + _pack_string("")
        + struct.pack("<i", 0)
        + db_blk
    )
    gs_blk = _pack_block(gs_payload, vcheck=0, sver=0)

    checksum = calculate_egll_checksum(gs_blk, 0, len(gs_blk))
    hash_id = hashlib.md5(gs_blk).digest()
    header = (
        b"EGLL"
        + struct.pack("<i", 0)
        + _pack_string("EASE_GLL")
        + struct.pack("<hh", 6, 0)
        + checksum
        + struct.pack("<i", len(hash_id))
        + hash_id
    )
    return header + gs_blk


# ---------------------------------------------------------------------------
# 1. BitCompression Round-Trip Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_samples", [0, 1, 7, 8, 9, 31, 64, 241])
def test_bit_compression_round_trip(n_samples: int) -> None:
    rng = np.random.default_rng(12345 + n_samples)
    # Mix smooth acoustic curves, constant plateaus (bit_depth=1), and large signed jumps
    if n_samples == 0:
        original = np.zeros(0, dtype=np.int16)
    else:
        t = np.linspace(0.0, 4.0 * math.pi, n_samples)
        original = np.round(9500.0 * np.sin(t) + rng.integers(-400, 400, size=n_samples)).astype(np.int16)
        if n_samples >= 16:
            original[8:16] = original[7]  # constant run
        if n_samples >= 24:
            original[16] = np.int16(-20000)
            original[17] = np.int16(20000)  # wraps int16 delta -> tests 16-bit two's complement!

    encoded = _compress_bit_array(original, differentiated=True, fixed_step_size=8)
    decoded = decompress_bit_array(encoded, n_samples, differentiated=True, fixed_step_size=8)
    assert decoded.dtype == np.int16
    assert np.array_equal(decoded, original)


# ---------------------------------------------------------------------------
# 2. EGLL v6 Parsing, Checksum, & SourceDefinition sqrt(8) V + Delay Tests
# ---------------------------------------------------------------------------

def test_synthetic_egll_v6_parse_and_source_calibration() -> None:
    dll_bytes = _build_synthetic_pe_dotnet_dll()
    gll_bytes = _build_synthetic_cardioid_gll(embedded_dll=dll_bytes)

    gll = parse_gll_bytes(gll_bytes, filepath="synthetic.gll", verify_checksum=True)
    assert gll.format_version == 6
    assert gll.checksum_valid is True
    assert gll.company == "Synthetic Acoustics"
    assert gll.label == "Synthetic Cardioid System"
    assert len(gll.box_types) == 1
    assert len(gll.source_defs) == 2
    assert len(gll.filter_groups) == 2
    assert len(gll.embedded_files) == 2
    assert len(gll.embedded_dlls) == 1

    # Verify checksum helper detects corruption
    corrupted = bytearray(gll_bytes)
    corrupted[-1] ^= 0xFF
    gll_bad = parse_gll_bytes(bytes(corrupted), verify_checksum=True)
    assert gll_bad.checksum_valid is False

    # Verify SourceDefinition sver>=1 16-byte padding + sqrt(8) V & flight-delay calibration
    sd_rear = gll.source_defs["src_rear"]
    assert sd_rear.rated_impedance_ohm == pytest.approx(4.0)
    assert sd_rear.compensate_on_axis_level is True
    assert sd_rear.compensate_delay is True
    assert sd_rear.measured_voltage_v == pytest.approx(2.0 * math.sqrt(8.0))
    assert sd_rear.measured_distance_m == pytest.approx(4.0)
    assert sd_rear.measured_gain_db == pytest.approx(-6.0206)
    assert sd_rear.temperature_c == pytest.approx(20.0)

    raw_oa = sd_rear.on_axis_raw
    cal_oa = sd_rear.get_on_axis_spectrum()
    assert raw_oa is not None and cal_oa is not None

    # Band 0 was -200.00 dB sentinel -> must stay clamped at -200.00 dB!
    assert cal_oa.level_db[0] == pytest.approx(-200.0, abs=1e-9)

    # Live bands: delta_db = -6.0206 + 20*log10(4) + 20*log10(sqrt(8)/(2*sqrt(8)))
    #           = -6.0206 + 12.0412 - 6.0206 = 0.0000 dB (independent of 4-ohm impedance!)
    expected_delta = -6.0206 + 20.0 * math.log10(4.0) + 20.0 * math.log10(math.sqrt(8.0) / (2.0 * math.sqrt(8.0)))
    expected_lvl = np.round((raw_oa.level_db[1:] + expected_delta) * 100.0) / 100.0
    assert np.allclose(cal_oa.level_db[1:], expected_lvl, atol=1e-12)

    # Flight delay: tau_flight = 4.0 / (331.5 + 0.6 * 20.0) = 4.0 / 343.5
    expected_delay = 0.015 - (4.0 / 343.5)
    assert cal_oa.delay_s == pytest.approx(expected_delay, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. IIR Filter Families & PeakSym Reciprocal Cut Symmetry (< 1e-14)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", ["SallenKey", "Butterworth", "LinkwitzRiley", "Bessel"])
@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("gain_db", [3.0, 6.0, 12.0])
def test_peaksym_boost_cut_reciprocal_symmetry(shape: str, order: int, gain_db: float) -> None:
    freqs = AFMG_HIGHRES_241_HZ
    h_boost = evaluate_iir_function("PeakSym", shape, "Level3dB", order, 1000.0, 2.0, +gain_db, freqs)
    h_cut = evaluate_iir_function("PeakSym", shape, "Level3dB", order, 1000.0, 2.0, -gain_db, freqs)

    product = h_boost * h_cut
    max_err = float(np.max(np.abs(product - 1.0)))
    assert max_err < 1e-14, f"PeakSym boost*cut error {max_err:.3e} >= 1e-14 for {shape} order={order}"

    # For resonant 2nd-order prototypes (and LR4 = squared BW2), bp(fc) == 1 exactly
    if (shape == "SallenKey" and order == 2) or (shape == "Butterworth" and order == 2) or (shape == "LinkwitzRiley" and order == 4):
        idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
        assert 20.0 * math.log10(abs(h_boost[idx_1k])) == pytest.approx(+gain_db, abs=1e-12)
        assert 20.0 * math.log10(abs(h_cut[idx_1k])) == pytest.approx(-gain_db, abs=1e-12)


def test_all_iir_shapes_types_alignments_physical_invariants() -> None:
    freqs = AFMG_HIGHRES_241_HZ
    shapes = ["Butterworth", "LinkwitzRiley", "Bessel", "SallenKey"]
    types = ["LowPass", "HighPass", "AllPass", "Peak", "PeakSym", "LowShelf", "HighShelf"]
    aligns = ["None", "Level3dB", "Level6dB", "PhaseMatched"]

    for sh in shapes:
        for ft in types:
            for al in aligns:
                h = evaluate_iir_function(ft, sh, al, 4, 1000.0, 1.2, -4.5, freqs)
                assert h.shape == freqs.shape
                assert np.all(np.isfinite(h))

    # AllPass must have unity magnitude everywhere
    h_ap = evaluate_iir_function("AllPass", "Butterworth", "Level3dB", 2, 800.0, 0.707, 0.0, freqs)
    assert float(np.max(np.abs(np.abs(h_ap) - 1.0))) < 1e-14

    # Butterworth 4th-order Level3dB LowPass is -3.0103 dB at fc
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    h_bw4 = evaluate_iir_function("LowPass", "Butterworth", "Level3dB", 4, 1000.0, 0.707, 0.0, freqs)
    assert abs(h_bw4[idx_1k]) ** 2 == pytest.approx(0.5, abs=1e-14)

    # Linkwitz-Riley 4th-order LP + HP sums coherently flat to 0 dB everywhere!
    h_lr4_lp = evaluate_iir_function("LowPass", "LinkwitzRiley", "Level6dB", 4, 1000.0, 0.707, 0.0, freqs)
    h_lr4_hp = evaluate_iir_function("HighPass", "LinkwitzRiley", "Level6dB", 4, 1000.0, 0.707, 0.0, freqs)
    assert float(np.max(np.abs(np.abs(h_lr4_lp + h_lr4_hp) - 1.0))) < 1e-13


# ---------------------------------------------------------------------------
# 4. High-Latency (7 ms) FIR 2-Bin Local-Unwrap & Time-Domain DTFT Tests
# ---------------------------------------------------------------------------

def test_high_latency_7ms_fir_local_unwrap_zero_hf_smearing() -> None:
    sr = 48000.0
    n_bins = 4097  # 8192-pt FFT half-spectrum, df = 5.859375 Hz
    tau = 0.007    # 7.0 ms linear-phase delay -> rotates >100 full cycles by 16 kHz!
    f_lin = np.arange(n_bins, dtype=np.float64) * (sr / (2.0 * (n_bins - 1)))
    h_exact_lin = np.exp(-1j * 2.0 * math.pi * f_lin * tau)

    fir_freq = FIRData(
        is_time_response=False,
        is_complex=True,
        is_even=True,
        data_irm=np.real(h_exact_lin),
        data_dip=np.imag(h_exact_lin),
        sample_rate_hz=sr,
    )

    freqs = AFMG_HIGHRES_241_HZ[AFMG_HIGHRES_241_HZ <= 20000.0]
    h_eval = evaluate_fir_data(fir_freq, freqs)
    mag_db = 20.0 * np.log10(np.abs(h_eval))
    expected_phase = -2.0 * math.pi * freqs * tau
    phase_err = np.abs(((np.angle(h_eval) - expected_phase + math.pi) % (2.0 * math.pi)) - math.pi)

    # Zero HF smearing across the full 22 Hz .. 20 kHz band!
    assert float(np.max(np.abs(mag_db))) < 1e-10
    assert float(np.max(phase_err)) < 1e-10

    # Time-domain impulse response (7.0 ms = 336 samples @ 48 kHz) via exact DTFT
    taps = np.zeros(512, dtype=np.float64)
    taps[336] = 1.0
    fir_time = FIRData(
        is_time_response=True,
        is_complex=False,
        is_even=False,
        data_irm=taps,
        data_dip=np.zeros(0, dtype=np.float64),
        sample_rate_hz=sr,
    )
    h_dtft = evaluate_fir_data(fir_time, freqs)
    assert float(np.max(np.abs(20.0 * np.log10(np.abs(h_dtft))))) < 1e-12
    dtft_phase_err = np.abs(((np.angle(h_dtft) - expected_phase + math.pi) % (2.0 * math.pi)) - math.pi)
    assert float(np.max(dtft_phase_err)) < 1e-11


def test_log_spectrum_and_filter_bank_controls() -> None:
    defn = LogSpectrumDef(bands_per_octave=12, lowest_freq_hz=20.0, num_bands=120)
    f_src = defn.frequencies()
    tf = TransferFunction(
        definition=defn,
        level_db=np.full(f_src.size, -6.0, dtype=np.float64),
        phase_rad=np.zeros(f_src.size, dtype=np.float64),
        delay_s=0.002,
    )
    stage_ls = FilterStage(
        kind=0,
        kind_name="LogSpectrum",
        key="ls1",
        label="LS",
        bypass=False,
        invert_polarity=False,
        gain_db=6.0,
        delay_s=0.0,
        log_spectrum=tf,
    )
    bank = FilterBank(
        bypass=False,
        invert_polarity=True,
        mute_input=False,
        gain_db=0.0,
        delay_s=0.001,
        filters=[stage_ls],
    )
    h = evaluate_filter_bank(bank, f_src)
    # -6 dB + 6 dB = 0 dB magnitude; total delay 3 ms + polarity inversion (+pi)
    assert float(np.max(np.abs(np.abs(h) - 1.0))) < 1e-12
    expected = -np.exp(-1j * 2.0 * math.pi * f_src * 0.003)
    assert float(np.max(np.abs(h - expected))) < 1e-11

    # Mute input returns exact zeros
    bank_muted = FilterBank(bypass=False, invert_polarity=False, mute_input=True, gain_db=0.0, delay_s=0.0, filters=[stage_ls])
    assert np.all(evaluate_filter_bank(bank_muted, f_src) == 0.0)


# ---------------------------------------------------------------------------
# 5. 3D Balloon Symmetry & Orientation Tests
# ---------------------------------------------------------------------------

def test_balloon_symmetry_and_orientation_frame() -> None:
    # Quarter symmetry folds all 4 quadrants into [0, 90]
    res_q = ResolutionDescriptor(1, "Quarter", False, 15.0, 15.0)
    assert res_q.map_meridian_deg(30.0) == pytest.approx(30.0)
    assert res_q.map_meridian_deg(150.0) == pytest.approx(30.0)
    assert res_q.map_meridian_deg(210.0) == pytest.approx(30.0)
    assert res_q.map_meridian_deg(330.0) == pytest.approx(30.0)
    # Poles (par=0 and par=last) share index 0 and par_count-1 across all meridians
    assert res_q.response_index(0, 0) == res_q.response_index(3, 0) == 0
    assert res_q.response_index(0, res_q.par_count - 1) == res_q.response_index(4, res_q.par_count - 1) == res_q.par_count - 1

    # Front = -Y maps to par=0 deg; Rear = +Y maps to par=180 deg; +X maps to par=90, mer=0
    assert local_vec_to_par_mer(0.0, -1.0, 0.0)[0] == pytest.approx(0.0)
    assert local_vec_to_par_mer(0.0, +1.0, 0.0)[0] == pytest.approx(180.0)
    par_x, mer_x = local_vec_to_par_mer(1.0, 0.0, 0.0)
    assert par_x == pytest.approx(90.0)
    assert mer_x == pytest.approx(0.0)

    # Rotation matrix is strictly orthonormal (R^T R = I, det = +1)
    R = source_local_orientation_matrix(0.3, -0.2, 0.15)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)


# ---------------------------------------------------------------------------
# 6. 2-Source Cardioid Rear Cancellation (>= 15 dB) & 5 Physical Sanity Gates
# ---------------------------------------------------------------------------

def test_two_source_cardioid_rear_cancellation_and_sanity_gates() -> None:
    gll = parse_gll_bytes(_build_synthetic_cardioid_gll())
    angles = [(0.0, 0.0), (60.0, 0.0), (90.0, 0.0), (180.0, 0.0)]
    res = reconstruct_raw_gll_box(gll, gll.box_types[0], angles, R=20.0, c0=343.0)
    assert res is not None
    freqs, responses, info = res
    assert info["active_source_count"] == 2
    assert info["filter_kinds_used"] == ["FilterIIR"]

    front_db, _ = responses[(0.0, 0.0)]
    rear_db, _ = responses[(180.0, 0.0)]
    cb = (freqs >= 50.0) & (freqs <= 80.0)
    rear_rejection_db = float(np.median(front_db[cb] - rear_db[cb]))
    assert rear_rejection_db >= 15.0, f"Expected >= 15 dB cardioid rejection, got {rear_rejection_db:.2f} dB"

    # Physical sanity gate passes for valid cardioid subwoofer
    ok, reasons, metrics = check_physical_sanity(
        freqs,
        front_db,
        is_sub=True,
        is_cardioid=True,
        rear_mag_db_1m=rear_db,
    )
    assert ok, f"Unexpected sanity failure: {reasons}"
    assert metrics["rear_rejection_50_80hz_db"] >= 15.0

    # Gate rejections: flat degenerate, unrealistic SPL, collapsed HF, weak cardioid, inverted directivity
    ok_flat, r_flat, _ = check_physical_sanity(freqs, np.full_like(freqs, 95.0), is_sub=False)
    assert not ok_flat and "flat_degenerate_response" in r_flat

    ok_spl, r_spl, _ = check_physical_sanity(freqs, np.linspace(40.0, 50.0, freqs.size), is_sub=False)
    assert not ok_spl and any(r.startswith("unrealistic_spl_1m") for r in r_spl)

    hf_bad = np.where(freqs > 3000.0, 75.0, 100.0)
    ok_hf, r_hf, _ = check_physical_sanity(freqs, hf_bad, is_sub=False)
    assert not ok_hf and any(r.startswith("hf_collapsed") for r in r_hf)

    ok_card, r_card, _ = check_physical_sanity(
        freqs, front_db, is_sub=True, is_cardioid=True, rear_mag_db_1m=front_db - 1.0
    )
    assert not ok_card and any(r.startswith("cardioid_sub_weak_rear_rejection") for r in r_card)

    flat_top = 100.0 - 2.0 * np.log10(1.0 + (freqs / 16000.0) ** 2) - 4.0 * np.log10(1.0 + (60.0 / freqs) ** 2)
    inverted_off60 = np.where(freqs < 500.0, flat_top - 10.0, flat_top - 1.0)
    ok_dir, r_dir, _ = check_physical_sanity(
        freqs, flat_top, is_sub=False, off60_mag_db_1m=inverted_off60, enclosure="line_array"
    )
    assert not ok_dir and any(r.startswith("inverted_hf_directivity") for r in r_dir)


# ---------------------------------------------------------------------------
# 7. Static PE32 + ECMA-335 .NET CLI Header & ImplMap Parsing
# ---------------------------------------------------------------------------

def test_static_pe32_and_dotnet_clr_implmap_inspection() -> None:
    dll_bytes = _build_synthetic_pe_dotnet_dll()
    info = inspect_pe_bytes(dll_bytes, label="SyntheticAudioPlugin.dll")

    assert info["is_pe"] is True
    assert info["is_dll"] is True
    assert info["pe_format"] == "PE32"
    assert info["machine"] == "x86 (i386)"
    assert info["is_dotnet_managed"] is True

    exp_names = [e["name"] for e in info["native_exports"]]
    assert exp_names == ["CI_GetCompFR", "CI_GetCompSPL1m"]
    assert info["native_imports"] == {"KERNEL32.dll": ["LoadLibraryA"]}

    dn = info["dotnet"]
    assert dn is not None
    assert dn["runtime_version"] == "v4.0.30319"
    assert dn["il_only"] is True
    assert dn["assembly"] == {"name": "SyntheticAudioPlugin", "version": "2.4.1.0"}
    assert dn["assembly_refs"] == [{"name": "mscorlib", "version": "4.0.0.0"}]
    assert dn["module_refs"] == ["native_dsp.dll"]
    assert dn["manifest_resources"] == ["SyntheticAudio.presets.bin"]
    assert dn["pinvokes"] == [
        {
            "managed_method": "NativeFftKernel",
            "native_dll": "native_dsp.dll",
            "entry_point": "dsp_fft_forward",
        }
    ]
    type_names = [t["full_name"] for t in dn["types"]]
    assert "SyntheticAudio.DspFilter" in type_names

    summary = summarize_dll_report(info)
    assert summary["dotnet"]["pinvokes"][0]["entry_point"] == "dsp_fft_forward"

    # Non-PE bytes return is_pe=False safely
    non_pe = inspect_pe_bytes(b"NOT_A_PE_BINARY", label="plain.bin")
    assert non_pe["is_pe"] is False


# ---------------------------------------------------------------------------
# 8. CLI Subcommands (inspect, extract, box, dll)
# ---------------------------------------------------------------------------

def test_cli_subcommands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dll_bytes = _build_synthetic_pe_dotnet_dll()
    gll_bytes = _build_synthetic_cardioid_gll(embedded_dll=dll_bytes)

    gll_path = tmp_path / "synthetic_cardioid.gll"
    dll_path = tmp_path / "SyntheticAudioPlugin.dll"
    gll_path.write_bytes(gll_bytes)
    dll_path.write_bytes(dll_bytes)

    # 1. inspect --verify-checksum --json
    assert cli_main(["inspect", str(gll_path), "--verify-checksum", "--json"]) == 0
    ins_data = json.loads(capsys.readouterr().out)
    assert ins_data["checksum_valid"] is True
    assert ins_data["embedded_dll_count"] == 1
    assert len(ins_data["box_types"]) == 1

    # 2. extract -o <dir> --json
    ext_dir = tmp_path / "extracted"
    assert cli_main(["extract", str(gll_path), "-o", str(ext_dir), "--json"]) == 0
    ext_data = json.loads(capsys.readouterr().out)
    assert len(ext_data["files"]) == 2
    dll_rec = [f for f in ext_data["files"] if f["is_pe"]][0]
    assert Path(dll_rec["output_path"]).read_bytes() == dll_bytes

    # 3. box --box-index 0 --angles 0,15,30,60,90,180 --json
    assert cli_main(["box", str(gll_path), "--box-index", "0", "--angles", "0,15,30,60,90,180", "--json"]) == 0
    box_data = json.loads(capsys.readouterr().out)
    assert len(box_data["angles"]) == 6
    a0 = box_data["angles"][0]
    a180 = box_data["angles"][-1]
    assert a0["az_deg"] == 0.0 and a180["az_deg"] == 180.0
    assert (a0["median_50_80hz_db"] - a180["median_50_80hz_db"]) >= 15.0

    # Human-readable box output smoke check
    assert cli_main(["box", str(gll_path), "--angles", "0:0,180:0"]) == 0
    text_out = capsys.readouterr().out
    assert "Front/Rear Rejection" in text_out

    # 4. dll --json
    assert cli_main(["dll", str(dll_path), "--json"]) == 0
    dll_data = json.loads(capsys.readouterr().out)
    assert dll_data["is_dotnet_managed"] is True
    assert dll_data["dotnet"]["assembly"]["name"] == "SyntheticAudioPlugin"

    # Angle parser helper check
    assert parse_angles_arg("0,15,30:10,-45:-15") == [(0.0, 0.0), (15.0, 0.0), (30.0, 10.0), (-45.0, -15.0)]
