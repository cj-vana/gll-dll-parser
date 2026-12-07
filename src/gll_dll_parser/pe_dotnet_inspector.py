"""Static PE32/PE32+ and .NET CLI (ECMA-335) DLL Inspector.

Safely parses Windows native and managed (.NET) PE binaries directly from bytes
without loading or executing untrusted x86/x64/IL code. Extracts:
  - PE machine architecture, format (PE32/PE32+), characteristics, timestamps, sections
  - Native Export Address Table (exported function names, ordinals, RVAs)
  - Native Import Address Table (dependent DLLs and imported symbols)
  - .NET CLR Runtime Header and ECMA-335 metadata streams (#~/#-, #Strings)
  - Managed Assembly, AssemblyRef, ModuleRef, TypeDef, MethodDef, ManifestResource,
    and ImplMap (exact managed-to-native P/Invoke DLL + entry point mappings)
  - Obfuscation indicators (non-ASCII type identifiers and Babel markers)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import struct
from typing import Any


MACHINE_NAMES = {
    0x014C: "x86 (i386)",
    0x8664: "x64 (AMD64)",
    0x01C4: "ARMv7",
    0xAA64: "ARM64",
    0x0200: "IA64",
}

# ECMA-335 II.22 metadata table IDs
TBL_MODULE = 0x00
TBL_TYPEREF = 0x01
TBL_TYPEDEF = 0x02
TBL_FIELD_PTR = 0x03
TBL_FIELD = 0x04
TBL_METHOD_PTR = 0x05
TBL_METHODDEF = 0x06
TBL_PARAM_PTR = 0x07
TBL_PARAM = 0x08
TBL_INTERFACEIMPL = 0x09
TBL_MEMBERREF = 0x0A
TBL_CONSTANT = 0x0B
TBL_CUSTOMATTRIBUTE = 0x0C
TBL_FIELDMARSHAL = 0x0D
TBL_DECLSECURITY = 0x0E
TBL_CLASSLAYOUT = 0x0F
TBL_FIELDLAYOUT = 0x10
TBL_STANDALONESIG = 0x11
TBL_EVENTMAP = 0x12
TBL_EVENT_PTR = 0x13
TBL_EVENT = 0x14
TBL_PROPERTYMAP = 0x15
TBL_PROPERTY_PTR = 0x16
TBL_PROPERTY = 0x17
TBL_METHODSEMANTICS = 0x18
TBL_METHODIMPL = 0x19
TBL_MODULEREF = 0x1A
TBL_TYPESPEC = 0x1B
TBL_IMPLMAP = 0x1C
TBL_FIELDRVA = 0x1D
TBL_ENC_LOG = 0x1E
TBL_ENC_MAP = 0x1F
TBL_ASSEMBLY = 0x20
TBL_ASSEMBLYPROCESSOR = 0x21
TBL_ASSEMBLYOS = 0x22
TBL_ASSEMBLYREF = 0x23
TBL_ASSEMBLYREFPROCESSOR = 0x24
TBL_ASSEMBLYREFOS = 0x25
TBL_FILE = 0x26
TBL_EXPORTEDTYPE = 0x27
TBL_MANIFESTRESOURCE = 0x28
TBL_NESTEDCLASS = 0x29
TBL_GENERICPARAM = 0x2A
TBL_METHODSPEC = 0x2B
TBL_GENERICPARAMCONSTRAINT = 0x2C


def _rva_to_off(rva: int, sections: list[dict[str, Any]]) -> int | None:
    for s in sections:
        va = int(s["virtual_address"])
        sz = max(int(s["virtual_size"]), int(s["raw_size"]))
        if va <= rva < va + sz:
            return int(s["raw_ptr"]) + (rva - va)
    return None


def _read_cstr(data: bytes, off: int, max_len: int = 512) -> str:
    if off < 0 or off >= len(data):
        return ""
    end = data.find(b"\x00", off, min(len(data), off + max_len))
    if end == -1:
        end = min(len(data), off + max_len)
    return data[off:end].decode("utf-8", errors="replace")


def _parse_exports(
    data: bytes, export_rva: int, export_size: int, sections: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if export_rva == 0 or export_size == 0:
        return []
    off = _rva_to_off(export_rva, sections)
    if off is None or off + 40 > len(data):
        return []
    (
        _chars,
        _ts,
        _maj,
        _min,
        _name_rva,
        ord_base,
        _num_funcs,
        num_names,
        addr_funcs_rva,
        addr_names_rva,
        addr_ords_rva,
    ) = struct.unpack_from("<IIHHIIIIIII", data, off)
    names_off = _rva_to_off(addr_names_rva, sections)
    ords_off = _rva_to_off(addr_ords_rva, sections)
    funcs_off = _rva_to_off(addr_funcs_rva, sections)
    exports: list[dict[str, Any]] = []
    if names_off is not None and ords_off is not None:
        limit = min(num_names, 4096)
        for i in range(limit):
            if names_off + i * 4 + 4 > len(data) or ords_off + i * 2 + 2 > len(data):
                break
            fn_name_rva = struct.unpack_from("<I", data, names_off + i * 4)[0]
            ord_idx = struct.unpack_from("<H", data, ords_off + i * 2)[0]
            fn_name_off = _rva_to_off(fn_name_rva, sections)
            fn_name = _read_cstr(data, fn_name_off) if fn_name_off is not None else ""
            fn_rva = 0
            if funcs_off is not None and funcs_off + ord_idx * 4 + 4 <= len(data):
                fn_rva = struct.unpack_from("<I", data, funcs_off + ord_idx * 4)[0]
            exports.append({"ordinal": ord_base + ord_idx, "name": fn_name, "rva": fn_rva})
    return exports


def _parse_imports(
    data: bytes, import_rva: int, import_size: int, is_pe64: bool, sections: list[dict[str, Any]]
) -> dict[str, list[str]]:
    if import_rva == 0 or import_size == 0:
        return {}
    off = _rva_to_off(import_rva, sections)
    if off is None:
        return {}
    out: dict[str, list[str]] = {}
    ptr_size = 8 if is_pe64 else 4
    ord_flag = (1 << 63) if is_pe64 else (1 << 31)
    fmt = "<Q" if is_pe64 else "<I"
    pos = off
    for _ in range(256):
        if pos + 20 > len(data):
            break
        orig_first, _ts, _fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, pos)
        pos += 20
        if orig_first == 0 and name_rva == 0 and first_thunk == 0:
            break
        dll_off = _rva_to_off(name_rva, sections)
        dll_name = _read_cstr(data, dll_off) if dll_off is not None else f"rva_{name_rva:x}"
        thunk_rva = orig_first if orig_first != 0 else first_thunk
        thunk_off = _rva_to_off(thunk_rva, sections)
        funcs: list[str] = []
        if thunk_off is not None:
            tpos = thunk_off
            for _ in range(1024):
                if tpos + ptr_size > len(data):
                    break
                val = struct.unpack_from(fmt, data, tpos)[0]
                tpos += ptr_size
                if val == 0:
                    break
                if val & ord_flag:
                    funcs.append(f"#{val & 0xFFFF}")
                else:
                    hint_off = _rva_to_off(val & 0x7FFFFFFF, sections)
                    if hint_off is not None and hint_off + 2 < len(data):
                        funcs.append(_read_cstr(data, hint_off + 2))
        out[dll_name] = funcs
    return out


def _coded_index_size(row_counts: dict[int, int], tables: tuple[int, ...], tag_bits: int) -> int:
    max_rows = max((row_counts.get(t, 0) for t in tables), default=0)
    return 2 if max_rows < (1 << (16 - tag_bits)) else 4


def _tbl_index_size(row_counts: dict[int, int], tbl: int) -> int:
    return 2 if row_counts.get(tbl, 0) < 65536 else 4


def _parse_clr_metadata(
    data: bytes, clr_rva: int, clr_size: int, sections: list[dict[str, Any]]
) -> dict[str, Any] | None:
    if clr_rva == 0 or clr_size == 0:
        return None
    clr_off = _rva_to_off(clr_rva, sections)
    if clr_off is None or clr_off + 72 > len(data):
        return None
    cb, _maj_rt, _min_rt, meta_rva, _meta_size, clr_flags = struct.unpack_from("<IHHIII", data, clr_off)
    if cb < 72 or meta_rva == 0:
        return None
    meta_off = _rva_to_off(meta_rva, sections)
    if meta_off is None or meta_off + 16 > len(data):
        return None
    sig, _maj_v, _min_v, _res, ver_len = struct.unpack_from("<IHHII", data, meta_off)
    if sig != 0x424A5342:  # 'BSJB'
        return None
    if meta_off + 16 + ver_len > len(data):
        return None
    rt_ver = data[meta_off + 16 : meta_off + 16 + ver_len].rstrip(b"\x00").decode("utf-8", errors="replace")
    pos = meta_off + 16 + ((ver_len + 3) & ~3)
    if pos + 4 > len(data):
        return {"runtime_version": rt_ver, "streams": []}
    _mflags, num_streams = struct.unpack_from("<HH", data, pos)
    pos += 4

    streams: dict[str, tuple[int, int]] = {}
    for _ in range(num_streams):
        if pos + 8 > len(data):
            break
        s_off, s_size = struct.unpack_from("<II", data, pos)
        pos += 8
        name_end = data.find(b"\x00", pos, min(len(data), pos + 64))
        if name_end == -1:
            break
        sname = data[pos:name_end].decode("ascii", errors="replace")
        pos = (name_end + 1 + 3) & ~3
        streams[sname] = (meta_off + s_off, s_size)

    tbl_stream = streams.get("#~") or streams.get("#-")
    str_stream = streams.get("#Strings")
    if tbl_stream is None or str_stream is None:
        return {"runtime_version": rt_ver, "streams": list(streams.keys())}

    str_off, str_size = str_stream

    def get_str(idx: int) -> str:
        if idx <= 0 or idx >= str_size:
            return ""
        return _read_cstr(data, str_off + idx, min(512, str_size - idx))

    t_off, _t_size = tbl_stream
    if t_off + 24 > len(data):
        return {"runtime_version": rt_ver, "streams": list(streams.keys())}
    _res0, _maj_s, _min_s, heap_sizes, _res1, valid_mask, _sorted_mask = struct.unpack_from(
        "<IBBBBQQ", data, t_off
    )
    tpos = t_off + 24

    str_sz = 4 if (heap_sizes & 0x01) else 2
    guid_sz = 4 if (heap_sizes & 0x02) else 2
    blob_sz = 4 if (heap_sizes & 0x04) else 2

    row_counts: dict[int, int] = {}
    for tid in range(64):
        if (valid_mask >> tid) & 1:
            if tpos + 4 > len(data):
                break
            row_counts[tid] = struct.unpack_from("<I", data, tpos)[0]
            tpos += 4

    # Exact row sizes per ECMA-335 II.22 for tables 0x00..0x2C
    ci_tdef_ref = _coded_index_size(row_counts, (TBL_TYPEDEF, TBL_TYPEREF, TBL_TYPESPEC), 2)
    ci_has_const = _coded_index_size(row_counts, (TBL_FIELD, TBL_PARAM, TBL_PROPERTY), 2)
    ci_has_ca = _coded_index_size(
        row_counts,
        (
            TBL_METHODDEF,
            TBL_FIELD,
            TBL_TYPEREF,
            TBL_TYPEDEF,
            TBL_PARAM,
            TBL_INTERFACEIMPL,
            TBL_MEMBERREF,
            TBL_MODULE,
            TBL_DECLSECURITY,
            TBL_PROPERTY,
            TBL_EVENT,
            TBL_STANDALONESIG,
            TBL_MODULEREF,
            TBL_TYPESPEC,
            TBL_ASSEMBLY,
            TBL_ASSEMBLYREF,
            TBL_FILE,
            TBL_EXPORTEDTYPE,
            TBL_MANIFESTRESOURCE,
            TBL_GENERICPARAM,
            TBL_GENERICPARAMCONSTRAINT,
            TBL_METHODSPEC,
        ),
        5,
    )
    ci_ca_type = _coded_index_size(row_counts, (TBL_METHODDEF, TBL_MEMBERREF), 3)
    ci_has_fm = _coded_index_size(row_counts, (TBL_FIELD, TBL_PARAM), 1)
    ci_has_ds = _coded_index_size(row_counts, (TBL_TYPEDEF, TBL_METHODDEF, TBL_ASSEMBLY), 2)
    ci_mr_parent = _coded_index_size(
        row_counts, (TBL_TYPEDEF, TBL_TYPEREF, TBL_MODULEREF, TBL_METHODDEF, TBL_TYPESPEC), 3
    )
    ci_has_sem = _coded_index_size(row_counts, (TBL_EVENT, TBL_PROPERTY), 1)
    ci_md_or_mr = _coded_index_size(row_counts, (TBL_METHODDEF, TBL_MEMBERREF), 1)
    ci_mem_fwd = _coded_index_size(row_counts, (TBL_FIELD, TBL_METHODDEF), 1)
    ci_impl = _coded_index_size(row_counts, (TBL_FILE, TBL_ASSEMBLYREF, TBL_EXPORTEDTYPE), 2)
    ci_res_scope = _coded_index_size(row_counts, (TBL_MODULE, TBL_MODULEREF, TBL_ASSEMBLYREF, TBL_TYPEREF), 2)
    ci_type_or_md = _coded_index_size(row_counts, (TBL_TYPEDEF, TBL_METHODDEF), 1)

    t_field = _tbl_index_size(row_counts, TBL_FIELD)
    t_method = _tbl_index_size(row_counts, TBL_METHODDEF)
    t_param = _tbl_index_size(row_counts, TBL_PARAM)
    t_typedef = _tbl_index_size(row_counts, TBL_TYPEDEF)
    t_event = _tbl_index_size(row_counts, TBL_EVENT)
    t_prop = _tbl_index_size(row_counts, TBL_PROPERTY)
    t_modref = _tbl_index_size(row_counts, TBL_MODULEREF)
    t_asmref = _tbl_index_size(row_counts, TBL_ASSEMBLYREF)
    t_genparam = _tbl_index_size(row_counts, TBL_GENERICPARAM)

    row_sizes = {
        TBL_MODULE: 2 + str_sz + 3 * guid_sz,
        TBL_TYPEREF: ci_res_scope + 2 * str_sz,
        TBL_TYPEDEF: 4 + 2 * str_sz + ci_tdef_ref + t_field + t_method,
        TBL_FIELD_PTR: t_field,
        TBL_FIELD: 2 + str_sz + blob_sz,
        TBL_METHOD_PTR: t_method,
        TBL_METHODDEF: 4 + 2 + 2 + str_sz + blob_sz + t_param,
        TBL_PARAM_PTR: t_param,
        TBL_PARAM: 2 + 2 + str_sz,
        TBL_INTERFACEIMPL: t_typedef + ci_tdef_ref,
        TBL_MEMBERREF: ci_mr_parent + str_sz + blob_sz,
        TBL_CONSTANT: 2 + ci_has_const + blob_sz,
        TBL_CUSTOMATTRIBUTE: ci_has_ca + ci_ca_type + blob_sz,
        TBL_FIELDMARSHAL: ci_has_fm + blob_sz,
        TBL_DECLSECURITY: 2 + ci_has_ds + blob_sz,
        TBL_CLASSLAYOUT: 2 + 4 + t_typedef,
        TBL_FIELDLAYOUT: 4 + t_field,
        TBL_STANDALONESIG: blob_sz,
        TBL_EVENTMAP: t_typedef + t_event,
        TBL_EVENT_PTR: t_event,
        TBL_EVENT: 2 + str_sz + ci_tdef_ref,
        TBL_PROPERTYMAP: t_typedef + t_prop,
        TBL_PROPERTY_PTR: t_prop,
        TBL_PROPERTY: 2 + str_sz + blob_sz,
        TBL_METHODSEMANTICS: 2 + t_method + ci_has_sem,
        TBL_METHODIMPL: t_typedef + 2 * ci_md_or_mr,
        TBL_MODULEREF: str_sz,
        TBL_TYPESPEC: blob_sz,
        TBL_IMPLMAP: 2 + ci_mem_fwd + str_sz + t_modref,
        TBL_FIELDRVA: 4 + t_field,
        TBL_ENC_LOG: 8,
        TBL_ENC_MAP: 4,
        TBL_ASSEMBLY: 4 + 8 + 4 + blob_sz + 2 * str_sz,
        TBL_ASSEMBLYPROCESSOR: 4,
        TBL_ASSEMBLYOS: 12,
        TBL_ASSEMBLYREF: 8 + 4 + blob_sz + 2 * str_sz + blob_sz,
        TBL_ASSEMBLYREFPROCESSOR: 4 + t_asmref,
        TBL_ASSEMBLYREFOS: 12 + t_asmref,
        TBL_FILE: 4 + str_sz + blob_sz,
        TBL_EXPORTEDTYPE: 4 + 4 + 2 * str_sz + ci_impl,
        TBL_MANIFESTRESOURCE: 4 + 4 + str_sz + ci_impl,
        TBL_NESTEDCLASS: 2 * t_typedef,
        TBL_GENERICPARAM: 2 + 2 + ci_type_or_md + str_sz,
        TBL_METHODSPEC: ci_md_or_mr + blob_sz,
        TBL_GENERICPARAMCONSTRAINT: t_genparam + ci_tdef_ref,
    }

    table_offsets: dict[int, int] = {}
    for tid in range(64):
        if tid not in row_counts:
            continue
        rsz = row_sizes.get(tid)
        if rsz is None:
            break
        if tpos + row_counts[tid] * rsz > len(data):
            break
        table_offsets[tid] = tpos
        tpos += row_counts[tid] * rsz

    def read_u(off_val: int, sz: int) -> int:
        return struct.unpack_from("<H" if sz == 2 else "<I", data, off_val)[0]

    # Parse Assembly
    assembly_info: dict[str, Any] | None = None
    if TBL_ASSEMBLY in table_offsets and row_counts[TBL_ASSEMBLY] > 0:
        ao = table_offsets[TBL_ASSEMBLY]
        _alg, maj, min_, bld, rev, _af = struct.unpack_from("<IHHHHI", data, ao)
        name_idx = read_u(ao + 16 + blob_sz, str_sz)
        assembly_info = {"name": get_str(name_idx), "version": f"{maj}.{min_}.{bld}.{rev}"}

    # Parse AssemblyRef
    asm_refs: list[dict[str, str]] = []
    if TBL_ASSEMBLYREF in table_offsets:
        rsz = row_sizes[TBL_ASSEMBLYREF]
        base = table_offsets[TBL_ASSEMBLYREF]
        for i in range(row_counts[TBL_ASSEMBLYREF]):
            ro = base + i * rsz
            maj, min_, bld, rev, _af = struct.unpack_from("<HHHHI", data, ro)
            name_idx = read_u(ro + 12 + blob_sz, str_sz)
            asm_refs.append({"name": get_str(name_idx), "version": f"{maj}.{min_}.{bld}.{rev}"})

    # Parse ModuleRef (native DLLs referenced by P/Invoke)
    mod_refs: list[str] = []
    if TBL_MODULEREF in table_offsets:
        rsz = row_sizes[TBL_MODULEREF]
        base = table_offsets[TBL_MODULEREF]
        for i in range(row_counts[TBL_MODULEREF]):
            mod_refs.append(get_str(read_u(base + i * rsz, str_sz)))

    # Parse MethodDef names (1-based index for ImplMap lookup)
    method_names: list[str] = [""]
    if TBL_METHODDEF in table_offsets:
        rsz = row_sizes[TBL_METHODDEF]
        base = table_offsets[TBL_METHODDEF]
        for i in range(row_counts[TBL_METHODDEF]):
            ro = base + i * rsz
            method_names.append(get_str(read_u(ro + 8, str_sz)))

    # Parse TypeDef (full namespace.name + methods)
    type_defs: list[dict[str, Any]] = []
    if TBL_TYPEDEF in table_offsets:
        rsz = row_sizes[TBL_TYPEDEF]
        base = table_offsets[TBL_TYPEDEF]
        n_td = row_counts[TBL_TYPEDEF]
        for i in range(n_td):
            ro = base + i * rsz
            tflags = struct.unpack_from("<I", data, ro)[0]
            tname = get_str(read_u(ro + 4, str_sz))
            tns = get_str(read_u(ro + 4 + str_sz, str_sz))
            mlist = read_u(ro + 4 + 2 * str_sz + ci_tdef_ref + t_field, t_method)
            full = f"{tns}.{tname}" if tns else tname
            type_defs.append(
                {"full_name": full, "namespace": tns, "name": tname, "flags": tflags, "method_start": mlist}
            )

    for idx, td in enumerate(type_defs):
        m_start = td["method_start"]
        m_end = type_defs[idx + 1]["method_start"] if idx + 1 < len(type_defs) else len(method_names)
        td["methods"] = [m for m in method_names[m_start:m_end] if m and not m.startswith(".")]
        del td["method_start"]

    # Parse ImplMap (P/Invoke entries: managed method -> native DLL + entry point)
    pinvokes: list[dict[str, str]] = []
    if TBL_IMPLMAP in table_offsets:
        rsz = row_sizes[TBL_IMPLMAP]
        base = table_offsets[TBL_IMPLMAP]
        for i in range(row_counts[TBL_IMPLMAP]):
            ro = base + i * rsz
            _mflags = struct.unpack_from("<H", data, ro)[0]
            mem_fwd = read_u(ro + 2, ci_mem_fwd)
            imp_name = get_str(read_u(ro + 2 + ci_mem_fwd, str_sz))
            scope_idx = read_u(ro + 2 + ci_mem_fwd + str_sz, t_modref)
            tag = mem_fwd & 1
            row_idx = mem_fwd >> 1
            m_name = method_names[row_idx] if (tag == 1 and 0 < row_idx < len(method_names)) else f"field_{row_idx}"
            dll_name = mod_refs[scope_idx - 1] if 0 < scope_idx <= len(mod_refs) else f"mod_{scope_idx}"
            pinvokes.append({"managed_method": m_name, "native_dll": dll_name, "entry_point": imp_name})

    # Parse ManifestResource
    resources: list[str] = []
    if TBL_MANIFESTRESOURCE in table_offsets:
        rsz = row_sizes[TBL_MANIFESTRESOURCE]
        base = table_offsets[TBL_MANIFESTRESOURCE]
        for i in range(row_counts[TBL_MANIFESTRESOURCE]):
            ro = base + i * rsz
            resources.append(get_str(read_u(ro + 8, str_sz)))

    # Obfuscation fingerprint
    non_ascii_types = sum(1 for td in type_defs if any(ord(c) > 127 or ord(c) < 32 for c in td["name"]))
    babel_hint = any("babel" in td["full_name"].lower() for td in type_defs) or (non_ascii_types > 10)

    return {
        "runtime_version": rt_ver,
        "clr_flags": clr_flags,
        "il_only": bool(clr_flags & 0x01),
        "32bit_required": bool(clr_flags & 0x02),
        "strong_name_signed": bool(clr_flags & 0x08),
        "assembly": assembly_info,
        "assembly_refs": asm_refs,
        "module_refs": mod_refs,
        "pinvokes": pinvokes,
        "manifest_resources": resources,
        "type_count": len(type_defs),
        "method_count": max(0, len(method_names) - 1),
        "obfuscated_types_count": non_ascii_types,
        "babel_obfuscated_likely": babel_hint,
        "types": type_defs,
    }


def inspect_pe_bytes(data: bytes, label: str = "<memory>") -> dict[str, Any]:
    """Statically inspect any PE/DLL/EXE byte buffer (native or .NET managed)."""
    sha = hashlib.sha256(data).hexdigest()
    res: dict[str, Any] = {
        "label": label,
        "size_bytes": len(data),
        "sha256": sha,
        "is_pe": False,
    }
    if len(data) < 64 or data[:2] != b"MZ":
        return res
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\x00\x00":
        return res

    machine, num_sections, timestamp, _sym_ptr, _num_syms, opt_size, chars = struct.unpack_from(
        "<HHIIIHH", data, pe_off + 4
    )
    opt_off = pe_off + 24
    if opt_off + opt_size > len(data) or opt_size < 96:
        return res
    opt_magic = struct.unpack_from("<H", data, opt_off)[0]
    is_pe64 = opt_magic == 0x20B
    dd_off = opt_off + (112 if is_pe64 else 96)
    if dd_off > len(data):
        return res
    num_dd = struct.unpack_from("<I", data, dd_off - 4)[0]

    data_dirs: list[tuple[int, int]] = []
    for i in range(min(num_dd, 16)):
        if dd_off + i * 8 + 8 <= len(data):
            data_dirs.append(struct.unpack_from("<II", data, dd_off + i * 8))
        else:
            data_dirs.append((0, 0))
    while len(data_dirs) < 16:
        data_dirs.append((0, 0))

    sec_off = opt_off + opt_size
    sections: list[dict[str, Any]] = []
    for i in range(num_sections):
        so = sec_off + i * 40
        if so + 40 > len(data):
            break
        sname = data[so : so + 8].rstrip(b"\x00").decode("ascii", errors="replace")
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, so + 8)
        sections.append(
            {"name": sname, "virtual_size": vsize, "virtual_address": vaddr, "raw_size": rsize, "raw_ptr": rptr}
        )

    exports = _parse_exports(data, data_dirs[0][0], data_dirs[0][1], sections)
    imports = _parse_imports(data, data_dirs[1][0], data_dirs[1][1], is_pe64, sections)
    clr = _parse_clr_metadata(data, data_dirs[14][0], data_dirs[14][1], sections)

    res.update(
        {
            "is_pe": True,
            "is_dll": bool(chars & 0x2000),
            "pe_format": "PE32+" if is_pe64 else "PE32",
            "machine": MACHINE_NAMES.get(machine, f"0x{machine:04x}"),
            "timestamp_unix": timestamp,
            "sections": [s["name"] for s in sections],
            "is_dotnet_managed": clr is not None,
            "native_export_count": len(exports),
            "native_exports": exports,
            "native_imports": imports,
            "dotnet": clr,
        }
    )
    return res


def inspect_pe_file(path: str | Path) -> dict[str, Any]:
    """Statically inspect a PE/DLL/EXE file from disk without executing it."""
    p = Path(path)
    return inspect_pe_bytes(p.read_bytes(), label=p.name)


def summarize_dll_report(info: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact summary suitable for reports and manifests."""
    out: dict[str, Any] = {
        "label": info["label"],
        "size_bytes": info["size_bytes"],
        "sha256": info["sha256"][:16],
        "is_pe": info["is_pe"],
    }
    if not info["is_pe"]:
        return out
    out.update(
        {
            "pe_format": info["pe_format"],
            "machine": info["machine"],
            "is_dll": info["is_dll"],
            "is_dotnet_managed": info["is_dotnet_managed"],
            "native_export_count": info["native_export_count"],
            "native_exports_sample": [e["name"] for e in info["native_exports"][:25]],
            "native_import_dlls": sorted(info["native_imports"].keys()),
        }
    )
    dn = info.get("dotnet")
    if dn:
        readable_types = [
            {
                "full_name": t["full_name"],
                "methods": [m for m in t["methods"] if all(32 <= ord(c) < 127 for c in m)][:20],
            }
            for t in dn.get("types", [])
            if t["name"] != "<Module>" and all(32 <= ord(c) < 127 for c in t["full_name"])
        ]
        out["dotnet"] = {
            "runtime_version": dn.get("runtime_version"),
            "assembly": dn.get("assembly"),
            "il_only": dn.get("il_only"),
            "32bit_required": dn.get("32bit_required"),
            "assembly_refs": [a["name"] for a in dn.get("assembly_refs", [])],
            "module_refs": dn.get("module_refs", []),
            "pinvokes": dn.get("pinvokes", []),
            "type_count": dn.get("type_count"),
            "method_count": dn.get("method_count"),
            "obfuscated_types_count": dn.get("obfuscated_types_count"),
            "babel_obfuscated_likely": dn.get("babel_obfuscated_likely"),
            "readable_types_count": len(readable_types),
            "readable_types_sample": readable_types[:40],
        }
    return out
