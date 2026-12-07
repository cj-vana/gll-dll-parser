"""Command-line interface for gll-dll-parser (`gll-dll-parse`).

Subcommands:
  - inspect <file.gll>                      Inspect EGLL container structure & embedded DLLs
  - extract <file.gll> -o <dir>             Safely extract embedded files/plugins
  - box <file.gll> [options]                Reconstruct multi-way 3D box response across angles
  - dll <file_or_dir> [--full] [--json]     Statically inspect native & .NET PE binaries
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .acoustic_engine import reconstruct_raw_gll_box
from .egll_parser import ParsedGLL, parse_gll_file
from .pe_dotnet_inspector import inspect_pe_file, summarize_dll_report


def parse_angles_arg(raw: str) -> list[tuple[float, float]]:
    """Parse comma-separated angle specs ('0,15,30,60,90,180' or '0:0,0:15,60:0')."""
    angles: list[tuple[float, float]] = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if ":" in tok:
            az_s, el_s = tok.split(":", 1)
            angles.append((float(az_s), float(el_s)))
        else:
            angles.append((float(tok), 0.0))
    if not angles:
        raise ValueError("At least one angle must be provided.")
    return angles


def _gll_inspect_payload(gll: ParsedGLL) -> dict[str, Any]:
    boxes = []
    for idx, b in enumerate(gll.box_types):
        boxes.append(
            {
                "index": idx,
                "key": b.key,
                "label": b.label,
                "source_count": len(b.sources),
                "input_configs": [c.key for c in b.input_configs],
                "weight_kg": round(b.weight_kg, 3),
                "h_opening_deg": round(b.h_opening_deg, 2),
                "v_opening_deg": round(b.v_opening_deg, 2),
                "bbox_m": [round(x, 4) for x in b.bbox_m],
            }
        )

    sources = []
    for sk in gll.source_def_order:
        sd = gll.source_defs[sk]
        oa = sd.on_axis_raw
        bd = sd.balloon
        sources.append(
            {
                "key": sd.key,
                "label": sd.label,
                "data_type": sd.data_type_name,
                "nominal_bw_hz": [round(sd.nominal_bw_from_hz, 2), round(sd.nominal_bw_to_hz, 2)],
                "rated_impedance_ohm": sd.rated_impedance_ohm,
                "compensate_on_axis_level": sd.compensate_on_axis_level,
                "compensate_delay": sd.compensate_delay,
                "on_axis_bands": oa.definition.num_bands if oa is not None else 0,
                "balloon": (
                    {
                        "symmetry": bd.resolution.symmetry_name,
                        "front_half_only": bd.resolution.front_half_only,
                        "meridian_step_deg": bd.resolution.meridian_step_deg,
                        "parallel_step_deg": bd.resolution.parallel_step_deg,
                        "response_count": bd.response_count,
                    }
                    if bd is not None
                    else None
                ),
            }
        )

    fgroups = []
    for gk in gll.filter_group_order:
        fg = gll.filter_groups[gk]
        kinds: set[str] = set()
        for fdef in fg.definitions:
            if fdef.bank is not None:
                for st in fdef.bank.filters:
                    kinds.add(st.kind_name)
        fgroups.append(
            {
                "key": fg.key,
                "label": fg.label,
                "definition_count": len(fg.definitions),
                "filter_kinds": sorted(kinds),
                "is_overridable": fg.is_overridable,
            }
        )

    embedded = [
        {
            "section": ef.section,
            "filename": ef.filename,
            "key": ef.key,
            "size_bytes": ef.size,
            "is_pe": ef.pe_summary is not None,
            "pe_summary": ef.pe_summary,
        }
        for ef in gll.embedded_files
    ]

    return {
        "filepath": gll.filepath,
        "file_size_bytes": gll.file_size,
        "sha256": gll.sha256,
        "format_version": gll.format_version,
        "sub_version": gll.sub_version,
        "db_sub_version": gll.db_sub_version,
        "checksum_valid": gll.checksum_valid,
        "label": gll.label,
        "key": gll.key,
        "version": gll.version,
        "system_type": gll.system_type,
        "company": gll.company,
        "website": gll.website,
        "box_types": boxes,
        "source_definitions": sources,
        "filter_groups": fgroups,
        "embedded_files": embedded,
        "embedded_dll_count": len(gll.embedded_dlls),
        "warnings": gll.warnings,
    }


def _cmd_inspect(args: argparse.Namespace) -> int:
    gll = parse_gll_file(args.file, verify_checksum=args.verify_checksum)
    payload = _gll_inspect_payload(gll)
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"File:        {payload['filepath']} ({payload['file_size_bytes']:,} bytes)")
    print(f"Container:   EGLL v{payload['format_version']}.{payload['sub_version']} (db_sv={payload['db_sub_version']})")
    if payload["checksum_valid"] is not None:
        print(f"Checksum:    {'VALID' if payload['checksum_valid'] else 'INVALID'}")
    print(f"System:      {payload['company']} — {payload['label']} [{payload['system_type']}]")
    print(f"SHA-256:     {payload['sha256']}")
    print(
        f"Inventory:   {len(payload['box_types'])} box types, "
        f"{len(payload['source_definitions'])} sources, "
        f"{len(payload['filter_groups'])} filter groups, "
        f"{len(payload['embedded_files'])} embedded files ({payload['embedded_dll_count']} PE/DLLs)"
    )

    if payload["box_types"]:
        print("\nBox Types:")
        for b in payload["box_types"]:
            print(
                f"  [{b['index']}] {b['label']} (key={b['key']}, sources={b['source_count']}, "
                f"configs={len(b['input_configs'])}, weight={b['weight_kg']:.1f} kg)"
            )

    if payload["source_definitions"]:
        print("\nSource Definitions:")
        for s in payload["source_definitions"]:
            binfo = s["balloon"]
            bdesc = (
                f"{binfo['symmetry']} {binfo['meridian_step_deg']}x{binfo['parallel_step_deg']} deg "
                f"({binfo['response_count']} pts)"
                if binfo
                else "none"
            )
            print(
                f"  - {s['key']} ({s['label']}): {s['data_type']}, "
                f"on-axis={s['on_axis_bands']} bands, balloon={bdesc}"
            )

    if payload["embedded_files"]:
        print("\nEmbedded Files:")
        for ef in payload["embedded_files"]:
            tag = " [PE/DLL]" if ef["is_pe"] else ""
            print(f"  - [{ef['section']}] {ef['filename']} ({ef['size_bytes']:,} bytes){tag}")

    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    gll = parse_gll_file(args.file)
    sections = set(args.section) if args.section else None
    extracted = gll.extract_embedded_files(args.output, sections=sections)
    if args.json:
        print(json.dumps({"source": gll.filepath, "output_dir": str(Path(args.output).resolve()), "files": extracted}, indent=2))
        return 0

    print(f"Extracted {len(extracted)} embedded file(s) from {Path(args.file).name} -> {Path(args.output).resolve()}")
    for item in extracted:
        tag = " [PE/DLL]" if item["is_pe"] else ""
        print(f"  - [{item['section']}] {item['filename']} ({item['size_bytes']:,} bytes){tag} -> {item['output_path']}")
    return 0


def _band_median(freqs: np.ndarray, vals: np.ndarray, lo: float, hi: float) -> float | None:
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return None
    return float(np.median(vals[mask]))


def _cmd_box(args: argparse.Namespace) -> int:
    gll = parse_gll_file(args.file)
    if not gll.box_types:
        print(f"Error: no BoxTypes found in {args.file}", file=sys.stderr)
        return 1

    box = None
    if args.box_key:
        for b in gll.box_types:
            if b.key == args.box_key:
                box = b
                break
        if box is None:
            print(f"Error: box key {args.box_key!r} not found", file=sys.stderr)
            return 1
    else:
        if not (0 <= args.box_index < len(gll.box_types)):
            print(
                f"Error: --box-index {args.box_index} out of range (0..{len(gll.box_types) - 1})",
                file=sys.stderr,
            )
            return 1
        box = gll.box_types[args.box_index]

    angles = parse_angles_arg(args.angles)
    result = reconstruct_raw_gll_box(
        gll,
        box,
        angles,
        config_key_override=args.config_key,
        R=args.distance,
        use_balloons=not args.no_balloons,
    )
    if result is None:
        print(f"Error: box {box.key!r} has no valid acoustic sources to reconstruct", file=sys.stderr)
        return 1

    freqs, responses, info = result
    angle_entries = []
    for az, el in angles:
        mag_db, phase_rad = responses[(az, el)]
        angle_entries.append(
            {
                "az_deg": az,
                "el_deg": el,
                "median_50_80hz_db": _band_median(freqs, mag_db, 50.0, 80.0),
                "median_250_2000hz_db": _band_median(freqs, mag_db, 250.0, 2000.0),
                "median_2000_10000hz_db": _band_median(freqs, mag_db, 2000.0, 10000.0),
                "peak_db": float(np.max(mag_db)),
                "mag_db_1m": [round(float(v), 4) for v in mag_db],
                "phase_rad": [round(float(v), 5) for v in phase_rad],
            }
        )

    if args.json:
        payload = {
            "filepath": gll.filepath,
            "company": gll.company,
            "system_label": gll.label,
            "info": info,
            "frequencies_hz": [round(float(f), 4) for f in freqs],
            "angles": angle_entries,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"System:   {gll.company} — {gll.label}")
    print(f"Box:      {info['box_label']} (key={info['box_key']}, config={info['config_key']})")
    print(
        f"Sources:  {info['active_source_count']}/{info['total_box_sources']} active | "
        f"Filters: {', '.join(info['filter_kinds_used']) or 'none'} | "
        f"Balloons: {'yes' if info['has_balloons'] else 'no'}"
    )
    print(f"Grid:     {freqs.size} bands ({freqs[0]:.2f} Hz .. {freqs[-1]:.1f} Hz)")
    print()
    print(f"{'Angle (az,el)':>16}  {'50-80 Hz':>10}  {'250-2k Hz':>10}  {'2k-10k Hz':>10}  {'Peak SPL':>10}")
    print("-" * 64)

    def _fmt(v: float | None) -> str:
        return f"{v:7.2f} dB" if v is not None else "       n/a"

    for ent in angle_entries:
        ang_str = f"({ent['az_deg']:+.0f}, {ent['el_deg']:+.0f})"
        print(
            f"{ang_str:>16}  {_fmt(ent['median_50_80hz_db'])}  "
            f"{_fmt(ent['median_250_2000hz_db'])}  {_fmt(ent['median_2000_10000hz_db'])}  "
            f"{ent['peak_db']:7.2f} dB"
        )

    if (0.0, 0.0) in responses and (180.0, 0.0) in responses:
        front_mag = responses[(0.0, 0.0)][0]
        rear_mag = responses[(180.0, 0.0)][0]
        rej = _band_median(freqs, front_mag - rear_mag, 50.0, 80.0)
        if rej is not None:
            print(f"\nFront/Rear Rejection (50-80 Hz, 0 deg vs 180 deg): {rej:+.2f} dB")

    return 0


def _cmd_dll(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if not target.exists():
        print(f"Error: path does not exist: {target}", file=sys.stderr)
        return 1

    files = sorted(p for p in target.rglob("*") if p.is_file()) if target.is_dir() else [target]
    reports = []
    for f in files:
        if target.is_dir():
            with f.open("rb") as fh:
                if fh.read(2) != b"MZ":
                    continue
        full_info = inspect_pe_file(f)
        reports.append(full_info if args.full else summarize_dll_report(full_info))

    if args.json:
        print(json.dumps(reports[0] if (not target.is_dir() and len(reports) == 1) else reports, indent=2))
        return 0

    for rep in reports:
        print(f"File:     {rep['label']} ({rep['size_bytes']:,} bytes, sha256={rep['sha256']})")
        if not rep.get("is_pe"):
            print("  Not a valid PE binary.")
            continue
        print(
            f"  PE:     {rep['pe_format']} | {rep['machine']} | "
            f"DLL={rep['is_dll']} | Managed .NET={rep['is_dotnet_managed']} | "
            f"Exports={rep['native_export_count']}"
        )
        imp_dlls = rep.get("native_import_dlls") or sorted((rep.get("native_imports") or {}).keys())
        if imp_dlls:
            print(f"  Imports: {', '.join(imp_dlls[:12])}")
        dn = rep.get("dotnet")
        if dn:
            asm = dn.get("assembly") or {}
            print(
                f"  CLR:    {dn.get('runtime_version')} | "
                f"Assembly={asm.get('name', '?')} v{asm.get('version', '?')} | "
                f"Types={dn.get('type_count')} | Methods={dn.get('method_count')} | "
                f"P/Invokes={len(dn.get('pinvokes') or [])}"
            )
            if dn.get("babel_obfuscated_likely"):
                print(f"  Note:   Obfuscation detected ({dn.get('obfuscated_types_count')} non-ASCII types)")
            for pv in (dn.get("pinvokes") or [])[:15]:
                print(f"    P/Invoke: {pv['managed_method']} -> {pv['native_dll']}!{pv['entry_point']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gll-dll-parse",
        description="Pure-Python AFMG EASE GLL (v3-v6) binary parser, static PE/.NET DLL inspector, and 3D acoustic engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect an EGLL (.gll) binary container")
    p_ins.add_argument("file", help="Path to .gll file")
    p_ins.add_argument("--verify-checksum", action="store_true", help="Verify EGLL v4+ rolling checksum")
    p_ins.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_ins.set_defaults(func=_cmd_inspect)

    p_ext = sub.add_parser("extract", help="Safely extract embedded files/DLLs from a .gll container")
    p_ext.add_argument("file", help="Path to .gll file")
    p_ext.add_argument("-o", "--output", required=True, help="Output directory")
    p_ext.add_argument(
        "--section",
        action="append",
        choices=["DataFiles", "IncludeFiles", "AuthorFiles"],
        help="Restrict extraction to specific section(s)",
    )
    p_ext.add_argument("--json", action="store_true", help="Emit extraction manifest as JSON")
    p_ext.set_defaults(func=_cmd_extract)

    p_box = sub.add_parser("box", help="Coherently reconstruct a multi-way GLL BoxType across 3D angles")
    p_box.add_argument("file", help="Path to .gll file")
    p_box.add_argument("--box-index", type=int, default=0, help="Zero-based index into BoxTypes (default: 0)")
    p_box.add_argument("--box-key", default=None, help="Select BoxType by exact key instead of --box-index")
    p_box.add_argument("--config-key", default=None, help="Select BoxInputConfig by exact key")
    p_box.add_argument(
        "--angles",
        default="0,15,30,60,90,180",
        help="Comma-separated azimuths in deg or az:el pairs (default: 0,15,30,60,90,180)",
    )
    p_box.add_argument("--distance", type=float, default=20.0, help="Evaluation distance in meters (default: 20.0)")
    p_box.add_argument("--no-balloons", action="store_true", help="Ignore 3D directivity balloons (on-axis only)")
    p_box.add_argument("--json", action="store_true", help="Emit full spectra as JSON")
    p_box.set_defaults(func=_cmd_box)

    p_dll = sub.add_parser("dll", help="Statically inspect a Windows PE32/PE32+ or .NET DLL (zero execution)")
    p_dll.add_argument("target", help="Path to .dll/.exe file or directory to scan")
    p_dll.add_argument("--full", action="store_true", help="Emit full type/method tables instead of compact summary")
    p_dll.add_argument("--json", action="store_true", help="Emit JSON report")
    p_dll.set_defaults(func=_cmd_dll)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
