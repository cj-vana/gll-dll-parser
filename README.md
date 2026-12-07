# gll-dll-parser

Pure-Python binary **AFMG EASE GLL (v3–v6)** parser, static **PE32/PE32+ & ECMA-335 `.NET`** loudspeaker DLL inspector, and IEEE-754 `float64` **multi-way 3D balloon acoustic reconstruction engine** — with **NumPy as the sole runtime dependency** and **zero Windows, Wine, .NET, or native x86 execution required**.

[![CI](https://github.com/cj-vana/gll-dll-parser/actions/workflows/ci.yml/badge.svg)](https://github.com/cj-vana/gll-dll-parser/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## Features

### 1. Binary `EGLL` (v3–v6) Container Parser (`egll_parser.py`)
- Directly decodes raw `.gll` binary containers across format versions **3, 4, 5, and 6** with zero heuristics.
- Exact AFMG `BitCompression` LSB-first 4-bit-depth group-of-8 signed delta decoder for `TransferFunctionLsPs` (v4–v6) and legacy `CLogSpectrumLP` (v3) spectra.
- Full `Database` traversal: `DataFiles`, `BoxTypes` (3D source coordinates, Euler orientations, `BoxInputConfigs`, `CaseGeometry` bounding boxes, opening angles, weights), `SourceDefinitions` (lazy-loaded 3D directivity balloons + calibrated on-axis spectra), `FilterGroups` / `FilterDefinitions` / `FilterBank` cascades, `IncludeFiles`, and `AuthorFiles`.
- Exact `SourceDefinition.get_on_axis_spectrum()` calibration reproducing AFMG's $\sqrt{8}\text{ V}$ ($1\text{ W} / 8\,\Omega$) normalization, acoustic flight-delay subtraction, and `-200.00 dB` floor clamping.
- Safe extraction and automatic static inspection of embedded PE/DLL plugins and resources.

### 2. IEEE-754 `float64` Multi-Way 3D Acoustic Engine (`acoustic_engine.py`)
- **`IIRFilter` (`kind=1`):** All 4 filter shapes (`Butterworth`, `LinkwitzRiley`, `Bessel`, `SallenKey`) $\times$ 7 types (`LowPass`, `HighPass`, `AllPass`, `Peak`, `PeakSym`, `LowShelf`, `HighShelf`) $\times$ 4 alignments (`None`, `Level3dB`, `Level6dB`, `PhaseMatched`), orders 1–8.
- **`FIRFilter` (`kind=2`):** Both frequency-domain `CLinResponse` half-spectra via **2-bin local-unwrap interpolation** and time-domain impulse responses via exact DTFT.
- **`LogSpectrumFilter` (`kind=0`):** Native v0 (`CLogSpectrumLP`) and v1 (`TransferFunctionLsPs`) tabulated complex filter evaluation.
- **Stage & Bank Controls:** Per-stage and per-bank gain (dB), delay (s), polarity inversion, bypass, and input mute.
- **3D Balloon Bilinear Sampler:** Exact pole-deduplicated meridian-major indexing across all 5 AFMG symmetry modes (`Axial`, `Quarter`, `Vertical`, `Horizontal`, `None`) with dB magnitude + locally unwrapped physical phase interpolation.
- **Coherent Multi-Way & Cardioid Box Summation:** EASE local frame (`-Y` front, `+X` speaker-left, `+Z` up), Euler rotation $\mathbf{R} = \mathbf{R}_z(h)\mathbf{R}_x(-v)\mathbf{R}_y(r)$, path-length propagation, and residual-phase-first / bulk-delay-after frequency resampling.
- **5 Physical Sanity Gates:** Automated admission checks for 1 m SPL plausibility, non-degenerate response, crossover coherence & HF extension, cardioid rear rejection (`50–80 Hz` at `180°`), and off-axis HF directivity narrowing.

### 3. Pure-Python Static PE32/PE32+ & `.NET` CLR Inspector (`pe_dotnet_inspector.py`)
- Inspects native x86/x64/ARM DLLs and managed `.NET` assemblies purely from raw bytes — **never loads or executes untrusted native or IL code**.
- Parses PE headers, sections, native Export Address Tables, native Import Address Tables, `.NET` CLR runtime headers, and ECMA-335 metadata streams (`#~`/`#-`, `#Strings`).
- Extracts `Assembly`, `AssemblyRef`, `ModuleRef`, `TypeDef`, `MethodDef`, `ManifestResource`, and `ImplMap` (exact managed-to-native P/Invoke DLL + entry point mappings), plus obfuscation heuristics.

### 4. Command-Line Interface (`gll-dll-parse`)
- `gll-dll-parse inspect <file.gll>` — inspect container metadata, box types, source definitions, filter groups, and embedded PE/DLLs.
- `gll-dll-parse extract <file.gll> -o <dir>` — safely extract embedded `DataFiles`, `IncludeFiles`, and `AuthorFiles`.
- `gll-dll-parse box <file.gll> [--box-index 0] [--angles 0,15,30,60,90,180] [--json]` — coherently reconstruct a multi-way loudspeaker box at arbitrary 3D `(az, el)` angles.
- `gll-dll-parse dll <file.dll>` — statically inspect a native or `.NET` PE binary (or directory of binaries).

---

## Installation

Requires Python **3.10+** and `numpy>=1.26`.

```bash
pip install git+https://github.com/cj-vana/gll-dll-parser.git
```

For local development and running the test suite:

```bash
git clone https://github.com/cj-vana/gll-dll-parser.git
cd gll-dll-parser
pip install -e ".[dev]"
pytest
```

---

## Quick Start

### Python API

```python
import numpy as np
from gll_dll_parser import (
    parse_gll_file,
    reconstruct_raw_gll_box,
    check_physical_sanity,
    inspect_pe_file,
    summarize_dll_report,
)

# 1. Parse a binary .gll file (v3-v6)
gll = parse_gll_file("loudspeaker.gll")
print(f"{gll.company} — {gll.label} (EGLL v{gll.format_version}.{gll.sub_version})")
print(f"Boxes: {len(gll.box_types)}, Sources: {len(gll.source_defs)}, FilterGroups: {len(gll.filter_groups)}")

# 2. Reconstruct coherent 3D multi-way response at 0°, 30°, 60°, 90°, 180°
angles = [(0.0, 0.0), (30.0, 0.0), (60.0, 0.0), (90.0, 0.0), (180.0, 0.0)]
result = reconstruct_raw_gll_box(gll, gll.box_types[0], angles)
if result is not None:
    freqs, responses, info = result
    on_axis_db, on_axis_rad = responses[(0.0, 0.0)]
    rear_db, _ = responses[(180.0, 0.0)]
    off60_db, _ = responses[(60.0, 0.0)]

    ok, reasons, metrics = check_physical_sanity(
        freqs,
        on_axis_db,
        is_sub=False,
        rear_mag_db_1m=rear_db,
        off60_mag_db_1m=off60_db,
    )
    print("Sanity OK:", ok, "Metrics:", metrics)

# 3. Statically inspect a Windows native or .NET DLL (zero execution)
report = summarize_dll_report(inspect_pe_file("plugin.dll"))
print(report["pe_format"], report["machine"], "managed:", report["is_dotnet_managed"])
```

### CLI Examples

```bash
# Inspect a GLL container
gll-dll-parse inspect loudspeaker.gll

# Extract embedded files & plugins safely into ./extracted
gll-dll-parse extract loudspeaker.gll -o ./extracted

# Coherently evaluate box 0 across horizontal angles (JSON output)
gll-dll-parse box loudspeaker.gll --box-index 0 --angles 0,15,30,60,90,180 --json

# Evaluate arbitrary az:el 3D pairs (e.g., vertical dispersion)
gll-dll-parse box loudspeaker.gll --box-index 0 --angles 0:0,0:15,0:-15,30:0,180:0

# Statically inspect a native or .NET DLL
gll-dll-parse dll plugin.dll --json
```

---

## Key Technical & Accuracy Improvements

During cross-verification against commercial multi-way line arrays, point sources, and cardioid subwoofers, this clean-room implementation identified and resolved three subtle accuracy pitfalls in GLL binary decoding and signal processing:

1. **`PeakSym` Negative-Gain Cut Inversion**
   In symmetric parametric EQ (`FilterType = PeakSym`), negative gain ($G < 0$) must evaluate the exact reciprocal of the positive-gain boost transfer function:
   $$H_{\text{cut}}(s, G) = \frac{1}{H_{\text{boost}}(s, |G|)}$$
   Reusing the boost formula directly turns parametric cuts into boosts or asymmetric notches. Implementing exact reciprocal inversion matches `float64` reference responses to machine precision ($< 10^{-14}\text{ dB}$).

2. **`SourceDefinition` `sver >= 1` 16-Byte Padding & $\sqrt{8}\text{ V}$ / Flight-Delay Calibration**
   In binary `SourceDefinition` blocks (`sver >= 1`), two 8-byte `float64` reserved/padding fields (16 bytes total) immediately precede `(MeasuredOnAxisVoltage, MeasuredOnAxisDistance, MeasuredOnAxisGainIndB, env_flags, TempC, HumidityPct, PressureKPa)`. Furthermore:
   - `CompensateOnAxisLevel` (flag bit 0) normalizes measured SPL to $\sqrt{8}\text{ V} \approx 2.828427\text{ V}$ ($1\text{ W}$ into $8\,\Omega$, independent of rated impedance) at $1\text{ m}$, quantized to `0.01 dB`, while preserving the `-200.00 dB` sentinel floor unshifted.
   - `CompensateDelay` (flag bit 1) subtracts acoustic propagation delay $\tau_{\text{flight}} = D / (331.5 + 0.6\,T_{^\circ\text{C}})$ from `delay_s`.
   Omitting the 16-byte padding or normalizing by $\sqrt{Z}$ instead of $\sqrt{8}\text{ V}$ introduces multi-dB driver balance errors and millisecond timing errors on commercial multi-way systems.

3. **2-Bin Local-Unwrap High-Latency FIR Interpolation**
   Linear-phase FIR crossover filters in modern loudspeakers commonly exhibit `5–50 ms` of group delay, causing phase to rotate multiple full $360^\circ$ cycles inside a single fractional-octave smoothing window at high frequencies (`6–20 kHz`). Complex window averaging across those rapidly rotating phasors cancels the high-frequency response by `15–30+ dB`. Evaluating `CLinResponse` half-spectra directly at target frequencies via **2-bin linear-FFT local-unwrap interpolation** (linearly interpolating dB magnitude and locally wrapped phase difference between adjacent FFT bins where $|\Delta\phi| = 2\pi\tau\,\Delta f \ll \pi$) completely eliminates HF phase smearing while remaining immune to stopband global-unwrap slips.

---

## Acknowledgments

- **AFMG Technologies GmbH** — for the public EASE GLL ecosystem documentation and loudspeaker data exchange format specification.
- **[`CWBudde/gll-tools`](https://github.com/CWBudde/gll-tools)** (MIT License) — for prior open-source format research on the `EGLL` container layout and filter structures that informed independent validation of this clean-room Python implementation.

All code in this repository is a clean-room Python implementation authored independently from scratch, and no proprietary loudspeaker binaries, `.gll` files, or third-party DLLs are included or redistributed.

---

## License

MIT License — see [LICENSE](LICENSE).
