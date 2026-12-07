"""Pure-Python Binary EGLL (v3-v6) Parser and Embedded DLL/Resource Extractor.

Parses AFMG EASE `.gll` binary containers directly from raw bytes with zero
heuristics and zero .NET/Mono runtime dependency:
  - Header (magic, format_version 3..6, optional rolling checksum verification, SHA-256)
  - GenSystem metadata and flags
  - Database (all 13 buffers in exact binary layout):
      1. DataFiles (with automatic static PE/DLL inspection)
      2. BoxTypes (SourcePlacements 3D coords/angles, BoxInputConfigs,
         SourceFilterLinks, CaseGeometry bounding box, pivots, weight, opening angles)
      3. Frames
      4. Connectors
      5. Limits
      6. SourceDefinitions (BalloonData with lazy/full BitCompression decode,
         OnAxisSpectrumRaw, OnAxisLevel, Impedance, sqrt(8) V & flight-delay calibration)
      7. Warnings
      8. FilterGroups -> FilterDefinitions -> GenericFilterBank ->
         GenericBaseFilter (FilterKind=0 LogSpectrumFilter [v0 & v1],
         FilterKind=1 IIRFilter [FilterFunction], FilterKind=2 FIRFilter
         [CLinResponse time & frequency domain])
      9. ClusterSetups
     10. Presets
     11. IncludeFiles (with automatic static PE/DLL inspection)
     12. AuthorFiles (with automatic static PE/DLL inspection)
     13. Transformers
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np

from .pe_dotnet_inspector import inspect_pe_bytes, summarize_dll_report


# Scale factors for AFMG fixed-point int16 spectra
LEVEL_SCALE = 0.01   # int16 * 0.01 = dB
PHASE_SCALE = 0.001  # int16 * 0.001 = radians

SYSTEM_TYPE_NAMES = {0: "LineArray", 1: "Cluster", 2: "Loudspeaker"}
DATA_TYPE_NAMES = {0: "HighRes", 1: "ThirdOctave", 2: "Octave"}

# On-disk symmetry codes (ResolutionDescriptor):
#   0=Axial, 1=Quarter, 2=Vertical, 3=Horizontal, 4=None
SYMMETRY_DISK_TO_NAME = {
    0: "Axial",
    1: "Quarter",
    2: "Vertical",
    3: "Horizontal",
    4: "None",
}

FILTER_KIND_NAMES = {0: "LogSpectrum", 1: "FilterIIR", 2: "FilterFIR"}
FILTER_TYPE_NAMES = {
    0: "LowPass",
    1: "HighPass",
    2: "AllPass",
    3: "Peak",
    4: "PeakSym",
    5: "LowShelf",
    6: "HighShelf",
}
FILTER_SHAPE_NAMES = {
    0: "Butterworth",
    1: "LinkwitzRiley",
    2: "Bessel",
    3: "SallenKey",
}
FILTER_ALIGN_NAMES = {
    0: "None",
    1: "Level3dB",
    2: "Level6dB",
    3: "PhaseMatched",
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ByteReader:
    """Fast little-endian binary reader over a bytes buffer."""

    __slots__ = ("data", "pos", "length")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.length = len(data)

    def seek(self, offset: int) -> None:
        if offset < 0:
            offset = 0
        elif offset > self.length:
            offset = self.length
        self.pos = offset

    def remaining(self, limit: int | None = None) -> int:
        end = self.length if limit is None else min(self.length, limit)
        return max(0, end - self.pos)

    def read_bytes(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.length:
            raise EOFError(f"read_bytes({n}) at {self.pos}/{self.length}")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def read_u8(self) -> int:
        if self.pos + 1 > self.length:
            raise EOFError("read_u8")
        v = self.data[self.pos]
        self.pos += 1
        return v

    def read_i16(self) -> int:
        if self.pos + 2 > self.length:
            raise EOFError("read_i16")
        v = struct.unpack_from("<h", self.data, self.pos)[0]
        self.pos += 2
        return v

    def read_u16(self) -> int:
        if self.pos + 2 > self.length:
            raise EOFError("read_u16")
        v = struct.unpack_from("<H", self.data, self.pos)[0]
        self.pos += 2
        return v

    def read_i32(self) -> int:
        if self.pos + 4 > self.length:
            raise EOFError("read_i32")
        v = struct.unpack_from("<i", self.data, self.pos)[0]
        self.pos += 4
        return v

    def read_f64(self) -> float:
        if self.pos + 8 > self.length:
            raise EOFError("read_f64")
        v = struct.unpack_from("<d", self.data, self.pos)[0]
        self.pos += 8
        return v

    def read_string(self) -> str:
        n = self.read_u16()
        if n == 0:
            return ""
        raw = self.read_bytes(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("cp1252", errors="replace")

    def read_vec3(self) -> tuple[float, float, float]:
        if self.pos + 24 > self.length:
            raise EOFError("read_vec3")
        vals = struct.unpack_from("<3d", self.data, self.pos)
        self.pos += 24
        return (vals[0], vals[1], vals[2])

    def read_f64_array(self, count: int) -> np.ndarray:
        nbytes = count * 8
        if count < 0 or self.pos + nbytes > self.length:
            raise EOFError(f"read_f64_array({count}) at {self.pos}/{self.length}")
        arr = np.frombuffer(self.data, dtype="<f8", count=count, offset=self.pos).copy()
        self.pos += nbytes
        return arr

    def read_i16_array(self, count: int) -> np.ndarray:
        nbytes = count * 2
        if count < 0 or self.pos + nbytes > self.length:
            raise EOFError(f"read_i16_array({count}) at {self.pos}/{self.length}")
        arr = np.frombuffer(self.data, dtype="<i2", count=count, offset=self.pos).copy()
        self.pos += nbytes
        return arr

    def skip_block(self, max_offset: int) -> bool:
        if self.pos + 4 > max_offset:
            return False
        bsize = self.read_i32()
        if bsize <= 0:
            return False
        end = min(self.pos + bsize - 4, max_offset)
        self.seek(end)
        return True


def decompress_bit_array(
    compressed_bytes: bytes,
    n_samples: int,
    differentiated: bool = True,
    fixed_step_size: int = 8,
) -> np.ndarray:
    """Exact AFMG BitCompression LSB-first 4-bit-depth group-of-8 delta decoder -> int16 ndarray."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.int16)
    bits = int.from_bytes(compressed_bytes, "little")
    out = [0] * n_samples
    idx = 0
    while idx < n_samples:
        group_size = fixed_step_size if (idx + fixed_step_size <= n_samples) else (n_samples - idx)
        bit_depth = (bits & 0xF) + 1
        bits >>= 4
        mask = (1 << bit_depth) - 1
        sign_thresh = 1 << (bit_depth - 1)
        wrap = 1 << bit_depth
        for _ in range(group_size):
            val = bits & mask
            bits >>= bit_depth
            if val >= sign_thresh:
                val -= wrap
            out[idx] = val
            idx += 1
    arr = np.asarray(out, dtype=np.int16)
    if differentiated:
        # 16-bit two's-complement cumulative sum matching AFMG BitCompression
        arr = np.cumsum(arr, dtype=np.int16)
    return arr


def calculate_egll_checksum(data: bytes, start: int, end: int) -> bytes:
    """Compute the EGLL v4+ 4-byte rolling XOR checksum over data[start:end]."""
    c0 = c1 = c2 = 0
    for b in data[start:end]:
        c0 = (b ^ (123 + c0)) & 0xFF
        c1 = ((11 * b) ^ (1433 + c1)) & 0xFF
        c2 = ((3 * b) ^ (13 + c2)) & 0xFF
    c3 = ((c0 + c1 + c2) ^ 0x37) & 0xFF
    return bytes((c0, c1, c2, c3))


def verify_egll_checksum(data: bytes, start: int, end: int, expected: bytes) -> bool:
    """Verify EGLL v4+ 4-byte rolling XOR checksum."""
    return calculate_egll_checksum(data, start, end) == expected


@dataclass
class LogSpectrumDef:
    bands_per_octave: int
    lowest_freq_hz: float
    num_bands: int

    def frequencies(self) -> np.ndarray:
        if self.num_bands <= 0 or self.bands_per_octave <= 0 or self.lowest_freq_hz <= 0:
            return np.zeros(0, dtype=np.float64)
        idx = np.arange(self.num_bands, dtype=np.float64)
        return self.lowest_freq_hz * (2.0 ** (idx / float(self.bands_per_octave)))


@dataclass
class TransferFunction:
    definition: LogSpectrumDef
    level_db: np.ndarray   # float64
    phase_rad: np.ndarray  # float64
    delay_s: float = 0.0


@dataclass
class ResolutionDescriptor:
    symmetry_code: int     # on-disk: 0=Axial, 1=Quarter, 2=Vertical, 3=Horizontal, 4=None
    symmetry_name: str
    front_half_only: bool
    meridian_step_deg: float
    parallel_step_deg: float

    @property
    def mer_count(self) -> int:
        if self.symmetry_code == 0 or self.meridian_step_deg <= 0:
            return 1
        if self.symmetry_code == 1:  # Quarter: 0..90
            return int(round(90.0 / self.meridian_step_deg)) + 1
        if self.symmetry_code in (2, 3):  # Vertical or Horizontal: 0..180
            return int(round(180.0 / self.meridian_step_deg)) + 1
        return int(round(360.0 / self.meridian_step_deg))

    @property
    def par_count(self) -> int:
        if self.parallel_step_deg <= 0:
            return 1
        span = 90.0 if self.front_half_only else 180.0
        return int(round(span / self.parallel_step_deg)) + 1

    def response_index(self, mer_idx: int, par_idx: int) -> int:
        """Exact AFMG pole-deduplicated meridian-major flat index."""
        pc = self.par_count
        last_par = pc - 1
        if par_idx == 0 or (par_idx == last_par and not self.front_half_only):
            return par_idx
        if mer_idx == 0:
            return par_idx
        skipped = 1 if self.front_half_only else 2
        pts_per_mer = pc - skipped
        return pc + (mer_idx - 1) * pts_per_mer + (par_idx - 1)

    def map_meridian_deg(self, mer_deg: float) -> float:
        m = mer_deg % 360.0
        sc = self.symmetry_code
        if sc == 0:  # Axial
            return 0.0
        if sc == 1:  # Quarter
            if m >= 270.0:
                return 360.0 - m
            if m >= 180.0:
                return m - 180.0
            if m >= 90.0:
                return 180.0 - m
            return m
        if sc == 2:  # Vertical (0..180 stored, mirror 180..360 -> 360-m)
            return (360.0 - m) if m >= 180.0 else m
        if sc == 3:  # Horizontal (offset by -90, then mirror)
            m2 = m - 90.0
            if m2 < 0.0:
                return -m2
            if m2 >= 180.0:
                return 360.0 - m2
            return m2
        return m


@dataclass
class BalloonData:
    flags: int
    resolution: ResolutionDescriptor
    response_count: int
    response_version: int  # 0=CLogSpectrumLP, 1=TransferFunctionLsPs
    responses_offset: int
    responses_end_offset: int
    # Populated on load: dense [response_count, n_bands] arrays for fast sampling
    definition: LogSpectrumDef | None = None
    levels_db: np.ndarray | None = None   # (response_count, n_bands) float32
    phases_rad: np.ndarray | None = None  # (response_count, n_bands) float32
    delays_s: np.ndarray | None = None    # (response_count,) float64


@dataclass
class SourceDefinition:
    key: str
    label: str
    company_label: str
    description: str
    nominal_bw_from_hz: float
    nominal_bw_to_hz: float
    data_type: int
    data_type_name: str
    balloon: BalloonData | None = None
    on_axis_ref_level_db: float = 94.0
    on_axis_raw: TransferFunction | None = None
    rated_impedance_ohm: float = 8.0
    measured_voltage_v: float = 2.8284271247461903
    measured_distance_m: float = 1.0
    measured_gain_db: float = 0.0
    compensate_on_axis_level: bool = False
    compensate_delay: bool = False
    temperature_c: float = 25.0
    humidity_pct: float = 60.0
    pressure_kpa: float = 101.325
    rated_h_angle_deg: float = 0.0
    rated_v_angle_deg: float = 0.0
    vcheck: int = 0
    sver: int = 0

    def get_on_axis_spectrum(self) -> TransferFunction | None:
        """Return calibrated on-axis spectrum matching AFMG SourceDefinition.GetOnAxisSpectrum()."""
        if self.on_axis_raw is None:
            return None
        lvl = self.on_axis_raw.level_db.copy()
        phs = self.on_axis_raw.phase_rad.copy()
        delay_s = float(self.on_axis_raw.delay_s)

        if self.compensate_on_axis_level:
            v = self.measured_voltage_v if self.measured_voltage_v > 0 else math.sqrt(8.0)
            d = self.measured_distance_m if self.measured_distance_m > 0 else 1.0
            delta_db = self.measured_gain_db + 20.0 * math.log10(d) + 20.0 * math.log10(math.sqrt(8.0) / v)
            # AFMG applies delta in TransferFunctionLsPs (0.01 dB quantized, -200.0 dB floor)
            lvl = np.where(lvl <= -199.99, lvl, np.maximum(np.round((lvl + delta_db) * 100.0) / 100.0, -200.0))

        if self.compensate_delay and self.measured_distance_m > 0:
            # Acoustic flight delay at measured air temperature
            t_c = self.temperature_c if (-50.0 <= self.temperature_c <= 80.0) else 20.0
            c_air = 331.5 + 0.6 * t_c
            delay_s = delay_s - (self.measured_distance_m / c_air)

        return TransferFunction(
            definition=self.on_axis_raw.definition,
            level_db=lvl,
            phase_rad=phs,
            delay_s=delay_s,
        )


@dataclass
class BoxSourcePlacement:
    key: str
    label: str
    source_def_key: str
    position: tuple[float, float, float]    # meters in box-local EASE frame
    angles_rad: tuple[float, float, float]  # (h, v, r) radians


@dataclass
class BoxInput:
    label: str
    rated_impedance_ohm: float
    links: list[tuple[str, str]]  # (source_key, filter_group_key)


@dataclass
class BoxInputConfig:
    key: str
    label: str
    inputs: list[BoxInput]


@dataclass
class BoxType:
    key: str
    label: str
    sources: list[BoxSourcePlacement] = field(default_factory=list)
    input_configs: list[BoxInputConfig] = field(default_factory=list)
    weight_kg: float = 0.0
    next_pivot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reference_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_of_mass: tuple[float, float, float] = (0.0, 0.0, 0.0)
    v_opening_deg: float = 0.0
    h_opening_deg: float = 0.0
    bbox_m: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class IIRParams:
    filter_type: int
    filter_type_name: str
    filter_shape: int
    filter_shape_name: str
    order: int
    freq_crit_hz: float
    alignment: int
    alignment_name: str
    q_factor: float
    parametric_gain_db: float


@dataclass
class FIRData:
    is_time_response: bool
    is_complex: bool
    is_even: bool
    data_irm: np.ndarray
    data_dip: np.ndarray
    sample_rate_hz: float


@dataclass
class FilterStage:
    kind: int
    kind_name: str
    key: str
    label: str
    bypass: bool
    invert_polarity: bool
    gain_db: float
    delay_s: float
    iir: IIRParams | None = None
    fir: FIRData | None = None
    log_spectrum: TransferFunction | None = None


@dataclass
class FilterBank:
    bypass: bool
    invert_polarity: bool
    mute_input: bool
    gain_db: float
    delay_s: float
    filters: list[FilterStage] = field(default_factory=list)


@dataclass
class FilterDefinition:
    key: str
    label: str
    bank: FilterBank | None = None


@dataclass
class FilterGroup:
    key: str
    label: str
    is_overridable: bool = False
    definitions: list[FilterDefinition] = field(default_factory=list)


@dataclass
class EmbeddedFile:
    section: str  # "DataFiles", "IncludeFiles", "AuthorFiles"
    key: str
    label: str
    filename: str
    size: int
    offset: int
    pe_summary: dict[str, Any] | None = None


def _sanitize_filename(name: str, fallback: str) -> str:
    leaf = name.replace("\\", "/").split("/")[-1].strip()
    leaf = _SAFE_NAME_RE.sub("_", leaf).strip("._")
    return leaf or fallback


@dataclass
class ParsedGLL:
    filepath: str
    file_size: int
    sha256: str
    format_version: int
    sub_version: int
    checksum_valid: bool | None
    hash_id_hex: str
    label: str
    version: float
    key: str
    system_type: str
    company: str
    info_text: str
    website: str
    email: str
    db_sub_version: int
    box_types: list[BoxType] = field(default_factory=list)
    source_defs: dict[str, SourceDefinition] = field(default_factory=dict)
    source_def_order: list[str] = field(default_factory=list)
    filter_groups: dict[str, FilterGroup] = field(default_factory=dict)
    filter_group_order: list[str] = field(default_factory=list)
    embedded_files: list[EmbeddedFile] = field(default_factory=list)
    embedded_dlls: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _raw_bytes: bytes = field(default=b"", repr=False)

    def read_embedded_bytes(self, embedded: EmbeddedFile) -> bytes:
        """Return raw bytes for an embedded file entry inside this GLL container."""
        if embedded.size < 0 or embedded.offset < 0 or embedded.offset + embedded.size > len(self._raw_bytes):
            raise ValueError(
                f"Embedded file {embedded.filename!r} slice [{embedded.offset}:{embedded.offset + embedded.size}] "
                f"out of bounds for buffer length {len(self._raw_bytes)}"
            )
        return self._raw_bytes[embedded.offset : embedded.offset + embedded.size]

    def extract_embedded_files(
        self,
        output_dir: str | Path,
        *,
        sections: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Safely extract embedded files (DataFiles/IncludeFiles/AuthorFiles) to output_dir."""
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        extracted: list[dict[str, Any]] = []
        used_paths: set[Path] = set()

        for idx, ef in enumerate(self.embedded_files):
            if sections is not None and ef.section not in sections:
                continue
            raw = self.read_embedded_bytes(ef)
            sec_dir = root / _sanitize_filename(ef.section, "Embedded")
            sec_dir.mkdir(parents=True, exist_ok=True)
            base_name = _sanitize_filename(ef.filename or ef.key or ef.label, f"embedded_{idx:03d}.bin")
            dest = (sec_dir / base_name).resolve()
            if not dest.is_relative_to(root):
                raise ValueError(f"Refusing to write outside target directory: {dest}")
            if dest in used_paths:
                stem = dest.stem
                suffix = dest.suffix
                counter = 1
                while dest in used_paths:
                    dest = (sec_dir / f"{stem}_{counter}{suffix}").resolve()
                    counter += 1
            used_paths.add(dest)
            dest.write_bytes(raw)
            extracted.append(
                {
                    "section": ef.section,
                    "filename": ef.filename,
                    "key": ef.key,
                    "output_path": str(dest),
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "is_pe": ef.pe_summary is not None,
                    "pe_summary": ef.pe_summary,
                }
            )
        return extracted

    def load_balloon(self, source_key: str) -> BalloonData | None:
        sd = self.source_defs.get(source_key)
        if sd is None or sd.balloon is None:
            return None
        bd = sd.balloon
        if bd.levels_db is not None:
            return bd
        if bd.response_count <= 0 or bd.responses_offset <= 0:
            return bd
        br = ByteReader(self._raw_bytes)
        br.seek(bd.responses_offset)
        levels_list: list[np.ndarray] = []
        phases_list: list[np.ndarray] = []
        delays = np.zeros(bd.response_count, dtype=np.float64)
        first_def: LogSpectrumDef | None = None
        for i in range(bd.response_count):
            if br.pos >= bd.responses_end_offset:
                break
            tf = _parse_clog_spectrum_lp(br) if bd.response_version == 0 else _parse_tf_lsps(br)
            if first_def is None:
                first_def = tf.definition
            levels_list.append(tf.level_db)
            phases_list.append(tf.phase_rad)
            delays[i] = tf.delay_s
        if levels_list and first_def is not None:
            n_b = first_def.num_bands
            n_r = len(levels_list)
            lvl_mat = np.zeros((n_r, n_b), dtype=np.float32)
            phs_mat = np.zeros((n_r, n_b), dtype=np.float32)
            for i, (lv, ph) in enumerate(zip(levels_list, phases_list)):
                m = min(n_b, lv.size)
                lvl_mat[i, :m] = lv[:m]
                mp = min(n_b, ph.size)
                phs_mat[i, :mp] = ph[:mp]
            bd.definition = first_def
            bd.levels_db = lvl_mat
            bd.phases_rad = phs_mat
            bd.delays_s = delays[:n_r]
        return bd


def _parse_log_spectrum_def(br: ByteReader) -> LogSpectrumDef:
    bpo = br.read_i32()
    f0 = br.read_f64()
    nb = br.read_i32()
    return LogSpectrumDef(bands_per_octave=bpo, lowest_freq_hz=f0, num_bands=nb)


def _parse_record(br: ByteReader) -> np.ndarray:
    bsize = br.read_i32()
    if bsize <= 0:
        raise ValueError(f"invalid record block size {bsize}")
    end = br.pos + bsize - 4
    vcheck = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        raise ValueError(f"unsupported record vcheck {vcheck}")
    _sver = br.read_i16()
    comp_type = br.read_i32()
    elem_count = br.read_i32()
    if comp_type == 0:
        data = br.read_i16_array(elem_count)
    elif comp_type == 1:
        comp_len = br.read_i32()
        comp_bytes = br.read_bytes(comp_len * 2)
        data = decompress_bit_array(comp_bytes, elem_count, differentiated=True, fixed_step_size=8)
    else:
        br.seek(end)
        raise ValueError(f"unknown record compressionType {comp_type}")
    br.seek(end)
    return data


def _parse_complex_sequence(br: ByteReader) -> tuple[np.ndarray, np.ndarray]:
    bsize = br.read_i32()
    if bsize <= 0:
        raise ValueError(f"invalid ComplexSequence block size {bsize}")
    end = br.pos + bsize - 4
    vcheck = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        raise ValueError(f"unsupported ComplexSequence vcheck {vcheck}")
    _sver = br.read_i16()
    lvl = _parse_record(br)
    phs = _parse_record(br)
    br.seek(end)
    return lvl, phs


def _parse_tf_lsps(br: ByteReader) -> TransferFunction:
    bsize = br.read_i32()
    if bsize <= 0:
        raise ValueError(f"invalid TransferFunctionLsPs block size {bsize}")
    end = br.pos + bsize - 4
    vcheck = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        raise ValueError(f"unsupported TransferFunctionLsPs vcheck {vcheck}")
    _sver = br.read_i16()
    defn = _parse_log_spectrum_def(br)
    lvl_i16, phs_i16 = _parse_complex_sequence(br)
    delay_s = br.read_f64() if br.pos + 8 <= end else 0.0
    br.seek(end)
    return TransferFunction(
        definition=defn,
        level_db=lvl_i16.astype(np.float64) * LEVEL_SCALE,
        phase_rad=phs_i16.astype(np.float64) * PHASE_SCALE,
        delay_s=delay_s,
    )


def _parse_clog_spectrum_lp(br: ByteReader) -> TransferFunction:
    bsize = br.read_i32()
    if bsize <= 0:
        raise ValueError(f"invalid CLogSpectrumLP block size {bsize}")
    end = br.pos + bsize - 4
    vcheck = br.read_i16()
    if vcheck < 0 or vcheck > 1:
        br.seek(end)
        raise ValueError(f"unsupported CLogSpectrumLP vcheck {vcheck}")
    _sver = br.read_i16()
    defn = _parse_log_spectrum_def(br)
    comp_type = br.read_i32()
    if comp_type == 0:
        lc = br.read_i32()
        lvl_i16 = br.read_i16_array(lc)
        pc = br.read_i32()
        phs_i16 = br.read_i16_array(pc)
    elif comp_type == 1:
        lc = br.read_i32()
        cl = br.read_i32()
        lvl_i16 = decompress_bit_array(br.read_bytes(cl * 2), lc, differentiated=True, fixed_step_size=8)
        pc = br.read_i32()
        cp = br.read_i32()
        phs_i16 = decompress_bit_array(br.read_bytes(cp * 2), pc, differentiated=True, fixed_step_size=8)
    else:
        br.seek(end)
        raise ValueError(f"unknown CLogSpectrumLP compression {comp_type}")
    delay_s = br.read_f64() if br.pos + 8 <= end else 0.0
    br.seek(end)
    return TransferFunction(
        definition=defn,
        level_db=lvl_i16.astype(np.float64) * LEVEL_SCALE,
        phase_rad=phs_i16.astype(np.float64) * PHASE_SCALE,
        delay_s=delay_s,
    )


def _parse_resolution_descriptor(br: ByteReader) -> ResolutionDescriptor:
    bsize = br.read_i32()
    end = br.pos + bsize - 4
    vcheck = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        raise ValueError(f"unsupported ResolutionDescriptor vcheck {vcheck}")
    _sver = br.read_i16()
    sym_code = br.read_i32()
    front_half = br.read_i32() != 0
    mer_step = br.read_f64()
    par_step = br.read_f64()
    br.seek(end)
    return ResolutionDescriptor(
        symmetry_code=sym_code,
        symmetry_name=SYMMETRY_DISK_TO_NAME.get(sym_code, f"Unknown({sym_code})"),
        front_half_only=front_half,
        meridian_step_deg=mer_step,
        parallel_step_deg=par_step,
    )


def _parse_balloon_data(br: ByteReader, max_offset: int) -> BalloonData | None:
    if br.pos + 4 > max_offset:
        return None
    bsize = br.read_i32()
    if bsize <= 0:
        return None
    end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    if vcheck < 0 or vcheck > 1:
        br.seek(end)
        return None
    _sver = br.read_i16()
    flags = br.read_i32()
    res = _parse_resolution_descriptor(br)
    resp_count = br.read_i32()
    resp_off = br.pos
    br.seek(end)
    return BalloonData(
        flags=flags,
        resolution=res,
        response_count=resp_count,
        response_version=vcheck,
        responses_offset=resp_off,
        responses_end_offset=end,
    )


def _parse_data_files_unwrapped(br: ByteReader, max_offset: int, section: str) -> list[EmbeddedFile]:
    out: list[EmbeddedFile] = []
    if br.pos + 4 > max_offset:
        return out
    count = br.read_i32()
    if count <= 0 or count > 10000:
        return out
    for _ in range(count):
        if br.pos + 4 > max_offset:
            break
        esize = br.read_i32()
        if esize <= 0:
            break
        end = min(br.pos + esize - 4, max_offset)
        _unk = br.read_i32()
        fname = br.read_string()
        dsize = br.read_i32()
        doff = br.pos
        pe_sum = None
        if dsize >= 64 and doff + dsize <= len(br.data) and br.data[doff : doff + 2] == b"MZ":
            pe_sum = summarize_dll_report(inspect_pe_bytes(br.data[doff : doff + dsize], label=fname))
        out.append(
            EmbeddedFile(
                section=section,
                key=fname,
                label=fname,
                filename=fname,
                size=dsize,
                offset=doff,
                pe_summary=pe_sum,
            )
        )
        br.seek(end)
    return out


def _parse_data_files_wrapped(br: ByteReader, max_offset: int, section: str) -> list[EmbeddedFile]:
    out: list[EmbeddedFile] = []
    if br.pos + 4 > max_offset:
        return out
    bsize = br.read_i32()
    if bsize <= 0:
        return out
    end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck == 0:
        out = _parse_data_files_unwrapped(br, end, section)
    br.seek(end)
    return out


def _parse_include_files(br: ByteReader, max_offset: int) -> list[EmbeddedFile]:
    out: list[EmbeddedFile] = []
    if br.pos + 4 > max_offset:
        return out
    bsize = br.read_i32()
    if bsize <= 0:
        return out
    buf_end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(buf_end)
        return out
    count = br.read_i32()
    for _ in range(max(0, min(count, 10000))):
        if br.pos + 4 > buf_end:
            break
        isize = br.read_i32()
        if isize <= 0:
            break
        iend = min(br.pos + isize - 4, buf_end)
        ivc = br.read_i16()
        _isv = br.read_i16()
        if ivc == 0:
            lbl = br.read_string()
            key = br.read_string()
            fname = br.read_string()
            dsize = br.read_i32()
            doff = br.pos
            pe_sum = None
            if dsize >= 64 and doff + dsize <= len(br.data) and br.data[doff : doff + 2] == b"MZ":
                pe_sum = summarize_dll_report(inspect_pe_bytes(br.data[doff : doff + dsize], label=fname))
            out.append(
                EmbeddedFile(
                    section="IncludeFiles",
                    key=key,
                    label=lbl,
                    filename=fname,
                    size=dsize,
                    offset=doff,
                    pe_summary=pe_sum,
                )
            )
        br.seek(iend)
    br.seek(buf_end)
    return out


def _parse_box_sources(br: ByteReader, max_offset: int) -> list[BoxSourcePlacement]:
    out: list[BoxSourcePlacement] = []
    if br.pos + 4 > max_offset:
        return out
    bsize = br.read_i32()
    if bsize <= 0:
        return out
    buf_end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(buf_end)
        return out
    count = br.read_i32()
    for _ in range(max(0, min(count, 1000))):
        if br.pos + 4 > buf_end:
            break
        isize = br.read_i32()
        if isize <= 0:
            break
        iend = min(br.pos + isize - 4, buf_end)
        ivc = br.read_i16()
        _isv = br.read_i16()
        if ivc == 0:
            sdef_key = br.read_string()
            pos = br.read_vec3()
            ang = br.read_vec3()
            lbl = br.read_string()
            key = br.read_string()
            out.append(BoxSourcePlacement(key=key, label=lbl, source_def_key=sdef_key, position=pos, angles_rad=ang))
        br.seek(iend)
    br.seek(buf_end)
    return out


def _parse_box_input_configs(br: ByteReader, max_offset: int) -> list[BoxInputConfig]:
    out: list[BoxInputConfig] = []
    if br.pos + 4 > max_offset:
        return out
    bsize = br.read_i32()
    if bsize <= 0:
        return out
    buf_end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(buf_end)
        return out
    count = br.read_i32()
    for _ in range(max(0, min(count, 1000))):
        if br.pos + 4 > buf_end:
            break
        csize = br.read_i32()
        if csize <= 0:
            break
        cend = min(br.pos + csize - 4, buf_end)
        cvc = br.read_i16()
        _csv = br.read_i16()
        if cvc == 0:
            clbl = br.read_string()
            ckey = br.read_string()
            inputs: list[BoxInput] = []
            if br.pos + 4 <= cend:
                ibsize = br.read_i32()
                if ibsize > 0:
                    ibend = min(br.pos + ibsize - 4, cend)
                    ivc = br.read_i16()
                    _isv = br.read_i16()
                    if ivc == 0:
                        icnt = br.read_i32()
                        for _ in range(max(0, min(icnt, 1000))):
                            if br.pos + 4 > ibend:
                                break
                            insize = br.read_i32()
                            if insize <= 0:
                                break
                            inend = min(br.pos + insize - 4, ibend)
                            invc = br.read_i16()
                            insv = br.read_i16()
                            if invc == 0:
                                inlbl = br.read_string()
                                lcnt = br.read_i32()
                                links = []
                                for _ in range(max(0, min(lcnt, 1000))):
                                    s_key = br.read_string()
                                    fg_key = br.read_string()
                                    links.append((s_key, fg_key))
                                imp = br.read_f64() if (insv >= 1 and br.pos + 8 <= inend) else 8.0
                                inputs.append(BoxInput(label=inlbl, rated_impedance_ohm=imp, links=links))
                            br.seek(inend)
                    br.seek(ibend)
            out.append(BoxInputConfig(key=ckey, label=clbl, inputs=inputs))
        br.seek(cend)
    br.seek(buf_end)
    return out


def _parse_case_geometry_bbox(br: ByteReader, max_offset: int) -> tuple[float, float, float]:
    """Parse CaseGeometry enough to extract the 3D bounding box (width, depth, height)."""
    if br.pos + 4 > max_offset:
        return (0.0, 0.0, 0.0)
    bsize = br.read_i32()
    if bsize <= 0:
        return (0.0, 0.0, 0.0)
    end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        return (0.0, 0.0, 0.0)
    is_sym = br.read_i32() != 0
    sym_axis = br.read_f64()
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    if br.pos + 4 <= end:
        vbsize = br.read_i32()
        if vbsize > 0:
            vbend = min(br.pos + vbsize - 4, end)
            vvc = br.read_i16()
            _vsv = br.read_i16()
            if vvc == 0:
                vcnt = br.read_i32()
                for _ in range(max(0, min(vcnt, 50000))):
                    if br.pos + 4 > vbend:
                        break
                    vsize = br.read_i32()
                    if vsize <= 0:
                        break
                    vend = min(br.pos + vsize - 4, vbend)
                    ivc = br.read_i16()
                    _isv = br.read_i16()
                    if ivc == 0:
                        _col = br.read_i32()
                        vx, vy, vz = br.read_vec3()
                        xs.append(vx)
                        ys.append(vy)
                        zs.append(vz)
                        if is_sym:
                            xs.append(2.0 * sym_axis - vx)
                    br.seek(vend)
            br.seek(vbend)
    br.seek(end)
    if not xs:
        return (0.0, 0.0, 0.0)
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def _parse_box_types(br: ByteReader, max_offset: int) -> list[BoxType]:
    out: list[BoxType] = []
    if br.pos + 4 > max_offset:
        return out
    bsize = br.read_i32()
    if bsize <= 0:
        return out
    buf_end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(buf_end)
        return out
    count = br.read_i32()
    for _ in range(max(0, min(count, 2000))):
        if br.pos + 4 > buf_end:
            break
        isize = br.read_i32()
        if isize <= 0:
            break
        iend = min(br.pos + isize - 4, buf_end)
        ivc = br.read_i16()
        isv = br.read_i16()
        if ivc == 0:
            lbl = br.read_string()
            key = br.read_string()
            srcs = _parse_box_sources(br, iend)
            icfgs = _parse_box_input_configs(br, iend)
            bbox = _parse_case_geometry_bbox(br, iend)
            npiv = br.read_vec3() if br.pos + 24 <= iend else (0.0, 0.0, 0.0)
            refp = br.read_vec3() if br.pos + 24 <= iend else (0.0, 0.0, 0.0)
            com = br.read_vec3() if br.pos + 24 <= iend else (0.0, 0.0, 0.0)
            weight = br.read_f64() if br.pos + 8 <= iend else 0.0
            v_open = br.read_f64() if (isv >= 1 and br.pos + 8 <= iend) else 0.0
            h_open = br.read_f64() if (isv >= 1 and br.pos + 8 <= iend) else 0.0
            out.append(
                BoxType(
                    key=key,
                    label=lbl,
                    sources=srcs,
                    input_configs=icfgs,
                    weight_kg=weight,
                    next_pivot=npiv,
                    reference_point=refp,
                    center_of_mass=com,
                    v_opening_deg=v_open,
                    h_opening_deg=h_open,
                    bbox_m=bbox,
                )
            )
        br.seek(iend)
    br.seek(buf_end)
    return out


def _parse_source_definitions(br: ByteReader, max_offset: int, warnings: list[str]) -> list[SourceDefinition]:
    out: list[SourceDefinition] = []
    if br.pos + 4 > max_offset:
        return out
    bsize = br.read_i32()
    if bsize <= 0:
        return out
    buf_end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(buf_end)
        return out
    count = br.read_i32()
    for idx in range(max(0, min(count, 2000))):
        if br.pos + 4 > buf_end:
            break
        item_size = br.read_i32()
        if item_size <= 0:
            break
        item_end = min(br.pos + item_size - 4, buf_end)
        ivc = br.read_i16()
        _isv = br.read_i16()
        if ivc != 0:
            br.seek(item_end)
            continue
        item_key = br.read_string()

        if br.pos + 4 > item_end:
            br.seek(item_end)
            continue
        dsize = br.read_i32()
        if dsize <= 0:
            br.seek(item_end)
            continue
        dend = min(br.pos + dsize - 4, item_end)
        dvc = br.read_i16()
        dsv = br.read_i16()
        if dvc < 0 or dvc > 5:
            warnings.append(f"SourceDefinition[{idx}] key={item_key!r}: unsupported vcheck={dvc}")
            br.seek(item_end)
            continue

        lbl = br.read_string()
        comp = br.read_string()
        desc = br.read_string()
        bw_from = br.read_f64()
        bw_to = br.read_f64()
        dtype = br.read_i32()

        sd = SourceDefinition(
            key=item_key,
            label=lbl,
            company_label=comp,
            description=desc,
            nominal_bw_from_hz=bw_from,
            nominal_bw_to_hz=bw_to,
            data_type=dtype,
            data_type_name=DATA_TYPE_NAMES.get(dtype, f"Unknown({dtype})"),
            vcheck=dvc,
            sver=dsv,
        )

        # BalloonData
        try:
            sd.balloon = _parse_balloon_data(br, dend)
        except Exception as exc:
            warnings.append(f"SourceDefinition[{item_key}] balloon parse error: {exc}")

        # On-axis spectrum section
        try:
            if br.pos + 12 <= dend:
                oa_flags = br.read_i32()
                sd.on_axis_ref_level_db = br.read_f64()
                if oa_flags & 1:
                    br.skip_block(dend)  # optional CLinResponse reference file
                if br.pos + 4 <= dend:
                    sd.on_axis_raw = _parse_clog_spectrum_lp(br) if dvc < 4 else _parse_tf_lsps(br)
        except Exception as exc:
            warnings.append(f"SourceDefinition[{item_key}] on-axis parse error: {exc}")

        # Impedance + BroadbandMaxVolts + sver>=1 16-byte padding + measurement/env calibration tail
        try:
            if br.pos + 12 <= dend:
                imp_flags = br.read_i32()
                sd.rated_impedance_ohm = br.read_f64()
                if imp_flags & 1:
                    br.skip_block(dend)  # optional ImpedanceFile
                if br.pos + 4 <= dend:
                    br.skip_block(dend)  # Impedance TransferFunctionMfPi / CLogSpectrumMP
                if br.pos + 4 <= dend:
                    br.skip_block(dend)  # BroadbandMaxVolts
                if dsv >= 1 and br.pos + 16 <= dend:
                    _sver1_pad0 = br.read_f64()
                    _sver1_pad1 = br.read_f64()
                if dsv >= 2 and br.pos + 24 <= dend:
                    sd.measured_voltage_v = br.read_f64()
                    sd.measured_distance_m = br.read_f64()
                    sd.measured_gain_db = br.read_f64()
                if dsv >= 3 and br.pos + 28 <= dend:
                    env_flags = br.read_i32()
                    sd.compensate_on_axis_level = bool(env_flags & 1)
                    sd.compensate_delay = bool(env_flags & 2)
                    sd.temperature_c = br.read_f64()
                    sd.humidity_pct = br.read_f64()
                    sd.pressure_kpa = br.read_f64()
        except Exception:
            pass

        out.append(sd)
        br.seek(item_end)
    br.seek(buf_end)
    return out


def _parse_filter_base(br: ByteReader, max_offset: int) -> tuple[bool, bool, float, float, str, str]:
    bsize = br.read_i32()
    end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        return (False, False, 0.0, 0.0, "", "")
    _res = br.read_i32()
    bypass = br.read_i32() != 0
    inv_pol = br.read_i32() != 0
    gain = br.read_f64()
    delay = br.read_f64()
    lbl = br.read_string()
    key = br.read_string()
    br.seek(end)
    return (bypass, inv_pol, gain, delay, lbl, key)


def _parse_filter_function(br: ByteReader, max_offset: int) -> IIRParams | None:
    if br.pos + 4 > max_offset:
        return None
    bsize = br.read_i32()
    if bsize <= 0:
        return None
    end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        return None
    ftype = br.read_i32()
    fshape = br.read_i32()
    order = br.read_i32()
    fc = br.read_f64()
    align = br.read_i32()
    _res = br.read_f64()
    qf = br.read_f64()
    pgain = br.read_f64()
    br.seek(end)
    return IIRParams(
        filter_type=ftype,
        filter_type_name=FILTER_TYPE_NAMES.get(ftype, f"Unknown({ftype})"),
        filter_shape=fshape,
        filter_shape_name=FILTER_SHAPE_NAMES.get(fshape, f"Unknown({fshape})"),
        order=order,
        freq_crit_hz=fc,
        alignment=align,
        alignment_name=FILTER_ALIGN_NAMES.get(align, f"Unknown({align})"),
        q_factor=qf,
        parametric_gain_db=pgain,
    )


def _parse_clin_response(br: ByteReader, max_offset: int) -> FIRData | None:
    if br.pos + 4 > max_offset:
        return None
    bsize = br.read_i32()
    if bsize <= 0:
        return None
    end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        return None
    flags = br.read_i32()
    is_time = bool(flags & 1)
    is_complex = bool(flags & 2)
    is_even = bool(flags & 4)
    irm_len = br.read_i32()
    irm = br.read_f64_array(irm_len) if (0 < irm_len < 2_000_000) else np.zeros(0, dtype=np.float64)
    dip_len = br.read_i32()
    dip = br.read_f64_array(dip_len) if (0 < dip_len < 2_000_000) else np.zeros(0, dtype=np.float64)
    sr = br.read_f64() if br.pos + 8 <= end else 48000.0
    br.seek(end)
    return FIRData(
        is_time_response=is_time,
        is_complex=is_complex,
        is_even=is_even,
        data_irm=irm,
        data_dip=dip,
        sample_rate_hz=sr,
    )


def _parse_filter_bank(br: ByteReader, max_offset: int) -> FilterBank | None:
    if br.pos + 4 > max_offset:
        return None
    bsize = br.read_i32()
    if bsize <= 0:
        return None
    end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    sver = br.read_i16()
    if vcheck != 0:
        br.seek(end)
        return None
    _res = br.read_i32()
    bypass = br.read_i32() != 0
    inv_pol = br.read_i32() != 0
    gain = br.read_f64()
    delay = br.read_f64()

    stages: list[FilterStage] = []
    if br.pos + 4 <= end:
        fbsize = br.read_i32()
        if fbsize > 0:
            fbend = min(br.pos + fbsize - 4, end)
            fvc = br.read_i16()
            _fsv = br.read_i16()
            if fvc == 0:
                fcnt = br.read_i32()
                for _ in range(max(0, min(fcnt, 1000))):
                    if br.pos + 8 > fbend:
                        break
                    kind = br.read_i32()
                    ssize = br.read_i32()
                    if ssize <= 0:
                        break
                    send = min(br.pos + ssize - 4, fbend)
                    svc = br.read_i16()
                    _ssv = br.read_i16()
                    if (kind == 0 and 0 <= svc <= 1) or (kind in (1, 2) and svc == 0):
                        sbyp, sinv, sgain, sdelay, slbl, skey = _parse_filter_base(br, send)
                        st = FilterStage(
                            kind=kind,
                            kind_name=FILTER_KIND_NAMES.get(kind, f"Unknown({kind})"),
                            key=skey,
                            label=slbl,
                            bypass=sbyp,
                            invert_polarity=sinv,
                            gain_db=sgain,
                            delay_s=sdelay,
                        )
                        if kind == 0:
                            try:
                                st.log_spectrum = _parse_clog_spectrum_lp(br) if svc == 0 else _parse_tf_lsps(br)
                            except Exception:
                                pass
                        elif kind == 1:
                            st.iir = _parse_filter_function(br, send)
                        elif kind == 2:
                            st.fir = _parse_clin_response(br, send)
                        stages.append(st)
                    br.seek(send)
            br.seek(fbend)

    mute_input = (br.read_i32() != 0) if (sver >= 1 and br.pos + 4 <= end) else False
    br.seek(end)
    return FilterBank(
        bypass=bypass,
        invert_polarity=inv_pol,
        mute_input=mute_input,
        gain_db=gain,
        delay_s=delay,
        filters=stages,
    )


def _parse_filter_groups(br: ByteReader, max_offset: int) -> list[FilterGroup]:
    out: list[FilterGroup] = []
    if br.pos + 4 > max_offset:
        return out
    bsize = br.read_i32()
    if bsize <= 0:
        return out
    buf_end = min(br.pos + bsize - 4, max_offset)
    vcheck = br.read_i16()
    _sver = br.read_i16()
    if vcheck != 0:
        br.seek(buf_end)
        return out
    count = br.read_i32()
    for _ in range(max(0, min(count, 2000))):
        if br.pos + 4 > buf_end:
            break
        gsize = br.read_i32()
        if gsize <= 0:
            break
        gend = min(br.pos + gsize - 4, buf_end)
        gvc = br.read_i16()
        gsv = br.read_i16()
        if gvc == 0:
            glbl = br.read_string()
            gkey = br.read_string()
            defs: list[FilterDefinition] = []
            if br.pos + 4 <= gend:
                dbsize = br.read_i32()
                if dbsize > 0:
                    dbend = min(br.pos + dbsize - 4, gend)
                    dvc = br.read_i16()
                    _dsv = br.read_i16()
                    if dvc == 0:
                        dcnt = br.read_i32()
                        for _ in range(max(0, min(dcnt, 1000))):
                            if br.pos + 4 > dbend:
                                break
                            fdsize = br.read_i32()
                            if fdsize <= 0:
                                break
                            fdend = min(br.pos + fdsize - 4, dbend)
                            fdvc = br.read_i16()
                            _fdsv = br.read_i16()
                            if fdvc == 0:
                                flbl = br.read_string()
                                fkey = br.read_string()
                                bank = _parse_filter_bank(br, fdend)
                                defs.append(FilterDefinition(key=fkey, label=flbl, bank=bank))
                            br.seek(fdend)
                    br.seek(dbend)
            is_ovr = bool(br.read_i16() & 1) if (gsv >= 1 and br.pos + 2 <= gend) else False
            out.append(FilterGroup(key=gkey, label=glbl, is_overridable=is_ovr, definitions=defs))
        br.seek(gend)
    br.seek(buf_end)
    return out


def parse_gll_bytes(
    data: bytes,
    filepath: str = "<memory>",
    load_all_balloons: bool = False,
    verify_checksum: bool = False,
) -> ParsedGLL:
    """Parse a raw binary EGLL v3-v6 buffer directly into structured acoustic objects."""
    sha = hashlib.sha256(data).hexdigest()
    br = ByteReader(data)
    warnings: list[str] = []

    magic = br.read_bytes(4)
    if magic != b"EGLL":
        raise ValueError(f"Invalid EGLL magic {magic!r} in {filepath}")
    _reserved = br.read_i32()
    fmt_id = br.read_string()
    if fmt_id != "EASE_GLL":
        raise ValueError(f"Invalid EGLL format ID {fmt_id!r} in {filepath}")
    fmt_ver = br.read_i16()
    if not (3 <= fmt_ver <= 6):
        raise ValueError(f"Unsupported EGLL format version {fmt_ver} in {filepath}")
    sub_ver = br.read_i16()

    checksum_bytes = b""
    if fmt_ver >= 4:
        checksum_bytes = br.read_bytes(4)

    hash_hex = ""
    if fmt_ver >= 6:
        hlen = br.read_i32()
        if 0 <= hlen <= 64:
            hash_hex = br.read_bytes(hlen).hex()

    gs_start = br.pos
    gs_size = br.read_i32()
    if gs_size <= 0:
        raise ValueError(f"Invalid GenSystem block size {gs_size}")
    gs_end = min(br.pos + gs_size - 4, len(data))

    checksum_ok: bool | None = None
    if verify_checksum and fmt_ver >= 4 and len(checksum_bytes) == 4:
        checksum_ok = verify_egll_checksum(data, gs_start, gs_end, checksum_bytes)

    gs_vc = br.read_i16()
    if gs_vc != 0:
        raise ValueError(f"Unsupported GenSystem vcheck {gs_vc}")
    _gs_sv = br.read_i16()
    label = br.read_string()
    version = br.read_f64()
    key = br.read_string()
    sys_type_int = br.read_i32()
    company = br.read_string()
    info_text = br.read_string()
    _copyright = br.read_string()
    _support = br.read_string()
    website = br.read_string()
    email = br.read_string()
    _bg_col = br.read_i32()

    # Database block
    db_size = br.read_i32()
    if db_size <= 0:
        raise ValueError(f"Invalid Database block size {db_size}")
    db_end = min(br.pos + db_size - 4, gs_end)
    db_vc = br.read_i16()
    if db_vc != 0:
        raise ValueError(f"Unsupported Database vcheck {db_vc}")
    db_sv = br.read_i16()
    _db_unk1 = br.read_i32()
    _db_unk2 = br.read_i32()

    # 1. DataFiles (unwrapped)
    embedded_files = _parse_data_files_unwrapped(br, db_end, "DataFiles")
    # 2. BoxTypes
    box_types = _parse_box_types(br, db_end)
    # 3. Frames (skip block)
    br.skip_block(db_end)
    # 4. Connectors (skip block)
    br.skip_block(db_end)
    # 5. Limits (skip block)
    br.skip_block(db_end)
    # 6. SourceDefinitions
    sdefs_list = _parse_source_definitions(br, db_end, warnings)
    # 7. Warnings (skip block)
    br.skip_block(db_end)
    # 8. FilterGroups
    fgroups_list = _parse_filter_groups(br, db_end)
    # 9. ClusterSetups (skip block)
    br.skip_block(db_end)
    # 10. Presets (db_sv >= 1)
    if db_sv >= 1:
        br.skip_block(db_end)
    # 11. IncludeFiles & 12. AuthorFiles (db_sv >= 2)
    if db_sv >= 2:
        embedded_files.extend(_parse_include_files(br, db_end))
        embedded_files.extend(_parse_data_files_wrapped(br, db_end, "AuthorFiles"))
    # 13. Transformers (db_sv >= 3)
    if db_sv >= 3:
        br.skip_block(db_end)

    br.seek(gs_end)

    sdefs = {s.key: s for s in sdefs_list}
    fgroups = {g.key: g for g in fgroups_list}
    embedded_dlls = [ef.pe_summary for ef in embedded_files if ef.pe_summary is not None]

    parsed = ParsedGLL(
        filepath=filepath,
        file_size=len(data),
        sha256=sha,
        format_version=fmt_ver,
        sub_version=sub_ver,
        checksum_valid=checksum_ok,
        hash_id_hex=hash_hex,
        label=label,
        version=version,
        key=key,
        system_type=SYSTEM_TYPE_NAMES.get(sys_type_int, f"Unknown({sys_type_int})"),
        company=company,
        info_text=info_text,
        website=website,
        email=email,
        db_sub_version=db_sv,
        box_types=box_types,
        source_defs=sdefs,
        source_def_order=[s.key for s in sdefs_list],
        filter_groups=fgroups,
        filter_group_order=[g.key for g in fgroups_list],
        embedded_files=embedded_files,
        embedded_dlls=embedded_dlls,
        warnings=warnings,
        _raw_bytes=data,
    )
    if load_all_balloons:
        for sk in parsed.source_def_order:
            parsed.load_balloon(sk)
    return parsed


def parse_gll_file(
    path: str | Path,
    load_all_balloons: bool = False,
    verify_checksum: bool = False,
) -> ParsedGLL:
    """Parse an EGLL v3-v6 `.gll` file from disk."""
    p = Path(path)
    return parse_gll_bytes(
        p.read_bytes(),
        filepath=str(p),
        load_all_balloons=load_all_balloons,
        verify_checksum=verify_checksum,
    )
