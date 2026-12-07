"""IEEE-754 float64 AFMG Filter Evaluator & Coherent 3D Multi-Way Box Engine.

Implements exact float64 acoustic reconstruction for AFMG EASE GLL systems:
  - All AFMG filter kinds:
      * FilterKind=1 IIRFilter (Butterworth, LinkwitzRiley, Bessel, SallenKey;
        LowPass, HighPass, AllPass, Peak, PeakSym [with exact reciprocal cut],
        LowShelf, HighShelf; None, Level3dB, Level6dB, PhaseMatched)
      * FilterKind=2 FIRFilter (CLinResponse frequency-domain half-spectrum via
        2-bin local-unwrap interpolation AND time-domain impulse response via DTFT)
      * FilterKind=0 LogSpectrumFilter (TransferFunctionLsPs / CLogSpectrumLP)
      * Bank-level and stage-level Gain (dB), Delay (s), InvertPolarity, ByPass, MuteInput
  - Exact 3D balloon bilinear interpolation (dB + locally unwrapped physical phase)
  - EASE GLL local frame (-Y front, +X speaker-left, +Z up) and source Euler
    orientation R = rotZ(h) @ rotX(-v) @ rotY(r)
  - Coherent complex multi-way and front/rear cardioid box summation preserving
    residual-phase-first + bulk-delay-after frequency resampling
  - 5 automated physical sanity gates for loudspeaker validation
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .egll_parser import (
    BalloonData,
    BoxInputConfig,
    BoxType,
    FIRData,
    FilterBank,
    FilterStage,
    IIRParams,
    ParsedGLL,
    TransferFunction,
)

# Standard 120-band 1/12-octave logarithmic frequency axis (20 Hz .. ~19.3 kHz)
STANDARD_120_HZ = np.array([20.0 * (2.0 ** (k / 12.0)) for k in range(120)], dtype=np.float64)

# Standard AFMG 241-band 1/24-octave high-res axis (22.097 Hz .. 22,627 Hz)
AFMG_HIGHRES_241_HZ = np.array(
    [1000.0 * (2.0 ** ((i - 132.0) / 24.0)) for i in range(241)], dtype=np.float64
)

# Exact Bessel alignment frequency scale factors (orders 1..8)
_BESSEL_ALIGN_3DB = {
    1: 1.0,
    2: 1.36165412871613,
    3: 1.75567236868121,
    4: 2.11391767490422,
    5: 2.42741070215263,
    6: 2.70339506120292,
    7: 2.95172214703872,
    8: 3.17961723751065,
}
_BESSEL_ALIGN_6DB = {
    1: 1.73205080756888,
    2: 1.97694888987955,
    3: 2.42454770439973,
    4: 2.88602284792378,
    5: 3.32415542718002,
    6: 3.72655755891719,
    7: 4.09207415068004,
    8: 4.42556630305568,
}
_BESSEL_PHASE_MATCHED = {
    1: 1.0000000232051,
    2: 1.73205084237653,
    3: 2.48134247792628,
    4: 3.24037034920393,
    5: 4.00574980621619,
    6: 4.77560085578494,
    7: 5.5487473277673,
    8: 6.32439553519847,
}


# ---------------------------------------------------------------------------
# 1. Exact AFMG Filter Function Evaluators (IEEE-754 float64)
# ---------------------------------------------------------------------------

def _butterworth_coeff(order: int, k: int) -> float:
    num = (1.0 / order) ** (1.0 / order)
    v = 1.0
    for i in range(1, k + 1):
        ang = (i - 1) * math.pi / (2.0 * order)
        v = v * num * math.cos(ang) / math.sin(i * math.pi / (2.0 * order))
    return v


def _butterworth_coeffs(order: int) -> list[float]:
    return [_butterworth_coeff(order, order - i) for i in range(order + 1)]


def _butterworth_norm(order: int, align_scale: float) -> float:
    if order <= 0 or align_scale <= 0 or align_scale >= 1.0:
        return 1.0
    num = math.sqrt(1.0 / align_scale - 1.0)
    num2 = (1.0 / order) ** (1.0 / order)
    num3 = (1.0 / num) ** (1.0 / order)
    return num2 / num3


def _bessel_coeffs(order: int) -> list[float]:
    return [
        math.factorial(2 * order - k)
        / ((2.0 ** (order - k)) * math.factorial(k) * math.factorial(order - k))
        for k in range(order + 1)
    ]


def _sallen_key_coeffs(order: int, q_factor: float) -> list[float]:
    if order <= 1:
        return [1.0, 1.0]
    q = q_factor if q_factor > 0 else 1.0
    return [1.0, 1.0 / q, 1.0]


def _eval_analog_poly(
    coeffs: list[float], freqs: np.ndarray, fc: float, gain: float, invert: bool
) -> np.ndarray:
    ratio = np.maximum(freqs / fc, 1e-9)
    num = (-gain) / ratio if invert else gain * ratio
    s = 1j * num
    base = complex(coeffs[0], 0.0)
    denom = np.full(freqs.shape, base, dtype=np.complex128)
    power = np.ones(freqs.shape, dtype=np.complex128)
    for c in coeffs[1:]:
        power = power * s
        denom = denom + c * power
    return base / denom


def evaluate_iir_function(
    ftype: str,
    shape: str,
    align: str,
    order: int,
    fc_hz: float,
    q_factor: float,
    pgain_db: float,
    freqs: np.ndarray,
) -> np.ndarray:
    """Evaluate AFMG IIR analog prototype transfer function in float64."""
    freqs = np.asarray(freqs, dtype=np.float64)
    if fc_hz <= 0 or not math.isfinite(fc_hz):
        return np.ones(freqs.shape, dtype=np.complex128)
    order = max(1, int(order))

    align_scale = 1.0
    phase_matched = False
    if align == "Level3dB":
        align_scale = 0.5
    elif align == "Level6dB":
        align_scale = 0.25
    elif align == "PhaseMatched":
        phase_matched = True

    num = 1.0
    gain_scale = 1.0
    is_lr = False

    if shape == "Butterworth":
        num = _butterworth_norm(order, align_scale)
        coeffs = _butterworth_coeffs(order)
    elif shape == "Bessel":
        if align_scale == 0.5:
            num = _BESSEL_ALIGN_3DB.get(order, 1.0)
        elif align_scale == 0.25:
            num = _BESSEL_ALIGN_6DB.get(order, 1.0)
        elif phase_matched:
            num = _BESSEL_PHASE_MATCHED.get(order, 1.0)
        coeffs = _bessel_coeffs(order)
    elif shape == "LinkwitzRiley":
        is_lr = True
        gain_scale = 0.5
        ho = max(1, order // 2)
        num = _butterworth_norm(ho, 0.5)
        coeffs = _butterworth_coeffs(ho)
    elif shape == "SallenKey":
        coeffs = _sallen_key_coeffs(order, q_factor)
    else:
        raise ValueError(f"Unsupported IIR FilterShape: {shape}")

    if ftype == "LowPass":
        H = _eval_analog_poly(coeffs, freqs, fc_hz, num, False)
    elif ftype == "HighPass":
        H = _eval_analog_poly(coeffs, freqs, fc_hz, num, True)
    elif ftype == "AllPass":
        a = _eval_analog_poly(coeffs, freqs, fc_hz, num, False)
        b = _eval_analog_poly(coeffs, freqs, fc_hz, -num, False)
        H = a / b
    elif ftype in ("Peak", "PeakSym"):
        a = _eval_analog_poly(coeffs, freqs, fc_hz, num, False)
        b = _eval_analog_poly(coeffs, freqs, fc_hz, num, True)
        bp = 1.0 - (a + b)
        if ftype == "PeakSym" and pgain_db < 0.0:
            # Exact symmetric cut = reciprocal of symmetric boost: H_cut(s, -|G|) = 1 / H_boost(s, |G|)
            g = 10.0 ** (gain_scale * (-pgain_db) / 20.0)
            H = 1.0 / (1.0 + (g - 1.0) * bp)
        else:
            g = 10.0 ** (gain_scale * pgain_db / 20.0)
            H = 1.0 + (g - 1.0) * bp
    elif ftype in ("LowShelf", "HighShelf"):
        a = _eval_analog_poly(coeffs, freqs, fc_hz, num, False)
        b = _eval_analog_poly(coeffs, freqs, fc_hz, num, True)
        g = 10.0 ** (gain_scale * pgain_db / 20.0)
        if ftype == "LowShelf":
            H = (g * a - b) if order == 2 else (g * a + b)
        else:
            H = (-a + g * b) if order == 2 else (a + g * b)
    else:
        raise ValueError(f"Unsupported IIR FilterType: {ftype}")

    if is_lr:
        H = H * H
    return H


def evaluate_iir_params(params: IIRParams, freqs: np.ndarray) -> np.ndarray:
    """Evaluate a parsed IIRParams dataclass over target frequencies."""
    return evaluate_iir_function(
        params.filter_type_name,
        params.filter_shape_name,
        params.alignment_name,
        params.order,
        params.freq_crit_hz,
        params.q_factor,
        params.parametric_gain_db,
        freqs,
    )


def resample_log_complex(
    src_freqs: np.ndarray,
    src_mag_db: np.ndarray,
    src_phase_rad: np.ndarray,
    target_freqs: np.ndarray,
    src_delay_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample (mag_db, residual_phase_rad) onto target_freqs, applying bulk delay AFTER resampling.

    Follows AFMG complex resampling rules:
      - Interpolates dB magnitude vs log2(f) and unwrapped residual phase vs log2(f)
      - Applies bulk delay (-2*pi*f*src_delay_s) AFTER resampling so rapid phase wrapping never aliases
    """
    valid = (src_freqs > 0) & np.isfinite(src_mag_db) & np.isfinite(src_phase_rad)
    f = src_freqs[valid]
    m = src_mag_db[valid]
    p = src_phase_rad[valid]
    if f.size < 2:
        return np.zeros(target_freqs.shape, dtype=np.float64), np.zeros(target_freqs.shape, dtype=np.float64)

    # Exact grid fast-path avoids interpolation rounding when source and target grids match
    if f.size == target_freqs.size and float(np.max(np.abs(f - target_freqs) / np.maximum(f, 1.0))) < 1e-6:
        out_m = m.copy()
        out_p = p.copy()
    else:
        lf_src = np.log2(f)
        lf_tgt = np.log2(np.maximum(target_freqs, 1e-9))
        p_unw = np.unwrap(p)
        out_m = np.interp(lf_tgt, lf_src, m)
        out_p = np.interp(lf_tgt, lf_src, p_unw)

    if src_delay_s != 0.0:
        out_p = out_p - 2.0 * math.pi * target_freqs * src_delay_s
    return out_m, out_p


def evaluate_fir_data(fir: FIRData, freqs: np.ndarray) -> np.ndarray:
    """Evaluate CLinResponse FIR filter (both frequency-domain half-spectrum and time-domain IR)."""
    freqs = np.asarray(freqs, dtype=np.float64)
    sr = fir.sample_rate_hz if fir.sample_rate_hz > 0 else 48000.0
    if fir.data_irm.size == 0:
        return np.ones(freqs.shape, dtype=np.complex128)

    if fir.is_time_response:
        # Exact DTFT of time-domain taps h[n] at arbitrary log-spaced frequencies
        h = fir.data_irm.astype(np.float64)
        if fir.is_complex and fir.data_dip.size == h.size:
            h = h + 1j * fir.data_dip.astype(np.float64)
        n = np.arange(h.size, dtype=np.float64)
        if h.size <= 4096:
            phase_mat = -2.0 * math.pi * np.outer(freqs, n) / sr
            return np.exp(1j * phase_mat) @ h
        # For very long IRs (>4096 taps), zero-padded rfft + complex linear interp
        nfft = 1
        while nfft < max(32768, 2 * h.size):
            nfft <<= 1
        spec = np.fft.rfft(np.real(h), n=nfft)
        f_fft = np.fft.rfftfreq(nfft, d=1.0 / sr)
        return np.interp(freqs, f_fft, np.real(spec)) + 1j * np.interp(freqs, f_fft, np.imag(spec))

    # Frequency-domain half-spectrum: f[i] = i * sr / (2 * (N - 1))
    n = fir.data_irm.size
    if n < 2:
        return np.ones(freqs.shape, dtype=np.complex128)
    if fir.is_complex and fir.data_dip.size == n:
        h_lin = fir.data_irm + 1j * fir.data_dip
        mag_lin = np.abs(h_lin)
        ph_lin = np.angle(h_lin)
    else:
        mag_lin = np.abs(fir.data_irm)
        ph_lin = fir.data_dip if fir.data_dip.size == n else np.zeros(n, dtype=np.float64)

    # Exact 2-bin local-unwrap evaluation on the dense linear-FFT axis (zero window-smearing
    # even for long 5-50 ms linear-phase FIR filters, and immune to stopband global unwrap slips).
    mag_db = 20.0 * np.log10(np.maximum(mag_lin, 1e-12))
    df = sr / (2.0 * (n - 1))
    pos = np.clip(freqs / df, 0.0, float(n - 1))
    i0 = np.minimum(np.floor(pos).astype(np.int64), n - 2)
    i1 = i0 + 1
    t = pos - i0
    m_out = (1.0 - t) * mag_db[i0] + t * mag_db[i1]
    dph = ((ph_lin[i1] - ph_lin[i0] + math.pi) % (2.0 * math.pi)) - math.pi
    p_out = ph_lin[i0] + t * dph
    return (10.0 ** (m_out / 20.0)) * np.exp(1j * p_out)


def evaluate_log_spectrum(tf: TransferFunction, freqs: np.ndarray) -> np.ndarray:
    """Evaluate a tabulated LogSpectrumFilter TransferFunction over target frequencies."""
    freqs = np.asarray(freqs, dtype=np.float64)
    f_src = tf.definition.frequencies()
    if f_src.size < 2 or tf.level_db.size < 2:
        return np.ones(freqs.shape, dtype=np.complex128)
    n = min(f_src.size, tf.level_db.size, tf.phase_rad.size if tf.phase_rad.size > 0 else f_src.size)
    ph = tf.phase_rad[:n] if tf.phase_rad.size >= n else np.zeros(n, dtype=np.float64)
    m_res, p_res = resample_log_complex(f_src[:n], tf.level_db[:n], ph, freqs, src_delay_s=tf.delay_s)
    return (10.0 ** (m_res / 20.0)) * np.exp(1j * p_res)


def evaluate_filter_stage(stage: FilterStage, freqs: np.ndarray) -> np.ndarray:
    """Evaluate a single GenericBaseFilter stage including gain, delay, polarity, and bypass."""
    freqs = np.asarray(freqs, dtype=np.float64)
    if stage.bypass:
        return np.ones(freqs.shape, dtype=np.complex128)
    if stage.kind == 1 and stage.iir is not None:
        H = evaluate_iir_params(stage.iir, freqs)
    elif stage.kind == 2 and stage.fir is not None:
        H = evaluate_fir_data(stage.fir, freqs)
    elif stage.kind == 0 and stage.log_spectrum is not None:
        H = evaluate_log_spectrum(stage.log_spectrum, freqs)
    else:
        H = np.ones(freqs.shape, dtype=np.complex128)

    if stage.gain_db != 0.0 and math.isfinite(stage.gain_db):
        H = H * (10.0 ** (stage.gain_db / 20.0))
    if stage.delay_s != 0.0 and math.isfinite(stage.delay_s):
        H = H * np.exp(-1j * 2.0 * math.pi * freqs * stage.delay_s)
    if stage.invert_polarity:
        H = -H
    return H


def evaluate_filter_bank(bank: FilterBank | None, freqs: np.ndarray) -> np.ndarray:
    """Evaluate a full GenericFilterBank cascade including bank-level controls."""
    freqs = np.asarray(freqs, dtype=np.float64)
    if bank is None:
        return np.ones(freqs.shape, dtype=np.complex128)
    if bank.mute_input:
        return np.zeros(freqs.shape, dtype=np.complex128)
    H = np.ones(freqs.shape, dtype=np.complex128)
    if not bank.bypass:
        for st in bank.filters:
            H = H * evaluate_filter_stage(st, freqs)
    if bank.gain_db != 0.0 and math.isfinite(bank.gain_db):
        H = H * (10.0 ** (bank.gain_db / 20.0))
    if bank.delay_s != 0.0 and math.isfinite(bank.delay_s):
        H = H * np.exp(-1j * 2.0 * math.pi * freqs * bank.delay_s)
    if bank.invert_polarity:
        H = -H
    return H


# ---------------------------------------------------------------------------
# 2. Exact EASE 3D Rotation & AFMG Bilinear Balloon Sampler
# ---------------------------------------------------------------------------

def source_local_orientation_matrix(h: float, v: float, r: float) -> np.ndarray:
    """Exact EASE GLL local->box rotation matrix: rotZ(h) @ rotX(-v) @ rotY(r)."""
    ch, sh = math.cos(h), math.sin(h)
    cv, sv = math.cos(-v), math.sin(-v)
    cr, sr = math.cos(r), math.sin(r)
    rz = np.array([[ch, -sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cv, -sv], [0.0, sv, cv]], dtype=np.float64)
    ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
    return rz @ rx @ ry


def local_vec_to_par_mer(vx: float, vy: float, vz: float) -> tuple[float, float]:
    """Map source-local vector (front=-y, left=+x, up=+z) -> (par_deg, mer_deg)."""
    r = math.sqrt(vx * vx + vy * vy + vz * vz)
    if r < 1e-12:
        return 0.0, 0.0
    cos_par = max(-1.0, min(1.0, -vy / r))
    par_deg = math.degrees(math.acos(cos_par))
    mer_deg = math.degrees(math.atan2(vz, vx)) % 360.0
    return par_deg, mer_deg


def _wrap_phase_rad(ph: np.ndarray) -> np.ndarray:
    return ((ph + math.pi) % (2.0 * math.pi)) - math.pi


def _phase_around(ph: np.ndarray, ref: np.ndarray) -> np.ndarray:
    w = _wrap_phase_rad(ph)
    d = w - ref
    return np.where(d > math.pi, w - 2.0 * math.pi, np.where(d < -math.pi, w + 2.0 * math.pi, w))


def sample_balloon_bilinear(
    bd: BalloonData,
    par_deg: float,
    mer_deg: float,
    target_freqs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """AFMG bilinear dB + locally unwrapped physical phase lookup on a BalloonData."""
    target_freqs = np.asarray(target_freqs, dtype=np.float64)
    if bd.levels_db is None or bd.phases_rad is None or bd.definition is None or bd.levels_db.shape[0] == 0:
        return np.zeros(target_freqs.shape, dtype=np.float64), np.zeros(target_freqs.shape, dtype=np.float64)

    res = bd.resolution
    par_cnt = res.par_count
    mer_cnt = res.mer_count
    par_step = res.parallel_step_deg if res.parallel_step_deg > 0 else 180.0
    mer_step = res.meridian_step_deg if res.meridian_step_deg > 0 else 360.0

    # Parallel index (clamped)
    par_max = (par_cnt - 1) * par_step
    par_clamped = max(0.0, min(par_deg, par_max))
    par_pos = par_clamped / par_step
    par0 = min(max(int(math.floor(par_pos)), 0), max(0, par_cnt - 2)) if par_cnt > 1 else 0
    par1 = min(par0 + 1, par_cnt - 1)
    par_frac = (par_pos - par0) if par_cnt > 1 else 0.0

    # Meridian index (folded by exact AFMG symmetry)
    mer_folded = res.map_meridian_deg(mer_deg)
    if mer_cnt <= 1:
        mer0 = mer1 = 0
        mer_frac = 0.0
    elif res.symmetry_code == 4:  # Full sphere (None) — wraps mod mer_cnt
        mer_pos = (mer_folded / mer_step) % mer_cnt
        mer0 = int(math.floor(mer_pos)) % mer_cnt
        mer1 = (mer0 + 1) % mer_cnt
        mer_frac = mer_pos - math.floor(mer_pos)
    else:
        mer_max = (mer_cnt - 1) * mer_step
        mer_clamped = max(0.0, min(mer_folded, mer_max))
        mer_pos = mer_clamped / mer_step
        mer0 = min(max(int(math.floor(mer_pos)), 0), max(0, mer_cnt - 2))
        mer1 = min(mer0 + 1, mer_cnt - 1)
        mer_frac = mer_pos - mer0

    max_idx = bd.levels_db.shape[0] - 1
    i00 = min(res.response_index(mer0, par0), max_idx)
    i10 = min(res.response_index(mer0, par1), max_idx)
    i01 = min(res.response_index(mer1, par0), max_idx)
    i11 = min(res.response_index(mer1, par1), max_idx)

    w00 = (1.0 - par_frac) * (1.0 - mer_frac)
    w10 = par_frac * (1.0 - mer_frac)
    w01 = (1.0 - par_frac) * mer_frac
    w11 = par_frac * mer_frac

    src_freqs = bd.definition.frequencies()
    delays = bd.delays_s if bd.delays_s is not None else np.zeros(bd.levels_db.shape[0], dtype=np.float64)

    def _cell(idx: int) -> tuple[np.ndarray, np.ndarray]:
        m = bd.levels_db[idx].astype(np.float64)
        p = bd.phases_rad[idx].astype(np.float64)
        d = float(delays[idx])
        return resample_log_complex(src_freqs, m, p, target_freqs, src_delay_s=d)

    # Fast path on exact grid hits
    if w00 > 1.0 - 1e-9:
        return _cell(i00)

    c00 = _cell(i00) if w00 > 0 else None
    c10 = _cell(i10) if w10 > 0 else None
    c01 = _cell(i01) if w01 > 0 else None
    c11 = _cell(i11) if w11 > 0 else None

    first = c00 or c10 or c01 or c11
    if first is None:
        return np.zeros(target_freqs.shape, dtype=np.float64), np.zeros(target_freqs.shape, dtype=np.float64)
    ref_ph = _wrap_phase_rad(first[1])
    mag_out = np.zeros(target_freqs.shape, dtype=np.float64)
    ph_out = np.zeros(target_freqs.shape, dtype=np.float64)
    for w, c in ((w00, c00), (w10, c10), (w01, c01), (w11, c11)):
        if w > 0 and c is not None:
            mag_out += w * c[0]
            ph_out += w * _phase_around(c[1], ref_ph)
    return mag_out, ph_out


# ---------------------------------------------------------------------------
# 3. Coherent Multi-Way Box Reconstruction (Raw Binary GLL)
# ---------------------------------------------------------------------------

def select_primary_input_config(
    box: BoxType,
    config_key_override: str | None = None,
) -> BoxInputConfig | None:
    """Select the requested BoxInputConfig or the first config with active source links."""
    if not box.input_configs:
        return None
    if config_key_override:
        for c in box.input_configs:
            if c.key == config_key_override:
                return c
    for c in box.input_configs:
        if any(inp.links for inp in c.inputs):
            return c
    return box.input_configs[0]


def reconstruct_raw_gll_box(
    gll: ParsedGLL,
    box: BoxType,
    angles_deg: list[tuple[float, float]],
    *,
    target_freqs: np.ndarray | None = None,
    config_key_override: str | None = None,
    filter_def_index: int = 0,
    R: float = 20.0,
    c0: float = 343.0,
    use_balloons: bool = True,
) -> tuple[np.ndarray, dict[tuple[float, float], tuple[np.ndarray, np.ndarray]], dict[str, Any]] | None:
    """Coherently reconstruct a multi-way GLL BoxType at arbitrary 3D (az_deg, el_deg) angles.

    Returns ``(freqs, {(az, el): (mag_db_1m, phase_rad)}, info_dict)`` or ``None`` if the box
    has no valid active sources.
    """
    cfg = select_primary_input_config(box, config_key_override=config_key_override)
    has_configs = cfg is not None and any(inp.links for inp in cfg.inputs)

    active_links: dict[str, str] = {}
    if has_configs and cfg is not None:
        for inp in cfg.inputs:
            for src_key, fg_key in inp.links:
                active_links[src_key] = fg_key

    active_sources = []
    natural_freqs: np.ndarray | None = None
    for bs in box.sources:
        if has_configs and bs.key not in active_links:
            continue
        sd = gll.source_defs.get(bs.source_def_key)
        if sd is None:
            continue
        oa = sd.get_on_axis_spectrum()
        if oa is None or oa.level_db.size < 2:
            continue
        if float(np.ptp(oa.level_db)) < 0.5 and float(np.max(oa.level_db)) <= -150.0:
            continue  # placeholder / dummy silent source
        if natural_freqs is None or oa.definition.num_bands > natural_freqs.size:
            natural_freqs = oa.definition.frequencies()
        active_sources.append((bs, sd, oa, active_links.get(bs.key, "")))

    if not active_sources or natural_freqs is None:
        return None

    freqs = np.asarray(target_freqs, dtype=np.float64) if target_freqs is not None else natural_freqs
    n_f = freqs.size

    baked_entries = []
    filter_kinds_used: set[str] = set()
    for bs, sd, oa, fg_key in active_sources:
        oa_m, oa_p = resample_log_complex(
            oa.definition.frequencies(), oa.level_db, oa.phase_rad, freqs, src_delay_s=oa.delay_s
        )
        H_bank = np.ones(n_f, dtype=np.complex128)
        if fg_key:
            fg = gll.filter_groups.get(fg_key)
            if fg and fg.definitions:
                fdef = fg.definitions[min(filter_def_index, len(fg.definitions) - 1)]
                if fdef.bank is not None:
                    for st in fdef.bank.filters:
                        if not st.bypass:
                            filter_kinds_used.add(st.kind_name)
                    H_bank = evaluate_filter_bank(fdef.bank, freqs)

        H_oa_filt = (10.0 ** (oa_m / 20.0)) * np.exp(1j * oa_p) * H_bank
        if float(np.max(np.abs(H_oa_filt))) < 1e-12:
            continue

        bd = gll.load_balloon(sd.key) if use_balloons else None
        pos = np.array(bs.position, dtype=np.float64)
        rot_T = source_local_orientation_matrix(*bs.angles_rad).T
        baked_entries.append((bs, sd, H_oa_filt, bd, pos, rot_T))

    if not baked_entries:
        return None

    results: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
    for az_deg, el_deg in angles_deg:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        # EASE local frame: front = -Y, speaker-left = +X, up = +Z
        u = np.array(
            [math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)],
            dtype=np.float64,
        )
        p_listener = R * u
        total = np.zeros(n_f, dtype=np.complex128)

        for _bs, _sd, H_oa_filt, bd, pos, rot_T in baked_entries:
            vec = p_listener - pos
            r = max(0.1, float(np.linalg.norm(vec)))
            v_local = rot_T @ vec
            par_deg, mer_deg = local_vec_to_par_mer(float(v_local[0]), float(v_local[1]), float(v_local[2]))
            if bd is not None and bd.levels_db is not None:
                rel_m, rel_p = sample_balloon_bilinear(bd, par_deg, mer_deg, freqs)
                H_bal = (10.0 ** (rel_m / 20.0)) * np.exp(1j * rel_p)
            else:
                H_bal = np.ones(n_f, dtype=np.complex128)

            # Propagate relative to reference distance R (normalizes 1 m SPL while preserving path diffs)
            prop = (R / r) * np.exp(-1j * 2.0 * math.pi * freqs * ((r - R) / c0))
            total += H_oa_filt * H_bal * prop

        mag_db = 20.0 * np.log10(np.maximum(np.abs(total), 1e-12))
        phase_rad = np.angle(total)
        results[(az_deg, el_deg)] = (mag_db, phase_rad)

    info = {
        "box_key": box.key,
        "box_label": box.label,
        "config_key": cfg.key if cfg else "none",
        "active_source_count": len(baked_entries),
        "total_box_sources": len(box.sources),
        "filter_kinds_used": sorted(filter_kinds_used),
        "has_balloons": all(e[3] is not None and e[3].levels_db is not None for e in baked_entries),
        "weight_kg": box.weight_kg,
        "h_opening_deg": box.h_opening_deg,
        "v_opening_deg": box.v_opening_deg,
    }
    return freqs, results, info


# ---------------------------------------------------------------------------
# 4. Automated Physical Sanity Gates
# ---------------------------------------------------------------------------

def check_physical_sanity(
    freqs: np.ndarray,
    mag_db_1m: np.ndarray,
    *,
    is_sub: bool,
    is_cardioid: bool = False,
    rear_mag_db_1m: np.ndarray | None = None,
    off60_mag_db_1m: np.ndarray | None = None,
    enclosure: str = "point_source",
) -> tuple[bool, list[str], dict[str, float]]:
    """Run 5 physical plausibility gates on a reconstructed loudspeaker response."""
    freqs = np.asarray(freqs, dtype=np.float64)
    mag_db_1m = np.asarray(mag_db_1m, dtype=np.float64)
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    if freqs.size < 8 or not np.all(np.isfinite(mag_db_1m)):
        return False, ["non_finite_or_too_few_bands"], metrics

    is_coarse = freqs.size < 40
    if is_sub:
        pb = (freqs >= 35.0) & (freqs <= 105.0)
    else:
        pb = (freqs >= 250.0) & (freqs <= 6000.0)
    min_pb_bins = 2 if is_coarse else 5
    if int(np.sum(pb)) < min_pb_bins:
        return False, ["insufficient_passband_bins"], metrics

    pb_med = float(np.median(mag_db_1m[pb]))
    pb_peak = float(np.max(mag_db_1m[pb]))
    metrics["passband_median_spl_1m_db"] = round(pb_med, 2)
    metrics["passband_peak_spl_1m_db"] = round(pb_peak, 2)

    # Gate 1: Realistic 1 m sensitivity / SPL (70..152 dB)
    if not (70.0 <= pb_med <= 152.0):
        reasons.append(f"unrealistic_spl_1m:{pb_med:.1f}dB")

    # Gate 2: Non-degenerate response
    if float(np.ptp(mag_db_1m)) < 2.0:
        reasons.append("flat_degenerate_response")

    # Gate 3: Multi-way crossover coherence & HF extension for non-subwoofers
    if not is_sub:
        mid = (freqs >= 400.0) & (freqs <= 2500.0)
        hi = (freqs >= 3500.0) & (freqs <= 12000.0)
        min_band_bins = 2 if is_coarse else 4
        if int(np.sum(mid)) >= min_band_bins and int(np.sum(hi)) >= min_band_bins:
            mid_med = float(np.median(mag_db_1m[mid]))
            hi_med = float(np.median(mag_db_1m[hi]))
            hf_tilt = hi_med - mid_med
            mid_dip = float(np.percentile(mag_db_1m[mid], 5) - mid_med)
            metrics["hf_tilt_db"] = round(hf_tilt, 2)
            metrics["mid_p05_dip_db"] = round(mid_dip, 2)
            if hf_tilt < -14.0:
                reasons.append(f"hf_collapsed:{hf_tilt:.1f}dB")
            if hf_tilt > 18.0:
                reasons.append(f"lf_missing_hf_only:{hf_tilt:.1f}dB")
            if mid_dip < -22.0:
                reasons.append(f"crossover_null:{mid_dip:.1f}dB")
        lf_mid = (freqs >= 120.0) & (freqs <= 500.0)
        min_lf_bins = 1 if is_coarse else 3
        if int(np.sum(lf_mid)) >= min_lf_bins and int(np.sum(hi)) >= min_lf_bins:
            if float(np.median(mag_db_1m[lf_mid]) - np.median(mag_db_1m[hi])) < -24.0:
                reasons.append("bare_hf_driver_no_lf")
    else:
        hi_sub = (freqs >= 1000.0) & (freqs <= 8000.0)
        if int(np.sum(hi_sub)) >= (2 if is_coarse else 4):
            sub_rej = float(pb_med - np.median(mag_db_1m[hi_sub]))
            metrics["sub_hf_rejection_db"] = round(sub_rej, 2)

    # Gate 4: Cardioid rear rejection check (50-80 Hz at 180 deg)
    if rear_mag_db_1m is not None and rear_mag_db_1m.size == freqs.size:
        cb = (freqs >= 50.0) & (freqs <= 80.0)
        if int(np.sum(cb)) >= (1 if is_coarse else 2):
            rear_rej = float(np.median(mag_db_1m[cb] - rear_mag_db_1m[cb]))
            metrics["rear_rejection_50_80hz_db"] = round(rear_rej, 2)
            if is_cardioid and is_sub and rear_rej < 6.0:
                cb_wide = (freqs >= 45.0) & (freqs <= 125.0)
                rear_rej_w = float(np.max(mag_db_1m[cb_wide] - rear_mag_db_1m[cb_wide])) if np.any(cb_wide) else rear_rej
                metrics["rear_rejection_peak_45_125hz_db"] = round(rear_rej_w, 2)
                if rear_rej_w < 5.0:
                    reasons.append(f"cardioid_sub_weak_rear_rejection:{rear_rej:.1f}dB")

    # Gate 5: Off-axis HF directivity narrowing check on horns/line-arrays
    if off60_mag_db_1m is not None and off60_mag_db_1m.size == freqs.size and not is_sub:
        b250 = (freqs >= 200.0) & (freqs <= 320.0)
        b8k = (freqs >= 6000.0) & (freqs <= 10000.0)
        if int(np.sum(b250)) >= 1 and int(np.sum(b8k)) >= 1:
            att_250 = float(np.median(mag_db_1m[b250] - off60_mag_db_1m[b250]))
            att_8k = float(np.median(mag_db_1m[b8k] - off60_mag_db_1m[b8k]))
            metrics["off60_atten_250hz_db"] = round(att_250, 2)
            metrics["off60_atten_8khz_db"] = round(att_8k, 2)
            if enclosure in ("line_array", "constant_curvature") and (att_8k < 3.0) and (att_8k < att_250 - 6.0):
                reasons.append(f"inverted_hf_directivity:250Hz={att_250:.1f}dB,8kHz={att_8k:.1f}dB")

    return len(reasons) == 0, reasons, metrics
