"""Core DSP primitives: log-frequency grid, ERB smoothing, RBJ biquads, and min-phase FIR."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.signal import freqz

from .models import FilterBand

# Canonical 48 points/octave logarithmic frequency grid: 20 Hz .. 20,000 Hz
CANONICAL_FREQS: np.ndarray = np.geomspace(20.0, 20000.0, 481)
DEFAULT_FS: int = 48000


def interp_log_freq(
    freqs: np.ndarray,
    values_db: np.ndarray,
    target_freqs: np.ndarray = CANONICAL_FREQS,
) -> np.ndarray:
    """Interpolate a frequency-response curve cleanly in log-frequency space."""
    freqs = np.asarray(freqs, dtype=np.float64)
    values_db = np.asarray(values_db, dtype=np.float64)
    mask = np.isfinite(freqs) & np.isfinite(values_db) & (freqs > 0)
    freqs = freqs[mask]
    values_db = values_db[mask]
    order = np.argsort(freqs)
    freqs = freqs[order]
    values_db = values_db[order]
    # Deduplicate identical frequency bins
    unique_f, idx = np.unique(freqs, return_index=True)
    unique_v = values_db[idx]
    return np.interp(np.log2(target_freqs), np.log2(unique_f), unique_v)


def align_level(
    freqs: np.ndarray,
    values_db: np.ndarray,
    f_low: float = 500.0,
    f_high: float = 1000.0,
    target_level_db: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Shift curve so its mean over [f_low, f_high] equals target_level_db."""
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        offset = float(np.mean(values_db)) - target_level_db
    else:
        offset = float(np.mean(values_db[mask])) - target_level_db
    return values_db - offset, offset


def fractional_octave_smooth(
    freqs: np.ndarray,
    values_db: np.ndarray,
    fraction: float = 1.0 / 6.0,
) -> np.ndarray:
    """Apply normalized Gaussian smoothing of FWHM = `fraction` octaves in log2(f) space."""
    log_f = np.log2(np.asarray(freqs, dtype=np.float64))
    y = np.asarray(values_db, dtype=np.float64)
    sigma_oct = fraction / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    diff = log_f[:, None] - log_f[None, :]
    weights = np.exp(-0.5 * (diff / sigma_oct) ** 2)
    weights /= np.sum(weights, axis=1, keepdims=True)
    return weights @ y


def psychoacoustic_smooth(
    freqs: np.ndarray,
    values_db: np.ndarray,
    low_oct: float = 1.0 / 6.0,
    high_oct: float = 1.0 / 3.0,
    f_start: float = 1000.0,
    f_end: float = 4000.0,
) -> np.ndarray:
    """Variable-bandwidth psychoacoustic smoothing: finer below 1 kHz, wider above 4 kHz."""
    f = np.asarray(freqs, dtype=np.float64)
    log_f = np.log2(f)
    y = np.asarray(values_db, dtype=np.float64)
    t = np.clip((log_f - math.log2(f_start)) / (math.log2(f_end) - math.log2(f_start)), 0.0, 1.0)
    # Smoothstep transition
    t_smooth = t * t * (3.0 - 2.0 * t)
    fwhm_oct = low_oct + (high_oct - low_oct) * t_smooth
    sigma_oct = fwhm_oct / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    diff = log_f[:, None] - log_f[None, :]
    weights = np.exp(-0.5 * (diff / sigma_oct[:, None]) ** 2)
    weights /= np.sum(weights, axis=1, keepdims=True)
    return weights @ y


def rbj_biquad_coeffs(
    filter_type: str,
    freq_hz: float,
    gain_db: float,
    q: float,
    fs: int = DEFAULT_FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized RBJ Audio EQ Cookbook biquad (b, a) matching Equalizer APO."""
    if abs(gain_db) < 1e-6:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])

    fc = float(np.clip(freq_hz, 10.0, fs * 0.48))
    q = float(max(q, 0.1))
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    if filter_type == "PK":
        b0 = 1.0 + alpha * a_lin
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_lin
        a0 = 1.0 + alpha / a_lin
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_lin
    elif filter_type == "LSC":
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha
        b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
        b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
        a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif filter_type == "HSC":
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha
        b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
        b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
        a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    else:
        raise ValueError(f"Unsupported filter type: {filter_type}")

    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def cascade_response_db(
    filters: Iterable[FilterBand],
    freqs: np.ndarray = CANONICAL_FREQS,
    fs: int = DEFAULT_FS,
    preamp_db: float = 0.0,
) -> np.ndarray:
    """Evaluate total magnitude response (dB) of a cascade of biquad filters."""
    w = 2.0 * np.pi * np.asarray(freqs, dtype=np.float64) / fs
    total_db = np.full_like(w, float(preamp_db), dtype=np.float64)
    for flt in filters:
        if not flt.enabled or abs(flt.gain_db) < 1e-6:
            continue
        b, a = rbj_biquad_coeffs(flt.filter_type, flt.freq_hz, flt.gain_db, flt.q, fs=fs)
        _, h = freqz(b, a, worN=w)
        total_db += 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    return total_db


def compute_max_slope_db_per_oct(freqs: np.ndarray, response_db: np.ndarray) -> float:
    """Compute maximum |d(dB)/d(log2 f)| across the curve."""
    log_f = np.log2(np.asarray(freqs, dtype=np.float64))
    y = np.asarray(response_db, dtype=np.float64)
    slopes = np.abs(np.diff(y) / np.diff(log_f))
    return float(np.max(slopes)) if len(slopes) else 0.0


def generate_min_phase_fir(
    freqs: np.ndarray,
    response_db: np.ndarray,
    fs: int = DEFAULT_FS,
    num_taps: int = 4096,
) -> np.ndarray:
    """Synthesize a causal minimum-phase FIR impulse response via real cepstrum."""
    n_fft = max(16384, num_taps * 4)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    # Clamp DC and ultrasonic tails cleanly
    safe_f = np.maximum(fft_freqs, freqs[0])
    mag_db = np.interp(np.log2(safe_f), np.log2(freqs), response_db)
    mag_db[0] = response_db[0]
    mag_lin = 10.0 ** (mag_db / 20.0)

    log_mag = np.log(np.maximum(mag_lin, 1e-12))
    cepstrum = np.fft.irfft(log_mag, n=n_fft)

    # Fold non-causal cepstrum into causal half for minimum phase
    min_cep = np.zeros_like(cepstrum)
    min_cep[0] = cepstrum[0]
    min_cep[1 : n_fft // 2] = 2.0 * cepstrum[1 : n_fft // 2]
    min_cep[n_fft // 2] = cepstrum[n_fft // 2]

    min_spec = np.exp(np.fft.rfft(min_cep))
    ir = np.fft.irfft(min_spec, n=n_fft)[:num_taps]

    # Right-half Hann taper over final 15% of taps to avoid truncation ripple
    taper_len = max(32, num_taps // 7)
    window = np.ones(num_taps, dtype=np.float64)
    window[-taper_len:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_len)))
    ir *= window
    return ir.astype(np.float32)
