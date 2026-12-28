"""Uncertainty-shrunk Tikhonov target construction and constrained RBJ biquad PEQ optimizer."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from .dsp import (
    CANONICAL_FREQS,
    DEFAULT_FS,
    align_level,
    cascade_response_db,
    compute_max_slope_db_per_oct,
    fractional_octave_smooth,
    psychoacoustic_smooth,
)
from .models import FilterBand, OptimizerConfig, SineSweepPeakMarker


def apply_preference_tilt(
    freqs: np.ndarray,
    target_db: np.ndarray,
    bass_shelf_db: float = 0.0,
    treble_tilt_db: float = 0.0,
) -> np.ndarray:
    """Apply optional smooth bass shelf (<105 Hz) and treble tilt (>2 kHz) to target curve."""
    out = target_db.copy()
    if abs(bass_shelf_db) > 1e-4:
        shelf = FilterBand(filter_type="LSC", freq_hz=105.0, gain_db=bass_shelf_db, q=0.707)
        out += cascade_response_db([shelf], freqs=freqs)
    if abs(treble_tilt_db) > 1e-4:
        shelf = FilterBand(filter_type="HSC", freq_hz=3000.0, gain_db=treble_tilt_db, q=0.707)
        out += cascade_response_db([shelf], freqs=freqs)
    out, _ = align_level(freqs, out, f_low=500.0, f_high=1000.0, target_level_db=0.0)
    return out


def compute_regularized_eq_target(
    freqs: np.ndarray,
    fused_est_db: np.ndarray,
    fused_sigma_db: np.ndarray,
    target_db: np.ndarray,
    config: OptimizerConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw error, confidence shrinkage c(f), and regularized safe EQ target."""
    est_aligned, _ = align_level(freqs, fused_est_db, f_low=500.0, f_high=1000.0, target_level_db=0.0)
    tgt_aligned = apply_preference_tilt(
        freqs,
        target_db,
        bass_shelf_db=config.bass_shelf_preference_db,
        treble_tilt_db=config.treble_tilt_preference_db,
    )
    raw_error = tgt_aligned - est_aligned
    smooth_error = psychoacoustic_smooth(freqs, raw_error, low_oct=1.0 / 6.0, high_oct=1.0 / 3.0)

    # Tikhonov / uncertainty shrinkage: backs off smoothly toward 0 dB where sigma is high
    ratio = np.asarray(fused_sigma_db, dtype=np.float64) / config.sigma_0_db
    confidence = 1.0 / (1.0 + config.shrinkage_lambda * (ratio**2))
    reg_target = confidence * smooth_error

    # Enforce asymmetric per-band safety envelope on target before biquad fitting
    max_pos = np.where(freqs < 200.0, config.max_subbass_boost_db, config.max_boost_db)
    reg_target = np.clip(reg_target, -config.max_cut_db, max_pos)
    return raw_error, confidence, reg_target


def _erb_weights(freqs: np.ndarray) -> np.ndarray:
    """Psychoacoustic perceptual importance weighting emphasizing 40 Hz - 10 kHz."""
    f = np.asarray(freqs, dtype=np.float64)
    w = np.ones_like(f)
    w = np.where(f < 35.0, 0.4, w)
    w = np.where((f >= 250.0) & (f <= 5000.0), 1.35, w)
    w = np.where(f > 11000.0, 0.35, w)
    w = np.where(f > 15000.0, 0.1, w)
    return w


def _clamp_filter_safeguards(flt: FilterBand, config: OptimizerConfig) -> FilterBand:
    """Enforce hard physical safeguards on an individual biquad band."""
    max_boost = config.max_subbass_boost_db if flt.freq_hz < 200.0 else config.max_boost_db
    g = float(np.clip(flt.gain_db, -config.max_cut_db, max_boost))
    if flt.filter_type in ("LSC", "HSC"):
        q = float(np.clip(flt.q, 0.5, 1.2))
    elif g > 0.0:
        max_q = config.max_q_boost_high if flt.freq_hz >= 4000.0 else config.max_q_boost_low
        q = float(np.clip(flt.q, 0.5, max_q))
    else:
        q = float(np.clip(flt.q, 0.5, config.max_q_cut))
    fc = float(np.clip(flt.freq_hz, 25.0, 14000.0))
    return flt.model_copy(update={"freq_hz": round(fc, 1), "gain_db": round(g, 2), "q": round(q, 3)})


def optimize_peq(
    freqs: np.ndarray,
    reg_target_db: np.ndarray,
    confidence: np.ndarray,
    config: OptimizerConfig,
    sine_peak_markers: Optional[list[SineSweepPeakMarker]] = None,
    fs: int = DEFAULT_FS,
) -> tuple[list[FilterBand], np.ndarray, float, float]:
    """Fit constrained RBJ biquads to regularized target with slope and headroom guardrails."""
    fit_mask = (freqs >= 25.0) & (freqs <= 14500.0)
    f_fit = freqs[fit_mask]
    y_fit = reg_target_db[fit_mask]
    w_fit = np.sqrt(_erb_weights(f_fit) * np.maximum(confidence[fit_mask], 0.05))

    # Reserve explicit bands for user-verified sine-sweep resonance cuts (cut-only!)
    peak_cut_bands: list[FilterBand] = []
    if sine_peak_markers:
        for mk in sine_peak_markers:
            peak_cut_bands.append(
                FilterBand(
                    filter_type="PK",
                    freq_hz=round(float(np.clip(mk.freq_hz, 1500.0, 16000.0)), 1),
                    gain_db=round(-float(np.clip(mk.estimated_excess_db, 0.5, config.max_cut_db)), 2),
                    q=round(float(np.clip(mk.q, 2.0, 10.0)), 3),
                    layer="sine_peak_cut",
                    channel="BOTH",
                )
            )

    # Broad tonal optimization fits the 1/3-oct smoothed regularized curve independently so it
    # never adds artificial boosts fighting narrow user-verified sine-sweep resonance cuts!
    residual = y_fit.copy()
    target_for_opt = y_fit.copy()

    n_opt_bands = max(2, config.max_bands - len(peak_cut_bands))
    seeded: list[FilterBand] = []

    # Seed Band 1: Low-shelf if bass mean differs meaningfully from midrange
    low_m = f_fit <= 120.0
    if np.any(low_m) and abs(float(np.mean(residual[low_m]))) > 0.8 and n_opt_bands >= 3:
        g0 = float(np.clip(np.mean(residual[low_m]), -config.max_cut_db, config.max_subbass_boost_db))
        ls = _clamp_filter_safeguards(FilterBand(filter_type="LSC", freq_hz=105.0, gain_db=g0, q=0.707), config)
        seeded.append(ls)
        residual = residual - cascade_response_db([ls], freqs=f_fit, fs=fs)

    # Seed Band 2: High-shelf if treble mean (>5.5 kHz) has broad tilt
    hi_m = (f_fit >= 5500.0) & (f_fit <= 13000.0)
    if np.any(hi_m) and abs(float(np.mean(residual[hi_m]))) > 0.8 and len(seeded) < n_opt_bands - 1:
        g0 = float(np.clip(np.mean(residual[hi_m]), -config.max_cut_db, config.max_boost_db))
        hs = _clamp_filter_safeguards(FilterBand(filter_type="HSC", freq_hz=6500.0, gain_db=g0, q=0.707), config)
        seeded.append(hs)
        residual = residual - cascade_response_db([hs], freqs=f_fit, fs=fs)

    # Greedily seed remaining peaking filters at largest weighted residuals
    while len(seeded) < n_opt_bands:
        weighted_abs = np.abs(residual) * w_fit
        idx = int(np.argmax(weighted_abs))
        if abs(float(residual[idx])) < 0.45:
            break
        fc = float(f_fit[idx])
        gain = float(residual[idx])
        # Estimate rough initial Q from half-amplitude bandwidth around peak
        half = 0.5 * abs(gain)
        sign = 1.0 if gain > 0 else -1.0
        left = idx
        while left > 0 and sign * residual[left] > half:
            left -= 1
        right = idx
        while right < len(f_fit) - 1 and sign * residual[right] > half:
            right += 1
        bw_oct = max(0.25, math.log2(f_fit[right] / max(f_fit[left], 1.0)))
        q_init = float(np.clip(1.41 / bw_oct, 0.7, 3.5 if gain > 0 else 5.0))
        pk = _clamp_filter_safeguards(FilterBand(filter_type="PK", freq_hz=fc, gain_db=gain, q=q_init), config)
        seeded.append(pk)
        residual = residual - cascade_response_db([pk], freqs=f_fit, fs=fs)

    if not seeded:
        all_flts = peak_cut_bands
        eq_resp = cascade_response_db(all_flts, freqs=freqs, fs=fs)
        preamp = round(-max(0.0, float(np.max(eq_resp))) - config.preamp_headroom_db, 2)
        return all_flts, eq_resp, preamp, compute_max_slope_db_per_oct(freqs, eq_resp)

    # Joint nonlinear least-squares refinement over (log2_fc, gain_db, log_q) for all seeded bands
    types = [b.filter_type for b in seeded]
    x0 = []
    lb = []
    ub = []
    for b in seeded:
        x0.extend([math.log2(b.freq_hz), b.gain_db, math.log(b.q)])
        if b.filter_type == "LSC":
            lb.extend([math.log2(35.0), -config.max_cut_db, math.log(0.5)])
            ub.extend([math.log2(220.0), config.max_subbass_boost_db, math.log(1.15)])
        elif b.filter_type == "HSC":
            lb.extend([math.log2(3000.0), -config.max_cut_db, math.log(0.5)])
            ub.extend([math.log2(12000.0), config.max_boost_db, math.log(1.15)])
        else:
            max_g = config.max_subbass_boost_db if b.freq_hz < 200.0 else config.max_boost_db
            max_q = config.max_q_cut
            lb.extend([math.log2(28.0), -config.max_cut_db, math.log(0.55)])
            ub.extend([math.log2(10500.0), max_g, math.log(max_q)])

    x0_arr = np.clip(np.asarray(x0, dtype=np.float64), np.asarray(lb) + 1e-6, np.asarray(ub) - 1e-6)
    log_f_fit = np.log2(f_fit)

    def _unpack(x: np.ndarray) -> list[FilterBand]:
        flts = []
        for i, ftype in enumerate(types):
            fc = 2.0 ** float(x[3 * i])
            g = float(x[3 * i + 1])
            q = math.exp(float(x[3 * i + 2]))
            flts.append(FilterBand(filter_type=ftype, freq_hz=fc, gain_db=g, q=q))
        return flts

    def _residuals(x: np.ndarray) -> np.ndarray:
        flts = _unpack(x)
        resp = cascade_response_db(flts, freqs=f_fit, fs=fs)
        err = w_fit * (resp - target_for_opt)

        # Fixed-length soft regularization penalties: gain magnitude, opposing-band cancellation,
        # high-Q boosts, and spectral slope cap
        penalties = []
        for flt in flts:
            penalties.append(0.18 * flt.gain_db)
            q_cap = config.max_q_boost_high if flt.freq_hz >= 4000.0 else config.max_q_boost_low
            g_cap = config.max_subbass_boost_db if flt.freq_hz < 200.0 else config.max_boost_db
            penalties.append(6.0 * max(0.0, flt.q - q_cap) if flt.gain_db > 0.0 else 0.0)
            penalties.append(8.0 * max(0.0, flt.gain_db - g_cap) if flt.gain_db > 0.0 else 0.0)

        # Penalize adjacent filters with opposite signs stacking within 0.45 octaves (prevents self-cancelling pairs)
        for i in range(len(flts)):
            for j in range(i + 1, len(flts)):
                dist_oct = abs(math.log2(flts[i].freq_hz / flts[j].freq_hz))
                if dist_oct < 0.45 and flts[i].gain_db * flts[j].gain_db < 0.0:
                    overlap = (0.45 - dist_oct) / 0.45
                    penalties.append(1.5 * overlap * min(abs(flts[i].gain_db), abs(flts[j].gain_db)))
                else:
                    penalties.append(0.0)

        slopes = np.abs(np.diff(resp) / np.diff(log_f_fit))
        excess_slope = max(0.0, float(np.max(slopes)) - config.max_slope_db_per_oct)
        penalties.append(2.5 * excess_slope)
        return np.concatenate([err, np.asarray(penalties, dtype=np.float64)])

    res = least_squares(
        _residuals,
        x0_arr,
        bounds=(lb, ub),
        max_nfev=220,
        ftol=1e-4,
        xtol=1e-4,
    )

    optimized = [_clamp_filter_safeguards(f, config) for f in _unpack(res.x)]
    # Drop negligible bands (< 0.25 dB) to keep the profile clean
    optimized = [f for f in optimized if abs(f.gain_db) >= 0.25]
    optimized.sort(key=lambda b: b.freq_hz)

    all_filters = optimized + peak_cut_bands
    eq_resp_tonal = cascade_response_db(optimized, freqs=freqs, fs=fs)
    eq_resp_full = cascade_response_db(all_filters, freqs=freqs, fs=fs)

    # Compute preamp strictly from maximum positive boost across 20 Hz - 20 kHz
    peak_boost = max(0.0, float(np.max(eq_resp_full)))
    preamp_db = round(-(peak_boost + config.preamp_headroom_db), 2)
    # Report broad tonal-layer max slope (narrow sine-sweep cuts are intentionally steeper cuts)
    max_slope = round(compute_max_slope_db_per_oct(freqs, eq_resp_tonal), 2)
    return all_filters, eq_resp_full, preamp_db, max_slope


def optimize_lr_channel_balance(
    freqs: np.ndarray,
    lr_diff_db: Optional[np.ndarray],
    max_bands: int = 3,
    fs: int = DEFAULT_FS,
) -> list[FilterBand]:
    """Generate cut-only Layer 1 L/R balance filters from high-confidence SM58 L-R delta."""
    if lr_diff_db is None:
        return []

    band = (freqs >= 50.0) & (freqs <= 8000.0)
    smooth_diff = fractional_octave_smooth(freqs, lr_diff_db, fraction=1.0 / 3.0)
    if float(np.max(np.abs(smooth_diff[band]))) < 1.2:
        return []

    # Cut-only on whichever channel is louder at each band (safer, zero boost headroom penalty)
    f_fit = freqs[band]
    res = smooth_diff[band].copy()
    lr_filters: list[FilterBand] = []

    for _ in range(max_bands):
        idx = int(np.argmax(np.abs(res)))
        val = float(res[idx])
        if abs(val) < 1.0:
            break
        fc = float(f_fit[idx])
        cut_gain = -float(np.clip(abs(val), 1.0, 4.5))
        # Positive diff = Left is louder -> cut Left; Negative = Right is louder -> cut Right
        ch = "L" if val > 0 else "R"
        flt = FilterBand(
            filter_type="PK",
            freq_hz=round(fc, 1),
            gain_db=round(cut_gain, 2),
            q=1.4,
            layer="channel_balance",
            channel=ch,
        )
        lr_filters.append(flt)
        resp = cascade_response_db([flt], freqs=f_fit, fs=fs)
        # Subtract effect of cutting L (lowers L-R) or cutting R (raises L-R)
        res = res + resp if ch == "L" else res - resp

    return lr_filters
