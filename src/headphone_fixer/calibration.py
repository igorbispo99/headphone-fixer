"""Acoustic substitution, seal-leak rejection, MAD repeatability, and Stage 0 diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .dsp import CANONICAL_FREQS, align_level, fractional_octave_smooth, interp_log_freq
from .models import ChannelDiagnostic, EpistemicParameters, MeasurementRole, SweepRecord


@dataclass
class AggregatedRole:
    median_db: np.ndarray
    mad_sigma_db: np.ndarray
    valid_count: int
    rejected_count: int
    raw_level_offset_db: float


@dataclass
class ObjectiveSubstitutionOutput:
    objective_est_db: np.ndarray
    objective_sigma_db: np.ndarray
    delta_jig_db: np.ndarray
    lr_diff_db: Optional[np.ndarray]
    depth_sigma_db: Optional[np.ndarray]
    diagnostics: ChannelDiagnostic


def compute_bass_tilt(freqs: np.ndarray, db: np.ndarray) -> float:
    """Compute sub-bass-to-midrange tilt: mean(50-100 Hz) - mean(400-800 Hz)."""
    m_low = (freqs >= 50.0) & (freqs <= 100.0)
    m_mid = (freqs >= 400.0) & (freqs <= 800.0)
    if not np.any(m_low) or not np.any(m_mid):
        return 0.0
    return float(np.mean(db[m_low]) - np.mean(db[m_mid]))


def evaluate_and_aggregate_role(
    sweeps: list[SweepRecord],
    leak_threshold_db: float = 2.0,
    target_freqs: np.ndarray = CANONICAL_FREQS,
) -> Optional[AggregatedRole]:
    """Reject acoustic seal leaks, align levels, and compute robust median + MAD sigma."""
    if not sweeps:
        return None

    curves = []
    tilts = []
    raw_offsets = []

    for sw in sweeps:
        c = interp_log_freq(np.asarray(sw.frequencies), np.asarray(sw.magnitude_db), target_freqs)
        tilt = compute_bass_tilt(target_freqs, c)
        sw.bass_tilt_db = round(tilt, 2)
        c_aligned, off = align_level(target_freqs, c, f_low=500.0, f_high=1000.0, target_level_db=0.0)
        curves.append(c_aligned)
        tilts.append(tilt)
        raw_offsets.append(off)

    max_tilt = max(tilts)
    valid_curves = []
    valid_offsets = []
    rejected = 0

    for sw, c, tilt, off in zip(sweeps, curves, tilts, raw_offsets):
        if len(sweeps) >= 2 and (max_tilt - tilt) > leak_threshold_db:
            sw.rejected_as_leak = True
            sw.rejection_reason = (
                f"Sub-bass dropped {max_tilt - tilt:.1f} dB below best seat (likely coupler leak)"
            )
            rejected += 1
        else:
            sw.rejected_as_leak = False
            sw.rejection_reason = None
            valid_curves.append(c)
            valid_offsets.append(off)

    if not valid_curves:
        # Fallback to best-sealed seat if all were borderline
        best_i = int(np.argmax(tilts))
        valid_curves = [curves[best_i]]
        valid_offsets = [raw_offsets[best_i]]
        sweeps[best_i].rejected_as_leak = False
        rejected = max(0, rejected - 1)

    stack = np.vstack(valid_curves)
    median_db = np.median(stack, axis=0)
    if stack.shape[0] >= 2:
        mad = np.median(np.abs(stack - median_db[None, :]), axis=0)
        # 1.4826 converts MAD to consistent Gaussian standard deviation estimator
        sigma_db = 1.4826 * mad
        # Floor single-bin zero MAD slightly when N is small (N=2..3)
        sigma_db = np.maximum(sigma_db, 0.25 if stack.shape[0] < 4 else 0.15)
    else:
        # Single seat provides no empirical repeatability estimate; assign conservative penalty
        sigma_db = np.full_like(median_db, 1.5)

    return AggregatedRole(
        median_db=median_db,
        mad_sigma_db=sigma_db,
        valid_count=len(valid_curves),
        rejected_count=rejected,
        raw_level_offset_db=float(np.median(valid_offsets)),
    )


def compute_epistemic_load_floor(
    freqs: np.ndarray,
    params: EpistemicParameters,
) -> np.ndarray:
    """Physics-informed epistemic error floor for bare-R59 SM58 substitution."""
    f = np.asarray(freqs, dtype=np.float64)
    ramp = 1.0 / (1.0 + (params.knee_freq_hz / f) ** params.knee_order)
    return params.floor_low_db + params.floor_high_added_db * ramp


def compute_ref_unit_variance(
    freqs: np.ndarray,
    params: EpistemicParameters,
) -> np.ndarray:
    """Unit-to-unit manufacturing variance estimate of the user's Blessing 2 vs. database."""
    log_f = np.log2(np.asarray(freqs, dtype=np.float64))
    t = np.clip((log_f - np.log2(3000.0)) / (np.log2(6000.0) - np.log2(3000.0)), 0.0, 1.0)
    return params.ref_unit_var_low_db + (params.ref_unit_var_high_db - params.ref_unit_var_low_db) * t


def compute_objective_substitution(
    sweeps: list[SweepRecord],
    ref_db_curve: np.ndarray,
    params: EpistemicParameters,
    freqs: np.ndarray = CANONICAL_FREQS,
) -> Optional[ObjectiveSubstitutionOutput]:
    """Run full SM58 substitution, depth-sensitivity check, and Stage 0 hardware diagnostics."""
    by_role: dict[MeasurementRole, list[SweepRecord]] = {r: [] for r in MeasurementRole}
    for sw in sweeps:
        by_role[sw.role].append(sw)

    ref_l = evaluate_and_aggregate_role(by_role[MeasurementRole.REF_L], params.leak_threshold_db, freqs)
    ref_r = evaluate_and_aggregate_role(by_role[MeasurementRole.REF_R], params.leak_threshold_db, freqs)
    dut_l = evaluate_and_aggregate_role(by_role[MeasurementRole.DUT_L], params.leak_threshold_db, freqs)
    dut_r = evaluate_and_aggregate_role(by_role[MeasurementRole.DUT_R], params.leak_threshold_db, freqs)

    ref_parts = [x for x in (ref_l, ref_r) if x is not None]
    dut_parts = [x for x in (dut_l, dut_r) if x is not None]

    diag = ChannelDiagnostic()
    diag.leak_rejected_count = sum(x.rejected_count for x in (*ref_parts, *dut_parts))

    # Inspect SNR & THD across DUT sweeps
    dut_sweeps = by_role[MeasurementRole.DUT_L] + by_role[MeasurementRole.DUT_R]
    snrs = [s.snr_db for s in dut_sweeps if s.snr_db is not None]
    if snrs:
        diag.min_snr_db = round(min(snrs), 1)
        if diag.min_snr_db < 30.0:
            diag.warnings.append(
                f"Low sweep SNR ({diag.min_snr_db:.1f} dB < 30 dB). Raise UMC202HD mic gain or quiet the room."
            )

    band_thd = (freqs >= 100.0) & (freqs <= 8000.0)
    max_thd = 0.0
    max_thd_freq = 0.0
    for s in dut_sweeps:
        if s.thd_percent is not None and not s.rejected_as_leak:
            thd_arr = interp_log_freq(np.asarray(s.frequencies), np.asarray(s.thd_percent), freqs)
            idx_local = int(np.argmax(thd_arr[band_thd]))
            val = float(thd_arr[band_thd][idx_local])
            if val > max_thd:
                max_thd = val
                max_thd_freq = float(freqs[band_thd][idx_local])
    if max_thd > 0.0:
        diag.max_thd_percent_100_8k = round(max_thd, 2)
        diag.peak_thd_freq_hz = round(max_thd_freq, 1)
        if max_thd > 5.0:
            diag.hardware_fault_suspected = True
            diag.warnings.append(
                f"High harmonic distortion detected ({max_thd:.1f}% @ {max_thd_freq:.0f} Hz). "
                "Check for driver rub/buzz, loose shell component, or excessive sweep voltage!"
            )
        elif max_thd > 2.5:
            diag.warnings.append(
                f"Elevated THD ({max_thd:.1f}% @ {max_thd_freq:.0f} Hz). Verify sweep volume is modest (~85 dB SPL)."
            )

    # High-confidence Left vs Right DUT channel balance
    lr_diff_db: Optional[np.ndarray] = None
    if dut_l is not None and dut_r is not None:
        # Include absolute sensitivity difference + shape difference
        abs_l = dut_l.median_db + dut_l.raw_level_offset_db
        abs_r = dut_r.median_db + dut_r.raw_level_offset_db
        lr_diff_db = fractional_octave_smooth(freqs, abs_l - abs_r, fraction=1.0 / 6.0)
        band_lr = (freqs >= 50.0) & (freqs <= 8000.0)
        diag.lr_max_diff_db_50_8k = round(float(np.max(np.abs(lr_diff_db[band_lr]))), 2)
        diag.lr_rms_diff_db_50_8k = round(float(np.sqrt(np.mean(lr_diff_db[band_lr] ** 2))), 2)
        if diag.lr_max_diff_db_50_8k > 6.0:
            diag.hardware_fault_suspected = True
            diag.warnings.append(
                f"Severe L/R mismatch ({diag.lr_max_diff_db_50_8k:.1f} dB max between 50 Hz–8 kHz). "
                "Swap cable L/R to confirm whether an earpiece driver or damper is defective."
            )
        elif diag.lr_max_diff_db_50_8k > 2.5:
            diag.warnings.append(
                f"Moderate L/R mismatch ({diag.lr_max_diff_db_50_8k:.1f} dB). Layer 1 channel-balance EQ recommended."
            )

    # Set 4: Depth sensitivity check
    depth_sigma_db: Optional[np.ndarray] = None
    d_sh = evaluate_and_aggregate_role(by_role[MeasurementRole.DEPTH_SHALLOW], params.leak_threshold_db, freqs)
    d_dp = evaluate_and_aggregate_role(by_role[MeasurementRole.DEPTH_DEEP], params.leak_threshold_db, freqs)
    if d_sh is not None and d_dp is not None:
        depth_diff = np.abs(d_dp.median_db - d_sh.median_db)
        depth_sigma_db = fractional_octave_smooth(freqs, 0.5 * depth_diff, fraction=1.0 / 6.0)
        above_1k = (freqs >= 1000.0) & (depth_diff > 2.0)
        if np.any(above_1k):
            diag.depth_break_freq_hz = round(float(freqs[above_1k][0]), 0)
            diag.warnings.append(
                f"Insertion-depth divergence (>2 dB) starts at {diag.depth_break_freq_hz:.0f} Hz; "
                "objective weights automatically reduced above this point."
            )

    if not ref_parts or not dut_parts:
        return None

    ref_med = np.mean([x.median_db for x in ref_parts], axis=0)
    ref_sig = np.sqrt(np.mean([x.mad_sigma_db**2 for x in ref_parts], axis=0))
    dut_med = np.mean([x.median_db for x in dut_parts], axis=0)
    dut_sig = np.sqrt(np.mean([x.mad_sigma_db**2 for x in dut_parts], axis=0))

    delta_jig = dut_med - ref_med

    # Check for deep sharp crossover cancellation null (>12 dB narrow dip in 150 Hz - 4.5 kHz)
    delta_sm = fractional_octave_smooth(freqs, delta_jig, fraction=1.0 / 6.0)
    mid_band = (freqs >= 150.0) & (freqs <= 4500.0)
    min_dip = float(np.min(delta_sm[mid_band]))
    if min_dip < -12.0:
        dip_f = float(freqs[mid_band][int(np.argmin(delta_sm[mid_band]))])
        diag.hardware_fault_suspected = True
        diag.warnings.append(
            f"Deep dip ({min_dip:.1f} dB @ {dip_f:.0f} Hz relative to Blessing 2). "
            "Could indicate inverted driver polarity at crossover or blocked sound bore—do not blindly boost!"
        )

    # Project onto reference database curve (aligned at 500-1000 Hz)
    ref_aligned, _ = align_level(freqs, ref_db_curve, f_low=500.0, f_high=1000.0, target_level_db=0.0)
    objective_est = ref_aligned + delta_jig
    objective_est, _ = align_level(freqs, objective_est, f_low=500.0, f_high=1000.0, target_level_db=0.0)

    # Full epistemic + aleatoric uncertainty budget
    load_floor = compute_epistemic_load_floor(freqs, params)
    ref_unit = compute_ref_unit_variance(freqs, params)
    depth_var = depth_sigma_db**2 if depth_sigma_db is not None else 0.0

    objective_sigma = np.sqrt(dut_sig**2 + ref_sig**2 + depth_var + ref_unit**2 + load_floor**2)

    return ObjectiveSubstitutionOutput(
        objective_est_db=objective_est,
        objective_sigma_db=objective_sigma,
        delta_jig_db=delta_jig,
        lr_diff_db=lr_diff_db,
        depth_sigma_db=depth_sigma_db,
        diagnostics=diag,
    )
