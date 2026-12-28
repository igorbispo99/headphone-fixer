"""Reference-frame guard, psychoacoustic curve modeling, overlap z-test, and Bayesian fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .dsp import CANONICAL_FREQS, align_level, fractional_octave_smooth
from .models import EpistemicParameters, FrequencyCurve, PsychoacousticTrial, ReferenceFrame


@dataclass
class PsychoacousticEstimate:
    est_db: np.ndarray
    sigma_db: np.ndarray
    valid_min_hz: float
    valid_max_hz: float


@dataclass
class FusionOutput:
    fused_est_db: np.ndarray
    fused_sigma_db: np.ndarray
    psy_est_db: Optional[np.ndarray]
    psy_sigma_db: Optional[np.ndarray]
    overlap_z_scores: Optional[np.ndarray]
    overlap_max_abs_z: Optional[float]
    overlap_warning: Optional[str]


def validate_reference_frame(ref_curve: FrequencyCurve, target_curve: FrequencyCurve) -> ReferenceFrame:
    """Enforce strict coupler-standard lock: never subtract an IEC-711 curve from a 5128 target."""
    if (
        ref_curve.reference_frame != ReferenceFrame.UNSPECIFIED
        and target_curve.reference_frame != ReferenceFrame.UNSPECIFIED
        and ref_curve.reference_frame != target_curve.reference_frame
    ):
        raise ValueError(
            f"Reference-frame mismatch! Reference '{ref_curve.name}' uses "
            f"{ref_curve.reference_frame.value}, but Target '{target_curve.name}' uses "
            f"{target_curve.reference_frame.value}. Always pair curves from the exact same "
            "coupler standard (e.g. IEC 60318-4 / 711 with Harman IE 2019v2)."
        )
    return (
        ref_curve.reference_frame
        if ref_curve.reference_frame != ReferenceFrame.UNSPECIFIED
        else target_curve.reference_frame
    )


def aggregate_psychoacoustic_trials(
    trials: list[PsychoacousticTrial],
    target_curve_db: np.ndarray,
    params: EpistemicParameters,
    freqs: np.ndarray = CANONICAL_FREQS,
) -> Optional[PsychoacousticEstimate]:
    """Convert multi-trial 1/3-oct narrowband matching into an implied FR curve + sigma(f)."""
    valid_trials = [t for t in trials if len(t.points) >= 2]
    if not valid_trials:
        return None

    target_aligned, _ = align_level(freqs, target_curve_db, f_low=500.0, f_high=1000.0, target_level_db=0.0)

    trial_excess_curves = []
    min_f_all = []
    max_f_all = []

    log_canon = np.log2(freqs)
    for trial in valid_trials:
        pts = sorted(trial.points, key=lambda p: p.freq_hz)
        pt_f = np.asarray([p.freq_hz for p in pts], dtype=np.float64)
        pt_val = np.asarray([p.perceived_excess_db for p in pts], dtype=np.float64)
        min_f_all.append(float(pt_f[0]))
        max_f_all.append(float(pt_f[-1]))

        # Interpolate excess dB inside measured band, gracefully decaying toward 0 outside
        interp_ex = np.interp(log_canon, np.log2(pt_f), pt_val)
        interp_ex = fractional_octave_smooth(freqs, interp_ex, fraction=1.0 / 4.0)
        trial_excess_curves.append(interp_ex)

    stack = np.vstack(trial_excess_curves)
    median_excess = np.median(stack, axis=0)
    if stack.shape[0] >= 2:
        trial_mad = 1.4826 * np.median(np.abs(stack - median_excess[None, :]), axis=0)
        trial_sigma = np.maximum(trial_mad, 0.5)
    else:
        # Single trial has unmeasured perceptual repeatability; penalize conservatively
        trial_sigma = np.full_like(median_excess, 2.0)

    valid_min = float(np.median(min_f_all))
    valid_max = float(np.median(max_f_all))

    # Floor rises slightly above 8 kHz and blows up outside the psychoacoustically tested range
    log_f = np.log2(freqs)
    t_hi = np.clip((log_f - np.log2(8000.0)) / (np.log2(14000.0) - np.log2(8000.0)), 0.0, 1.0)
    psy_floor = params.psy_floor_mid_db + (params.psy_floor_high_db - params.psy_floor_mid_db) * t_hi

    # Smoothly inflate sigma outside [valid_min, valid_max] so perceptual data never overrides
    # bands the user didn't actually test (e.g. sub-bass < 1 kHz)
    oct_below = np.maximum(0.0, np.log2(valid_min) - log_f)
    oct_above = np.maximum(0.0, log_f - np.log2(valid_max))
    out_of_band_penalty = 25.0 * (oct_below + oct_above)

    sigma_total = np.sqrt(trial_sigma**2 + psy_floor**2) + out_of_band_penalty
    # If DUT sounded +excess dB louder than target, implied DUT level = Target + excess
    est_db = target_aligned + median_excess
    return PsychoacousticEstimate(
        est_db=est_db,
        sigma_db=sigma_total,
        valid_min_hz=valid_min,
        valid_max_hz=valid_max,
    )


def fuse_estimates(
    obj_est_db: Optional[np.ndarray],
    obj_sigma_db: Optional[np.ndarray],
    psy_est: Optional[PsychoacousticEstimate],
    freqs: np.ndarray = CANONICAL_FREQS,
) -> FusionOutput:
    """Inverse-variance (precision-weighted) fusion with 1.5-4 kHz overlap consistency z-test."""
    if obj_est_db is None and psy_est is None:
        raise ValueError("Cannot fuse: provide at least objective sweeps or psychoacoustic trials.")

    if obj_est_db is not None and psy_est is None:
        assert obj_sigma_db is not None
        return FusionOutput(
            fused_est_db=obj_est_db.copy(),
            fused_sigma_db=obj_sigma_db.copy(),
            psy_est_db=None,
            psy_sigma_db=None,
            overlap_z_scores=None,
            overlap_max_abs_z=None,
            overlap_warning=None,
        )

    if obj_est_db is None and psy_est is not None:
        return FusionOutput(
            fused_est_db=psy_est.est_db.copy(),
            fused_sigma_db=psy_est.sigma_db.copy(),
            psy_est_db=psy_est.est_db.copy(),
            psy_sigma_db=psy_est.sigma_db.copy(),
            overlap_z_scores=None,
            overlap_max_abs_z=None,
            overlap_warning=None,
        )

    assert obj_est_db is not None and obj_sigma_db is not None and psy_est is not None
    w_obj = 1.0 / np.maximum(obj_sigma_db, 0.25) ** 2
    w_psy = 1.0 / np.maximum(psy_est.sigma_db, 0.25) ** 2

    fused_est = (w_obj * obj_est_db + w_psy * psy_est.est_db) / (w_obj + w_psy)
    fused_sigma = np.sqrt(1.0 / (w_obj + w_psy))

    # Overlap consistency z-score in [1500 Hz, 4000 Hz] where both estimators are active
    z_all = (obj_est_db - psy_est.est_db) / np.sqrt(obj_sigma_db**2 + psy_est.sigma_db**2)
    overlap_mask = (
        (freqs >= max(1500.0, psy_est.valid_min_hz))
        & (freqs <= min(4000.0, psy_est.valid_max_hz))
    )
    overlap_max_abs_z: Optional[float] = None
    overlap_warning: Optional[str] = None
    if np.any(overlap_mask):
        z_ov = z_all[overlap_mask]
        overlap_max_abs_z = round(float(np.max(np.abs(z_ov))), 2)
        frac_high = float(np.mean(np.abs(z_ov) > 2.0))
        if overlap_max_abs_z > 2.0 and frac_high > 0.25:
            peak_f = float(freqs[overlap_mask][int(np.argmax(np.abs(z_ov)))])
            overlap_warning = (
                f"Overlap discrepancy between SM58 substitution and psychoacoustic matching "
                f"(max |z| = {overlap_max_abs_z:.2f} @ {peak_f:.0f} Hz). Check Blessing 2 wax guard, "
                "CIEM silicone collar seal on the SM58 jig, or in-ear seal vs. jig depth."
            )

    return FusionOutput(
        fused_est_db=fused_est,
        fused_sigma_db=fused_sigma,
        psy_est_db=psy_est.est_db.copy(),
        psy_sigma_db=psy_est.sigma_db.copy(),
        overlap_z_scores=z_all,
        overlap_max_abs_z=overlap_max_abs_z,
        overlap_warning=overlap_warning,
    )
