"""End-to-end calibration orchestrator, reference anchor EQ generator, and synthetic demo."""

from __future__ import annotations

import uuid
from typing import Optional

import numpy as np

from .calibration import compute_objective_substitution
from .dsp import CANONICAL_FREQS, align_level, cascade_response_db
from .fusion import aggregate_psychoacoustic_trials, fuse_estimates, validate_reference_frame
from .io_formats import load_bundled_curve
from .models import (
    CalibrationResult,
    ChannelDiagnostic,
    FilterBand,
    MeasurementRole,
    OptimizerConfig,
    PsychoacousticBandPoint,
    PsychoacousticTrial,
    SessionState,
    SineSweepPeakMarker,
    SweepRecord,
)
from .peq_optimizer import (
    apply_preference_tilt,
    compute_regularized_eq_target,
    optimize_lr_channel_balance,
    optimize_peq,
)


def run_calibration(session: SessionState) -> CalibrationResult:
    """Execute full substitution -> psychoacoustic -> Bayesian fusion -> regularized PEQ pipeline."""
    ref_curve = load_bundled_curve(session.reference_id)
    target_curve = load_bundled_curve(session.target_id)
    frame = validate_reference_frame(ref_curve, target_curve)

    freqs = CANONICAL_FREQS
    ref_db, _ = align_level(freqs, np.asarray(ref_curve.db, dtype=np.float64))
    tgt_db_raw, _ = align_level(freqs, np.asarray(target_curve.db, dtype=np.float64))
    tgt_db = apply_preference_tilt(
        freqs,
        tgt_db_raw,
        bass_shelf_db=session.optimizer_config.bass_shelf_preference_db,
        treble_tilt_db=session.optimizer_config.treble_tilt_preference_db,
    )

    stock_var_db: Optional[list[float]] = None
    try:
        stock_var = load_bundled_curve("oratory1990_moondrop_variations_stock_iec711")
        if stock_var.reference_frame == frame:
            sv_aligned, _ = align_level(freqs, np.asarray(stock_var.db, dtype=np.float64))
            stock_var_db = sv_aligned.tolist()
    except Exception:
        pass

    obj_out = compute_objective_substitution(
        session.sweeps,
        ref_db_curve=ref_db,
        params=session.epistemic_params,
        freqs=freqs,
    )

    psy_out = aggregate_psychoacoustic_trials(
        session.psychoacoustic_trials,
        target_curve_db=tgt_db,
        params=session.epistemic_params,
        freqs=freqs,
    )

    diagnostics = obj_out.diagnostics if obj_out is not None else ChannelDiagnostic()
    if obj_out is None and psy_out is None:
        raise ValueError(
            "No measurement data yet. Record or import at least 1 Reference (Blessing 2) + "
            "1 DUT (Variations CIEM) sweep, or add a psychoacoustic matching trial."
        )

    fusion_out = fuse_estimates(
        obj_est_db=obj_out.objective_est_db if obj_out is not None else None,
        obj_sigma_db=obj_out.objective_sigma_db if obj_out is not None else None,
        psy_est=psy_out,
        freqs=freqs,
    )
    if fusion_out.overlap_warning:
        diagnostics.warnings.append(fusion_out.overlap_warning)

    raw_err, confidence, reg_target = compute_regularized_eq_target(
        freqs=freqs,
        fused_est_db=fusion_out.fused_est_db,
        fused_sigma_db=fusion_out.fused_sigma_db,
        target_db=tgt_db_raw,
        config=session.optimizer_config,
    )

    filters, eq_resp_db, preamp_db, max_slope = optimize_peq(
        freqs=freqs,
        reg_target_db=reg_target,
        confidence=confidence,
        config=session.optimizer_config,
        sine_peak_markers=session.sine_peak_markers,
    )

    lr_filters: list[FilterBand] = []
    if session.optimizer_config.enable_lr_balance and obj_out is not None and obj_out.lr_diff_db is not None:
        lr_filters = optimize_lr_channel_balance(freqs, obj_out.lr_diff_db)

    fused_aligned, _ = align_level(freqs, fusion_out.fused_est_db)
    predicted_corrected = fused_aligned + eq_resp_db

    return CalibrationResult(
        reference_frame=frame,
        reference_name=ref_curve.name,
        target_name=target_curve.name,
        frequencies=freqs.tolist(),
        ref_db_curve=ref_db.tolist(),
        target_curve=tgt_db.tolist(),
        stock_variations_curve=stock_var_db,
        objective_est_db=obj_out.objective_est_db.tolist() if obj_out is not None else None,
        objective_sigma_db=obj_out.objective_sigma_db.tolist() if obj_out is not None else None,
        delta_jig_db=obj_out.delta_jig_db.tolist() if obj_out is not None else None,
        lr_diff_db=obj_out.lr_diff_db.tolist() if (obj_out is not None and obj_out.lr_diff_db is not None) else None,
        depth_sigma_db=obj_out.depth_sigma_db.tolist() if (obj_out is not None and obj_out.depth_sigma_db is not None) else None,
        psychoacoustic_est_db=fusion_out.psy_est_db.tolist() if fusion_out.psy_est_db is not None else None,
        psychoacoustic_sigma_db=fusion_out.psy_sigma_db.tolist() if fusion_out.psy_sigma_db is not None else None,
        overlap_z_scores=fusion_out.overlap_z_scores.tolist() if fusion_out.overlap_z_scores is not None else None,
        overlap_max_abs_z=fusion_out.overlap_max_abs_z,
        overlap_warning=fusion_out.overlap_warning,
        fused_est_db=fused_aligned.tolist(),
        fused_sigma_db=fusion_out.fused_sigma_db.tolist(),
        confidence_weight=confidence.tolist(),
        raw_error_db=raw_err.tolist(),
        regularized_target_eq_db=reg_target.tolist(),
        preamp_db=preamp_db,
        filters=filters,
        lr_filters=lr_filters,
        eq_response_db=eq_resp_db.tolist(),
        predicted_corrected_db=predicted_corrected.tolist(),
        max_slope_db_per_oct=max_slope,
        diagnostics=diagnostics,
    )


ANCHOR_DEVICE_MAP: dict[str, tuple[str, str, str]] = {
    "blessing2": (
        "oratory1990_moondrop_blessing_2_iec711",
        "harman_ie_2019v2",
        "Moondrop Blessing 2 (Perceptual Anchor -> Harman IE 2019v2)",
    ),
    "q701": (
        "oratory1990_akg_q701_gras",
        "harman_oe_2018",
        "AKG Q701 (Perceptual Anchor -> Harman OE 2018)",
    ),
    "he400se": (
        "oratory1990_hifiman_he400se_gras",
        "harman_oe_2018",
        "HiFiMAN HE400SE (Perceptual Anchor -> Harman OE 2018)",
    ),
}


def generate_anchor_eq(device_key: str) -> tuple[str, CalibrationResult]:
    """Generate a high-confidence reference EQ for Blessing 2, AKG Q701, or HiFiMAN HE400SE."""
    if device_key not in ANCHOR_DEVICE_MAP:
        raise KeyError(f"Unknown anchor device '{device_key}'. Choose from {list(ANCHOR_DEVICE_MAP)}")

    meas_id, target_id, title = ANCHOR_DEVICE_MAP[device_key]
    meas_curve = load_bundled_curve(meas_id)
    target_curve = load_bundled_curve(target_id)
    frame = validate_reference_frame(meas_curve, target_curve)

    freqs = CANONICAL_FREQS
    meas_db, _ = align_level(freqs, np.asarray(meas_curve.db, dtype=np.float64))
    tgt_db, _ = align_level(freqs, np.asarray(target_curve.db, dtype=np.float64))

    # Standardized Oratory1990 lab data: low uncertainty below 6 kHz, moderate above 8 kHz
    log_f = np.log2(freqs)
    sigma = 0.6 + 3.0 * np.clip((log_f - np.log2(6000.0)) / (np.log2(14000.0) - np.log2(6000.0)), 0.0, 1.0)
    cfg = OptimizerConfig(max_bands=9, shrinkage_lambda=0.25, max_boost_db=6.5, max_subbass_boost_db=8.0)

    raw_err, conf, reg_target = compute_regularized_eq_target(freqs, meas_db, sigma, tgt_db, cfg)
    filters, eq_resp, preamp, max_slope = optimize_peq(freqs, reg_target, conf, cfg)

    res = CalibrationResult(
        reference_frame=frame,
        reference_name=meas_curve.name,
        target_name=target_curve.name,
        frequencies=freqs.tolist(),
        ref_db_curve=meas_db.tolist(),
        target_curve=tgt_db.tolist(),
        fused_est_db=meas_db.tolist(),
        fused_sigma_db=sigma.tolist(),
        confidence_weight=conf.tolist(),
        raw_error_db=raw_err.tolist(),
        regularized_target_eq_db=reg_target.tolist(),
        preamp_db=preamp,
        filters=filters,
        eq_response_db=eq_resp.tolist(),
        predicted_corrected_db=(meas_db + eq_resp).tolist(),
        max_slope_db_per_oct=max_slope,
        diagnostics=ChannelDiagnostic(),
    )
    return title, res


def build_synthetic_demo_session(seed: int = 42) -> tuple[SessionState, np.ndarray]:
    """Create a realistic synthetic CIEM reshell session (with SM58 coloration, 1 leaky seat,
    subtle L/R mismatch, and psychoacoustic trials) to verify & demonstrate the full workflow."""
    rng = np.random.default_rng(seed)
    freqs = CANONICAL_FREQS
    b2_true, _ = align_level(freqs, np.asarray(load_bundled_curve("oratory1990_moondrop_blessing_2_iec711").db))
    var_stock, _ = align_level(freqs, np.asarray(load_bundled_curve("oratory1990_moondrop_variations_stock_iec711").db))
    harman, _ = align_level(freqs, np.asarray(load_bundled_curve("harman_ie_2019v2").db))

    # Realistic reshell degradation relative to stock Variations:
    # - Bloated mid-bass (+4.5 dB @ 160 Hz, Q=1.1) from altered DD chamber
    # - Recessed upper mids (-4.0 dB @ 2.2 kHz, Q=1.4) from longer bore tube
    # - Harsh undamped treble resonance (+6.5 dB @ 6.2 kHz, Q=3.5) from missing Knowles damper
    # - Personal deep-CIEM canal resonance peak (+5.5 dB @ 9.4 kHz, Q=6.5)
    defect_flts = [
        FilterBand(filter_type="PK", freq_hz=160.0, gain_db=4.5, q=1.1),
        FilterBand(filter_type="PK", freq_hz=2200.0, gain_db=-4.0, q=1.4),
        FilterBand(filter_type="PK", freq_hz=6200.0, gain_db=6.5, q=3.5),
        FilterBand(filter_type="PK", freq_hz=9400.0, gain_db=5.5, q=6.5),
    ]
    var_ciem_true = var_stock + cascade_response_db(defect_flts, freqs=freqs)
    var_ciem_true, _ = align_level(freqs, var_ciem_true)

    # Simulated unknown SM58 bare-R59 + coupler transfer function (proximity boost + presence peak + HF rolloff)
    sm58_jig_tf = cascade_response_db(
        [
            FilterBand(filter_type="LSC", freq_hz=180.0, gain_db=4.5, q=0.7),
            FilterBand(filter_type="LSC", freq_hz=180.0, gain_db=4.0, q=0.7),
            FilterBand(filter_type="PK", freq_hz=4200.0, gain_db=5.5, q=1.8),
            FilterBand(filter_type="HSC", freq_hz=9500.0, gain_db=-10.0, q=0.8),
        ],
        freqs=freqs,
    )

    sweeps: list[SweepRecord] = []

    def _make_sweep(role: MeasurementRole, label: str, base_db: np.ndarray, leak: bool = False, extra_db=0.0):
        noise = rng.normal(0.0, 0.25, size=len(freqs))
        curve = base_db + sm58_jig_tf + extra_db + noise
        if leak:
            # Acoustic seal leak drops bass below 250 Hz
            curve += cascade_response_db(
                [FilterBand(filter_type="LSC", freq_hz=180.0, gain_db=-6.5, q=0.7)], freqs=freqs
            )
        thd = np.clip(0.35 + 0.4 * (60.0 / freqs) ** 1.2 + rng.normal(0.0, 0.05, size=len(freqs)), 0.1, 3.0)
        return SweepRecord(
            id=str(uuid.uuid4())[:8],
            role=role,
            label=label,
            frequencies=freqs.tolist(),
            magnitude_db=curve.tolist(),
            thd_percent=thd.tolist(),
            snr_db=52.0,
            peak_dbfs=-14.2,
        )

    # 5 Blessing 2 seats (4 clean + 1 leaky seat to test automated rejection)
    for i in range(4):
        sweeps.append(_make_sweep(MeasurementRole.REF_L, f"Blessing2 L Seat {i+1}", b2_true))
    sweeps.append(_make_sweep(MeasurementRole.REF_L, "Blessing2 L Seat 5 (Leaky)", b2_true, leak=True))

    # 4 Variations CIEM Left seats + 4 Right seats (Right has +2.2 dB excess @ 2.5 kHz to demo Layer 1)
    lr_asym = cascade_response_db([FilterBand(filter_type="PK", freq_hz=2500.0, gain_db=-2.2, q=1.5)], freqs=freqs)
    # Add realistic SM58 high-frequency load mismatch artifact above 5 kHz so we can verify fusion handles it!
    hf_coupler_artifact = cascade_response_db(
        [FilterBand(filter_type="PK", freq_hz=6800.0, gain_db=4.5, q=3.0)], freqs=freqs
    )
    for i in range(4):
        sweeps.append(_make_sweep(MeasurementRole.DUT_L, f"Variations CIEM L Seat {i+1}", var_ciem_true + hf_coupler_artifact))
        sweeps.append(
            _make_sweep(
                MeasurementRole.DUT_R,
                f"Variations CIEM R Seat {i+1}",
                var_ciem_true + hf_coupler_artifact + lr_asym,
            )
        )

    # Depth sensitivity sweeps
    sweeps.append(_make_sweep(MeasurementRole.DEPTH_SHALLOW, "CIEM Shallow (-2mm)", var_ciem_true))
    sweeps.append(
        _make_sweep(
            MeasurementRole.DEPTH_DEEP,
            "CIEM Deep (+2mm)",
            var_ciem_true + cascade_response_db([FilterBand(filter_type="PK", freq_hz=5600.0, gain_db=4.8, q=2.5)], freqs=freqs),
        )
    )

    # 3 blind narrowband psychoacoustic matching trials (1.6 kHz .. 12.5 kHz) reflecting TRUE in-ear CIEM excess
    iso_bands = [1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0]
    true_excess_vs_harman = var_ciem_true - harman
    trials = []
    for t_i in range(3):
        pts = []
        for bf in iso_bands:
            idx = int(np.argmin(np.abs(freqs - bf)))
            val = float(true_excess_vs_harman[idx] + rng.normal(0.0, 0.8))
            pts.append(PsychoacousticBandPoint(freq_hz=bf, perceived_excess_db=round(val, 2)))
        trials.append(PsychoacousticTrial(id=f"trial_{t_i+1}", label=f"Blind Trial {t_i+1}", points=pts))

    session = SessionState(
        session_name="demo_variations_ciem_harman2019v2",
        reference_id="oratory1990_moondrop_blessing_2_iec711",
        target_id="harman_ie_2019v2",
        sweeps=sweeps,
        psychoacoustic_trials=trials,
        sine_peak_markers=[
            SineSweepPeakMarker(
                freq_hz=9400.0,
                estimated_excess_db=4.5,
                q=6.5,
                notes="Sharp deep-CIEM canal resonance found via slow sine sweep",
            )
        ],
    )
    return session, var_ciem_true
