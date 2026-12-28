"""Tests for SM58 substitution cancellation, leak rejection, frame guards, fusion, and PEQ."""

from __future__ import annotations

import numpy as np
import pytest

from headphone_fixer.calibration import compute_objective_substitution
from headphone_fixer.dsp import CANONICAL_FREQS, align_level, cascade_response_db
from headphone_fixer.fusion import validate_reference_frame
from headphone_fixer.io_formats import load_bundled_curve
from headphone_fixer.models import (
    EpistemicParameters,
    FilterBand,
    MeasurementRole,
    PsychoacousticBandPoint,
    PsychoacousticTrial,
    SweepRecord,
)
from headphone_fixer.pipeline import build_synthetic_demo_session, run_calibration


def test_sm58_transfer_function_cancels_in_substitution():
    freqs = CANONICAL_FREQS
    ref_true = np.asarray(load_bundled_curve("oratory1990_moondrop_blessing_2_iec711").db)
    ref_true, _ = align_level(freqs, ref_true)

    known_diff = cascade_response_db([FilterBand(filter_type="PK", freq_hz=300.0, gain_db=5.0, q=1.2)], freqs)
    dut_true, _ = align_level(freqs, ref_true + known_diff)

    # Huge unknown SM58 coloration (+11 dB proximity + presence + rolloff)
    sm58_color = cascade_response_db(
        [
            FilterBand(filter_type="LSC", freq_hz=200.0, gain_db=5.5, q=0.7),
            FilterBand(filter_type="LSC", freq_hz=200.0, gain_db=5.5, q=0.7),
            FilterBand(filter_type="PK", freq_hz=4000.0, gain_db=7.0, q=2.0),
            FilterBand(filter_type="HSC", freq_hz=9000.0, gain_db=-12.0, q=0.8),
        ],
        freqs,
    )

    sweeps = [
        SweepRecord(id="r1", role=MeasurementRole.REF_L, label="Ref 1", frequencies=freqs.tolist(), magnitude_db=(ref_true + sm58_color).tolist()),
        SweepRecord(id="r2", role=MeasurementRole.REF_L, label="Ref 2", frequencies=freqs.tolist(), magnitude_db=(ref_true + sm58_color).tolist()),
        SweepRecord(id="d1", role=MeasurementRole.DUT_L, label="DUT 1", frequencies=freqs.tolist(), magnitude_db=(dut_true + sm58_color).tolist()),
        SweepRecord(id="d2", role=MeasurementRole.DUT_L, label="DUT 2", frequencies=freqs.tolist(), magnitude_db=(dut_true + sm58_color).tolist()),
    ]
    out = compute_objective_substitution(sweeps, ref_true, EpistemicParameters(), freqs)
    assert out is not None
    assert float(np.max(np.abs(out.objective_est_db - dut_true))) < 1e-6


def test_reference_frame_guard_blocks_cross_coupler_mixing():
    b2_711 = load_bundled_curve("oratory1990_moondrop_blessing_2_iec711")
    harman_oe = load_bundled_curve("harman_oe_2018")
    with pytest.raises(ValueError, match="Reference-frame mismatch"):
        validate_reference_frame(b2_711, harman_oe)


def test_overlap_z_score_flags_severe_disagreement():
    session, _ = build_synthetic_demo_session()
    # Replace psychoacoustic trials with wildly conflicting +11 dB discrepancy at 2-3 kHz
    session.psychoacoustic_trials = [
        PsychoacousticTrial(
            id=f"bad_{i}",
            points=[
                PsychoacousticBandPoint(freq_hz=1600.0, perceived_excess_db=10.5),
                PsychoacousticBandPoint(freq_hz=2000.0, perceived_excess_db=11.0),
                PsychoacousticBandPoint(freq_hz=2500.0, perceived_excess_db=11.0),
                PsychoacousticBandPoint(freq_hz=3150.0, perceived_excess_db=10.5),
                PsychoacousticBandPoint(freq_hz=4000.0, perceived_excess_db=10.0),
            ],
        )
        for i in range(3)
    ]
    res = run_calibration(session)
    assert res.overlap_max_abs_z is not None and res.overlap_max_abs_z > 2.0
    assert res.overlap_warning is not None


def test_synthetic_ciem_demo_end_to_end_accuracy_and_safeguards():
    session, true_ciem = build_synthetic_demo_session()
    res = run_calibration(session)

    # 1. Automated leak rejection caught the simulated leaky Blessing 2 seat
    assert res.diagnostics.leak_rejected_count == 1
    assert any(s.rejected_as_leak for s in session.sweeps)

    # 2. Depth sensitivity caught the simulated 5.6 kHz coupler divergence
    assert res.diagnostics.depth_break_freq_hz is not None
    assert 3000.0 <= res.diagnostics.depth_break_freq_hz <= 7000.0

    # 3. Layer 1 L/R balance detected the simulated 2.2 dB asymmetry
    assert res.diagnostics.lr_max_diff_db_50_8k is not None
    assert 1.5 <= res.diagnostics.lr_max_diff_db_50_8k <= 3.5
    assert len(res.lr_filters) >= 1

    # 4. Overlap consistency passed (no false alarm on consistent synthetic data)
    assert res.overlap_warning is None

    # 5. Physical safety guardrails strictly enforced
    cfg = session.optimizer_config
    assert res.max_slope_db_per_oct <= cfg.max_slope_db_per_oct + 1.0
    for flt in res.filters:
        if flt.layer == "tonal" and flt.gain_db > 0:
            max_b = cfg.max_subbass_boost_db if flt.freq_hz < 200.0 else cfg.max_boost_db
            assert flt.gain_db <= max_b + 1e-3
            if flt.filter_type == "PK" and flt.freq_hz >= 4000.0:
                assert flt.q <= cfg.max_q_boost_high + 1e-3
    eq_arr = np.asarray(res.eq_response_db)
    assert res.preamp_db <= -(max(0.0, float(np.max(eq_arr))) + cfg.preamp_headroom_db) + 0.02

    # 6. Applying generated EQ to the *true* degraded CIEM substantially improves accuracy vs Harman IE 2019v2!
    freqs = np.asarray(res.frequencies)
    harman = np.asarray(res.target_curve)
    band = (freqs >= 35.0) & (freqs <= 10500.0)
    rms_before = float(np.sqrt(np.mean((true_ciem[band] - harman[band]) ** 2)))
    corrected_true = true_ciem + eq_arr
    corrected_true, _ = align_level(freqs, corrected_true)
    rms_after = float(np.sqrt(np.mean((corrected_true[band] - harman[band]) ** 2)))
    assert rms_after < rms_before * 0.5, f"EQ failed to reduce true RMS error: {rms_before:.2f} -> {rms_after:.2f} dB"
