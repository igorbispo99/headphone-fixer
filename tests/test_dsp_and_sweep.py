"""Unit tests for Farina ESS deconvolution, THD extraction, RBJ biquads, and min-phase FIR."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from headphone_fixer.dsp import CANONICAL_FREQS, cascade_response_db, generate_min_phase_fir, rbj_biquad_coeffs
from headphone_fixer.models import FilterBand
from headphone_fixer.sweep import deconvolve_ess, generate_ess


def test_ess_unity_loopback_with_usb_latency():
    fs = 48000
    padded, core = generate_ess(fs=fs, duration=3.0, amplitude=0.2)
    # Simulate 3,450 samples (~72 ms) of separate USB DAC/ADC round-trip latency
    delayed = np.concatenate([np.zeros(3450), padded])
    res = deconvolve_ess(delayed, core, fs=fs)

    freqs = np.asarray(res["frequencies"])
    mag = np.asarray(res["magnitude_db"])
    band = (freqs >= 45.0) & (freqs <= 16000.0)
    assert np.max(np.abs(mag[band])) < 0.25, f"Loopback ripple too high: {np.max(np.abs(mag[band])):.3f} dB"
    assert res["snr_db"] > 45.0


def test_ess_recovers_known_biquad_perturbation():
    fs = 48000
    padded, core = generate_ess(fs=fs, duration=3.0, amplitude=0.15)
    b, a = rbj_biquad_coeffs("PK", freq_hz=1000.0, gain_db=6.0, q=1.5, fs=fs)
    filtered = lfilter(b, a, padded)
    delayed = np.concatenate([np.zeros(1200), filtered])

    res = deconvolve_ess(delayed, core, fs=fs)
    freqs = np.asarray(res["frequencies"])
    mag = np.asarray(res["magnitude_db"])
    expected = cascade_response_db([FilterBand(filter_type="PK", freq_hz=1000.0, gain_db=6.0, q=1.5)], freqs, fs=fs)

    band = (freqs >= 50.0) & (freqs <= 14000.0)
    max_err = float(np.max(np.abs(mag[band] - expected[band])))
    assert max_err < 0.35, f"Perturbation recovery error too high: {max_err:.3f} dB"


def test_ess_detects_nonlinear_harmonic_distortion():
    fs = 48000
    padded, core = generate_ess(fs=fs, duration=3.5, amplitude=0.4)
    # Add quadratic nonlinearity: y = x + 0.12 * x^2 -> H2/H1 ≈ 0.5 * 0.12 * A = 0.024 (2.4% THD)
    distorted = padded + 0.12 * (padded**2)
    res = deconvolve_ess(distorted, core, fs=fs)

    freqs = np.asarray(res["frequencies"])
    thd = np.asarray(res["thd_percent"])
    mid = (freqs >= 200.0) & (freqs <= 4000.0)
    median_thd = float(np.median(thd[mid]))
    # Exact analytical H2/H1 for A*sin(wt) + c*(A*sin(wt))^2 is (c*A/2) = 2.4%
    assert 1.5 < median_thd < 3.5, f"Unexpected extracted THD: {median_thd:.2f}%"


def test_min_phase_fir_matches_magnitude_and_is_causal():
    flts = [
        FilterBand(filter_type="LSC", freq_hz=105.0, gain_db=4.0, q=0.707),
        FilterBand(filter_type="PK", freq_hz=3000.0, gain_db=-5.0, q=2.0),
    ]
    target_resp = cascade_response_db(flts, CANONICAL_FREQS, fs=48000, preamp_db=-4.5)
    ir = generate_min_phase_fir(CANONICAL_FREQS, target_resp, fs=48000, num_taps=4096)

    # Minimum phase concentrates main impulse energy near t=0 (first 50 samples)
    peak_idx = int(np.argmax(np.abs(ir)))
    assert peak_idx < 32, f"Expected causal min-phase peak near sample 0, got {peak_idx}"

    spec = np.fft.rfft(ir, n=16384)
    fft_f = np.fft.rfftfreq(16384, d=1.0 / 48000)
    fir_db = 20.0 * np.log10(np.maximum(np.abs(spec), 1e-12))
    fir_interp = np.interp(np.log2(CANONICAL_FREQS), np.log2(fft_f[1:]), fir_db[1:])

    band = (CANONICAL_FREQS >= 80.0) & (CANONICAL_FREQS <= 14000.0)
    assert float(np.max(np.abs(fir_interp[band] - target_resp[band]))) < 0.5
