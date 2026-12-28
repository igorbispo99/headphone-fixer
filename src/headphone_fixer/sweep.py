"""Farina Exponential Sine Sweep (ESS) engine, THD extraction, and dual-device capture."""

from __future__ import annotations

import math
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

from .dsp import CANONICAL_FREQS, DEFAULT_FS, fractional_octave_smooth, interp_log_freq
from .models import MeasurementRole, SweepRecord


def generate_ess(
    fs: int = DEFAULT_FS,
    duration: float = 4.0,
    f_start: float = 14.0,
    f_end: float = 22000.0,
    amplitude: float = 0.05,
    pre_silence: float = 0.35,
    post_silence: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Farina exponential sine sweep (padded playback array, raw sweep core)."""
    n_sweep = int(round(duration * fs))
    t = np.arange(n_sweep, dtype=np.float64) / fs
    ln_ratio = math.log(f_end / f_start)
    k = duration / ln_ratio
    phase = 2.0 * math.pi * f_start * k * (np.exp(t / k) - 1.0)
    sweep = np.sin(phase)

    # Smooth 45 ms low-end fade-in (below 20 Hz) and 15 ms high-end fade-out to eliminate Fresnel ripple
    fade_in_len = min(int(0.045 * fs), n_sweep // 8)
    fade_out_len = min(int(0.015 * fs), n_sweep // 10)
    if fade_in_len > 1:
        sweep[:fade_in_len] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in_len)))
    if fade_out_len > 1:
        sweep[-fade_out_len:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out_len)))

    sweep_scaled = (sweep * float(amplitude)).astype(np.float64)
    n_pre = int(round(pre_silence * fs))
    n_post = int(round(post_silence * fs))
    padded = np.concatenate(
        [np.zeros(n_pre, dtype=np.float64), sweep_scaled, np.zeros(n_post, dtype=np.float64)]
    )
    return padded, sweep_scaled


def build_ess_inverse_filter(
    sweep_core: np.ndarray,
    fs: int = DEFAULT_FS,
    f_start: float = 14.0,
    f_end: float = 22000.0,
) -> np.ndarray:
    """Build unity-gain Farina inverse filter for linear convolution deconvolution."""
    n_sweep = len(sweep_core)
    duration = n_sweep / fs
    t = np.arange(n_sweep, dtype=np.float64) / fs
    ln_ratio = math.log(f_end / f_start)
    # Time-reversed sweep with -6 dB/octave decay envelope
    envelope = np.exp(-t * ln_ratio / duration)
    inv = sweep_core[::-1] * envelope

    # Normalize so deconvolving sweep_core with inv produces exact 0.0 dB at 1 kHz
    ir_ref = fftconvolve(sweep_core, inv, mode="full")
    peak = int(np.argmax(np.abs(ir_ref)))
    half_win = min(2048, peak, len(ir_ref) - peak - 1)
    win_ir = ir_ref[peak - half_win : peak + half_win]
    spec = np.fft.rfft(win_ir, n=8192)
    freqs = np.fft.rfftfreq(8192, d=1.0 / fs)
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    gain_1k = float(np.abs(spec[idx_1k]))
    if gain_1k > 0:
        inv /= gain_1k
    return inv


def deconvolve_ess(
    recorded: np.ndarray,
    sweep_core: np.ndarray,
    fs: int = DEFAULT_FS,
    f_start: float = 14.0,
    f_end: float = 22000.0,
    target_freqs: np.ndarray = CANONICAL_FREQS,
) -> dict[str, Any]:
    """Deconvolve recorded ESS to extract linear FR, 2nd/3rd harmonic distortion, THD%, and SNR."""
    rec = np.asarray(recorded, dtype=np.float64).ravel()
    peak_dbfs = float(20.0 * np.log10(max(float(np.max(np.abs(rec))), 1e-12)))

    inv = build_ess_inverse_filter(sweep_core, fs=fs, f_start=f_start, f_end=f_end)
    h = fftconvolve(rec, inv, mode="full")
    peak_idx = int(np.argmax(np.abs(h)))

    duration = len(sweep_core) / fs
    ln_ratio = math.log(f_end / f_start)
    dt2_samples = int(round(duration * math.log(2.0) / ln_ratio * fs))
    dt3_samples = int(round(duration * math.log(3.0) / ln_ratio * fs))

    # Wide linear impulse window keeping clean margin before h2 arrives
    pre_win = min(2048, dt2_samples // 3, peak_idx)
    post_win = min(8192, len(h) - peak_idx)
    ir_lin = h[peak_idx - pre_win : peak_idx + post_win].copy()
    # Gentle cosine tapers on both ends suppress truncation ripple down to <30 Hz
    left_taper = min(256, pre_win // 3)
    if left_taper > 4:
        ir_lin[:left_taper] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, left_taper)))
    right_taper = min(1024, len(ir_lin) // 4)
    if right_taper > 4:
        ir_lin[-right_taper:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, right_taper)))

    n_fft = 32768
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    h1_spec = np.abs(np.fft.rfft(ir_lin, n=n_fft))
    h1_db_raw = 20.0 * np.log10(np.maximum(h1_spec, 1e-12))

    # Map onto canonical log-frequency grid with light 1/24-oct anti-ripple smoothing
    mag_db = interp_log_freq(fft_freqs[1:], h1_db_raw[1:], target_freqs)
    mag_db = fractional_octave_smooth(target_freqs, mag_db, fraction=1.0 / 24.0)

    # Extract H2 and H3 harmonic impulse responses at Farina negative offsets
    def _extract_harmonic(order: int, dt_samples: int) -> np.ndarray:
        center = peak_idx - dt_samples
        # Window size must stay well clear of adjacent harmonic orders
        gap = abs(dt3_samples - dt2_samples) if order >= 2 else dt2_samples
        w_pre = min(256, gap // 4)
        w_post = min(1024, gap // 3)
        if center - w_pre < 0 or center + w_post > len(h):
            return np.full_like(target_freqs, 1e-12)
        seg = h[center - w_pre : center + w_post].copy()
        win = np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
        # Compensate Hann window coherent gain (0.5)
        spec /= 0.5
        # Harmonic order k at fundamental f appears at FFT frequency k*f
        harm_freqs = target_freqs * order
        valid = harm_freqs < (fs * 0.47)
        out = np.full_like(target_freqs, 1e-12)
        if np.any(valid):
            out[valid] = np.interp(harm_freqs[valid], fft_freqs, spec)
        return out

    h1_at_canon = 10.0 ** (mag_db / 20.0)
    h2_lin = _extract_harmonic(2, dt2_samples)
    h3_lin = _extract_harmonic(3, dt3_samples)

    # Smooth harmonic spectra to 1/6 octave for clean THD readout
    h2_db = fractional_octave_smooth(
        target_freqs, 20.0 * np.log10(np.maximum(h2_lin, 1e-12)), fraction=1.0 / 6.0
    )
    h3_db = fractional_octave_smooth(
        target_freqs, 20.0 * np.log10(np.maximum(h3_lin, 1e-12)), fraction=1.0 / 6.0
    )
    h2_sm = 10.0 ** (h2_db / 20.0)
    h3_sm = 10.0 ** (h3_db / 20.0)
    thd_pct = 100.0 * np.sqrt(h2_sm**2 + h3_sm**2) / np.maximum(h1_at_canon, 1e-12)
    # Above fs/6 (~8 kHz), 3rd harmonic exceeds Nyquist; mask > 10 kHz gracefully
    thd_pct = np.clip(thd_pct, 0.0, 100.0)

    # Estimate broadband SNR from impulse peak window vs quiet region far after impulse tail
    noise_start = min(peak_idx + post_win + 2048, len(h) - 1024)
    noise_seg = h[noise_start : min(noise_start + 4096, len(h))]
    if len(noise_seg) > 256 and np.std(noise_seg) > 1e-12:
        sig_slice = ir_lin[max(0, pre_win - 128) : min(len(ir_lin), pre_win + 896)]
        sig_rms = float(np.sqrt(np.mean(sig_slice**2)))
        noise_rms = float(np.sqrt(np.mean(noise_seg**2)))
        snr_db = float(20.0 * np.log10(max(sig_rms / max(noise_rms, 1e-12), 1e-6)))
    else:
        snr_db = 60.0

    return {
        "frequencies": target_freqs.tolist(),
        "magnitude_db": mag_db.tolist(),
        "thd_percent": thd_pct.tolist(),
        "h2_db": h2_db.tolist(),
        "h3_db": h3_db.tolist(),
        "snr_db": round(snr_db, 1),
        "peak_dbfs": round(peak_dbfs, 1),
        "peak_idx": peak_idx,
    }


def _try_import_sounddevice():
    try:
        import sounddevice as sd

        return sd
    except Exception:
        return None


def list_audio_devices() -> dict[str, Any]:
    """List available input and output audio devices via sounddevice or PipeWire/ALSA fallback."""
    sd = _try_import_sounddevice()
    if sd is not None:
        devs = sd.query_devices()
        default_in, default_out = sd.default.device
        inputs = []
        outputs = []
        for idx, d in enumerate(devs):
            entry = {
                "id": str(idx),
                "name": d["name"],
                "channels": int(d["max_input_channels"] if d["max_input_channels"] > 0 else d["max_output_channels"]),
                "sample_rate": int(d["default_samplerate"]),
                "backend": "sounddevice",
            }
            if d["max_input_channels"] > 0:
                inputs.append({**entry, "channels": int(d["max_input_channels"]), "is_default": idx == default_in})
            if d["max_output_channels"] > 0:
                outputs.append({**entry, "channels": int(d["max_output_channels"]), "is_default": idx == default_out})
        return {"backend": "sounddevice", "inputs": inputs, "outputs": outputs, "available": True}

    # Linux PipeWire / PulseAudio fallback via pw-dump or pactl + pw-play/pw-record
    if shutil.which("pw-play") and shutil.which("pw-record"):
        import json

        inputs = [{"id": "default", "name": "System Default PipeWire Input (e.g. UMC202HD)", "channels": 2, "sample_rate": 48000, "backend": "pipewire", "is_default": True}]
        outputs = [{"id": "default", "name": "System Default PipeWire Output (e.g. Low-Z DAC)", "channels": 2, "sample_rate": 48000, "backend": "pipewire", "is_default": True}]
        found_via_pw = False
        if shutil.which("pw-dump"):
            try:
                raw = subprocess.check_output(["pw-dump"], text=True, timeout=3)
                objs = json.loads(raw)
                for obj in objs:
                    props = obj.get("info", {}).get("props", {})
                    media_class = props.get("media.class", "")
                    node_name = props.get("node.name")
                    desc = props.get("node.description") or node_name
                    if not node_name:
                        continue
                    if media_class == "Audio/Source":
                        inputs.append({"id": node_name, "name": desc, "channels": 2, "sample_rate": 48000, "backend": "pipewire", "is_default": False})
                        found_via_pw = True
                    elif media_class == "Audio/Sink":
                        outputs.append({"id": node_name, "name": desc, "channels": 2, "sample_rate": 48000, "backend": "pipewire", "is_default": False})
                        found_via_pw = True
            except Exception:
                pass
        if not found_via_pw and shutil.which("pactl"):
            for kind, target in (("sources", inputs), ("sinks", outputs)):
                try:
                    out = subprocess.check_output(["pactl", "list", "short", kind], text=True, timeout=3)
                    for line in out.splitlines():
                        parts = line.split("\t")
                        if len(parts) >= 2 and ".monitor" not in parts[1]:
                            target.append(
                                {
                                    "id": parts[1],
                                    "name": parts[1],
                                    "channels": 2,
                                    "sample_rate": 48000,
                                    "backend": "pipewire",
                                    "is_default": False,
                                }
                            )
                except Exception:
                    pass
        return {
            "backend": "pipewire",
            "inputs": inputs,
            "outputs": outputs,
            "available": True,
            "note": "Running via PipeWire CLI backend (install libportaudio2 for native PortAudio).",
        }

    return {
        "backend": "none",
        "inputs": [],
        "outputs": [],
        "available": False,
        "note": "No live audio backend detected. Install libportaudio2 or import REW .txt sweeps.",
    }


def capture_live_sweep(
    role: MeasurementRole,
    label: str,
    input_device: Optional[str] = None,
    output_device: Optional[str] = None,
    input_channel: int = -1,
    output_channel: Literal["L", "R", "BOTH"] = "BOTH",
    amplitude: float = 0.10,
    duration: float = 4.0,
    fs: int = DEFAULT_FS,
) -> SweepRecord:
    """Play an ESS sweep to the low-Z DAC and record simultaneously from the UMC202HD SM58."""
    # Hardware safety guardrail for sensitive IEMs (118 dB/Vrms)
    safe_amp = float(np.clip(amplitude, 0.002, 0.35))
    padded, sweep_core = generate_ess(
        fs=fs, duration=duration, amplitude=safe_amp, pre_silence=0.45, post_silence=0.75
    )

    stereo_out = np.zeros((len(padded), 2), dtype=np.float32)
    if output_channel in ("L", "BOTH"):
        stereo_out[:, 0] = padded.astype(np.float32)
    if output_channel in ("R", "BOTH"):
        stereo_out[:, 1] = padded.astype(np.float32)

    sd = _try_import_sounddevice()
    recorded_mono: Optional[np.ndarray] = None

    def _select_channel(arr: np.ndarray, ch: int) -> np.ndarray:
        if arr.ndim == 1:
            return arr.astype(np.float64)
        if ch < 0:
            # Auto-pick loudest channel (e.g. whichever UMC202HD XLR jack has the SM58)
            rms = np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=0))
            best = int(np.argmax(rms))
            return arr[:, best].astype(np.float64)
        ch_idx = min(max(ch, 0), arr.shape[1] - 1)
        return arr[:, ch_idx].astype(np.float64)

    if sd is not None:
        in_dev = int(input_device) if input_device not in (None, "", "default") else sd.default.device[0]
        out_dev = int(output_device) if output_device not in (None, "", "default") else sd.default.device[1]
        in_info = sd.query_devices(in_dev)
        in_ch_count = max(1, min(2, int(in_info["max_input_channels"])))
        rec = sd.playrec(
            stereo_out,
            samplerate=fs,
            channels=in_ch_count,
            device=(in_dev, out_dev),
            dtype="float32",
        )
        sd.wait()
        recorded_mono = _select_channel(rec, input_channel)
    elif shutil.which("pw-play") and shutil.which("pw-record"):
        with tempfile.TemporaryDirectory() as tmpdir:
            play_wav = Path(tmpdir) / "sweep_out.wav"
            rec_wav = Path(tmpdir) / "sweep_in.wav"
            wavfile.write(play_wav, fs, stereo_out)

            rec_cmd = ["pw-record", "--rate", str(fs), "--channels", "2", "--format", "f32"]
            if input_device and input_device != "default":
                rec_cmd.extend(["--target", input_device])
            rec_cmd.append(str(rec_wav))

            play_cmd = ["pw-play"]
            if output_device and output_device != "default":
                play_cmd.extend(["--target", output_device])
            play_cmd.append(str(play_wav))

            rec_proc = subprocess.Popen(rec_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                # Allow PipeWire capture node to link and start streaming before playback begins
                time.sleep(0.35)
                subprocess.run(play_cmd, check=True, timeout=duration + 6.0)
                # Allow PipeWire sink ring buffer to finish acoustic tail before closing capture
                time.sleep(0.35)
            finally:
                rec_proc.send_signal(signal.SIGINT)
                try:
                    rec_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    rec_proc.terminate()
                    rec_proc.wait(timeout=2.0)

            rec_fs, rec_data = wavfile.read(rec_wav)
            recorded_mono = _select_channel(rec_data, input_channel)
            if rec_data.dtype.kind in ("i", "u"):
                recorded_mono /= float(np.iinfo(rec_data.dtype).max)
            fs = int(rec_fs)
    else:
        raise RuntimeError(
            "No audio capture backend available. Install libportaudio2 or import REW .txt sweeps."
        )

    res = deconvolve_ess(recorded_mono, sweep_core, fs=fs)
    return SweepRecord(
        id=str(uuid.uuid4())[:8],
        role=role,
        label=label,
        sample_rate=fs,
        frequencies=res["frequencies"],
        magnitude_db=res["magnitude_db"],
        thd_percent=res["thd_percent"],
        h2_db=res["h2_db"],
        h3_db=res["h3_db"],
        snr_db=res["snr_db"],
        peak_dbfs=res["peak_dbfs"],
    )
