<div align="center">

![Headphone Fixer — Acoustic Substitution, Bayesian Fusion, and Regularized PEQ](docs/banner.png)

*Acoustic substitution, structured psychoacoustic matching, Bayesian uncertainty fusion, and regularized parametric EQ generation for custom-reshelled IEMs and headphones.*

[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-local%20web%20studio-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-pytest-34d399)](#development--testing)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Quick Start](#quick-start) · [Ready-to-Use Presets](#ready-to-use-presets) · [Calibration Pipeline](#calibration-pipeline) · [CLI & API](#cli-usage) · [Hardware Protocol](#hardware-protocol)

</div>

---

## Overview

Custom-reshelled IEMs (such as a **Moondrop Variations CIEM**) often drift from their stock frequency response due to altered bore lengths, chamber volumes, missing acoustic dampers, or channel imbalances—and standard IEC-711 coupler rigs cannot seat custom shells cleanly without specialized adapters.

**Headphone Fixer** combines a DIY bare-capsule dynamic microphone jig (**Shure SM58** R59 capsule + **Behringer UMC202HD** + **<1 Ω DAC/dongle**) with structured in-ear psychoacoustic loudness matching so you only trust each measurement where its physics holds:

- **30 Hz – 4 kHz (Objective Substitution):** Measure a known IEC-711 reference IEM (e.g., **Moondrop Blessing 2**) and the DUT on the exact same coupler jig. Taking the difference cancels the unknown microphone + coupler transfer function, while automatically rejecting leaky seats, tracking insertion-depth divergence, and catching driver faults (L/R mismatch, THD spikes, polarity nulls).
- **1.5 kHz – 14 kHz (Psychoacoustic Lab):** Run blind 1/3-octave narrowband loudness-matching trials against an EQ'd perceptual anchor plus slow sine-sweep resonance peak marking—capturing true in-ear canal resonances that no DIY coupler can predict.
- **Inverse-Variance Bayesian Fusion:** Combines objective and perceptual estimates weighted by explicit aleatoric (MAD repeatability + depth sensitivity) and epistemic uncertainty budgets, with an automatic 1.5–4 kHz overlap consistency z-test.
- **Regularized RBJ Biquad PEQ Optimizer:** Applies Tikhonov uncertainty shrinkage so high-uncertainty regions smoothly back off toward 0 dB instead of inventing harmful boosts, then fits constrained RBJ biquads with Q caps, spectral slope limits, cut-only L/R balance, and automatic negative preamp headroom.

## Quick Start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/igorbispo99/headphone-fixer.git
cd headphone-fixer
uv sync --extra dev
uv run headphone-fixer serve
```

Open **http://127.0.0.1:8765** in your browser. Click **Load Synthetic CIEM Demo** in the top bar to explore the full five-stage workflow immediately without hardware connected.

### Audio Backend Notes
- **Linux:** Works out of the box via automatic **PipeWire** (`pw-play` / `pw-record`) fallback, or install `libportaudio2` (`sudo apt install libportaudio2`) for native `sounddevice` capture.
- **Windows / macOS:** `sounddevice` bundles PortAudio automatically.
- **REW / AutoEq Import:** You can also import `.txt`, `.frd`, or `.csv` curves directly from Room EQ Wizard or Squig.link without live capture.

## Ready-to-Use Presets

Pre-generated, clipping-safe parametric EQ profiles are included in [`presets/`](presets/README.md) across **Equalizer APO / Peace** (`.txt`), **EasyEffects / PipeWire** (`.json`), and **CamillaDSP** (`.yml`).

| Device | Target / Tuning | Preamp | Bands | APO / Peace | EasyEffects | CamillaDSP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Moondrop Blessing 2** | Harman IE 2019v2 | `-4.30 dB` | 9 | [TXT](presets/moondrop_blessing_2/harman_ie_2019v2_equalizer_apo.txt) | [JSON](presets/moondrop_blessing_2/harman_ie_2019v2_easyeffects.json) | [YML](presets/moondrop_blessing_2/harman_ie_2019v2_camilladsp.yml) |
| **Moondrop Blessing 2** | Harman IE 2019v2 (Tight Bass) | `-4.48 dB` | 8 | [TXT](presets/moondrop_blessing_2/harman_tightbass_equalizer_apo.txt) | [JSON](presets/moondrop_blessing_2/harman_tightbass_easyeffects.json) | [YML](presets/moondrop_blessing_2/harman_tightbass_camilladsp.yml) |
| **Moondrop Blessing 2** | Stock Moondrop Variations | `-6.23 dB` | 8 | [TXT](presets/moondrop_blessing_2/stock_variations_equalizer_apo.txt) | [JSON](presets/moondrop_blessing_2/stock_variations_easyeffects.json) | [YML](presets/moondrop_blessing_2/stock_variations_camilladsp.yml) |
| **Moondrop Blessing 2** | Variations Clean Bass | `-5.35 dB` | 8 | [TXT](presets/moondrop_blessing_2/variations_cleanbass_equalizer_apo.txt) | [JSON](presets/moondrop_blessing_2/variations_cleanbass_easyeffects.json) | [YML](presets/moondrop_blessing_2/variations_cleanbass_camilladsp.yml) |
| **Moondrop Variations** | Harman IE 2019v2 | `-2.90 dB` | 7 | [TXT](presets/moondrop_variations/harman_ie_2019v2_equalizer_apo.txt) | [JSON](presets/moondrop_variations/harman_ie_2019v2_easyeffects.json) | [YML](presets/moondrop_variations/harman_ie_2019v2_camilladsp.yml) |
| **Moondrop Variations** | Harman IE 2019v2 (Relaxed Treble) | `-1.39 dB` | 7 | [TXT](presets/moondrop_variations/relaxed_treble_equalizer_apo.txt) | [JSON](presets/moondrop_variations/relaxed_treble_easyeffects.json) | [YML](presets/moondrop_variations/relaxed_treble_camilladsp.yml) |
| **AKG Q701** | Harman Over-Ear 2018 | `-6.37 dB` | 9 | [TXT](presets/akg_q701/harman_oe_2018_equalizer_apo.txt) | [JSON](presets/akg_q701/harman_oe_2018_easyeffects.json) | [YML](presets/akg_q701/harman_oe_2018_camilladsp.yml) |
| **HiFiMAN HE400SE** | Harman Over-Ear 2018 | `-8.12 dB` | 9 | [TXT](presets/hifiman_he400se/harman_oe_2018_equalizer_apo.txt) | [JSON](presets/hifiman_he400se/harman_oe_2018_easyeffects.json) | [YML](presets/hifiman_he400se/harman_oe_2018_camilladsp.yml) |

> [!NOTE]
> Looking for unit-calibrated Blessing 2 profiles with measured Layer 1 L/R channel-balance cuts? See [`exports/`](exports/) and [`presets/README.md`](presets/README.md) for import instructions.

## Calibration Pipeline

1. **Stage 0 — Farina ESS Sweep & Integrity Checks (`sweep.py`, `calibration.py`)**
   - Generates 4-second Farina exponential sine sweeps (14 Hz – 22 kHz) with hardware amplitude safety capping (`<= 0.35`) for sensitive IEMs.
   - Extracts linear frequency response, 2nd/3rd harmonic distortion (THD%), and broadband SNR via inverse-filter deconvolution.
   - Automatically rejects leaky seats (`bass_tilt` drop > 2 dB below best seat), flags severe L/R mismatches (> 6 dB), elevated THD (> 5%), and deep crossover polarity nulls (< -12 dB).
2. **Stage 1 — Acoustic Substitution & Epistemic Budget (`calibration.py`)**
   - Computes $\Delta_{\text{jig}}(f) = \text{median}(\text{DUT}) - \text{median}(\text{Ref})$ and projects onto the bundled IEC-711 reference curve.
   - Combines empirical MAD seat repeatability, shallow-vs-deep insertion sensitivity, reference unit variance, and a physics-informed bare-capsule load floor above 4.5 kHz.
3. **Stage 2 — Structured Psychoacoustic Matching (`fusion.py`)**
   - Aggregates multi-trial 1/3-octave narrowband matching points (1.5–14 kHz) with out-of-band uncertainty inflation so untested regions never corrupt low-frequency objective measurements.
   - Supports user-verified slow sine-sweep resonance markers (strictly cut-only).
4. **Stage 3 — Reference-Frame Lock & Bayesian Fusion (`fusion.py`)**
   - Enforces strict coupler-standard compatibility (never mixes IEC 60318-4 / 711 curves with B&K 5128 or GRAS Over-Ear targets).
   - Computes precision-weighted inverse-variance fusion and runs a 1.5–4 kHz overlap consistency z-test (`|z| > 2.0` warning).
5. **Stage 4 — Regularized PEQ Optimization & Cross-Platform Export (`peq_optimizer.py`, `io_formats.py`)**
   - Shrinks the 1/6-to-1/3-octave psychoacoustically smoothed error curve by $c(f) = \frac{1}{1 + \lambda (\sigma(f)/\sigma_0)^2}$.
   - Jointly optimizes RBJ biquads (`PK`, `LSC`, `HSC`) via bounded nonlinear least squares with anti-cancellation, Q-cap, and slope (`<= 18 dB/oct`) penalties, plus optional cut-only Layer 1 L/R balance.
   - Exports **Equalizer APO `.txt`**, **EasyEffects `.json`**, **CamillaDSP `.yml`**, **48 kHz 32-bit stereo minimum-phase FIR `.wav`**, and full diagnostic **`.csv`** tables.

## CLI Usage

```bash
# Launch interactive local studio (http://127.0.0.1:8765)
uv run headphone-fixer serve --host 127.0.0.1 --port 8765

# List detected input (mic/interface) and output (DAC) audio devices
uv run headphone-fixer devices

# Run synthetic CIEM reshell calibration benchmark and print PEQ + diagnostics
uv run headphone-fixer demo

# Generate a perceptual-anchor EQ for Blessing 2, AKG Q701, or HiFiMAN HE400SE
uv run headphone-fixer anchor-eq blessing2 --format apo
uv run headphone-fixer anchor-eq q701 --format easyeffects
uv run headphone-fixer anchor-eq he400se --format apo
```

## Hardware Protocol

For repeatable SM58 bare-capsule substitution measurements:
1. Unscrew the mesh grille from a **Shure SM58** to expose the bare R59 capsule and connect to **UMC202HD Input 1 XLR** with **PAD OFF, +48V OFF, Direct Monitor OFF**.
2. Drive both the reference IEM (**Moondrop Blessing 2**) and DUT (**Variations CIEM**) from a **<1 Ω output-impedance DAC/dongle** at modest sweep levels (`amplitude` ~0.04–0.06, ~80–86 dB SPL).
3. Fit a soft silicone collar 2–3 mm behind the CIEM nozzle bores before sealing to the coupler tube with Blu-Tack. Record 3–5 re-seats per side plus a shallow/deep insertion pair so the solver can reject leaks and quantify high-frequency depth break automatically.

## Project Structure

```text
headphone_fixer/
├── docs/
│   └── banner.png               # README banner
├── data/
│   ├── references/              # Bundled AutoEq / Oratory1990 IEC-711 & GRAS CSV curves
│   └── sessions/                # Saved measurement workspace sessions (JSON)
├── presets/                     # Universal ready-to-use EQ presets (APO, EasyEffects, CamillaDSP)
├── exports/                     # Sample unit-calibrated L/R-balanced Blessing 2 exports
├── src/headphone_fixer/
│   ├── calibration.py           # Seal-leak rejection, MAD repeatability, substitution, Stage 0 checks
│   ├── cli.py                   # CLI entrypoint (serve, devices, demo, anchor-eq)
│   ├── dsp.py                   # Log grid, ERB smoothing, RBJ biquads, min-phase FIR synthesis
│   ├── fusion.py                # Reference-frame guard, psychoacoustics, z-test, Bayesian fusion
│   ├── io_formats.py            # REW/AutoEq parsers and APO/EasyEffects/CamillaDSP/FIR/CSV exporters
│   ├── models.py                # Pydantic models and epistemic parameter schemas
│   ├── peq_optimizer.py         # Tikhonov shrinkage and constrained RBJ biquad optimizer
│   ├── pipeline.py              # End-to-end orchestrator, anchor EQ, synthetic demo
│   ├── server.py                # FastAPI REST backend
│   ├── static/index.html        # Single-page calibration studio UI (Plotly)
│   └── sweep.py                 # Farina ESS generator, deconvolution, THD/SNR, dual-device capture
└── tests/                       # Unit and API integration tests
```

## Development & Testing

```bash
uv run pytest
```

## Attribution & License

- Bundled IEC 60318-4 (711) and GRAS reference curves in `data/references/` are sourced from the open-source [AutoEq](https://github.com/jaakkopasanen/AutoEq) project (Oratory1990 measurements and Harman IE 2019v2 / OE 2018 targets).
- Released under the [MIT License](LICENSE).
