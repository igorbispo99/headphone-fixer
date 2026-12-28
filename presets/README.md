# Ready-to-Use EQ Presets

All presets in this directory are generated with **Headphone Fixer**'s uncertainty-shrunk RBJ biquad optimizer using bundled [AutoEq](https://github.com/jaakkopasanen/AutoEq) / Oratory1990 reference measurements (IEC 60318-4 / 711 for IEMs, GRAS Over-Ear for headphones). Every preset includes automatic negative preamp headroom so the cascade never clips digitally.

Each tuning ships in three formats:
- **Equalizer APO / Peace** (`*_equalizer_apo.txt`) — Windows (also compatible with Poweramp EQ, Wavelet AutoEq import, and Qudelix-5K manual entry)
- **EasyEffects** (`*_easyeffects.json`) — Linux PipeWire native Equalizer preset
- **CamillaDSP** (`*_camilladsp.yml`) — Cross-platform Linux, macOS, Windows, and Raspberry Pi

## Universal Presets (`presets/`)

These use stock/database frequency response curves (no unit-specific L/R correction) and work out of the box on any stock unit.

| Device | Target / Tuning | Preamp | Bands | APO / Peace | EasyEffects | CamillaDSP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Moondrop Blessing 2** | Harman IE 2019v2 | `-4.30 dB` | 9 | [TXT](moondrop_blessing_2/harman_ie_2019v2_equalizer_apo.txt) | [JSON](moondrop_blessing_2/harman_ie_2019v2_easyeffects.json) | [YML](moondrop_blessing_2/harman_ie_2019v2_camilladsp.yml) |
| **Moondrop Blessing 2** | Harman IE 2019v2 (Tight Bass) | `-4.48 dB` | 8 | [TXT](moondrop_blessing_2/harman_tightbass_equalizer_apo.txt) | [JSON](moondrop_blessing_2/harman_tightbass_easyeffects.json) | [YML](moondrop_blessing_2/harman_tightbass_camilladsp.yml) |
| **Moondrop Blessing 2** | Stock Moondrop Variations | `-6.23 dB` | 8 | [TXT](moondrop_blessing_2/stock_variations_equalizer_apo.txt) | [JSON](moondrop_blessing_2/stock_variations_easyeffects.json) | [YML](moondrop_blessing_2/stock_variations_camilladsp.yml) |
| **Moondrop Blessing 2** | Variations Clean Bass | `-5.35 dB` | 8 | [TXT](moondrop_blessing_2/variations_cleanbass_equalizer_apo.txt) | [JSON](moondrop_blessing_2/variations_cleanbass_easyeffects.json) | [YML](moondrop_blessing_2/variations_cleanbass_camilladsp.yml) |
| **Moondrop Variations** | Harman IE 2019v2 | `-2.90 dB` | 7 | [TXT](moondrop_variations/harman_ie_2019v2_equalizer_apo.txt) | [JSON](moondrop_variations/harman_ie_2019v2_easyeffects.json) | [YML](moondrop_variations/harman_ie_2019v2_camilladsp.yml) |
| **Moondrop Variations** | Harman IE 2019v2 (Relaxed Treble) | `-1.39 dB` | 7 | [TXT](moondrop_variations/relaxed_treble_equalizer_apo.txt) | [JSON](moondrop_variations/relaxed_treble_easyeffects.json) | [YML](moondrop_variations/relaxed_treble_camilladsp.yml) |
| **AKG Q701** | Harman Over-Ear 2018 | `-6.37 dB` | 9 | [TXT](akg_q701/harman_oe_2018_equalizer_apo.txt) | [JSON](akg_q701/harman_oe_2018_easyeffects.json) | [YML](akg_q701/harman_oe_2018_camilladsp.yml) |
| **HiFiMAN HE400SE** | Harman Over-Ear 2018 | `-8.12 dB` | 9 | [TXT](hifiman_he400se/harman_oe_2018_equalizer_apo.txt) | [JSON](hifiman_he400se/harman_oe_2018_easyeffects.json) | [YML](hifiman_he400se/harman_oe_2018_camilladsp.yml) |

## Unit-Calibrated Exports (`../exports/`)

The [`exports/`](../exports/) directory contains sample unit-calibrated Blessing 2 profiles that include a **Layer 1 L/R channel-balance correction** (`Channel: R`, cut-only at 960 Hz and 2 kHz) derived from live SM58 acoustic substitution sweeps. If you own a stock Blessing 2 without that specific right-earpiece imbalance, use the universal presets in `presets/moondrop_blessing_2/` above instead.

## How to Import

### EasyEffects (Linux / PipeWire)
1. Copy the desired `*_easyeffects.json` into `~/.config/easyeffects/output/` (or Flatpak: `~/.var/app/com.github.wwmm.easyeffects/config/easyeffects/output/`).
2. Open EasyEffects, select **Presets** in the top-left bar, and load the preset.

### Equalizer APO / Peace (Windows)
- **Equalizer APO:** Copy `*_equalizer_apo.txt` to `C:\Program Files\EqualizerAPO\config\` and add `Include: <filename>.txt` to `config.txt`.
- **Peace GUI:** Click **Import**, select the `*_equalizer_apo.txt` file, and save the profile.

### CamillaDSP
- Reference the `filters:` and `pipeline:` blocks from `*_camilladsp.yml` inside your active CamillaDSP configuration, matching channels `[0]` (Left) and `[1]` (Right).
