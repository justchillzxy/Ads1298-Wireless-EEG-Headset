# 8-Channel Wireless Dry-Electrode EEG Headset (ADS1298 + ESP32-S3)

I designed this open-hardware, 8-channel wireless EEG headset and real-time Python BCI pipeline after building an earlier 5-channel prototype that triggered a simple 1-bit switch. The goal is a compact, battery-powered headset capable of streaming clean 24-bit EEG over Wi-Fi UDP to drive interactive targets—starting with a Flappy Bird BCI demo and moving to a custom STM32G474 Betaflight quadcopter.

## Project Status

- **Done:** Custom 8-channel `ADS1298IPAGR` KiCad schematic, 2-layer PCB layout, Gerbers/BOM/CPL, KiCad SPICE analog front-end (AFE) frequency verification, ESP32-S3 SPI/UDP firmware, and Python DSP + safety-gate pipeline verified via 10-subject Software-in-the-Loop (SIL) testing on PhysioNet EEGMMIDB.
- **In Progress:** Partially assembled PCBs are currently in transit from fabrication (`LionCircuits`). Next up are hand-soldering the remaining headers/passives, bench noise-floor testing, live scalp Alpha recordings, and closed-loop drone integration.

## Hardware Architecture

- **Analog Front-End:** TI `ADS1298IPAGR` (8-channel, 24-bit simultaneous-sampling delta-sigma ADC)
- **MCU & Telemetry:** `ESP32-S3-N16R8` reading SPI Mode 1 frames and streaming UDP packets over 2.4 GHz Wi-Fi
- **Electrode Montage (`J1` Header):** 8-channel 10–20 layout (`O2, P4, C4, F4, F3, C3, P3, O1`) using dry scalp electrodes
- **Frame & Power:** Custom 3D-printed PETG headset frame with a 3.7 V 1200 mAh Li-Po battery

## Software-in-the-Loop (SIL) Verification Summary

Before soldering and testing the live board, I validated the streaming DSP cascade (stateful 50 Hz IIR notch, `Q = 30`, plus 1–40 Hz Butterworth bandpass) and causal motion safety gate across 10 consecutive subjects (`S01–S10`) from the **PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)**:

| Benchmark (N = 10, PhysioNet EEGMMIDB) | Result |
| :--- | :--- |
| Combined 50 Hz Attenuation (Notch + 1–40 Hz BP) | `59.38 ± 4.40 dB` |
| Synthetic Motion-Event Detection | `100.0%` (`94.8 ± 0.0%` sample recall) |
| Clean-EEG False-Block Rate | `1.22 ± 0.13%` |
| Streaming Packet Latency (Median / P99) | `0.189 ms` / `1.038 ms` |
| Occipital Alpha Modulation (Eyes Closed vs. Open, `O1/O2`) | `+7.93 ± 4.53 dB` |
| 5-Fold CV Alpha Decoding Accuracy | `80.1 ± 16.6%` (median `86.1%`, ROC-AUC `0.835 ± 0.174`) |

Full reproducible code and embedded outputs are in [`Software/notebooks/sil_10subject_verification.ipynb`]([Software/notebooks/sil_10subject_verification.ipynb](https://github.com/justchillzxy/Ads1298-Wireless-EEG-Headset/blob/main/Software/Notebook/sil_10subject_verification.ipyn.ipynb)).

![Post-DSP Berger Effect and 10-Subject Decoding](Hardware/Simulations/plots/sil_alpha_decoding.png)

## Repository Layout

- `Hardware/PCB/` — KiCad 10 schematic, board layout, custom `ADS1298` symbol library, fabrication Gerbers, BOM, and pick-and-place files.
- `Hardware/Simulations/` — KiCad SPICE AFE schematic (`eeg_afe_sim.kicad_sch`), Bode sweep CSV, 10-subject summary text, and verification plots inside `plots/`.
- `Firmware/` — `ESP32-S3` SPI acquisition and Wi-Fi UDP streaming sketch (`esp32s3_ads1298_sender`).
- `Software/` — Real-time Python DSP engine, adaptive motion safety gate, bench dashboard UI, Flappy Bird & Betaflight MSP adapters, pytest suite, and the PhysioNet SIL notebook.

## Quick Start (Software & Simulation)

```bash
cd Software
pip install -r requirements.txt
pytest
```

To reproduce the 10-subject PhysioNet benchmark, open `Software/notebooks/sil_10subject_verification.ipynb` in Jupyter, VS Code, or Google Colab and run all cells.
