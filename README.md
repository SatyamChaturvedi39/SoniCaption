# SonicCaption

**Real-Time Acoustic Intelligence, Speaker Attribution & Deepfake Forensics for Accessible Workplace Meetings**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-8.0_LONGBLOB-4479A1?logo=mysql&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-110%2F110_Passing-2E8B57)

Conventional speech-to-text tools produce flat transcripts that strip away speaker identity, vocal urgency, interrogative intonation, non-speech room events, spoken task commitments, and caller voice authenticity. **SonicCaption** pairs classical Digital Signal Processing (DSP) with neural acoustic models to surface complete spoken and environmental context on standard CPU hardware.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [System Architecture](#system-architecture)
- [Model & Validation Benchmarks](#model--validation-benchmarks)
- [Relational Database Schema (MySQL 8)](#relational-database-schema-mysql-8)
- [Research Notebooks](#research-notebooks)
- [Documentation](#documentation)

---

## Key Capabilities

- **Meeting Studio:** Upload recordings or capture 16 kHz microphone audio with Boll spectral subtraction SNR telemetry and clean-speech ASR gating. Combines Groq `whisper-large-v3` (and offline `faster-whisper` CPU fallback) with lexical word alignment, incomplete-clause coalescing, 2-stage MFCC timbre (`c2–c16`) + semitone $F_0$ speaker diarization, 1-word delivery emphasis tags (`Urgent`, `Emphatic`, `Assertive`, `Hesitant`, `Soft`, `Neutral`), rising-pitch question detection ($\Delta F_0 \ge +10\text{ Hz}$), automated Scenario & Action Items (`Owner · Deliverable · Deadline`), Query-by-Voice subsequence DTW, Discrete HMM Viterbi decoding, collapsible 4-panel DSP plots, and 5 export formats (`.srt`, `.vtt`, `.json`, `.csv`, `.txt`).
- **Live Meeting Radar:** Real-time browser streaming over Web Audio API using windowed-sinc `48 kHz -> 16 kHz` decimation, `680 ms` pause-coalesced buffers (`max 7.0 s`), rolling Whisper context prompts, `±4.2` semitone speaker smoothing, live action-item extraction, room-floor calibration, and inline non-speech cues.
- **AI Voice Authenticator:** Four-signal biometric forensics scanner measuring micro-pitch jitter, amplitude shimmer, order-16 LPC glottal residual kurtosis, upper-band (`5.5–7.9 kHz`) spectral flatness, and pause-floor energy (`0–100%` score with structured acoustic evidence).
- **Voice Copilot:** Prompt-injection-resistant assistant grounded in persisted meeting dossiers across single-session or multi-session queries (up to 25 saved meetings), supporting typed and spoken queries plus an offline rule-based fallback.
- **Interactive Workbench & Specs:** Light/dark accessible workspace built with React 19, TypeScript, Framer Motion, WaveSurfer v8 waveform scrubbing, custom HTML5 DSP canvases, a Deaf Professionals onboarding guide, and a live Model Specs panel.

---

## System Architecture

```mermaid
flowchart TB
    IN["Audio Acquisition\nFile Upload (WAV/MP3/M4A/OGG/FLAC/WebM) or Live Mic (48 -> 16 kHz Windowed-Sinc)"]
    COND["Signal Conditioning\nPre-Emphasis (alpha=0.97) · 25ms/10ms Frames · Boll OLA Spectral Subtraction (<65 Hz Cut)"]
    IN --> COND

    subgraph SPEECH["Speech, Speaker & Prosody Stream"]
        GATE["Clean-Speech ASR Gate\n(Denoised when noise_floor >= 0.015; Clean Raw Otherwise)"]
        VAD["Silero VAD (32 ms Speech Spans)"]
        ASR["Groq Whisper v3 / Offline faster-whisper\n+ Lexical Word Alignment + Clause Coalescing"]
        DIAR["Speaker Diarizer\n(2-Stage c2-c16 Timbre + Semitone F0)"]
        PROS["Prosody & Question Flag\n(1-Word Tag + Rising Pitch >= +10 Hz)"]
        GATE --> VAD --> ASR --> DIAR --> PROS
    end

    subgraph SOUND["Workplace Sound & Voice Trust Stream"]
        MEL["128-Band Log-Mel Spectrograms (2.0s Window)"]
        RES["SonicAcousticResNet-18 (10 Workplace Classes)\n+ Speech Negative Class & dyn_db >= 4 dB Gate"]
        BIO["AI Voice Authenticator (4 Biometric Clues)\nJitter · Shimmer · LPC Kurtosis · 5.5-7.9 kHz Flatness"]
        MEL --> RES
    end

    COND --> GATE
    COND --> MEL
    COND --> BIO

    subgraph INTEL["Fusion, Sequence Modeling & Intelligence"]
        FUSE["Chronological Timeline Fusion + VAD Overlap Masking"]
        HMM["Discrete HMM Viterbi Smoothing\n(Acoustic Scene & Prosody Discourse Flows)"]
        DTW["MFCC Subsequence DTW Spotter & Archive Match"]
        LLM["Groq LLM (openai/gpt-oss-20b) + Offline Rule Engine\nScenario · Action Items · Grounded Voice Copilot"]
        FUSE --> HMM
        FUSE --> LLM
    end

    PROS --> FUSE
    RES --> FUSE
    BIO --> LLM
    PROS --> DTW

    subgraph DATA["Relational Storage, API & Workspace"]
        MYSQL["MySQL 8 (SQLAlchemy + PyMySQL / SQLite Fallback)\nsessions | session_audio (LONGBLOB ON DELETE CASCADE) | reminders | alerts"]
        API["FastAPI REST API + 5 Caption Exporters (.srt/.vtt/.json/.csv/.txt)"]
        UI["React 19 + TypeScript Workspace (WaveSurfer v8 + HTML5 DSP Canvases)"]
        MYSQL <--> API <--> UI
    end

    HMM --> API
    DTW --> API
    LLM --> API
    BIO --> API
```

---

## Model & Validation Benchmarks

- **Sound Event Classifier:** `SonicAcousticResNet18` (`11.24M` parameters), an ImageNet-pretrained ResNet-18 adapted to single-channel `128-Mel` spectrograms trained on a leak-free **ESC-50 + FSD50K Parquet** split grouped strictly by Freesound Parent ID (`784` train Folds 1–3, `265` val Fold 4, `301` unseen test Fold 5).
- **10 Monitored Workplace Classes:** `clapping` *(includes footsteps/heavy impacts)*, `coughing`, `desk_tapping`, `giggling`, `glass_breaking`, `keyboard_typing`, `laughing`, `scoffing`, `sneezing`, and explicit `speech` *(trained negative guard)*.

| Benchmark / Suite | Measured Result | Scope & Notes |
|---|---|---|
| **Fold-4 Peak Validation Accuracy** | **88.68%** | Checkpoint selection prior to held-out testing |
| **Held-Out Fold-5 Test Accuracy** | **83.39%** | Compared against **69.10%** 4-block scratch `BaselineSonicCNN` (`+14.29` pts) |
| **Fold-5 Macro-$F_1$ / Mean Recall** | **0.825 / 0.830** | Evaluated across `301` unseen clips (up to `0.97` $F_1$ on `glass_breaking`, `0.86` on `laughing`) |
| **Backend Automated Test Suite** | **110 / 110 passing** | DSP math, VAD, ASR alignment, CNN guards, HMM, fusion, MySQL/SQLite BLOB CRUD & API contracts |
| **MySQL 8 Live Integration** | **Verified End-to-End** | Upload -> `LONGBLOB` persistence -> HTTP WAV streaming -> DTW search -> `ON DELETE CASCADE` on `MySQL 8.0.42` |

---

## Relational Database Schema (MySQL 8)

Persistence is handled by [`backend/src/soniccaption/services/session_store.py`](backend/src/soniccaption/services/session_store.py) via **SQLAlchemy Core + PyMySQL** against **MySQL 8 (`soniccaption`)**, with an isolated **SQLite** fallback (`SONICCAPTION_DB_PATH`) for offline runs and zero loose `.wav` files on disk.

| Table | Purpose | Key Schema Details |
|---|---|---|
| **`sessions`** | Analyzed meeting metadata & structured outputs | `snr_before_db`, `snr_after_db`, executive `summary`, `timeline_json` (`LONGTEXT`), `metrics_json` (`LONGTEXT`) |
| **`session_audio`** | Transactional 1:1 WAV binary storage | `session_id` FK -> `sessions(id) ON DELETE CASCADE`, `audio_bytes` (`LONGBLOB`), `sample_rate`, `channels`, `duration_s`, `size_bytes`, `sha256` |
| **`reminders`** | Voice notes & spoken task commitments | Linked via `session_id` FK (`ON DELETE SET NULL`) |
| **`alerts`** | Legacy room-event log records | Timestamped acoustic alert entries |

---

## Research Notebooks

| Notebook | Coverage |
|---|---|
| [`notebooks/01_audio_feature_extraction_pipeline.ipynb`](notebooks/01_audio_feature_extraction_pipeline.ipynb) | First-principles pre-emphasis, Hamming framing, STFT, 40-Mel/13-MFCCs, order-16 LPC formants, VQ & DTW verified against TorchAudio |
| [`notebooks/02_environmental_sound_classifier_training.ipynb`](notebooks/02_environmental_sound_classifier_training.ipynb) | Leak-free ESC-50 + FSD50K Parquet 10-class ResNet-18 training (`83.39%` Fold-5) vs scratch CNN (`69.10%`) & checkpoint export |
| [`notebooks/02b_sound_classifier_cnn_5fold_backup.ipynb`](notebooks/02b_sound_classifier_cnn_5fold_backup.ipynb) | Compact 4-block 5-fold `SonicCNN` baseline classifier |
| [`notebooks/03_speech_recognition_and_sequence_fusion.ipynb`](notebooks/03_speech_recognition_and_sequence_fusion.ipynb) | Silero VAD segmentation, Whisper ASR + WER/CER, Discrete HMM Viterbi decoding & timeline fusion |
| [`notebooks/04_acoustic_enhancement_diarization_and_agent.ipynb`](notebooks/04_acoustic_enhancement_diarization_and_agent.ipynb) | Boll spectral subtraction SNR gains, $F_0$ pitch tracking, VQ diarization, persistence & Voice Copilot |

---

## Documentation

- **System & Developer Walkthrough:** [`SonicCaption_Complete_Guide.md`](SonicCaption_Complete_Guide.md)
- **Project Final Report:** [`SonicCaption_CIA_III_Final_Report.md`](SonicCaption_CIA_III_Final_Report.md)
- **System Overview & Diagram Sheets:** [`SonicCaption_Evaluation_Printouts.md`](SonicCaption_Evaluation_Printouts.md)
- **Presentation Slides:** [`SonicCaption_CHRIST_Presentation.pptx`](SonicCaption_CHRIST_Presentation.pptx)
