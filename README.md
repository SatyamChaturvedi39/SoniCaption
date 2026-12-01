# SonicCaption

**Corporate Meeting Intelligence & Multimodal Speech Accessibility Platform for Deaf Professionals**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-8.0_LONGBLOB-4479A1?logo=mysql&logoColor=white)
![PyTorch](https://img.shields.io/badge/ResNet--18-83.39%25_Fold--5-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-110%2F110_Passing-2E8B57)

> Standard speech-to-text tools produce plain monochrome transcripts that strip away **who is speaking**, **vocal urgency**, **rising-pitch questions**, **room sounds** (applause, laughter, coughing, desk knocks, breaking glass), **promised deliverables**, and **caller voice authenticity**. **SonicCaption** fuses first-principles Digital Signal Processing (DSP) with modern deep learning to deliver complete, real-time meeting context for Deaf and Hard-of-Hearing professionals on standard CPU hardware.

---

## Table of Contents
- [Key Capabilities](#key-capabilities)
- [System Architecture](#system-architecture)
- [Model & Validation Benchmarks](#model--validation-benchmarks)
- [Relational Database Schema (MySQL 8)](#relational-database-schema-mysql-8)
- [Quickstart & Local Setup](#quickstart--local-setup)
- [Repository Structure](#repository-structure)
- [Research Notebooks](#research-notebooks)
- [Team & Academic Context](#team--academic-context)
- [Documentation](#documentation)

---

## Key Capabilities

| Workspace Module | What It Delivers |
|---|---|
| **Meeting Studio** | Upload or record meetings -> Boll spectral subtraction SNR analysis + clean-speech ASR gating, Groq `whisper-large-v3` (with offline CPU `faster-whisper` fallback), lexical word alignment & incomplete-clause coalescing, 2-stage timbre (`c2–c16`) + semitone $F_0$ speaker diarization, 1-word delivery tags (`Urgent`, `Emphatic`, `Assertive`, `Hesitant`, `Soft`, `Neutral`), rising-pitch question detection ($\Delta F_0 \ge +10\text{ Hz}$), automated Scenario & Action Items (`Owner · Deliverable · Deadline`), **Query-by-Voice Subsequence DTW**, Discrete HMM Viterbi flows, collapsible 4-panel DSP charts, and 5 export formats (`.srt`, `.vtt`, `.json`, `.csv`, `.txt`). |
| **Live Meeting Radar** | Low-latency real-time streaming via Web Audio API + browser windowed-sinc decimation (`48 kHz -> 16 kHz`), `680 ms` pause-coalesced buffers (`max 7.0 s`), rolling Whisper `context_prompt`, `±4.2` semitone speaker smoothing, live action-item extraction, room floor calibration, and calm inline room cues without jarring pop-up alerts. |
| **AI Voice Authenticator** | 4-clue biometric deepfake / synthetic TTS scanner evaluating micro-pitch jitter, amplitude shimmer, order-16 LPC glottal residual kurtosis, upper-band (`5.5–7.9 kHz`) neural vocoder spectral flatness, and pause-floor silence energy (`0–100%` score + plain-English evidence). |
| **Voice Copilot** | Prompt-injection-safe conversational assistant grounded directly on saved meeting dossiers in MySQL (or multi-session search across up to 25 meetings), supporting typed queries and spoken mic questions plus offline rule-based fallback. |
| **Deaf Professionals Guide & Model Specs** | Built-in onboarding reference + live inspection modal displaying per-class precision/recall/$F_1$ metrics alongside Light & Dark theme switching. |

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

- **Primary Sound Classifier:** `SonicAcousticResNet18` (`11.24M` parameters), an ImageNet-pretrained ResNet-18 adapted to single-channel `128-Mel` spectrograms trained across a leak-free **ESC-50 + FSD50K Parquet** corpus grouped strictly by Freesound Parent ID (`784` training clips Folds 1–3, `265` validation Fold 4, `301` unseen test Fold 5).
- **10 Monitored Workplace Classes:** `clapping` *(includes footsteps/heavy impacts)*, `coughing`, `desk_tapping`, `giggling`, `glass_breaking`, `keyboard_typing`, `laughing`, `scoffing`, `sneezing`, and explicit `speech` *(trained negative guard)*.

| Benchmark / Suite | Result | Notes |
|---|---|---|
| **Fold-4 Peak Validation Accuracy** | **88.68%** | Best checkpoint selected before unseen Fold-5 testing |
| **Held-Out Fold-5 Test Accuracy** | **83.39%** | vs. **69.10%** 4-block scratch `BaselineSonicCNN` (`+14.29` pts) |
| **Fold-5 Macro-$F_1$ / Mean Recall** | **0.825 / 0.830** | Evaluated across all `301` unseen clips (up to `0.97` $F_1$ on `glass_breaking`, `0.86` on `laughing`) |
| **Backend Automated Suite** | **110 / 110 passed** | DSP math, VAD, ASR alignment, CNN guards, HMM, fusion, MySQL/SQLite BLOB CRUD & API contracts |
| **MySQL 8 Live Integration** | **Verified End-to-End** | Upload -> `LONGBLOB` storage -> HTTP WAV stream -> DTW query -> `ON DELETE CASCADE` verified on `MySQL 8.0.42` |

---

## Relational Database Schema (MySQL 8)

Persistence is managed cleanly by [`backend/src/soniccaption/services/session_store.py`](backend/src/soniccaption/services/session_store.py) via **SQLAlchemy Core + PyMySQL** against **MySQL 8 (`soniccaption`)**, with isolated SQLite fallback (`SONICCAPTION_DB_PATH`) for tests and offline portability and zero loose `.wav` files written to disk:

- **`sessions`**: Analyzed session metadata, SNR denoising telemetry (`snr_before_db`, `snr_after_db`), executive summary, `timeline_json` (`LONGTEXT`), and `metrics_json` (`LONGTEXT` — pitch, LPC formants, HMM paths, MFCC signatures, action items, scenarios, AI voice forensics).
- **`session_audio`**: Normalized 1:1 child table (`session_id` FK referencing `sessions.id` with `ON DELETE CASCADE`) storing 16 kHz mono WAV binaries (`audio_bytes` `LONGBLOB`), `mime_type`, `sample_rate`, `channels`, `duration_s`, `size_bytes`, and `sha256` integrity digest inside the same ACID transaction as `sessions`.
- **`reminders`**: Voice notes, bookmarks, and extracted commitments (`session_id` FK `ON DELETE SET NULL`).
- **`alerts`**: Legacy room-event log table.

---

## Quickstart & Local Setup

### Prerequisites
- **Python 3.12+**
- **Node.js 18+ & npm**
- **FFmpeg** on `PATH` (for decoding `.mp3`, `.m4a`, `.ogg`, `.webm`, `.flac` uploads)
- **MySQL 8.0** running locally *(optional; automatically falls back to SQLite if `SONICCAPTION_DATABASE_URL` is omitted)*

### 1. Configure Environment (`.env`)
Create or edit `.env` in the repository root:

```env
# Speech-to-Text & Copilot Reasoning (optional — offline faster-whisper + rule fallbacks activate automatically if unset)
GROQ_API_KEY=your_groq_api_key
GROQ_WHISPER_MODEL=whisper-large-v3
GROQ_CHAT_MODEL=openai/gpt-oss-20b

# Relational Persistence (MySQL 8; auto-creates `soniccaption` schema on first boot)
SONICCAPTION_DATABASE_URL=mysql+pymysql://root:YOUR_PASSWORD@127.0.0.1:3306/soniccaption
```

### 2. Install & Start Backend (`http://localhost:8000`)

```bash
pip install fastapi uvicorn python-multipart sqlalchemy pymysql numpy scipy soundfile librosa torch torchaudio torchvision silero-vad faster-whisper requests huggingface_hub pydantic pytest
cd backend
uvicorn app.main:app --reload --port 8000
```

### 3. Install & Start Frontend (`http://localhost:5173`)

```bash
cd frontend
npm install
npm run dev
```

### 4. Run Verification Tests & Production Build

```bash
# From repo root (runs 110 isolated unit + API integration tests)
pytest backend/tests -v --tb=short

# From frontend/
npm run build
```

---

## Repository Structure

```text
SoniCaption/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI REST endpoints, multimodal pipeline, DB streaming & 5 exporters
│   │   ├── schemas.py                   # Pydantic schemas
│   │   └── mock_data.py                 # Safe fallback payloads
│   ├── src/soniccaption/
│   │   ├── audio/                       # io.py, preprocessing.py, vad.py (Silero VAD)
│   │   ├── algorithms/                  # spectral.py, lpc.py, vq.py, dtw.py, enhancement.py, hmm.py, authenticator.py
│   │   ├── services/                    # asr_service.py, sound_cnn.py, agent_service.py, session_store.py, weights/
│   │   └── timeline/fusion.py           # Chronological speech + sound cue merger
│   └── tests/                           # 110 automated unit & FastAPI integration tests
├── frontend/
│   └── src/
│       ├── App.tsx                      # Meeting Studio, Session Library, Light/Dark theme switcher
│       ├── components/StudioTabs.tsx    # Live Meeting Radar, Voice Copilot, AI Voice Authenticator, Model Specs, Deaf Guide
│       ├── components/WavePlayer.tsx    # WaveSurfer.js v8 scrubbing & action-item timestamp seeking
│       ├── components/VisualCanvas.tsx  # Theme-aware Waveforms, STFT, MFCC & LPC formant plots
│       └── utils/wavEncoder.ts          # Windowed-sinc 48->16 kHz resampler & pause-coalescing recorder
├── notebooks/                           # Training & DSP verification notebooks (01, 02, 02b, 03, 04) + figures/
├── report/                              # LaTeX CIA III report sources & Figures/
├── test_audio/                          # Real meeting cues & synthetic AI voice fixtures
├── SonicCaption_Complete_Guide.md       # Plain-English walkthrough of every module, DB table & workflow
├── SonicCaption_CIA_III_Final_Report.md # Formal CIA III academic project report aligned to rubric
├── SonicCaption_Evaluation_Printouts.md # 3 printable evaluation sheets (Title/Team, Abstract, Block Diagram)
└── SonicCaption_CHRIST_Presentation.pptx# 14-slide CHRIST University evaluation presentation
```

---

## Research Notebooks

| Notebook | Focus |
|---|---|
| [`notebooks/01_audio_feature_extraction_pipeline.ipynb`](notebooks/01_audio_feature_extraction_pipeline.ipynb) | First-principles pre-emphasis, Hamming framing, STFT, 40-Mel/13-MFCCs, order-16 LPC formants, VQ & DTW verified against TorchAudio |
| [`notebooks/02_environmental_sound_classifier_training.ipynb`](notebooks/02_environmental_sound_classifier_training.ipynb) | Leak-free ESC-50 + FSD50K Parquet 10-class ResNet-18 training (`83.39%` Fold-5) vs scratch CNN (`69.10%`) & model export |
| [`notebooks/02b_sound_classifier_cnn_5fold_backup.ipynb`](notebooks/02b_sound_classifier_cnn_5fold_backup.ipynb) | Compact 4-block 5-fold `SonicCNN` backup classifier |
| [`notebooks/03_speech_recognition_and_sequence_fusion.ipynb`](notebooks/03_speech_recognition_and_sequence_fusion.ipynb) | Silero VAD segmentation, Whisper ASR + WER/CER, Discrete HMM Viterbi decoding & timeline fusion |
| [`notebooks/04_acoustic_enhancement_diarization_and_agent.ipynb`](notebooks/04_acoustic_enhancement_diarization_and_agent.ipynb) | Boll spectral subtraction SNR gains, `F0` pitch tracking, VQ diarization, database persistence & Voice Copilot |

---

## Team & Academic Context

**CHRIST (Deemed to be University), Central Campus, Bangalore – 560029**  
**Department of Computer Science · MSc AI-ML · `MAI522-5` Speech Processing & Recognition (CIA III)**  
**Course Faculty:** Dr. Jobin Francis

| Member | Register No. | Primary Owned Modules |
|---|---:|---|
| **Satyam Chaturvedi** | `2548547` | Core Speech DSP (`spectral`, `lpc`, `vq`, `dtw`, `enhancement`), Speaker Diarization, 10-Class ResNet-18 (`Notebooks 01, 02, 04`), AI Voice Forensics (`authenticator.py`), MySQL 8 BLOB Store (`session_store.py`), Copilot & Tasks |
| **Huda Maniyar** | `2548526` | Silero VAD (`vad.py`), Whisper & `faster-whisper` ASR with Lexical Alignment (`asr_service.py`), ResNet/CNN Inference & Physics Guards (`sound_cnn.py`), 5-Fold Backup CNN (`Notebook 02b`), Discrete HMM Viterbi (`hmm.py`) & Timeline Fusion (`fusion.py`, `Notebook 03`) |
| **J.V. Baarathi** | `2548514` | Unified FastAPI Server & 5 Exporters (`main.py`), Full React 19 Accessibility Workspace (`App.tsx`, `StudioTabs.tsx`), WaveSurfer Scrubbing (`WavePlayer.tsx`), DSP Canvases (`VisualCanvas.tsx`), Browser Sinc Resampler (`wavEncoder.ts`), Light/Dark UX & Deaf Guide |

---

## Documentation

- **Detailed Developer & Architecture Walkthrough:** [`SonicCaption_Complete_Guide.md`](SonicCaption_Complete_Guide.md)
- **CIA III Final Academic Report:** [`SonicCaption_CIA_III_Final_Report.md`](SonicCaption_CIA_III_Final_Report.md)
- **Evaluation Printout Sheets (Title, Abstract, System Block Diagram):** [`SonicCaption_Evaluation_Printouts.md`](SonicCaption_Evaluation_Printouts.md)
- **Presentation Spoken Script:** [`SonicCaption_Presentation_Script.md`](SonicCaption_Presentation_Script.md)
- **Presentation Deck:** [`SonicCaption_CHRIST_Presentation.pptx`](SonicCaption_CHRIST_Presentation.pptx)
