# SonicCaption — CIA III Evaluation Printouts (3 Separate Sheets)

> **Printing Note:** This file contains **3 standalone pages** separated by page breaks (`<div style="page-break-after: always;"></div>`). Export to PDF or print directly from Markdown Preview so each section prints on its own sheet.

---

## SHEET 1: PROJECT TITLE AND TEAM DETAILS

<br>

### **CHRIST (DEEMED TO BE UNIVERSITY), CENTRAL CAMPUS**
**Department of Computer Science · Bangalore, Karnataka – 560029**

<br>

#### **Course Details**
- **Programme:** MSc Artificial Intelligence & Machine Learning (MSc AI-ML)
- **Course Code & Title:** `MAI522-5` — **Speech Processing & Recognition**
- **Assessment:** Continuous Internal Assessment III (CIA III Project Evaluation)
- **Course Faculty:** Dr. Jobin Francis
- **Submission Date:** November – December 2026

<br>

#### **Project Title**
# **SonicCaption: A Corporate Meeting Intelligence and Multimodal Speech Accessibility Platform for Deaf Professionals**

<br>

#### **Submitted By — Team Members**

| Sl. No. | Student Name | Register Number | Primary Technical Ownership |
|:---:|---|---|---|
| **1** | **Satyam Chaturvedi** | **`2548547`** | Core Speech DSP (MFCC, LPC, VQ, DTW, Boll Spectral Subtraction), Speaker Diarization, 10-Class ResNet-18 Model Training (`Notebooks 01, 02, 04`), AI Voice Forensics (`authenticator.py`), Relational MySQL 8 BLOB Persistence (`session_store.py`), Copilot & Task Engine |
| **2** | **Huda Maniyar** | **`2548526`** | Silero VAD Segmentation, Groq Whisper v3 & Offline `faster-whisper` Adapters with Lexical Word Alignment (`asr_service.py`), ResNet-18/CNN Sound Inference & Ambient Physics Guards, 5-Fold Backup CNN (`Notebook 02b`), Discrete HMM Viterbi & Timeline Fusion (`Notebook 03`) |
| **3** | **J.V. Baarathi** | **`2548514`** | Unified FastAPI Backend & Streaming Audio APIs (`main.py`), 5-Format Caption Exporters (`.srt`, `.vtt`, `.json`, `.csv`, `.txt`), Full React 19 Accessibility Interface (`Meeting Studio`, `Live Meeting Radar`, `AI Voice Authenticator`, `Voice Copilot`, `Deaf Guide`), WaveSurfer Scrubbing, DSP Signal Canvases & Light/Dark UX |

<div style="page-break-after: always;"></div>

---

## SHEET 2: PROJECT ABSTRACT

### **Project Title:** SonicCaption: A Corporate Meeting Intelligence and Multimodal Speech Accessibility Platform for Deaf Professionals
**Team:** Satyam Chaturvedi (`2548547`), Huda Maniyar (`2548526`), J.V. Baarathi (`2548514`) · **Course:** `MAI522-5` Speech Processing & Recognition (CIA III)

<br>

#### **Abstract**

Conventional automatic speech recognition (ASR) and live captioning systems convert workplace dialogue into plain monochrome text, causing the **430M+** people worldwide living with disabling hearing loss to lose essential conversational context during meetings. Specifically, flat captions omit *who* is speaking, paralinguistic delivery (urgency, hesitation, emphasis), unpunctuated rising-pitch questions, environmental workplace cues (applause, laughter, coughing, sneezing, desk knocks, keyboard typing, breaking glass), spoken deliverables promised during calls, and caller voice trustworthiness against AI-synthesized speech clones. Furthermore, naive sound classifiers frequently misclassify steady room hum (ceiling fans/AC) or spoken consonants as intrusive alarms.

To address these gaps cleanly, we present **SonicCaption**, an end-to-end corporate meeting intelligence and multimodal speech accessibility platform uniting classical **Digital Signal Processing (DSP)** from first principles with lightweight deep learning models executable on **`$0` CPU hardware**. Incoming audio is standardized to 16 kHz mono PCM (using windowed-sinc anti-aliased resampling on live streams) and analyzed by Boll's overlap-add Spectral Subtraction alongside clean-speech ASR gating (`noise_floor_rms >= 0.015`) so stationary room noise is measured and suppressed without degrading Whisper punctuation on clean recordings. On the **speech intelligence stream**, Silero Voice Activity Detection (VAD), Groq Whisper `whisper-large-v3` (with offline CPU `faster-whisper` fallback), sequential lexical word-to-segment alignment, unpunctuated clause coalescing (`pause_gap_s = 0.85 s`), and two-stage vocal-tract MFCC (`c2..c16`) + semitone `F0` diarization separate up to four speakers while attaching one acoustic emphasis tag (`Urgent`, `Emphatic`, `Assertive`, `Hesitant`, `Soft`, `Neutral`) and detecting rising-pitch questions (`delta F0 >= +10 Hz`). Users can also locate spoken keywords acoustically inside saved recordings via Z-normalized MFCC **Subsequence Dynamic Time Warping (DTW)** and visualize raw vs. denoised waveforms, 2D STFT spectrograms, 13-MFCC heatmaps, and order-16 Levinson-Durbin **LPC vocal-tract formants**.

In parallel on the **sound and trust stream**, sliding 128-band log-Mel spectrogram windows feed **SonicAcousticResNet18** — an ImageNet-pretrained ResNet-18 adapted to single-channel audio and trained leak-free with Freesound Parent-ID isolation across a curated 10-class ESC-50 + FSD50K Parquet corpus including an explicit trained `speech` negative guard (`784` training clips Folds 1–3, `265` validation Fold 4, `301` unseen test Fold 5). ResNet-18 achieves **88.68% validation accuracy**, **83.39% held-out Fold-5 test accuracy**, and **0.825 Macro-F1** (outperforming our 4-block scratch CNN at `69.10%`), while Silero VAD masking (`±0.35 s`) and dynamic loudness gates (`dyn_db >= 4 dB`) block stationary noise false triggers before log-space **Viterbi Discrete HMM** decoding smooths scene and discourse timelines. For caller security, a four-clue biometric analyzer (micro-pitch jitter, amplitude shimmer, LPC glottal kurtosis, and `5.5–7.9 kHz` upper-band flatness) detects synthetic TTS speech with explainable evidence. All sessions, summaries, scenario tags, structured action items (`Owner`, `Deliverable`, `Deadline`), reminders, and standardized 16 kHz WAV audio binaries persist transactionally inside **MySQL 8** via SQLAlchemy Core (`sessions` and 1:1 `session_audio` `LONGBLOB` with `FOREIGN KEY ... ON DELETE CASCADE`, plus SQLite fallback for isolated tests), feeding a prompt-injection-safe **Voice Copilot** and a **React 19 + FastAPI** workspace verified by **110 / 110 passing pytest tests**.

<div style="page-break-after: always;"></div>

---

## SHEET 3: SYSTEM BLOCK DIAGRAM

### **SonicCaption: Implemented End-to-End Dual-Stream Architecture**

```mermaid
flowchart TB
    IN["1. Audio Acquisition\n(File Upload: WAV/MP3/M4A/OGG/FLAC/WebM or Mic 48->16 kHz Sinc Resampler)"]
    COND["2. Signal Conditioning & Noise Estimation\nPre-Emphasis (a=0.97) · Hamming 25ms/10ms · Boll OLA Spectral Subtraction (<65 Hz Cut)"]

    IN --> COND

    subgraph SPEECH["3A. Speech, Speaker & Prosody Stream"]
        GATE["Clean-Speech ASR Gate\n(Use Denoised Audio if noise_floor >= 0.015; Raw Otherwise)"]
        VAD["Silero VAD (32 ms Speech Intervals)"]
        ASR["Groq Whisper v3 / Offline faster-whisper\n+ Lexical Word Alignment + Sentence Coalescing"]
        DIAR["Speaker Diarizer\n(2-Stage c2-c16 Timbre + Semitone F0)"]
        PROS["Prosody & Question Detector\n(1-Word Tag + Rising Pitch >= +10 Hz)"]
        GATE --> VAD --> ASR --> DIAR --> PROS
    end

    subgraph SOUND["3B. Workplace Sound & Voice Trust Stream"]
        MEL["128-Band Log-Mel Spectrograms (2.0s Window)"]
        RES["SonicAcousticResNet-18 (10 Workplace Classes)\n+ Speech Negative Class & Physics Guard (dyn_db >= 4 dB)"]
        BIO["AI Voice Authenticator (4 Clues)\nJitter · Shimmer · LPC Kurtosis · 5.5-7.9 kHz Flatness"]
        MEL --> RES
    end

    COND --> GATE
    COND --> MEL
    COND --> BIO

    subgraph FUSION["4. Multimodal Fusion, Sequence Modeling & Intelligence"]
        MERGE["Chronological Timeline Fusion + VAD Overlap Masking"]
        HMM["Discrete HMM Viterbi Smoothing\n(Acoustic Scene Flow & Prosody Discourse Flow)"]
        DTW["MFCC Subsequence DTW Spotter & Clip Similarity"]
        LLM["Groq LLM (openai/gpt-oss-20b) + Offline Rule Engine\nScenario · Action Items (Owner/Task/Deadline) · Safe Voice Copilot"]
        MERGE --> HMM
        MERGE --> LLM
    end

    PROS --> MERGE
    RES --> MERGE
    BIO --> LLM
    PROS --> DTW

    subgraph DATA["5. Persistence & Accessibility UI Tier"]
        MYSQL["MySQL 8 Database (SQLAlchemy + PyMySQL / SQLite Test Fallback)\nsessions · session_audio (LONGBLOB + ON DELETE CASCADE) · reminders · alerts"]
        API["FastAPI REST API + 5 Caption Exporters (.srt / .vtt / .json / .csv / .txt)"]
        UI["React 19 Accessibility Workspace (Light & Dark Modes)\nMeeting Studio · Live Meeting Radar · AI Voice Authenticator · Voice Copilot · Deaf Guide · DSP Plots"]
        MYSQL <--> API <--> UI
    end

    HMM --> API
    DTW --> API
    LLM --> API
    BIO --> API
```

<br>

#### **Clean Print-Safe Block Diagram (Fallback Text Diagram)**

```text
+---------------------------------------------------------------------------------------------------+
| 1. AUDIO ACQUISITION:  Batch Upload (WAV/MP3/M4A/FLAC/WebM)  OR  Live Mic (48->16 kHz Sinc)      |
+-------------------------------------------------+-------------------------------------------------+
                                                  v
+---------------------------------------------------------------------------------------------------+
| 2. SIGNAL CONDITIONING:  16 kHz Mono · Pre-Emphasis (0.97) · Boll OLA Spectral Subtraction        |
+-----------------------------+---------------------------------------+-----------------------------+
                              |                                       |
      (Raw if clean / Denoised if noise >= 0.015)                     | (Raw + Conditional Denoise)
                              v                                       v
+-----------------------------------------------+   +-----------------------------------------------+
| 3A. SPEECH & SPEAKER STREAM                   |   | 3B. WORKPLACE SOUND & AI VOICE TRUST STREAM   |
| - Silero VAD (32 ms speech intervals)         |   | - 128-Band Log-Mel -> ResNet-18 (10 classes)  |
| - Groq Whisper v3 / faster-whisper fallback   |   | - Speech negative class + dyn_db physics gate |
| - Lexical word alignment & clause coalescing  |   | - 4-Clue Voice Authenticator: Pitch Jitter,   |
| - 2-Stage Timbre (c2-c16) + F0 Diarization    |   |   Shimmer, LPC Kurtosis, 5.5-7.9 kHz Flatness |
| - 1-Word Emphasis + Rising-Pitch ? Detector   |   +-----------------------+-----------------------+
+-----------------------------+-----------------+                           |
                              |                                             |
                              +----------------------+----------------------+
                                                     v
+---------------------------------------------------------------------------------------------------+
| 4. MULTIMODAL FUSION, HMM SMOOTHING, DTW SEARCH & LLM COPILOT                                     |
| - Chronological Timeline Fusion (VAD +-0.35s masking)   - MFCC Subsequence DTW Spotter            |
| - Discrete HMM Viterbi (Acoustic Scene & Prosody Flows) - Groq openai/gpt-oss-20b / Offline Rules |
+----------------------------------------------------+----------------------------------------------+
                                                     v
+---------------------------------------------------------------------------------------------------+
| 5. PERSISTENCE, API & ACCESSIBILITY WORKSPACE                                                     |
| - MySQL 8 Relational DB (SQLAlchemy): sessions | session_audio (LONGBLOB ON DELETE CASCADE)       |
|                                       reminders (ON DELETE SET NULL) | alerts                     |
| - FastAPI Backend + Exporters (.srt, .vtt, .json, .csv, .txt)                                     |
| - React 19 UI: [Meeting Studio] [Live Radar] [AI Authenticator] [Voice Copilot] [Deaf Guide]      |
+---------------------------------------------------------------------------------------------------+
```
