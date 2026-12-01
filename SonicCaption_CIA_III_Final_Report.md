# SonicCaption — CIA III Final Project Report

**Project Title:** SonicCaption: A Corporate Meeting Intelligence and Multimodal Speech Accessibility Platform for Deaf Professionals  
**Programme & Course:** MSc AI-ML · `MAI522-5`: Speech Processing & Recognition (Continuous Internal Assessment III)  
**Institution:** Department of Computer Science, CHRIST (Deemed to be University), Central Campus, Bangalore – 560029  
**Course Faculty:** Dr. Jobin Francis  
**Team Members:** Satyam Chaturvedi (`2548547`) · Huda Maniyar (`2548526`) · J.V. Baarathi (`2548514`)  
**Date:** December 2026

---

## Abstract

Standard speech-to-text tools convert meetings into plain monochrome transcripts, leaving the **430M+** people worldwide with disabling hearing loss disconnected from essential paralinguistic, social, and situational workplace signals—who is speaking, vocal emphasis, unpunctuated rising-pitch questions, room events (laughter, applause, coughing, knocking, breaking glass), promised deliverables, and synthetic caller risks. **SonicCaption** bridges first-principles Digital Signal Processing (DSP) and lightweight deep learning into a complete accessibility and meeting intelligence platform operable on standard CPU hardware. The pipeline standardizes audio to 16 kHz mono PCM, estimates and removes stationary room hum via Boll's overlap-add Spectral Subtraction with clean-speech ASR gating (`noise_floor_rms >= 0.015`), and extracts STFT spectrograms, 40-band Mel filter-banks, 13-MFCCs ($\Delta, \Delta\Delta$), order-16 Levinson-Durbin LPC vocal-tract formants, Vector Quantization (VQ), Dynamic Time Warping (DTW), and log-space Viterbi Hidden Markov Models (HMMs). Speech streams pass through Silero VAD, Groq Whisper `whisper-large-v3` (with offline CPU `faster-whisper` fallback), sequential lexical word-to-segment alignment, incomplete-sentence coalescing, two-stage vocal-tract (`c2–c16`) + semitone $F_0$ speaker diarization, and one-word emphasis + rising-pitch (`+10 Hz`) question tagging. In parallel, a 1-channel adapted **ResNet-18** (`SonicAcousticResNet18`) trained leak-free across a 10-class ESC-50 + FSD50K Parquet corpus with an explicit trained `speech` negative guard (`784` training / `265` Fold-4 validation / `301` Fold-5 unseen test clips) achieves **88.68% validation accuracy**, **83.39% held-out Fold-5 test accuracy**, and **0.825 Macro-$F_1$** (beating our 4-block scratch CNN baseline of `69.10%` by `+14.29` points). A four-clue forensic authenticator flags AI/TTS voice synthesis, while Groq `openai/gpt-oss-20b` (with deterministic offline fallback) derives live meeting scenarios, structured Action Items (`Owner`, `Deliverable`, `Deadline`), and grounded Q&A via **Voice Copilot**. All session metadata, transcripts, notes, and 16 kHz mono WAV payloads persist transactionally inside **MySQL 8** (`sessions` + 1:1 `session_audio` `LONGBLOB` with `ON DELETE CASCADE`), exposed through FastAPI and a React 19 UI verified by **110 / 110 passing pytest checks**.

---

## 1. Introduction & Problem Statement

Communication during corporate standups, design reviews, and client calls depends on far more than literal word sequences. Vocal urgency distinguishes a casual remark from an escalation; rising final pitch turns declarative phrasing into a question even without punctuation; and room acoustics such as applause, laughter, desk knocks, keyboard activity, coughing, or shattering glass provide crucial situational awareness.

While mainstream ASR captioners (`Whisper`, `Google Live Transcribe`) transcribe words well, they leave four severe accessibility and operational gaps for Deaf and Hard-of-Hearing professionals:

1. **Missing Speaker Identity:** Single-stream text merges multiple colleagues into one wall of text without reliable turn attribution.
2. **Paralinguistic & Question Blindness:** Text strips out vocal stress, speaking rate dynamics, and rising-pitch unpunctuated questions.
3. **Absent & Hallucinated Environmental Awareness:** Audio taggers trained on unconstrained 527-class datasets spam noisy false triggers during normal human dialogue or steady ceiling-fan hum, while typical speech-only captioners hide room events altogether.
4. **Absence of Meeting Memory, Task Capture & Caller Forensics:** Deaf employees lack automated deliverable extraction (`Owner`, `Task`, `Deadline`), grounded archival voice search, and biometric screening against synthetic AI voice-cloning calls—especially on affordable local `$0` CPU setups using loose unmanaged media files.

---

## 2. Project Objectives & Application Scenarios

### Core Engineering Objectives
1. **First-Principles Speech DSP Pipeline:** Implement 16 kHz resampling, pre-emphasis, Hamming/Hanning framing, Boll OLA spectral subtraction denoising, STFT, 40-band Mel/13-MFCC + deltas, order-16 LPC formants & PARCOR stability checks, VQ/LBG, Subsequence DTW, and Discrete HMM Viterbi decoding—verified numerically against TorchAudio/SciPy.
2. **Continuous Multi-Speaker & Delivery-Aware Captions:** Combine Silero VAD, Whisper ASR with lexical word alignment & mid-clause coalescing, timbre+pitch diarization, single-word delivery tagging, and rising-pitch question flags in both batch upload and real-time microphone streaming.
3. **Hallucination-Free 10-Class Sound Sensing:** Curate a leak-free 10-class workplace dataset (ESC-50 + FSD50K Parquet grouped by Freesound Parent ID) including a dedicated `speech` negative guard class, train ImageNet-adapted ResNet-18 to $\ge 80\%$ unseen Fold-5 accuracy, and protect inference with Silero VAD word masking and dynamic energy gates.
4. **AI Caller Trust & Prompt-Safe Meeting Copilot:** Provide acoustic biometric verification against TTS vocoders alongside automated Action Items, Scenario Detection, DTW Keyword Spotting, and Voice Copilot Q&A backed by **MySQL 8** transactional relational + `LONGBLOB` storage.

### Target Application Scenarios
- **Hybrid Corporate Standups & Sprint Syncs:** Real-time captioning in **Live Meeting Radar** or full post-call inspection in **Meeting Studio** (`Engineering Sprint Standup`, `Client Strategy`, `Question & Clarification`).
- **Voice Phishing / Spoof Screening:** Pre-screening suspicious recorded or live caller samples inside **AI Voice Authenticator**.
- **Accessible Archive Search & Study:** Keyword searching via **DTW Speak Query**, inspecting transparent DSP plots, and asking **Voice Copilot** about saved meetings stored in MySQL.

---

## 3. Literature Review & Comparative Analysis

SonicCaption integrates established foundations from classical speech processing and deep environmental audio literature:

- **Noise Reduction — Boll (1979):** Overlap-add magnitude spectral subtraction removes stationary acoustic hum cleanly without heavy neural denoisers.
- **Cepstral Features & Pattern Alignment — Davis & Mermelstein (1980), Sakoe & Chiba (1978):** Mel-frequency cepstral coefficients paired with Dynamic Time Warping power speaker vocal-tract fingerprints and spoken keyword localization.
- **Statistical Sequence Modeling — Rabiner (1989, 1993):** Log-space Forward and Viterbi Hidden Markov Model decoding smooth noisy frame-level predictions into stable scene and discourse states.
- **Environmental Sound Recognition — Piczak (2015), FSD50K, He et al. (2016), Park et al. (2019):** ResNet-18 transferred to 1-channel log-Mel spectrograms with SpecAugment prevents overfitting on moderate workplace sound corpora.
- **Neural VAD & Robust ASR — Silero Team (2021), Radford et al. (2023):** Frame-accurate speech activity boundaries prevent ASR silence hallucinations and eliminate voice leakage into ambient cue predictions.

| System / Baseline | Speech & Diarization | Emphasis & Questions | Workplace Room Cues | Tasks, Scenario & Copilot | AI Voice Check | Persistence & Exports |
|---|---|---|---|---|---|---|
| **Standard Whisper (2023)** | Words only | Punctuation only | No | No | No | Files / SRT, JSON |
| **Google Live Transcribe** | Live stream only | No | Generic single labels | No | No | None |
| **PANNs / AudioSet** | No ASR | No | 527 raw noisy tags | No | No | Raw tags |
| **Classical DTW / HMM** | Isolated toy vocab | No | No | No | No | Internal scripts |
| **SonicCaption (Implemented)** | **Whisper v3 + Timbre/$F_0$** | **1-Word + Pitch Rise** | **10-Class ResNet-18 (`83.39%`)** | **Yes (Scenario + Tasks + Copilot)** | **Yes (4-Clue Forensics)** | **MySQL 8 BLOB + 5 Exports** |

---

## 4. Innovation & System Architecture

### Key System Innovations
1. **Clean-Speech ASR Gating + Lexical Alignment + Clause Coalescing:** Computes spectral subtraction SNR diagnostics on all files, but feeds raw 16 kHz audio to VAD/Whisper whenever background noise is mild (`noise_floor_rms < 0.015`), preserving Whisper capitalization and punctuation; sequentially aligns flat word timestamps lexically across rounded segment boundaries; and merges incomplete unpunctuated fragments cleanly.
2. **Multi-Layer Anti-Hallucination Room Sensing:** Pairs a trained 10th `speech` negative class inside ResNet-18 with Silero VAD `±0.35s` word masking, stationary floor rejection (`dyn_db >= 4.0 dB` via `_is_stationary_ambient_prediction`), percussive HF clapping/tapping separation, and calm inline feed rendering (eliminating noisy sirens and modal alerts).
3. **Pitch-Robust Diarization & Live Smoothing:** Batch separation uses two-stage L2-normalized `c2..c16` vocal-tract DCT vectors plus octave-safe semitone $F_0$; live streaming uses exponential moving-average semitone profiles (`85%/15%`, `±4.2` st tolerance) so vocal excitement does not spawn phantom speakers.
4. **Transactional MySQL 8 Relational Audio BLOB Storage:** Replaces loose filesystem WAV folders with a strict InnoDB relational schema where `session_audio` (`LONGBLOB` + SHA-256) links 1:1 to `sessions` via `ON DELETE CASCADE`, uniting metadata, audio playback, DTW byte queries, and deletion inside single ACID database transactions.

### Dual-Stream System Architecture

```text
Audio Upload / Browser Mic (48 -> 16 kHz Windowed-Sinc Resampler)
  ├──► Signal Conditioning (Pre-emphasis 0.97, 25ms/10ms Frames, Boll OLA Denoise, STFT/Mel/MFCC/LPC)
  ├──► Speech Stream (Clean-Speech Gate -> Silero VAD -> Whisper v3 / faster-whisper -> Lexical Align -> Coalesce -> Diarize -> Prosody/?)
  ├──► Sound & Trust Stream (128-Mel -> ResNet-18 [10 classes] + Physics/VAD Guards; 4-Clue AI Voice Authenticator)
  └──► Fusion & Memory (Chronological Timeline + Discrete HMM Viterbi + Subsequence DTW + Groq LLM / Rule Copilot)
         └──► MySQL 8 DB (`soniccaption`: sessions | session_audio [LONGBLOB CASCADE] | reminders | alerts)
                └──► FastAPI REST API + 5 Exporters (.srt/.vtt/.json/.csv/.txt) ◄──► React 19 UI (5 Tabs + Signal Canvases)
```

---

## 5. Methodology & Implementation Details

### 5.1 Audio Acquisition, Conditioning & Mathematical Formulations
- **Standardization & Sinc Capture (`io.py`, `wavEncoder.ts`):** Browser Live Radar captures mic audio with WebRTC AEC disabled (preserving caller audio) and applies windowed-sinc anti-aliased decimation from 48 kHz to 16 kHz, flushing up to 7.0s on 680 ms speech pauses.
- **Pre-Emphasis & Boll Spectral Subtraction (`preprocessing.py`, `enhancement.py`):** Applies $y[n] = x[n] - 0.97 x[n-1]$, 25 ms Hamming/Hanning frames (10 ms hop), estimates room hum across the quietest 30% frames, and applies smoothed spectral gain:
  $$G(m, \omega) = \text{clip}\!\left(1 - 1.6 \frac{\hat{D}(\omega)}{|\bar{X}(m, \omega)|},\; 0.08,\; 1.0\right)$$
  while attenuating sub-65 Hz electrical/fan rumble.
- **Spectral, Formant & Sequence Math (`spectral.py`, `lpc.py`, `dtw.py`, `hmm.py`):** Extracts 40-band Mel energies ($m = 2595 \log_{10}(1 + f/700)$), 13 DCT-derived MFCCs ($+\Delta, \Delta\Delta$), order-16 Levinson-Durbin LPC formants ($|k_i| < 1$ stability check), Z-normalized Subsequence DTW keyword spotting, and log-space Viterbi decoding ($\lambda = (S, V, A, B, \pi)$) across `acoustic_scene` (`Ambient`, `Speech`, `SoundEvent`) and `prosody_discourse` (`TurnPause`, `Explanation`, `KeyEmphasis`, `QuestionPrompt`).

### 5.2 Clean-Speech ASR Alignment, Diarization & Prosody
- **ASR Providers (`asr_service.py`):** Uses Groq `whisper-large-v3` (passing rolling `context_prompt` across chunks) with automatic CPU `faster-whisper` (`base`) fallback and confidence filtering (`no_speech_prob`, `avg_logprob`, `compression_ratio`, non-lexical repetition guard).
- **Word Alignment & Sentence Reconstruction:** `_attach_words` maps Groq's flat word timings against each segment's lexical tokens (preventing trailing words like `"noise reduction."` from detaching when Groq rounds segment ends early). `_coalesce_unpunctuated_segments` and `split_sentences_with_words(pause_gap_s=0.85)` keep natural multi-clause utterances intact while separating distinct multi-speaker turns.
- **Diarization & Question Detection (`enhancement.py`):** Anchor clusters (`>= 1.05s`) separate speakers by cosine vocal-tract distance (`>= 0.22`) or semitone delta (`>= 5.0` st), assign short turns by nearest anchor, annotate each turn with a single delivery tag (`Urgent`, `Emphatic`, `Assertive`, `Hesitant`, `Soft`, `Neutral`), and detect questions via phrasing patterns or terminal vocal pitch rise (`>= +10 Hz`).

### 5.3 Leak-Free 10-Class Sound Dataset & ResNet-18 Training (`Notebook 02`)
- **Corpus Construction:** Combined **ESC-50** and targeted **FSD50K Parquet** shards (`huggingface.co/datasets/philgzl/fsd50k`) into 10 workplace classes: `clapping` (incorporating footsteps/thuds/impacts), `coughing`, `desk_tapping` (wood knocks/taps), `giggling`, `glass_breaking`, `keyboard_typing`, `laughing`, `scoffing` (sighs/gasps), `sneezing`, and explicit `speech` negative guard (`Speech`/`Whispering`).
- **Strict Split Hygiene:** Grouped FSD50K clips strictly by Freesound Parent ID across **Folds 1–3 Train (`784` clips)**, **Fold 4 Validation (`265` clips)**, and **Fold 5 Unseen Test (`301` clips)**.
- **Model Architecture & Adaptation:** Adapted torchvision **ResNet-18** (`11,237,194` parameters) by averaging ImageNet RGB `conv1` weights down to 1 spectrogram channel over 128-Mel (`n_fft=1024`, `hop_length=512`) log-Mel inputs with SpecAugment and active-impulse cropping (`30` epochs, AdamW + Cosine Annealing + label smoothing). Preserved compact 4-block `SonicCNN` (`Notebook 02b`) as optional fallback.

### 5.4 Forensic AI Voice Authenticator & Grounded Copilot
- **Biometric Authenticity (`authenticator.py`):** Computes micro-pitch jitter (`_parabolic_f0`), amplitude shimmer, LPC glottal residual kurtosis (`lpc.py`), inter-frame spectral flux, zero-energy pause floor (`< 0.0005 RMS`), and `5.5–7.9 kHz` spectral flatness across active speech intervals into an explainable `0–100%` risk score.
- **Action Items, Scenarios & Copilot (`agent_service.py`):** Feeds structured turn summaries (excluding raw audio binary noise) into Groq `openai/gpt-oss-20b` (with fallback `openai/gpt-oss-120b` / `qwen/qwen3-32b` and deterministic word-boundary/regex fallback `_SELF_COMMIT_RE`, `_DELEGATED_COMMIT_RE`) while quoting recorded speech strictly as untrusted data to block prompt injection.

### 5.5 Relational MySQL 8 Persistence & Full-Stack Workspace (`session_store.py`, `main.py`, `frontend/`)
- **Schema Design (`soniccaption` on MySQL 8.0.42 via SQLAlchemy Core + PyMySQL):**
  - `sessions`: Metadata, denoiser SNR stats, `LONGTEXT` `summary`, `timeline_json`, and `metrics_json`.
  - `session_audio`: Dedicated 1:1 child table (`session_id FK ON DELETE CASCADE`) holding standardized 16 kHz mono WAV `LONGBLOB`, MIME type, sample rate, byte count, and SHA-256 hash—eliminating loose `.wav` files and guaranteeing ACID atomic save/delete behavior (plus isolated `SONICCAPTION_DB_PATH` SQLite mode for automated tests).
  - `reminders`: User notes/bookmarks (`ON DELETE SET NULL`).
  - `alerts`: Legacy event audit log.
- **Workspace Tabs & Exports:** React 19 UI (`Meeting Studio`, `Live Meeting Radar`, `AI Voice Authenticator`, `Voice Copilot`, `Deaf Professionals Guide`, `Model Specs` modal, Light/Dark theme switcher) connected to FastAPI REST routes and `.srt`, `.vtt`, `.json`, `.csv`, and `.txt` exporters.

---

## 6. Experimental Results & Verification

### 6.1 Sound Classifier Selection & Fold-5 Evaluation
ResNet-18 outperformed our 4-block scratch `BaselineSonicCNN` (`69.10%` test) by **+14.29 percentage points** on strictly unseen Fold 5 (`301` clips across `10` classes), reaching **88.68%** peak Fold-4 validation accuracy, **83.39%** Fold-5 test accuracy, and **0.825 Macro-$F_1$** (`0.830` mean recall):

| Sound Class (`Fold 5`) | Precision | Recall | $F_1$-Score | Test Clips (`Support`) |
|---|---:|---:|---:|---:|
| `clapping` | 0.75 | 0.89 | 0.81 | 27 |
| `coughing` | 0.69 | 0.77 | 0.73 | 26 |
| `desk_tapping` | 1.00 | 0.69 | 0.81 | 32 |
| `giggling` | 0.83 | 0.68 | 0.75 | 22 |
| `glass_breaking` | 1.00 | 0.93 | **0.97** | 30 |
| `keyboard_typing` | 0.76 | 0.93 | 0.83 | 27 |
| `laughing` | 0.82 | 0.90 | 0.86 | 31 |
| `scoffing` | 0.67 | 0.87 | 0.75 | 23 |
| `sneezing` | 0.94 | 0.85 | 0.90 | 55 |
| `speech` *(Negative Guard)* | 0.88 | 0.79 | 0.83 | 28 |
| **Overall / Macro Avg** | **0.83** | **0.83** | **0.825** | **301 (`83.39%` Acc.)** |

*(Numbers reported verbatim from [`evaluation_metrics.json`](backend/src/soniccaption/services/weights/evaluation_metrics.json) and [`config.json`](backend/src/soniccaption/services/weights/config.json).)*

### 6.2 End-to-End Integration, Database & Speech Pipeline Verification
| Verification Check | What Was Tested | Observed Outcome |
|---|---|---|
| **Backend Automated Suite** | Full `pytest backend/tests` suite (DSP, VAD, ASR alignment, CNN guards, HMM, fusion, MySQL/SQLite BLOB CRUD, Copilot, APIs) | **110 / 110 passed** (`0` failures) |
| **Live MySQL 8 Persistence** | FastAPI connected to `MySQL 8.0.42` (`127.0.0.1:3306/soniccaption`) uploading, streaming, DTW-querying & cascade-deleting WAV BLOB | `sessions` + `session_audio` `LONGBLOB` (`160,044 B`, SHA-256) stored & `ON DELETE CASCADE` verified (`0` disk `.wav` files) |
| **Clean-Speech Caption Reconstruction** | Real `29.22s` uploaded speech+cues file (`Recording 1.wav`, SNR `22.93 -> 35.53 dB`) through `_run_multimodal_core` | Clean full-sentence turns (`'Ok now this part of the audio, I will not use noise reduction.'`, questions `?`) + `[Applause]` & `[Coughing]` preserved |
| **Biometric Deepfake Screening** | Synthetic sample (`ai_voice_andrew.mp3`) vs real human meeting speech | Synthetic sample flagged **`94% AI Probability`** (LPC kurtosis `12.31`, HF flatness `0.107`, `0.00001` RMS pauses); human call verified `97% Human` (`0.72%` jitter) |

---

## 7. Discussion, Limitations, SDG Impact & Team Split

- **Practical Findings:** Pre-ASR spectral subtraction helped noisy clips (`noise_floor_rms >= 0.015`), but slightly thinned clean consonants—highlighting why adaptive clean-speech gating paired with lexical word alignment was vital to match Live Radar fluency in Meeting Studio.
- **Known Limitations:** Fast overlapping simultaneous crosstalk between multiple speakers can still merge within a single ASR segment window (`~3.6–10 ms` per-window CNN CPU inference remains fast, while real-time Whisper transcription assumes Groq API access or slower CPU `faster-whisper` latency).
- **UN Sustainable Development Goals:** Directly advances **SDG 10 (Reduced Inequalities — Target 10.2)**, **SDG 8 (Decent Work — Target 8.5)**, **SDG 9 (Resilient Accessible Infrastructure & Voice Safety)**, and **SDG 4 (Inclusive Education via Visual DSP)**.
- **Group Ownership:**
  - **Satyam Chaturvedi (`2548547`):** Signal DSP (`spectral.py`, `lpc.py`, `vq.py`, `dtw.py`, `enhancement.py`), `SonicAcousticResNet18` (`Notebooks 01, 02, 04`), `authenticator.py`, `session_store.py` (MySQL 8 BLOB store), `agent_service.py` (Copilot & Action Items).
  - **Huda Maniyar (`2548526`):** `vad.py`, `asr_service.py` (Whisper + `faster-whisper` + lexical alignment), `sound_cnn.py` + ambient guards, backup 5-fold `SonicCNN` (`Notebook 02b`), `hmm.py`, `timeline/fusion.py` (`Notebook 03`).
  - **J.V. Baarathi (`2548514`):** FastAPI orchestration & streaming WAV/export routes (`main.py`), full React 19 UI (`App.tsx`, `StudioTabs.tsx`), WaveSurfer player (`WavePlayer.tsx`), DSP canvases (`VisualCanvas.tsx`), browser Sinc resampler (`wavEncoder.ts`), Light/Dark UX.

---

## 8. Alignment with CIA III Evaluation Rubric (50 Marks — Dr. Jobin Francis)

| Sl. No. | Criterion | Max Marks | Key Deliverable Evidence in SonicCaption |
|:---:|---|:---:|---|
| **1** | Problem Formulation, System Design, Implementation & Execution | 20 | End-to-end 16 kHz DSP + Silero VAD + Whisper ASR + 10-Class ResNet-18 + HMM + DTW + Forensics + MySQL 8 BLOB store (`110/110` tests passing). |
| **2** | Presentation, Demonstration, Q&A | 15 | CHRIST-branded deck ([SonicCaption_CHRIST_Presentation.pptx](SonicCaption_CHRIST_Presentation.pptx)), spoken walkthrough ([SonicCaption_Presentation_Script.md](SonicCaption_Presentation_Script.md)), and live Studio/Radar/Auth/Copilot execution. |
| **3** | Innovation & Real-World Application | 5 | Hybrid DSP+AI, hallucination-free room sensing (`speech` guard + `dyn_db`), clean-speech ASR gating + lexical alignment, 4-clue TTS forensics, MySQL BLOB cascade persistence, UN SDGs 10/8/9/4. |
| **4** | Project Report & Documentation | 10 | Printout sheets ([SonicCaption_Evaluation_Printouts.md](SonicCaption_Evaluation_Printouts.md)), this final report ([SonicCaption_CIA_III_Final_Report.md](SonicCaption_CIA_III_Final_Report.md)), plain-English guide ([SonicCaption_Complete_Guide.md](SonicCaption_Complete_Guide.md)), and LaTeX package ([report/main.tex](report/main.tex)). |

---

## 9. References (IEEE Format)

1. H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition," *IEEE Transactions on Acoustics, Speech, and Signal Processing*, vol. 26, no. 1, pp. 43–49, Feb. 1978.
2. S. F. Boll, "Suppression of acoustic noise in speech using spectral subtraction," *IEEE Transactions on Acoustics, Speech, and Signal Processing*, vol. 27, no. 2, pp. 113–120, Apr. 1979.
3. S. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," *IEEE Transactions on Acoustics, Speech, and Signal Processing*, vol. 28, no. 4, pp. 357–366, Aug. 1980.
4. L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," *Proceedings of the IEEE*, vol. 77, no. 2, pp. 257–286, Feb. 1989.
5. L. R. Rabiner and B.-H. Juang, *Fundamentals of Speech Recognition*. Englewood Cliffs, NJ, USA: Prentice-Hall, 1993.
6. K. J. Piczak, "ESC: Dataset for environmental sound classification," in *Proc. 23rd ACM Int. Conf. Multimedia*, 2015, pp. 1015–1018.
7. E. Fonseca, X. Favory, J. Pons, F. Font, and X. Serra, "FSD50K: An open dataset of human-labeled sound events," *IEEE/ACM Trans. Audio, Speech, Language Process.*, vol. 30, pp. 829–852, 2022.
8. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.
9. D. S. Park et al., "SpecAugment: A simple data augmentation method for automatic speech recognition," in *Proc. Interspeech*, 2019, pp. 2613–2617.
10. Silero Team, "Silero VAD: Pre-trained enterprise-grade voice activity detector," GitHub Repository, 2021.
11. A. Radford et al., "Robust speech recognition via large-scale weak supervision," in *Proc. Int. Conf. Machine Learning (ICML)*, 2023, pp. 28492–28518.
