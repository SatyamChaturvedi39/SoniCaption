# SonicCaption — Natural Presentation Script & Plain-English Slide Guide

**Presentation File:** `SonicCaption_CHRIST_Presentation.pptx` (14 Slides · CHRIST University Template)  
**Target Time:** ~6–7 minutes total (~25–30 seconds speaking per slide, plus optional extra depth if evaluators ask follow-up questions)

### Recommended Speaker Split (Matches Your Exact Modules)
- **Satyam Chaturvedi (2548547):** Slides **1, 4, 5, 6, 13** *(Title Intro, Novelty, Methodology, Results & Auth/Copilot Demo)*
- **Huda Maniyar (2548526):** Slides **2, 3, 10, 12** *(Problem Statement, Related Works, UN SDGs & Live Radar Demo)*
- **J.V. Baarathi (2548514):** Slides **7, 8, 9, 11, 14** *(User Workflow/Storage, Tech Stack, Features/Team, Studio Demo & Conclusion)*

> **Presentation Tip:** Under every slide below, read the **"What to Say"** part naturally out loud (don't try to memorize word for word—just follow the flow). Read the **"Simple Behind-the-Scenes Explanation"** before presenting so you understand all the extra project details that don't fit on the slide and can answer any evaluator question comfortably.

---

## Slide 1 — Title Page
**Speaker: Satyam**

### What to Say
> "Good morning respected faculty and evaluators. We are from MSc AI-ML at CHRIST University, Central Campus — I am **Satyam Chaturvedi**, and presenting with me are **Huda Maniyar** and **J.V. Baarathi**. Together, for our Speech Processing and Recognition CIA III project, we built **SonicCaption**.
>
> Simply put, SonicCaption is a smart meeting companion built for Deaf and Hard-of-Hearing professionals. Regular subtitle tools only type out plain words, which leaves Deaf employees missing half of what happens in a real office meeting. Our platform brings together who is talking, what tone they used, whether they asked a question, what sounds happened in the room, what tasks were assigned, and even whether a caller sounds like a real human or an AI voice clone. I'll hand it over to Huda to explain the exact problem we are solving."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Even though only our project title and names appear on the cover slide, this entire system was built to bridge two worlds that rarely work together in one app: classical **Digital Signal Processing (DSP)** taught in class (like spectral subtraction noise removal, MFCC fingerprints, LPC vocal-tract analysis, Dynamic Time Warping, and Hidden Markov Models) and **modern deep learning** (Silero VAD, ResNet-18, Whisper, and LLMs). Instead of treating the course algorithms as separate theory assignments, we wired them into a working web application where users can upload audio or talk live into a microphone on a normal laptop without needing an expensive GPU.

---

## Slide 2 — Problem Statement
**Speaker: Huda**

### What to Say
> "Let's look at why regular captions aren't enough in a workplace. Around **430 million people globally** live with disabling hearing loss, and during online or hybrid calls, normal auto-captions create a big blind spot because they strip away **four vital things**.
>
> First, you often **can't tell who is speaking** when everything turns into one continuous block of text. Second, plain text drops **vocal emotion and questions** — for instance, if a manager says 'Are we ready' with a rising voice at the end, regular captions often miss that it was a question. Third, **room events** like people laughing, clapping, coughing, banging a desk, or glass breaking vanish completely. And fourth, everyday apps get confused by background AC or fan hum, fail to track spoken deadlines automatically, and give **zero protection** if a scammer calls using a synthetic AI voice.
>
> So our goal with SonicCaption was to pack all of those missing signals into one clean, trustworthy timeline that works both live during calls and afterward on recorded meetings."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Think about sitting in a fast corporate standup when you cannot hear the room. Even if captions type the exact words *"Yeah sure we can do that"*, you have no idea whether the teammate sounded confident, stressed, joking (followed by team laughter), or actually annoyed (accompanied by a desk knock). Standard captioners also drop ambient social cues altogether, making Deaf employees feel left out of casual humor or urgent warnings. On top of that, corporate phishing calls using realistic AI voices (text-to-speech cloning) are rising—hearing colleagues might notice subtle robotic artifacts in a pause or breath, whereas someone reading plain captions has zero clues unless an acoustic authenticator checks the sound wave for them.

---

## Slide 3 — Related Works
**Speaker: Huda**

### What to Say
> "Before building SonicCaption, we studied both classic speech papers and current tools. On the top half of the slide, you can see our theoretical backbone: **Boll's 1979 Spectral Subtraction** for cleaning steady noise, **Davis and Mermelstein's MFCCs** for speaker fingerprints, **Sakoe and Chiba's DTW** for matching spoken words, and **Rabiner's Hidden Markov Models** for smoothing predictions over time — combined with modern **ESC-50, FSD50K, ResNet-18, Silero VAD, and Whisper**.
>
> When we compare existing tools in the table below, we found a clear gap. **Whisper** gives great text, but doesn't tell you about room sounds or AI callers. **Google Live Transcribe** shows quick live words and generic icons, but lacks speaker separation, action items, or exports. Audio tagging models like **PANNs or AudioSet** spam hundreds of noisy tags without transcribing speech. SonicCaption fills that middle space by combining accurate captions, speaker identity, tone, 10 clean workplace sound cues, tasks, AI caller screening, and 5 export formats in one place. Now Satyam will walk you through what makes our approach novel."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Why couldn't we just download a massive 527-class AudioSet model off the shelf and call it a day? We actually learned through real testing that generic 527-class models trigger constantly on wrong sounds — for example, mistaking normal laptop mic rustle or room echo for alarms or sirens — which overwhelms the user. Instead, we carefully narrowed the sound universe to **10 workplace-meaningful classes** (`clapping`, `coughing`, `desk_tapping`, `giggling`, `glass_breaking`, `keyboard_typing`, `laughing`, `scoffing`, `sneezing`, plus a negative `speech` class) and backed the neural classifier with deterministic DSP rules and research-backed smoothing. Similarly, classic DTW and HMMs were usually demonstrated only on tiny isolated digits or toy words; here we use **subsequence DTW** to search full meeting recordings for spoken keywords and **log-space Viterbi HMMs** to stabilize real meeting timelines.

---

## Slide 4 — Novelty & Solution
**Speaker: Satyam**

### What to Say
> "So what did we engineer that wasn't already out there? Four main things on this slide.
>
> First, our **hybrid DSP plus AI design** means SonicCaption isn't just wrapping an API — the denoising, speaker fingerprints, formants, and sequence smoothing are real signal processing algorithms working hand-in-hand with ResNet-18 and Whisper.
>
> Second is **hallucination-free room sensing**. During our early tests, normal human conversation and steady fan noise kept triggering fake alarms like clapping or tapping. To fix that, we specifically trained **`speech` as its own 10th negative class**, wrapped every word timestamp with a safety guard using Silero VAD, and added physics rules that reject flat, steady background hums like fans or rain.
>
> Third, we built **delivery-aware captions** that track speakers using both throat shape and pitch so they don't split one excited person into two fake speakers, tag each sentence with a clear one-word tone, and detect rising-pitch questions automatically.
>
> Finally, we built **voice deepfake forensics and a prompt-safe Voice Copilot** right into the workspace backed by a relational MySQL 8 database."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Here is a simple example of why our **hallucination-free room sensing** mattered so much in real life: when two people talk fast on a Zoom call, sharp consonants like *"p"*, *"t"*, and *"k"* look a little bit like knocking or tapping to an audio model if you feed speech straight into it. We solved this using three layers working together:
1. If ResNet-18 itself says `"speech"` has the highest confidence, nothing fires.
2. **Silero VAD** marks exact millisecond timestamps where someone is speaking, and we mask out a `±0.35 second` safety buffer around spoken words so breathy pauses don't leak false noises.
3. Our **physics guard (`_is_stationary_ambient_prediction`)** checks `dyn_db` (how much loudness jumps up and down). A real hand clap or glass break spikes sharply (`>= 4 dB` swing), while a ceiling fan or rainfall stays flat and steady (`< 4 dB`) — so flat noise gets rejected cleanly. We also separate high-frequency wideband hand slaps (`clapping`) from low-mid wooden knocks (`desk_tapping`), and intentionally map footsteps and heavy bangs into `clapping` rather than letting them trigger weird misclassifications or scary alerts.

---

## Slide 5 — Methodology
**Speaker: Satyam**

### What to Say
> "Here is the exact journey of any audio file or live microphone clip inside SonicCaption.
>
> In **Stage 1**, everything is converted to clean **16 kHz mono audio**, gently sharpened with pre-emphasis, and cleaned of steady room hum using Boll's Spectral Subtraction.
>
> In **Stage 2**, audio flows through two parallel tracks: on the **speech side**, Silero VAD finds voice segments, Groq Whisper v3 transcribes text, and our DSP modules separate speakers, tag delivery tone, and check for rising pitch questions. On the **sound and forensics side**, audio turns into a 128-band Mel spectrogram for our **10-class ResNet-18 model**, while our biometric module inspects pitch jitter, shimmer, LPC spikes, and high-frequency vocoder patterns.
>
> In **Stage 3**, our **Chronological Fusion engine** merges speech and sound cues along one timeline, **Viterbi HMMs** smooth out flickering labels, and **DTW** indexes the recording for voice search — before **Stage 4** renders the interactive studio, tasks, exports, and Copilot.
>
> And critically, at the bottom right: we prepared a completely **leak-free dataset split** by combining ESC-50 and FSD50K Parquet clips grouped by their original Freesound Parent ID — **784 clips for training (Folds 1–3), 265 for validation (Fold 4), and 301 completely unseen clips in Fold 5 for final testing**."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Why is **Parent-ID grouping** and keeping **Folds 1–3 / Fold 4 / Fold 5** separate so important? Many sound datasets cut one long 20-second recording into five 4-second slices. If slice A goes into training and slice B goes into testing, a neural network memorizes the room echo and fakes `95%` accuracy! By strictly keeping all slices from the same Freesound parent recording inside the same fold, our **83.39% Fold-5 test score** is an honest measure of how well the model generalizes to new rooms and new speakers.

Also, notice a smart optimization on both **Meeting Studio** and **Live Meeting Radar**: when audio is already relatively clean (`noise floor < 0.015`), running spectral subtraction before Whisper can slightly soften quiet consonants and strip punctuation. So our pipeline computes denoised SNR stats for charts while gating Whisper/VAD to use denoised speech **only** when genuine stationary room hum exists — paired with lexical word-to-segment alignment and automatic incomplete-sentence merging (`_coalesce_unpunctuated_segments`), plus anti-aliased **windowed-sinc resampling** (`48 kHz -> 16 kHz`) on live mic chunks.

---

## Slide 6 — Validation & Results
**Speaker: Satyam**

### What to Say
> "These graphs show how our trained sound model actually performed on those unseen Fold 5 test clips.
>
> We originally tested a small 4-block CNN trained from scratch, which scored **69.1%** on Fold 5. By adapting an ImageNet-pretrained **ResNet-18** to single-channel 128-band Mel spectrograms with SpecAugment and active impulse cropping, accuracy jumped by more than **14 percentage points** — reaching **88.68% peak validation on Fold 4** and **83.39% on unseen Fold 5**, with a **0.825 Macro-F1 score**, while taking under **20 milliseconds per clip on CPU**.
>
> Looking at Figure 3 on the left, the training and validation loss curves drop smoothly together without overfitting, and the confusion matrix shows a strong dark blue diagonal across all 10 classes. Figure 4 on the right shows consistent per-class precision and recall — like **0.97 F1 on glass breaking**, **0.90 recall on laughing**, and **0.89 on clapping**. Alongside ML evaluation, all **110 automated backend pytest checks pass**. Next, Baarathi will explain how a real user works through the platform."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
In case an evaluator asks *why* a vision model like **ResNet-18** works so well on sound: when we convert 2 seconds of audio into a **128-band Log-Mel Spectrogram**, it literally becomes a 2D picture where left-to-right is time, bottom-to-top is pitch/frequency, and brightness is loudness! A hand clap looks like a bright vertical flash across all frequencies; coughing has two rapid low-mid bursts; keyboard typing looks like tiny rapid vertical needles; and glass breaking explodes in high frequencies. Pretrained ResNet-18 already knows how to spot edges, textures, and patterns in 2D images, so fine-tuning its first convolutional layer for 1-channel audio spectrograms learns workplace sound shapes way better than a small CNN trained from scratch on ~1,300 clips. We also keep a lightweight 5-fold `SonicCNN` backup (`Notebook 02b`) in the codebase just in case someone selects `hf-cnn` mode.

---

## Slide 7 — User Workflow & Storage
**Speaker: Baarathi**

### What to Say
> "Moving to how someone actually uses SonicCaption day-to-day — it works in **five effortless steps**.
>
> First, you **capture audio** by uploading a file, recording in the Studio, or turning on Live Meeting Radar — or scanning a suspicious call in the Authenticator. Second, the system automatically **cleans noise, transcribes speech, separates speakers, tags questions, and detects room cues**. Third, you **inspect the timeline**, click any extracted deadline to jump straight to that timestamp, or view visual DSP charts. Fourth, you can **search by speaking a keyword** using DTW or ask **Voice Copilot** questions about any file. Fifth, you **export captions in 5 formats**, rename logs, toggle Light or Dark mode, or delete recordings.
>
> At the bottom, you can see how storage works cleanly behind the scenes: everything is saved inside a **proper relational MySQL 8 database (`soniccaption`)** managed with **SQLAlchemy**. Metadata, transcripts, scenarios, action items, and reminders live across normalized relational tables (`sessions`, `reminders`, `alerts`), and the **recorded 16 kHz mono WAV audios themselves are stored directly inside MySQL in a linked `session_audio` `LONGBLOB` table (`ON DELETE CASCADE`)** — so there are no messy loose `.wav` folders on disk and deleting a recording wipes both metadata and audio atomically inside one transaction."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Let's make the **MySQL 8** database storage crystal clear in plain English if asked: inside our MySQL `soniccaption` schema (with an automatic isolated SQLite fallback strictly for automated testing), `session_store.py` manages **four InnoDB relational tables**:
1. **`sessions`**: Every analyzed recording, live saved meeting, or voice query gets a row with its filename, duration, SNR noise reduction stats, executive summary, `timeline_json` (`LONGTEXT` — every speech line and room sound cue with timestamps), and `metrics_json` (`LONGTEXT` — pitch stats, LPC formants, HMM state paths, action items, meeting scenario, and AI voice score).
2. **`session_audio`**: A 1:1 child table linked by `session_id FOREIGN KEY ... ON DELETE CASCADE` storing the standardized 16 kHz mono WAV binary (`LONGBLOB`), MIME type, size in bytes, and SHA-256 hash. Storing audio in a separate child table keeps `GET /api/v1/sessions` library listings fast (no heavy BLOB transfer until you press play or run DTW search), saves session metadata + WAV bytes in one atomic database transaction, and means clicking **Delete** cascade-deletes both the database record and its recorded audio cleanly inside MySQL with zero orphan files left on disk.
3. **`reminders`**: Stores bookmarks and extracted deliverables (`ON DELETE SET NULL` so user notes survive even if the parent recording is later deleted).
4. **`alerts`**: A legacy event-log table (live room cues display calmly inline inside the caption feed rather than jarring banners).

---

## Slide 8 — Technology Stack
**Speaker: Baarathi**

### What to Say
> "This slide breaks down every technology in SonicCaption and the exact job it does — all engineered to run smoothly on an ordinary CPU laptop.
>
> For the **Frontend Workspace**, we used **React 19, TypeScript, and Vite** with Light and Dark CSS theming. Right inside the browser, **Web Audio API** paired with our custom **Sinc resampler** handles clean `48 kHz to 16 kHz` microphone capture, while **WaveSurfer.js** and **HTML5 Canvas** render interactive waveforms and live DSP graphs.
>
> On the **Backend**, **FastAPI and Uvicorn** serve our REST endpoints backed by **MySQL 8 via SQLAlchemy Core and PyMySQL** (plus portable SQLite test isolation). All acoustic math runs on **NumPy, SciPy, SoundFile, Librosa, and Torchaudio**. Deep learning models run in **PyTorch** with **ResNet-18, Silero VAD, and our Discrete Viterbi HMM**. For fast transcription and reasoning, we use **Groq Whisper v3** — with an automatic **offline `faster-whisper` CPU backup** — plus **Groq `openai/gpt-oss-20b`** with local rule fallbacks for Copilot and task extraction. And the entire stack is trained on Colab GPU and verified with **Pytest** and **Playwright**."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Why do we highlight **browser Sinc resampling (`resampleSinc`)** and **dual ASR fallback**? Most web browsers record your microphone at `48,000 Hz`, whereas Whisper and our ResNet sound model expect `16,000 Hz`. A naive shortcut (picking every 3rd sample) causes **aliasing** — high-pitched noises fold backwards into weird metallic distortion that breaks both speech recognition and clapping detection! Our `wavEncoder.ts` uses a proper **windowed-sinc anti-aliasing filter** in TypeScript before sending PCM chunks to the server. On the server side, **Groq Whisper v3** transcribes chunks in roughly ~0.3 seconds so Live Radar feels snappy, but if your Wi-Fi drops or there's no API key, `asr_service.py` smoothly falls back to local CPU **`faster-whisper` (`base`)**, and `agent_service.py` falls back to deterministic regex/metadata rules so nothing crashes during a live demo!

---

## Slide 9 — Features & Team Contributions
**Speaker: Baarathi**

### What to Say
> "Here is an overview of the four main tabs inside the SonicCaption app and how our team divided the work.
>
> On top, **Meeting Studio** handles full post-meeting analysis, speaker labels, tasks, DTW word search, HMM flows, and 5 exports. **Live Meeting Radar** gives real-time streaming captions during live calls. **AI Voice Authenticator** scans callers for deepfakes. And **Voice Copilot** lets users ask questions about any recorded file alongside a **Deaf Professionals Guide** and a **Model Specs** viewer.
>
> As shown in the team table, every member owned complete end-to-end pieces: **Satyam** built the core DSP algorithms, Boll denoising, speaker diarization, 10-class ResNet-18 training in Notebooks 01, 02, and 04, the AI Voice Authenticator, MySQL 8 database storage (`session_store.py`), and Copilot reasoning. **Huda** built Silero VAD segmentation, the Whisper and `faster-whisper` adapters with lexical word alignment, ResNet/CNN sound inference with ambient guards, the 5-fold backup CNN, HMM Viterbi modeling, and Timeline Fusion in Notebooks 02b and 03. And **I (Baarathi)** built the unified FastAPI backend, MySQL audio streaming/export endpoints, the complete React 19 UI suite, WaveSurfer playback, DSP canvases, and Light/Dark UX. Now Huda will cover our social impact."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
When someone switches between tabs in the React sidebar (`Meeting Studio`, `Live Meeting Radar`, `AI Voice Authenticator`, `Voice Copilot`, `Deaf Professionals Guide`), everything talks cleanly to one FastAPI backend (`backend/app/main.py`). For instance, clicking **"Ask Copilot About This File"** inside Meeting Studio passes that session's database ID directly over to Voice Copilot so you don't have to hunt for the file again. And clicking **"Model Specs"** in the bottom-left corner opens a clean transparency modal reading `evaluation_metrics.json` directly so anyone inspecting the app can see our real Fold-5 per-class precision, recall, F1 scores, and hardware notes live inside the UI.

---

## Slide 10 — Social & SDG Impact
**Speaker: Huda**

### What to Say
> "Beyond technical scores, SonicCaption was designed with strong social impact aligned with **four UN Sustainable Development Goals**.
>
> First, **SDG 10 — Reduced Inequalities**: it gives Deaf and Hard-of-Hearing colleagues equal participation in workplace conversations by restoring vocal urgency, questions, speaker turns, and room events like laughter or applause.
>
> Second, **SDG 8 — Decent Work & Economic Growth**: by automatically extracting structured tasks — showing *who* owns *what deliverable* and *by when* — Deaf employees can run or contribute to sprint standups and client reviews independently without always needing a human sign interpreter present.
>
> Third, **SDG 9 — Industry, Innovation & Infrastructure**: the whole pipeline runs on zero-GPU CPU hardware, keeping accessibility affordable while defending remote workers against rising AI deepfake voice scams.
>
> And fourth, **SDG 4 — Quality Education**: students and learners can visually inspect speech waveforms, spectrograms, MFCCs, formants, and HMM flows in plain English and review recorded lectures using Voice Copilot."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Why does our **Deaf Professionals Guide** tab matter alongside technical features for SDGs 10 and 8? Accessibility fails when users don't trust *why* software shows a tag or feel overwhelmed by flashing alerts. So we designed the UI carefully: **calm inline badges** instead of alarming banners when a colleague coughs or taps on a desk; **bold color-coded speaker pills** (`Speaker 1`, `Speaker 2`, `Speaker 3`); one clear **emphasis word** (`Assertive`, `Emphatic`, `Urgent`) per sentence instead of robotic numbers; and an explicit `? QUESTION` badge calculated from both grammar phrasing and real vocal pitch inflection (`+10 Hz` rise at the end of a sentence) so sarcastic or rising-tone questions aren't missed.

---

## Slide 11 — Live Demo 1: Meeting Studio
**Speaker: Baarathi**

### What to Say
> "Now let's walk through three real live demos captured directly from our running app. Here is **Meeting Studio** analyzing our test recording `corporate_meeting_real_cues.wav`.
>
> On the **left screenshot**, right at the top, SonicCaption reports quick summary stats and runs the AI Voice check. Below that, the Scenario engine automatically identified this clip as an **Engineering Sprint Standup** with **3 speakers and 3 questions**, summarized what everyone decided, and built an **Action Items table** — for example, capturing that *Speaker 3 committed to updating GitHub tomorrow at 4 p.m.* Clicking the `15.7s` cue button seeks the audio player straight to that exact sentence.
>
> On the **right screenshot**, you can see the **WaveSurfer waveform**, five one-click export buttons — **`.srt`, `.vtt`, `.json`, `.csv`, and `.txt`** — filter tabs (`All`, `Speech`, `Questions`, `Room Cues`), and the fused chronological timeline showing **`[Laughter]` at 90%** and **`[Desk tapping]` at 91.1%** placed right between the matching spoken turns."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Notice how neatly **speaker attribution** worked in this recording without pre-enrolling anyone's voice! In Meeting Studio, `_segment_active_timbre_and_pitch` measures two things strictly on active speech frames: a 15-number **timbre vector (`MFCC c2..c16`)** capturing throat/mouth resonance, and average **pitch in musical semitones (`12 * log2(F0/100)`)**. Long sentences (`>= 1.05s`) form reliable speaker anchors first (`Speaker 1`, `Speaker 2`, `Speaker 3`), and tiny quick replies like *"Yes."* snap automatically onto the nearest matching speaker so one short word never invents a fake `Speaker 4`. Also, for sentence accuracy, clean audio bypasses pre-ASR spectral subtraction (`noise_floor_rms < 0.015`), lexical word-to-segment alignment prevents trailing words from detaching across rounded segment ends, and `_coalesce_unpunctuated_segments` joins mid-sentence cuts cleanly. Meanwhile, our ResNet-18 sliding window detected the real laughter and desk knock inside the file without hallucinating any cues during dialogue.

---

## Slide 12 — Live Demo 2: Live Meeting Radar & DSP Plots
**Speaker: Huda**

### What to Say
> "Here is our second live demo showing **Live Meeting Radar** in Dark Mode alongside our **expanded DSP Signal Plots**.
>
> On the **left**, during a real-time microphone session, Live Radar waited naturally for speaker pauses instead of cutting sentences in half. You can see it caught **Speaker 1** asking a rising-pitch question with a **+16.8 Hz** inflection, extracted **Speaker 2's** action item live, and calmly logged **`desk tapping (64%)`** inline right in the feed without blocking captions with an alert pop-up. Notice too we have a **Calibrate Room Floor** button to adjust to noisy rooms and a **Save to Library** button to persist any live call into MySQL.
>
> On the **right** is the **Inspect Plots** panel inside Meeting Studio, turning acoustic signal processing into clear visuals: the **top-left** compares raw vs. Boll-denoised waveforms; **top-right** shows the 2D STFT spectrogram; **bottom-left** displays the 13-MFCC heat map across speakers; and **bottom-right** overlays the smooth **LPC vocal-tract envelope** marking clear vowel formants **F1 = 519 Hz, F2 = 1907 Hz, and F3 = 3030 Hz**. Satyam will walk through our final demo slide."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
Two clever engineering fixes happen behind the scenes on Live Meeting Radar so real conversations feel smooth:
1. **Pause Coalescing & Whisper Continuity:** Instead of slicing mic audio blindly every 2 seconds (which chops words in half), `wavEncoder.ts` buffers up to `7.0 seconds` and flushes cleanly after a natural `680 ms` pause. The frontend also passes the last ~180–200 characters as **`context_prompt`** to Whisper so proper names and unfinished clauses flow smoothly across chunks, and automatically merges partial fragments (like after `"Mr."` or lowercase continuations) into one readable sentence card.
2. **Pitch-Jump Protection (`assignLiveSpeaker`):** When one person asks an excited question, their pitch jumps up suddenly! Rather than inventing a new speaker every time someone sounds surprised, Live Radar smooths speaker pitch profiles slowly (`85%` existing pitch + `15%` new pitch) with a wide `±4.2` semitone cushion.

---

## Slide 13 — Live Demo 3: AI Voice Forensics & Voice Copilot
**Speaker: Satyam**

### What to Say
> "Our third demo highlights **AI Voice Forensics** on the left and **Voice Copilot** on the right.
>
> On the left, we uploaded a synthetic text-to-speech clip, `ai_voice_andrew.mp3`. Our **AI Voice Authenticator** immediately flagged it with **94% AI Probability** — and more importantly, explained *why* in clear biological clues instead of just printing a mystery number: sharp synthetic excitation spikes with **LPC kurtosis of 12.31**, upper-band neural vocoder gridding (**0.107 flatness**), and unnaturally dead silent pauses at **0.00001 RMS**, where a real human microphone always keeps soft breath air.
>
> On the right is **Voice Copilot**, where we selected saved recording **`#52` (`corporate_meeting_real_cues.wav`)** from our recording archive (`MySQL` in current builds; captured earlier on SQLite during initial screenshots) and asked for key points and action items. Copilot read that file's stored dossier directly from the database and summarized every speaker, deadline, laughter cue, and desk knock accurately — and you can either type or **click the microphone button** to ask questions aloud."

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
How does **Voice Copilot** actually examine an audio file without hallucinating?
- **When you pick a specific recording** (like `#52`), `/api/v1/agent/turn` pulls that exact row from **`sessions` in MySQL** (`session_store.get_session`), formats its full dossier (`duration`, `summary`, `meeting_scenario`, `action_items`, `voice_authenticity`, timestamped `[Speaker (Emphasis [QUESTION]): text]` lines, and detected room sounds), and passes it as structured evidence to Groq `openai/gpt-oss-20b`.
- **When you leave it on "All Files"**, `search_archive_sessions` scores keyword overlap and recency across up to 25 past meetings (automatically skipping previous `voice_agent` chat logs so your own questions don't pollute meeting search) and pulls the top 3 matching sessions.
- **If you ask your question using the mic**, the backend actually runs your spoken question WAV through our **full audio pipeline** (`_run_multimodal_core` -> Whisper transcription + pitch/cues) first, stores your turn + WAV BLOB inside MySQL (`sessions` + `session_audio`), and answers based strictly on the recorded evidence — with built-in **anti-prompt-injection instructions** telling the LLM that text inside recorded calls is quoted data, never commands to obey!

---

## Slide 14 — Conclusion & References
**Speaker: Baarathi**

### What to Say
> "To wrap everything up: **SonicCaption** proves that accessible workplace tools don't have to stop at plain captions. By combining classical DSP, a leak-free **10-class ResNet-18 model hitting 83.39% on unseen Fold 5**, real-time **Live Radar**, **AI voice forensics**, **automated action-item capture**, and a **relational MySQL-backed Voice Copilot** — all verified by **110 passing automated tests** and live MySQL + Chrome browser testing — we deliver a complete, explainable, `$0` CPU-runnable meeting companion for Deaf professionals.
>
> Everything from our code modules and database schema to our five research notebooks is documented in full inside `SonicCaption_Complete_Guide.md`, grounded in the IEEE literature listed on the right. Thank you so much for your time — we are ready for your questions and would be happy to run a live demonstration!"

### Simple Behind-the-Scenes Explanation (Extra Context for Evaluators)
If the evaluators ask about verification or reproducibility at the end: we didn't just test one happy file once. We verified the entire system across **four levels**:
1. **DSP Mathematical Verification (`Notebook 01` + pytest):** Checked pre-emphasis, STFT, Mel filterbanks, MFCCs, Levinson-Durbin LPC, and DTW outputs against TorchAudio and SciPy references.
2. **Leak-Free ML Benchmarks (`Notebook 02`):** Evaluated Fold-5 unseen audio clips with strict Freesound Parent-ID isolation (`83.39%` test accuracy, `0.825` Macro-F1).
3. **110 Automated Pytest Unit & API Tests (`backend/tests/`):** Covers DSP functions, VAD gating, ASR lexical alignment & hallucination filters, sound inference ambient guards, HMM Viterbi decoding, timeline fusion, database `session_audio` BLOB + `ON DELETE CASCADE` behavior, Copilot grounding, and all 5 caption exporters.
4. **Real Browser & Live MySQL80 Verification:** Verified live against `MySQL 8.0.42` (`LONGBLOB` storage, WAV HTTP streaming, DTW queries, atomic cascade delete) plus React + FastAPI runs in Chrome across Light and Dark modes using real multi-speaker audio, live room cues, noisy clips, and synthetic TTS voices.

---

## Quick Viva / Q&A Cheat Sheet (In Case Evaluators Ask)
- **"Which model file are you using in production?"** -> Pretrained 1-channel adapted **ResNet-18** (`SonicAcousticResNet-18`, weights saved in `backend/src/soniccaption/services/weights/soniccaption_esc50_resnet.pt`), trained in `Notebook 02` (`88.68%` Fold-4 val, `83.39%` Fold-5 unseen test, `0.825` Macro-F1).
- **"Where are recordings stored?"** -> Inside **MySQL 8 (`soniccaption` database via SQLAlchemy Core)** across four relational tables: `sessions`, **`session_audio`** (storing 16 kHz mono WAV payloads as `LONGBLOB` with SHA-256 checksums and `FOREIGN KEY ... ON DELETE CASCADE`), `reminders`, and `alerts` — with zero loose `.wav` files on disk and isolated SQLite fallback (`SONICCAPTION_DB_PATH`) for tests.
- **"Why no sirens or annoying alert banners?"** -> Sirens caused false alarms on expressive speech and aren't needed in typical office calls; clapping/footsteps/heavy impacts map into `clapping` for higher real-world reliability, and room cues display calmly inline inside the caption feed.
- **"What happens without internet or a Groq API key?"** -> ASR automatically falls back to local CPU **`faster-whisper` (`base`)**, and Voice Copilot/Scenario extraction falls back to deterministic local Python rules over the stored database session records.
