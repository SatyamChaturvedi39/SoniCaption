"""Unit tests for Member 1's enhancement, pitch tracking, and VQ speaker diarization."""

import numpy as np

from soniccaption.algorithms.enhancement import (
    diarize_speakers,
    estimate_pitch_contour,
    spectral_subtraction_denoise,
)
from soniccaption.audio.io import generate_synthetic_signal


def test_spectral_subtraction_improves_snr_and_preserves_length():
    clean = generate_synthetic_signal("vowel_ah", duration=1.0, sr=16000, f0=130.0).samples
    # Create audio with initial noise-only segment + speech+noise so noise floor drops noticeably
    rng = np.random.default_rng(7)
    noise = (0.04 * rng.standard_normal(len(clean))).astype(np.float32)
    noisy = clean.copy()
    noisy[:4000] = 0.0
    noisy = (noisy + noise).astype(np.float32)

    res = spectral_subtraction_denoise(noisy, sr=16000)
    assert res["denoised"].shape == noisy.shape
    assert res["denoised"].dtype == np.float32
    assert res["snr_after_db"] > res["snr_before_db"]
    assert res["snr_gain_db"] > 0.0


def test_pitch_contour_tracks_synthetic_vowel_f0():
    audio = generate_synthetic_signal("vowel_ah", duration=0.8, sr=16000, f0=140.0)
    res = estimate_pitch_contour(audio.samples, sr=16000)
    assert res["voiced_ratio"] > 0.5
    assert 125.0 <= res["mean_f0_hz"] <= 155.0


def test_diarize_speakers_separates_distinct_pitches():
    sr = 16000
    s1 = generate_synthetic_signal("vowel_ah", duration=0.6, sr=sr, f0=115.0).samples
    s2 = generate_synthetic_signal("vowel_ee", duration=0.6, sr=sr, f0=235.0).samples
    gap = np.zeros(int(0.2 * sr), dtype=np.float32)
    clip = np.concatenate([s1, gap, s2, gap, s1])
    segs = [
        {"start": 0.0, "end": 0.6, "text": "Hello one"},
        {"start": 0.8, "end": 1.4, "text": "Hello two"},
        {"start": 1.6, "end": 2.2, "text": "Back to one"},
    ]
    out = diarize_speakers(clip, segs, sr=sr, max_speakers=2)
    assert len(out) == 3
    assert out[0]["speaker"] == "Speaker 1"
    assert out[1]["speaker"] == "Speaker 2"
    assert out[2]["speaker"] == "Speaker 1"

    # With long pause padding and natural 137 Hz vs 175-210 Hz speaker turn shifts
    gap_long = np.zeros(int(1.0 * sr), dtype=np.float32)
    a1 = generate_synthetic_signal("vowel_ah", duration=1.2, sr=sr, f0=137.0).samples
    a2 = generate_synthetic_signal("vowel_ah", duration=0.8, sr=sr, f0=135.5).samples
    b1 = generate_synthetic_signal("vowel_ee", duration=1.1, sr=sr, f0=210.5).samples
    b2 = generate_synthetic_signal("vowel_ee", duration=1.3, sr=sr, f0=188.5).samples
    b3 = generate_synthetic_signal("vowel_ee", duration=1.1, sr=sr, f0=175.4).samples
    conv = np.concatenate([a1, gap_long, a2, gap_long, b1, gap_long, b2, gap_long, b3])
    conv_segs = [
        {"start": 0.0, "end": 2.2},
        {"start": 2.2, "end": 4.0},
        {"start": 4.0, "end": 6.1},
        {"start": 6.1, "end": 8.4},
        {"start": 8.4, "end": 9.5},
    ]
    conv_out = diarize_speakers(conv, conv_segs, sr=sr, max_speakers=3)
    assert [x["speaker"] for x in conv_out] == ["Speaker 1", "Speaker 1", "Speaker 2", "Speaker 2", "Speaker 2"]

    # Expressive single speaker stays Speaker 1
    single = np.concatenate([a1, gap_long, a2, gap_long, generate_synthetic_signal("vowel_ah", duration=1.0, sr=sr, f0=141.0).samples])
    s_out = diarize_speakers(single, [{"start": 0.0, "end": 2.2}, {"start": 2.2, "end": 4.0}, {"start": 4.0, "end": 5.0}], sr=sr, max_speakers=3)
    assert [x["speaker"] for x in s_out] == ["Speaker 1", "Speaker 1", "Speaker 1"]

    # Screenshot scenario: Speaker 1 (131 Hz) -> Speaker 2 (195 Hz) -> Speaker 1 emphasized (164.7 Hz)
    m1 = generate_synthetic_signal("vowel_ah", duration=1.8, sr=sr, f0=131.0).samples
    f2 = generate_synthetic_signal("vowel_ee", duration=2.2, sr=sr, f0=195.0).samples
    m1_emph = generate_synthetic_signal("vowel_ah", duration=2.0, sr=sr, f0=164.7).samples
    aba_clip = np.concatenate([m1, f2, m1_emph])
    aba_segs = [{"start": 0.0, "end": 1.8}, {"start": 1.8, "end": 4.0}, {"start": 4.0, "end": 6.0}]
    aba_out = diarize_speakers(aba_clip, aba_segs, sr=sr, max_speakers=3)
    assert [x["speaker"] for x in aba_out] == ["Speaker 1", "Speaker 2", "Speaker 1"]

    # Word-level multi-sentence splitting + one-word emphasis tag + vocal rising-pitch question detection
    from soniccaption.algorithms.enhancement import split_sentences_with_words, analyze_segment_prosody
    split_res = split_sentences_with_words([{
        "start": 0.0,
        "end": 5.0,
        "text": "Record my voice. Let us see.",
        "words": [
            {"word": "Record", "start": 0.2, "end": 0.8},
            {"word": "voice.", "start": 0.9, "end": 1.6},
            {"word": "Let", "start": 2.1, "end": 2.4},
            {"word": "see.", "start": 2.5, "end": 3.0},
        ],
    }])
    assert len(split_res) == 2
    assert split_res[0]["start"] == 0.2 and split_res[0]["end"] == 1.6

    # Synthetic rising pitch inflection (+50 Hz end-of-phrase) WITHOUT '?' still flags is_question=True
    t_q = np.linspace(0.0, 1.4, int(1.4 * sr), endpoint=False)
    f0_q = 120.0 + 55.0 * (t_q / 1.4) ** 2
    ph_q = np.cumsum(2.0 * np.pi * f0_q / sr)
    sig_q = (0.5 * np.sin(ph_q) + 0.25 * np.sin(2.0 * ph_q) + 0.12 * np.sin(3.0 * ph_q)).astype(np.float32)
    pros_q = analyze_segment_prosody(sig_q, [{"start": 0.0, "end": 1.4, "speaker": "Speaker 1", "text": "You updated GitHub"}], sr=sr)
    assert pros_q[0]["is_question"] is True
    assert " " not in pros_q[0]["emphasis_tag"] and len(pros_q[0]["emphasis_tag"]) > 2


def test_empty_signal_guards():
    empty = np.array([], dtype=np.float32)
    assert spectral_subtraction_denoise(empty)["snr_gain_db"] == 0.0
    assert estimate_pitch_contour(empty)["mean_f0_hz"] == 0.0
    assert diarize_speakers(empty, []) == []


def test_acoustic_scene_hmm_decoder():
    from soniccaption.algorithms.hmm import decode_acoustic_scene_hmm

    res = decode_acoustic_scene_hmm(
        duration=6.0,
        vad_segments=[{"start": 1.0, "end": 3.0}],
        sound_events=[{"label": "siren", "start": 4.0, "end": 5.5, "confidence": 0.92}],
        step_s=1.0,
    )
    assert res["step_s"] == 1.0
    assert len(res["observations"]) == 6
    assert len(res["best_path"]) == 6
    assert set(res["best_path"]).issubset({"Ambient", "Speech", "SoundEvent"})
    assert "Speech" in res["best_path"]
    assert "SoundEvent" in res["best_path"]

    empty_res = decode_acoustic_scene_hmm(0.0, [], [], step_s=1.0)
    assert isinstance(empty_res["best_path"], list)


def test_dtw_clip_signature_and_session_similarity():
    from soniccaption.algorithms.enhancement import extract_clip_signature, find_similar_sessions_dtw

    sr = 16000
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    tone_low = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    tone_low_near = (0.4 * np.sin(2.0 * np.pi * 450.0 * t)).astype(np.float32)
    tone_high = (0.4 * np.sin(2.0 * np.pi * 3400.0 * t)).astype(np.float32)

    assert extract_clip_signature(np.array([], dtype=np.float32)) == []

    sig_q = extract_clip_signature(tone_low, sr=sr, max_frames=24)
    sig_near = extract_clip_signature(tone_low_near, sr=sr, max_frames=24)
    sig_far = extract_clip_signature(tone_high, sr=sr, max_frames=24)

    assert 0 < len(sig_q) <= 24
    assert len(sig_q[0]) > 0

    sessions = [
        {"id": 10, "filename": "self.wav", "metrics": {"mfcc_signature": sig_q}},
        {"id": 11, "filename": "far.wav", "metrics": {"mfcc_signature": sig_far}},
        {"id": 12, "filename": "near.wav", "metrics": {"mfcc_signature": sig_near}},
        {"id": 13, "filename": "empty.wav", "metrics": {"mfcc_signature": []}},
    ]
    matches = find_similar_sessions_dtw(sig_q, sessions, current_session_id=10, top_k=3)
    matched_ids = [m["session_id"] for m in matches]
    assert len(matches) == 2
    assert 10 not in matched_ids
    assert 13 not in matched_ids
    assert matched_ids[0] == 12


def test_stationary_fan_noise_suppressed_while_tonal_siren_kept():
    from soniccaption.audio.vad import detect_speech
    from soniccaption.services.sound_cnn import detect_sound_events

    sr = 16000
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    fan = (0.006 * np.sin(2.0 * np.pi * 50.0 * t) + 0.003 * np.sin(2.0 * np.pi * 100.0 * t) + 0.010 * rng.normal(0.0, 1.0, t.size)).astype(np.float32)
    fan_den = spectral_subtraction_denoise(fan, sr=sr)["denoised"]

    for sig in (fan, fan_den):
        assert detect_speech(sig, sr) == []
        assert detect_sound_events(sig, sr, threshold=0.5, silence_rms=0.012, ignore_ambient=True) == []

    # Boosted indoor broadband hiss between speech pauses must never classify as rain
    hiss = (0.035 * rng.normal(0.0, 1.0, int(sr * 3.0))).astype(np.float32)
    assert detect_sound_events(hiss, sr, threshold=0.0, silence_rms=0.012, ignore_ambient=True, baseline_rms=0.030) == []

    # Non-stationary impulsive cue above room fan (or synthetic sweep in siren-enabled fixture) must survive ambient rejection
    import os
    from soniccaption.audio.io import load_audio
    if os.path.exists("test_audio/esc50_fold5_coughing.wav"):
        cough = load_audio("test_audio/esc50_fold5_coughing.wav", target_sr=sr, to_mono=True, normalize_peak=False).samples[: t.size]
        mixed_cough = (fan[: cough.size] + 0.6 * cough).astype(np.float32)
        ev_mix = detect_sound_events(mixed_cough, sr, threshold=0.35, silence_rms=0.012, ignore_ambient=True, baseline_rms=0.012)
        assert any(e["label"] == "coughing" for e in ev_mix)

    # Flat continuous tonal sweep is NOT emitted as a meeting emergency alert
    siren = (fan + 0.25 * np.sin(2.0 * np.pi * np.cumsum(700.0 + 250.0 * np.sin(2.0 * np.pi * 1.5 * t)) / sr)).astype(np.float32)
    events = detect_sound_events(siren, sr, threshold=0.30, silence_rms=0.012, ignore_ambient=True)
    assert all(e["label"] != "siren" for e in events)


def test_prosody_analysis_prosody_hmm_and_subsequence_dtw_spotter():
    from soniccaption.algorithms.enhancement import analyze_segment_prosody, subsequence_dtw_search
    from soniccaption.algorithms.hmm import decode_prosody_hmm

    sr = 16000
    s_soft = (0.35 * generate_synthetic_signal("vowel_ah", duration=0.8, sr=sr, f0=120.0).samples).astype(np.float32)
    s_loud = (0.95 * generate_synthetic_signal("vowel_ee", duration=0.8, sr=sr, f0=210.0).samples).astype(np.float32)
    gap = np.zeros(int(0.8 * sr), dtype=np.float32)
    clip = np.concatenate([gap[:sr // 2], s_soft, gap, s_loud, gap[:sr // 2]])

    segs = [
        {"start": 0.5, "end": 1.3, "speaker": "Speaker 1", "text": "Introduces the concept steadily."},
        {"start": 2.1, "end": 2.9, "speaker": "Speaker 1", "text": "Why does Viterbi beam search matter?"},
    ]
    prosody = analyze_segment_prosody(clip, segs, sr=sr)
    assert len(prosody) == 2
    assert prosody[1]["energy_ratio"] > prosody[0]["energy_ratio"]
    assert prosody[1]["delivery_style"] in ("Question / Rising", "Emphasized / Key Point")

    phmm = decode_prosody_hmm(prosody, duration=len(clip) / float(sr), step_s=1.0)
    assert len(phmm["best_path"]) == len(phmm["observations"]) > 0
    assert set(phmm["best_path"]).issubset({"TurnPause", "Explanation", "KeyEmphasis", "QuestionPrompt"})

    # Query the exact vowel_ee motif and confirm Subsequence DTW localizes it near [2.1, 2.9]s
    matches = subsequence_dtw_search(s_loud, clip, sr=sr, top_k=2)
    assert len(matches) >= 1
    top = matches[0]
    assert abs(top["start"] - 2.1) <= 0.45
    assert top["similarity_pct"] > 50.0


def test_synthetic_voice_detector():
    from soniccaption.algorithms.authenticator import detect_synthetic_voice
    sr = 16000
    # Synthetic monotone glottal train -> should detect synthetic/robotic signature
    rob = generate_synthetic_signal("vowel_ah", duration=1.5, sr=sr, f0=130.0).samples
    res_rob = detect_synthetic_voice(rob, sr=sr, speech_intervals=[{"start": 0.0, "end": 1.5}])
    assert res_rob["is_synthetic"] is True
    assert res_rob["authenticity_score"] <= 44
    assert "jitter_percent" in res_rob["metrics"]
    assert "shimmer_db" in res_rob["metrics"]

    # Human-modulated harmonic speech with micro-tremor & dynamic modulation
    rng = np.random.default_rng(1)
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False)
    f0_t = 135.0 + 18.0 * np.sin(2.0 * np.pi * 0.7 * t) + 1.8 * rng.normal(0.0, 1.0, t.size)
    ph = np.cumsum(2.0 * np.pi * f0_t / sr)
    sig_hum = (
        0.5 * (1.0 + 0.25 * np.sin(2.0 * np.pi * 2.2 * t) + 0.08 * rng.normal(0.0, 1.0, t.size))
        * (0.6 * np.sin(ph) + 0.35 * np.sin(2.0 * ph) + 0.2 * np.sin(3.0 * ph) + 0.1 * np.sin(4.0 * ph) + 0.04 * rng.normal(0.0, 1.0, t.size))
    ).astype(np.float32)
    res_hum = detect_synthetic_voice(sig_hum, sr=sr, speech_intervals=[{"start": 0.0, "end": 2.0}])
    assert res_hum["verdict"] == "Authentic Human Voice"
    assert res_hum["is_synthetic"] is False
    assert res_hum["authenticity_score"] >= 65

    # Short silence returns appropriate verdict
    silence = np.zeros(int(sr * 0.8), dtype=np.float32)
    sil_res = detect_synthetic_voice(silence, sr=sr)
    assert sil_res["verdict"] == "Silence Detected"
    assert sil_res["authenticity_score"] == 0


def test_sentence_splitting_abbreviations_vad_gaps_and_sound_gates():
    from soniccaption.algorithms.enhancement import split_sentences_with_words, analyze_segment_prosody
    from soniccaption.services.sound_cnn import _is_stationary_ambient_prediction

    # Abbreviation '4 p.m.' must stay inside one sentence while >=0.45s VAD silence splits unpunctuated turns
    vads = [
        {"start": 0.2, "end": 3.5},
        {"start": 5.5, "end": 10.5},
    ]
    unpunct_words = [
        {"word": "concord", "start": 0.3, "end": 0.9},
        {"word": "returned", "start": 0.95, "end": 1.6},
        {"word": "to", "start": 1.65, "end": 1.9},
        {"word": "tents", "start": 1.95, "end": 3.2},
        {"word": "notwithstanding", "start": 5.6, "end": 6.4},
        {"word": "all", "start": 6.45, "end": 6.9},
        {"word": "difficulties", "start": 6.95, "end": 10.2},
    ]
    split_unpunct = split_sentences_with_words(
        [{"start": 0.2, "end": 10.5, "text": "concord returned to tents notwithstanding all difficulties", "words": unpunct_words}],
        vad_segments=vads,
    )
    assert len(split_unpunct) == 2

    punct_abbrev = split_sentences_with_words(
        [{
            "start": 0.0,
            "end": 4.0,
            "text": "I will update GitHub tomorrow at 4 p.m. with the patch. Awesome.",
            "words": [
                {"word": "I", "start": 0.0, "end": 0.2},
                {"word": "will", "start": 0.2, "end": 0.4},
                {"word": "update", "start": 0.4, "end": 0.8},
                {"word": "GitHub", "start": 0.8, "end": 1.2},
                {"word": "tomorrow", "start": 1.2, "end": 1.6},
                {"word": "at", "start": 1.6, "end": 1.8},
                {"word": "4", "start": 1.8, "end": 2.0},
                {"word": "p.m.", "start": 2.0, "end": 2.3},
                {"word": "with", "start": 2.3, "end": 2.5},
                {"word": "the", "start": 2.5, "end": 2.7},
                {"word": "patch.", "start": 2.7, "end": 3.1},
                {"word": "Awesome.", "start": 3.2, "end": 3.9},
            ],
        }]
    )
    assert len(punct_abbrev) == 2
    assert "4 p.m. with the patch." in punct_abbrev[0]["text"]

    # Octave-safe prosody: steady low-pitch tone stays statement even without '?'
    sr = 16000
    tone = generate_synthetic_signal("vowel_ah", duration=1.5, sr=sr, f0=135.0).samples
    pros = analyze_segment_prosody(tone, [{"start": 0.0, "end": 1.5, "speaker": "Speaker 1", "text": "Concord returned to tents."}], sr=sr)
    assert pros[0]["is_question"] is False

    # Unpunctuated spoken questions must still flag is_question=True with non-Neutral emphasis
    q_pros = analyze_segment_prosody(
        tone,
        [{"start": 0.0, "end": 1.5, "speaker": "Speaker 1", "text": "well can you actually calculate everything"}],
        sr=sr,
    )
    assert q_pros[0]["is_question"] is True
    assert q_pros[0]["emphasis_tag"] != "Neutral"
    tag_q_pros = analyze_segment_prosody(
        tone,
        [{"start": 0.0, "end": 1.5, "speaker": "Speaker 1", "text": "we are deploying tomorrow, right"}],
        sr=sr,
    )
    assert tag_q_pros[0]["is_question"] is True

    # Sound gates: real quiet clapping & real sharp HF glass breaking pass; silent cliff glass & silent laughing fail
    assert _is_stationary_ambient_prediction("clapping", 0.85, 0.0055, 0.011, 21.0, 0.09, 0.010, baseline_rms=0.0, sil_frac=0.65, hf_ratio=0.10) is False
    assert _is_stationary_ambient_prediction("glass_breaking", 0.97, 0.058, 0.060, 43.0, 0.035, 0.010, baseline_rms=0.0, sil_frac=0.79, hf_ratio=0.474) is False
    assert _is_stationary_ambient_prediction("glass_breaking", 0.90, 0.08, 0.15, 40.0, 1.0, 0.048, baseline_rms=0.002, sil_frac=0.62, hf_ratio=0.002) is True
    assert _is_stationary_ambient_prediction("laughing", 0.92, 0.02, 0.04, 30.0, 1.0, 0.01, baseline_rms=0.002, sil_frac=0.70, hf_ratio=0.01) is True
    # Discrete short cough bursts (0.4s-0.7s inside a 2.0s window -> sil_frac ~0.72) must not be dropped,
    # while broad cough spectra misguessed as siren (sfm > 0.08) must be rejected.
    assert _is_stationary_ambient_prediction("coughing", 0.83, 0.03, 0.09, 24.0, 0.25, 0.008, baseline_rms=0.002, sil_frac=0.72, hf_ratio=0.18) is False
    assert _is_stationary_ambient_prediction("siren", 0.70, 0.03, 0.09, 24.0, 0.16, 0.008, baseline_rms=0.002, sil_frac=0.60, hf_ratio=0.12) is True


def test_authenticator_reasons_and_hallucination_filter():
    from soniccaption.algorithms.authenticator import detect_synthetic_voice
    from app.main import _is_nonlexical_asr_hallucination

    sr = 16000
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False)
    f0_t = 140.0 + 16.0 * np.sin(2.0 * np.pi * 0.8 * t) + 1.6 * rng.normal(0.0, 1.0, t.size)
    ph = np.cumsum(2.0 * np.pi * f0_t / sr)
    sig_hum = (
        0.5 * (1.0 + 0.25 * np.sin(2.0 * np.pi * 2.2 * t) + 0.08 * rng.normal(0.0, 1.0, t.size))
        * (0.6 * np.sin(ph) + 0.35 * np.sin(2.0 * ph) + 0.2 * np.sin(3.0 * ph) + 0.08 * rng.normal(0.0, 1.0, t.size))
    ).astype(np.float32)
    res_hum = detect_synthetic_voice(sig_hum, sr=sr, speech_intervals=[{"start": 0.0, "end": 2.0}])
    assert res_hum["verdict"] == "Authentic Human Voice"
    assert res_hum["verdict_score"] >= 65
    assert res_hum["authenticity_score"] + res_hum["ai_probability"] == 100
    assert isinstance(res_hum.get("reasons"), list) and len(res_hum["reasons"]) >= 1
    assert "human" in res_hum["summary"].lower()

    res_synth = detect_synthetic_voice(
        generate_synthetic_signal("vowel_ah", duration=1.5, sr=sr, f0=130.0).samples,
        sr=sr,
        speech_intervals=[{"start": 0.0, "end": 1.5}],
    )
    assert res_synth["is_synthetic"] is True
    assert res_synth["ai_probability"] >= 56
    assert res_synth["verdict_score"] == res_synth["ai_probability"]

    assert _is_nonlexical_asr_hallucination(".") is True
    assert _is_nonlexical_asr_hallucination("Hvað er það?") is True
    assert _is_nonlexical_asr_hallucination("Hvað er þetta?") is True
    assert _is_nonlexical_asr_hallucination("[cough]") is True
    assert _is_nonlexical_asr_hallucination("Cough, cough, cough, cough.") is True
    assert _is_nonlexical_asr_hallucination("Yes, let us review the patch.") is False


def test_meeting_siren_exclusion_and_clapping_merge(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from soniccaption.services.sound_cnn import detect_sound_events
    from soniccaption.audio.io import load_audio
    from app.main import app

    sr = 16000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    siren = (0.25 * np.sin(2.0 * np.pi * np.cumsum(700.0 + 250.0 * np.sin(2.0 * np.pi * 1.5 * t)) / sr)).astype(np.float32)
    # Direct exclude_labels drops siren cleanly while preserving backward compatibility by default
    evs_ex = detect_sound_events(siren, sr, threshold=0.30, silence_rms=0.012, ignore_ambient=True, exclude_labels={"siren"})
    assert all(e["label"] != "siren" for e in evs_ex)

    # Remapping footsteps / desk_banging merges percussive hits into clapping while keeping wood knocks as desk_tapping
    import os
    if os.path.exists("test_audio/esc50_fold5_footsteps.wav") and os.path.exists("test_audio/esc50_fold5_door_wood_knock.wav"):
        foot = load_audio("test_audio/esc50_fold5_footsteps.wav", target_sr=16000, to_mono=True, normalize_peak=False).samples
        ev_foot = detect_sound_events(
            foot, sr, threshold=0.55, silence_rms=0.004, ignore_ambient=True,
            exclude_labels={"siren"}, label_remap={"footsteps": "clapping", "desk_banging": "clapping"}, meeting_percussive_rules=True
        )
        assert any(e["label"] == "clapping" for e in ev_foot)

        knock = load_audio("test_audio/esc50_fold5_door_wood_knock.wav", target_sr=16000, to_mono=True, normalize_peak=False).samples
        ev_knock = detect_sound_events(
            knock, sr, threshold=0.55, silence_rms=0.004, ignore_ambient=True,
            exclude_labels={"siren"}, label_remap={"footsteps": "clapping", "desk_banging": "clapping"}, meeting_percussive_rules=True
        )
        assert any(e["label"] == "desk_tapping" for e in ev_knock)

    # End-to-end /api/v1/watch/chunk must also never emit siren alerts
    import io, soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, siren, sr, format="WAV", subtype="PCM_16")
    monkeypatch.setenv("SONICCAPTION_DB_PATH", str(tmp_path / "siren_excl.db"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    c = TestClient(app)
    res = c.post("/api/v1/watch/chunk", files={"file": ("siren.wav", buf.getvalue(), "audio/wav")}, data={"denoise": "false"}).json()
    assert all(e["label"] != "siren" for e in res["events"])
    assert res["urgent_alert"] is None


def test_coalesces_unpunctuated_mid_sentence_splits():
    from soniccaption.algorithms.enhancement import split_sentences_with_words

    # Consecutive unpunctuated Whisper chunks cut mid-sentence across tiny gaps must coalesce cleanly
    raw_chunks = [
        {
            "start": 8.92,
            "end": 10.42,
            "text": "now this part of the audio I",
            "words": [
                {"word": "now", "start": 8.92, "end": 9.10},
                {"word": "this", "start": 9.10, "end": 9.35},
                {"word": "part", "start": 9.35, "end": 9.60},
                {"word": "of", "start": 9.60, "end": 9.75},
                {"word": "the", "start": 9.75, "end": 9.90},
                {"word": "audio", "start": 9.90, "end": 10.20},
                {"word": "I", "start": 10.20, "end": 10.42},
            ],
        },
        {
            "start": 10.42,
            "end": 12.60,
            "text": "will not use noise reduction let's see how it",
            "words": [
                {"word": "will", "start": 10.42, "end": 10.60},
                {"word": "not", "start": 10.60, "end": 10.80},
                {"word": "use", "start": 10.80, "end": 11.00},
                {"word": "noise", "start": 11.00, "end": 11.20},
                {"word": "reduction", "start": 11.20, "end": 11.60},
                {"word": "let's", "start": 11.75, "end": 12.00},
                {"word": "see", "start": 12.00, "end": 12.20},
                {"word": "how", "start": 12.20, "end": 12.40},
                {"word": "it", "start": 12.40, "end": 12.60},
            ],
        },
        {
            "start": 12.60,
            "end": 14.82,
            "text": "checks everything",
            "words": [
                {"word": "checks", "start": 12.60, "end": 13.40},
                {"word": "everything", "start": 13.40, "end": 14.82},
            ],
        },
    ]
    out = split_sentences_with_words(
        raw_chunks,
        vad_segments=[{"start": 8.8, "end": 11.75}, {"start": 11.83, "end": 12.71}, {"start": 13.27, "end": 14.9}],
    )
    assert len(out) == 1
    assert out[0]["text"] == "now this part of the audio I will not use noise reduction let's see how it checks everything"
