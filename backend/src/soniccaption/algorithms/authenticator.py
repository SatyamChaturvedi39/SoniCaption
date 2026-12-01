"""
AI Synthetic Voice & Deepfake Authenticator Module.

Forensic acoustic analysis to detect synthetic, text-to-speech (TTS),
and neural vocoder generated speech (e.g., ElevenLabs, HiFi-GAN, VITS, StyleTTS)
versus natural human vocal tract acoustics.

Key Biometric Cues (computed strictly on VAD-active human speech segments):
1. Sub-sample Parabolic Micro-Pitch Jitter (Relative Average Perturbation of F0)
2. Non-Overlapping Sub-Frame Amplitude Shimmer (Cycle Energy Perturbation)
3. Active-Frame LPC Inverse-Filter Glottal Residual Kurtosis & Flatness
4. High-Frequency Spectral Cutoff & Harmonics Roll-off
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal as sp_signal

from soniccaption.algorithms.lpc import analyze_frame_lpc
from soniccaption.audio.preprocessing import frame_signal
from soniccaption.audio.vad import detect_speech


def _parabolic_f0(frame: np.ndarray, sr: int, fmin: float = 75.0, fmax: float = 380.0) -> Tuple[float, float]:
    """Sub-sample F0 (Hz) and peak normalized autocorrelation via parabolic interpolation."""
    centered = frame - np.mean(frame)
    energy = float(np.dot(centered, centered))
    lag_min = max(3, int(sr / fmax))
    lag_max = min(len(centered) - 3, int(sr / fmin))
    if energy <= 1e-8 or lag_max <= lag_min + 2:
        return 0.0, 0.0

    corr = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
    best_lag = -1
    best_norm = 0.0
    norms = np.zeros(lag_max + 2, dtype=np.float32)

    for lag in range(lag_min - 1, lag_max + 2):
        if lag < 1 or lag >= len(corr):
            continue
        denom = float(np.sqrt(np.sum(centered[:-lag] ** 2) * np.sum(centered[lag:] ** 2))) + 1e-12
        norms[lag] = float(corr[lag]) / denom
        if lag_min <= lag <= lag_max and norms[lag] > best_norm:
            best_norm = float(norms[lag])
            best_lag = lag

    if best_norm < 0.40 or best_lag <= lag_min:
        return 0.0, best_norm

    y_l, y_c, y_r = float(norms[best_lag - 1]), float(norms[best_lag]), float(norms[best_lag + 1])
    denom = 2.0 * (y_l - 2.0 * y_c + y_r)
    delta = (y_l - y_r) / denom if abs(denom) > 1e-9 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    refined_lag = float(best_lag) + delta
    return float(sr) / max(refined_lag, 1.0), best_norm


def _extract_voiced_metrics(speech_segments: List[np.ndarray], sr: int) -> Tuple[float, float, float, float, str, str]:
    """
    Analyze contiguous voiced runs across VAD speech segments.
    Returns (jitter_pct, shimmer_db, mean_f0_hz, pitch_std_hz, jitter_status, shimmer_status).
    """
    frame_len = int(sr * 0.025)  # 25 ms
    hop_len = int(sr * 0.008)    # 8 ms
    shimmer_hop = int(sr * 0.010)  # 10 ms non-overlapping chunks for unsmoothed amplitude delta

    all_f0: List[float] = []
    jitter_rel_diffs: List[float] = []
    shimmer_diffs_db: List[float] = []

    for seg in speech_segments:
        if len(seg) < frame_len * 2:
            continue

        # 1. Track sub-sample F0 within contiguous voiced runs
        frames, _ = frame_signal(seg, frame_len, hop_len, window_type="hanning")
        rms_f = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        rms_thresh = max(0.003, 0.18 * float(np.max(rms_f)))

        prev_f0 = 0.0
        for fr, r_val in zip(frames, rms_f):
            if r_val < rms_thresh:
                prev_f0 = 0.0
                continue
            f0, strength = _parabolic_f0(fr, sr)
            if f0 > 65.0 and strength >= 0.42:
                all_f0.append(f0)
                if prev_f0 > 65.0 and abs(f0 - prev_f0) / prev_f0 < 0.15:  # exclude octave jumps
                    jitter_rel_diffs.append(abs(f0 - prev_f0) / prev_f0)
                prev_f0 = f0
            else:
                prev_f0 = 0.0

        # 2. Non-overlapping 10 ms sub-frame amplitude shimmer (preserves real glottal variability)
        n_sub = len(seg) // shimmer_hop
        if n_sub >= 4:
            sub = seg[: n_sub * shimmer_hop].reshape(n_sub, shimmer_hop)
            sub_rms = np.sqrt(np.mean(sub ** 2, axis=1) + 1e-12)
            sub_thresh = max(0.004, 0.22 * float(np.max(sub_rms)))
            for i in range(1, n_sub):
                if sub_rms[i] >= sub_thresh and sub_rms[i - 1] >= sub_thresh:
                    db_diff = abs(20.0 * np.log10((sub_rms[i] + 1e-9) / (sub_rms[i - 1] + 1e-9)))
                    shimmer_diffs_db.append(float(db_diff))

    mean_f0 = round(float(np.mean(all_f0)), 1) if all_f0 else 0.0
    pitch_std = round(float(np.std(all_f0)), 1) if all_f0 else 0.0

    if len(jitter_rel_diffs) < 5:
        jitter_pct = 0.0
        jitter_status = "Insufficient Voiced Speech"
    else:
        jitter_pct = round(float(np.median(jitter_rel_diffs)) * 100.0, 2)
        if jitter_pct >= 0.25 and jitter_pct <= 4.0:
            jitter_status = "Natural Human Micro-Tremor"
        elif jitter_pct < 0.25:
            jitter_status = "Oversmoothed (Synthetic Pitch Track)"
        else:
            jitter_status = "High Pitch Perturbation"

    if len(shimmer_diffs_db) < 6:
        shimmer_db = 0.0
        shimmer_status = "Insufficient Voiced Speech"
    else:
        shimmer_db = round(float(np.median(shimmer_diffs_db)), 2)
        if 0.35 <= shimmer_db <= 4.5:
            shimmer_status = "Natural Amplitude Dynamics"
        elif shimmer_db < 0.35:
            shimmer_status = "Unnaturally Uniform (Synthetic Envelope)"
        else:
            shimmer_status = "High Dynamic Modulation"

    return jitter_pct, shimmer_db, mean_f0, pitch_std, jitter_status, shimmer_status


def _extract_active_lpc_and_spectral(speech_segments: List[np.ndarray], sr: int) -> Tuple[float, float, float, str, str]:
    """Compute LPC glottal residual kurtosis/flatness and HF spectral cutoff on loudest speech frames."""
    speech_cat = np.concatenate(speech_segments) if speech_segments else np.array([], dtype=np.float32)
    if len(speech_cat) < 400:
        return 0.0, 0.0, 0.0, "Too Short", "Too Short"

    frames, _ = frame_signal(speech_cat, frame_length=400, hop_length=160, window_type="hanning")
    rms_f = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    top_idx = np.argsort(rms_f)[-min(12, len(frames)) :]

    kurt_list: List[float] = []
    flat_list: List[float] = []
    hf_ratios: List[float] = []

    freqs = np.fft.rfftfreq(512, 1.0 / sr)
    low_mask = (freqs >= 300.0) & (freqs < 3500.0)
    high_mask = freqs >= 7000.0

    for idx in top_idx:
        fr = frames[idx]
        if rms_f[idx] < 1e-4:
            continue

        # 16th-order LPC inverse filter residual
        lpc = analyze_frame_lpc(fr, sr=sr, order=16, n_fft=512)
        if len(lpc.lpc_coefficients) >= 16:
            res = sp_signal.lfilter(lpc.lpc_coefficients, [1.0], fr)
            std_r = float(np.std(res))
            if std_r > 1e-7:
                norm_r = (res - float(np.mean(res))) / std_r
                kurt_list.append(float(np.mean(norm_r ** 4)) - 3.0)
            res_pow = np.abs(np.fft.rfft(res, n=512)) ** 2 + 1e-12
            geo = float(np.exp(np.mean(np.log(res_pow))))
            arith = float(np.mean(res_pow))
            flat_list.append(geo / max(arith, 1e-12))

        # High-band spectral cutoff ratio
        spec_pow = np.abs(np.fft.rfft(fr, n=512)) ** 2
        low_e = float(np.sum(spec_pow[low_mask]))
        high_e = float(np.sum(spec_pow[high_mask]))
        if low_e > 1e-9:
            hf_ratios.append(high_e / low_e)

    kurtosis = round(float(np.median(kurt_list)), 2) if kurt_list else 0.0
    flatness = round(float(np.median(flat_list)), 3) if flat_list else 0.0
    hf_ratio = round(float(np.median(hf_ratios)), 4) if hf_ratios else 0.0

    if not kurt_list:
        lpc_status = "Insufficient Voiced Frames"
    elif kurtosis >= 12.0:
        lpc_status = "Hyper-Peaked Synthetic Impulse"
    elif kurtosis >= 8.8:
        lpc_status = "Sharp Vocoder Glottal Peak"
    elif kurtosis >= 1.5:
        lpc_status = "Natural Glottal Excitation"
    elif kurtosis < 0.7:
        lpc_status = "Diffuse / Synthetic Residual"
    else:
        lpc_status = "Moderate Glottal Structure"

    if not hf_ratios:
        hf_status = "Insufficient Spectrum"
    elif hf_ratio <= 0.0008:
        hf_status = "Steep HF Cutoff (Bandlimited Vocoder)"
    else:
        hf_status = "Natural Harmonic Roll-off"

    return flatness, kurtosis, hf_ratio, lpc_status, hf_status


def _extract_vocoder_flatness_and_floor(x_norm: np.ndarray, speech_segments: List[np.ndarray], sr: int) -> Tuple[float, float, float, float, float, str]:
    """
    Measure neural-vocoder upper-band harmonic gridding (5.5-7.8 kHz & 6.0-7.9 kHz spectral flatness),
    active log-spectral flux, and inter-word pause floor (quietest 5% frame RMS + silence fraction).
    """
    frames_all, _ = frame_signal(x_norm, frame_length=400, hop_length=160, window_type="hanning")
    if len(frames_all) == 0:
        return 0.3, 0.35, 1.85, 0.005, 0.0, "Unknown"
    rms_all = np.sqrt(np.mean(frames_all ** 2, axis=1) + 1e-12)
    q05_rms = round(float(np.percentile(rms_all, 5)), 6)
    silent_frac = round(float(np.mean(np.abs(x_norm) < 2e-4)), 3)

    speech_cat = np.concatenate(speech_segments) if speech_segments else x_norm
    sp_frames, _ = frame_signal(speech_cat, frame_length=400, hop_length=160, window_type="hanning")
    if len(sp_frames) == 0:
        return 0.3, 0.35, 1.85, q05_rms, silent_frac, "Insufficient Speech"

    sp_rms = np.sqrt(np.mean(sp_frames ** 2, axis=1) + 1e-12)
    act_frames = sp_frames[sp_rms >= max(0.01, 0.15 * float(np.max(sp_rms)))]
    if len(act_frames) == 0:
        act_frames = sp_frames

    win = np.hanning(400).astype(np.float32)
    spec_pow = np.abs(np.fft.rfft(act_frames * win[None, :], n=512, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(512, 1.0 / sr)
    hi_mask = (freqs >= 5500.0) & (freqs <= min(7800.0, sr * 0.49))
    hi_top_mask = (freqs >= 6000.0) & (freqs <= min(7900.0, sr * 0.495))

    def _band_sfm(mask: np.ndarray, default_val: float) -> float:
        band = spec_pow[:, mask]
        if band.size == 0:
            return default_val
        geo = np.exp(np.mean(np.log(band), axis=1))
        arith = np.mean(band, axis=1)
        return round(float(np.median(geo / np.maximum(arith, 1e-12))), 3)

    hi_sfm = _band_sfm(hi_mask, 0.25)
    hi_top_sfm = _band_sfm(hi_top_mask, hi_sfm)

    log_spec = np.log(spec_pow)
    spec_flux = round(float(np.median(np.sqrt(np.mean(np.diff(log_spec, axis=0) ** 2, axis=1)))), 3) if len(log_spec) > 2 else 1.85

    if hi_top_sfm <= 0.21 or hi_sfm <= 0.14:
        vocoder_status = "Neural Vocoder Smoothing (Reduced Upper Air)"
    elif hi_top_sfm < 0.30:
        vocoder_status = "Narrow / Vocoded High-Band Texture"
    else:
        vocoder_status = "Natural Breath & Consonant Airflow"
    return hi_sfm, hi_top_sfm, spec_flux, q05_rms, silent_frac, vocoder_status


def detect_synthetic_voice(
    samples: np.ndarray,
    sr: int = 16000,
    speech_intervals: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Perform forensic acoustic authentication on spoken human speech segments
    to evaluate natural human vocal tract dynamics vs synthetic/TTS artifacts.
    """
    x = np.asarray(samples, dtype=np.float32)
    if x.size < sr * 0.4:
        return {
            "verdict": "Audio Sample Too Short",
            "authenticity_score": 0,
            "is_synthetic": False,
            "confidence": 0.0,
            "risk_level": "unknown",
            "summary": "Record or upload at least 1.0 second of spoken speech for forensic analysis.",
            "metrics": {},
        }

    peak = float(np.max(np.abs(x)))
    if peak <= 1e-4:
        return {
            "verdict": "Silence Detected",
            "authenticity_score": 0,
            "is_synthetic": False,
            "confidence": 0.0,
            "risk_level": "unknown",
            "summary": "No acoustic signal energy present.",
            "metrics": {},
        }

    x_norm = x / peak
    vad_segs = speech_intervals if speech_intervals is not None else detect_speech(x_norm, sr, min_segment_rms=0.002)

    speech_chunks: List[np.ndarray] = []
    for seg in vad_segs:
        i0 = max(0, int(float(seg["start"]) * sr))
        i1 = min(len(x_norm), int(float(seg["end"]) * sr))
        if i1 - i0 >= int(0.18 * sr):
            speech_chunks.append(x_norm[i0:i1])

    total_speech_s = sum(len(c) for c in speech_chunks) / float(sr)
    if total_speech_s < 0.30:
        return {
            "verdict": "No Human Speech Detected",
            "authenticity_score": 0,
            "is_synthetic": False,
            "confidence": 0.0,
            "risk_level": "unknown",
            "summary": "No spoken speech detected above ambient noise floor. Speak clearly into the microphone or upload voice audio.",
            "metrics": {},
        }

    jitter_pct, shimmer_db, mean_f0, pitch_std, jitter_status, shimmer_status = _extract_voiced_metrics(speech_chunks, sr)
    flatness, kurtosis, hf_ratio, lpc_status, hf_status = _extract_active_lpc_and_spectral(speech_chunks, sr)
    hi_sfm, hi_top_sfm, spec_flux, q05_rms, silent_frac, vocoder_status = _extract_vocoder_flatness_and_floor(x_norm, speech_chunks, sr)

    if jitter_pct == 0.0 and shimmer_db == 0.0:
        return {
            "verdict": "Insufficient Voiced Phonemes",
            "authenticity_score": 50,
            "ai_probability": 50,
            "verdict_score": 50,
            "is_synthetic": False,
            "confidence": 0.2,
            "risk_level": "unknown",
            "summary": "Captured speech was too brief or unvoiced to reliably measure glottal cycle perturbations.",
            "reasons": ["Speak a full 2-5 second sentence so pitch tremor, airflow, and loudness cues can be measured."],
            "metrics": {
                "jitter_percent": jitter_pct,
                "jitter_status": jitter_status,
                "shimmer_db": shimmer_db,
                "shimmer_status": shimmer_status,
                "lpc_residual_kurtosis": kurtosis,
                "lpc_residual_flatness": flatness,
                "lpc_status": lpc_status,
                "hf_ratio": hf_ratio,
                "hf_status": vocoder_status,
                "hi_band_flatness": hi_sfm,
                "hi_top_flatness": hi_top_sfm,
                "spectral_flux": spec_flux,
                "pause_floor_rms": q05_rms,
                "mean_f0_hz": mean_f0,
            },
        }

    # Continuous log-odds forensic fusion (temperature-scaled so distinct speakers spread smoothly
    # across realistic human confidence ~84-97% and AI voices spread ~70-98% AI probability).
    human_reasons: List[str] = []
    ai_reasons: List[str] = []
    z = 0.0

    # 1. Pitch micro-jitter
    if 0.25 <= jitter_pct <= 4.0:
        z += 0.40
        human_reasons.append(
            f"Natural vocal-cord micro-tremor ({jitter_pct}% jitter): subtle cycle-to-cycle pitch variations typical of live human vocal folds."
        )
    elif jitter_pct < 0.25:
        z -= 3.6 * ((0.25 - jitter_pct) / 0.25)
        if jitter_pct < 0.14:
            ai_reasons.append(
                f"Unnaturally locked pitch periods ({jitter_pct}% jitter): lacks the tiny involuntary tremor of real vocal folds."
            )
        else:
            ai_reasons.append(
                f"Over-smoothed pitch contours ({jitter_pct}% jitter): lower micro-variation than natural human speech."
            )
    elif jitter_pct > 5.0:
        z -= 0.25

    if jitter_pct < 0.08 and pitch_std < 4.0 and mean_f0 > 0:
        z -= 1.20
        ai_reasons.append(
            f"Monotone pitch stability (F0 spread {pitch_std} Hz around {mean_f0} Hz) consistent with synthetic voice generation."
        )

    # 2. Amplitude shimmer
    if 0.35 <= shimmer_db <= 4.5:
        z += 0.35
        human_reasons.append(
            f"Organic breath pressure dynamics ({shimmer_db} dB shimmer): natural frame-to-frame loudness shifts across spoken syllables."
        )
    elif shimmer_db < 0.35:
        z -= 2.4 * ((0.35 - shimmer_db) / 0.35)
        ai_reasons.append(
            f"Robotically even syllable loudness ({shimmer_db} dB shimmer): lacks natural muscular breath fluctuation."
        )

    # 3. LPC glottal excitation shape (catches both flat buzz & ultra-peaked parametric/concatenative pulses)
    if kurtosis < 1.2:
        z -= 1.4 * (1.2 - kurtosis)
        ai_reasons.append(
            f"Flat noise-like vocal-tract excitation (LPC kurtosis {kurtosis}): atypical of natural voiced human speech."
        )
    elif kurtosis <= 8.6:
        z += 0.45 * (1.0 - max(0.0, kurtosis - 5.5) / 6.5)
        human_reasons.append(
            f"Organic glottal pulse shape (LPC kurtosis {kurtosis}): matches natural human vocal-tract resonance."
        )
    else:
        z -= float(np.clip((kurtosis - 8.6) / 4.2, 0.08, 3.2)) * 1.15
        if kurtosis >= 12.0:
            ai_reasons.append(
                f"Sharp synthetic excitation spikes (LPC kurtosis {kurtosis}): resembles parametric/concatenative TTS impulse trains."
            )
        else:
            ai_reasons.append(
                f"Spiky vocoder excitation profile (LPC kurtosis {kurtosis}): sharper glottal peaks than natural room speech."
            )

    # 4. Upper-band aspiration randomness (6.0-7.9 kHz & 5.5-7.8 kHz separates neural TTS from natural airflow)
    z += float(np.clip((hi_top_sfm - 0.305) / 0.055, -3.0, 2.2)) * 0.95
    z += float(np.clip((hi_sfm - 0.205) / 0.075, -2.0, 2.0)) * 0.45
    if hi_top_sfm >= 0.32 and hi_sfm >= 0.22:
        human_reasons.append(
            f"Natural high-frequency breath & air texture ({hi_sfm:.3f} flatness / {hi_top_sfm:.3f} upper air): organic fricative and consonant breath noise without AI vocoder smoothing."
        )
    elif hi_top_sfm <= 0.21 or hi_sfm <= 0.14:
        ai_reasons.append(
            f"Neural vocoder high-frequency gridding ({hi_sfm:.3f} flatness / {hi_top_sfm:.3f} upper air): lacks natural broadband human breath randomness."
        )
    elif hi_top_sfm < 0.30:
        ai_reasons.append(
            f"Damped upper-band air texture ({hi_top_sfm:.3f} above 6 kHz): smoothed high frequencies commonly seen in neural TTS voices."
        )

    # 5. Active spectral flux continuity (neural vocoder frame synthesis transitions)
    z += float(np.clip((1.955 - spec_flux) / 0.055, -2.8, 2.0)) * 0.70
    if spec_flux >= 1.97:
        ai_reasons.append(
            f"Elevated frame-to-frame spectral jumps (flux {spec_flux:.3f}): choppy neural-vocoder frame stitching transitions."
        )
    elif 1.50 <= spec_flux <= 1.93:
        human_reasons.append(
            f"Smooth articulatory transitions (spectral flux {spec_flux:.3f}): continuous natural movement between vowels and consonants."
        )

    # 6. Digital silence pauses only penalize when accompanied by synthetic upper-band/flux/excitation cues
    has_synthetic_speech_cues = (hi_top_sfm < 0.31) or (spec_flux >= 1.95) or (kurtosis >= 8.7) or (jitter_pct < 0.25)
    if q05_rms < 0.00020 and silent_frac >= 0.05 and has_synthetic_speech_cues:
        z -= 0.85
        ai_reasons.append(
            f"Sterile zero-amplitude pauses ({q05_rms:.5f} RMS floor): unnaturally silent digital gaps between generated phrases."
        )
    elif q05_rms >= 0.00050:
        z += 0.45 * min(1.0, math.log10(q05_rms / 0.00050 + 1.0))
        human_reasons.append(
            f"Natural room ambiance between words ({q05_rms:.4f} RMS floor): live microphone room tone rather than sterile TTS silence."
        )

    # Temperature T=1.75 gives realistic spread (~85-97% Human vs ~70-98% AI) without flat ceiling clamping
    human_prob = int(np.clip(round(100.0 / (1.0 + math.exp(-z / 1.75))), 2, 98))
    ai_prob = 100 - human_prob
    auth_score = human_prob

    if auth_score >= 65:
        verdict = "Authentic Human Voice"
        is_synthetic = False
        risk_level = "low"
        verdict_score = human_prob
        reasons = human_reasons[:4] or [
            f"Organic pitch tremor ({jitter_pct}%), natural amplitude variation ({shimmer_db} dB), and broadband airflow ({hi_sfm:.3f}) match a live human speaker."
        ]
        summary = (
            "Sounds like an authentic human speaker: the voice shows natural vocal-cord micro-variations, "
            "organic breathing/consonant airflow in higher frequencies, and natural syllable loudness shifts."
        )
    elif auth_score <= 44:
        verdict = "Likely AI-Generated / Synthetic"
        is_synthetic = True
        risk_level = "high"
        verdict_score = ai_prob
        reasons = ai_reasons[:4] or [
            f"Synthetic spectral signatures detected (upper air {hi_top_sfm:.3f}, flux {spec_flux:.3f}, jitter {jitter_pct}%)."
        ]
        summary = (
            "Flagged as likely AI / text-to-speech audio: active speech contains neural-vocoder spectral smoothing, "
            "atypical excitation spikes, or sterile synthetic transitions not found in natural live human microphones."
        )
    else:
        verdict = "Borderline / Mixed Biomarkers"
        is_synthetic = False
        risk_level = "medium"
        verdict_score = max(human_prob, ai_prob)
        reasons = (human_reasons[:2] + ai_reasons[:2]) or [
            f"Mixed vocal indicators (jitter {jitter_pct}%, upper-band flatness {hi_sfm:.3f}, spectral flux {spec_flux:.3f})."
        ]
        summary = (
            f"Mixed cues ({human_prob}% human likeness / {ai_prob}% AI likelihood): some natural vocal variation is present alongside "
            "noise-suppression or compression artifacts."
        )

    return {
        "verdict": verdict,
        "authenticity_score": auth_score,
        "ai_probability": ai_prob,
        "verdict_score": verdict_score,
        "is_synthetic": is_synthetic,
        "confidence": round(verdict_score / 100.0, 2),
        "risk_level": risk_level,
        "summary": summary,
        "reasons": reasons,
        "metrics": {
            "jitter_percent": jitter_pct,
            "jitter_status": jitter_status,
            "shimmer_db": shimmer_db,
            "shimmer_status": shimmer_status,
            "lpc_residual_kurtosis": kurtosis,
            "lpc_residual_flatness": flatness,
            "lpc_status": lpc_status,
            "hf_ratio": hf_ratio,
            "hf_status": vocoder_status,
            "hi_band_flatness": hi_sfm,
            "hi_top_flatness": hi_top_sfm,
            "spectral_flux": spec_flux,
            "pause_floor_rms": q05_rms,
            "mean_f0_hz": mean_f0,
        },
    }
