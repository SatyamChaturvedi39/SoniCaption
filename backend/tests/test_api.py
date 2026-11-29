"""End-to-end API integration tests for SonicCaption live endpoints, agent, watch mode, and DB store."""

from fastapi.testclient import TestClient
from app.main import app


def test_health_and_labs():
    c = TestClient(app)
    h = c.get("/api/health")
    assert h.status_code == 200 and h.json()["mode"] == "live"

    sig = c.post("/api/v1/labs/signal")
    assert sig.status_code == 200 and sig.json()["mode"] == "live"
    assert len(sig.json()["stft_matrix"]) > 0
    assert "f0_mean_hz" in sig.json()

    dtw = c.post("/api/v1/labs/dtw")
    assert dtw.status_code == 200 and dtw.json()["mode"] == "live"
    assert len(dtw.json()["cost_matrix_sample"]) > 0

    for preset in ("weather", "coin_toss", "urn_ball"):
        hmm = c.post("/api/v1/labs/hmm/viterbi", json={"preset": preset})
        assert hmm.status_code == 200 and hmm.json()["mode"] == "live"
        assert len(hmm.json()["trellis_nodes"]) > 0


def test_invalid_upload_rejected():
    c = TestClient(app)
    r = c.post("/api/v1/audio/analyze", files={"file": ("bad.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_live_analyze_agent_watch_and_crud(tmp_path, monkeypatch):
    import app.main as main_mod

    monkeypatch.setenv("SONICCAPTION_DB_PATH", str(tmp_path / "api_test.db"))
    monkeypatch.setattr(main_mod, "AUDIO_STORE_DIR", tmp_path / "audio_store_crud")
    (tmp_path / "audio_store_crud").mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    c = TestClient(app)

    with open("sample_test.wav", "rb") as f:
        r = c.post(
            "/api/v1/audio/analyze",
            files={"file": ("sample_test.wav", f, "audio/wav")},
            data={"denoise": "true", "source_type": "upload", "save_log": "true"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "live" and body["session_id"] is not None
    assert "snr_gain_db" in body["metrics"]

    scene_hmm = body["metrics"].get("scene_hmm", {})
    assert len(scene_hmm.get("best_path", [])) > 0
    assert len(scene_hmm["best_path"]) == len(scene_hmm.get("observations", []))

    diag = body["metrics"].get("diagnostics", {})
    assert len(diag.get("stft_matrix", [])) > 0
    assert len(diag.get("lpc_envelope_db", [])) > 0
    assert isinstance(diag.get("lpc_formants_hz"), list)
    assert body.get("similar_sessions") == []

    # Second upload triggers DTW similarity match against first stored session
    with open("sample_test.wav", "rb") as f:
        r2 = c.post(
            "/api/v1/audio/analyze",
            files={"file": ("sample_test_2.wav", f, "audio/wav")},
            data={"denoise": "true", "source_type": "upload", "save_log": "true"},
        )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["session_id"] is not None and body2["session_id"] != body["session_id"]
    assert len(body2.get("similar_sessions", [])) >= 1

    sim_resp = c.get(f"/api/v1/sessions/{body2['session_id']}/similar")
    assert sim_resp.status_code == 200
    sim_payload = sim_resp.json()
    sim_items = sim_payload.get("similar_sessions") if "similar_sessions" in sim_payload else sim_payload.get("matches", [])
    assert len(sim_items) >= 1

    # Sessions CRUD
    sess_list = c.get("/api/v1/sessions").json()["sessions"]
    assert len(sess_list) == 2

    # Watch chunk
    with open("sample_test.wav", "rb") as f:
        w = c.post("/api/v1/watch/chunk", files={"file": ("chunk.wav", f, "audio/wav")}, data={"denoise": "true"})
    assert w.status_code == 200 and "rms_db" in w.json()

    # Agent text+voice reminder extraction turn
    ag = c.post("/api/v1/agent/turn", data={"text": "Remind me to present SonicCaption tomorrow", "history_json": "[]"})
    assert ag.status_code == 200
    ag_json = ag.json()
    assert len(ag_json["new_reminders"]) == 1
    rem_id = ag_json["new_reminders"][0]["id"]

    # Reminder toggle & delete
    patched = c.patch(f"/api/v1/reminders/{rem_id}", json={"status": "completed"})
    assert patched.status_code == 200 and patched.json()["status"] == "completed"
    assert c.delete(f"/api/v1/reminders/{rem_id}").status_code == 200
    assert c.delete(f"/api/v1/sessions/{body['session_id']}").status_code == 200
    assert c.delete(f"/api/v1/sessions/{body2['session_id']}").status_code == 200
    remaining_ids = {s["id"] for s in c.get("/api/v1/sessions").json()["sessions"]}
    assert body["session_id"] not in remaining_ids and body2["session_id"] not in remaining_ids

    # Export check
    export_payload = body if body.get("timeline") else {
        **body,
        "timeline": [{"start": 0.5, "end": 2.0, "category": "speech", "speaker": "Speaker 1", "display_text": "Test caption"}],
    }
    srt = c.post("/api/v1/export/srt", json=export_payload)
    assert srt.status_code == 200 and "-->" in srt.text


def test_stationary_fan_noise_produces_no_false_events_or_alerts(tmp_path, monkeypatch):
    import io
    import numpy as np
    import soundfile as sf

    monkeypatch.setenv("SONICCAPTION_DB_PATH", str(tmp_path / "fan_test.db"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    c = TestClient(app)

    sr = 16000
    rng = np.random.default_rng(11)
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    fan = (0.005 * np.sin(2.0 * np.pi * 50.0 * t) + 0.003 * np.sin(2.0 * np.pi * 100.0 * t) + 0.009 * rng.normal(0.0, 1.0, t.size)).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, fan, sr, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    for denoise_flag in ("false", "true"):
        w = c.post("/api/v1/watch/chunk", files={"file": ("fan.wav", wav_bytes, "audio/wav")}, data={"denoise": denoise_flag})
        assert w.status_code == 200
        wj = w.json()
        assert wj["events"] == []
        assert wj["has_speech"] is False
        assert wj["urgent_alert"] is None

        a = c.post(
            "/api/v1/audio/analyze",
            files={"file": ("fan.wav", wav_bytes, "audio/wav")},
            data={"denoise": denoise_flag, "source_type": "upload", "save_log": "false"},
        )
        assert a.status_code == 200
        aj = a.json()
        assert aj["sound_events"] == []
        assert aj["speech_segments"] == []
        assert set(aj["metrics"]["scene_hmm"]["best_path"]) == {"Ambient"}

    # Room floor calibration suppresses even loud fan noise (-29 dB) when baseline_rms is supplied
    loud_fan = (fan * 4.0).astype(np.float32)
    lbuf = io.BytesIO()
    sf.write(lbuf, loud_fan, sr, format="WAV", subtype="PCM_16")
    cal_w = c.post(
        "/api/v1/watch/chunk",
        files={"file": ("loud_fan.wav", lbuf.getvalue(), "audio/wav")},
        data={"denoise": "false", "baseline_rms": "0.045"},
    )
    assert cal_w.status_code == 200
    assert cal_w.json()["events"] == []
    assert cal_w.json()["noise_rms"] > 0.01


def test_query_dtw_and_copilot_archive_qa(tmp_path, monkeypatch):
    import io
    import app.main as main_mod
    import soundfile as sf
    from soniccaption.audio.io import load_audio

    monkeypatch.setenv("SONICCAPTION_DB_PATH", str(tmp_path / "copilot_test.db"))
    monkeypatch.setattr(main_mod, "AUDIO_STORE_DIR", tmp_path / "audio_store_dtw")
    (tmp_path / "audio_store_dtw").mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    c = TestClient(app)

    # Analyze clip so LAST_AUDIO_CONTEXT + SQLite archive hold a session
    with open("sample_test.wav", "rb") as f:
        r = c.post(
            "/api/v1/audio/analyze",
            files={"file": ("lecture_clip.wav", f, "audio/wav")},
            data={"denoise": "true", "source_type": "upload", "save_log": "true"},
        )
    assert r.status_code == 200
    assert "prosody_hmm" in r.json()["metrics"]

    # Extract 0.7s query excerpt from sample_test.wav and locate it via Subsequence DTW
    aud = load_audio("sample_test.wav", target_sr=16000, normalize_peak=False).samples
    q_buf = io.BytesIO()
    sf.write(q_buf, aud[: int(16000 * 0.7)], 16000, format="WAV", subtype="PCM_16")
    q_resp = c.post(
        "/api/v1/audio/query-dtw",
        files={"file": ("query.wav", q_buf.getvalue(), "audio/wav")},
        data={"denoise": "false"},
    )
    assert q_resp.status_code == 200
    matches = q_resp.json()["matches"]
    assert len(matches) >= 1 and matches[0]["similarity_pct"] > 0

    # Copilot spoken bookmarking + Archive Q&A (no reminders needed)
    bm = c.post(
        "/api/v1/agent/turn",
        data={"text": "Bookmark: Spectral subtraction suppresses stationary noise", "history_json": "[]"},
    )
    assert bm.status_code == 200
    assert len(bm.json()["new_notes"]) == 1

    qa = c.post(
        "/api/v1/agent/turn",
        data={"text": "Summarize my lecture_clip recordings", "history_json": "[]"},
    )
    assert qa.status_code == 200
    assert len(qa.json()["matched_sessions"]) >= 1
    assert "lecture_clip.wav" in qa.json()["reply"] or len(qa.json()["reply"]) > 10

    # AI Voice Authenticator endpoint
    with open("sample_test.wav", "rb") as f:
        auth_resp = c.post(
            "/api/v1/voice/authenticate",
            files={"file": ("sample_test.wav", f, "audio/wav")},
            data={"denoise": "true"},
        )
    assert auth_resp.status_code == 200
    auth_data = auth_resp.json()
    assert "verdict" in auth_data
    assert "authenticity_score" in auth_data
    assert "metrics" in auth_data

    # Diagnostics plot scale check: leading silence must never squash FFT or STFT to -180 dB
    import numpy as np
    from app.main import _build_signal_diagnostics
    from soniccaption.audio.io import generate_synthetic_signal
    vowel = generate_synthetic_signal("vowel_ah", duration=1.0, sr=16000, f0=125.0).samples
    padded = np.concatenate([np.zeros(4000, np.float32), vowel, np.zeros(4000, np.float32)])
    diag = _build_signal_diagnostics(padded, padded, 16000, {"snr_before_db": 20.0, "snr_after_db": 30.0, "snr_gain_db": 10.0})
    assert max(diag["fft_mag_db"]) == 0.0
    assert (max(diag["fft_mag_db"]) - min(diag["fft_mag_db"])) > 15.0
    assert max(diag["lpc_envelope_db"]) == 0.0
    assert min(min(row) for row in diag["stft_matrix"]) >= -75.0

    # Real-time corporate meeting intelligence endpoint
    live_res = c.post(
        "/api/v1/meeting/live-intelligence",
        json={
            "speech_turns": [
                {"start": 0.5, "end": 3.0, "speaker": "Speaker 3", "emphasis_tag": "Emphatic", "is_question": False, "text": "I will update GitHub tomorrow."}
            ],
            "sound_events": [{"start": 3.2, "end": 4.0, "label": "Laughter", "confidence": 0.90}],
        },
    )
    assert live_res.status_code == 200
    lj = live_res.json()
    assert lj["action_items"][0]["owner"] == "Speaker 3"
    assert "Update GitHub" in lj["action_items"][0]["task"]
    assert lj["meeting_scenario"]["scenario_label"] != ""


def test_file_library_crud_audio_persistence_and_scoped_copilot(tmp_path, monkeypatch):
    import app.main as main_mod
    from soniccaption.services import session_store

    monkeypatch.setenv("SONICCAPTION_DB_PATH", str(tmp_path / "library_test.db"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(main_mod, "AUDIO_STORE_DIR", tmp_path / "audio_store")
    (tmp_path / "audio_store").mkdir(parents=True, exist_ok=True)
    c = TestClient(app)

    # Save two distinct files via analyze + save-live
    with open("sample_test.wav", "rb") as f:
        r1 = c.post(
            "/api/v1/audio/analyze",
            files={"file": ("sprint_kickoff.wav", f, "audio/wav")},
            data={"denoise": "true", "source_type": "upload", "save_log": "true"},
        )
    assert r1.status_code == 200
    sid1 = r1.json()["session_id"]

    # Stored WAV playback endpoint and session detail endpoint
    detail = c.get(f"/api/v1/sessions/{sid1}")
    assert detail.status_code == 200
    assert detail.json()["has_audio"] is True
    assert detail.json()["filename"] == "sprint_kickoff.wav"

    aud = c.get(f"/api/v1/sessions/{sid1}/audio")
    assert aud.status_code == 200 and aud.headers["content-type"] == "audio/wav" and aud.content[:4] == b"RIFF"

    # Rename endpoint
    ren = c.patch(f"/api/v1/sessions/{sid1}", json={"filename": "sprint_kickoff_renamed.wav"})
    assert ren.status_code == 200 and ren.json()["filename"] == "sprint_kickoff_renamed.wav"

    # Save live meeting session with explicit speaker action items & cues
    live_save = c.post(
        "/api/v1/sessions/save-live",
        json={
            "filename": "Engineering Sync.live",
            "speech_turns": [
                {"start": 0.5, "end": 3.0, "speaker": "Speaker 1", "emphasis_tag": "Assertive", "is_question": True, "text": "Is the release ready?"},
                {"start": 3.5, "end": 7.0, "speaker": "Speaker 3", "emphasis_tag": "Urgent", "is_question": False, "text": "I will deploy GitHub tonight at 9 PM."},
            ],
            "sound_events": [{"start": 7.5, "end": 8.2, "label": "Door knock", "confidence": 0.91, "workplace_cue": "Door cue"}],
        },
    )
    assert live_save.status_code == 200
    sid_live = live_save.json()["session_id"]
    assert live_save.json()["action_items"][0]["owner"] == "Speaker 3"

    # Scoped Copilot text turn MUST focus sid_live and NOT pollute /api/v1/sessions with voice_agent rows
    count_before = len(c.get("/api/v1/sessions").json()["sessions"])
    ag = c.post(
        "/api/v1/agent/turn",
        data={"text": "Who owns action items and what sounds happened?", "session_id": str(sid_live), "history_json": "[]"},
    )
    assert ag.status_code == 200
    aj = ag.json()
    assert aj["focused_filename"] == "Engineering Sync.live"
    assert "Speaker 3" in aj["reply"]
    assert "Door knock" in aj["reply"]
    assert len(c.get("/api/v1/sessions").json()["sessions"]) == count_before
    assert not any(s["source_type"] == "voice_agent" for s in session_store.list_sessions(limit=20))

    # Scoped DTW query targets explicitly selected sid1
    with open("sample_test.wav", "rb") as f:
        q_resp = c.post(
            "/api/v1/audio/query-dtw",
            files={"file": ("query.wav", f, "audio/wav")},
            data={"denoise": "false", "session_id": str(sid1)},
        )
    assert q_resp.status_code == 200
    assert q_resp.json()["target_filename"] == "sprint_kickoff_renamed.wav"

    # Delete removes both DB row and stored WAV file
    assert c.delete(f"/api/v1/sessions/{sid1}").status_code == 200
    assert c.get(f"/api/v1/sessions/{sid1}/audio").status_code == 404
    assert c.delete(f"/api/v1/sessions/{sid_live}").status_code == 200
