"""Unit tests for SQLite session store and acoustic-aware reminder agent."""

from soniccaption.services import agent_service, session_store


def test_session_store_crud_and_search(tmp_path):
    db = tmp_path / "test_sc.db"
    sid = session_store.save_session(
        filename="call_note.wav",
        source_type="mic_recording",
        duration=4.5,
        speech_source="groq-whisper",
        vad_speech_ratio=0.72,
        snr_before_db=8.5,
        snr_after_db=15.2,
        denoised=True,
        summary="Team check-in with applause.",
        timeline=[{"id": "t1", "start": 0.2, "end": 2.1, "category": "speech", "display_text": "Call Dr. Rao tomorrow"}],
        metrics={"test": True},
        db_path=db,
    )
    assert sid > 0
    sessions = session_store.list_sessions(search="applause", db_path=db)
    assert len(sessions) == 1
    assert sessions[0]["denoised"] is True
    assert sessions[0]["snr_after_db"] == 15.2

    rem = session_store.add_reminder(title="Call Dr. Rao", due_time="Tomorrow", priority="high", session_id=sid, db_path=db)
    assert rem["status"] == "pending"
    done = session_store.update_reminder_status(rem["id"], "completed", db_path=db)
    assert done["status"] == "completed"
    assert len(session_store.list_reminders(db_path=db)) == 1

    alert = session_store.log_alert(event_label="siren", confidence=0.91, severity="high", snippet_text="Urgent siren", db_path=db)
    assert alert["event_label"] == "siren"
    assert len(session_store.list_alerts(db_path=db)) == 1

    assert session_store.delete_reminder(rem["id"], db_path=db) is True
    assert session_store.delete_session(sid, db_path=db) is True


def test_agent_offline_insight_and_voice_turn(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    segs = [{"start": 0.1, "end": 3.0, "speaker": "Speaker 1", "text": "Remind me to submit the report tomorrow at 10 am."}]
    evs = [{"start": 3.2, "end": 4.8, "label": "Door knock", "confidence": 0.85}]

    insights = agent_service.extract_session_insights(segs, evs, pitch_stats={"mean_f0_hz": 142.0})
    assert insights["provider"] == "rule-based-local"
    assert any("submit the report" in r["title"].lower() for r in insights["reminders"])
    assert any(r["trigger_source"] == "acoustic_alert" for r in insights["reminders"])

    turn = agent_service.run_voice_agent_turn(
        "Remind me to email Huda today",
        sound_events=[{"start": 0.5, "end": 2.0, "label": "Door knock", "confidence": 0.78}],
        pitch_stats={"mean_f0_hz": 135.0},
    )
    assert "door knock" in turn["reply"].lower()
    assert any("email huda" in r["title"].lower() for r in turn["new_reminders"])


def test_corporate_meeting_actions_and_scenario(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    turns = [
        {"start": 0.5, "end": 3.0, "speaker": "Speaker 1", "emphasis_tag": "Assertive", "is_question": True, "text": "Is the staging branch ready for release?"},
        {"start": 3.5, "end": 7.2, "speaker": "Speaker 3", "emphasis_tag": "Emphatic", "is_question": False, "text": "I will update GitHub tomorrow at 3 PM."},
        {"start": 8.0, "end": 11.0, "speaker": "Speaker 2", "emphasis_tag": "Urgent", "is_question": False, "text": "Speaker 1 will fix the API blocker today by 5:00 PM."},
    ]
    evs = [
        {"start": 7.4, "end": 8.0, "label": "Laughter", "confidence": 0.88},
        {"start": 11.2, "end": 12.0, "label": "Door knock", "confidence": 0.90},
    ]
    res = agent_service.extract_session_insights(turns, evs, pitch_stats={"mean_f0_hz": 152.0})
    actions = res["action_items"]
    assert len(actions) == 2
    assert actions[0]["owner"] == "Speaker 3"
    assert "Update GitHub" in actions[0]["task"]
    assert "Tomorrow" in actions[0]["deadline"]
    assert actions[1]["owner"] == "Speaker 1"
    assert "5:00 PM" in actions[1]["deadline"]

    scen = res["meeting_scenario"]
    assert "Engineering" in scen["scenario_label"] or "Sprint" in scen["scenario_label"]
    assert scen["speaker_count"] == 3
    assert scen["question_count"] == 1
    assert scen["action_count"] == 2
    assert "Lighthearted" in scen["meeting_mood"] or any("laughter" in c.lower() for c in scen["active_cues"])
    assert "clapping" not in agent_service.URGENT_SOUNDS
    casual = agent_service.extract_corporate_action_items([{"start": 0.0, "end": 2.5, "speaker": "Speaker 1", "text": "It's been a day, and I'll be able to get it."}])
    assert casual == []


def test_scenario_avoids_substring_false_positives(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    turns = [
        {
            "start": 0.0,
            "end": 5.0,
            "speaker": "Speaker 1",
            "emphasis_tag": "Neutral",
            "is_question": False,
            "text": "The steamer plied up and down the lock and incidentally carried cargo probably on schedule.",
        }
    ]
    res = agent_service.extract_session_insights(turns, [], pitch_stats={"mean_f0_hz": 95.0})
    label = res["meeting_scenario"]["scenario_label"]
    assert "Incident" not in label
    assert "Engineering" not in label
    assert "Briefing" in label or "Narrative" in label


def test_store_rename_exclusion_and_focused_session_copilot(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    db = str(tmp_path / "focused_test.db")

    sid1 = session_store.save_session(
        filename="budget_review.wav",
        source_type="upload",
        duration=12.0,
        speech_source="groq-whisper",
        vad_speech_ratio=0.8,
        snr_before_db=20.0,
        snr_after_db=28.0,
        denoised=True,
        summary="Quarterly budget check.",
        timeline=[{"start": 0.5, "end": 4.0, "category": "speech", "speaker": "Speaker 1", "display_text": "Speaker 1 will finalize the budget by Friday.", "emphasis_tag": "Assertive"}],
        metrics={
            "meeting_scenario": {"scenario_label": "Financial Planning", "meeting_mood": "Focused", "speaker_count": 1, "question_count": 0, "action_count": 1, "active_cues": []},
            "action_items": [{"owner": "Speaker 1", "task": "Finalize the budget", "deadline": "By Friday", "priority": "medium"}],
            "voice_authenticity": {"verdict": "Authentic Human Voice", "authenticity_score": 96},
        },
        db_path=db,
    )
    sid_va = session_store.save_session(
        filename="agent_turn.wav",
        source_type="voice_agent",
        duration=2.0,
        speech_source="whisper",
        vad_speech_ratio=0.5,
        snr_before_db=10.0,
        snr_after_db=15.0,
        denoised=True,
        summary="Chat turn",
        timeline=[],
        metrics={},
        db_path=db,
    )

    assert len(session_store.list_sessions(exclude_source_types=("voice_agent",), db_path=db)) == 1
    assert session_store.get_session(sid_va, db_path=db)["source_type"] == "voice_agent"

    ren = session_store.rename_session(sid1, "q4_budget_final.wav", db_path=db)
    assert ren is not None and ren["filename"] == "q4_budget_final.wav"

    focused = session_store.get_session(sid1, db_path=db)
    turn = agent_service.run_voice_agent_turn(
        "What are the action items and authenticity score?",
        sound_events=[],
        pitch_stats={},
        focused_session=focused,
        recent_sessions=[focused],
    )
    assert turn["focused_filename"] == "q4_budget_final.wav"
    assert "Finalize the budget" in turn["reply"]
    assert "Authentic Human Voice" in turn["reply"]


def test_single_question_scenario_and_reply_drafting(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    db = str(tmp_path / "reply_test.db")
    turns = [{"start": 0.6, "end": 3.0, "speaker": "Speaker 1", "emphasis_tag": "Assertive", "is_question": True, "text": "well can you actually calculate everything"}]
    insights = agent_service.extract_session_insights(turns, [], pitch_stats={"mean_f0_hz": 152.4})
    assert "Engineering" not in insights["meeting_scenario"]["scenario_label"]
    assert "Question" in insights["meeting_scenario"]["scenario_label"]

    sid = session_store.save_session(
        filename="Recording 1.wav",
        source_type="mic_recording",
        duration=3.8,
        speech_source="groq-whisper",
        vad_speech_ratio=0.7,
        snr_before_db=10.0,
        snr_after_db=20.0,
        denoised=True,
        summary=insights["summary"],
        timeline=[{"start": 0.6, "end": 3.0, "category": "speech", "speaker": "Speaker 1", "display_text": "well can you actually calculate everything", "emphasis_tag": "Assertive", "is_question": True}],
        metrics={"meeting_scenario": insights["meeting_scenario"]},
        db_path=db,
    )
    sess = session_store.get_session(sid, db_path=db)
    reply_turn = agent_service.run_voice_agent_turn(
        "what does this file say and what should i reply to it",
        sound_events=[],
        pitch_stats={},
        focused_session=sess,
        recent_sessions=[sess],
    )
    low_reply = reply_turn["reply"].lower()
    assert "calculate everything" in low_reply
    assert "suggested reply" in low_reply


def test_session_audio_blob_storage_and_cascade_delete(tmp_path):
    db = tmp_path / "audio_blob_cascade.db"
    fake_wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00\x01" * 64
    sid = session_store.save_session(
        filename="blob_check.wav",
        source_type="mic_recording",
        duration=1.25,
        speech_source="groq-whisper",
        vad_speech_ratio=0.9,
        snr_before_db=12.0,
        snr_after_db=18.5,
        denoised=True,
        summary="Recorded check.",
        timeline=[],
        metrics={},
        audio_bytes=fake_wav,
        audio_sample_rate=16000,
        db_path=db,
    )
    rem = session_store.add_reminder(title="Follow up", due_time="Today", session_id=sid, db_path=db)

    assert session_store.has_session_audio(sid, db_path=db) is True
    sess = session_store.get_session(sid, db_path=db)
    assert sess is not None and sess["has_audio"] is True

    audio_rec = session_store.get_session_audio(sid, db_path=db)
    assert audio_rec is not None
    assert audio_rec["audio_bytes"] == fake_wav
    assert audio_rec["size_bytes"] == len(fake_wav)
    assert audio_rec["sample_rate"] == 16000
    assert len(audio_rec["sha256"]) == 64

    # Deleting session cascades cleanly into session_audio and nullifies reminder FK
    assert session_store.delete_session(sid, db_path=db) is True
    assert session_store.has_session_audio(sid, db_path=db) is False
    assert session_store.get_session_audio(sid, db_path=db) is None
    rems = [r for r in session_store.list_reminders(db_path=db) if r["id"] == rem["id"]]
    assert len(rems) == 1 and rems[0]["session_id"] is None
