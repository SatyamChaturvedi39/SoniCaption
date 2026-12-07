import { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  Briefcase,
  CheckCircle2,
  ClipboardCheck,
  ExternalLink,
  FileAudio,
  FolderOpen,
  HelpCircle,
  Mic,
  Save,
  Send,
  ShieldAlert,
  ShieldCheck,
  Square,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react'
import {
  authenticateVoice,
  deriveLiveMeetingIntelligence,
  saveLiveSession,
  sendAgentTurn,
  sendWatchChunk,
} from '../api'
import type { ActionItem, MeetingScenario, SessionLog } from '../types'
import { RAW_MIC_CONSTRAINTS, blobToWavFile, startContinuousPcmMonitor } from '../utils/wavEncoder'
import { WavePlayer } from './WavePlayer'

type TurnItem = {
  role: 'user' | 'agent' | 'sys'
  text: string
  sounds?: any[]
  pitch?: number
  focusedFile?: string | null
  matchedSessions?: { session_id: number; filename: string; summary: string }[]
}

export function AgentView({
  sessions,
  activeSessionId,
  onSelectSessionId,
  onOpenInStudio,
  onDeleteSession,
}: {
  sessions: SessionLog[]
  activeSessionId: number | null
  onSelectSessionId: (id: number | null) => void
  onOpenInStudio: (id: number) => void
  onDeleteSession?: (id: number) => void
}) {
  const [turns, setTurns] = useState<TurnItem[]>([
    {
      role: 'agent',
      text: 'Voice Copilot ready. Pick an uploaded audio file above (or leave it on All Files) to ask questions about speakers, tasks, emphasis, questions, or room sounds.',
    },
  ])
  const [text, setText] = useState('')
  const [recording, setRecording] = useState(false)
  const [busy, setBusy] = useState(false)
  const [speakReply, setSpeakReply] = useState(true)
  const [denoise, setDenoise] = useState(true)
  const [err, setErr] = useState('')
  const recRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<BlobPart[]>([])
  const streamRef = useRef<MediaStream | null>(null)
  const prevSessionRef = useRef<number | null>(activeSessionId)
  const chatEndRef = useRef<HTMLDivElement | null>(null)

  const selectedSession = sessions.find((s) => s.id === activeSessionId) || null

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [turns])

  useEffect(() => {
    if (prevSessionRef.current !== activeSessionId) {
      prevSessionRef.current = activeSessionId
      const label = selectedSession
        ? `#${selectedSession.id} ${selectedSession.filename}`
        : 'All Uploaded Audio Files'
      setTurns((prev) => [
        ...prev,
        { role: 'sys', text: `Switched audio file focus to: ${label}` },
      ])
    }
  }, [activeSessionId, selectedSession])

  function speakText(msg: string) {
    if (!speakReply || !('speechSynthesis' in window)) return
    window.speechSynthesis.cancel()
    const u = new SpeechSynthesisUtterance(msg)
    u.rate = 1.03
    window.speechSynthesis.speak(u)
  }

  async function submitTurn(file?: File, userInput?: string) {
    setBusy(true)
    setErr('')
    try {
      const history = turns
        .filter((t) => t.role !== 'sys')
        .slice(-6)
        .map((t) => ({ role: t.role, text: t.text }))
      const res = await sendAgentTurn({
        file,
        text: userInput,
        denoise,
        history,
        sessionId: activeSessionId,
      })
      setTurns((prev) => [
        ...prev,
        {
          role: 'user',
          text: res.transcript || userInput || '(ambient audio turn)',
          sounds: res.sound_events,
          pitch: res.pitch_stats?.mean_f0_hz,
          focusedFile: res.focused_filename || selectedSession?.filename || null,
        },
        {
          role: 'agent',
          text: res.reply,
          sounds: res.new_notes || res.new_reminders,
          focusedFile: res.focused_filename || selectedSession?.filename || null,
          matchedSessions: res.matched_sessions,
        },
      ])
      speakText(res.reply)
    } catch (e: any) {
      setErr(e.message || 'Voice turn failed')
    } finally {
      setBusy(false)
    }
  }

  async function toggleMic() {
    if (recording) {
      recRef.current?.stop()
      setRecording(false)
      return
    }
    setErr('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: RAW_MIC_CONSTRAINTS })
      streamRef.current = stream
      const rec = new MediaRecorder(stream)
      recRef.current = rec
      chunksRef.current = []
      rec.ondataavailable = (e) => { if (e.data.size) chunksRef.current.push(e.data) }
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop())
        const blob = new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' })
        if (!blob.size) return
        const wav = await blobToWavFile(blob, 'Copilot Query', true)
        await submitTurn(wav)
      }
      rec.start()
      setRecording(true)
    } catch {
      setErr('Microphone permission denied or unavailable.')
    }
  }

  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), [])

  const scenLabel = selectedSession?.metrics?.meeting_scenario?.scenario_label
  const actionCount = (selectedSession?.metrics?.action_items || []).length
  const cueCount = (selectedSession?.timeline || []).filter((x) => x.category === 'sound_event').length
  const speechCount = (selectedSession?.timeline || []).filter((x) => x.category === 'speech').length

  return (
    <div className="content">
      <div className="panel featured">
        <div className="panel-header" style={{ marginBottom: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <FolderOpen size={17} color="var(--primary)" />
            <div>
              <div className="meta-line" style={{ fontSize: 11 }}>Audio File Context</div>
              <div style={{ fontWeight: 600, fontSize: 14, color: 'var(--ink)' }}>
                {selectedSession ? `${selectedSession.filename} (#${selectedSession.id})` : 'All Saved Recordings'}
              </div>
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <select
              aria-label="Select audio file for Copilot"
              className="input-field"
              style={{ minWidth: 260, maxWidth: 400, padding: '6px 10px' }}
              value={activeSessionId ?? ''}
              onChange={(e) => onSelectSessionId(e.target.value ? Number(e.target.value) : null)}
            >
              <option value="">All Saved Files ({sessions.length})</option>
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  #{s.id} · {s.filename} ({s.duration.toFixed(1)}s)
                </option>
              ))}
            </select>
            {selectedSession && (
              <>
                <button className="secondary-btn" onClick={() => onOpenInStudio(selectedSession.id)}>
                  <ExternalLink size={13} /> Open Recording
                </button>
                {onDeleteSession && (
                  <button className="danger-outline-btn" onClick={() => onDeleteSession(selectedSession.id)} aria-label={`Delete ${selectedSession.filename}`}>
                    <Trash2 size={13} /> Delete
                  </button>
                )}
              </>
            )}
          </div>
        </div>
        {selectedSession ? (
          <div className="meta-line">
            {[
              `${selectedSession.duration.toFixed(1)}s`,
              scenLabel || '',
              `${speechCount} speech turn${speechCount === 1 ? '' : 's'}`,
              `${actionCount} action item${actionCount === 1 ? '' : 's'}`,
              `${cueCount} room cue${cueCount === 1 ? '' : 's'}`,
            ].filter(Boolean).join(' · ')}
          </div>
        ) : (
          <p className="meta-line" style={{ margin: 0 }}>
            Choose a recording above to scope Copilot answers to that file, or ask across your entire archive.
          </p>
        )}
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>Voice Copilot — Conversational Audio Intelligence</h3>
            <p className="muted" style={{ margin: '3px 0 0' }}>Ask questions about speakers, tasks, vocal emphasis, authenticity, or acoustic room events.</p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <label className="toggle-chip">
              <input type="checkbox" checked={denoise} onChange={(e) => setDenoise(e.target.checked)} />
              DSP Denoise
            </label>
            <button className="secondary-btn" onClick={() => setSpeakReply((v) => !v)}>
              {speakReply ? <Volume2 size={14} /> : <VolumeX size={14} />}
              {speakReply ? 'TTS Speech On' : 'TTS Muted'}
            </button>
          </div>
        </div>

        <div className="tag-row" style={{ marginBottom: 12 }}>
          {(selectedSession
            ? [
              `Summarize key points and action items in ${selectedSession.filename}`,
              `Who asked questions or showed urgent emphasis in ${selectedSession.filename}?`,
              `What room sounds were detected in ${selectedSession.filename}?`,
              `Is the voice in ${selectedSession.filename} authentic human or AI-generated?`,
            ]
            : [
              'Summarize my latest uploaded recording',
              'List all promised deliverables and deadlines',
              'Did anyone ask questions or sound urgent?',
            ]
          ).map((preset) => (
            <button key={preset} className="secondary-btn" style={{ fontSize: 11.5, padding: '5px 12px' }} disabled={busy} onClick={() => submitTurn(undefined, preset)}>
              {preset}
            </button>
          ))}
        </div>

        {err && <div className="notice-bar">{err}</div>}

        <div className="chat-box">
          {turns.map((t, i) =>
            t.role === 'sys' ? (
              <div key={i} className="muted mono" style={{ textAlign: 'center', fontSize: 11, padding: '4px 0', borderBottom: '1px dashed var(--border)' }}>
                {t.text}
              </div>
            ) : (
              <motion.div
                key={i}
                className={`chat-msg ${t.role}`}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
              >
                <div className="meta-line mono" style={{ fontSize: 10.5, marginBottom: 4 }}>
                  {t.role === 'user' ? 'USER' : 'SONIC COPILOT'}
                  {t.focusedFile ? ` · File: ${t.focusedFile}` : ''}
                  {t.pitch ? ` · Mean F0: ${t.pitch} Hz` : ''}
                </div>
                <div>{t.text}</div>
                {t.role === 'user' && t.sounds && t.sounds.length > 0 && (
                  <div className="tag-row">
                    {t.sounds.map((s, idx) => (
                      <span key={idx} className="sound-chip">[{s.label}] {Math.round((s.confidence || 0) * 100)}%</span>
                    ))}
                  </div>
                )}
                {t.role === 'agent' && t.matchedSessions && t.matchedSessions.length > 0 && (
                  <div className="tag-row">
                    {t.matchedSessions.map((m) => (
                      <button
                        key={m.session_id}
                        type="button"
                        className="tag"
                        style={{ cursor: 'pointer' }}
                        onClick={() => onSelectSessionId(m.session_id)}
                        title="Click to lock Copilot focus to this file"
                      >
                        Source: #{m.session_id} {m.filename}
                      </button>
                    ))}
                  </div>
                )}
              </motion.div>
            )
          )}
          <div ref={chatEndRef} />
        </div>

        <div className="input-bar">
          <button className={recording ? 'danger-btn' : 'primary-btn'} onClick={toggleMic} disabled={busy}>
            {recording ? <Square size={14} /> : <Mic size={14} />}
            {recording ? 'Stop & Send' : 'Speak to Copilot'}
          </button>
          <input
            className="input-field"
            value={text}
            placeholder={selectedSession ? `Ask a question about ${selectedSession.filename}...` : 'Ask a question across your uploaded audio files...'}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && text.trim() && !busy) {
                const msg = text.trim()
                setText('')
                submitTurn(undefined, msg)
              }
            }}
          />
          <button
            className="secondary-btn"
            disabled={busy || !text.trim()}
            onClick={() => {
              const msg = text.trim()
              setText('')
              submitTurn(undefined, msg)
            }}
          >
            <Send size={14} /> Send
          </button>
        </div>
      </div>
    </div>
  )
}

export function WatchView({
  onSessionSaved,
}: {
  onAlertLogged?: () => void
  onSessionSaved?: (sessionId: number) => void
}) {
  const [watching, setWatching] = useState(false)
  const [denoise, setDenoise] = useState(true)
  const [baselineRms, setBaselineRms] = useState(0)
  const [calibrating, setCalibrating] = useState(false)
  const [rmsDb, setRmsDb] = useState(-60)
  const [speechActive, setSpeechActive] = useState(false)
  const [liveQuestion, setLiveQuestion] = useState<string | null>(null)
  const [liveTurns, setLiveTurns] = useState<any[]>([])
  const [liveEvents, setLiveEvents] = useState<any[]>([])
  const [scenario, setScenario] = useState<MeetingScenario | null>(null)
  const [actionItems, setActionItems] = useState<ActionItem[]>([])
  const [feed, setFeed] = useState<{ ts: string; kind: 'speech' | 'sound' | 'sys'; speaker?: string; emphasis?: string; isQuestion?: boolean; qReason?: string; msg: string; cue?: string; rms: number }[]>([])
  const [err, setErr] = useState('')
  const stopCaptureRef = useRef<(() => void) | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const denoiseRef = useRef(denoise)
  const baselineRef = useRef(baselineRms)
  const calibratingRef = useRef(calibrating)
  const inFlightRef = useRef(false)
  const pendingQueueRef = useRef<File[]>([])
  const turnsRef = useRef<any[]>([])
  const eventsRef = useRef<any[]>([])
  const contextPromptRef = useRef<string>('')
  const speakerProfilesRef = useRef<{ label: string; f0: number }[]>([])
  const [demoBusy, setDemoBusy] = useState(false)
  const [savingLive, setSavingLive] = useState(false)
  const [savedNotice, setSavedNotice] = useState('')
  useEffect(() => { denoiseRef.current = denoise }, [denoise])
  useEffect(() => { baselineRef.current = baselineRms }, [baselineRms])
  useEffect(() => { calibratingRef.current = calibrating }, [calibrating])

  async function handleSaveLiveSession() {
    if (turnsRef.current.length === 0 && eventsRef.current.length === 0) return
    setSavingLive(true)
    setErr('')
    setSavedNotice('')
    try {
      const label = scenario?.scenario_label?.replace(/[^\w\s-]/g, '').trim() || `Live Meeting ${new Date().toISOString().slice(11, 16).replace(':', '')}`
      const res = await saveLiveSession({
        filename: `${label}.live`,
        speech_turns: turnsRef.current,
        sound_events: eventsRef.current,
      })
      setSavedNotice(`Saved "${res.filename}" (#${res.session_id})`)
      onSessionSaved?.(res.session_id)
    } catch (e: any) {
      setErr(e.message || 'Failed to save live meeting')
    } finally {
      setSavingLive(false)
    }
  }

  function assignLiveSpeaker(rawSpeaker?: string, meanF0?: number): string {
    if (rawSpeaker && rawSpeaker.trim()) return rawSpeaker
    const f0 = Number(meanF0 || 0)
    if (f0 < 45) return speakerProfilesRef.current[0]?.label || 'Speaker 1'
    const profiles = speakerProfilesRef.current
    if (profiles.length === 0) {
      profiles.push({ label: 'Speaker 1', f0 })
      return 'Speaker 1'
    }
    let bestIdx = 0
    let bestSemi = Infinity
    profiles.forEach((p, idx) => {
      const semi = Math.abs(12 * Math.log2(f0 / p.f0))
      if (semi < bestSemi) {
        bestSemi = semi
        bestIdx = idx
      }
    })
    if (bestSemi <= 4.2 || profiles.length >= 3) {
      profiles[bestIdx].f0 = profiles[bestIdx].f0 * 0.85 + f0 * 0.15
      return profiles[bestIdx].label
    }
    const label = `Speaker ${profiles.length + 1}`
    profiles.push({ label, f0 })
    return label
  }

  async function runCorporateDemo() {
    setDemoBusy(true)
    setErr('')
    try {
      speakerProfilesRef.current = []
      const nowStr = new Date().toLocaleTimeString()
      const demoTurns = [
        { speaker: 'Speaker 1', start: 0.5, mean_f0_hz: 132.0, emphasis_tag: 'Assertive', is_question: true, question_reason: 'Rising pitch contour (+22 Hz) + Question phrasing', text: 'Is the authentication pull request ready for staging deploy?' },
        { speaker: 'Speaker 2', start: 4.1, mean_f0_hz: 196.0, emphasis_tag: 'Neutral', is_question: false, text: 'Almost done — waiting on the final schema check.' },
        { speaker: 'Speaker 3', start: 8.2, mean_f0_hz: 158.0, emphasis_tag: 'Urgent', is_question: false, text: 'I will update GitHub tomorrow at 4 PM with the patch.' },
        { speaker: 'Speaker 1', start: 12.6, mean_f0_hz: 136.0, emphasis_tag: 'Emphatic', is_question: false, text: 'Awesome, Speaker 2 will share the QA checklist by Friday.' },
      ]
      const demoEvents = [
        { start: 7.5, end: 8.1, label: 'Laughter', confidence: 0.89, workplace_cue: 'Social cue: Room laughter / positive banter' },
        { start: 11.8, end: 12.4, label: 'Door knock', confidence: 0.91, workplace_cue: 'Entrance / desk knock cue — someone at door or seeking attention' },
      ]
      turnsRef.current = demoTurns
      eventsRef.current = demoEvents
      setLiveTurns(demoTurns)
      setLiveEvents(demoEvents)
      setLiveQuestion('Speaker 1: "Is the authentication pull request ready for staging deploy?" (Rising pitch contour (+22 Hz) + Question phrasing)')
      setFeed([
        ...demoEvents.map((e) => ({ ts: nowStr, kind: 'sound' as const, msg: `${e.label} (${Math.round(e.confidence * 100)}%)`, cue: e.workplace_cue, rms: -26.0 })),
        ...demoTurns.map((s) => ({ ts: nowStr, kind: 'speech' as const, speaker: s.speaker, emphasis: s.emphasis_tag, isQuestion: s.is_question, qReason: s.question_reason, msg: s.text, rms: -22.5 })),
      ].reverse())
      const intel = await deriveLiveMeetingIntelligence(demoTurns, demoEvents)
      if (intel.meeting_scenario) setScenario(intel.meeting_scenario)
      if (intel.action_items) setActionItems(intel.action_items)
    } catch (e: any) {
      setErr(e.message || 'Demo run failed')
    } finally {
      setDemoBusy(false)
    }
  }

  function enqueueChunk(wav: File) {
    if (pendingQueueRef.current.length >= 4) pendingQueueRef.current.shift()
    pendingQueueRef.current.push(wav)
    if (!inFlightRef.current) {
      void drainChunkQueue()
    }
  }

  async function drainChunkQueue() {
    if (inFlightRef.current) return
    inFlightRef.current = true
    try {
      while (pendingQueueRef.current.length > 0) {
        const nextWav = pendingQueueRef.current.shift()!
        await processSingleChunk(nextWav)
      }
    } finally {
      inFlightRef.current = false
    }
  }

  async function processSingleChunk(wav: File) {
    try {
      const res = await sendWatchChunk(wav, denoiseRef.current, baselineRef.current, 'resnet', true, contextPromptRef.current)
      setRmsDb(res.rms_db)
      if (calibratingRef.current && res.noise_rms != null) {
        setBaselineRms(res.noise_rms)
        setCalibrating(false)
        setSpeechActive(false)
        setFeed((prev) => [{ ts: new Date().toLocaleTimeString(), kind: 'sys' as const, msg: `Calibrated conference room floor (${res.rms_db.toFixed(1)} dB)`, rms: res.rms_db }, ...prev].slice(0, 20))
        return
      }
      setSpeechActive(Boolean(res.has_speech))

      const nowStr = new Date().toLocaleTimeString()
      const speechChunks: any[] = res.speech_chunks || []
      const soundEvents: any[] = res.events || []

      const mappedTurns = speechChunks.map((s) => ({
        ...s,
        speaker: assignLiveSpeaker(s.speaker, s.mean_f0_hz),
      }))
      if (mappedTurns.length > 0) {
        turnsRef.current = [...turnsRef.current, ...mappedTurns].slice(-30)
        contextPromptRef.current = turnsRef.current.slice(-3).map((t) => String(t.text || '')).join(' ').trim().slice(-200)
        setLiveTurns(turnsRef.current)
        mappedTurns.forEach((s) => {
          if (s.is_question) {
            setLiveQuestion(`${s.speaker}: "${s.text}" (${s.question_reason || 'Question'})`)
          }
        })
      }

      if (soundEvents.length > 0) {
        eventsRef.current = [...eventsRef.current, ...soundEvents].slice(-20)
        setLiveEvents(eventsRef.current)
      }

      if (mappedTurns.length > 0 || soundEvents.length > 0) {
        setFeed((prev) => {
          const nextFeed = [...prev]
          mappedTurns.forEach((s) => {
            const incomingText = String(s.text || '').trim()
            if (!incomingText) return
            const head = nextFeed[0]
            const headText = head?.msg?.trim() || ''
            const endsWithAbbrev = /\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.$/.test(headText)
            const prevWordCount = (headText.match(/[A-Za-z]+/g) || []).length
            const prevEndsClean = /[.?!…]["')\]]*$/.test(headText)
            const prevIncomplete =
              head &&
              head.kind === 'speech' &&
              head.speaker === s.speaker &&
              (!prevEndsClean || endsWithAbbrev || (prevWordCount < 2 && !/[?!]$/.test(headText)))
            const startsContinuation = /^[a-z0-9,;]/.test(incomingText)
            const crossSpeakerContinue =
              head?.kind === 'speech' &&
              headText.length < 180 &&
              startsContinuation &&
              !prevEndsClean
            if (prevIncomplete || crossSpeakerContinue || (head?.kind === 'speech' && head.speaker === s.speaker && startsContinuation && head.msg.length < 180)) {
              const joined = `${headText} ${incomingText}`.replace(/\s+/g, ' ')
              nextFeed[0] = {
                ...head,
                ts: nowStr,
                msg: joined,
                emphasis: s.emphasis_tag && s.emphasis_tag !== 'Neutral' ? s.emphasis_tag : head.emphasis,
                isQuestion: Boolean(head.isQuestion || s.is_question),
                qReason: s.question_reason || head.qReason,
                rms: res.rms_db,
              }
            } else {
              nextFeed.unshift({
                ts: nowStr,
                kind: 'speech',
                speaker: s.speaker,
                emphasis: s.emphasis_tag || 'Neutral',
                isQuestion: Boolean(s.is_question),
                qReason: s.question_reason,
                msg: incomingText,
                rms: res.rms_db,
              })
            }
          })
          soundEvents.forEach((e: any) => {
            nextFeed.unshift({
              ts: nowStr,
              kind: 'sound',
              msg: `${String(e.label || '').replace(/_/g, ' ')} (${Math.round(e.confidence * 100)}%)`,
              cue: e.workplace_cue,
              rms: res.rms_db,
            })
          })
          return nextFeed.slice(0, 25)
        })
        deriveLiveMeetingIntelligence(turnsRef.current, eventsRef.current)
          .then((intel) => {
            if (intel.meeting_scenario) setScenario(intel.meeting_scenario)
            if (intel.action_items) setActionItems(intel.action_items)
          })
          .catch(() => { })
      }
    } catch (e: any) {
      setErr(e.message || 'Live chunk failed')
    }
  }

  async function toggleWatch() {
    if (watching) {
      stopCaptureRef.current?.()
      stopCaptureRef.current = null
      streamRef.current?.getTracks().forEach((t) => t.stop())
      streamRef.current = null
      setWatching(false)
      setCalibrating(false)
      setSpeechActive(false)
      return
    }
    setErr('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: RAW_MIC_CONSTRAINTS })
      streamRef.current = stream
      setWatching(true)
      stopCaptureRef.current = startContinuousPcmMonitor(stream, 2400, enqueueChunk)
    } catch {
      setErr('Microphone permission required for Live Meeting Radar.')
    }
  }

  useEffect(() => () => {
    stopCaptureRef.current?.()
    streamRef.current?.getTracks().forEach((t) => t.stop())
  }, [])

  const pct = Math.max(4, Math.min(100, ((rmsDb + 65) / 65) * 100))
  const floorDb = baselineRms > 0 ? `${(20 * Math.log10(baselineRms)).toFixed(1)} dB` : 'Auto (-33 dB)'

  return (
    <div className="content">
      {liveQuestion && (
        <div className="notice-bar" style={{ display: 'flex', alignItems: 'center', gap: 10, borderLeftColor: 'var(--primary)', color: 'var(--ink)' }}>
          <HelpCircle size={16} color="var(--primary)" />
          <span><b>Question Detected:</b> {liveQuestion}</span>
          <button className="secondary-btn" style={{ marginLeft: 'auto', padding: '4px 10px' }} onClick={() => setLiveQuestion(null)}>Dismiss</button>
        </div>
      )}

      <div className="panel featured">
        <div className="row-between">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Briefcase size={18} color="var(--primary)" />
            <div>
              <div className="meta-line" style={{ fontSize: 11 }}>Live Meeting Scenario</div>
              <h2 style={{ margin: 0, fontSize: 16.5 }}>{scenario ? scenario.scenario_label : 'Standby — Ready to Monitor Audio'}</h2>
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <span className="tag">{scenario ? scenario.meeting_mood : 'Idle'}</span>
            <span className="meta-line mono">{liveTurns.length} remarks · {liveEvents.length} cues</span>
          </div>
        </div>
        {scenario && scenario.active_cues?.length > 0 && (
          <div className="meta-line" style={{ marginTop: 8 }}>
            {scenario.active_cues.join(' · ')}
          </div>
        )}
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>Live Corporate Meeting Radar — Workplace Accessibility HUD</h3>
            <p className="muted" style={{ margin: '3px 0 0' }}>
              Real-time speech transcription with one-word emphasis tags, vocal question inflection flags, action-item capture, and workplace room sound cues.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <label className="toggle-chip">
              <input type="checkbox" checked={denoise} onChange={(e) => setDenoise(e.target.checked)} />
              Denoise Stream
            </label>
            <button className="secondary-btn" onClick={runCorporateDemo} disabled={demoBusy}>
              {demoBusy ? 'Running Demo...' : 'Test Sample Meeting'}
            </button>
            {(liveTurns.length > 0 || liveEvents.length > 0) && (
              <button className="secondary-btn" onClick={handleSaveLiveSession} disabled={savingLive || demoBusy}>
                <Save size={14} /> {savingLive ? 'Saving...' : 'Save to Library'}
              </button>
            )}
            {watching && (
              <button className="secondary-btn" onClick={() => setCalibrating(true)} disabled={calibrating}>
                {calibrating ? 'Sampling Room...' : 'Calibrate Room Floor'}
              </button>
            )}
            <button className={watching ? 'danger-btn' : 'primary-btn'} onClick={toggleWatch}>
              {watching ? <Square size={14} /> : <Mic size={14} />}
              {watching ? 'Stop Meeting Radar' : 'Start Meeting Radar'}
            </button>
          </div>
        </div>
        {err && <div className="notice-bar">{err}</div>}
        {savedNotice && <div className="tag ok" style={{ marginBottom: 10 }}>{savedNotice}</div>}
        <div>
          <div className="row-between" style={{ fontSize: 12 }}>
            <span>Room Level: <b className="mono" style={{ color: 'var(--ink)' }}>{rmsDb.toFixed(1)} dB</b> · Floor: <b className="mono">{floorDb}</b></span>
            <span>Speech Sensor: <b style={{ color: speechActive ? 'var(--signal)' : 'var(--ink-dim)' }}>{speechActive ? 'Speaking Active' : 'Listening'}</b></span>
          </div>
          <div className="meter-bar"><div className="meter-fill" style={{ width: `${pct}%` }} /></div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <h3><ClipboardCheck size={15} style={{ verticalAlign: 'middle', marginRight: 7, color: 'var(--signal)' }} />Live Spoken Action Items ({actionItems.length})</h3>
            <p className="meta-line" style={{ margin: '2px 0 0' }}>Spoken commitments mapped to Speaker, Deliverable, and Deadline.</p>
          </div>
        </div>
        {actionItems.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            No commitments captured yet. Start the radar or click &ldquo;Test Sample Meeting&rdquo;.
          </p>
        ) : (
          <table className="data-table">
            <thead><tr><th>Owner</th><th>Assigned Deliverable</th><th>Deadline</th><th>Priority</th></tr></thead>
            <tbody>
              {actionItems.map((a, idx) => (
                <tr key={idx}>
                  <td><span className="tag ok">{a.owner}</span></td>
                  <td><b>{a.task}</b></td>
                  <td><span className="tag warn">{a.deadline}</span></td>
                  <td className="mono">{a.priority}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="panel">
        <div className="panel-header"><h3>Live Transcript &amp; Room Cues</h3></div>
        {feed.length === 0 ? (
          <p className="muted">Click &ldquo;Start Meeting Radar&rdquo; (and &ldquo;Calibrate Room Floor&rdquo; in noisy rooms) to monitor live conversation and room sounds.</p>
        ) : (
          feed.map((f, i) => (
            <div key={i} className="list-card" style={{ borderLeft: f.kind === 'speech' ? '3px solid var(--primary)' : f.kind === 'sound' ? '3px solid var(--warning)' : '1px solid var(--border)' }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, flexWrap: 'wrap' }}>
                  {f.speaker && <span className="tag ok">{f.speaker}</span>}
                  {f.emphasis && f.emphasis !== 'Neutral' && <span className="tag accent">{f.emphasis}</span>}
                  {f.isQuestion && <span className="tag accent">? QUESTION · {f.qReason}</span>}
                  <span style={{ fontWeight: 500, color: 'var(--ink)' }}>{f.msg}</span>
                </div>
                {f.cue && <div className="meta-line" style={{ marginTop: 3 }}>{f.cue}</div>}
                <div className="meta-line mono" style={{ marginTop: 2 }}>{f.ts}</div>
              </div>
              <span className="tag mono" style={{ whiteSpace: 'nowrap', flexShrink: 0 }}>{f.rms.toFixed(1)} dB</span>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

export function VoiceAuthenticatorView() {
  const [file, setFile] = useState<File | null>(null)
  const [audioUrl, setAudioUrl] = useState('')
  const [recording, setRecording] = useState(false)
  const [seconds, setSeconds] = useState(0)
  const [busy, setBusy] = useState(false)
  const [denoise, setDenoise] = useState(true)
  const [result, setResult] = useState<any>(null)
  const [err, setErr] = useState('')
  const [drag, setDrag] = useState(false)

  const mediaRecorder = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<BlobPart[]>([])
  const streamRef = useRef<MediaStream | null>(null)
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    if (audioUrl) URL.revokeObjectURL(audioUrl)
    if (timer.current) clearInterval(timer.current)
  }, [audioUrl])

  function chooseFile(f?: File) {
    if (!f) return
    setErr('')
    setFile(f)
    setResult(null)
    setAudioUrl(URL.createObjectURL(f))
  }

  async function startRecording() {
    setErr('')
    setResult(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: RAW_MIC_CONSTRAINTS })
      streamRef.current = stream
      const rec = new MediaRecorder(stream)
      mediaRecorder.current = rec
      chunksRef.current = []
      rec.ondataavailable = (e) => { if (e.data.size) chunksRef.current.push(e.data) }
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop())
        streamRef.current = null
        const blob = new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' })
        if (!blob.size) return
        const wav = await blobToWavFile(blob, 'Voice Sample', true)
        setFile(wav)
        setAudioUrl(URL.createObjectURL(wav))
      }
      rec.start()
      setRecording(true)
      setSeconds(0)
      timer.current = window.setInterval(() => setSeconds((s) => s + 1), 1000)
    } catch {
      setErr('Microphone permission required for voice authentication.')
    }
  }

  function stopRecording() {
    if (timer.current) clearInterval(timer.current)
    if (mediaRecorder.current?.state === 'recording') mediaRecorder.current.stop()
    setRecording(false)
  }

  async function runScan() {
    if (!file) return
    setBusy(true)
    setErr('')
    try {
      const res = await authenticateVoice(file, denoise)
      setResult(res)
    } catch (e: any) {
      setErr(e.message || 'Authenticity analysis failed')
    } finally {
      setBusy(false)
    }
  }

  const fmt = (s: number) => `${Math.floor(s / 60).toString().padStart(2, '0')}:${Math.floor(s % 60).toString().padStart(2, '0')}`

  return (
    <div className="content">
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>AI Voice Authenticator — Deepfake &amp; Synthetic Speech Detection</h3>
            <p className="muted" style={{ margin: '3px 0 0' }}>
              Forensic acoustic inspection of micro-pitch jitter, vocal shimmer, and LPC glottal excitation to distinguish natural human vocal tracts from AI neural vocoders.
            </p>
          </div>
          <label className="toggle-chip">
            <input type="checkbox" checked={denoise} onChange={(e) => setDenoise(e.target.checked)} />
            Denoise Signal
          </label>
        </div>

        {err && <div className="notice-bar">{err}</div>}

        <div className="grid-2" style={{ marginBottom: 16 }}>
          <div
            className={`dropzone ${drag ? 'dragging' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); chooseFile(e.dataTransfer.files[0]) }}
          >
            <div className="mic-badge"><Upload size={20} /></div>
            <h3>Upload Voice Sample</h3>
            <p className="muted" style={{ margin: '4px 0 12px' }}>Upload a suspect voice clip or AI audio sample (WAV, MP3, M4A, WebM).</p>
            <label className="secondary-btn">
              Choose File
              <input type="file" accept="audio/*" hidden onChange={(e) => chooseFile(e.target.files?.[0])} />
            </label>
          </div>

          <div className="record-box">
            <div className={`mic-badge ${recording ? 'live' : ''}`}><Mic size={22} /></div>
            <h3>{recording ? 'Recording Voice...' : 'Record Microphone Sample'}</h3>
            <p className="muted" style={{ margin: '4px 0 0' }}>Speak naturally for 2–5 seconds to test your vocal tract acoustics.</p>
            <div className="record-clock">{fmt(seconds)}</div>
            {!recording ? (
              <button className="primary-btn" onClick={startRecording}><Mic size={14} /> Start Voice Capture</button>
            ) : (
              <button className="danger-btn" onClick={stopRecording}><Square size={14} /> Stop Capture</button>
            )}
          </div>
        </div>

        {file && (
          <div className="list-card" style={{ marginBottom: 16 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <FileAudio size={17} color="var(--primary)" />
              <div><b>{file.name}</b> <span className="meta-line mono">({(file.size / 1024).toFixed(1)} KB)</span></div>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="secondary-btn" onClick={() => { setFile(null); setAudioUrl(''); setResult(null); setErr('') }}>
                Clear
              </button>
              <button className="primary-btn" onClick={runScan} disabled={busy}>
                {busy ? 'Scanning Biometrics...' : 'Run Authenticity Scan'}
              </button>
            </div>
          </div>
        )}

        {audioUrl && <div style={{ marginBottom: 16 }}><WavePlayer audioUrl={audioUrl} /></div>}

        {result && (() => {
          const aiProb = result.ai_probability ?? (100 - (result.authenticity_score ?? 50))
          const verdictScore = result.verdict_score ?? (result.is_synthetic ? aiProb : result.authenticity_score)
          const verdictLabel = result.is_synthetic
            ? 'AI Probability'
            : result.authenticity_score >= 65
              ? 'Human Authenticity'
              : 'Mixed Score'
          return (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
          >
            <div
              className={`panel ${result.is_synthetic ? 'danger' : result.authenticity_score >= 65 ? 'ok' : 'warn'}`}
            >
              <div className="row-between">
                <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                  {result.is_synthetic ? (
                    <ShieldAlert size={28} color="var(--danger)" />
                  ) : result.authenticity_score >= 65 ? (
                    <ShieldCheck size={28} color="var(--signal)" />
                  ) : (
                    <AlertTriangle size={28} color="var(--warning)" />
                  )}
                  <div>
                    <h2 style={{ margin: 0, fontSize: 18 }}>{result.verdict}</h2>
                    <span className="muted mono">
                      {result.is_synthetic ? `AI Detection Confidence: ${verdictScore}% · Human Likeness: ${result.authenticity_score}%` : `Human Confidence: ${verdictScore}% · AI Risk Score: ${aiProb}%`} · Risk Level: {result.risk_level?.toUpperCase()}
                    </span>
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <small className="muted" style={{ display: 'block', textTransform: 'uppercase', fontSize: 10 }}>{verdictLabel}</small>
                  <b className="mono" style={{ fontSize: 24, color: result.is_synthetic ? 'var(--danger)' : result.authenticity_score >= 65 ? 'var(--signal)' : 'var(--warning)' }}>
                    {verdictScore}%
                  </b>
                </div>
              </div>

              <div className="meter-bar" style={{ marginTop: 12 }}>
                <div
                  className="meter-fill"
                  style={{
                    width: `${verdictScore}%`,
                    background: result.is_synthetic
                      ? 'var(--danger)'
                      : result.authenticity_score >= 65
                        ? 'var(--signal)'
                        : 'var(--warning)',
                  }}
                />
              </div>

              <p style={{ margin: '14px 0 0', fontSize: 13.5, lineHeight: 1.55, color: 'var(--ink)' }}>{result.summary}</p>
              {Array.isArray(result.reasons) && result.reasons.length > 0 && (
                <div style={{ marginTop: 12, paddingTop: 12, borderTop: '1px solid var(--border)' }}>
                  <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--ink)', marginBottom: 6 }}>
                    {result.authenticity_score >= 65
                      ? 'Why This Sounds Like a Real Human'
                      : result.is_synthetic
                        ? 'Why This Was Flagged as AI-Generated'
                        : 'Key Acoustic Observations'}
                  </div>
                  <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--ink-muted)', fontSize: 12.5, lineHeight: 1.55 }}>
                    {result.reasons.map((reason: string, idx: number) => (
                      <li key={idx} style={{ marginBottom: 3 }}>{reason}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            {result.metrics && (
              <div className="metric-strip" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))' }}>
                <div className="metric-cell">
                  <small>Pitch Jitter (F0 Perturbation)</small>
                  <b>{result.metrics.jitter_percent ?? '—'}%</b>
                  <span className="muted" style={{ fontSize: 11 }}>{result.metrics.jitter_status}</span>
                </div>
                <div className="metric-cell">
                  <small>Amplitude Shimmer (Energy)</small>
                  <b>{result.metrics.shimmer_db ?? '—'} dB</b>
                  <span className="muted" style={{ fontSize: 11 }}>{result.metrics.shimmer_status}</span>
                </div>
                <div className="metric-cell">
                  <small>LPC Glottal Kurtosis</small>
                  <b>{result.metrics.lpc_residual_kurtosis ?? '—'}</b>
                  <span className="muted" style={{ fontSize: 11 }}>{result.metrics.lpc_status}</span>
                </div>
                <div className="metric-cell">
                  <small>Upper-Band Vocoder Flatness</small>
                  <b>{result.metrics.hi_band_flatness != null ? Number(result.metrics.hi_band_flatness).toFixed(3) : (result.metrics.hf_ratio != null ? Number(result.metrics.hf_ratio).toFixed(4) : '—')}</b>
                  <span className="muted" style={{ fontSize: 11 }}>{result.metrics.hf_status}</span>
                </div>
              </div>
            )}
          </motion.div>
          )
        })()}
      </div>
    </div>
  )
}

export function EngineSpecsModal({ onClose }: { onClose: () => void }) {
  const rows = [
    ['clapping', '0.75', '0.89', '0.81', '27'],
    ['coughing', '0.69', '0.77', '0.73', '26'],
    ['desk_tapping', '1.00', '0.69', '0.81', '32'],
    ['giggling', '0.83', '0.68', '0.75', '22'],
    ['glass_breaking', '1.00', '0.93', '0.97', '30'],
    ['keyboard_typing', '0.76', '0.93', '0.83', '27'],
    ['laughing', '0.82', '0.90', '0.86', '31'],
    ['scoffing', '0.67', '0.87', '0.75', '23'],
    ['sneezing', '0.94', '0.85', '0.90', '55'],
    ['speech (neg guard)', '0.88', '0.79', '0.83', '28'],
  ]
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <motion.div
      className="modal-backdrop"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.16 }}
      onClick={onClose}
    >
      <motion.div
        className="modal-card"
        initial={{ opacity: 0, scale: 0.96, y: 10 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.97, y: 6 }}
        transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-header">
          <div>
            <h3>SonicCaption Engine Architecture</h3>
            <p className="muted" style={{ margin: '3px 0 0' }}>SonicAcousticResNet-18 (Fold-4 Val: 88.68% · Fold-5 Test: 83.39% · Macro-F1: 0.825 · Scratch CNN Baseline: 69.10%)</p>
          </div>
          <button className="secondary-btn" onClick={onClose}><X size={14} /> Close</button>
        </div>
        <p className="muted" style={{ marginTop: 0 }}>
          End-to-End Pipeline: Boll OLA Spectral Subtraction denoising, Autocorrelation F0 pitch tracking &amp; Prosody question/emphasis detector, Levinson-Durbin LPC vocal tract formants,
          DCT+F0 two-stage Speaker Diarization, Subsequence DTW query spotter, Silero VAD, Discrete Markov Scene &amp; Prosody HMM smoothing, Groq Whisper v3 + openai/gpt-oss-20b Copilot.
        </p>
        <table className="data-table">
          <thead><tr><th>ESC-50 + FSD50K Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r[0]}><td><code>{r[0]}</code></td><td className="mono">{r[1]}</td><td className="mono">{r[2]}</td><td className="mono"><b>{r[3]}</b></td><td className="mono">{r[4]}</td></tr>
            ))}
          </tbody>
        </table>
        <div style={{ marginTop: 14, display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ fontSize: 12 }} className="tag ok"><CheckCircle2 size={13} /> Weights Loaded: backend/src/soniccaption/services/weights/</div>
          <div className="meta-line">10-class trained vocabulary: merges applause, footsteps &amp; heavy impacts into <code>clapping</code> and omits <code>siren</code> for indoor meeting accuracy.</div>
        </div>
      </motion.div>
    </motion.div>
  )
}

export function AccessibilityGuideView({ onNavigate }: { onNavigate: (tab: 'workspace' | 'watch' | 'authenticator' | 'agent') => void }) {
  return (
    <div className="content">
      <div className="panel featured">
        <h2 style={{ margin: '0 0 6px', fontSize: 18 }}>How SonicCaption Supports Deaf Professionals at Work</h2>
        <p className="muted" style={{ margin: 0, maxWidth: 820 }}>
          More than 430 million people globally live with disabling hearing loss, yet ordinary speech-to-text captions only output bare words.
          In workplace meetings, deaf employees miss who spoke, whether a colleague asked a question or raised an urgent blocker, off-mic room cues (laughter, applause, door knocks), and who committed to which task.
        </p>
      </div>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-header">
            <h3>Speaker Tracking, Tone &amp; Questions</h3>
            <button className="secondary-btn" style={{ padding: '4px 10px', fontSize: 11.5 }} onClick={() => onNavigate('workspace')}>
              Open Studio
            </button>
          </div>
          <p className="muted" style={{ marginTop: 0 }}>
            Separates speakers via formant and pitch clustering (Speaker 1, Speaker 2, Speaker 3), annotates every sentence with a single delivery tag, and detects questions even when Whisper omits a question mark.
          </p>
          <div className="tag-row" style={{ marginTop: 10 }}>
            <span className="tag danger">Urgent</span>
            <span className="tag warn">Emphatic</span>
            <span className="tag accent">Assertive</span>
            <span className="tag accent">? QUESTION</span>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3>Workplace Room Sound Awareness</h3>
            <button className="secondary-btn" style={{ padding: '4px 10px', fontSize: 11.5 }} onClick={() => onNavigate('watch')}>
              Open Live Radar
            </button>
          </div>
          <p className="muted" style={{ marginTop: 0 }}>
            A fine-tuned ResNet-18 classifier (ESC-50 + FSD50K) with Silero VAD speech masking and room-floor calibration surfaces social and workplace cues while filtering out steady AC or fan noise:
          </p>
          <div className="meta-line" style={{ marginTop: 10 }}>
            Clapping (applause / heavy desk impacts) · Laughing &amp; giggling (banter) · Coughing &amp; sneezing · Scoffing · Desk tapping · Keyboard typing · Glass breaking
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3>Automated Action Items &amp; Copilot</h3>
            <button className="secondary-btn" style={{ padding: '4px 10px', fontSize: 11.5 }} onClick={() => onNavigate('agent')}>
              Open Copilot
            </button>
          </div>
          <p className="muted" style={{ marginTop: 0 }}>
            Continuously infers the meeting scenario (e.g. Sprint Standup, Client Sync, Voice Question) and captures spoken commitments into an Owner, Deliverable, and Deadline table without requiring manual note-taking.
          </p>
          <div className="list-card" style={{ marginTop: 10, marginBottom: 0 }}>
            <div>
              <span style={{ fontWeight: 600, color: 'var(--ink)' }}>Speaker 3</span>
              <span className="muted" style={{ marginLeft: 8 }}>Update GitHub</span>
            </div>
            <span className="meta-line mono">Tomorrow · 4 PM</span>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3>AI Voice Screening &amp; Visual Signal Clarity</h3>
            <button className="secondary-btn" style={{ padding: '4px 10px', fontSize: 11.5 }} onClick={() => onNavigate('authenticator')}>
              Open Authenticator
            </button>
          </div>
          <p className="muted" style={{ marginTop: 0 }}>
            Measures micro-pitch jitter, amplitude shimmer, LPC residual kurtosis, and high-frequency neural vocoder gridding to flag synthetic TTS callers. Signal plots pair every spectrogram and formant chart with plain-English takeaways.
          </p>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h3>Comparison vs. Standard Captioning Systems</h3>
            <p className="meta-line" style={{ margin: '2px 0 0' }}>Summary of workplace accessibility capabilities from the project report.</p>
          </div>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>System</th>
                <th>Speech + Speakers</th>
                <th>Emphasis &amp; Questions</th>
                <th>Room Cues</th>
                <th>Action Items</th>
                <th>AI Voice Check</th>
                <th>Exports</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Standard Whisper</td>
                <td>Text only</td>
                <td>Punctuation only</td>
                <td>No</td>
                <td>No</td>
                <td>No</td>
                <td>SRT, JSON</td>
              </tr>
              <tr>
                <td>Google Live Transcribe</td>
                <td>Live text</td>
                <td>No</td>
                <td>Basic icons</td>
                <td>No</td>
                <td>No</td>
                <td>None</td>
              </tr>
              <tr>
                <td>PANNs / AudioSet</td>
                <td>No</td>
                <td>No</td>
                <td>Raw 527 tags</td>
                <td>No</td>
                <td>No</td>
                <td>Raw tags</td>
              </tr>
              <tr style={{ background: 'var(--primary-soft)' }}>
                <td><b style={{ color: 'var(--ink)' }}>SonicCaption</b></td>
                <td><span style={{ color: 'var(--signal)', fontWeight: 500 }}>Whisper + Diarization</span></td>
                <td>1-word tag + pitch rise</td>
                <td>ResNet-18 (83.4%)</td>
                <td>Owner · Task · Deadline</td>
                <td><span style={{ color: 'var(--signal)', fontWeight: 500 }}>Vocal Forensics</span></td>
                <td className="mono" style={{ fontSize: 11 }}>.srt .vtt .json .csv .txt</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
