import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion, MotionConfig } from 'framer-motion'
import {
  Activity,
  AlertCircle,
  AudioLines,
  BookOpen,
  Bot,
  Briefcase,
  Check,
  ChevronDown,
  ChevronUp,
  ClipboardCheck,
  Download,
  Edit3,
  FileAudio,
  FolderOpen,
  HelpCircle,
  Info,
  Mic,
  Moon,
  Play,
  Radio,
  RefreshCw,
  Search,
  ShieldCheck,
  Square,
  Sun,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import {
  analyzeAudio,
  deleteSession,
  exportResult,
  getHealth,
  getSessionAudioUrl,
  getSessionDetail,
  getSessions,
  getSimilarSessions,
  queryAudioByVoice,
  renameSession,
} from './api'
import { AccessibilityGuideView, AgentView, EngineSpecsModal, VoiceAuthenticatorView, WatchView } from './components/StudioTabs'
import { DualLineCanvas, SpectrogramCanvas } from './components/VisualCanvas'
import { WavePlayer } from './components/WavePlayer'
import type { ActionItem, Analysis, DtwSpotMatch, MeetingScenario, SessionLog } from './types'
import { RAW_MIC_CONSTRAINTS, blobToWavFile } from './utils/wavEncoder'

type Tab = 'workspace' | 'authenticator' | 'watch' | 'agent' | 'guide'

const STAGES = [
  'Running Spectral Subtraction DSP...',
  'Detecting speech boundaries (Silero VAD)...',
  'Transcribing speech, prosody & speakers (VQ)...',
  'Classifying 10 workplace meeting sound classes...',
  'Decoding scene/prosody HMMs & DTW matches...',
]

export default function App() {
  const [tab, setTab] = useState<Tab>('workspace')
  const [inputMode, setInputMode] = useState<'record' | 'upload'>('upload')
  const [denoise, setDenoise] = useState(true)
  const [recording, setRecording] = useState(false)
  const [seconds, setSeconds] = useState(0)
  const [processing, setProcessing] = useState(false)
  const [stage, setStage] = useState(0)
  const [error, setError] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [audioUrl, setAudioUrl] = useState('')
  const [result, setResult] = useState<Analysis | null>(null)
  const [health, setHealth] = useState<any>(null)
  const [sessions, setSessions] = useState<SessionLog[]>([])
  const [sessionSearch, setSessionSearch] = useState('')
  const [activeSessionId, setActiveSessionId] = useState<number | null>(null)
  const [renamingId, setRenamingId] = useState<number | null>(null)
  const [renameDraft, setRenameDraft] = useState('')
  const [libraryBusyId, setLibraryBusyId] = useState<number | null>(null)
  const [seekTo, setSeekTo] = useState<{ time: number; seq: number } | null>(null)
  const [showSpecs, setShowSpecs] = useState(false)
  const [drag, setDrag] = useState(false)
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    try {
      return localStorage.getItem('soniccaption_theme') === 'light' ? 'light' : 'dark'
    } catch {
      return 'dark'
    }
  })

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    try {
      localStorage.setItem('soniccaption_theme', theme)
    } catch { /* ignore */ }
  }, [theme])

  const mediaRecorder = useRef<MediaRecorder | null>(null)
  const chunks = useRef<BlobPart[]>([])
  const streamRef = useRef<MediaStream | null>(null)
  const timer = useRef<number | undefined>(undefined)

  const reloadMeta = (search = sessionSearch) => {
    getHealth().then(setHealth).catch(() => setHealth(null))
    getSessions(search).then((r) => setSessions(r.sessions || [])).catch(() => { })
  }

  useEffect(() => { reloadMeta('') }, [])
  useEffect(() => {
    if (tab === 'workspace' || tab === 'agent') {
      getSessions(sessionSearch).then((r) => setSessions(r.sessions || [])).catch(() => { })
    }
  }, [tab])
  useEffect(() => {
    const onFocus = () => getSessions(sessionSearch).then((r) => setSessions(r.sessions || [])).catch(() => { })
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [sessionSearch])
  useEffect(() => {
    const id = window.setTimeout(() => {
      getSessions(sessionSearch).then((r) => setSessions(r.sessions || [])).catch(() => { })
    }, 180)
    return () => clearTimeout(id)
  }, [sessionSearch])
  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((t: MediaStreamTrack) => t.stop())
    if (audioUrl && audioUrl.startsWith('blob:')) URL.revokeObjectURL(audioUrl)
  }, [audioUrl])

  async function openSessionById(sessionId: number) {
    setError('')
    setLibraryBusyId(sessionId)
    try {
      const [detail, sim] = await Promise.all([
        getSessionDetail(sessionId),
        getSimilarSessions(sessionId).catch(() => ({ matches: [] })),
      ])
      setActiveSessionId(sessionId)
      setAudioUrl(detail.has_audio ? getSessionAudioUrl(sessionId) : '')
      setResult({ ...detail, similar_sessions: sim.matches })
      setTab('workspace')
    } catch (e: any) {
      const msg = String(e?.message || '')
      if (/not found|404/i.test(msg)) {
        setSessions((prev) => prev.filter((s) => s.id !== sessionId))
        if (activeSessionId === sessionId) setActiveSessionId(null)
        if (result?.session_id === sessionId) setResult(null)
        reloadMeta()
        setError(`Recording #${sessionId} was no longer on disk — saved files list has been refreshed.`)
      } else {
        setError(msg || 'Unable to load saved recording')
      }
    } finally {
      setLibraryBusyId(null)
    }
  }

  async function handleRenameSession(sessionId: number, newName: string) {
    const cleaned = newName.trim()
    if (!cleaned) return
    setError('')
    try {
      const updated = await renameSession(sessionId, cleaned)
      setSessions((prev) => prev.map((s) => (s.id === sessionId ? { ...s, filename: updated.filename } : s)))
      setResult((prev) => (prev && prev.session_id === sessionId ? { ...prev, filename: updated.filename } : prev))
      setRenamingId(null)
      setRenameDraft('')
    } catch (e: any) {
      setError(e.message || 'Failed to rename audio file')
    }
  }

  async function handleDeleteSession(sessionId: number) {
    setError('')
    setLibraryBusyId(sessionId)
    try {
      await deleteSession(sessionId)
      setSessions((prev) => prev.filter((s) => s.id !== sessionId))
      if (activeSessionId === sessionId) setActiveSessionId(null)
      if (result?.session_id === sessionId) setResult(null)
    } catch (e: any) {
      setError(e.message || 'Failed to delete saved recording')
    } finally {
      setLibraryBusyId(null)
    }
  }

  function chooseFile(f?: File) {
    if (!f) return
    setError('')
    setFile(f)
    setResult(null)
    setAudioUrl(URL.createObjectURL(f))
  }

  function nextRecordingName(): string {
    let maxIdx = 0
    sessions.forEach((s) => {
      const m = /^Recording\s+(\d+)/i.exec(s.filename || '')
      if (m) maxIdx = Math.max(maxIdx, Number(m[1]))
    })
    return `Recording ${maxIdx + 1}`
  }

  async function startRecording() {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('Microphone recording is not supported in this browser.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: RAW_MIC_CONSTRAINTS })
      streamRef.current = stream
      const rec = new MediaRecorder(stream)
      mediaRecorder.current = rec
      chunks.current = []
      rec.ondataavailable = (e) => { if (e.data.size) chunks.current.push(e.data) }
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop())
        streamRef.current = null
        const blob = new Blob(chunks.current, { type: rec.mimeType || 'audio/webm' })
        if (!blob.size) {
          setError('No audio captured. Check microphone level and try again.')
          return
        }
        const recName = nextRecordingName()
        try {
          const wavFile = await blobToWavFile(blob, recName, true)
          setFile(wavFile)
          setAudioUrl(URL.createObjectURL(wavFile))
        } catch {
          const rawFile = new File([blob], `${recName}.webm`, { type: blob.type })
          setFile(rawFile)
          setAudioUrl(URL.createObjectURL(blob))
        }
      }
      rec.start()
      setRecording(true)
      setSeconds(0)
      timer.current = window.setInterval(() => setSeconds((s) => s + 1), 1000)
    } catch {
      setError('Microphone permission denied or unavailable.')
    }
  }

  function stopRecording() {
    if (timer.current) clearInterval(timer.current)
    if (mediaRecorder.current?.state === 'recording') mediaRecorder.current.stop()
    setRecording(false)
  }

  async function processAudio() {
    if (!file) return
    setError('')
    setProcessing(true)
    setStage(0)
    const tick = window.setInterval(() => setStage((s) => Math.min(s + 1, STAGES.length - 1)), 900)
    try {
      const data = await analyzeAudio(file, {
        denoise,
        sourceType: inputMode === 'record' ? 'mic_recording' : 'upload',
      })
      setResult(data)
      if (data.session_id) setActiveSessionId(data.session_id)
      setTab('workspace')
      reloadMeta()
    } catch (e: any) {
      setError(e.message || 'Unable to analyze audio')
    } finally {
      clearInterval(tick)
      setProcessing(false)
    }
  }

  const fmt = (s: number) => `${Math.floor(s / 60).toString().padStart(2, '0')}:${Math.floor(s % 60).toString().padStart(2, '0')}`
  const isLive = health?.mode === 'live'
  const activeSession = sessions.find((s) => s.id === (activeSessionId ?? result?.session_id)) || null
  const nav: [Tab, string, any][] = [
    ['workspace', 'Meeting Studio', AudioLines],
    ['watch', 'Live Meeting Radar', Radio],
    ['authenticator', 'AI Voice Authenticator', ShieldCheck],
    ['agent', 'Voice Copilot', Bot],
    ['guide', 'Deaf Professionals Guide', BookOpen],
  ]

  const pageTransition = {
    initial: { opacity: 0, y: 6 },
    animate: { opacity: 1, y: 0 },
    exit: { opacity: 0, y: -4 },
    transition: { duration: 0.18, ease: [0.22, 1, 0.36, 1] as const },
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="app-shell">
        <aside className="sidebar">
          <div className="brand">
            <div className="brand-mark"><AudioLines size={16} /></div>
            <div><b>SonicCaption</b><small>Meeting Workspace</small></div>
          </div>

          <div className="nav-label">Workspace</div>
          {nav.map(([id, label, Icon]) => {
            const active = tab === id
            return (
              <button
                key={id}
                className={`nav-item ${active ? 'active' : ''}`}
                data-motion-pill="true"
                onClick={() => { setTab(id); setError('') }}
              >
                {active && (
                  <motion.span
                    layoutId="sidebar-nav-pill"
                    className="nav-active-pill"
                    transition={{ type: 'spring', stiffness: 460, damping: 36 }}
                  >
                    <span className="nav-active-bar" />
                  </motion.span>
                )}
                <Icon size={15} />
                <span>{label}</span>
              </button>
            )
          })}

          <div className="sidebar-bottom">
            <button className="secondary-btn" style={{ width: '100%', justifyContent: 'center' }} onClick={() => setShowSpecs(true)}>
              <Info size={13} /> Model Specs
            </button>
            <div className="status-line">
              <span className={`status-dot ${isLive ? 'live' : ''}`} />
              <span>{isLive ? 'Engine Online' : 'Offline Mode'}</span>
            </div>
            <div className="meta-line mono" style={{ fontSize: 10.5, paddingLeft: 4 }}>
              {health?.groq_configured ? 'Groq Whisper v3' : 'Silero VAD fallback'}
            </div>
          </div>
        </aside>

        <main className="main">
          <header className="topbar">
            <div className="topbar-title">
              <h1>{nav.find((n) => n[0] === tab)?.[1]}</h1>
              <span className="topbar-sub">Speech captions, speaker tracking, room cues &amp; action items</span>
            </div>
            <div className="topbar-meta">
              {activeSession && (
                <span className="tag accent" title={`Active File #${activeSession.id}: ${activeSession.filename}`}>
                  <FileAudio size={12} /> {activeSession.filename}
                </span>
              )}
              <span className="meta-line mono">{sessions.length} saved</span>
              <button
                type="button"
                className="theme-toggle-btn"
                onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
                aria-label="Toggle light and dark theme"
                title={theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode'}
              >
                {theme === 'light' ? <Moon size={13} /> : <Sun size={13} />}
                <span>{theme === 'light' ? 'Dark' : 'Light'}</span>
              </button>
            </div>
          </header>

          {error && <div className="alert-bar"><AlertCircle size={16} />{error}<button onClick={() => setError('')}>Dismiss</button></div>}

          <AnimatePresence mode="wait">
            {tab === 'workspace' && (
              <motion.div
                key={result ? `results-${result.session_id ?? 'live'}` : 'workspace-intake'}
                className="content"
                {...pageTransition}
              >
                {!result ? (
                  <>
                    <div className="panel">
                      <div className="panel-header">
                        <div className="seg-tabs">
                          <button
                            className={inputMode === 'upload' ? 'selected' : ''}
                            data-motion-pill="true"
                            onClick={() => { setInputMode('upload'); setFile(null); setAudioUrl('') }}
                          >
                            {inputMode === 'upload' && (
                              <motion.span
                                layoutId="upload-mode-pill"
                                className="seg-active-pill"
                                transition={{ type: 'spring', stiffness: 500, damping: 38 }}
                              />
                            )}
                            <Upload size={14} /> Upload Audio
                          </button>
                          <button
                            className={inputMode === 'record' ? 'selected' : ''}
                            data-motion-pill="true"
                            onClick={() => { setInputMode('record'); setFile(null); setAudioUrl('') }}
                          >
                            {inputMode === 'record' && (
                              <motion.span
                                layoutId="upload-mode-pill"
                                className="seg-active-pill"
                                transition={{ type: 'spring', stiffness: 500, damping: 38 }}
                              />
                            )}
                            <Mic size={14} /> Record Microphone
                          </button>
                        </div>
                        <label className="toggle-chip">
                          <input type="checkbox" checked={denoise} onChange={(e) => setDenoise(e.target.checked)} />
                          Noise Reduction
                        </label>
                      </div>

                      {inputMode === 'record' ? (
                        <div className="record-box">
                          <div className={`mic-badge ${recording ? 'live' : ''}`}><Mic size={22} /></div>
                          <h3>{recording ? 'Recording Audio...' : file ? 'Recording Ready (16 kHz WAV)' : 'Capture Speech & Ambient Events'}</h3>
                          <p className="muted" style={{ margin: '4px 0 0' }}>Speak naturally or produce foreground sounds (clapping, knocking, laughter). Recorded at raw 16 kHz PCM.</p>
                          <div className="record-clock">{fmt(seconds)}</div>
                          {!recording ? (
                            <button className="primary-btn" onClick={startRecording}><Mic size={15} /> Start Recording</button>
                          ) : (
                            <button className="danger-btn" onClick={stopRecording}><Square size={14} /> Stop Recording</button>
                          )}
                        </div>
                      ) : (
                        <div
                          className={`dropzone ${drag ? 'dragging' : ''}`}
                          onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
                          onDragLeave={() => setDrag(false)}
                          onDrop={(e) => { e.preventDefault(); setDrag(false); chooseFile(e.dataTransfer.files[0]) }}
                        >
                          <div className="mic-badge"><Upload size={20} /></div>
                          <h3>Drop audio file or select from disk</h3>
                          <p className="muted" style={{ margin: '4px 0 12px' }}>Supports WAV, MP3, OGG, M4A, FLAC, and WebM.</p>
                          <label className="secondary-btn">
                            Choose File
                            <input type="file" accept="audio/*" hidden onChange={(e) => chooseFile(e.target.files?.[0])} />
                          </label>
                        </div>
                      )}

                      {file && (
                        <div className="list-card" style={{ marginTop: 14 }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                            <FileAudio size={17} color="var(--primary)" />
                            <div><b>{file.name}</b> <span className="meta-line mono">({(file.size / 1024).toFixed(1)} KB)</span></div>
                          </div>
                          <button className="secondary-btn" onClick={() => { setFile(null); setAudioUrl('') }}>Clear</button>
                        </div>
                      )}

                      {audioUrl && <div style={{ marginTop: 14 }}><WavePlayer audioUrl={audioUrl} /></div>}

                      {file && (
                        <div className="row-between" style={{ marginTop: 14 }}>
                          <span className="meta-line">{processing ? STAGES[stage] : 'Transcribes speech, separates speakers, detects room cues & extracts action items.'}</span>
                          <button className="primary-btn" onClick={processAudio} disabled={processing}>
                            {processing ? 'Analyzing...' : 'Analyze Audio'}
                          </button>
                        </div>
                      )}
                    </div>

                    <section className="panel">
                      <div className="panel-header">
                        <div>
                          <h3><FolderOpen size={15} style={{ verticalAlign: 'middle', marginRight: 7, color: 'var(--primary)' }} />Saved Audio &amp; Meeting Files ({sessions.length})</h3>
                          <p className="meta-line" style={{ margin: '2px 0 0' }}>Open recordings to review transcripts &amp; waveforms, rename files, delete old captures, or ask Voice Copilot.</p>
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 280 }}>
                          <Search size={14} color="var(--ink-dim)" />
                          <input
                            className="input-field"
                            style={{ padding: '6px 10px', fontSize: 12.5 }}
                            placeholder="Search files, speakers, or topics..."
                            value={sessionSearch}
                            onChange={(e) => setSessionSearch(e.target.value)}
                          />
                          <button
                            className="secondary-btn"
                            style={{ padding: '6px 10px', fontSize: 12 }}
                            onClick={() => reloadMeta()}
                            title="Refresh saved files"
                            aria-label="Refresh saved files"
                          >
                            <RefreshCw size={13} />
                          </button>
                        </div>
                      </div>
                      {sessions.length === 0 ? (
                        <p className="muted" style={{ margin: 0 }}>
                          {sessionSearch ? `No saved files matched "${sessionSearch}".` : 'No saved recordings yet. Analyze an audio file above or save one from Live Meeting Radar.'}
                        </p>
                      ) : (
                        <div className="file-table">
                          {sessions.map((s) => {
                            const speechTurns = (s.timeline || []).filter((t) => t.category === 'speech').length
                            const cueCount = (s.timeline || []).filter((t) => t.category === 'sound_event').length
                            const scen = s.metrics?.meeting_scenario?.scenario_label
                            const actionCount = (s.metrics?.action_items || []).length
                            const isRenaming = renamingId === s.id
                            const isActive = activeSessionId === s.id
                            const metaParts = [
                              `${s.duration.toFixed(1)}s`,
                              s.has_audio ? 'Audio WAV' : 'Transcript only',
                              speechTurns > 0 ? `${speechTurns} turn${speechTurns > 1 ? 's' : ''}` : '',
                              actionCount > 0 ? `${actionCount} action${actionCount > 1 ? 's' : ''}` : '',
                              cueCount > 0 ? `${cueCount} cue${cueCount > 1 ? 's' : ''}` : '',
                              scen || '',
                            ].filter(Boolean)
                            return (
                              <div
                                key={s.id}
                                className={`file-row ${isActive ? 'selected' : ''}`}
                              >
                                <div style={{ flex: 1, minWidth: 0 }}>
                                  {isRenaming ? (
                                    <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                                      <input
                                        aria-label="Rename audio file"
                                        className="input-field"
                                        style={{ padding: '5px 9px', fontSize: 13, maxWidth: 340 }}
                                        value={renameDraft}
                                        onChange={(e) => setRenameDraft(e.target.value)}
                                        onKeyDown={(e) => {
                                          if (e.key === 'Enter') handleRenameSession(s.id, renameDraft)
                                          if (e.key === 'Escape') { setRenamingId(null); setRenameDraft('') }
                                        }}
                                        autoFocus
                                      />
                                      <button className="primary-btn" style={{ padding: '5px 10px', fontSize: 12 }} onClick={() => handleRenameSession(s.id, renameDraft)}>
                                        <Check size={13} /> Save
                                      </button>
                                      <button className="secondary-btn" style={{ padding: '5px 9px', fontSize: 12 }} onClick={() => { setRenamingId(null); setRenameDraft('') }}>
                                        <X size={13} /> Cancel
                                      </button>
                                    </div>
                                  ) : (
                                    <>
                                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                                        <span style={{ fontWeight: 600, color: 'var(--ink)' }}>{s.filename}</span>
                                        <span className="meta-line mono">#{s.id}</span>
                                      </div>
                                      <div className="meta-line" style={{ marginTop: 2 }}>
                                        {metaParts.join(' · ')}
                                      </div>
                                      {s.summary && (
                                        <div className="muted" style={{ fontSize: 12, marginTop: 3, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                          {s.summary}
                                        </div>
                                      )}
                                    </>
                                  )}
                                </div>
                                {!isRenaming && (
                                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', flexShrink: 0 }}>
                                    <button
                                      className={s.has_audio ? 'primary-btn' : 'secondary-btn'}
                                      style={{ padding: '6px 11px', fontSize: 12 }}
                                      disabled={libraryBusyId === s.id}
                                      title={s.has_audio ? 'Open analysis and play saved audio waveform' : 'Open transcript and analysis (older log without stored WAV)'}
                                      onClick={() => openSessionById(s.id)}
                                    >
                                      <Play size={13} /> {libraryBusyId === s.id ? 'Loading...' : s.has_audio ? 'Open & Play' : 'Open Report'}
                                    </button>
                                    <button
                                      className="secondary-btn"
                                      style={{ padding: '6px 10px', fontSize: 12 }}
                                      onClick={() => { setActiveSessionId(s.id); setTab('agent') }}
                                    >
                                      <Bot size={13} /> Ask Copilot
                                    </button>
                                    <button
                                      className="secondary-btn"
                                      style={{ padding: '6px 9px', fontSize: 12 }}
                                      aria-label={`Rename ${s.filename}`}
                                      onClick={() => { setRenamingId(s.id); setRenameDraft(s.filename) }}
                                    >
                                      <Edit3 size={13} /> Rename
                                    </button>
                                    <button
                                      className="danger-outline-btn"
                                      style={{ padding: '6px 10px', fontSize: 12 }}
                                      aria-label={`Delete ${s.filename}`}
                                      disabled={libraryBusyId === s.id}
                                      onClick={() => handleDeleteSession(s.id)}
                                    >
                                      <Trash2 size={13} /> Delete
                                    </button>
                                  </div>
                                )}
                              </div>
                            )
                          })}
                        </div>
                      )}
                    </section>
                  </>
                ) : (
                  <ResultsView
                    data={result}
                    audioUrl={audioUrl}
                    seekTo={seekTo}
                    onSeek={(t) => setSeekTo((prev) => ({ time: t, seq: (prev?.seq || 0) + 1 }))}
                    onOpenSimilar={(sid) => openSessionById(sid)}
                    onAskCopilot={() => {
                      if (result.session_id) setActiveSessionId(result.session_id)
                      setTab('agent')
                    }}
                    onRename={async (newName) => {
                      if (result.session_id) await handleRenameSession(result.session_id, newName)
                    }}
                    onDelete={async () => {
                      if (result.session_id) {
                        await handleDeleteSession(result.session_id)
                        setFile(null)
                        setAudioUrl('')
                      }
                    }}
                    onBack={() => { setResult(null); setFile(null); setAudioUrl(''); reloadMeta() }}
                  />
                )}
              </motion.div>
            )}

            {tab === 'authenticator' && (
              <motion.div key="authenticator" {...pageTransition}>
                <VoiceAuthenticatorView />
              </motion.div>
            )}
            {tab === 'watch' && (
              <motion.div key="watch" {...pageTransition}>
                <WatchView
                  onAlertLogged={() => reloadMeta()}
                  onSessionSaved={(sid) => {
                    setActiveSessionId(sid)
                    reloadMeta()
                  }}
                />
              </motion.div>
            )}
            {tab === 'agent' && (
              <motion.div key="agent" {...pageTransition}>
                <AgentView
                  sessions={sessions}
                  activeSessionId={activeSessionId}
                  onSelectSessionId={setActiveSessionId}
                  onOpenInStudio={(sid) => openSessionById(sid)}
                  onDeleteSession={(sid) => handleDeleteSession(sid)}
                />
              </motion.div>
            )}
            {tab === 'guide' && (
              <motion.div key="guide" {...pageTransition}>
                <AccessibilityGuideView onNavigate={(t) => { setTab(t); setError('') }} />
              </motion.div>
            )}
          </AnimatePresence>
        </main>

        <AnimatePresence>
          {showSpecs && <EngineSpecsModal onClose={() => setShowSpecs(false)} />}
        </AnimatePresence>
      </div>
    </MotionConfig>
  )
}

function ResultsView({
  data,
  audioUrl,
  seekTo,
  onSeek,
  onOpenSimilar,
  onAskCopilot,
  onRename,
  onDelete,
  onBack,
}: {
  data: Analysis
  audioUrl: string
  seekTo: { time: number; seq: number } | null
  onSeek: (t: number) => void
  onOpenSimilar: (sessionId: number) => void
  onAskCopilot: () => void
  onRename: (newName: string) => Promise<void>
  onDelete: () => Promise<void>
  onBack: () => void
}) {
  const [showDsp, setShowDsp] = useState(false)
  const [playTime, setPlayTime] = useState(0)
  const [audioUnavailable, setAudioUnavailable] = useState(false)
  const [timelineFilter, setTimelineFilter] = useState<'all' | 'speech' | 'questions' | 'sounds'>('all')
  const [editingName, setEditingName] = useState(false)
  const [nameDraft, setNameDraft] = useState(data.filename)
  const [spotRec, setSpotRec] = useState(false)
  const [spotBusy, setSpotBusy] = useState(false)
  const [spotErr, setSpotErr] = useState('')
  const [spotMatches, setSpotMatches] = useState<DtwSpotMatch[] | null>(null)
  const spotRecRef = useRef<MediaRecorder | null>(null)
  const spotChunksRef = useRef<BlobPart[]>([])
  const spotStreamRef = useRef<MediaStream | null>(null)

  useEffect(() => {
    setPlayTime(0)
    setAudioUnavailable(false)
    setTimelineFilter('all')
    setSpotMatches(null)
    setSpotErr('')
    setEditingName(false)
    setNameDraft(data.filename)
  }, [data.session_id, data.filename])

  useEffect(() => () => spotStreamRef.current?.getTracks().forEach((t) => t.stop()), [])

  async function runSpotQuery(queryFile: File) {
    setSpotBusy(true)
    setSpotErr('')
    try {
      const res = await queryAudioByVoice(queryFile, Boolean(data.metrics?.denoised ?? true), data.session_id)
      setSpotMatches(res.matches)
    } catch (e: any) {
      setSpotErr(e.message || 'DTW query spotter requires an active analyzed clip.')
    } finally {
      setSpotBusy(false)
    }
  }

  async function toggleSpotMic() {
    if (spotRec) {
      spotRecRef.current?.stop()
      setSpotRec(false)
      return
    }
    setSpotErr('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: RAW_MIC_CONSTRAINTS })
      spotStreamRef.current = stream
      const rec = new MediaRecorder(stream)
      spotRecRef.current = rec
      spotChunksRef.current = []
      rec.ondataavailable = (e) => { if (e.data.size) spotChunksRef.current.push(e.data) }
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop())
        const blob = new Blob(spotChunksRef.current, { type: rec.mimeType || 'audio/webm' })
        if (!blob.size) return
        const wav = await blobToWavFile(blob, 'DTW Query', true)
        await runSpotQuery(wav)
      }
      rec.start()
      setSpotRec(true)
    } catch {
      setSpotErr('Microphone access needed to speak a search phrase.')
    }
  }

  const warnings: string[] = data.metrics?.warnings || []
  const actionItems: ActionItem[] = data.action_items || data.metrics?.action_items || []
  const scenario: MeetingScenario | undefined = data.meeting_scenario || data.metrics?.meeting_scenario
  const voiceAuth = data.voice_authenticity || data.metrics?.voice_authenticity
  const sceneHmm = data.metrics?.scene_hmm
  const prosodyHmm = data.metrics?.prosody_hmm
  const diag = data.metrics?.diagnostics
  const similar = data.similar_sessions || data.metrics?.similar_sessions || []
  const speechCount = data.timeline.filter((t) => t.category === 'speech').length
  const questionCount = data.timeline.filter((t) => t.category === 'speech' && t.is_question).length
  const soundCount = data.timeline.filter((t) => t.category === 'sound_event').length
  const filteredTimeline = data.timeline.filter((item) => {
    if (timelineFilter === 'speech') return item.category === 'speech'
    if (timelineFilter === 'questions') return item.category === 'speech' && Boolean(item.is_question)
    if (timelineFilter === 'sounds') return item.category === 'sound_event'
    return true
  })

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 16, gap: 12, flexWrap: 'wrap' }}>
        <div style={{ flex: 1, minWidth: 260 }}>
          {editingName ? (
            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap', marginBottom: 4 }}>
              <input
                aria-label="Edit recording filename"
                className="input-field"
                style={{ maxWidth: 360, padding: '6px 10px' }}
                value={nameDraft}
                onChange={(e) => setNameDraft(e.target.value)}
                onKeyDown={async (e) => {
                  if (e.key === 'Enter' && nameDraft.trim()) { await onRename(nameDraft); setEditingName(false) }
                  if (e.key === 'Escape') { setEditingName(false); setNameDraft(data.filename) }
                }}
                autoFocus
              />
              <button className="primary-btn" style={{ padding: '6px 10px', fontSize: 12 }} onClick={async () => { await onRename(nameDraft); setEditingName(false) }}>
                <Check size={13} /> Save
              </button>
              <button className="secondary-btn" style={{ padding: '6px 9px', fontSize: 12 }} onClick={() => { setEditingName(false); setNameDraft(data.filename) }}>
                <X size={13} />
              </button>
            </div>
          ) : (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <h2 style={{ margin: 0, fontSize: 19 }}>{data.filename}</h2>
              {data.session_id && (
                <button className="secondary-btn" style={{ padding: '3px 8px', fontSize: 11 }} onClick={() => { setNameDraft(data.filename); setEditingName(true) }}>
                  <Edit3 size={12} /> Rename
                </button>
              )}
            </div>
          )}
          <span className="muted mono">Log #{data.session_id ?? '—'} · {data.duration.toFixed(2)}s · {data.metrics?.model_architecture || 'ResNet-18'} · ASR: {data.metrics?.speech_source || 'live'}</span>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {data.session_id && (
            <button className="primary-btn" onClick={onAskCopilot}>
              <Bot size={14} /> Ask Copilot About This File
            </button>
          )}
          {data.session_id && (
            <button className="danger-outline-btn" onClick={onDelete} aria-label="Delete recording">
              <Trash2 size={14} /> Delete
            </button>
          )}
          <button className="secondary-btn" onClick={onBack}>← Back to Library</button>
        </div>
      </div>

      <div className="metric-strip">
        <div className="metric-cell"><small>Speech Turns</small><b>{data.speech_segments.length}</b></div>
        <div className="metric-cell"><small>Sound Events</small><b>{data.sound_events.length}</b></div>
        <div className="metric-cell"><small>SNR Gain</small><b>{data.metrics?.denoised ? `+${data.metrics?.snr_gain_db ?? 0} dB` : 'Off'}</b></div>
        <div className="metric-cell"><small>Mean Pitch (F0)</small><b>{data.metrics?.mean_f0_hz ? `${data.metrics.mean_f0_hz} Hz` : '—'}</b></div>
      </div>

      {warnings.length > 0 && <div className="notice-bar">{warnings.join(' ')}</div>}

      {voiceAuth && voiceAuth.verdict && (
        <section
          className={`panel ${voiceAuth.is_synthetic ? 'danger' : voiceAuth.authenticity_score >= 68 ? 'ok' : 'warn'}`}
        >
          <div className="row-between">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <ShieldCheck size={18} color={voiceAuth.is_synthetic ? 'var(--danger)' : voiceAuth.authenticity_score >= 68 ? 'var(--signal)' : 'var(--warning)'} />
              <div>
                <div style={{ fontWeight: 600, fontSize: 13.5, color: 'var(--ink)' }}>Voice Authenticity: {voiceAuth.verdict}</div>
                <div className="meta-line mono">
                  {voiceAuth.is_synthetic ? `AI Probability ${voiceAuth.ai_probability ?? (100 - voiceAuth.authenticity_score)}%` : `Human Match ${voiceAuth.authenticity_score}%`} · Jitter {voiceAuth.metrics?.jitter_percent}% · Shimmer {voiceAuth.metrics?.shimmer_db} dB
                </div>
              </div>
            </div>
            <span className={`tag ${voiceAuth.is_synthetic ? 'danger' : voiceAuth.authenticity_score >= 68 ? 'ok' : 'warn'}`}>
              {voiceAuth.is_synthetic ? 'AI Vocoder Signature' : 'Natural Human Vocal Tract'}
            </span>
          </div>
        </section>
      )}

      {(scenario?.scenario_label || data.summary) && (
        <section className="panel featured">
          <div className="panel-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <Briefcase size={18} color="var(--primary)" />
              <div>
                <div className="meta-line" style={{ fontSize: 11 }}>Overarching Corporate Meeting Scenario</div>
                <h2 style={{ margin: 0, fontSize: 17 }}>{scenario?.scenario_label || 'Meeting Summary'}</h2>
              </div>
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              {scenario?.meeting_mood && <span className="tag">{scenario.meeting_mood}</span>}
              {(scenario?.speaker_count ?? 0) > 0 && <span className="meta-line mono">{scenario?.speaker_count} Speaker{(scenario?.speaker_count ?? 0) > 1 ? 's' : ''}</span>}
              {(scenario?.question_count ?? 0) > 0 && <span className="tag accent"><HelpCircle size={11} /> {scenario?.question_count} Question{(scenario?.question_count ?? 0) > 1 ? 's' : ''} Flagged</span>}
            </div>
          </div>
          {data.summary && <p style={{ margin: '0 0 10px', fontSize: 13.5, lineHeight: 1.55, color: 'var(--ink)' }}>{data.summary}</p>}
          {(scenario?.active_cues?.length ?? 0) > 0 && (
            <div className="meta-line">
              {scenario?.active_cues?.join(' · ')}
            </div>
          )}
        </section>
      )}

      <section className="panel">
        <div className="panel-header">
          <div>
            <h3><ClipboardCheck size={16} style={{ verticalAlign: 'middle', marginRight: 7, color: 'var(--signal)' }} />Automated Action Items &amp; Spoken Commitments ({actionItems.length})</h3>
            <p className="muted" style={{ margin: '2px 0 0' }}>Tasks mapped to the responsible speaker, deliverable, and deadline. Click a timestamp to jump directly to the commitment.</p>
          </div>
        </div>
        {actionItems.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            No explicit spoken commitments detected in this recording. Say phrases like &ldquo;Speaker 3 will update GitHub tomorrow&rdquo; or &ldquo;I&apos;ll send the report by 5 PM&rdquo; to auto-assign tasks.
          </p>
        ) : (
          <table className="data-table">
            <thead>
              <tr><th>Owner</th><th>Deliverable Task</th><th>Deadline</th><th>Priority</th><th>Cue</th></tr>
            </thead>
            <tbody>
              {actionItems.map((a, idx) => (
                <tr key={idx}>
                  <td><span className="tag ok">{a.owner}</span></td>
                  <td><b>{a.task}</b>{a.source_quote ? <div className="muted" style={{ fontSize: 11 }}>&ldquo;{a.source_quote}&rdquo;</div> : null}</td>
                  <td><span className="sound-chip">{a.deadline}</span></td>
                  <td className="mono">{a.priority}</td>
                  <td>
                    <button className="secondary-btn" style={{ padding: '4px 9px', fontSize: 11 }} onClick={() => onSeek(a.timestamp_s || 0)}>
                      {(a.timestamp_s ?? 0).toFixed(1)}s ↗
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {audioUrl && !audioUnavailable ? (
        <section className="panel">
          <h3 style={{ marginBottom: 12 }}>Waveform Scrub Player</h3>
          <WavePlayer audioUrl={audioUrl} seekTo={seekTo} onTimeUpdate={setPlayTime} onError={() => setAudioUnavailable(true)} />
        </section>
      ) : data.session_id ? (
        <div className="notice-bar">
          {audioUnavailable
            ? 'Stored audio file could not be loaded from disk — showing full transcript and diagnostics below.'
            : 'Audio playback is not stored for this older/live log — full speaker captions, insights, and diagnostics are available below.'}
        </div>
      ) : null}

      <section className="panel">
        <div className="panel-header">
          <div>
            <h3>Chronological Meeting Captions, Emphasis &amp; Room Cues</h3>
            <p className="muted" style={{ margin: '2px 0 0' }}>Every sentence is annotated with a one-word acoustic emphasis tag, rising-pitch question detection, and workplace room sound alerts.</p>
          </div>
          <div className="export-bar">
            <Download size={14} color="var(--ink-dim)" />
            {['srt', 'vtt', 'json', 'csv', 'txt'].map((f) => (
              <button key={f} onClick={() => exportResult(f, data).catch(() => alert('Export failed'))}>
                .{f}
              </button>
            ))}
          </div>
        </div>
        {data.timeline.length > 0 && (
          <div className="filter-bar" role="group" aria-label="Filter timeline rows">
            {(
              [
                ['all', `All (${data.timeline.length})`],
                ['speech', `Speech (${speechCount})`],
                ['questions', `Questions (${questionCount})`],
                ['sounds', `Room Cues (${soundCount})`],
              ] as const
            ).map(([key, label]) => {
              const active = timelineFilter === key
              return (
                <button
                  key={key}
                  className={`filter-chip ${active ? 'active' : ''}`}
                  data-motion-pill="true"
                  onClick={() => setTimelineFilter(key)}
                >
                  {active && (
                    <motion.span
                      layoutId="timeline-filter-pill"
                      className="filter-active-pill"
                      transition={{ type: 'spring', stiffness: 520, damping: 38 }}
                    />
                  )}
                  {label}
                </button>
              )
            })}
          </div>
        )}
        {filteredTimeline.length === 0 ? (
          <p className="muted">
            {data.timeline.length === 0
              ? 'No speech or foreground events exceeded calibrated room thresholds.'
              : 'No items match the active timeline filter.'}
          </p>
        ) : (
          <div className="timeline">
            {filteredTimeline.map((item, idx) => {
              const spk = item.speaker || item.label || 'Speaker 1'
              const spkColor = spk.includes('2') ? 'var(--violet)' : spk.includes('3') ? 'var(--signal)' : 'var(--primary)'
              const isPlayingRow = Boolean(audioUrl && playTime > 0 && playTime >= item.start && playTime <= item.end)
              const empClass = item.emphasis_tag === 'Urgent' ? 'danger' : item.emphasis_tag === 'Emphatic' ? 'warn' : item.emphasis_tag === 'Assertive' ? 'accent' : ''
              return (
                <motion.button
                  key={item.id}
                  className={`timeline-row ${item.category} ${isPlayingRow ? 'playing' : ''}`}
                  initial={{ opacity: 0, y: 5 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.18, delay: idx < 12 ? idx * 0.015 : 0 }}
                  onClick={() => onSeek(item.start)}
                >
                  <span className="time">{item.start.toFixed(2)}s – {item.end.toFixed(2)}s</span>
                  <span className="actor" style={item.category === 'speech' ? { color: spkColor } : { color: 'var(--warning)' }}>
                    {item.category === 'speech' ? spk : item.label}
                  </span>
                  <span className="body">
                    <span style={{ color: 'var(--ink)' }}>{item.display_text}</span>
                    {item.category === 'speech' && (
                      <span style={{ display: 'inline-flex', gap: 6, flexWrap: 'wrap', marginLeft: 8, verticalAlign: 'middle' }}>
                        {item.emphasis_tag && item.emphasis_tag !== 'Neutral' && (
                          <span className={`tag ${empClass}`} style={{ fontSize: 10.5 }}>
                            {item.emphasis_tag}
                          </span>
                        )}
                        {item.is_question && (
                          <span className="tag accent" style={{ fontSize: 10.5 }}>
                            ? QUESTION{item.question_reason ? ` · ${item.question_reason}` : ''}
                          </span>
                        )}
                        {item.mean_f0_hz ? (
                          <span className="meta-line mono" style={{ fontSize: 10.5 }}>{item.mean_f0_hz} Hz · {item.speaking_rate_wps ?? 0} w/s</span>
                        ) : null}
                      </span>
                    )}
                    {item.category === 'sound_event' && item.workplace_cue && (
                      <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>{item.workplace_cue}</div>
                    )}
                  </span>
                  <span className="conf">{item.confidence != null ? `${(item.confidence * 100).toFixed(1)}%` : ''}</span>
                </motion.button>
              )
            })}
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h3>Query-by-Voice Acoustic Spotter (Subsequence DTW)</h3>
            <p className="muted" style={{ margin: '2px 0 0' }}>Speak a word, name, or sound to locate its closest acoustic MFCC matches inside this recording—works even without text matching.</p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button className={spotRec ? 'danger-btn' : 'primary-btn'} onClick={toggleSpotMic} disabled={spotBusy}>
              {spotRec ? <Square size={14} /> : <Mic size={14} />}
              {spotRec ? 'Stop & Spot' : spotBusy ? 'Warping MFCCs...' : 'Speak Query'}
            </button>
            <label className="secondary-btn">
              Upload Query
              <input type="file" accept="audio/*" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) runSpotQuery(f) }} />
            </label>
          </div>
        </div>
        {spotErr && <div className="notice-bar">{spotErr}</div>}
        {spotMatches && (
          spotMatches.length === 0 ? (
            <p className="muted">No distinct active matches found for that query.</p>
          ) : (
            spotMatches.map((m, i) => (
              <div key={i} className="list-card">
                <div>
                  <b>Window {m.start.toFixed(2)}s – {m.end.toFixed(2)}s</b>{' '}
                  <span className="tag ok mono">{m.similarity_pct}% MFCC similarity</span>
                  <div className="muted mono">Subsequence DTW cost: {m.normalized_distance}</div>
                </div>
                <button className="secondary-btn" onClick={() => onSeek(m.start)}>Jump to {m.start.toFixed(1)}s</button>
              </div>
            ))
          )
        )}
      </section>

      {(sceneHmm?.best_path?.length > 0 || prosodyHmm?.best_path?.length > 0) && (
        <section className="panel">
          {sceneHmm?.best_path?.length > 0 && (
            <div style={{ marginBottom: prosodyHmm?.best_path?.length > 0 ? 16 : 0 }}>
              <div className="panel-header" style={{ marginBottom: 8 }}>
                <div>
                  <h3>Acoustic Scene Flow (Markov Viterbi)</h3>
                  <p className="muted" style={{ margin: '2px 0 0' }}>Scene states per {sceneHmm.step_s}s window (log P = {sceneHmm.log_likelihood?.toFixed(2)}).</p>
                </div>
              </div>
              <div className="tag-row">
                {sceneHmm.best_path.map((st: string, i: number) => (
                  <span key={i} className={`tag mono ${st === 'Speech' ? 'ok' : st === 'SoundEvent' ? 'warn' : ''}`}>
                    {i * sceneHmm.step_s}s: {st}
                  </span>
                ))}
              </div>
            </div>
          )}
          {prosodyHmm?.best_path?.length > 0 && data.speech_segments.length > 0 && (
            <div>
              <div className="panel-header" style={{ marginBottom: 8 }}>
                <div>
                  <h3>Discourse &amp; Vocal Emphasis Flow (Prosody HMM)</h3>
                  <p className="muted" style={{ margin: '2px 0 0' }}>Decoded conversation states (Explanation, KeyEmphasis, QuestionPrompt, TurnPause) from F0 + RMS cues.</p>
                </div>
              </div>
              <div className="tag-row">
                {prosodyHmm.best_path.map((st: string, i: number) => (
                  <span key={i} className={`tag mono ${st === 'KeyEmphasis' ? 'warn' : st === 'QuestionPrompt' || st === 'Explanation' ? 'ok' : ''}`}>
                    {i * prosodyHmm.step_s}s: {st}
                  </span>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {similar.length > 0 && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>Acoustically Similar Past Recordings (DTW Match)</h3>
              <p className="muted" style={{ margin: '2px 0 0' }}>Ranked by MFCC Dynamic Time Warping distance against your audio logs.</p>
            </div>
          </div>
          {similar.map((m: any) => (
            <div key={m.session_id} className="list-card">
              <div>
                <b>{m.filename}</b> <span className="tag ok mono">{m.similarity_pct}% match</span>
                <div className="muted mono">Normalized DTW cost: {m.normalized_distance} · {m.created_at}</div>
              </div>
              <button className="secondary-btn" onClick={() => onOpenSimilar(m.session_id)}>Open Log</button>
            </div>
          ))}
        </section>
      )}

      {diag && (() => {
        const snrBefore = Number(diag.snr_before_db ?? 0)
        const snrAfter = Number(diag.snr_after_db ?? 0)
        const snrGain = Math.round((snrAfter - snrBefore) * 10) / 10
        const formants: number[] = (diag.lpc_formants_hz || []).slice(0, 3)
        const f1 = formants[0] ? Math.round(formants[0]) : null
        const f2 = formants[1] ? Math.round(formants[1]) : null
        const f3 = formants[2] ? Math.round(formants[2]) : null
        const f0Hz = Number(data.metrics?.mean_f0_hz || diag.f0_mean_hz || 0)
        const spkTotal = Math.max(data.speech_segments.length ? 1 : 0, scenario?.speaker_count || 0)
        const firstSp = data.speech_segments[0]
        const lastSp = data.speech_segments[data.speech_segments.length - 1]
        const activeSpan = firstSp && lastSp ? `${Number(firstSp.start).toFixed(1)}s–${Number(lastSp.end).toFixed(1)}s` : `0.0s–${data.duration.toFixed(1)}s`
        const waveMeaning = snrGain >= 3
          ? `Spectral subtraction improved clarity by +${snrGain} dB (${snrBefore} → ${snrAfter} dB). The blue trace stays flatter during pauses, showing steady room noise removed without clipping speech.`
          : `Clean recording (${snrAfter} dB SNR, ${snrGain >= 0 ? `+${snrGain}` : snrGain} dB delta). Both traces align closely because little steady noise needed filtering.`
        const stftMeaning = data.sound_events.length > 0
          ? `Gold harmonic bands (${activeSpan}) show speech pitch & vowels; ${data.sound_events.length} room sound event${data.sound_events.length > 1 ? 's' : ''} (${data.sound_events.map((e: any) => e.label).slice(0, 2).join(', ')}) appear as separate bursts.`
          : `Horizontal gold bands across ${activeSpan} show clear spoken harmonics fading into dark (-75 dB) silence between words.`
        const mfccMeaning = spkTotal > 1
          ? `Color shifts across c2–c13 track syllable acoustics across ${spkTotal} voices—consistent pattern differences between turns anchor speaker separation.`
          : `Vertical transitions track syllable and vowel changes from c2 upward; steady band structure reflects a single consistent speaker.`
        const lpcMeaning = f1 && f2
          ? `Formants at F1=${f1} Hz & F2=${f2} Hz${f3 ? `, F3=${f3} Hz` : ''} mark clear vocal-tract vowel peaks${f0Hz ? ` (~${f0Hz} Hz fundamental pitch)` : ''} over harmonic spikes.`
          : `The smooth blue curve traces overall mouth/throat vowel resonances over fine harmonic peaks.`

        return (
          <section className="panel">
            <div className="panel-header" style={{ marginBottom: showDsp ? 12 : 0 }}>
              <div>
                <h3><Activity size={15} style={{ verticalAlign: 'middle', marginRight: 6, color: 'var(--primary)' }} />Audio Signal &amp; Formant Diagnostics</h3>
                <p className="meta-line" style={{ margin: '2px 0 0' }}>
                  SNR: {snrBefore} dB → {snrAfter} dB ({snrGain >= 0 ? `+${snrGain}` : snrGain} dB) · Pitch: {f0Hz ? `${f0Hz} Hz` : '—'} · Formants: {formants.map((v) => Math.round(v)).join(', ') || '—'} Hz
                </p>
              </div>
              <button className="secondary-btn" onClick={() => setShowDsp((v) => !v)}>
                {showDsp ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                {showDsp ? 'Hide Plots' : 'Inspect Plots'}
              </button>
            </div>
            <AnimatePresence initial={false}>
              {showDsp && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                  style={{ overflow: 'hidden' }}
                >
                  <div className="notice-bar" style={{ marginBottom: 14, color: 'var(--ink)' }}>
                    <b>Plain-English Signal Summary:</b>{' '}
                    {snrGain >= 3 ? `Background noise reduced by +${snrGain} dB. ` : 'Clean capture. '}
                    {speechCount > 0 ? `${speechCount} speech turn${speechCount > 1 ? 's' : ''} (${activeSpan}${spkTotal > 1 ? `, ${spkTotal} speakers` : ''})` : 'No prominent speech'}
                    {soundCount > 0 ? ` with ${soundCount} isolated room cue${soundCount > 1 ? 's' : ''}.` : ' against quiet background.'}
                  </div>
                  <div className="grid-2">
                    <DualLineCanvas
                      primary={diag.waveform || []}
                      secondary={diag.waveform_denoised || []}
                      labelA="Raw Mic"
                      labelB="Denoised (Boll OLA)"
                      mode="waveform"
                      durationSec={diag.diag_duration_s || Math.min(data.duration, 6)}
                      subtitle="Time-domain loudness over seconds. Narrower blue line in pauses shows noise removed."
                      interpretation={waveMeaning}
                    />
                    <SpectrogramCanvas
                      matrix={diag.stft_matrix || []}
                      title="2D STFT Power Spectrogram (0–8 kHz)"
                      mode="stft"
                      durationSec={diag.diag_duration_s || Math.min(data.duration, 6)}
                      maxFreqHz={diag.nyquist_hz || 8000}
                      subtitle="Frequency brightness over time; dark regions are silence (-75 dB floor)."
                      interpretation={stftMeaning}
                    />
                    <SpectrogramCanvas
                      matrix={diag.mfcc || []}
                      title="13-MFCC Cepstral Profile"
                      mode="mfcc"
                      durationSec={diag.diag_duration_s || Math.min(data.duration, 6)}
                      subtitle="Vocal tract shape fingerprints (c1–c13) used by the AI to separate voices & match clips."
                      interpretation={mfccMeaning}
                    />
                    <DualLineCanvas
                      primary={diag.fft_mag_db || []}
                      secondary={diag.lpc_envelope_db || []}
                      labelA="Peak-Frame FFT Spectrum (dB)"
                      labelB="LPC Vocal-Tract Envelope (dB)"
                      mode="spectrum"
                      maxFreqHz={diag.nyquist_hz || 8000}
                      formantsHz={diag.lpc_formants_hz || []}
                      subtitle="Smooth blue resonance envelope over raw orange voice harmonics (F1–F3 vowel pins)."
                      interpretation={lpcMeaning}
                    />
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </section>
        )
      })()}
    </div>
  )
}
