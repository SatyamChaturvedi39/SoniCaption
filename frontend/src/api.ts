import type { AgentTurnResponse, AlertItem, Analysis, DtwSpotMatch, ReminderItem, SessionLog, SimilarSession } from './types'

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${API}${url}`, init)
  if (!r.ok) {
    const d = await r.json().catch(() => ({}))
    throw new Error(d.detail || `Request failed (${r.status})`)
  }
  return r.json()
}

export const getHealth = () => reqJson<any>('/api/health')

export async function analyzeAudio(
  file: File,
  opts: { denoise: boolean; sourceType?: string } = { denoise: true }
): Promise<Analysis> {
  const form = new FormData()
  form.append('file', file)
  form.append('denoise', String(opts.denoise))
  form.append('source_type', opts.sourceType || 'upload')
  form.append('model_source', 'resnet')
  form.append('save_log', 'true')
  return reqJson<Analysis>('/api/v1/audio/analyze', { method: 'POST', body: form })
}

export async function authenticateVoice(file: File, denoise = true): Promise<any> {
  const form = new FormData()
  form.append('file', file)
  form.append('denoise', String(denoise))
  return reqJson<any>('/api/v1/voice/authenticate', { method: 'POST', body: form })
}

export async function queryAudioByVoice(
  file: File,
  denoise = true,
  sessionId?: number | null,
): Promise<{ query_duration: number; target_filename?: string; matches: DtwSpotMatch[] }> {
  const form = new FormData()
  form.append('file', file)
  form.append('denoise', String(denoise))
  if (sessionId != null) form.append('session_id', String(sessionId))
  return reqJson<{ query_duration: number; target_filename?: string; matches: DtwSpotMatch[] }>('/api/v1/audio/query-dtw', { method: 'POST', body: form })
}

export async function sendAgentTurn(params: {
  file?: File | null
  text?: string
  denoise?: boolean
  history?: { role: string; text: string }[]
  sessionId?: number | null
}): Promise<AgentTurnResponse> {
  const form = new FormData()
  if (params.file) form.append('file', params.file)
  if (params.text) form.append('text', params.text)
  form.append('denoise', String(params.denoise ?? true))
  form.append('history_json', JSON.stringify(params.history || []))
  if (params.sessionId != null) form.append('session_id', String(params.sessionId))
  return reqJson<AgentTurnResponse>('/api/v1/agent/turn', { method: 'POST', body: form })
}

export async function sendWatchChunk(
  file: File,
  denoise = true,
  baselineRms = 0,
  modelSource: 'resnet' | 'hf-cnn' = 'resnet',
  transcribeSpeech = false,
  contextPrompt = '',
) {
  const form = new FormData()
  form.append('file', file)
  form.append('denoise', String(denoise))
  form.append('baseline_rms', String(baselineRms))
  form.append('model_source', modelSource)
  form.append('transcribe_speech', String(transcribeSpeech))
  if (contextPrompt.trim()) form.append('context_prompt', contextPrompt.trim())
  return reqJson<any>('/api/v1/watch/chunk', { method: 'POST', body: form })
}

export async function deriveLiveMeetingIntelligence(
  speechTurns: any[],
  soundEvents: any[],
): Promise<{ summary: string; meeting_scenario: any; action_items: any[]; provider: string }> {
  return reqJson<any>('/api/v1/meeting/live-intelligence', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ speech_turns: speechTurns, sound_events: soundEvents }),
  })
}

export const getSessions = (search = '') =>
  reqJson<{ sessions: SessionLog[] }>(`/api/v1/sessions?search=${encodeURIComponent(search)}`)

export const getSessionDetail = (sessionId: number) =>
  reqJson<Analysis>(`/api/v1/sessions/${sessionId}`)

export const getSessionAudioUrl = (sessionId: number) =>
  `${API}/api/v1/sessions/${sessionId}/audio`

export const renameSession = (sessionId: number, filename: string) =>
  reqJson<SessionLog>(`/api/v1/sessions/${sessionId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename }),
  })

export const saveLiveSession = (payload: { filename: string; speech_turns: any[]; sound_events: any[] }) =>
  reqJson<{ session_id: number; filename: string; meeting_scenario: any; action_items: any[] }>('/api/v1/sessions/save-live', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

export const getSimilarSessions = (sessionId: number) =>
  reqJson<{ matches: SimilarSession[] }>(`/api/v1/sessions/${sessionId}/similar`)

export const deleteSession = (id: number) =>
  reqJson<{ deleted: boolean }>(`/api/v1/sessions/${id}`, { method: 'DELETE' })

export const getReminders = () => reqJson<{ reminders: ReminderItem[] }>('/api/v1/reminders')

export const createReminder = (payload: { title: string; due_time?: string; priority?: string }) =>
  reqJson<ReminderItem>('/api/v1/reminders', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

export const toggleReminder = (id: number, status: 'pending' | 'completed') =>
  reqJson<ReminderItem>(`/api/v1/reminders/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status }),
  })

export const deleteReminder = (id: number) =>
  reqJson<{ deleted: boolean }>(`/api/v1/reminders/${id}`, { method: 'DELETE' })

export const getAlerts = () => reqJson<{ alerts: AlertItem[] }>('/api/v1/alerts')

export async function exportResult(fmt: string, data: any) {
  const r = await fetch(`${API}/api/v1/export/${fmt}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!r.ok) throw new Error('Export failed')
  const blob = await r.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `soniccaption.${fmt}`
  a.click()
  URL.revokeObjectURL(url)
}
