import { useEffect, useRef, useState } from 'react'
import WaveSurfer from 'wavesurfer.js'
import { Pause, Play, Volume2 } from 'lucide-react'

type Props = {
  audioUrl: string
  seekTo?: { time: number; seq: number } | null
  onTimeUpdate?: (time: number) => void
  onError?: () => void
}

const fmt = (s: number) => `${Math.floor(s / 60).toString().padStart(2, '0')}:${(s % 60).toFixed(1).padStart(4, '0')}`

function useDarkTheme(): boolean {
  const [isDark, setIsDark] = useState(() =>
    typeof document !== 'undefined' && document.documentElement.getAttribute('data-theme') === 'dark'
  )
  useEffect(() => {
    const el = document.documentElement
    const obs = new MutationObserver(() => setIsDark(el.getAttribute('data-theme') === 'dark'))
    obs.observe(el, { attributes: true, attributeFilter: ['data-theme'] })
    return () => obs.disconnect()
  }, [])
  return isDark
}

export function WavePlayer({ audioUrl, seekTo, onTimeUpdate, onError }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const wsRef = useRef<WaveSurfer | null>(null)
  const isDark = useDarkTheme()
  const [playing, setPlaying] = useState(false)
  const [current, setCurrent] = useState(0)
  const [duration, setDuration] = useState(0)

  useEffect(() => {
    if (!containerRef.current || !audioUrl) return
    const ws = WaveSurfer.create({
      container: containerRef.current,
      waveColor: isDark ? '#3f3f46' : '#cbd5e1',
      progressColor: isDark ? '#38bdf8' : '#0284c7',
      cursorColor: isDark ? '#fafafa' : '#0f172a',
      cursorWidth: 2,
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      height: 70,
      normalize: true,
    })
    ws.on('ready', () => setDuration(ws.getDuration()))
    ws.on('timeupdate', (t) => {
      setCurrent(t)
      onTimeUpdate?.(t)
    })
    ws.on('play', () => setPlaying(true))
    ws.on('pause', () => setPlaying(false))
    ws.on('finish', () => setPlaying(false))
    ws.on('error', () => {
      setPlaying(false)
      onError?.()
    })
    ws.load(audioUrl).catch(() => {})
    wsRef.current = ws
    return () => {
      ws.destroy()
      wsRef.current = null
      setPlaying(false)
    }
  }, [audioUrl])

  useEffect(() => {
    try {
      wsRef.current?.setOptions({
        waveColor: isDark ? '#3f3f46' : '#cbd5e1',
        progressColor: isDark ? '#38bdf8' : '#0284c7',
        cursorColor: isDark ? '#fafafa' : '#0f172a',
      })
    } catch { /* ignore */ }
  }, [isDark])

  useEffect(() => {
    if (seekTo && wsRef.current && duration > 0) {
      wsRef.current.setTime(Math.min(seekTo.time, duration))
      wsRef.current.play().catch(() => {})
    }
  }, [seekTo])

  return (
    <div className="wave-player wave-dock">
      <div className="wave-controls">
        <button className="primary-btn" onClick={() => wsRef.current?.playPause()}>
          {playing ? <Pause size={14} /> : <Play size={14} />}
          {playing ? 'Pause' : 'Play'}
        </button>
        <span className="wave-time mono">
          <Volume2 size={14} /> {fmt(current)} / {fmt(duration)}
        </span>
      </div>
      <div ref={containerRef} className="wavesurfer-box" />
    </div>
  )
}
