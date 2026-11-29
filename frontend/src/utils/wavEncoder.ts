/**
 * Decodes browser-recorded audio blobs (WebM/Ogg/MP4) using Web Audio API and
 * resamples to 16 kHz Mono 16-bit PCM WAV so live microphone recordings & watch
 * chunks run reliably without format conversion errors.
 */

export const RAW_MIC_CONSTRAINTS: MediaTrackConstraints = {
  echoCancellation: false,
  noiseSuppression: false,
  autoGainControl: true,
  channelCount: 1,
}

export function startContinuousPcmMonitor(
  stream: MediaStream,
  chunkMs: number,
  onChunk: (file: File) => void,
): () => void {
  const AudioCtx = window.AudioContext || (window as any).webkitAudioContext
  const ctx = new AudioCtx()
  const source = ctx.createMediaStreamSource(stream)
  const processor = ctx.createScriptProcessor(4096, 1, 1)
  const silentGain = ctx.createGain()
  silentGain.gain.value = 0

  const nativeSr = ctx.sampleRate
  const warmupSamples = Math.round(nativeSr * 0.25) // skip initial hardware switch-on transient
  const minChunkSamples = Math.max(1600, Math.round((nativeSr * Math.min(chunkMs, 2600)) / 1000))
  const maxChunkSamples = Math.max(minChunkSamples, Math.round((nativeSr * 7000) / 1000))
  const silenceHangMs = 680
  let skipped = 0
  let chunks: Float32Array[] = []
  let buffered = 0
  let silentMs = 0
  let sawSpeech = false
  let ambientFloor = 0.008
  let stopped = false

  const flushChunk = () => {
    if (buffered < Math.round(nativeSr * 0.6)) return
    const merged = new Float32Array(buffered)
    let pos = 0
    for (const c of chunks) {
      merged.set(c, pos)
      pos += c.length
    }
    chunks = []
    buffered = 0
    silentMs = 0
    sawSpeech = false
    const resampled = resampleSinc(merged, nativeSr, 16000)
    const wavBytes = encodePcm16Wav(resampled, 16000)
    onChunk(new File([wavBytes], `watch-${Date.now()}.wav`, { type: 'audio/wav' }))
  }

  processor.onaudioprocess = (ev) => {
    if (stopped) return
    const input = ev.inputBuffer.getChannelData(0)
    let slice: Float32Array = input
    if (skipped < warmupSamples) {
      const needSkip = Math.min(input.length, warmupSamples - skipped)
      skipped += needSkip
      if (needSkip >= input.length) return
      slice = new Float32Array(input.subarray(needSkip))
    } else {
      slice = new Float32Array(input)
    }

    let sumSq = 0
    for (let i = 0; i < slice.length; i++) sumSq += slice[i] * slice[i]
    const blockRms = Math.sqrt(sumSq / Math.max(1, slice.length))
    const blockMs = (slice.length / nativeSr) * 1000

    // Track quiet room baseline conservatively so quiet conversational turns remain active
    if (blockRms < ambientFloor * 1.45) {
      ambientFloor = ambientFloor * 0.92 + blockRms * 0.08
    }
    const voiceThresh = Math.max(0.009, ambientFloor * 2.4)
    if (blockRms >= voiceThresh) {
      sawSpeech = true
      silentMs = 0
    } else {
      silentMs += blockMs
    }

    chunks.push(slice)
    buffered += slice.length

    // Wait up to 7.0s for a >=680ms natural pause while speaking instead of chopping mid-clause
    const hitMaxCeiling = buffered >= maxChunkSamples
    const hitNaturalPause = buffered >= minChunkSamples && silentMs >= silenceHangMs
    const hitIdleFlush = buffered >= Math.round((nativeSr * chunkMs) / 1000) && !sawSpeech
    if (hitMaxCeiling || hitNaturalPause || hitIdleFlush) {
      flushChunk()
    }
  }

  source.connect(processor)
  processor.connect(silentGain)
  silentGain.connect(ctx.destination)

  return () => {
    stopped = true
    try { processor.disconnect() } catch {}
    try { source.disconnect() } catch {}
    try { silentGain.disconnect() } catch {}
    ctx.close().catch(() => {})
  }
}

function resampleSinc(samples: Float32Array, origSr: number, targetSr: number): Float32Array {
  if (origSr === targetSr || samples.length < 2) return samples
  const outLen = Math.max(1, Math.round((samples.length * targetSr) / origSr))
  const out = new Float32Array(outLen)
  const ratio = origSr / targetSr
  if (origSr <= targetSr) {
    const linRatio = (samples.length - 1) / Math.max(1, outLen - 1)
    for (let i = 0; i < outLen; i++) {
      const srcIdx = i * linRatio
      const lo = Math.floor(srcIdx)
      const hi = Math.min(samples.length - 1, lo + 1)
      const frac = srcIdx - lo
      out[i] = samples[lo] * (1 - frac) + samples[hi] * frac
    }
    return out
  }
  // Windowed-sinc anti-aliasing low-pass FIR decimator (prevents 8–24 kHz sibilant aliasing)
  const scale = targetSr / origSr
  const fc = 0.45 * scale
  const half = Math.max(8, Math.round(6 / scale))
  for (let i = 0; i < outLen; i++) {
    const center = i * ratio
    const j0 = Math.max(0, Math.floor(center - half))
    const j1 = Math.min(samples.length - 1, Math.ceil(center + half))
    let sum = 0
    let wSum = 0
    for (let j = j0; j <= j1; j++) {
      const dx = j - center
      const sinc = Math.abs(dx) < 1e-6 ? 1 : Math.sin(2 * Math.PI * fc * dx) / (2 * Math.PI * fc * dx)
      const hann = 0.5 * (1 + Math.cos((Math.PI * dx) / (half + 1)))
      const w = sinc * hann
      sum += samples[j] * w
      wSum += w
    }
    out[i] = wSum > 0 ? sum / wSum : samples[Math.min(samples.length - 1, Math.round(center))]
  }
  return out
}

export async function blobToWavFile(blob: Blob, baseName = 'mic-recording', exactName = false): Promise<File> {
  const arrayBuf = await blob.arrayBuffer()
  const AudioCtx = window.AudioContext || (window as any).webkitAudioContext
  const ctx = new AudioCtx()
  try {
    const decoded = await ctx.decodeAudioData(arrayBuf)
    const targetSr = 16000
    const duration = decoded.duration || (decoded.length / decoded.sampleRate)
    const targetLen = Math.max(1, Math.round(duration * targetSr))
    const offline = new OfflineAudioContext(1, targetLen, targetSr)
    const src = offline.createBufferSource()
    src.buffer = decoded
    src.connect(offline.destination)
    src.start(0)
    const rendered = await offline.startRendering()
    const mono = rendered.getChannelData(0)
    // Trim soft mouse-click switch transient at very start/end (smooth fade over 15ms/35ms)
    const fadeInN = Math.min(Math.floor(targetSr * 0.015), Math.floor(mono.length * 0.1))
    for (let i = 0; i < fadeInN; i++) mono[i] *= i / fadeInN
    const fadeOutN = Math.min(Math.floor(targetSr * 0.035), Math.floor(mono.length * 0.1))
    for (let i = 0; i < fadeOutN; i++) mono[mono.length - 1 - i] *= i / fadeOutN
    // Soft boost faint microphone signals so VAD and speech recognition receive optimal level
    let maxAbs = 0
    for (let i = 0; i < mono.length; i++) {
      const a = Math.abs(mono[i])
      if (a > maxAbs) maxAbs = a
    }
    if (maxAbs > 0.001 && maxAbs < 0.25) {
      const boost = Math.min(2.2, 0.50 / maxAbs)
      for (let i = 0; i < mono.length; i++) {
        mono[i] = mono[i] * boost
      }
    }
    const wavBytes = encodePcm16Wav(mono, targetSr)
    const outName = exactName ? (baseName.endsWith('.wav') ? baseName : `${baseName}.wav`) : `${baseName}-${Date.now()}.wav`
    return new File([wavBytes], outName, { type: 'audio/wav' })
  } finally {
    await ctx.close().catch(() => {})
  }
}

function encodePcm16Wav(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const dataBytes = samples.length * 2
  const buf = new ArrayBuffer(44 + dataBytes)
  const view = new DataView(buf)

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i))
  }

  writeStr(0, 'RIFF')
  view.setUint32(4, 36 + dataBytes, true)
  writeStr(8, 'WAVE')
  writeStr(12, 'fmt ')
  view.setUint32(16, 16, true) // PCM chunk size
  view.setUint16(20, 1, true) // PCM format
  view.setUint16(22, 1, true) // Mono
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeStr(36, 'data')
  view.setUint32(40, dataBytes, true)

  let offset = 44
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true)
    offset += 2
  }
  return buf
}
