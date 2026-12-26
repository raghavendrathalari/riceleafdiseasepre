import { useEffect, useRef, useState } from 'react'
import { formatBytes, validateFile } from '../utils.js'

/**
 * Drag-and-drop / click-to-upload area with preview and an Analyze button.
 * Props: onAnalyze(file), busy, disabled, extra (node rendered above the button, e.g. model selector)
 */
export default function UploadCard({ onAnalyze, busy = false, disabled = false, extra = null }) {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [error, setError] = useState(null)
  const [dragging, setDragging] = useState(false)

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const choose = (f) => {
    const problem = validateFile(f)
    if (preview) URL.revokeObjectURL(preview)
    if (problem) {
      setFile(null); setPreview(null); setError(problem)
      return
    }
    setError(null); setFile(f); setPreview(URL.createObjectURL(f))
  }

  const clear = () => {
    if (preview) URL.revokeObjectURL(preview)
    setFile(null); setPreview(null); setError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  const onDrop = (e) => {
    e.preventDefault(); setDragging(false)
    if (e.dataTransfer.files?.[0]) choose(e.dataTransfer.files[0])
  }

  return (
    <div className="card upload-card">
      {!preview ? (
        <div
          className={`dropzone${dragging ? ' dragging' : ''}`}
          role="button"
          tabIndex={0}
          aria-label="Upload a rice leaf image. Drag and drop or press Enter to browse."
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inputRef.current?.click() } }}
          onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            <path d="M12 16V4m0 0L7 9m5-5 5 5" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" strokeLinecap="round" />
          </svg>
          <p className="dz-title">Drag &amp; drop a rice leaf photo here</p>
          <p className="muted">or click to browse · JPG, PNG, BMP, WEBP · up to 8 MB</p>
          <span className="btn secondary">Upload image</span>
        </div>
      ) : (
        <div className="preview">
          <img src={preview} alt="Selected rice leaf preview" />
          <div className="preview-meta">
            <strong title={file.name}>{file.name}</strong>
            <span className="muted">{formatBytes(file.size)}</span>
            <button type="button" className="btn ghost small" onClick={clear} disabled={busy}>Remove</button>
          </div>
        </div>
      )}
      <input
        ref={inputRef} type="file" hidden data-testid="file-input"
        accept="image/jpeg,image/png,image/bmp,image/webp"
        onChange={(e) => e.target.files?.[0] && choose(e.target.files[0])}
      />
      {error && <p className="alert error" role="alert">{error}</p>}
      {extra}
      <button className="btn primary block" disabled={!file || busy || disabled} onClick={() => onAnalyze(file)}>
        {busy ? (<><span className="spinner" aria-hidden="true" /> Analyzing…</>) : 'Analyze leaf'}
      </button>
      <p className="hint">Tip: use a sharp, well-lit close-up of one rice leaf. A separate image check screens for non-rice photos, but it can still make mistakes.</p>
    </div>
  )
}
