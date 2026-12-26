import { confidenceMeta } from '../utils.js'

export function ErrorBanner({ error, onRetry }) {
  if (!error) return null
  return (
    <div className="alert error" role="alert">
      <span>{typeof error === 'string' ? error : error.message}</span>
      {onRetry && <button className="btn ghost small" onClick={onRetry}>Try again</button>}
    </div>
  )
}

export function Loading({ label = 'Loading…' }) {
  return <div className="loading" role="status"><span className="spinner" aria-hidden="true" /> {label}</div>
}

export function ConfidenceBadge({ level }) {
  const m = confidenceMeta(level)
  return <span className={`badge ${m.tone}`}>{m.label}</span>
}

export function ModelNotTrainedNotice() {
  return (
    <div className="alert warn" role="status">
      <div>
        <strong>Model not trained yet. Please train the model first.</strong>
        <div className="muted">
          Add the dataset and run <code>python -m ml.train</code> (see the README, “Training”). The app will pick up trained models automatically.
        </div>
      </div>
    </div>
  )
}

export function ModelSelect({ models, value, onChange, disabled }) {
  const available = (models || []).filter((m) => m.available)
  if (!available.length) return null
  return (
    <label className="field">
      <span>Model</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} disabled={disabled}>
        <option value="">Use selected model</option>
        {available.map((m) => <option key={m.key} value={m.key}>{m.name}{m.selected ? ' (selected)' : ''}</option>)}
      </select>
    </label>
  )
}
