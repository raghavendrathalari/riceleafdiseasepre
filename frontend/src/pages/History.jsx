import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, mediaUrl } from '../api.js'
import { ConfidenceBadge, ErrorBanner, Loading } from '../components/Common.jsx'
import { formatDate, formatPct } from '../utils.js'

const PAGE = 12

export default function History() {
  const [data, setData] = useState(null)
  const [offset, setOffset] = useState(0)
  const [error, setError] = useState(null)

  const load = useCallback(() => {
    setError(null)
    api.history(PAGE, offset).then(setData).catch(setError)
  }, [offset])
  useEffect(load, [load])

  return (
    <div className="container page">
      <div className="page-head">
        <div><p className="eyebrow">Your field notes</p><h1>Prediction history</h1><p className="lead page-lead">Every leaf you’ve analyzed, all in one place.</p></div>
        {data && <span className="count-pill"><span className="status-dot" /> {data.total} prediction{data.total === 1 ? '' : 's'}</span>}
      </div>
      <ErrorBanner error={error} onRetry={load} />
      {!data && !error && <Loading />}
      {data && data.items.length === 0 && (
        <div className="card empty"><span className="empty-icon" aria-hidden="true">⌕</span><h2>No field notes yet</h2><p className="muted">Your analysis history will appear here after your first scan.</p><Link className="btn" to="/">Analyze your first leaf <span aria-hidden="true">→</span></Link></div>
      )}
      {data && data.items.length > 0 && (
        <>
          <div className="card history-card">
            <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Image</th><th>Date / time</th><th>Prediction</th><th>Confidence</th><th>Model</th><th /></tr></thead>
              <tbody>
                {data.items.map((it) => (
                  <tr key={it.id}>
                    <td>{it.original_image_url ? <img className="thumb" src={mediaUrl(it.original_image_url)} alt={`Upload ${it.filename}`} loading="lazy" /> : <div className="thumb empty" />}</td>
                    <td>{formatDate(it.created_at)}<div className="muted small" title={it.filename}>{it.filename}</div></td>
                    <td><strong>{it.predicted_class}</strong></td>
                    <td>{formatPct(it.confidence)} <ConfidenceBadge level={it.confidence_level} /></td>
                    <td>{it.model}</td>
                    <td><Link className="btn ghost small" to={`/result/${it.id}`}>View details</Link></td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
          </div>
          <div className="row pager">
            <button className="btn secondary small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>← Newer</button>
            <span className="muted">Showing {offset + 1}–{Math.min(offset + PAGE, data.total)} of {data.total}</span>
            <button className="btn secondary small" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Older →</button>
          </div>
        </>
      )}
    </div>
  )
}
