import { useEffect, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { api } from '../api.js'
import ResultView from '../components/ResultView.jsx'
import { ErrorBanner, Loading } from '../components/Common.jsx'

export default function Result() {
  const { id } = useParams()
  const { state } = useLocation()
  const fromState = state?.result && (!id || String(state.result.id) === id) ? state.result : null
  const [result, setResult] = useState(fromState)
  const [error, setError] = useState(null)
  const [loadedFromHistory, setLoadedFromHistory] = useState(false)

  useEffect(() => {
    if (fromState || !id) return
    let alive = true
    setResult(null); setError(null)
    api.historyItem(id).then((r) => {
      if (alive) {
        setResult(r)
        setLoadedFromHistory(true)
      }
    }).catch((e) => alive && setError(e))
    return () => { alive = false }
  }, [id, fromState])

  return (
    <div className="container page">
      <div className="page-head">
        <div><p className="eyebrow">Your crop health snapshot</p><h1>Analysis result</h1></div>
        <div className="row">
          <Link className="btn secondary" to="/">＋ Analyze another</Link>
          <Link className="btn ghost" to="/history">View history <span aria-hidden="true">↗</span></Link>
        </div>
      </div>
      <ErrorBanner error={error} />
      {loadedFromHistory && result && (
        <div className="alert warn" role="status">
          This is a saved result from an earlier analysis. To apply the current rice-leaf image check, upload the photo again.
        </div>
      )}
      {!result && !error && (id ? <Loading label="Loading result…" /> : <p className="muted">No result to show. Upload an image first.</p>)}
      {result && <ResultView result={result} localPreview={state?.preview} />}
    </div>
  )
}
