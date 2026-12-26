import { useCallback, useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, mediaUrl } from '../api.js'
import ConfusionMatrix from '../components/ConfusionMatrix.jsx'
import { ErrorBanner, Loading, ModelNotTrainedNotice } from '../components/Common.jsx'
import { formatRatioPct } from '../utils.js'

const COLORS = { accuracy: '#2f7d4f', precision: '#d9a441', recall: '#4a8fb8', f1: '#a5543b' }

function Stat({ label, value, sub }) {
  return (
    <div className="card stat">
      <p className="eyebrow">{label}</p>
      <p className="stat-value">{value ?? '—'}</p>
      {sub && <p className="muted small">{sub}</p>}
    </div>
  )
}

export default function Dashboard() {
  const [models, setModels] = useState(null)
  const [stats, setStats] = useState(null)
  const [statsError, setStatsError] = useState(null)
  const [comparison, setComparison] = useState(null)
  const [metrics, setMetrics] = useState(null)
  const [metricsMsg, setMetricsMsg] = useState(null)
  const [error, setError] = useState(null)
  const [switching, setSwitching] = useState(false)

  const load = useCallback(async () => {
    setError(null)
    try {
      const [m, c] = await Promise.all([api.models(), api.comparison()])
      setModels(m); setComparison(c)
    } catch (e) { setError(e); return }
    api.stats().then((s) => { setStats(s); setStatsError(null) }).catch(setStatsError)
  }, [])
  useEffect(() => { load() }, [load])

  const selectedKey = models?.selected_model
  const selected = models?.models.find((m) => m.key === selectedKey)

  useEffect(() => {
    if (!selected?.available) { setMetrics(null); return }
    let alive = true
    setMetricsMsg(null)
    api.modelMetrics(selectedKey).then((m) => alive && setMetrics(m)).catch((e) => { if (alive) { setMetrics(null); setMetricsMsg(e.message) } })
    return () => { alive = false }
  }, [selectedKey, selected?.available])

  const choose = async (key) => {
    setSwitching(true)
    try { setModels(await api.selectModel(key)) } catch (e) { setError(e) } finally { setSwitching(false) }
  }

  if (error && !models) return <div className="container page"><h1>Dashboard</h1><ErrorBanner error={error} onRetry={load} /></div>
  if (!models) return <div className="container page"><h1>Dashboard</h1><Loading /></div>

  const anyModel = models.models.some((m) => m.available)
  const test = metrics?.test
  const compRows = (comparison?.models || []).map((r) => ({
    name: r.model_name, Accuracy: r.test_accuracy, Precision: r.test_precision_macro, Recall: r.test_recall_macro, 'F1-score': r.test_f1_macro,
  }))
  const diseaseRows = Object.entries(stats?.predictions_by_disease || {}).map(([name, count]) => ({ name, count }))

  return (
    <div className="container page">
      <div className="page-head dashboard-head">
        <div><p className="eyebrow">Your insights at a glance</p><h1>Research dashboard</h1><p className="lead page-lead">Track predictions and compare the models behind them.</p></div>
        <span className="count-pill"><span className="status-dot" /> Model workspace</span>
      </div>
      <ErrorBanner error={error} />
      {!anyModel && <ModelNotTrainedNotice />}

      <div className="stats-grid">
        <Stat label="Total predictions" value={stats?.total_predictions} sub={statsError ? 'History unavailable' : null} />
        <Stat label="Most frequent prediction" value={stats?.most_frequent_disease || '—'} />
        <Stat label="Selected model" value={selected?.name} sub={selected?.available ? 'used for new predictions' : 'not trained'} />
        <Stat label="Best model (by metric)" value={comparison?.available ? comparison.best_model_name : '—'} sub={comparison?.metric} />
      </div>

      <section className="card">
        <div className="section-heading"><div><p className="eyebrow">Prediction engine</p><h2>Choose a model</h2></div><span className="muted small">Select a trained model to power new analyses</span></div>
        <p className="muted">The selected model is used for every new prediction unless another model is chosen on the upload page.</p>
        <div className="model-grid">
          {models.models.map((m) => (
            <button key={m.key} className={`model-tile${m.selected ? ' active' : ''}`} disabled={!m.available || switching} onClick={() => choose(m.key)} aria-pressed={m.selected}>
              <strong>{m.name}</strong>
              {m.available ? (
                <span className="muted small">
                  {m.parameters?.toLocaleString()} params{m.size_mb != null && ` · ${m.size_mb} MB`}{m.inference_ms != null && ` · ${m.inference_ms} ms`}
                </span>
              ) : <span className="muted small">Not trained yet</span>}
              {m.available && m.pretrained_weights === false && m.key !== 'litecnn' && <span className="small warn-text">trained without ImageNet weights</span>}
            </button>
          ))}
        </div>
      </section>

      <section className="card">
        <div className="section-heading"><div><p className="eyebrow">Held-out evaluation</p><h2>{selected?.name} performance</h2></div><span className="count-pill">Test set</span></div>
        <p className="notice">Values come from this project's own evaluation. They are not the results reported in the reference IEEE paper.</p>
        {metricsMsg && <p className="muted">{metricsMsg}</p>}
        {test ? (
          <>
            <div className="stats-grid">
              <Stat label="Accuracy" value={formatRatioPct(test.accuracy)} />
              <Stat label="Precision (macro)" value={formatRatioPct(test.precision_macro)} sub={`weighted ${formatRatioPct(test.precision_weighted)}`} />
              <Stat label="Recall (macro)" value={formatRatioPct(test.recall_macro)} sub={`weighted ${formatRatioPct(test.recall_weighted)}`} />
              <Stat label="F1-score (macro)" value={formatRatioPct(test.f1_macro)} sub={`weighted ${formatRatioPct(test.f1_weighted)}`} />
            </div>
            <h4>Confusion matrix</h4>
            <ConfusionMatrix matrix={test.confusion_matrix} classNames={test.class_names} />
            <h4>Per-class performance</h4>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead>
                <tbody>
                  {Object.entries(test.per_class).map(([c, v]) => (
                    <tr key={c}><td>{c.replace(/_/g, ' ')}</td><td>{formatRatioPct(v.precision)}</td><td>{formatRatioPct(v.recall)}</td><td>{formatRatioPct(v.f1)}</td><td>{v.support}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            {metrics.artifacts?.['training_curves.png'] && (
              <>
                <h4>Training curves</h4>
                <img className="curve" src={mediaUrl(metrics.artifacts['training_curves.png'])} alt="Training and validation accuracy and loss" />
              </>
            )}
          </>
        ) : !metricsMsg && selected?.available ? <Loading /> : null}
      </section>

      <section className="card">
        <div className="section-heading"><div><p className="eyebrow">Side-by-side</p><h2>Model comparison</h2></div></div>
        {!comparison?.available ? <p className="muted">{comparison?.message}</p> : (
          <>
            <p className="notice">{comparison.note}</p>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Val. acc.</th><th>Parameters</th><th>Size (MB)</th><th>Inference (ms)</th></tr></thead>
                <tbody>
                  {comparison.models.map((r) => (
                    <tr key={r.model_key} className={r.model_key === comparison.best_model_key ? 'best' : ''}>
                      <td><strong>{r.model_name}</strong>{r.model_key === comparison.best_model_key && <span className="badge good">best</span>}</td>
                      <td>{formatRatioPct(r.test_accuracy)}</td><td>{formatRatioPct(r.test_precision_macro)}</td>
                      <td>{formatRatioPct(r.test_recall_macro)}</td><td>{formatRatioPct(r.test_f1_macro)}</td>
                      <td>{formatRatioPct(r.val_accuracy)}</td><td>{r.parameters?.toLocaleString()}</td><td>{r.size_mb}</td><td>{r.inference_ms}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="chart">
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={compRows} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
                  <XAxis dataKey="name" stroke="var(--muted)" />
                  <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} stroke="var(--muted)" />
                  <Tooltip formatter={(v) => formatRatioPct(v)} contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)' }} />
                  <Legend />
                  <Bar dataKey="Accuracy" fill={COLORS.accuracy} />
                  <Bar dataKey="Precision" fill={COLORS.precision} />
                  <Bar dataKey="Recall" fill={COLORS.recall} />
                  <Bar dataKey="F1-score" fill={COLORS.f1} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </>
        )}
      </section>

      <section className="card">
        <div className="section-heading"><div><p className="eyebrow">Your history</p><h2>Predictions by class</h2></div></div>
        {diseaseRows.length ? (
          <div className="chart">
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={diseaseRows} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
                <XAxis dataKey="name" stroke="var(--muted)" />
                <YAxis allowDecimals={false} stroke="var(--muted)" />
                <Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)' }} />
                <Bar dataKey="count" name="Predictions" fill={COLORS.accuracy} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : <p className="muted">No predictions recorded yet.</p>}
      </section>
    </div>
  )
}
