import { mediaUrl } from '../api.js'
import { formatDate, formatPct } from '../utils.js'
import { ConfidenceBadge } from './Common.jsx'

function List({ title, items }) {
  if (!items?.length) return null
  return (
    <div className="info-block">
      <h4>{title}</h4>
      <ul>{items.map((s, i) => <li key={i}>{s}</li>)}</ul>
    </div>
  )
}

export default function ResultView({ result, localPreview }) {
  const original = mediaUrl(result.original_image_url) || localPreview
  const gradcam = mediaUrl(result.gradcam_image_base64) || mediaUrl(result.gradcam_image_url)
  const info = result.disease_info

  return (
    <div className="result">
      <section className="card prediction prediction-hero wide">
        <div className="prediction-copy">
          <p className="eyebrow"><span className="status-dot" /> Analysis complete</p>
          <p className="result-label">Most likely match</p>
          <h2 className="disease-name">{result.predicted_class}</h2>
          <p className={`confidence-msg ${result.confidence_level}`}>{result.confidence_message}</p>
          <div className="confidence-row">
            <div>
              <p className="eyebrow">Model confidence</p>
              <p className="confidence-value">{formatPct(result.confidence)}</p>
            </div>
            <ConfidenceBadge level={result.confidence_level} />
          </div>
          <div className="bar" aria-hidden="true"><span style={{ width: `${Math.min(100, result.confidence)}%` }} /></div>
          <p className="meta">
            Analyzed with <strong>{result.model}</strong>
            {result.inference_time_ms != null && <> · {result.inference_time_ms} ms</>}
            {result.created_at && <> · {formatDate(result.created_at)}</>}
          </p>
        </div>
        <div className="prediction-image">
          {original ? <img src={original} alt="Original uploaded photo" /> : <div className="placeholder">Original image not stored</div>}
          <span className="image-caption">Your uploaded photo</span>
        </div>
      </section>

      <section className="card">
        <div className="card-heading"><div><p className="eyebrow">Model ranking</p><h3>Other likely matches</h3></div><span className="heading-mark" aria-hidden="true">↗</span></div>
        <ol className="top-list">
          {result.top_predictions.map((p, i) => (
            <li key={p.key}>
              <span className="rank">{i + 1}</span>
              <span className="top-name">{p.class}</span>
              <span className="top-bar" aria-hidden="true"><span style={{ width: `${Math.min(100, p.confidence)}%` }} /></span>
              <span className="top-val">{formatPct(p.confidence)}</span>
            </li>
          ))}
        </ol>
      </section>

      {result.warnings?.length > 0 && (
        <section className="alert warn" role="status">
          <ul className="plain">{result.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
        </section>
      )}

      <section className="card wide">
        <div className="card-heading"><div><p className="eyebrow">Look closer</p><h3>Why the model predicted this</h3></div><span className="heading-mark" aria-hidden="true">✳</span></div>
        <div className="xai">
          <figure>
            {original ? <img src={original} alt="Original uploaded photo" /> : <div className="placeholder">Original image not stored</div>}
            <figcaption>Original photo</figcaption>
          </figure>
          <figure>
            {gradcam ? <img src={gradcam} alt="Grad-CAM heat-map overlay" /> : <div className="placeholder">Grad-CAM not available for this result</div>}
            <figcaption>Grad-CAM explanation</figcaption>
          </figure>
        </div>
        <p className="muted">
          {result.explanation || "The highlighted regions represent areas that contributed strongly to the model's prediction."}{' '}
          Warm colours (red/yellow) mean stronger influence.
        </p>
      </section>

      {info && (
        <section className="card wide">
          <div className="card-heading"><div><p className="eyebrow">Learn & respond</p><h3>{info.key === 'healthy' ? 'Class information' : `Disease information: ${info.name}`}</h3></div><span className="heading-mark" aria-hidden="true">＋</span></div>
          <p className="chips"><span className="chip">{info.cause_type}</span><span className="chip subtle">{info.causal_agent}</span></p>
          <p>{info.description}</p>
          <div className="info-grid">
            <List title="Common symptoms" items={info.symptoms} />
            <List title="Visible leaf characteristics" items={info.leaf_characteristics} />
            <List title="Favourable conditions" items={info.favorable_conditions} />
            <List title="Prevention" items={info.prevention} />
            <List title="General management" items={info.management} />
          </div>
        </section>
      )}
      <p className="disclaimer wide">{result.disclaimer}</p>
    </div>
  )
}
