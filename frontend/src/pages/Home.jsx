import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api.js'
import UploadCard from '../components/UploadCard.jsx'
import { ErrorBanner, ModelNotTrainedNotice, ModelSelect } from '../components/Common.jsx'

export default function Home() {
  const navigate = useNavigate()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [models, setModels] = useState([])
  const [selectedModel, setSelectedModel] = useState('')
  const [modelKey, setModelKey] = useState('')
  const [supportedClasses, setSupportedClasses] = useState([
    'Bacterial Leaf Blight', 'Blast', 'Brown Spot', 'Healthy', 'Leaf Smut', 'Sheath Blight', 'Tungro',
  ])
  const [ready, setReady] = useState(true)
  const [offline, setOffline] = useState(null)

  useEffect(() => {
    let alive = true
    api.models()
      .then((m) => {
        if (alive) {
          setModels(m.models)
          setSelectedModel(m.selected_model)
          setReady(m.models.some((x) => x.available))
        }
      })
      .catch((e) => { if (alive) setOffline(e) })
    return () => { alive = false }
  }, [])

  useEffect(() => {
    const key = modelKey || selectedModel
    if (!key) return
    let alive = true
    api.classes(key)
      .then((response) => { if (alive) setSupportedClasses(response.classes.map((item) => item.name)) })
      .catch((e) => { if (alive) setOffline(e) })
    return () => { alive = false }
  }, [modelKey, selectedModel])

  const analyze = async (file) => {
    setBusy(true); setError(null)
    try {
      const result = await api.predict(file, modelKey)
      navigate(result.id ? `/result/${result.id}` : '/result', { state: { result, preview: URL.createObjectURL(file) } })
    } catch (e) {
      setError(e)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="container page">
      <section className="hero hero-home">
        <div className="hero-copy">
          <p className="eyebrow"><span className="status-dot" /> Crop health, made clearer</p>
          <h1>Know your leaf.<br /><span>Protect your harvest.</span></h1>
          <p className="lead">A quick, explainable first look at rice leaf health. Upload a photo to explore likely rice-leaf conditions and the signs behind each result.</p>
          <div className="hero-proof">
            <span><strong>{supportedClasses.length}</strong> classes recognized</span>
            <span className="proof-divider" aria-hidden="true" />
            <span><strong>AI</strong> with visual explanations</span>
          </div>
        </div>
        <div className="hero-art" aria-hidden="true">
          <span className="art-orbit orbit-one" />
          <span className="art-orbit orbit-two" />
          <svg viewBox="0 0 240 290" role="presentation">
            <defs>
              <linearGradient id="leaf-fill" x1="0" x2="1" y1="0" y2="1">
                <stop offset="0" stopColor="#d5ed9c" />
                <stop offset="1" stopColor="#5b9c5b" />
              </linearGradient>
            </defs>
            <path d="M119 270C47 227 30 137 118 22c93 101 95 190 1 248Z" fill="url(#leaf-fill)" />
            <path d="M119 268C116 195 115 111 118 26M117 197 73 139m44 25 45-57m-46 111-50-41m51 14 50-48m-50 105-37-30m37 8 37-35" fill="none" stroke="#edf5ce" strokeLinecap="round" strokeWidth="4" opacity=".78" />
            <circle cx="157" cy="142" r="7" fill="#b96942" opacity=".75" />
            <circle cx="87" cy="194" r="5" fill="#b96942" opacity=".75" />
            <circle cx="145" cy="211" r="4" fill="#b96942" opacity=".75" />
          </svg>
          <div className="art-caption"><span className="caption-pulse" /> Plant insights, rooted in science</div>
        </div>
      </section>
      <div className="home-grid">
        <div>
          <div className="section-intro">
            <span className="step-index">01</span>
            <div><h2>Start with a photo</h2><p className="muted">A clear close-up gives the model the best chance to help.</p></div>
          </div>
          {offline && <ErrorBanner error={offline} />}
          {!offline && !ready && <ModelNotTrainedNotice />}
          <UploadCard
            onAnalyze={analyze} busy={busy} disabled={!!offline || !ready}
            extra={<ModelSelect models={models} value={modelKey} onChange={setModelKey} disabled={busy} />}
          />
          <ErrorBanner error={error} />
        </div>
        <aside className="card how">
          <p className="eyebrow">Your field guide</p>
          <h2>From image to insight</h2>
          <p className="muted">A simple, transparent process designed to help you make sense of what you see.</p>
          <ol className="steps">
            <li><span className="step-number">1</span><span><strong>Upload</strong><small>A well-lit photo of one leaf.</small></span></li>
            <li><span className="step-number">2</span><span><strong>Analyze</strong><small>AI compares visual disease patterns.</small></span></li>
            <li><span className="step-number">3</span><span><strong>Understand</strong><small>See confidence, heatmap and guidance.</small></span></li>
          </ol>
          <div className="coverage-block">
            <h3>Conditions covered <span>{String(supportedClasses.length).padStart(2, '0')}</span></h3>
            <p className="chips">
              {supportedClasses.map((d) => <span key={d} className="chip">{d}</span>)}
            </p>
          </div>
          <p className="field-note"><span aria-hidden="true">✳</span> An educational aid—not a replacement for a local agricultural expert.</p>
        </aside>
      </div>
    </div>
  )
}
