// All calls to the FastAPI backend live here, so URLs are defined in exactly one place.
export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

export class ApiError extends Error {
  constructor(message, status = 0, code = 'ERROR') {
    super(message)
    this.status = status
    this.code = code
  }
}

async function request(path, options) {
  let res
  try {
    res = await fetch(API_URL + path, options)
  } catch {
    throw new ApiError(`Cannot reach the server at ${API_URL}. Please make sure the backend is running.`, 0, 'NETWORK')
  }
  if (!res.ok) {
    let body = null
    try { body = await res.json() } catch { /* not JSON */ }
    throw new ApiError(body?.error?.message || `Request failed (${res.status}).`, res.status, body?.error?.code || 'HTTP_ERROR')
  }
  return res.json()
}

const json = (body) => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const api = {
  health: () => request('/health'),
  classes: (key) => request(`/classes${key ? `?model_key=${encodeURIComponent(key)}` : ''}`),
  models: () => request('/models'),
  selectModel: (model_key) => request('/models/select', json({ model_key })),
  modelMetrics: (key) => request(`/models/${encodeURIComponent(key)}/metrics`),
  comparison: () => request('/model-comparison'),
  history: (limit = 12, offset = 0) => request(`/history?limit=${limit}&offset=${offset}`),
  historyItem: (id) => request(`/history/${encodeURIComponent(id)}`),
  stats: () => request('/stats'),
  // Full result page = prediction + Grad-CAM, so the UI always calls /predict/explain
  predict: (file, model) => {
    const form = new FormData()
    form.append('file', file)
    if (model) form.append('model', model)
    return request('/predict/explain', { method: 'POST', body: form })
  },
}

/** Turn a backend-relative media/artifact path (or data URI) into a loadable URL. */
export const mediaUrl = (u) => (!u ? null : /^(https?:|data:)/.test(u) ? u : API_URL + u)
