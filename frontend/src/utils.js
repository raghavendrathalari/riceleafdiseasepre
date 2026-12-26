export const MAX_UPLOAD_MB = 8
export const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp']
export const ALLOWED_EXT = /\.(jpe?g|png|bmp|webp)$/i

/** Client-side pre-check (the server validates again). Returns an error string or null. */
export function validateFile(file) {
  if (!file) return 'Please choose an image first.'
  const okType = ALLOWED_TYPES.includes(file.type) || (!file.type && ALLOWED_EXT.test(file.name))
  if (!okType || !ALLOWED_EXT.test(file.name)) return 'Unsupported file type. Please upload a JPG, PNG, BMP or WEBP image.'
  if (file.size === 0) return 'The selected file is empty.'
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `The image is too large. The maximum size is ${MAX_UPLOAD_MB} MB.`
  return null
}

export const formatPct = (v, digits = 2) => (v == null || Number.isNaN(v) ? 'n/a' : `${Number(v).toFixed(digits)}%`)
export const formatRatioPct = (v, digits = 2) => (v == null ? 'n/a' : `${(v * 100).toFixed(digits)}%`)

export function formatBytes(n) {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / 1024 / 1024).toFixed(2)} MB`
}

export function formatDate(iso) {
  if (!iso) return ''
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export const CONFIDENCE = {
  high: { label: 'High confidence', tone: 'good' },
  moderate: { label: 'Moderate confidence', tone: 'warn' },
  low: { label: 'Low confidence', tone: 'bad' },
}
export const confidenceMeta = (level) => CONFIDENCE[level] || CONFIDENCE.low
