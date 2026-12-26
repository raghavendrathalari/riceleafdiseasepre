import { describe, expect, it } from 'vitest'
import { confidenceMeta, formatBytes, formatPct, formatRatioPct, validateFile } from '../utils.js'
import { mediaUrl } from '../api.js'

const file = (name, type, size = 1000) => new File([new Uint8Array(size)], name, { type })

describe('validateFile', () => {
  it('accepts a normal jpeg', () => expect(validateFile(file('leaf.jpg', 'image/jpeg'))).toBeNull())
  it('rejects non-images', () => expect(validateFile(file('notes.txt', 'text/plain'))).toMatch(/Unsupported/))
  it('rejects empty files', () => expect(validateFile(file('a.png', 'image/png', 0))).toMatch(/empty/))
  it('rejects files over 8 MB', () => expect(validateFile(file('a.png', 'image/png', 9 * 1024 * 1024))).toMatch(/too large/))
  it('rejects missing file', () => expect(validateFile(null)).toMatch(/choose/))
})

describe('formatters', () => {
  it('formats percentages', () => {
    expect(formatPct(94.321)).toBe('94.32%')
    expect(formatPct(null)).toBe('n/a')
    expect(formatRatioPct(0.5)).toBe('50.00%')
  })
  it('formats bytes', () => {
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(2048)).toBe('2.0 KB')
  })
  it('maps confidence levels', () => {
    expect(confidenceMeta('high').tone).toBe('good')
    expect(confidenceMeta('unknown').tone).toBe('bad')
  })
})

describe('mediaUrl', () => {
  it('prefixes backend-relative paths only', () => {
    expect(mediaUrl('/media/images/a.jpg')).toMatch(/\/media\/images\/a\.jpg$/)
    expect(mediaUrl('data:image/png;base64,AAA')).toBe('data:image/png;base64,AAA')
    expect(mediaUrl(null)).toBeNull()
  })
})
