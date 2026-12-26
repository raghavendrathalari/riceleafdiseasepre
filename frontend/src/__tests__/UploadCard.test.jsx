import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeAll, describe, expect, it, vi } from 'vitest'
import UploadCard from '../components/UploadCard.jsx'
import ResultView from '../components/ResultView.jsx'

beforeAll(() => {
  URL.createObjectURL = vi.fn(() => 'blob:preview')
  URL.revokeObjectURL = vi.fn()
})

describe('UploadCard', () => {
  it('keeps Analyze disabled until a valid image is chosen, then calls onAnalyze', async () => {
    const onAnalyze = vi.fn()
    render(<UploadCard onAnalyze={onAnalyze} />)
    const button = screen.getByRole('button', { name: /analyze leaf/i })
    expect(button).toBeDisabled()
    const img = new File(['x'], 'leaf.png', { type: 'image/png' })
    await userEvent.upload(screen.getByTestId('file-input'), img)
    expect(screen.getByAltText(/selected rice leaf preview/i)).toBeInTheDocument()
    expect(button).toBeEnabled()
    await userEvent.click(button)
    expect(onAnalyze).toHaveBeenCalledWith(img)
  })

  it('shows an error for unsupported files', () => {
    render(<UploadCard onAnalyze={() => {}} />)
    fireEvent.change(screen.getByTestId('file-input'), { target: { files: [new File(['x'], 'notes.txt', { type: 'text/plain' })] } })
    expect(screen.getByRole('alert')).toHaveTextContent(/unsupported file type/i)
    expect(screen.getByRole('button', { name: /analyze leaf/i })).toBeDisabled()
  })
})

describe('ResultView', () => {
  const result = {
    predicted_class: 'Blast', confidence: 94.32, confidence_level: 'high', confidence_message: 'High-confidence prediction',
    top_predictions: [{ class: 'Blast', key: 'blast', confidence: 94.32 }, { class: 'Brown Spot', key: 'brown_spot', confidence: 3.41 }],
    model: 'RiceLeaf-LiteCNN', gradcam_image_base64: 'data:image/jpeg;base64,AAAA', original_image_url: null, warnings: [],
    disease_info: { name: 'Blast', cause_type: 'Fungal', causal_agent: 'x', description: 'desc', symptoms: ['s1'], leaf_characteristics: [], favorable_conditions: [], prevention: ['p1'], management: ['m1'] },
    disclaimer: 'General educational information only.',
  }
  it('renders prediction, top predictions, explanation and disease info', () => {
    render(<ResultView result={result} localPreview="blob:preview" />)
    expect(screen.getByText('94.32%', { selector: '.confidence-value' })).toBeInTheDocument()
    expect(screen.getByText('Brown Spot')).toBeInTheDocument()
    expect(screen.getByAltText(/grad-cam/i)).toBeInTheDocument()
    expect(screen.getByText(/disease information: blast/i)).toBeInTheDocument()
    expect(screen.getByText('RiceLeaf-LiteCNN')).toBeInTheDocument()
  })
})
