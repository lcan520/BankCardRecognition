export type RecognitionMode = 'card' | 'digit'
export type DetectorMode = 'auto' | 'dl' | 'opencv'

export interface CandidateProb {
  digit: string
  confidence: number
}

export interface DigitResult {
  index: number
  digit: string
  rawDigit?: string
  autoCorrected?: boolean
  originalDigit?: string
  confidence: number
  top3: CandidateProb[]
  bbox: number[]
  cropImage: string
}

export interface CardIssuer {
  code: string
  name: string
  en: string
}

export interface RecognitionResponse {
  success: boolean
  mode: RecognitionMode
  detectorBackend?: 'dl_unet_fpn' | 'opencv_classic' | string
  modelRuntime?: 'onnxruntime' | 'tensorflow' | string | null
  detectorRuntime?: 'onnxruntime' | 'tensorflow' | string | null
  ttaEnabled?: boolean
  message?: string
  cardNumber: string
  rawCardNumber?: string
  autoCorrected?: boolean
  autoCorrectedIndices?: number[]
  formattedNumber: string
  luhnValid: boolean | null
  issuer: CardIssuer
  averageConfidence: number
  digitCount: number
  digits: DigitResult[]
  stripImage: string
  annotatedCardImage: string
  latencyMs: number
  isDemo?: boolean
}

export interface HealthResponse {
  status: string
  version: string
  modelLoaded: boolean
  modelPath: string | null
  modelRuntime?: string | null
  ttaEnabled?: boolean
  luhnAutocorrectEnabled?: boolean
  loadError?: string | null
  detectorLoaded?: boolean
  detectorPath?: string | null
  detectorBackend?: 'dl_unet_fpn' | 'opencv_classic' | string
  detectorRuntime?: string | null
  detectorLoadError?: string | null
}

export interface HistoryItem {
  id: string
  timestamp: number
  mode: RecognitionMode
  maskedNumber: string
  formattedNumber: string
  issuer: CardIssuer
  luhnValid: boolean | null
  averageConfidence: number
  digitCount: number
  isDemo: boolean
  detectorBackend?: string
  result?: RecognitionResponse
}
