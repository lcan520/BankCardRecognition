export type RecognitionMode = 'card' | 'digit'

export interface CandidateProb {
  digit: string
  confidence: number
}

export interface DigitResult {
  index: number
  digit: string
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
  message?: string
  cardNumber: string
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
  loadError?: string | null
}

export interface HistoryItem {
  id: string
  timestamp: number
  mode: RecognitionMode
  cardNumber: string
  formattedNumber: string
  issuer: CardIssuer
  luhnValid: boolean | null
  averageConfidence: number
  digitCount: number
  isDemo: boolean
  result: RecognitionResponse
}
