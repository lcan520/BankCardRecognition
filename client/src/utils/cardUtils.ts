import type { CardIssuer, DigitResult, RecognitionResponse } from '@/types/recognition'

export function cleanDigits(raw: string): string {
  return (raw || '').replace(/\D+/g, '')
}

export function luhnCheck(cardNumber: string): boolean {
  const digits = cleanDigits(cardNumber)
  if (digits.length < 12 || digits.length > 19) return false
  let total = 0
  for (let i = 0; i < digits.length; i++) {
    let n = digits.charCodeAt(digits.length - 1 - i) - 48
    if (i % 2 === 1) {
      n *= 2
      if (n > 9) n -= 9
    }
    total += n
  }
  return total % 10 === 0
}

export function formatCardNumber(cardNumber: string): string {
  const digits = cleanDigits(cardNumber)
  if (digits.length === 15 && (digits.startsWith('34') || digits.startsWith('37'))) {
    return `${digits.slice(0, 4)} ${digits.slice(4, 10)} ${digits.slice(10)}`
  }
  return digits.replace(/(.{4})/g, '$1 ').trim()
}

export function maskCardNumber(cardNumber: string): string {
  const digits = cleanDigits(cardNumber)
  if (digits.length <= 8) return formatCardNumber(digits)
  const masked = digits.slice(0, 4) + '*'.repeat(digits.length - 8) + digits.slice(-4)
  if (digits.length === 15 && (digits.startsWith('34') || digits.startsWith('37'))) {
    return `${masked.slice(0, 4)} ${masked.slice(4, 10)} ${masked.slice(10)}`
  }
  return masked.replace(/(.{4})/g, '$1 ').trim()
}

export function detectIssuer(cardNumber: string): CardIssuer {
  const digits = cleanDigits(cardNumber)
  if (!digits) return { code: 'unknown', name: '未识别发卡组织', en: 'Unknown' }
  if (digits.startsWith('62') || digits.startsWith('81')) {
    return { code: 'unionpay', name: '中国银联', en: 'UnionPay' }
  }
  if (digits.startsWith('4')) {
    return { code: 'visa', name: 'Visa', en: 'Visa' }
  }
  const p2 = Number(digits.slice(0, 2))
  const p4 = Number(digits.slice(0, 4))
  if ((digits.length >= 2 && p2 >= 51 && p2 <= 55) || (digits.length >= 4 && p4 >= 2221 && p4 <= 2720)) {
    return { code: 'mastercard', name: '万事达卡', en: 'Mastercard' }
  }
  if (digits.startsWith('34') || digits.startsWith('37')) {
    return { code: 'amex', name: '美国运通', en: 'American Express' }
  }
  if (digits.length >= 4 && p4 >= 3528 && p4 <= 3589) {
    return { code: 'jcb', name: 'JCB', en: 'JCB' }
  }
  return { code: 'other', name: '其他银行卡', en: 'Bank Card' }
}

export interface SampleCardPreset {
  id: string
  label: string
  subtitle: string
  number: string
  colors: [string, string]
  textColor: string
}

export const SAMPLE_CARDS: SampleCardPreset[] = [
  {
    id: 'unionpay-blue',
    label: '银联储蓄卡（19位）',
    subtitle: '浮雕蓝金卡面',
    number: '6222021001123456789',
    colors: ['#1D4ED8', '#0F766E'],
    textColor: '#F8FAFC'
  },
  {
    id: 'visa-gold',
    label: 'Visa 信用卡（16位）',
    subtitle: '拉丝流金卡面',
    number: '4532015112830366',
    colors: ['#B45309', '#D97706'],
    textColor: '#FFFBEB'
  },
  {
    id: 'master-slate',
    label: '万事达卡（16位）',
    subtitle: '深邃金属黑卡',
    number: '5412751234123456',
    colors: ['#1E293B', '#334155'],
    textColor: '#F1F5F9'
  }
]

export const SAMPLE_DIGITS = [
  { label: '数字 1', digit: '1', url: '/samples/digit_1.png' },
  { label: '数字 2', digit: '2', url: '/samples/digit_2.png' },
  { label: '数字 3', digit: '3', url: '/samples/digit_3.png' },
  { label: '数字 5', digit: '5', url: '/samples/digit_5.png' },
  { label: '数字 8', digit: '8', url: '/samples/digit_8.png' },
  { label: '数字 9', digit: '9', url: '/samples/digit_9.png' }
]

/** Render a realistic synthetic bank card image on Canvas so users can test immediately. */
export function renderSampleCardDataUrl(preset: SampleCardPreset): string {
  const canvas = document.createElement('canvas')
  canvas.width = 640
  canvas.height = 404
  const ctx = canvas.getContext('2d')
  if (!ctx) return ''

  const grad = ctx.createLinearGradient(0, 0, 640, 404)
  grad.addColorStop(0, preset.colors[0])
  grad.addColorStop(1, preset.colors[1])
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 640, 404)

  // Subtle decorative arcs
  ctx.fillStyle = 'rgba(255,255,255,0.08)'
  ctx.beginPath()
  ctx.arc(520, 70, 180, 0, Math.PI * 2)
  ctx.fill()
  ctx.beginPath()
  ctx.arc(110, 380, 150, 0, Math.PI * 2)
  ctx.fill()

  // Metallic EMV chip
  const chipGrad = ctx.createLinearGradient(54, 118, 128, 174)
  chipGrad.addColorStop(0, '#FDE68A')
  chipGrad.addColorStop(1, '#D97706')
  ctx.fillStyle = chipGrad
  ctx.beginPath()
  ctx.roundRect(54, 118, 74, 54, 10)
  ctx.fill()
  ctx.strokeStyle = 'rgba(120, 53, 15, 0.35)'
  ctx.lineWidth = 1.5
  ctx.strokeRect(72, 118, 38, 54)
  ctx.beginPath()
  ctx.moveTo(54, 145)
  ctx.lineTo(128, 145)
  ctx.stroke()

  // Bank label
  ctx.fillStyle = 'rgba(255,255,255,0.88)'
  ctx.font = '600 22px system-ui, -apple-system, sans-serif'
  ctx.fillText('DEMO BANK · SAMPLE', 54, 68)

  // Embossed card number
  const formatted = formatCardNumber(preset.number)
  ctx.font = '700 34px "JetBrains Mono", "Consolas", monospace'
  ctx.fillStyle = 'rgba(0,0,0,0.42)'
  ctx.fillText(formatted, 56, 254)
  ctx.fillStyle = preset.textColor
  ctx.fillText(formatted, 54, 252)

  // Footer labels
  ctx.fillStyle = 'rgba(255,255,255,0.72)'
  ctx.font = '500 15px system-ui, sans-serif'
  ctx.fillText('VALID THRU  12/29', 54, 342)
  ctx.fillText(detectIssuer(preset.number).en.toUpperCase(), 470, 342)

  return canvas.toDataURL('image/png')
}

function renderDigitCropTile(digit: string, bgColors: [string, string], textColor: string): string {
  const c = document.createElement('canvas')
  c.width = 64
  c.height = 64
  const ctx = c.getContext('2d')
  if (!ctx) return ''
  const g = ctx.createLinearGradient(0, 0, 64, 64)
  g.addColorStop(0, bgColors[0])
  g.addColorStop(1, bgColors[1])
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 64, 64)
  ctx.font = '700 44px "JetBrains Mono", "Consolas", monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillStyle = 'rgba(0,0,0,0.35)'
  ctx.fillText(digit, 34, 36)
  ctx.fillStyle = textColor
  ctx.fillText(digit, 32, 34)
  return c.toDataURL('image/png')
}

function renderStrip(digits: string[], bgColors: [string, string], textColor: string): string {
  const tile = 36
  const gap = 4
  const c = document.createElement('canvas')
  c.width = digits.length * tile + Math.max(0, digits.length - 1) * gap
  c.height = tile
  const ctx = c.getContext('2d')
  if (!ctx) return ''
  ctx.fillStyle = '#F1F5F9'
  ctx.fillRect(0, 0, c.width, c.height)
  digits.forEach((d, idx) => {
    const x = idx * (tile + gap)
    const g = ctx.createLinearGradient(x, 0, x + tile, tile)
    g.addColorStop(0, bgColors[0])
    g.addColorStop(1, bgColors[1])
    ctx.fillStyle = g
    ctx.fillRect(x, 0, tile, tile)
    ctx.font = '700 24px "JetBrains Mono", "Consolas", monospace'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillStyle = textColor
    ctx.fillText(d, x + tile / 2, tile / 2 + 1)
  })
  return c.toDataURL('image/png')
}

const CONFUSION_MAP: Record<string, [string, string]> = {
  '0': ['8', '6'],
  '1': ['7', '4'],
  '2': ['7', '3'],
  '3': ['8', '2'],
  '4': ['9', '1'],
  '5': ['6', '8'],
  '6': ['8', '5'],
  '7': ['1', '2'],
  '8': ['9', '3'],
  '9': ['8', '4']
}

/** Generate a realistic offline demo result so the UI is 100% interactive without a running backend. */
export function buildDemoCardResult(
  preset: SampleCardPreset,
  previewUrl: string
): RecognitionResponse {
  const chars = preset.number.split('')
  const digits: DigitResult[] = chars.map((d, idx) => {
    const isTricky = (d === '9' || d === '8') && idx === chars.length - 2
    const top1Conf = isTricky ? 0.782 : Number((0.92 + ((idx * 17) % 75) / 1000).toFixed(4))
    const alt = CONFUSION_MAP[d] ?? ['0', '1']
    const alt1Conf = Number(Math.min(1 - top1Conf, isTricky ? 0.165 : (1 - top1Conf) * 0.72).toFixed(4))
    const alt2Conf = Number(Math.max(0.001, 1 - top1Conf - alt1Conf).toFixed(4))
    return {
      index: idx,
      digit: d,
      originalDigit: d,
      confidence: top1Conf,
      top3: [
        { digit: d, confidence: top1Conf },
        { digit: alt[0], confidence: alt1Conf },
        { digit: alt[1], confidence: alt2Conf }
      ],
      bbox: [54 + idx * 28, 224, 24, 34],
      cropImage: renderDigitCropTile(d, preset.colors, preset.textColor)
    }
  })

  const avg = digits.reduce((s, x) => s + x.confidence, 0) / digits.length
  return {
    success: true,
    mode: 'card',
    cardNumber: preset.number,
    formattedNumber: formatCardNumber(preset.number),
    luhnValid: luhnCheck(preset.number),
    issuer: detectIssuer(preset.number),
    averageConfidence: Number(avg.toFixed(4)),
    digitCount: digits.length,
    digits,
    stripImage: renderStrip(chars, preset.colors, preset.textColor),
    annotatedCardImage: previewUrl,
    latencyMs: 38.4,
    isDemo: true
  }
}

export function buildDemoDigitResult(digit: string, imageUrl: string): RecognitionResponse {
  const alt = CONFUSION_MAP[digit] ?? ['0', '1']
  const c1 = 0.9642
  const c2 = 0.0241
  const c3 = 0.0117
  return {
    success: true,
    mode: 'digit',
    cardNumber: digit,
    formattedNumber: digit,
    luhnValid: null,
    issuer: { code: 'single', name: '单字符测试模式', en: 'Single Digit' },
    averageConfidence: c1,
    digitCount: 1,
    digits: [
      {
        index: 0,
        digit,
        originalDigit: digit,
        confidence: c1,
        top3: [
          { digit, confidence: c1 },
          { digit: alt[0], confidence: c2 },
          { digit: alt[1], confidence: c3 }
        ],
        bbox: [0, 0, 24, 24],
        cropImage: imageUrl
      }
    ],
    stripImage: imageUrl,
    annotatedCardImage: imageUrl,
    latencyMs: 11.2,
    isDemo: true
  }
}
