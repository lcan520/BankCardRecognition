import type { DetectorMode, HealthResponse, RecognitionMode, RecognitionResponse } from '@/types/recognition'

export async function fetchHealth(): Promise<HealthResponse | null> {
  try {
    const controller = new AbortController()
    const timer = window.setTimeout(() => controller.abort(), 2500)
    const resp = await fetch('/api/health', { signal: controller.signal })
    window.clearTimeout(timer)
    if (!resp.ok) return null
    return (await resp.json()) as HealthResponse
  } catch {
    return null
  }
}

export async function recognizeImage(
  file: File,
  mode: RecognitionMode,
  detectorMode: DetectorMode = 'auto'
): Promise<RecognitionResponse> {
  const endpoint =
    mode === 'card'
      ? `/api/recognize/card?detector=${encodeURIComponent(detectorMode)}`
      : '/api/recognize/digit'
  const form = new FormData()
  form.append('file', file)

  const resp = await fetch(endpoint, {
    method: 'POST',
    body: form
  })

  if (!resp.ok) {
    let detail = `请求失败 (${resp.status})`
    try {
      const errBody = await resp.json()
      if (errBody?.detail) detail = String(errBody.detail)
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail)
  }

  const data = (await resp.json()) as RecognitionResponse
  if (!data.success) {
    throw new Error(data.message || '未检测到有效数字区域，请更换清晰图片重试。')
  }
  data.digits = data.digits.map((item) => ({
    ...item,
    originalDigit: item.digit
  }))
  return data
}
