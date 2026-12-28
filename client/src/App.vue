<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import UploadDropzone from '@/components/UploadDropzone.vue'
import CardResultPanel from '@/components/CardResultPanel.vue'
import DigitBreakdown from '@/components/DigitBreakdown.vue'
import HistoryPanel from '@/components/HistoryPanel.vue'
import { fetchHealth, recognizeImage } from '@/api/recognition'
import type {
  DetectorMode,
  HealthResponse,
  HistoryItem,
  RecognitionMode,
  RecognitionResponse
} from '@/types/recognition'
import {
  buildDemoCardResult,
  buildDemoDigitResult,
  maskCardNumber,
  renderSampleCardDataUrl,
  SAMPLE_CARDS,
  type SampleCardPreset
} from '@/utils/cardUtils'

const HISTORY_STORAGE_KEY = 'bankcard_studio_history_v3_masked'

const mode = ref<RecognitionMode>('card')
const detectorMode = ref<DetectorMode>('auto')
const health = ref<HealthResponse | null>(null)
const forceDemoMode = ref(false)

const selectedFile = ref<File | null>(null)
const previewUrl = ref('')
const fileName = ref('')
const fileSizeLabel = ref('')
const activeSampleCard = ref<SampleCardPreset | null>(null)
const activeSampleDigit = ref<{ label: string; digit: string; url: string } | null>(null)

const loading = ref(false)
const errorMessage = ref('')
const toastMessage = ref('')
const result = ref<RecognitionResponse | null>(null)
const history = ref<HistoryItem[]>([])

const isBackendReady = computed(() => Boolean(health.value && health.value.modelLoaded))
const isDemoMode = computed(() => forceDemoMode.value || !isBackendReady.value)

function showToast(msg: string) {
  toastMessage.value = msg
  window.setTimeout(() => {
    if (toastMessage.value === msg) toastMessage.value = ''
  }, 2400)
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

async function checkBackend() {
  health.value = await fetchHealth()
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY)
    if (raw) history.value = JSON.parse(raw) as HistoryItem[]
  } catch {
    history.value = []
  }
}

function pushHistory(res: RecognitionResponse) {
  const masked = res.mode === 'card' ? maskCardNumber(res.cardNumber) : res.formattedNumber
  const item: HistoryItem = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    timestamp: Date.now(),
    mode: res.mode,
    maskedNumber: masked,
    formattedNumber: masked,
    issuer: res.issuer,
    luhnValid: res.luhnValid,
    averageConfidence: res.averageConfidence,
    digitCount: res.digitCount,
    isDemo: Boolean(res.isDemo),
    detectorBackend: res.detectorBackend,
    result: JSON.parse(JSON.stringify(res)) as RecognitionResponse
  }
  history.value = [item, ...history.value].slice(0, 12)
  try {
    // Privacy: only persist masked card metadata to localStorage (never full PAN or raw card images)
    const sanitized = history.value.map(({ result: _omit, ...safeMeta }) => safeMeta)
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(sanitized))
  } catch {
    // ignore storage quota errors
  }
}

function clearHistory() {
  history.value = []
  localStorage.removeItem(HISTORY_STORAGE_KEY)
}

function clearSelection() {
  if (previewUrl.value.startsWith('blob:')) URL.revokeObjectURL(previewUrl.value)
  selectedFile.value = null
  previewUrl.value = ''
  fileName.value = ''
  fileSizeLabel.value = ''
  activeSampleCard.value = null
  activeSampleDigit.value = null
  errorMessage.value = ''
}

function handleModeChange(nextMode: RecognitionMode) {
  mode.value = nextMode
  clearSelection()
}

function handleSelectFile(file: File) {
  clearSelection()
  selectedFile.value = file
  previewUrl.value = URL.createObjectURL(file)
  fileName.value = file.name
  fileSizeLabel.value = formatSize(file.size)
}

async function dataUrlToFile(dataUrl: string, filename: string): Promise<File> {
  const res = await fetch(dataUrl)
  const blob = await res.blob()
  return new File([blob], filename, { type: blob.type || 'image/png' })
}

async function handleSelectSampleCard(preset: SampleCardPreset) {
  clearSelection()
  mode.value = 'card'
  const url = renderSampleCardDataUrl(preset)
  previewUrl.value = url
  fileName.value = `${preset.id}.png`
  fileSizeLabel.value = '演示样例'
  activeSampleCard.value = preset
  selectedFile.value = await dataUrlToFile(url, `${preset.id}.png`)
  await runRecognize()
}

async function handleSelectSampleDigit(item: { label: string; digit: string; url: string }) {
  clearSelection()
  mode.value = 'digit'
  previewUrl.value = item.url
  fileName.value = `digit_${item.digit}.png`
  fileSizeLabel.value = '24×24 真实切片'
  activeSampleDigit.value = item
  const resp = await fetch(item.url)
  const blob = await resp.blob()
  selectedFile.value = new File([blob], `digit_${item.digit}.png`, { type: 'image/png' })
  await runRecognize()
}

async function runRecognize() {
  if (!previewUrl.value) return
  loading.value = true
  errorMessage.value = ''
  try {
    if (!isDemoMode.value && selectedFile.value) {
      const res = await recognizeImage(selectedFile.value, mode.value, detectorMode.value)
      result.value = res
      pushHistory(res)
      showToast(res.autoCorrected ? '识别完成（已启用 Luhn 自动纠偏）' : '识别完成')
    } else {
      await new Promise((r) => window.setTimeout(r, 280))
      let demoRes: RecognitionResponse
      if (mode.value === 'digit') {
        const d = activeSampleDigit.value?.digit ?? '8'
        demoRes = buildDemoDigitResult(d, previewUrl.value)
      } else {
        const preset = activeSampleCard.value ?? SAMPLE_CARDS[0]
        demoRes = buildDemoCardResult(preset, previewUrl.value)
      }
      result.value = demoRes
      pushHistory(demoRes)
      showToast(isBackendReady.value ? '演示模式识别完成' : '离线演示识别完成（启动后端后可自动切换实时推理）')
    }
  } catch (err) {
    errorMessage.value = err instanceof Error ? err.message : '识别请求失败，请检查后端服务状态。'
  } finally {
    loading.value = false
  }
}

function handleUpdateDigit(index: number, nextDigit: string) {
  if (!result.value || !result.value.digits[index]) return
  result.value.digits[index].digit = nextDigit
}

function handleResetEdits() {
  if (!result.value) return
  result.value.digits.forEach((d) => {
    if (d.originalDigit !== undefined) d.digit = d.originalDigit
  })
  showToast('已恢复模型原始识别结果')
}

function handleRestoreHistory(item: HistoryItem) {
  if (!item.result) return
  result.value = JSON.parse(JSON.stringify(item.result)) as RecognitionResponse
  showToast(`已载入历史记录：${item.maskedNumber}`)
}

onMounted(async () => {
  loadHistory()
  await checkBackend()
})
</script>

<template>
  <div class="app-shell">
    <!-- Top Header -->
    <header class="topbar">
      <div class="topbar-inner">
        <div class="brand">
          <div class="brand-logo" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="2.5" y="5" width="19" height="14" rx="2.5" />
              <path d="M2.5 9.5h19" />
              <path d="M6.5 14.5h5" />
            </svg>
          </div>
          <div>
            <div class="brand-name">BankCard Studio</div>
            <div class="brand-sub">TF 2.x / Keras 银行卡号智能识别工作台</div>
          </div>
        </div>

        <div class="topbar-actions">
          <span v-if="health && health.modelLoaded" class="pill pill-success">
            <span class="dot dot-green" /> 后端已连接 ·
            {{ health.detectorLoaded ? 'DL检测器 + v3模型' : 'v3模型' }}
            {{ health.modelRuntime === 'onnxruntime' ? '(ONNX)' : '(TF2)' }}
          </span>
          <span v-else-if="health && !health.modelLoaded" class="pill pill-warn" title="后端服务运行中，但未在 server/models/ 检测到 .onnx / .keras 权重">
            <span class="dot dot-amber" /> 后端在线 · 待放入模型权重
          </span>
          <span v-else class="pill pill-neutral" title="未检测到本地 FastAPI 后端（localhost:8000），已自动启用离线演示模式">
            <span class="dot dot-slate" /> 离线演示模式
          </span>

          <label v-if="isBackendReady && !forceDemoMode && mode === 'card'" class="detector-select-wrap">
            <span>检测引擎</span>
            <select v-model="detectorMode" class="detector-select" aria-label="选择卡号检测引擎">
              <option value="auto">自动 (DL 优先)</option>
              <option value="dl">仅 DL 检测器</option>
              <option value="opencv">仅 OpenCV</option>
            </select>
          </label>

          <button
            v-if="isBackendReady"
            type="button"
            class="btn btn-ghost btn-sm"
            @click="forceDemoMode = !forceDemoMode"
          >
            {{ forceDemoMode ? '切换至实时后端' : '切换演示模式' }}
          </button>
          <button type="button" class="btn btn-ghost btn-sm" @click="checkBackend">
            刷新状态
          </button>
        </div>
      </div>
    </header>

    <!-- Main Workbench -->
    <main class="workspace">
      <div class="workspace-grid">
        <!-- Left column -->
        <div class="col-left">
          <UploadDropzone
            :mode="mode"
            :preview-url="previewUrl"
            :file-name="fileName"
            :file-size-label="fileSizeLabel"
            :loading="loading"
            :is-demo-mode="isDemoMode"
            @update:mode="handleModeChange"
            @select-file="handleSelectFile"
            @select-sample-card="handleSelectSampleCard"
            @select-sample-digit="handleSelectSampleDigit"
            @recognize="runRecognize"
            @clear="clearSelection"
          />

          <div class="panel info-card">
            <h3 class="info-title">模型与检测器基准（v3_clean）</h3>
            <div class="kpi-grid">
              <div class="kpi">
                <span class="kpi-val mono">96.88%</span>
                <span class="kpi-label">零泄漏干净测试精度</span>
              </div>
              <div class="kpi">
                <span class="kpi-val mono">38,930</span>
                <span class="kpi-label">v3_clean ISO 样本</span>
              </div>
              <div class="kpi">
                <span class="kpi-val mono">DL + CNN</span>
                <span class="kpi-label">深度学习双阶段管线</span>
              </div>
            </div>
            <p class="info-foot">
              提示：实时推理需运行 <code>uvicorn app.main:app --port 8000</code> 并将 <code>best_model_v3_ensemble.keras</code> 与 <code>card_number_detector_v1.keras</code> 放入 <code>server/models/</code>。未启动后端时可直接点击内置样例体验完整工作流。
            </p>
          </div>
        </div>

        <!-- Right column -->
        <div class="col-right">
          <div v-if="errorMessage" class="alert-error" role="alert">
            <strong>识别未成功：</strong>{{ errorMessage }}
          </div>

          <template v-if="result">
            <CardResultPanel
              :result="result"
              @update-digit="handleUpdateDigit"
              @reset-edits="handleResetEdits"
              @copy-success="(val) => showToast(`已复制卡号：${val}`)"
            />
            <DigitBreakdown
              :result="result"
              @pick-candidate="handleUpdateDigit"
            />
          </template>

          <section v-else class="panel empty-stage">
            <div class="empty-badge pill pill-brand">Ready to Scan</div>
            <h2>上传银行卡照片，或点击左侧样例立即体验</h2>
            <p>
              系统将自动定位卡号区域、分割 24×24 单数字切片并输出逐位 Top-3 置信度；同时支持
              <strong>Luhn 校验位实时验证</strong>、<strong>银联 / Visa / 万事达发卡组织识别</strong>与<strong>人工逐位纠偏</strong>。
            </p>
            <div class="empty-quick">
              <button
                type="button"
                class="btn btn-primary"
                @click="handleSelectSampleCard(SAMPLE_CARDS[0])"
              >
                用演示银联卡试一下
              </button>
            </div>
          </section>

          <HistoryPanel
            :items="history"
            @select="handleRestoreHistory"
            @clear="clearHistory"
          />
        </div>
      </div>
    </main>

    <!-- Toast -->
    <Transition name="fade">
      <div v-if="toastMessage" class="toast" role="status">{{ toastMessage }}</div>
    </Transition>
  </div>
</template>

<style scoped>
.app-shell {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  background: rgba(255, 255, 255, 0.86);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
}

.topbar-inner {
  max-width: 1260px;
  margin: 0 auto;
  padding: 12px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
}

.brand-logo {
  width: 40px;
  height: 40px;
  border-radius: 11px;
  background: linear-gradient(135deg, #4f46e5, #2563eb);
  color: #ffffff;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 6px 14px rgba(79, 70, 229, 0.28);
}

.brand-name {
  font-size: 16px;
  font-weight: 800;
  letter-spacing: -0.01em;
}

.brand-sub {
  font-size: 12px;
  color: var(--text-muted);
}

.topbar-actions {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.detector-select-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-secondary);
  padding: 3px 8px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
}

.detector-select {
  border: none;
  background: transparent;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-primary);
  outline: none;
  cursor: pointer;
}

.dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
}

.dot-green {
  background: var(--success);
}

.dot-amber {
  background: var(--warn);
}

.dot-slate {
  background: var(--text-muted);
}

.workspace {
  flex: 1;
  max-width: 1260px;
  width: 100%;
  margin: 0 auto;
  padding: 24px;
}

.workspace-grid {
  display: grid;
  grid-template-columns: minmax(340px, 430px) minmax(0, 1fr);
  gap: 22px;
  align-items: start;
}

@media (max-width: 960px) {
  .workspace-grid {
    grid-template-columns: 1fr;
  }
}

.col-left,
.col-right {
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.info-card {
  padding: 18px 20px;
}

.info-title {
  margin: 0 0 12px;
  font-size: 14px;
  font-weight: 700;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
}

.kpi {
  padding: 10px 8px;
  border-radius: var(--radius-md);
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  text-align: center;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.kpi-val {
  font-size: 15px;
  font-weight: 800;
  color: var(--brand);
}

.kpi-label {
  font-size: 11px;
  color: var(--text-muted);
}

.info-foot {
  margin: 12px 0 0;
  font-size: 12px;
  line-height: 1.6;
  color: var(--text-muted);
}

.info-foot code {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--bg-hover);
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-primary);
}

.alert-error {
  padding: 14px 16px;
  border-radius: var(--radius-md);
  background: var(--danger-soft);
  border: 1px solid var(--danger-border);
  color: var(--danger);
  font-size: 13.5px;
}

.empty-stage {
  padding: 46px 32px;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 14px;
}

.empty-stage h2 {
  margin: 0;
  font-size: 20px;
  font-weight: 800;
}

.empty-stage p {
  margin: 0;
  max-width: 520px;
  font-size: 14px;
  line-height: 1.7;
  color: var(--text-secondary);
}

.empty-quick {
  margin-top: 6px;
}

.toast {
  position: fixed;
  bottom: 24px;
  left: 50%;
  transform: translateX(-50%);
  padding: 10px 18px;
  border-radius: 999px;
  background: #0f172a;
  color: #ffffff;
  font-size: 13px;
  font-weight: 600;
  box-shadow: 0 12px 30px rgba(15, 23, 42, 0.28);
  z-index: 50;
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.2s ease, transform 0.2s ease;
}

.fade-enter-from,
.fade-leave-to {
  opacity: 0;
  transform: translate(-50%, 10px);
}
</style>
