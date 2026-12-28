<script setup lang="ts">
import { computed, ref } from 'vue'
import type { RecognitionResponse } from '@/types/recognition'
import { detectIssuer, formatCardNumber, luhnCheck, maskCardNumber } from '@/utils/cardUtils'

const props = defineProps<{
  result: RecognitionResponse
}>()

const emit = defineEmits<{
  (e: 'update-digit', index: number, value: string): void
  (e: 'reset-edits'): void
  (e: 'copy-success', text: string): void
}>()

const copied = ref(false)
const privacyMasked = ref(true)

const currentNumber = computed(() => props.result.digits.map((d) => d.digit).join(''))
const formatted = computed(() =>
  props.result.mode === 'card' ? formatCardNumber(currentNumber.value) : currentNumber.value
)
const displayNumber = computed(() =>
  props.result.mode === 'card' && privacyMasked.value
    ? maskCardNumber(currentNumber.value)
    : formatted.value
)
const detectorLabel = computed(() => {
  if (props.result.mode !== 'card') return ''
  return props.result.detectorBackend === 'dl_unet_fpn' ? 'DL FPN 检测器' : 'OpenCV 分割'
})
const runtimeLabel = computed(() => {
  if (props.result.isDemo) return '演示数据'
  if (props.result.modelRuntime === 'onnxruntime') return 'ONNX Runtime 实时推理'
  return 'TF 2.x 实时推理'
})
const liveLuhn = computed(() =>
  props.result.mode === 'card' ? luhnCheck(currentNumber.value) : null
)
const liveIssuer = computed(() =>
  props.result.mode === 'card' ? detectIssuer(currentNumber.value) : props.result.issuer
)
const hasManualEdits = computed(() =>
  props.result.digits.some((d) => d.originalDigit !== undefined && d.digit !== d.originalDigit)
)

const cardGradient = computed(() => {
  switch (liveIssuer.value.code) {
    case 'unionpay':
      return 'linear-gradient(135deg, #1d4ed8 0%, #0f766e 100%)'
    case 'visa':
      return 'linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%)'
    case 'mastercard':
      return 'linear-gradient(135deg, #1e293b 0%, #334155 60%, #7c2d12 100%)'
    case 'amex':
      return 'linear-gradient(135deg, #0f766e 0%, #0ea5e9 100%)'
    case 'jcb':
      return 'linear-gradient(135deg, #4338ca 0%, #6d28d9 100%)'
    default:
      return 'linear-gradient(135deg, #312e81 0%, #4f46e5 100%)'
  }
})

async function copyCardNumber() {
  const value = currentNumber.value
  if (!value) return
  try {
    await navigator.clipboard.writeText(value)
  } catch {
    const el = document.createElement('textarea')
    el.value = value
    document.body.appendChild(el)
    el.select()
    document.execCommand('copy')
    document.body.removeChild(el)
  }
  copied.value = true
  emit('copy-success', props.result.mode === 'card' ? maskCardNumber(value) : value)
  window.setTimeout(() => {
    copied.value = false
  }, 1800)
}

function onDigitInput(idx: number, ev: Event) {
  const input = ev.target as HTMLInputElement
  const match = input.value.match(/\d/)
  if (match) {
    emit('update-digit', idx, match[0])
    input.value = match[0]
  } else {
    input.value = props.result.digits[idx]?.digit ?? ''
  }
}
</script>

<template>
  <section class="panel result-hero">
    <div class="result-top">
      <div>
        <div class="title-row">
          <h2 class="section-title">识别结果</h2>
          <span v-if="props.result.isDemo" class="pill pill-warn">演示数据</span>
          <span v-else class="pill pill-brand">{{ runtimeLabel }}</span>
          <span v-if="!props.result.isDemo && detectorLabel" class="pill pill-neutral">{{ detectorLabel }}</span>
          <span v-if="props.result.autoCorrected" class="pill pill-success">
            Luhn 自动纠偏 {{ props.result.autoCorrectedIndices?.length || 1 }} 位
          </span>
          <span v-if="hasManualEdits" class="pill pill-neutral">已人工纠偏</span>
        </div>
        <p class="meta-line">
          平均置信度 <strong class="mono">{{ (props.result.averageConfidence * 100).toFixed(1) }}%</strong>
          · 字符数 <strong class="mono">{{ props.result.digitCount }}</strong>
          · 耗时 <strong class="mono">{{ props.result.latencyMs.toFixed(1) }} ms</strong>
        </p>
      </div>

      <div class="action-group">
        <button
          v-if="props.result.mode === 'card'"
          type="button"
          class="btn btn-ghost btn-sm"
          :title="privacyMasked ? '点击显示完整卡号' : '点击隐藏中间数字'"
          @click="privacyMasked = !privacyMasked"
        >
          {{ privacyMasked ? '显示明文' : '隐藏脱敏' }}
        </button>
        <button v-if="hasManualEdits" type="button" class="btn btn-ghost btn-sm" @click="emit('reset-edits')">
          恢复原始识别
        </button>
        <button type="button" class="btn btn-primary btn-sm" @click="copyCardNumber">
          <svg v-if="!copied" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="9" y="9" width="13" height="13" rx="2" />
            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
          </svg>
          <svg v-else width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4">
            <path d="M20 6 9 17l-5-5" />
          </svg>
          <span>{{ copied ? '已复制' : '一键复制卡号' }}</span>
        </button>
      </div>
    </div>

    <!-- Virtual Card Visual -->
    <div class="virtual-card" :style="{ background: cardGradient }">
      <div class="vc-top">
        <div class="vc-chip" aria-hidden="true">
          <span />
          <span />
        </div>
        <div class="vc-issuer">
          <span class="vc-issuer-cn">{{ liveIssuer.name }}</span>
          <span class="vc-issuer-en mono">{{ liveIssuer.en.toUpperCase() }}</span>
        </div>
      </div>

      <div class="vc-number mono" :class="{ single: props.result.mode === 'digit' }">
        {{ displayNumber || '—' }}
      </div>

      <div class="vc-bottom">
        <div class="vc-badges">
          <span
            v-if="liveLuhn !== null"
            class="vc-status"
            :class="liveLuhn ? 'ok' : 'fail'"
          >
            {{ liveLuhn ? '✓ Luhn 校验通过' : '✕ Luhn 校验未通过（建议检查低置信位）' }}
          </span>
          <span v-else class="vc-status ok">单字符 CNN 分类完成</span>
        </div>
        <span class="vc-model mono">
          CNN v3{{ props.result.ttaEnabled ? ' · TTA' : '' }} · 24×24×3
        </span>
      </div>
    </div>

    <!-- Inline Manual Digit Correction Bar -->
    <div class="correction-bar">
      <div class="correction-head">
        <span class="correction-title">人工逐位纠偏</span>
        <span class="correction-hint">点击任意数字格可直接修改，Luhn 校验与发卡组织将实时重算</span>
      </div>
      <div class="digit-slots">
        <template v-for="(item, idx) in props.result.digits" :key="item.index">
          <span v-if="idx > 0 && idx % 4 === 0 && props.result.mode === 'card'" class="slot-gap" />
          <input
            type="text"
            inputmode="numeric"
            maxlength="1"
            class="digit-slot mono"
            :class="{
              low: item.confidence < 0.85,
              autocorrected: Boolean(item.autoCorrected),
              edited: item.originalDigit !== undefined && item.digit !== item.originalDigit
            }"
            :value="item.digit"
            :title="item.autoCorrected ? `Luhn 自动纠偏：原始预测 ${item.rawDigit} → ${item.digit}` : undefined"
            :aria-label="`第 ${idx + 1} 位数字`"
            @input="onDigitInput(idx, $event)"
            @focus="($event.target as HTMLInputElement).select()"
          />
        </template>
      </div>
    </div>
  </section>
</template>

<style scoped>
.result-hero {
  padding: 22px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.result-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.title-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.section-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
}

.meta-line {
  margin: 6px 0 0;
  font-size: 12.5px;
  color: var(--text-muted);
}

.meta-line strong {
  color: var(--text-primary);
}

.action-group {
  display: flex;
  align-items: center;
  gap: 8px;
}

.virtual-card {
  position: relative;
  border-radius: 16px;
  padding: 22px 24px;
  color: #ffffff;
  box-shadow: var(--shadow-card);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.virtual-card::before {
  content: '';
  position: absolute;
  top: -60px;
  right: -40px;
  width: 220px;
  height: 220px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.1);
  pointer-events: none;
}

.vc-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.vc-chip {
  width: 44px;
  height: 32px;
  border-radius: 7px;
  background: linear-gradient(135deg, #fde68a, #d97706);
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2px;
  padding: 4px;
  box-shadow: inset 0 0 0 1px rgba(120, 53, 15, 0.25);
}

.vc-chip span {
  border: 1px solid rgba(120, 53, 15, 0.3);
  border-radius: 2px;
}

.vc-issuer {
  text-align: right;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.vc-issuer-cn {
  font-size: 15px;
  font-weight: 700;
}

.vc-issuer-en {
  font-size: 11px;
  letter-spacing: 0.1em;
  opacity: 0.8;
}

.vc-number {
  font-size: clamp(20px, 2.5vw, 27px);
  font-weight: 700;
  letter-spacing: 0.08em;
  text-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
  word-break: break-all;
}

.vc-number.single {
  font-size: 40px;
}

.vc-bottom {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.vc-status {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  backdrop-filter: blur(8px);
}

.vc-status.ok {
  background: rgba(16, 185, 129, 0.24);
  border: 1px solid rgba(167, 243, 208, 0.5);
  color: #ecfdf5;
}

.vc-status.fail {
  background: rgba(244, 63, 94, 0.28);
  border: 1px solid rgba(254, 205, 211, 0.55);
  color: #fff1f2;
}

.vc-model {
  font-size: 11.5px;
  opacity: 0.78;
}

.correction-bar {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 14px 16px;
}

.correction-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}

.correction-title {
  font-size: 13px;
  font-weight: 700;
  color: var(--text-primary);
}

.correction-hint {
  font-size: 12px;
  color: var(--text-muted);
}

.digit-slots {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.slot-gap {
  width: 8px;
}

.digit-slot {
  width: 34px;
  height: 40px;
  text-align: center;
  font-size: 17px;
  font-weight: 700;
  color: var(--text-primary);
  background: #ffffff;
  border: 1.5px solid var(--border-strong);
  border-radius: 8px;
  outline: none;
  transition: all 0.14s ease;
}

.digit-slot:focus {
  border-color: var(--brand);
  box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.16);
}

.digit-slot.low {
  border-color: var(--warn);
  background: var(--warn-soft);
}

.digit-slot.autocorrected {
  border-color: var(--success);
  background: #ecfdf5;
  color: #047857;
}

.digit-slot.edited {
  border-color: var(--brand);
  background: var(--brand-soft);
  color: var(--brand);
}
</style>
