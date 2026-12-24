<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import type { RecognitionMode } from '@/types/recognition'
import { SAMPLE_CARDS, SAMPLE_DIGITS, type SampleCardPreset } from '@/utils/cardUtils'

const props = defineProps<{
  mode: RecognitionMode
  previewUrl: string
  fileName: string
  fileSizeLabel: string
  loading: boolean
  isDemoMode: boolean
}>()

const emit = defineEmits<{
  (e: 'update:mode', mode: RecognitionMode): void
  (e: 'select-file', file: File): void
  (e: 'select-sample-card', preset: SampleCardPreset): void
  (e: 'select-sample-digit', item: { label: string; digit: string; url: string }): void
  (e: 'recognize'): void
  (e: 'clear'): void
}>()

const fileInputRef = ref<HTMLInputElement | null>(null)
const isDragging = ref(false)

function triggerPicker() {
  fileInputRef.value?.click()
}

function handleFileChange(ev: Event) {
  const target = ev.target as HTMLInputElement
  const file = target.files?.[0]
  if (file) emit('select-file', file)
  target.value = ''
}

function handleDrop(ev: DragEvent) {
  isDragging.value = false
  const file = ev.dataTransfer?.files?.[0]
  if (file && file.type.startsWith('image/')) {
    emit('select-file', file)
  }
}

function handlePaste(ev: ClipboardEvent) {
  const items = ev.clipboardData?.items
  if (!items) return
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const file = item.getAsFile()
      if (file) {
        emit('select-file', file)
        break
      }
    }
  }
}

onMounted(() => window.addEventListener('paste', handlePaste))
onBeforeUnmount(() => window.removeEventListener('paste', handlePaste))
</script>

<template>
  <section class="panel upload-panel">
    <div class="section-head">
      <div>
        <h2 class="section-title">图像采集与输入</h2>
        <p class="section-sub">支持拖拽上传、点击选图或 <kbd>Ctrl+V</kbd> 粘贴截图</p>
      </div>
      <div class="mode-switch" role="tablist" aria-label="识别模式">
        <button
          type="button"
          class="mode-btn"
          :class="{ active: props.mode === 'card' }"
          @click="emit('update:mode', 'card')"
        >
          整卡识别
        </button>
        <button
          type="button"
          class="mode-btn"
          :class="{ active: props.mode === 'digit' }"
          @click="emit('update:mode', 'digit')"
        >
          单数字切片
        </button>
      </div>
    </div>

    <!-- Dropzone -->
    <div
      class="dropzone"
      :class="{ dragging: isDragging, 'has-preview': Boolean(props.previewUrl) }"
      @dragover.prevent="isDragging = true"
      @dragleave.prevent="isDragging = false"
      @drop.prevent="handleDrop"
      @click="!props.previewUrl && triggerPicker()"
    >
      <input
        ref="fileInputRef"
        type="file"
        accept="image/jpeg,image/png,image/bmp,image/webp"
        class="sr-only"
        @change="handleFileChange"
      />

      <template v-if="!props.previewUrl">
        <div class="upload-icon" aria-hidden="true">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
            <rect x="2.5" y="5" width="19" height="14" rx="2.5" />
            <path d="M2.5 9.5h19" />
            <path d="M6.5 14.5h4" />
            <path d="M14.5 14.5h3" />
          </svg>
        </div>
        <div class="drop-title">
          {{ props.mode === 'card' ? '拖拽银行卡图片到此处，或点击上传' : '拖拽单字符数字图片（24×24 等），或点击上传' }}
        </div>
        <p class="drop-hint">支持 JPG / PNG / BMP / WebP，单文件不超过 10MB</p>
      </template>

      <template v-else>
        <div class="preview-wrap">
          <img
            :src="props.previewUrl"
            :alt="props.fileName || '预览图片'"
            class="preview-img"
            :class="{ pixelated: props.mode === 'digit' }"
          />
        </div>
        <div class="file-meta">
          <div class="file-info">
            <span class="file-name" :title="props.fileName">{{ props.fileName }}</span>
            <span v-if="props.fileSizeLabel" class="file-size mono">{{ props.fileSizeLabel }}</span>
          </div>
          <div class="file-actions">
            <button type="button" class="btn btn-ghost btn-sm" @click.stop="triggerPicker">更换图片</button>
            <button type="button" class="btn btn-ghost btn-sm" @click.stop="emit('clear')">清空</button>
          </div>
        </div>
      </template>
    </div>

    <!-- Primary CTA -->
    <div class="cta-row">
      <button
        type="button"
        class="btn btn-primary cta-btn"
        :disabled="!props.previewUrl || props.loading"
        @click="emit('recognize')"
      >
        <span v-if="props.loading" class="spinner" />
        <svg v-else width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1">
          <path d="M4 7V5a1 1 0 0 1 1-1h2" />
          <path d="M17 4h2a1 1 0 0 1 1 1v2" />
          <path d="M20 17v2a1 1 0 0 1-1 1h-2" />
          <path d="M7 20H5a1 1 0 0 1-1-1v-2" />
          <path d="M7 12h10" />
        </svg>
        <span>
          {{
            props.loading
              ? '正在识别中...'
              : props.isDemoMode
                ? '运行演示识别'
                : props.mode === 'card'
                  ? '开始识别银行卡号'
                  : '识别单个数字'
          }}
        </span>
      </button>
    </div>

    <!-- Built-in quick samples -->
    <div class="samples-box">
      <div class="samples-head">
        <span class="samples-label">
          {{ props.mode === 'card' ? '内置演示银行卡（一键体验）' : '项目真实 24×24 银行卡切片样例' }}
        </span>
      </div>

      <div v-if="props.mode === 'card'" class="sample-cards-grid">
        <button
          v-for="preset in SAMPLE_CARDS"
          :key="preset.id"
          type="button"
          class="sample-card-btn"
          @click="emit('select-sample-card', preset)"
        >
          <span
            class="sample-swatch"
            :style="{ background: `linear-gradient(135deg, ${preset.colors[0]}, ${preset.colors[1]})` }"
          />
          <span class="sample-text">
            <strong>{{ preset.label }}</strong>
            <small>{{ preset.subtitle }}</small>
          </span>
        </button>
      </div>

      <div v-else class="sample-digits-grid">
        <button
          v-for="item in SAMPLE_DIGITS"
          :key="item.digit"
          type="button"
          class="sample-digit-btn"
          @click="emit('select-sample-digit', item)"
        >
          <img :src="item.url" :alt="item.label" class="sample-digit-thumb" />
          <span class="mono">{{ item.label }}</span>
        </button>
      </div>
    </div>
  </section>
</template>

<style scoped>
.upload-panel {
  padding: 22px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.section-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.section-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  color: var(--text-primary);
}

.section-sub {
  margin: 4px 0 0;
  font-size: 12.5px;
  color: var(--text-muted);
}

.section-sub kbd {
  padding: 1px 5px;
  border-radius: 4px;
  border: 1px solid var(--border-strong);
  background: var(--bg-subtle);
  font-family: var(--font-mono);
  font-size: 11px;
}

.mode-switch {
  display: inline-flex;
  padding: 3px;
  border-radius: 10px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
}

.mode-btn {
  border: none;
  background: transparent;
  padding: 6px 12px;
  border-radius: 7px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-secondary);
  cursor: pointer;
  transition: all 0.15s ease;
}

.mode-btn.active {
  background: #ffffff;
  color: var(--brand);
  box-shadow: var(--shadow-sm);
}

.dropzone {
  position: relative;
  border: 1.5px dashed var(--border-strong);
  border-radius: var(--radius-md);
  background: var(--bg-subtle);
  padding: 30px 18px;
  text-align: center;
  cursor: pointer;
  transition: border-color 0.16s ease, background-color 0.16s ease;
}

.dropzone:hover,
.dropzone.dragging {
  border-color: var(--brand);
  background: var(--brand-soft);
}

.dropzone.has-preview {
  padding: 14px;
  cursor: default;
  border-style: solid;
  border-color: var(--border);
  background: var(--bg-subtle);
}

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
}

.upload-icon {
  width: 52px;
  height: 52px;
  margin: 0 auto 12px;
  border-radius: 14px;
  background: #ffffff;
  border: 1px solid var(--border);
  color: var(--brand);
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: var(--shadow-sm);
}

.drop-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--text-primary);
}

.drop-hint {
  margin: 6px 0 0;
  font-size: 12px;
  color: var(--text-muted);
}

.preview-wrap {
  border-radius: 10px;
  overflow: hidden;
  background: #0f172a;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 200px;
  max-height: 280px;
}

.preview-img {
  max-width: 100%;
  max-height: 280px;
  object-fit: contain;
  display: block;
}

.preview-img.pixelated {
  width: 144px;
  height: 144px;
  image-rendering: pixelated;
}

.file-meta {
  margin-top: 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.file-info {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.file-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 220px;
}

.file-size {
  font-size: 12px;
  color: var(--text-muted);
}

.file-actions {
  display: flex;
  gap: 6px;
}

.cta-row {
  display: flex;
}

.cta-btn {
  width: 100%;
  padding: 12px 18px;
  font-size: 14.5px;
}

.samples-box {
  border-top: 1px solid var(--border);
  padding-top: 16px;
}

.samples-head {
  margin-bottom: 10px;
}

.samples-label {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-secondary);
}

.sample-cards-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 8px;
}

.sample-card-btn {
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  padding: 10px 12px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: #ffffff;
  text-align: left;
  cursor: pointer;
  transition: all 0.15s ease;
}

.sample-card-btn:hover {
  border-color: var(--brand-border);
  background: var(--brand-soft);
}

.sample-swatch {
  width: 42px;
  height: 28px;
  border-radius: 6px;
  flex-shrink: 0;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.25);
}

.sample-text {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.sample-text strong {
  font-size: 13px;
  color: var(--text-primary);
}

.sample-text small {
  font-size: 11.5px;
  color: var(--text-muted);
}

.sample-digits-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}

.sample-digit-btn {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 10px 8px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: #ffffff;
  cursor: pointer;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
  transition: all 0.15s ease;
}

.sample-digit-btn:hover {
  border-color: var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand);
}

.sample-digit-thumb {
  width: 44px;
  height: 44px;
  border-radius: 6px;
  image-rendering: pixelated;
  border: 1px solid var(--border);
}
</style>
