<script setup lang="ts">
import { ref } from 'vue'
import type { RecognitionResponse } from '@/types/recognition'

const props = defineProps<{
  result: RecognitionResponse
}>()

const emit = defineEmits<{
  (e: 'pick-candidate', index: number, digit: string): void
}>()

const activePreviewTab = ref<'strip' | 'annotated'>('strip')

function confLevel(conf: number): 'high' | 'mid' | 'low' {
  if (conf >= 0.9) return 'high'
  if (conf >= 0.78) return 'mid'
  return 'low'
}
</script>

<template>
  <section class="panel breakdown-panel">
    <div class="section-head">
      <div>
        <h3 class="section-title">逐位字符拆解与 Top-3 候选</h3>
        <p class="section-sub">低置信位自动标黄，点击任一候选数字即可一键纠偏</p>
      </div>
      <div v-if="props.result.mode === 'card'" class="tab-switch">
        <button
          type="button"
          class="tab-btn"
          :class="{ active: activePreviewTab === 'strip' }"
          @click="activePreviewTab = 'strip'"
        >
          切片条预览
        </button>
        <button
          type="button"
          class="tab-btn"
          :class="{ active: activePreviewTab === 'annotated' }"
          @click="activePreviewTab = 'annotated'"
        >
          检测定位图
        </button>
      </div>
    </div>

    <!-- Visual Strip / Annotated Card -->
    <div v-if="props.result.mode === 'card'" class="visual-box">
      <img
        v-if="activePreviewTab === 'strip' && props.result.stripImage"
        :src="props.result.stripImage"
        alt="分割字符条预览"
        class="strip-img"
      />
      <img
        v-else-if="props.result.annotatedCardImage"
        :src="props.result.annotatedCardImage"
        alt="银行卡号定位标注图"
        class="annotated-img"
      />
    </div>

    <!-- Per-digit Cards Grid -->
    <div class="digits-grid">
      <article
        v-for="(item, idx) in props.result.digits"
        :key="item.index"
        class="digit-card"
        :class="[
          `level-${confLevel(item.confidence)}`,
          { edited: item.originalDigit !== undefined && item.digit !== item.originalDigit }
        ]"
      >
        <div class="dc-head">
          <span class="dc-pos mono">#{{ idx + 1 }}</span>
          <span class="dc-conf mono" :class="`level-${confLevel(item.confidence)}`">
            {{ (item.confidence * 100).toFixed(1) }}%
          </span>
        </div>

        <div class="dc-body">
          <img :src="item.cropImage" :alt="`第 ${idx + 1} 位切片`" class="dc-thumb" />
          <div class="dc-pred mono">{{ item.digit }}</div>
        </div>

        <div class="conf-bar-track">
          <div
            class="conf-bar-fill"
            :class="`level-${confLevel(item.confidence)}`"
            :style="{ width: `${Math.min(100, Math.round(item.confidence * 100))}%` }"
          />
        </div>

        <div class="top3-row">
          <button
            v-for="cand in item.top3"
            :key="cand.digit"
            type="button"
            class="cand-chip mono"
            :class="{ selected: item.digit === cand.digit }"
            :title="`切换为 ${cand.digit} (${(cand.confidence * 100).toFixed(1)}%)`"
            @click="emit('pick-candidate', idx, cand.digit)"
          >
            <strong>{{ cand.digit }}</strong>
            <span>{{ Math.round(cand.confidence * 100) }}%</span>
          </button>
        </div>
      </article>
    </div>
  </section>
</template>

<style scoped>
.breakdown-panel {
  padding: 22px;
  display: flex;
  flex-direction: column;
  gap: 16px;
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
  font-size: 15.5px;
  font-weight: 700;
}

.section-sub {
  margin: 4px 0 0;
  font-size: 12.5px;
  color: var(--text-muted);
}

.tab-switch {
  display: inline-flex;
  padding: 3px;
  border-radius: 9px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
}

.tab-btn {
  border: none;
  background: transparent;
  padding: 5px 11px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
  cursor: pointer;
}

.tab-btn.active {
  background: #ffffff;
  color: var(--brand);
  box-shadow: var(--shadow-sm);
}

.visual-box {
  padding: 12px;
  border-radius: var(--radius-md);
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow-x: auto;
}

.strip-img {
  height: 44px;
  max-width: 100%;
  object-fit: contain;
  border-radius: 6px;
}

.annotated-img {
  max-height: 220px;
  max-width: 100%;
  object-fit: contain;
  border-radius: 8px;
}

.digits-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(126px, 1fr));
  gap: 10px;
}

.digit-card {
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  background: #ffffff;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

.digit-card:hover {
  border-color: var(--brand-border);
  box-shadow: var(--shadow-sm);
}

.digit-card.level-mid {
  border-color: var(--warn-border);
  background: #fffdf5;
}

.digit-card.level-low {
  border-color: var(--danger-border);
  background: #fff8f9;
}

.digit-card.edited {
  border-color: var(--brand);
  box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.12);
}

.dc-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11px;
}

.dc-pos {
  color: var(--text-muted);
  font-weight: 600;
}

.dc-conf {
  font-weight: 700;
}

.dc-conf.level-high {
  color: var(--success);
}

.dc-conf.level-mid {
  color: var(--warn);
}

.dc-conf.level-low {
  color: var(--danger);
}

.dc-body {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.dc-thumb {
  width: 44px;
  height: 44px;
  border-radius: 8px;
  border: 1px solid var(--border);
  object-fit: cover;
  image-rendering: pixelated;
}

.dc-pred {
  flex: 1;
  text-align: center;
  font-size: 26px;
  font-weight: 800;
  color: var(--text-primary);
}

.conf-bar-track {
  height: 4px;
  border-radius: 999px;
  background: var(--bg-hover);
  overflow: hidden;
}

.conf-bar-fill {
  height: 100%;
  border-radius: 999px;
}

.conf-bar-fill.level-high {
  background: var(--success);
}

.conf-bar-fill.level-mid {
  background: var(--warn);
}

.conf-bar-fill.level-low {
  background: var(--danger);
}

.top3-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4px;
}

.cand-chip {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 3px 2px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  cursor: pointer;
  font-size: 10.5px;
  color: var(--text-secondary);
  transition: all 0.12s ease;
}

.cand-chip strong {
  font-size: 12px;
  color: var(--text-primary);
}

.cand-chip:hover {
  border-color: var(--brand);
  background: var(--brand-soft);
}

.cand-chip.selected {
  border-color: var(--brand);
  background: var(--brand);
  color: rgba(255, 255, 255, 0.9);
}

.cand-chip.selected strong {
  color: #ffffff;
}
</style>
