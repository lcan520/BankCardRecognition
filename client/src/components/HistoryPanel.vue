<script setup lang="ts">
import type { HistoryItem } from '@/types/recognition'

const props = defineProps<{
  items: HistoryItem[]
}>()

const emit = defineEmits<{
  (e: 'select', item: HistoryItem): void
  (e: 'clear'): void
}>()

function formatTime(ts: number): string {
  const d = new Date(ts)
  return d.toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' })
}
</script>

<template>
  <section class="panel history-panel">
    <div class="history-head">
      <div class="title-wrap">
        <h3 class="section-title">最近识别记录</h3>
        <span class="pill pill-neutral mono">{{ props.items.length }}</span>
        <span class="pill pill-success">本地已脱敏</span>
      </div>
      <button v-if="props.items.length > 0" type="button" class="btn btn-ghost btn-sm" @click="emit('clear')">
        清空记录
      </button>
    </div>

    <div v-if="props.items.length === 0" class="empty-history">
      暂无识别记录，上传或选择上方示例图片即可开始。
    </div>

    <div v-else class="history-list">
      <button
        v-for="item in props.items"
        :key="item.id"
        type="button"
        class="history-row"
        :disabled="!item.result"
        :title="item.result ? '点击载入本次识别详情' : '历史脱敏摘要（刷新页面后不保留完整原图与明文卡号）'"
        @click="item.result && emit('select', item)"
      >
        <div class="hr-main">
          <span class="hr-num mono">{{ item.maskedNumber || item.formattedNumber }}</span>
          <div class="hr-tags">
            <span class="pill pill-neutral">{{ item.issuer.name }}</span>
            <span v-if="item.luhnValid === true" class="pill pill-success">Luhn 通过</span>
            <span v-else-if="item.luhnValid === false" class="pill pill-danger">Luhn 异常</span>
            <span v-if="item.detectorBackend === 'dl_unet_fpn'" class="pill pill-brand">DL</span>
            <span v-if="item.isDemo" class="pill pill-warn">演示</span>
          </div>
        </div>
        <div class="hr-meta mono">
          <span>{{ (item.averageConfidence * 100).toFixed(1) }}%</span>
          <span>{{ formatTime(item.timestamp) }}</span>
        </div>
      </button>
    </div>
  </section>
</template>

<style scoped>
.history-panel {
  padding: 18px 22px;
}

.history-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.title-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
}

.section-title {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
}

.empty-history {
  padding: 14px;
  border-radius: var(--radius-md);
  background: var(--bg-subtle);
  color: var(--text-muted);
  font-size: 13px;
  text-align: center;
}

.history-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.history-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  width: 100%;
  padding: 10px 14px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: #ffffff;
  cursor: pointer;
  text-align: left;
  transition: all 0.14s ease;
  flex-wrap: wrap;
}

.history-row:hover {
  border-color: var(--brand-border);
  background: var(--brand-soft);
}

.hr-main {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}

.hr-num {
  font-size: 14px;
  font-weight: 700;
  color: var(--text-primary);
}

.hr-tags {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.hr-meta {
  display: flex;
  align-items: center;
  gap: 12px;
  font-size: 12px;
  color: var(--text-muted);
}
</style>
