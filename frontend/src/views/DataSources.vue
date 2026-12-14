<template>
  <div class="data-sources">
    <div class="header-row">
      <h2>📡 数据源管理 ({{ sources.length }} 路, {{ activeSources.length }} 活跃)</h2>
      <div class="header-actions">
        <span class="last-update" v-if="status && status.timestamp">
          更新: {{ formatRelativeTime(status.timestamp) }}
        </span>
        <button class="fetch-btn" @click="fetchAll" :disabled="loading">
          <span v-if="loading" class="spinner"></span>
          {{ loading ? '下载中...' : '拉取全部数据' }}
        </button>
      </div>
    </div>

    <div class="source-grid">
      <div class="source-card" v-for="src in sources" :key="src.key"
           :class="{ 'card-active': src.active, 'card-reserved': !src.active }">
        <div class="src-header">
          <span class="src-icon">{{ src.icon }}</span>
          <span class="src-name">{{ src.name }}</span>
          <span :class="['src-badge', src.active ? 'badge-active' : 'badge-reserved']">
            {{ src.active ? '活跃' : '预留' }}
          </span>
        </div>
        <div class="src-info">
          <div class="src-row">
            <span class="src-label">权重</span>
            <span class="src-value">{{ (src.weight * 100).toFixed(0) }}%</span>
          </div>
          <div class="src-row">
            <span class="src-label">类型</span>
            <span class="src-value">{{ src.type }}</span>
          </div>
          <div class="src-row">
            <span class="src-label">数据源</span>
            <span class="src-value src-url">{{ src.url }}</span>
          </div>
        </div>
        <div class="src-action">
          <span v-if="src.description" class="src-desc">{{ src.description }}</span>
          <span v-else class="src-desc placeholder">待接入真实数据</span>
        </div>
      </div>
    </div>

    <!-- 引擎状态面板 -->
    <div class="panel" v-if="status">
      <h3>🔧 引擎状态 ({{ status.engine_version || 'hazard_model_v2' }})</h3>
      <div class="fusion-stats">
        <div class="stat-item" v-for="(loaded, field) in status.engine_status" :key="field">
          <span class="stat-label">{{ field }}</span>
          <span :class="['stat-val', loaded ? 'on' : 'off']">{{ loaded ? '已加载' : '未加载' }}</span>
        </div>
      </div>
      <div class="engine-meta" v-if="status.engine_version">
        <span>引擎: {{ status.engine_version }}</span>
        <span>网格分辨率: {{ status.grid_resolution }}&deg;</span>
        <span>构造区域: {{ (status.tectonic_regions || ['俯冲带', '板内', '洋中脊', '克拉通']).join(', ') }}</span>
      </div>
    </div>

    <!-- 融合权重分布 -->
    <div class="weight-distribution panel" v-if="sources.length > 0">
      <h3>⚖️ 融合权重分布</h3>
      <div class="weight-bars">
        <div class="weight-bar" v-for="src in activeSources" :key="src.key">
          <span class="weight-name">{{ src.name }}</span>
          <div class="weight-track">
            <div class="weight-fill" :style="{ width: (src.weight * 100).toFixed(0) + '%' }"></div>
          </div>
          <span class="weight-pct">{{ (src.weight * 100).toFixed(0) }}%</span>
        </div>
      </div>
      <div class="reserved-note" v-if="reservedCount > 0">
        📋 另有 {{ reservedCount }} 个预留数据源待接入 (当前权重=0)
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { formatRelativeTime } from '../utils/format.js'

const status = ref(null)
const sources = ref([])
const loading = ref(false)

const activeSources = computed(() => sources.value.filter(s => s.active))
const reservedCount = computed(() => sources.value.filter(s => !s.active).length)

async function loadStatus() {
  try {
    const resp = await fetch('/api/data-sources/status')
    const data = await resp.json()
    status.value = data

    const srcList = []
    for (const [key, src] of Object.entries(data.sources || {})) {
      srcList.push({
        key,
        name: src.name || key,
        icon: getIcon(key),
        type: src.type || '-',
        weight: src.weight || 0,
        active: src.active !== false,
        url: typeof src.url === 'string' ? src.url.substring(0, 60) : '-',
        description: src.description || '',
      })
    }
    // 活跃的排前面
    srcList.sort((a, b) => (b.active ? 1 : 0) - (a.active ? 1 : 0))
    sources.value = srcList
  } catch (e) {
    console.error('Status fetch error:', e)
  }
}

function getIcon(key) {
  const icons = {
    stress: '⚡', geomagnetic: '🧲', fluid: '💧',
    thermal: '🌡', infrasound: '🔊', gps_strain: '📍',
    quantum_gravity: '⚛', quantum_magnetic: '🔍',
    electromagnetic_anomaly: '📡', borehole_strain: '🔧',
    geochemical: '🧪', acoustic_emission: '🌊',
    ionospheric_tec: '🛰'
  }
  return icons[key] || '📡'
}

async function fetchAll() {
  loading.value = true
  try {
    const resp = await fetch('/api/fetch-all', { method: 'POST' })
    const result = await resp.json()
    alert('数据下载完成！事件数: ' + (result.usgs?.events || '?') + ', 预警数: ' + (result.warnings || '?'))
    await loadStatus()
  } catch (e) {
    alert('下载失败: ' + e.message)
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  loadStatus()
})
</script>

<style scoped>
.data-sources { max-width: 1200px; margin: 0 auto; }
.header-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 10px; }
h2 { font-size: 20px; color: #64c8ff; margin: 0; }
.header-actions { display: flex; align-items: center; gap: 12px; }
.last-update { font-size: 12px; color: #506080; }
.fetch-btn { padding: 8px 20px; background: linear-gradient(135deg, rgba(100,200,255,0.2), rgba(100,200,255,0.1)); border: 1px solid rgba(100,200,255,0.3); border-radius: 8px; color: #64c8ff; cursor: pointer; display: flex; align-items: center; gap: 6px; }
.fetch-btn:hover { background: rgba(100,200,255,0.25); }
.fetch-btn:disabled { opacity: 0.5; cursor: not-allowed; }

.spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid rgba(100,200,255,0.2); border-top-color: #64c8ff; border-radius: 50%; animation: spin 0.8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }

.source-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; margin-bottom: 20px; }
.source-card { background: rgba(20,25,50,0.8); border: 1px solid rgba(100,200,255,0.1); border-radius: 10px; padding: 12px; transition: transform 0.15s; }
.source-card:hover { transform: translateY(-2px); }
.card-active { border-color: rgba(76,175,80,0.25); }
.card-reserved { border-color: rgba(100,100,100,0.15); opacity: 0.7; }
.card-reserved:hover { opacity: 0.85; }
.src-header { display: flex; align-items: center; gap: 6px; margin-bottom: 8px; }
.src-icon { font-size: 18px; }
.src-name { font-size: 12px; font-weight: 600; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #b0c0d0; }
.src-badge { font-size: 10px; padding: 1px 8px; border-radius: 3px; }
.badge-active { background: rgba(76,175,80,0.15); color: #4caf50; }
.badge-reserved { background: rgba(100,100,100,0.15); color: #606080; }
.src-info { margin-bottom: 6px; }
.src-row { display: flex; justify-content: space-between; padding: 2px 0; font-size: 11px; }
.src-label { color: #506080; }
.src-value { color: #8090a0; }
.src-url { font-size: 10px; color: #406090; word-break: break-all; }
.src-desc { font-size: 10px; color: #406090; }
.src-desc.placeholder { font-style: italic; color: #405060; }

.panel { background: rgba(20,25,50,0.8); border: 1px solid rgba(100,200,255,0.1); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
.panel h3 { font-size: 14px; color: #64c8ff; margin: 0 0 12px; }
.fusion-stats { display: flex; gap: 10px; flex-wrap: wrap; }
.stat-item { display: flex; flex-direction: column; gap: 2px; }
.stat-label { font-size: 11px; color: #506080; }
.stat-val { font-size: 13px; font-weight: 600; }
.stat-val.on { color: #4caf50; }
.stat-val.off { color: #ff5252; }
.engine-meta { margin-top: 12px; padding-top: 10px; border-top: 1px solid rgba(100,200,255,0.08); font-size: 11px; color: #506080; display: flex; gap: 16px; flex-wrap: wrap; }

/* 权重分布 */
.weight-distribution { }
.weight-bars { display: flex; flex-direction: column; gap: 8px; }
.weight-bar { display: flex; align-items: center; gap: 10px; }
.weight-name { width: 80px; font-size: 12px; color: #b0c0d0; text-align: right; flex-shrink: 0; }
.weight-track { flex: 1; height: 8px; background: rgba(100,200,255,0.08); border-radius: 4px; overflow: hidden; }
.weight-fill { height: 100%; background: linear-gradient(90deg, rgba(100,200,255,0.4), #64c8ff); border-radius: 4px; min-width: 2px; transition: width 0.5s ease; }
.weight-pct { width: 40px; font-size: 12px; color: #64c8ff; font-weight: 600; flex-shrink: 0; }
.reserved-note { margin-top: 12px; font-size: 12px; color: #506080; font-style: italic; }
</style>
