<template>
  <div class="dashboard">
    <!-- 刷新时间和状态 -->
    <div class="refresh-bar">
      <span class="refresh-status">🟢 系统运行中</span>
      <span class="refresh-time" v-if="lastUpdated">最后更新: {{ lastUpdated }} ({{ lastRelative }})</span>
      <span class="refresh-auto">每30秒自动刷新</span>
    </div>

    <!-- 顶部统计卡片 -->
    <div class="stats-row">
      <div class="stat-card warning">
        <div class="stat-value">{{ stats.active_warnings ?? 0 }}</div>
        <div class="stat-label">高危震区 (年概率≥5%)</div>
      </div>
      <div class="stat-card gradient">
        <div class="stat-value">{{ pct(stats.max_probability_annual) }}</div>
        <div class="stat-label">最高年化概率</div>
      </div>
      <div class="stat-card field">
        <div class="stat-value">{{ stats.candidate_regions ?? 0 }}</div>
        <div class="stat-label">候选震区</div>
      </div>
      <div class="stat-card grid">
        <div class="stat-value">{{ stats.grid_coverage ? (stats.grid_coverage * 100).toFixed(1) : 0 }}%</div>
        <div class="stat-label">高危险格点 (年概率≥1%)</div>
      </div>
    </div>

    <!-- 预警列表 -->
    <div class="panel">
      <h3>⚠️ 当前高风险震区 ({{ warnings.length }})</h3>
      <div v-if="warnings.length === 0" class="empty-state">
        当前窗口内没有达到阈值的高风险震区
      </div>
      <div v-else class="warning-list">
        <div v-for="(w, i) in warnings" :key="i" class="warning-item"
             :class="'level-' + getLevel(w)"
             @click="flyToMap(w.lat, w.lon)"
             :title="'点击在地图中定位: ' + formatCoord(w.lat, w.lon)">
          <div class="w-header">
            <span class="w-magnitude">M{{ w.magnitude_capable?.toFixed(1) || w.magnitude?.toFixed(1) || '?' }}<small class="cap-tag">上限</small></span>
            <span class="w-location">{{ w.location || formatCoord(w.lat, w.lon) }}</span>
            <span class="w-confidence">{{ pct(w.probability) }} 窗口概率</span>
            <span class="w-goto">📍 定位</span>
          </div>
          <div class="w-details">
            <span>📅 窗口: {{ w.window_days }} 天</span>
            <span>📈 年化概率: {{ pct(w.probability_annualised) }}</span>
            <span>🌐 全球分位: {{ (w.percentile_global ?? 0).toFixed(1) }}</span>
            <span v-if="w.magnitude_50yr">🧭 50年特征: M{{ w.magnitude_50yr.toFixed(1) }}</span>
            <span v-if="w.driver">🔥 {{ w.driver }}</span>
          </div>
        </div>
      </div>
    </div>

    <!-- 系统信息 -->
    <div class="panel">
      <h3>📐 系统参数</h3>
      <div class="params-grid">
        <div class="param-item">
          <span class="param-label">预测模型</span>
          <span class="param-value">hazard_model_v2</span>
        </div>
        <div class="param-item">
          <span class="param-label">模型版本</span>
          <span class="param-value">{{ modelVersion }}</span>
        </div>
        <div class="param-item">
          <span class="param-label">分级口径</span>
          <span class="param-value">年化概率 20/5/1%</span>
        </div>
        <div class="param-item">
          <span class="param-label">网格分辨率</span>
          <span class="param-value">{{ gridResolution }}° × {{ gridResolution }}°</span>
        </div>
        <div class="param-item">
          <span class="param-label">网格点数</span>
          <span class="param-value">{{ gridPoints.toLocaleString() }}</span>
        </div>
        <div class="param-item">
          <span class="param-label">数据源</span>
          <span class="param-value">{{ sourceSummary }}</span>
        </div>
        <div class="param-item">
          <span class="param-label">权重策略</span>
          <span class="param-value">多尺度核 + ETAS + 观测锚定</span>
        </div>
        <div class="param-item">
          <span class="param-label">构造区域</span>
          <span class="param-value">4区 (俯冲/板内/洋脊/克拉通)</span>
        </div>
      </div>
    </div>

    <!-- 快速导航 -->
    <div class="quick-nav">
      <router-link to="/predictions" class="quick-link">🔮 查看预测详情 →</router-link>
      <router-link to="/map" class="quick-link">🗺️ 查看地图定位 →</router-link>
      <router-link to="/backtest" class="quick-link">📊 运行回测验证 →</router-link>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import { useRouter } from 'vue-router'
import axios from 'axios'
import { formatLat, formatLon, formatCoord, formatTimestamp, formatRelativeTime } from '../utils/format.js'

const router = useRouter()
const stats = ref({ active_warnings: 0, candidate_regions: 0, max_probability_annual: 0, grid_coverage: 0 })
const warnings = ref([])
const gridResolution = ref(0.5)
const gridPoints = ref(259200)
const criticalThreshold = ref(0.6224)
const modelVersion = ref('v2.1-frozen')
const sourceSummary = ref('—')
const lastUpdated = ref('')
const lastRelative = ref('')
let timer = null

const pct = (v) => (v === undefined || v === null ? '-' : (Number(v) * 100).toFixed(1) + '%')

const getLevel = (w) => {
  if (w.risk_level === '极高') return 'critical'
  if (w.risk_level === '高') return 'high'
  return 'moderate'
}

function flyToMap(lat, lon) {
  router.push({ name: 'Map', query: { lat: lat?.toFixed(2), lon: lon?.toFixed(2), zoom: '6' } })
}

const fetchData = async () => {
  try {
    const res = await axios.get('/api/warnings')
    stats.value = res.data.stats
    warnings.value = res.data.warnings
    if (res.data.timestamp) {
      lastUpdated.value = formatTimestamp(res.data.timestamp)
      lastRelative.value = formatRelativeTime(res.data.timestamp)
    }
  } catch (e) {
    console.error('Failed to fetch warnings:', e)
  }
  try {
    const health = await axios.get('/api/health')
    if (health.data.grid_resolution) gridResolution.value = health.data.grid_resolution
    if (health.data.grid_points) gridPoints.value = health.data.grid_points
    if (health.data.critical_threshold) criticalThreshold.value = Number(health.data.critical_threshold).toFixed(4)
    if (health.data.version) modelVersion.value = 'v' + health.data.version + ' (hazard_model_v2)'
    if (health.data.data_sources) {
      const s = health.data.data_sources
      sourceSummary.value = `${s.total} 路 (${s.active} 活跃 / ${s.reserved} 预留)`
    }
  } catch (e) {}
}

onMounted(() => {
  fetchData()
  timer = setInterval(fetchData, 30000)
})

onUnmounted(() => {
  if (timer) clearInterval(timer)
})
</script>

<style scoped>
.dashboard { max-width: 1200px; margin: 0 auto; }

/* 刷新状态栏 */
.refresh-bar {
  display: flex; align-items: center; gap: 20px;
  padding: 8px 16px;
  background: rgba(100,200,255,0.05);
  border: 1px solid rgba(100,200,255,0.08);
  border-radius: 8px;
  margin-bottom: 16px;
  font-size: 12px;
}
.refresh-status { color: #4caf50; font-weight: 600; }
.refresh-time { color: #7080a0; }
.refresh-auto { color: #506080; margin-left: auto; font-style: italic; }

.stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }

.stat-card { padding: 20px; border-radius: 12px; text-align: center; border: 1px solid rgba(100, 200, 255, 0.1); }
.stat-card.warning { background: linear-gradient(135deg, rgba(255, 107, 107, 0.15), rgba(255, 107, 107, 0.05)); }
.stat-card.gradient { background: linear-gradient(135deg, rgba(100, 200, 255, 0.15), rgba(100, 200, 255, 0.05)); }
.stat-card.field { background: linear-gradient(135deg, rgba(150, 200, 100, 0.15), rgba(150, 200, 100, 0.05)); }
.stat-card.grid { background: linear-gradient(135deg, rgba(200, 150, 255, 0.15), rgba(200, 150, 255, 0.05)); }

.stat-value { font-size: 32px; font-weight: 700; font-variant-numeric: tabular-nums; }
.stat-label { font-size: 13px; color: #808090; margin-top: 4px; }

.panel { background: rgba(20, 25, 50, 0.8); border: 1px solid rgba(100, 200, 255, 0.1); border-radius: 12px; padding: 20px; margin-bottom: 20px; }
.panel h3 { font-size: 16px; color: #64c8ff; margin-bottom: 16px; }

.empty-state { text-align: center; padding: 40px; color: #606080; }

.warning-list { display: flex; flex-direction: column; gap: 12px; }

.warning-item {
  padding: 14px; border-radius: 8px; border: 1px solid; cursor: pointer;
  transition: transform 0.1s, box-shadow 0.15s;
}
.warning-item:hover { transform: translateX(3px); box-shadow: 0 2px 12px rgba(100,200,255,0.08); }
.warning-item.level-critical { background: rgba(255, 0, 0, 0.08); border-color: rgba(255, 0, 0, 0.3); }
.warning-item.level-high { background: rgba(255, 150, 0, 0.08); border-color: rgba(255, 150, 0, 0.3); }
.warning-item.level-moderate { background: rgba(255, 200, 0, 0.08); border-color: rgba(255, 200, 0, 0.3); }

.w-header { display: flex; align-items: center; gap: 16px; margin-bottom: 8px; }
.w-magnitude { font-size: 20px; font-weight: 700; color: #ff6b6b; min-width: 50px; }
.w-location { color: #b0c0d0; font-size: 14px; font-family: 'Consolas', 'Monaco', monospace; flex: 1; }
.w-confidence { color: #64c8ff; font-size: 13px; }
.cap-tag { font-size: 10px; margin-left: 3px; color: #9fb3c8; font-weight: 400; }
.w-goto { font-size: 11px; color: #506080; opacity: 0; transition: opacity 0.15s; }
.warning-item:hover .w-goto { opacity: 1; }
.w-details { display: flex; gap: 24px; font-size: 13px; color: #7090a0; flex-wrap: wrap; }

.params-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; }
.param-item { display: flex; justify-content: space-between; padding: 10px 14px; background: rgba(100, 200, 255, 0.05); border-radius: 8px; }
.param-label { color: #808090; font-size: 13px; }
.param-value { color: #64c8ff; font-size: 14px; font-weight: 600; }

/* 快速导航 */
.quick-nav { display: flex; gap: 12px; justify-content: center; margin-top: 8px; flex-wrap: wrap; }
.quick-link { padding: 10px 24px; background: rgba(100,200,255,0.06); border: 1px solid rgba(100,200,255,0.15); border-radius: 8px; color: #64c8ff; text-decoration: none; font-size: 14px; transition: all 0.2s; }
.quick-link:hover { background: rgba(100,200,255,0.15); transform: translateY(-1px); }
</style>
