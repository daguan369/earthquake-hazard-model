<template>
  <div class="predictions-view">
    <div class="header">
      <h2>🔮 未来地震预测</h2>
      <div class="controls">
        <label>预测天数</label>
        <input type="number" v-model.number="days" :min="1" :max="90" step="1"
               class="num-input" @keyup.enter="loadPredictions" />
        <span class="input-hint">天 (1~90)</span>
        <button @click="loadPredictions" :disabled="loading || days < 1 || days > 90" class="btn-run">
          <span v-if="loading" class="spinner"></span>
          {{ loading ? '计算中...' : '刷新预测' }}
        </button>
        <button @click="exportPredictions" :disabled="!result || result.top_predictions?.length === 0 || exporting" class="btn-export">
          <span v-if="exporting" class="spinner"></span>
          {{ exporting ? '导出中...' : '📥 一键导出' }}
        </button>
      </div>
    </div>

    <!-- 数据刷新时间 -->
    <div class="refresh-info" v-if="result && result.timestamp">
      📡 数据更新时间: {{ formatTimestamp(result.timestamp) }}
      <span class="refresh-ago">({{ formatRelativeTime(result.timestamp) }})</span>
    </div>

    <!-- 口径声明：与「危险性」页同源，均为 v2.1 冻结基线 -->
    <div class="refresh-info" v-if="result && result.model_scope">
      🔒 模型口径: {{ result.model_scope }}
    </div>

    <!-- 风险概览 -->
    <div class="risk-summary" v-if="result">
      <div class="risk-card extreme">
        <span class="risk-num">{{ result.risk_summary['极高'] || 0 }}</span>
        <span class="risk-label">极高 (年概率≥20%)</span>
      </div>
      <div class="risk-card high">
        <span class="risk-num">{{ result.risk_summary['高'] || 0 }}</span>
        <span class="risk-label">高 (5%~20%)</span>
      </div>
      <div class="risk-card medium">
        <span class="risk-num">{{ result.risk_summary['中'] || 0 }}</span>
        <span class="risk-label">中 (1%~5%)</span>
      </div>
      <div class="risk-card low">
        <span class="risk-num">{{ result.risk_summary['低'] || 0 }}</span>
        <span class="risk-label">低 (&lt;1%)</span>
      </div>
      <div class="risk-card info">
        <span class="risk-num">M{{ result.stats.max_magnitude?.toFixed(1) || '-' }}</span>
        <span class="risk-label">最大构造上限</span>
      </div>
    </div>

    <!-- 预测表格 -->
    <div class="pred-table" v-if="result && result.top_predictions.length > 0">
      <div class="table-hint">
        💡 概率为未来 {{ result.params?.days || days }} 天、该 55km 网格至少发生一次 M≥5 的可能性；
        「50年特征震级」是累积矩等效值，「构造上限」是该处断层体系物理上可支撑的最大震级
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>风险等级</th>
              <th>生成日</th>
              <th>震中位置</th>
              <th>坐标</th>
              <th>50年特征震级</th>
              <th>构造上限</th>
              <th>全球分位</th>
              <th>窗口概率</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(p, i) in result.top_predictions" :key="i"
                :class="'risk-' + (p.risk_level || '低')"
                @click="flyToLocation(p.lat, p.lon)"
                :title="'点击在地图中定位: ' + formatCoord(p.lat, p.lon)">
              <td><span :class="'badge badge-' + (p.risk_level || '低')">{{ p.risk_level || '低' }}</span></td>
              <td>{{ p.date }}</td>
              <td class="location-cell">{{ p.location || formatCoord(p.lat, p.lon) }}</td>
              <td class="coord-cell">{{ formatCoord(p.lat, p.lon) }}</td>
              <td><strong>M{{ p.magnitude?.toFixed(1) }}</strong></td>
              <td class="cap-cell">M{{ p.m_capable?.toFixed(1) || '-' }}</td>
              <td>
                <div class="confidence-bar">
                  <div class="confidence-fill" :style="{ width: Math.min(100, p.percentile_global || 0) + '%' }"></div>
                  <span>{{ (p.percentile_global ?? 0).toFixed(1) }}</span>
                </div>
              </td>
              <td class="prob-cell">{{ ((p.probability || 0) * 100).toFixed(1) }}%</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="empty-state" v-if="result && result.top_predictions.length === 0">
      <span class="empty-icon">✅</span>
      未来{{ days }}天内暂无显著地震风险
    </div>
    <div class="loading-state" v-if="loading">
      <span class="spinner large"></span>
      正在计算未来 {{ days }} 天地震预测...
    </div>
    <div class="empty-state" v-if="!result && !loading">
      <span class="empty-icon">🔮</span>
      输入预测天数，点击"刷新预测"开始分析
    </div>

    <!-- 免责声明 -->
    <div class="disclaimer">
      ⚠️ 这是概率性地震危险性评估，不是确定性预报。「50年特征震级」是累积矩等效值，
      「构造上限」是断层体系物理上可支撑的最大震级，二者都不是"将发生"的震级。
      实际防灾请以中国地震局等官方机构的预警信息为准。
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { formatLat, formatLon, formatCoord, formatTimestamp, formatRelativeTime } from '../utils/format.js'
import { useRouter } from 'vue-router'

const router = useRouter()
const days = ref(7)
const loading = ref(false)
const exporting = ref(false)
const result = ref(null)

async function loadPredictions() {
  if (days.value < 1 || days.value > 90) {
    alert('预测天数需在 1~90 天之间')
    return
  }
  loading.value = true
  result.value = null
  try {
    const topK = days.value <= 3 ? 50 : days.value <= 7 ? 100 : Math.min(200, days.value * 10)
    const r = await fetch(`/api/predictions?top_k=${topK}&days=${days.value}`)
    result.value = await r.json()
  } catch (e) {
    console.error('Predictions error:', e)
    alert('预测计算失败: ' + (e.message || e))
  } finally {
    loading.value = false
  }
}

function flyToLocation(lat, lon) {
  router.push({ name: 'Map', query: { lat: lat?.toFixed(2), lon: lon?.toFixed(2), zoom: '6' } })
}

async function exportPredictions() {
  // 生成并下载Word(.docx)预测报告
  // 【修复】将前端已显示的数据 (result.value) 传入后端，避免后端独立重算导致数据不吻合
  exporting.value = true
  try {
    const topK = days.value <= 3 ? 50 : days.value <= 7 ? 100 : Math.min(200, days.value * 10)
    const r = await fetch('/api/export/predictions-docx', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ 
        days: days.value, 
        top_k: topK, 
        china_only: false,
        predictions_data: result.value  // 传入前端已显示的完整数据
      })
    })
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    const blob = await r.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    const now = new Date().toISOString().slice(0, 10)
    a.href = url
    a.download = `地震预测大模型_预测报告_${now}.docx`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  } catch (e) {
    console.error('Export error:', e)
    alert('导出失败: ' + (e.message || e))
  } finally {
    exporting.value = false
  }
}

onMounted(() => loadPredictions())
</script>

<style scoped>
.predictions-view { max-width: 1200px; margin: 0 auto; }
.header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }
h2 { font-size: 20px; color: #64c8ff; margin: 0; }
.controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.controls label { font-size: 13px; color: #8080a0; }
.num-input {
  width: 70px;
  padding: 4px 8px;
  background: rgba(20,25,50,0.8);
  border: 1px solid rgba(100,200,255,0.3);
  border-radius: 6px;
  color: #b0c0d0;
  font-size: 13px;
  outline: none;
  text-align: center;
}
.num-input:focus { border-color: rgba(100,200,255,0.6); }
.input-hint { font-size: 11px; color: #506080; }
.btn-run { padding: 6px 18px; background: linear-gradient(135deg, rgba(100,200,255,0.2), rgba(100,200,255,0.1)); border: 1px solid rgba(100,200,255,0.3); border-radius: 8px; color: #64c8ff; cursor: pointer; display: flex; align-items: center; gap: 6px; }
.btn-run:hover { background: rgba(100,200,255,0.25); }
.btn-run:disabled { opacity: 0.5; cursor: not-allowed; }

.btn-export {
  padding: 6px 18px;
  background: linear-gradient(135deg, rgba(76,175,80,0.2), rgba(76,175,80,0.1));
  border: 1px solid rgba(76,175,80,0.3);
  border-radius: 8px;
  color: #66bb6a;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 500;
  transition: all 0.2s;
}
.btn-export:hover { background: rgba(76,175,80,0.25); border-color: rgba(76,175,80,0.5); }
.btn-export:disabled { opacity: 0.4; cursor: not-allowed; }

/* 刷新时间 */
.refresh-info { text-align: right; font-size: 12px; color: #506080; margin-bottom: 10px; }
.refresh-ago { color: #406080; font-style: italic; }

/* 加载动画 */
.spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid rgba(100,200,255,0.2); border-top-color: #64c8ff; border-radius: 50%; animation: spin 0.8s linear infinite; }
.spinner.large { width: 28px; height: 28px; border-width: 3px; margin-bottom: 12px; }
@keyframes spin { to { transform: rotate(360deg); } }

.risk-summary { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 16px; }
.risk-card { background: rgba(20,25,50,0.8); border-radius: 10px; padding: 14px; text-align: center; }
.risk-card.extreme { border: 1px solid rgba(255,0,0,0.3); }
.risk-card.high { border: 1px solid rgba(255,152,0,0.3); }
.risk-card.medium { border: 1px solid rgba(255,193,7,0.3); }
.risk-card.low { border: 1px solid rgba(76,175,80,0.3); }
.risk-card.info { border: 1px solid rgba(100,200,255,0.2); }
.risk-num { display: block; font-size: 32px; font-weight: 700; }
.risk-card.extreme .risk-num { color: #ff5252; }
.risk-card.high .risk-num { color: #ff9800; }
.risk-card.medium .risk-num { color: #ffc107; }
.risk-card.low .risk-num { color: #4caf50; }
.risk-card.info .risk-num { color: #64c8ff; font-size: 24px; }
.risk-label { font-size: 12px; color: #606080; }

.table-hint { font-size: 11px; color: #506080; padding: 8px 12px; background: rgba(100,200,255,0.03); border-bottom: 1px solid rgba(100,200,255,0.05); }

.pred-table { background: rgba(20,25,50,0.8); border: 1px solid rgba(100,200,255,0.1); border-radius: 10px; overflow: hidden; margin-bottom: 16px; }
.table-scroll { max-height: 600px; overflow-y: auto; }
.table-scroll::-webkit-scrollbar { width: 6px; }
.table-scroll::-webkit-scrollbar-thumb { background: rgba(100,200,255,0.15); border-radius: 3px; }

table { width: 100%; border-collapse: collapse; }
th { background: rgba(100,200,255,0.05); padding: 10px 12px; font-size: 12px; color: #8090a0; text-align: left; position: sticky; top: 0; z-index: 1; }
td { padding: 10px 12px; font-size: 13px; color: #b0c0d0; border-top: 1px solid rgba(100,200,255,0.05); }
tr.risk-极高 { background: rgba(255,0,0,0.06); }
tr.risk-高 { background: rgba(255,152,0,0.04); }
tr.risk-中 { background: rgba(255,193,7,0.03); }
tr.risk-低 td { color: #8090a0; }

tbody tr { cursor: pointer; transition: background 0.15s; }
tbody tr:hover { background: rgba(100,200,255,0.08) !important; }

.location-cell { color: #ffab40; font-weight: 500; font-size: 13px; white-space: nowrap; }
.coord-cell { font-family: 'Consolas', 'Monaco', monospace; font-size: 11px; color: #6080a0; }

.badge { padding: 2px 10px; border-radius: 10px; font-size: 11px; font-weight: 600; }
.badge-极高 { background: rgba(255,0,0,0.15); color: #ff5252; }
.badge-高 { background: rgba(255,152,0,0.15); color: #ff9800; }
.badge-中 { background: rgba(255,193,7,0.15); color: #ffc107; }
.badge-低 { background: rgba(76,175,80,0.15); color: #4caf50; }

.confidence-bar { display: flex; align-items: center; gap: 6px; min-width: 80px; }
.confidence-fill { height: 4px; background: linear-gradient(90deg, rgba(100,200,255,0.3), #64c8ff); border-radius: 2px; min-width: 4px; }
.confidence-bar span { font-size: 12px; color: #80b0d0; white-space: nowrap; }

.area-cell { font-size: 11px; color: #6070a0; max-width: 200px; }

.disclaimer { margin-top: 20px; padding: 14px; background: rgba(255,152,0,0.05); border: 1px solid rgba(255,152,0,0.15); border-radius: 8px; font-size: 12px; color: #806040; line-height: 1.6; }

.empty-state { text-align: center; padding: 60px; color: #506080; font-size: 16px; display: flex; flex-direction: column; align-items: center; gap: 12px; }
.empty-icon { font-size: 40px; }
.loading-state { text-align: center; padding: 60px; color: #ff9800; font-size: 15px; display: flex; flex-direction: column; align-items: center; gap: 12px; }
</style>
