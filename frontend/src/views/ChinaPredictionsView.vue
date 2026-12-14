<template>
  <div class="china-view">
    <div class="header">
      <h2>🇨🇳 中国区域地震预测 — SMT 三维验证标准</h2>
      <div class="controls">
        <label>预测天数</label>
        <input type="number" v-model.number="days" :min="1" :max="90" step="1"
               class="num-input" @keyup.enter="loadPredictions" />
        <span class="input-hint">天</span>

        <label>Top-K</label>
        <input type="number" v-model.number="topK" :min="10" :max="200" step="10"
               class="num-input sm" @keyup.enter="loadPredictions" />

        <button @click="loadPredictions" :disabled="loading" class="btn-run">
          <span v-if="loading" class="spinner"></span>
          {{ loading ? '计算中...' : '刷新预测' }}
        </button>

        <button @click="exportPredictions" :disabled="!result || !result.top_predictions?.length || exporting" class="btn-export">
          📥 导出
        </button>
      </div>
    </div>

    <div class="bounds-info">
      🗺️ 中国区域边界: 纬度 18°N~54°N | 经度 73°E~135°E (含台湾、南海诸岛、藏南)
    </div>

    <div class="refresh-info" v-if="result && result.timestamp">
      📡 更新时间: {{ formatTimestamp(result.timestamp) }}
    </div>

    <!-- 口径声明：与「危险性」页同源，均为 v2.1 冻结基线 -->
    <div class="refresh-info" v-if="result && result.model_scope">
      🔒 模型口径: {{ result.model_scope }}
    </div>

    <!-- 风险概览 -->
    <div class="risk-summary" v-if="result">
      <div class="risk-card extreme">
        <span class="risk-num">{{ result.risk_summary['极高'] || 0 }}</span>
        <span class="risk-label">极高风险</span>
      </div>
      <div class="risk-card high">
        <span class="risk-num">{{ result.risk_summary['高'] || 0 }}</span>
        <span class="risk-label">高风险</span>
      </div>
      <div class="risk-card medium">
        <span class="risk-num">{{ result.risk_summary['中'] || 0 }}</span>
        <span class="risk-label">中风险</span>
      </div>
      <div class="risk-card low">
        <span class="risk-num">{{ result.risk_summary['低'] || 0 }}</span>
        <span class="risk-label">低风险</span>
      </div>
      <div class="risk-card info">
        <span class="risk-num">{{ result.total_predictions }}</span>
        <span class="risk-label">中国区域预警</span>
      </div>
      <div class="risk-card info">
        <span class="risk-num">M{{ result.stats.max_magnitude?.toFixed(1) || '-' }}</span>
        <span class="risk-label">最大预测震级</span>
      </div>
    </div>

    <!-- 预测表格 -->
    <div class="pred-table" v-if="result && result.top_predictions?.length > 0">
      <div class="table-hint">💡 仅显示中国区域（纬度18-54°N, 经度73-135°E）内的预测，每预测独立时间窗口</div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>排名</th>
              <th>风险</th>
              <th>生成日</th>
              <th>坐标</th>
              <th>50年特征震级</th>
              <th>构造上限</th>
              <th>全球分位</th>
              <th>窗口概率</th>
              <th>省份/区域</th>
              <th>地理区域</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(p, i) in result.top_predictions" :key="i"
                :class="'risk-' + (p.risk_level || '低')"
                @click="flyToLocation(p.lat, p.lon)"
                :title="'点击在地图中定位: ' + formatCoord(p.lat, p.lon)">
              <td>{{ p.rank }}</td>
              <td><span :class="'badge badge-' + (p.risk_level || '低')">{{ p.risk_level || '低' }}</span></td>
              <td>{{ p.date }}</td>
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
              <td class="province-cell">{{ p.province || '-' }}</td>
              <td class="region-cell">{{ p.region || '-' }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- 无中国区域预测时 -->
    <div class="empty-state" v-if="result && (!result.top_predictions || result.top_predictions.length === 0)">
      <span class="empty-icon">✅</span>
      未来{{ days }}天内中国区域暂无明显地震风险
    </div>

    <!-- 回测链接 -->
    <div class="backtest-link" v-if="result">
      <router-link to="/backtest" class="link-btn">
        📊 查看中国区域回测数据（含漏报/虚报/误报统计）
      </router-link>
    </div>

    <div class="loading-state" v-if="loading">
      <span class="spinner large"></span>
      正在计算未来 {{ days }} 天中国区域地震预测...
    </div>
    <div class="empty-state" v-if="!result && !loading">
      <span class="empty-icon">🇨🇳</span>
      点击"刷新预测"查看中国区域地震风险
    </div>

    <div class="disclaimer">
      ⚠️ 地震预测存在不确定性。中国区域的预测基于全球数据融合，作为科学参考。实际防灾减灾请以中国地震局官方预警信息为准。
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { formatLat, formatLon, formatCoord, formatTimestamp } from '../utils/format.js'
import { useRouter } from 'vue-router'

const router = useRouter()
const days = ref(7)
const topK = ref(50)
const loading = ref(false)
const result = ref(null)

async function loadPredictions() {
  loading.value = true
  result.value = null
  try {
    const r = await fetch(`/api/predict/china?top_k=${topK.value}&days=${days.value}`)
    result.value = await r.json()
  } catch (e) {
    alert('预测计算失败: ' + (e.message || e))
  } finally {
    loading.value = false
  }
}

function flyToLocation(lat, lon) {
  router.push({ name: 'Map', query: { lat: lat?.toFixed(2), lon: lon?.toFixed(2), zoom: '6' } })
}

async function exportPredictions() {
  // 生成并下载Word(.docx)中国区域预测报告
  // 【修复】将前端已显示的数据传入后端，避免后端独立重算导致数据不吻合
  try {
    const r = await fetch('/api/export/predictions-docx', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ 
        days: days.value, 
        top_k: topK.value, 
        china_only: true,
        predictions_data: result.value  // 传入前端已显示的完整数据
      })
    })
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    const blob = await r.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    const now = new Date().toISOString().slice(0, 10)
    a.href = url
    a.download = `地震预测大模型_中国区域预测报告_${now}.docx`
    a.click()
    URL.revokeObjectURL(url)
    alert('中国区域预测报告(.docx)已生成下载')
  } catch (e) {
    alert('导出失败: ' + (e.message || e))
  }
}

onMounted(() => loadPredictions())
</script>

<style scoped>
.china-view { max-width: 1300px; margin: 0 auto; }
.header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 8px; }
h2 { font-size: 20px; color: #ff9800; margin: 0; }
.controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.controls label { font-size: 13px; color: #8080a0; }
.num-input {
  width: 60px;
  padding: 4px 8px;
  background: rgba(20,25,50,0.8);
  border: 1px solid rgba(255,152,0,0.3);
  border-radius: 6px;
  color: #b0c0d0;
  font-size: 13px;
  outline: none;
  text-align: center;
}
.num-input.sm { width: 50px; }
.num-input:focus { border-color: rgba(255,152,0,0.6); }
.input-hint { font-size: 11px; color: #506080; }
.btn-run { padding: 6px 18px; background: linear-gradient(135deg, rgba(255,152,0,0.2), rgba(255,152,0,0.1)); border: 1px solid rgba(255,152,0,0.3); border-radius: 8px; color: #ff9800; cursor: pointer; display: flex; align-items: center; gap: 6px; }
.btn-run:hover { background: rgba(255,152,0,0.25); }
.btn-run:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-export {
  padding: 6px 14px;
  background: linear-gradient(135deg, rgba(76,175,80,0.2), rgba(76,175,80,0.1));
  border: 1px solid rgba(76,175,80,0.3);
  border-radius: 8px;
  color: #4caf50;
  cursor: pointer;
  font-size: 13px;
}
.btn-export:hover { background: rgba(76,175,80,0.25); }

.bounds-info {
  background: rgba(255,152,0,0.04);
  border: 1px solid rgba(255,152,0,0.1);
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  color: #906030;
  margin-bottom: 10px;
}

.refresh-info { text-align: right; font-size: 12px; color: #506080; margin-bottom: 10px; }

.spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid rgba(100,200,255,0.2); border-top-color: #64c8ff; border-radius: 50%; animation: spin 0.8s linear infinite; }
.spinner.large { width: 28px; height: 28px; border-width: 3px; margin-bottom: 12px; }
@keyframes spin { to { transform: rotate(360deg); } }

.risk-summary { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin-bottom: 14px; }
.risk-card { background: rgba(20,25,50,0.8); border-radius: 10px; padding: 12px; text-align: center; }
.risk-card.extreme { border: 1px solid rgba(255,0,0,0.3); }
.risk-card.high { border: 1px solid rgba(255,152,0,0.3); }
.risk-card.medium { border: 1px solid rgba(255,193,7,0.3); }
.risk-card.low { border: 1px solid rgba(76,175,80,0.3); }
.risk-card.info { border: 1px solid rgba(100,200,255,0.2); }
.risk-num { display: block; font-size: 28px; font-weight: 700; }
.risk-card.extreme .risk-num { color: #ff5252; }
.risk-card.high .risk-num { color: #ff9800; }
.risk-card.medium .risk-num { color: #ffc107; }
.risk-card.low .risk-num { color: #4caf50; }
.risk-card.info .risk-num { color: #64c8ff; font-size: 22px; }
.risk-label { font-size: 11px; color: #606080; }

.pred-table { background: rgba(20,25,50,0.8); border: 1px solid rgba(255,152,0,0.12); border-radius: 10px; overflow: hidden; margin-bottom: 14px; }
.table-hint { font-size: 11px; color: #506080; padding: 8px 12px; background: rgba(255,152,0,0.03); border-bottom: 1px solid rgba(255,152,0,0.05); }
.table-scroll { max-height: 550px; overflow-y: auto; }
.table-scroll::-webkit-scrollbar { width: 6px; }
.table-scroll::-webkit-scrollbar-thumb { background: rgba(255,152,0,0.15); border-radius: 3px; }

table { width: 100%; border-collapse: collapse; }
th { background: rgba(255,152,0,0.05); padding: 10px 10px; font-size: 12px; color: #8090a0; text-align: left; position: sticky; top: 0; z-index: 1; }
td { padding: 9px 10px; font-size: 13px; color: #b0c0d0; border-top: 1px solid rgba(100,200,255,0.04); }
tr.risk-极高 { background: rgba(255,0,0,0.06); }
tr.risk-高 { background: rgba(255,152,0,0.04); }
tr.risk-中 { background: rgba(255,193,7,0.03); }
tr.risk-低 td { color: #8090a0; }

tbody tr { cursor: pointer; transition: background 0.15s; }
tbody tr:hover { background: rgba(255,152,0,0.08) !important; }

.coord-cell { font-family: 'Consolas','Monaco',monospace; font-size: 12px; color: #80d0ff; }
.province-cell { color: #ffab40; font-weight: 500; }
.region-cell { font-size: 11px; color: #708090; }

.badge { padding: 2px 10px; border-radius: 10px; font-size: 11px; font-weight: 600; }
.badge-极高 { background: rgba(255,0,0,0.15); color: #ff5252; }
.badge-高 { background: rgba(255,152,0,0.15); color: #ff9800; }
.badge-中 { background: rgba(255,193,7,0.15); color: #ffc107; }
.badge-低 { background: rgba(76,175,80,0.15); color: #4caf50; }

.confidence-bar { display: flex; align-items: center; gap: 6px; min-width: 70px; }
.confidence-fill { height: 4px; background: linear-gradient(90deg, rgba(255,152,0,0.3), #ff9800); border-radius: 2px; min-width: 4px; }
.confidence-bar span { font-size: 12px; color: #c09040; white-space: nowrap; }

.backtest-link { text-align: center; margin-bottom: 14px; }
.link-btn {
  display: inline-block;
  padding: 8px 24px;
  background: linear-gradient(135deg, rgba(255,152,0,0.1), rgba(100,200,255,0.05));
  border: 1px solid rgba(255,152,0,0.2);
  border-radius: 8px;
  color: #c0a0a0;
  text-decoration: none;
  font-size: 14px;
}
.link-btn:hover { background: rgba(255,152,0,0.18); color: #ff9800; }

.disclaimer {
  margin-top: 16px;
  padding: 12px;
  background: rgba(255,152,0,0.05);
  border: 1px solid rgba(255,152,0,0.15);
  border-radius: 8px;
  font-size: 12px;
  color: #806040;
  line-height: 1.6;
}

.empty-state { text-align: center; padding: 60px; color: #506080; font-size: 16px; display: flex; flex-direction: column; align-items: center; gap: 12px; }
.empty-icon { font-size: 40px; }
.loading-state { text-align: center; padding: 60px; color: #ff9800; font-size: 15px; display: flex; flex-direction: column; align-items: center; gap: 12px; }
</style>
