<template>
  <div class="fp-view">
    <div class="header">
      <h2>🌍 地震危险性预报（第一性原理）</h2>
      <div class="controls">
        <label>震级阈值 M≥</label>
        <select v-model.number="magThreshold" class="num-input">
          <option :value="5">5.0</option>
          <option :value="6">6.0</option>
          <option :value="7">7.0</option>
        </select>
        <label>预报周期</label>
        <div class="period-btns">
          <button v-for="d in [7, 30, 90, 365]" :key="d"
                  :class="['period-btn', days === d ? 'active' : '']"
                  @click="days = d; loadPredictions()">
            {{ d === 365 ? '1年' : d + '天' }}
          </button>
        </div>
        <button @click="loadPredictions" :disabled="loading" class="btn-run">
          <span v-if="loading" class="spinner"></span>
          {{ loading ? '计算中...' : '刷新预报' }}
        </button>
      </div>
    </div>

    <!-- 全球活动率概览 -->
    <div class="rate-summary" v-if="result">
      <div class="rate-card">
        <span class="rate-num">{{ result.global_rate?.m5 || 0 }}</span>
        <span class="rate-label">全球 M≥5 活动率（次/年）</span>
      </div>
      <div class="rate-card">
        <span class="rate-num">{{ result.global_rate?.m6 || 0 }}</span>
        <span class="rate-label">全球 M≥6 活动率（次/年）</span>
      </div>
      <div class="rate-card">
        <span class="rate-num">{{ result.global_rate?.m7 || 0 }}</span>
        <span class="rate-label">全球 M≥7 活动率（次/年）</span>
      </div>
      <div class="rate-card info">
        <span class="rate-num">{{ result.total_predictions || 0 }}</span>
        <span class="rate-label">本次预测点数</span>
      </div>
    </div>

    <!-- 活跃余震序列：短期最高优先级 -->
    <div class="aftershock-panel" v-if="aftershocks.length > 0">
      <div class="af-head">
        <span class="af-title">🚨 活跃余震序列</span>
        <span class="af-sub">未来 7 天 M≥5 · 经验概率（同震级主震实测频率）</span>
      </div>
      <div class="af-list">
        <div v-for="(a, i) in aftershocks.slice(0, 6)" :key="i" class="af-item"
             @click="flyToLocation(a.lat, a.lon)">
          <div class="af-mag">M{{ a.mag }}</div>
          <div class="af-body">
            <div class="af-loc">{{ a.location }} <span class="af-coord">{{ formatCoord(a.lat, a.lon) }}</span></div>
            <div class="af-meta">
              主震后 {{ a.elapsed_days.toFixed(1) }} 天
              <span v-if="a.likely_range" class="af-range">
                · 未来 7 天预期 {{ a.likely_range[1] }} 次（区间 {{ a.likely_range[0] }}–{{ a.likely_range[2] }}）
              </span>
            </div>
          </div>
          <div class="af-prob">
            <span class="af-prob-num">{{ ((a.prob_empirical ?? a.prob) * 100).toFixed(0) }}%</span>
            <span class="af-prob-label">M≥5</span>
          </div>
        </div>
      </div>
      <div class="af-note">
        大震后数周内，震区短临风险由余震主导，而非长期背景率。概率取历史同震级主震的实测频率，
        <b>并按 Omori 衰减折算到当前窗口</b>——首周的 68% 到第 27 天只剩约 4%，不折算会造成严重过度预警。
        泊松点估计对过度离散的余震数据同样偏乐观，所以请看区间而不是单点。
      </div>
    </div>

    <!-- 预测表格 -->
    <div class="pred-table" v-if="result && result.top_predictions?.length > 0">
      <div class="table-hint">
        💡 <strong>概率</strong>为未来 {{ days }} 天该 55km 网格发生 M≥{{ magThreshold.toFixed(1) }} 地震的可能性（长期背景 + 余震叠加）；
        <strong>年化</strong>是换算成年化超越概率，使不同预报周期可比，也是风险分级的依据（≥20% 极高 / ≥5% 高 / ≥1% 中）；
        <strong>主要驱动</strong>说明这个高风险是附近大震的余震残留，还是区域长期背景活动；
        <strong>构造上限</strong>是该网格所处构造带物理上可能的最大震级（最坏情况，不是"将会发生"）；
        <strong>50年概率</strong>是长期抗震设防参考量，与短期余震风险是两件事。
        同一震区只列一次，已按构造区去重。
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>风险等级</th>
              <th>震区</th>
              <th>坐标</th>
              <th>概率 / 年化</th>
              <th>主要驱动</th>
              <th>构造上限</th>
              <th>50年M≥6</th>
              <th>50年M≥7</th>
              <th>年活动率</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(p, i) in result.top_predictions" :key="i"
                :class="'risk-' + (p.risk_level || '低')"
                @click="flyToLocation(p.lat, p.lon)"
                :title="'点击在地图中定位: ' + formatCoord(p.lat, p.lon)">
              <td><span :class="'badge badge-' + (p.risk_level || '低')">{{ p.risk_level || '低' }}</span></td>
              <td class="location-cell">{{ p.location || formatCoord(p.lat, p.lon) }}</td>
              <td class="coord-cell">{{ formatCoord(p.lat, p.lon) }}</td>
              <td>
                <div class="prob-bar">
                  <div class="prob-fill" :style="{ width: Math.min(100, (p.probability || 0) * 500) + '%' }"></div>
                  <span>{{ formatProb(p.probability) }}</span>
                </div>
                <div class="ann-hint">年化 {{ formatProb(p.probability_annualised) }}</div>
              </td>
              <td>
                <span :class="['driver', (p.aftershock_share || 0) >= 0.5 ? 'driver-af' : 'driver-bg']">
                  {{ p.driver || '—' }}
                </span>
                <div class="ann-hint" v-if="p.aftershock_share != null">余震占 {{ ((p.aftershock_share || 0) * 100).toFixed(0) }}%</div>
              </td>
              <td><strong class="cap-mag">M{{ (p.m_capable ?? p.magnitude ?? 0).toFixed(1) }}</strong></td>
              <td>{{ p.p50_m6 != null ? (p.p50_m6 * 100).toFixed(0) + '%' : '—' }}</td>
              <td>{{ p.p50_m7 != null ? (p.p50_m7 * 100).toFixed(1) + '%' : '—' }}</td>
              <td>{{ (p.rate_per_year ?? 0).toFixed(4) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="loading-state" v-if="loading">
      <span class="spinner large"></span>
      正在计算第一性原理地震危险性...
    </div>
    <div class="empty-state" v-if="!result && !loading">
      <span class="empty-icon">🌍</span>
      加载中...
    </div>

    <!-- 免责声明 -->
    <div class="disclaimer">
      ⚠️ 本系统输出<strong>概率性地震危险性评估，非确定性预报</strong>。它回答"某地某时段内发生某量级以上地震的可能性有多大"，
      不预测具体地震的时间、地点与震级。<br>
      · <strong>模型构成</strong>：多尺度高斯核空间场（8 个尺度 0.2°–3.0°，EM 拟合权重）＋ ETAS 余震（Omori-Utsu 时间衰减 + Ogata 空间核，参数由 2000–2019 目录实测标定）＋ 观测锚定绝对率（M≥5/6/7 = 1500/150/15 次/年）。<br>
      · <strong>严格时间分离验证</strong>：参数只用 ≤2017 拟合，2017–2022 校验选模，2022–2026 测试集只跑一次。Top1% 捕获率 M≥5 59.4%／M≥6 61.5%（随机期望 1%），信息增益 4.6／4.6 bit/事件。<br>
      · <strong>构造上限震级</strong>是物理最坏情况，不代表近期会发生。早期版本把"50 年累积矩等效震级"误标为"50 年最大预期震级"，会严重低估长复发周期陆内源（藏北：矩等效 M6.1，构造上限 M8.0），本版已拆分更正。<br>
      · <strong>网格 0.5°（约 55km）</strong>，不能用于判断某个街道、某栋楼的风险。<br>
      · 实际防灾减灾请以中国地震局等官方机构的预警信息为准。
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { formatCoord } from '../utils/format.js'
import { useRouter } from 'vue-router'

const router = useRouter()
const magThreshold = ref(5)
const days = ref(7)
const loading = ref(false)
const result = ref(null)
const aftershocks = ref([])

function formatProb(p) {
  const v = (p || 0) * 100
  // 余震序列的年化概率会顶到 100%，写成 "100.0%" 会让人误读成"必然发生"
  if (v >= 99.95) return '>99.9%'
  if (v >= 10) return v.toFixed(1) + '%'
  if (v >= 1) return v.toFixed(2) + '%'
  if (v >= 0.01) return v.toFixed(3) + '%'
  return v.toFixed(4) + '%'
}

async function loadAftershocks() {
  try {
    const r = await fetch('/api/fp/aftershocks?days=7&min_mainshock_mag=6.0')
    if (!r.ok) return
    const d = await r.json()
    aftershocks.value = (d.sequences || []).filter(a => (a.prob_empirical ?? a.prob ?? 0) >= 0.005)
  } catch (e) {
    console.warn('aftershocks unavailable:', e)
  }
}

async function loadPredictions() {
  loading.value = true
  result.value = null
  try {
    const topK = 100
    const r = await fetch(`/api/fp/predictions?m=${magThreshold.value}&days=${days.value}&top_k=${topK}`)
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    result.value = await r.json()
  } catch (e) {
    console.error('FP predictions error:', e)
    alert('预测计算失败: ' + (e.message || e))
  } finally {
    loading.value = false
  }
}

function flyToLocation(lat, lon) {
  router.push({ name: 'Map', query: { lat: lat?.toFixed(2), lon: lon?.toFixed(2), zoom: '6' } })
}

onMounted(() => {
  loadPredictions()
  loadAftershocks()
})
</script>

<style scoped>
.fp-view { max-width: 1200px; margin: 0 auto; }
.header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }
h2 { font-size: 20px; color: #64c8ff; margin: 0; }
.controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.controls label { font-size: 13px; color: #8080a0; }
.num-input {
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
.period-btns { display: flex; gap: 4px; }
.period-btn {
  padding: 4px 10px;
  background: rgba(20,25,50,0.8);
  border: 1px solid rgba(100,200,255,0.25);
  border-radius: 6px;
  color: #8090a0;
  font-size: 12px;
  cursor: pointer;
  transition: all 0.2s;
}
.period-btn:hover { border-color: rgba(100,200,255,0.5); }
.period-btn.active { background: rgba(100,200,255,0.2); color: #64c8ff; border-color: rgba(100,200,255,0.5); font-weight: 600; }
.btn-run { padding: 6px 18px; background: linear-gradient(135deg, rgba(100,200,255,0.2), rgba(100,200,255,0.1)); border: 1px solid rgba(100,200,255,0.3); border-radius: 8px; color: #64c8ff; cursor: pointer; display: flex; align-items: center; gap: 6px; }
.btn-run:hover { background: rgba(100,200,255,0.25); }
.btn-run:disabled { opacity: 0.5; cursor: not-allowed; }

.rate-summary { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
.rate-card { background: rgba(20,25,50,0.8); border-radius: 10px; padding: 14px; text-align: center; border: 1px solid rgba(100,200,255,0.15); }
.rate-card.info { border: 1px solid rgba(76,175,80,0.2); }
.rate-num { display: block; font-size: 30px; font-weight: 700; color: #64c8ff; }
.rate-card.info .rate-num { color: #66bb6a; }
.rate-label { font-size: 12px; color: #606080; }

.pred-table { background: rgba(20,25,50,0.8); border: 1px solid rgba(100,200,255,0.1); border-radius: 10px; overflow: hidden; margin-bottom: 16px; }
.table-hint { font-size: 11px; color: #506080; padding: 8px 12px; background: rgba(100,200,255,0.03); border-bottom: 1px solid rgba(100,200,255,0.05); }
.table-scroll { max-height: 600px; overflow-y: auto; }
table { width: 100%; border-collapse: collapse; }
th { background: rgba(100,200,255,0.05); padding: 10px 12px; font-size: 12px; color: #8090a0; text-align: left; position: sticky; top: 0; z-index: 1; }
td { padding: 10px 12px; font-size: 13px; color: #b0c0d0; border-top: 1px solid rgba(100,200,255,0.05); }
tr.risk-极高 { background: rgba(255,0,0,0.06); }
tr.risk-高 { background: rgba(255,152,0,0.04); }
tr.risk-中 { background: rgba(255,193,7,0.03); }
tr.risk-低 td { color: #8090a0; }
tbody tr { cursor: pointer; transition: background 0.15s; }
tbody tr:hover { background: rgba(100,200,255,0.08) !important; }
.location-cell { color: #ffab40; font-weight: 500; white-space: nowrap; }
.coord-cell { font-family: 'Consolas', 'Monaco', monospace; font-size: 11px; color: #6080a0; }
.badge { padding: 2px 10px; border-radius: 10px; font-size: 11px; font-weight: 600; }
.badge-极高 { background: rgba(255,0,0,0.15); color: #ff5252; }
.badge-高 { background: rgba(255,152,0,0.15); color: #ff9800; }
.badge-中 { background: rgba(255,193,7,0.15); color: #ffc107; }
.badge-低 { background: rgba(76,175,80,0.15); color: #4caf50; }
.prob-bar { display: flex; align-items: center; gap: 6px; min-width: 130px; }
.prob-fill { height: 4px; background: linear-gradient(90deg, rgba(255,152,0,0.4), #ff9800); border-radius: 2px; min-width: 4px; }
.prob-bar span { font-size: 12px; color: #ffb74d; white-space: nowrap; }
.cap-mag { color: #ff5252; }
.pct-cell { font-family: 'Consolas', 'Monaco', monospace; color: #a0b8d0; font-size: 12px; }
.af-range { color: #906060; }
.ann-hint { font-size: 10px; color: #607080; margin-top: 2px; }
.driver { font-size: 11px; padding: 2px 7px; border-radius: 8px; white-space: nowrap; }
.driver-af { background: rgba(255,82,82,0.12); color: #ff8a80; }
.driver-bg { background: rgba(100,200,255,0.1); color: #82b1ff; }

/* 活跃余震序列 */
.aftershock-panel {
  background: rgba(255,60,60,0.06);
  border: 1px solid rgba(255,82,82,0.25);
  border-radius: 10px;
  padding: 12px 14px;
  margin-bottom: 16px;
}
.af-head { display: flex; align-items: baseline; gap: 10px; margin-bottom: 10px; }
.af-title { font-size: 14px; font-weight: 700; color: #ff5252; }
.af-sub { font-size: 11px; color: #804040; }
.af-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 8px; }
.af-item {
  display: flex; align-items: center; gap: 10px;
  background: rgba(20,25,50,0.6);
  border: 1px solid rgba(255,82,82,0.15);
  border-radius: 8px; padding: 8px 10px; cursor: pointer;
  transition: all 0.15s;
}
.af-item:hover { border-color: rgba(255,82,82,0.45); background: rgba(255,82,82,0.08); }
.af-mag { font-size: 15px; font-weight: 700; color: #ff5252; min-width: 40px; }
.af-body { flex: 1; min-width: 0; }
.af-loc { font-size: 12px; color: #b0c0d0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.af-coord { font-family: 'Consolas', 'Monaco', monospace; font-size: 10px; color: #6080a0; }
.af-meta { font-size: 10px; color: #607080; }
.af-prob { text-align: right; }
.af-prob-num { display: block; font-size: 17px; font-weight: 700; color: #ffb74d; }
.af-prob-label { font-size: 10px; color: #806040; }
.af-note { font-size: 11px; color: #804040; margin-top: 8px; line-height: 1.5; }

.disclaimer { margin-top: 20px; padding: 14px; background: rgba(255,152,0,0.05); border: 1px solid rgba(255,152,0,0.15); border-radius: 8px; font-size: 12px; color: #806040; line-height: 1.6; }
.empty-state { text-align: center; padding: 60px; color: #506080; font-size: 16px; display: flex; flex-direction: column; align-items: center; gap: 12px; }
.empty-icon { font-size: 40px; }
.loading-state { text-align: center; padding: 60px; color: #ff9800; font-size: 15px; display: flex; flex-direction: column; align-items: center; gap: 12px; }
.spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid rgba(100,200,255,0.2); border-top-color: #64c8ff; border-radius: 50%; animation: spin 0.8s linear infinite; }
.spinner.large { width: 28px; height: 28px; border-width: 3px; margin-bottom: 12px; }
@keyframes spin { to { transform: rotate(360deg); } }
</style>
