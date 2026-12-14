<template>
  <div class="backtest-view">
    <div class="scope-note">
      ⚠️ 下方 SMT 卡片回测的是 v5 场论引擎的 walk-forward，<b>不是</b> v2.1 冻结基线的认证指标。
      认证口径（Molchan / 信息增益）见上方「认证指标」与 <code>rolling_backtest.py</code>。
    </div>

    <div class="cert-panel" v-if="certified && certified.skill">
      <div class="cert-title">🏅 v2.1.1 认证指标 · TEST 2022–2026.85（只跑一次，不参与任何选择）</div>
      <div class="cert-grid">
        <div class="cert-card" v-for="m in ['M5', 'M6', 'M7']" :key="m">
          <div class="cert-mag">{{ m }}</div>
          <div class="cert-row">
            <span>Top1% 捕捉</span>
            <b>{{ certNum(certified.skill.spatial_top1pct_capture?.[m]?.new) }}%</b>
          </div>
          <div class="cert-row">
            <span>信息增益</span>
            <b>{{ certNum(certified.skill.spatial_top1pct_capture?.[m]?.ig_new, 3) }} bit</b>
          </div>
          <div class="cert-row">
            <span>滚动加权</span>
            <b>{{ certRoll(m) }}%</b>
          </div>
        </div>
      </div>
      <div class="cert-foot">
        随机盲猜需要约 26 个格子才等价于模型给出的 1 个格子（2^4.72≈26）。
        完整复核：<code>python eval_production.py</code> / <code>rolling_backtest.py</code>
      </div>
    </div>
    <div class="header">
      <h2>📊 Walk-Forward 回测 — SMT 三维验证标准</h2>
      <div class="controls">
        <label>区域</label>
        <select v-model="chinaOnly" class="sel-region">
          <option :value="false">🌍 全球</option>
          <option :value="true">🇨🇳 中国</option>
        </select>

        <label>回测天数</label>
        <input type="number" v-model.number="days" :min="1" :max="365" step="1"
               class="num-input" @keyup.enter="runBacktest" />
        <span class="input-hint">天</span>

        <label>M≥</label>
        <input type="number" v-model.number="minMag" :min="0" :max="9" step="0.1"
               class="num-input sm" @keyup.enter="runBacktest" />

        <label>窗口</label>
        <input type="number" v-model.number="windowDays" :min="1" :max="30" step="1"
               class="num-input sm" @keyup.enter="runBacktest" />
        <span class="input-hint">天</span>

        <label>Top-K</label>
        <input type="number" v-model.number="topK" :min="5" :max="200" step="5"
               class="num-input sm" @keyup.enter="runBacktest" />

        <label>距离阈值</label>
        <input type="number" v-model.number="distKm" :min="50" :max="500" step="10"
               class="num-input" @keyup.enter="runBacktest" />
        <span class="input-hint">km</span>

        <button @click="runBacktest" :disabled="loading" class="btn-run">
          <span v-if="loading" class="spinner"></span>
          {{ loading ? '计算中...' : '运行回测' }}
        </button>

        <button v-if="result" @click="exportResult" class="btn-export">
          📥 导出
        </button>
      </div>
    </div>

    <!-- SMT v2.0 标准提示 -->
    <div class="standard-banner" v-if="result">
      🏛️ <strong>SMT v2.0 多级评估</strong>：A=≤100km/±0.5 | B=≤200km/±1.0（SMT标准） | C=≤300km/±1.5 | Walk-Forward纯未来验证
      <span class="standard-pass" v-if="(result.accuracy.tier_b?.precision || 0) >= 60">✅ SMT-B 命中率达标 (≥60%)</span>
      <span class="standard-fail" v-else>⚠️ SMT-B {{ result.accuracy.tier_b?.precision || 0 }}% (目标≥60%)</span>
    </div>

    <div class="refresh-info" v-if="result && result.timestamp">
      📡 回测时间: {{ formatTimestamp(result.timestamp) }}
    </div>

    <!-- SMT v2.0 三级指标面板 -->
    <div class="tier-panel" v-if="result">
      <h3>🎯 SMT v2.0 三级命中率</h3>
      <div class="tier-grid">
        <div class="tier-card tier-a" v-if="result.accuracy.tier_a">
          <span class="tier-badge">SMT-A 精确命中</span>
          <span class="tier-threshold">≤100km | |ΔM|≤0.5</span>
          <div class="tier-metrics">
            <div class="tier-metric">
              <span class="tier-num tier-a-num">{{ result.accuracy.tier_a.precision }}%</span>
              <span class="tier-sub">精确率 P</span>
            </div>
            <div class="tier-metric">
              <span class="tier-num">{{ result.accuracy.tier_a.recall }}%</span>
              <span class="tier-sub">召回率 R</span>
            </div>
            <div class="tier-metric">
              <span class="tier-num tier-f1">{{ result.accuracy.tier_a.f1 }}</span>
              <span class="tier-sub">F1 综合</span>
            </div>
          </div>
          <span class="tier-hits">{{ result.accuracy.tier_a.hits }} / {{ result.accuracy.total_predictions }} preds</span>
        </div>
        <div class="tier-card tier-b" v-if="result.accuracy.tier_b">
          <span class="tier-badge">SMT-B 标准命中</span>
          <span class="tier-threshold">≤200km | |ΔM|≤1.0 — SMT标准</span>
          <div class="tier-metrics">
            <div class="tier-metric">
              <span class="tier-num tier-b-num">{{ result.accuracy.tier_b.precision }}%</span>
              <span class="tier-sub">精确率 P</span>
            </div>
            <div class="tier-metric">
              <span class="tier-num">{{ result.accuracy.tier_b.recall }}%</span>
              <span class="tier-sub">召回率 R</span>
            </div>
            <div class="tier-metric">
              <span class="tier-num tier-f1">{{ result.accuracy.tier_b.f1 }}</span>
              <span class="tier-sub">F1 综合</span>
            </div>
          </div>
          <span class="tier-hits">{{ result.accuracy.tier_b.hits }} / {{ result.accuracy.total_predictions }} preds</span>
        </div>
        <div class="tier-card tier-c" v-if="result.accuracy.tier_c">
          <span class="tier-badge">SMT-C 趋势命中</span>
          <span class="tier-threshold">≤300km | |ΔM|≤1.5</span>
          <div class="tier-metrics">
            <div class="tier-metric">
              <span class="tier-num tier-c-num">{{ result.accuracy.tier_c.precision }}%</span>
              <span class="tier-sub">精确率 P</span>
            </div>
            <div class="tier-metric">
              <span class="tier-num">{{ result.accuracy.tier_c.recall }}%</span>
              <span class="tier-sub">召回率 R</span>
            </div>
            <div class="tier-metric">
              <span class="tier-num tier-f1">{{ result.accuracy.tier_c.f1 }}</span>
              <span class="tier-sub">F1 综合</span>
            </div>
          </div>
          <span class="tier-hits">{{ result.accuracy.tier_c.hits }} / {{ result.accuracy.total_predictions }} preds</span>
        </div>
      </div>
    </div>

    <!-- 加权与基线 -->
    <div class="weighted-panel" v-if="result">
      <h3>⚖️ 加权综合 &amp; 基线对比</h3>
      <div class="weighted-grid">
        <div class="weighted-card">
          <span class="w-label">W-SMT 加权得分</span>
          <span class="w-value" :class="wSmtClass">{{ result.accuracy.w_smt || 0 }}%</span>
          <span class="w-desc">震级加权(M≥7:4x, M6-7:2x) × 时间衰减(0-1d:1.0, 1-3d:0.8, 3-7d:0.5)</span>
        </div>
        <div class="weighted-card">
          <span class="w-label">Molchan Gain 增益</span>
          <span class="w-value" :class="gainClass">{{ result.accuracy.molchan_gain || 0 }}x</span>
          <span class="w-desc">SMT-B精确率 / 随机基线 (Gain>1=优于随机, Gain>5=显著有效)</span>
        </div>
        <div class="weighted-card">
          <span class="w-label">R-Score 技能得分</span>
          <span class="w-value" :class="rScoreClass">{{ result.accuracy.r_score || 0 }}%</span>
          <span class="w-desc">SMT-B P - 虚报率FAR (−∞~+100, >0=有技能, >30=显著)</span>
        </div>
        <div class="weighted-card">
          <span class="w-label">空间命中率</span>
          <span class="w-value" :class="spatialClass">{{ result.accuracy.spatial_hr || 0 }}%</span>
          <span class="w-desc">{{ result.accuracy.total_spatial_all || (result.accuracy.tier_c.hits + result.accuracy.spatial_hits) || 0 }} hits / {{ result.accuracy.total_predictions }} preds (SMT-C + 纯空间命中)</span>
        </div>
      </div>
    </div>

    <!-- 旧版 vs 新版 对比表 -->
    <div class="comparison-panel" v-if="result && result.accuracy.legacy">
      <h3>📊 旧版 vs v2.0 计算方法对比</h3>
      <div class="comparison-table-wrap">
        <table class="comparison-table">
          <thead>
            <tr>
              <th>指标</th>
              <th class="col-legacy">旧版算法<br><small>每预测独立匹配<br>200km/±1.0 无贪心去重</small></th>
              <th class="col-new">v2.0 SMT-B<br><small>贪心去重 + 多级分层<br>200km/±1.0 SMT标准</small></th>
              <th class="col-delta">差异</th>
              <th>说明</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="label-col">SMT命中数</td>
              <td class="col-legacy highlight">{{ result.accuracy.legacy.smt_hits }}</td>
              <td class="col-new highlight">{{ result.accuracy.tier_b.hits }}</td>
              <td class="col-delta smt-delta">{{ (result.accuracy.legacy.smt_hits - result.accuracy.tier_b.hits) > 0 ? '+' : '' }}{{ result.accuracy.legacy.smt_hits - result.accuracy.tier_b.hits }}</td>
              <td class="note-col">{{ (result.accuracy.legacy.smt_hits - result.accuracy.tier_b.hits) > 0 ? '旧版更高（一事件多次匹配）' : 'v2.0去重更保守' }}</td>
            </tr>
            <tr>
              <td class="label-col">SMT命中率</td>
              <td class="col-legacy hr-value">{{ result.accuracy.legacy.smt_hr }}%</td>
              <td class="col-new hr-value">{{ result.accuracy.tier_b.precision }}%</td>
              <td class="col-delta smt-hr-delta" :class="smtHrDelta >= 0 ? 'positive' : 'negative'">{{ smtHrDelta >= 0 ? '+' : '' }}{{ smtHrDelta }}%</td>
              <td class="note-col">v2.0更严格精确</td>
            </tr>
            <tr>
              <td class="label-col">空间命中数</td>
              <td class="col-legacy highlight">{{ result.accuracy.legacy.spatial_hits }}</td>
              <td class="col-new highlight">{{ result.accuracy.total_spatial_all || (result.accuracy.tier_c.hits + result.accuracy.spatial_hits) }}</td>
              <td class="col-delta spatial-delta">{{ (result.accuracy.legacy.spatial_hits - (result.accuracy.total_spatial_all || (result.accuracy.tier_c.hits + result.accuracy.spatial_hits))) > 0 ? '+' : '' }}{{ result.accuracy.legacy.spatial_hits - (result.accuracy.total_spatial_all || (result.accuracy.tier_c.hits + result.accuracy.spatial_hits)) }}</td>
              <td class="note-col">{{ result.accuracy.legacy.spatial_hits > (result.accuracy.total_spatial_all || 0) ? '无贪心去重时一事件可匹配多预测' : '贪心去重后各预测独立' }}</td>
            </tr>
            <tr>
              <td class="label-col">空间命中率</td>
              <td class="col-legacy hr-value">{{ result.accuracy.legacy.spatial_hr }}%</td>
              <td class="col-new hr-value">{{ result.accuracy.spatial_hr }}%</td>
              <td class="col-delta spatial-hr-delta" :class="spatialHrDelta >= 0 ? 'positive' : 'negative'">{{ spatialHrDelta >= 0 ? '+' : '' }}{{ spatialHrDelta }}%</td>
              <td class="note-col">v2.0: SMT-C(300km)+纯空间命中 合计</td>
            </tr>
            <tr>
              <td class="label-col">事件数/预测数</td>
              <td class="col-legacy" colspan="2" style="text-align:center;">{{ result.accuracy.total_predictions }}p / {{ result.accuracy.total_real_events }}e</td>
              <td class="col-delta">—</td>
              <td class="note-col">同一基础数据</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- 汇总 -->
    <div class="accuracy-panel" v-if="result">
      <div class="acc-card">
        <span class="acc-label">覆盖 / 真实事件</span>
        <span class="acc-value" style="font-size: 22px;">{{ result.accuracy.total_days }}天 / {{ result.accuracy.total_real_events }}件</span>
        <span class="acc-detail">Walk-Forward滑动窗口</span>
        <span class="acc-formula">M≥{{ result.params.min_magnitude }}, Top-K={{ result.params.top_k }}, 窗口={{ result.params.window_days }}天</span>
      </div>
    </div>

    <!-- 漏报/虚报/误报 — 核心验证指标 -->
    <div class="audit-panel" v-if="result">
      <h3>📋 审核指标 (漏报 / 虚报 / 误报)</h3>
      <div class="audit-grid">
        <div class="audit-card missed">
          <span class="audit-title">🔴 漏报 (Miss)</span>
          <span class="audit-value">{{ result.accuracy.total_missed }} 件</span>
          <span class="audit-rate">漏报率 {{ result.accuracy.miss_rate }}%</span>
          <span class="audit-desc">
            实际发生但未被任何预测命中的地震
            <template v-if="result.accuracy.miss_rate <= 30">— ✅ 达标 (≤30%)</template>
            <template v-else>— ⚠️ 超标 (>30%)</template>
          </span>
        </div>
        <div class="audit-card false">
          <span class="audit-title">🟡 虚报 (False Alarm)</span>
          <span class="audit-value">{{ result.accuracy.total_false_alarms }} 条</span>
          <span class="audit-rate">虚报率 {{ result.accuracy.false_alarm_rate }}%</span>
          <span class="audit-desc">
            预测发出但实际未发生地震
            <template v-if="result.accuracy.false_alarm_rate <= 50">— ✅ 可接受 (≤50%)</template>
            <template v-else>— ⚠️ 偏高 (>50%)</template>
          </span>
        </div>
        <div class="audit-card wrong">
          <span class="audit-title">🟠 误报 (Wrong)</span>
          <span class="audit-value">{{ result.accuracy.total_wrong }} 条</span>
          <span class="audit-rate">误报率 {{ result.accuracy.wrong_rate }}%</span>
          <span class="audit-desc">
            位置匹配但震级偏差超标
            <template v-if="result.accuracy.wrong_rate <= 20">— ✅ 正常 (≤20%)</template>
            <template v-else>— ⚠️ 偏高 (>20%)</template>
          </span>
        </div>
        <div class="audit-card summary">
          <span class="audit-title">📊 综合评估</span>
          <span class="audit-value" style="font-size: 18px;">
            {{ result.accuracy.total_predictions }}预测 / {{ result.accuracy.total_real_events }}事件
          </span>
          <span class="audit-rate">
            命中 A={{ result.accuracy.tier_a?.hits || 0 }} B={{ result.accuracy.tier_b?.hits || 0 }} C={{ result.accuracy.tier_c?.hits || 0 }}
          </span>
          <span class="audit-desc">
            SMT-B P={{ result.accuracy.tier_b?.precision || 0 }}% | F1={{ result.accuracy.tier_b?.f1 || 0 }}
            | W-SMT={{ result.accuracy.w_smt || 0 }}% | Gain={{ result.accuracy.molchan_gain || 0 }}x
            | 漏报 {{ result.accuracy.miss_rate }}% | 虚报 {{ result.accuracy.false_alarm_rate }}%
          </span>
        </div>
      </div>
    </div>

    <!-- 漏报明细 -->
    <div class="wrong-section" v-if="result && result.missed_events && result.missed_events.length > 0">
      <h3>🔴 漏报明细 (最近 10 件)</h3>
      <div class="wrong-grid" style="max-height: 300px; overflow-y: auto;">
        <div v-for="(w, i) in result.missed_events.slice(0, 10)" :key="'m'+i" class="wrong-card missed-card">
          <span>{{ w.date }}: M{{ w.magnitude?.toFixed(1) || '-' }} @ ({{ w.lat?.toFixed(2) }}, {{ w.lon?.toFixed(2) }}) — {{ w.place }}</span>
        </div>
      </div>
    </div>

    <!-- 每日结果 -->
    <div class="daily-section" v-if="result && result.daily_breakdown && result.daily_breakdown.length > 0">
      <h3>📅 每日回测明细 (最近 {{ result.daily_breakdown.length }} 天)</h3>
      <div class="daily-legend">
        <span>🟢 SMT-B P ≥ 50%</span>
        <span>🟡 SMT-B P 20-50%</span>
        <span>🔴 SMT-B P &lt; 20%</span>
        <span>🔵 F1评分</span>
        <span>⭐ Gain增益</span>
      </div>
      <div class="daily-grid">
        <div v-for="d in result.daily_breakdown" :key="d.date"
             class="daily-card"
             :class="{ 'daily-good': d.tier_b_p >= 50, 'daily-ok': d.tier_b_p >= 20 && d.tier_b_p < 50, 'daily-low': d.tier_b_p < 20 }">
          <div class="daily-date">{{ d.date }}</div>
          <div class="daily-stats">
            <span>SMT: <strong>A={{ d.hits_a || 0 }}/B={{ d.hits_b || 0 }}/C={{ d.hits_c || 0 }}</strong></span>
            <span class="daily-hr">B-P={{ d.tier_b_p?.toFixed(1) || 0 }}%</span>
            <span>F1={{ d.tier_b_f1 }} | Gain={{ d.molchan_gain_b }}x</span>
            <span>事件: {{ d.n_future_events }} | 漏{{ d.n_missed || 0 }} 虚{{ d.n_false_alarms || 0 }}</span>
          </div>
        </div>
      </div>
    </div>

    <!-- 三级命中详情 -->
    <div class="matches-section" v-if="result && hasMatches">
      <h3>🎯 SMT 分级命中详情</h3>
      <div class="match-tabs">
        <button @click="matchTab='a'" :class="{active:matchTab==='a'}">SMT-A 精确 ({{ result.matches_a?.length || 0 }})</button>
        <button @click="matchTab='b'" :class="{active:matchTab==='b'}">SMT-B 标准 ({{ result.matches_b?.length || 0 }})</button>
        <button @click="matchTab='c'" :class="{active:matchTab==='c'}">SMT-C 趋势 ({{ result.matches_c?.length || 0 }})</button>
      </div>
      <div class="matches-grid">
        <div v-for="(m, i) in currentMatches" :key="'m'+i" class="match-card" :class="'match-'+matchTab">
          <div class="match-row match-tier-row">
            <span class="tier-tag" :class="'tag-'+matchTab">{{ matchTab.toUpperCase() }}</span>
            <span class="match-date">{{ m.date }}</span>
            <span class="match-weights" v-if="m.mag_weight">
              M×{{ m.mag_weight }} | T×{{ m.time_weight }}
            </span>
          </div>
          <div class="match-row">
            <span class="match-label">🔮 预测</span>
            <span class="match-value">
              <strong class="mag-tag pred">M{{ m.pred_mag?.toFixed(1) || '-' }}</strong>
              <span class="match-coord">{{ formatCoordPrecise(m.pred_lat, m.pred_lon) }}</span>
            </span>
          </div>
          <div class="match-divider"></div>
          <div class="match-row">
            <span class="match-label">⚡ 实际</span>
            <span class="match-value">
              <strong class="mag-tag actual">M{{ m.actual_mag?.toFixed(1) || '-' }}</strong>
              <span class="match-coord actual">{{ formatCoordPrecise(m.actual_lat, m.actual_lon) }}</span>
            </span>
          </div>
          <div class="match-row" v-if="m.actual_place">
            <span class="match-label">🌍 位置</span>
            <span class="match-value">{{ m.actual_place }}</span>
          </div>
          <div class="match-row match-error-row">
            <span class="match-label">📏 偏差</span>
            <span class="match-value">
              <span class="error-item pass">距离 {{ m.dist_km }}km ✅</span>
              <span class="error-item pass">|ΔM|={{ m.mag_diff }} ✅</span>
            </span>
          </div>
        </div>
      </div>
    </div>

    <div class="empty" v-if="!result && !loading">
      <span class="empty-icon">📊</span>
      输入回测参数，点击"运行回测"查看 Walk-Forward SMT 三维验证结果<br>
      <small>SMT 验证标准：位置≤200km | 震级误差≤1.0级 | 纯未来事件 | 含漏报/虚报/误报统计</small>
    </div>
    <div class="loading" v-if="loading">
      <span class="spinner large"></span>
      正在执行 Walk-Forward 回测 (遍历 {{ days - windowDays }} 天, 约 {{ Math.round((days - windowDays) * 1.5) }}秒)...
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { formatCoordPrecise, formatTimestamp, formatDateTime } from '../utils/format.js'

const days = ref(30)
const minMag = ref(4.0)
const windowDays = ref(7)
const topK = ref(50)
const distKm = ref(200)
const chinaOnly = ref(false)
const loading = ref(false)
const result = ref(null)
const matchTab = ref('b')
const certified = ref(null)

const certRoll = (m) =>
  certified.value?.rolling_backtest?.aggregate?.[m]?.top1pct_weighted ?? '-'

const certNum = (v, digits = 1) =>
  (v === undefined || v === null || isNaN(v)) ? '-' : Number(v).toFixed(digits)

// 认证指标：与 README 第 2 节、/api/citizen/transparency 同源，
// 放在页面顶部，避免访客把下方 v5 历史引擎的低分当成模型水平。
onMounted(async () => {
  try {
    const r = await fetch('/api/citizen/transparency')
    if (r.ok) certified.value = await r.json()
  } catch (e) {
    certified.value = null
  }
})

const smtClass = computed(() => {
  if (!result.value) return ''
  const hr = result.value.accuracy?.tier_b?.precision || 0
  if (hr >= 60) return 'good'
  if (hr >= 30) return 'medium'
  return 'low'
})

const spatialClass = computed(() => {
  if (!result.value) return ''
  const hr = result.value.accuracy?.spatial_hr || 0
  if (hr >= 60) return 'good'
  if (hr >= 30) return 'medium'
  return 'low'
})

const wSmtClass = computed(() => {
  const w = result.value?.accuracy?.w_smt || 0
  if (w >= 30) return 'good'
  if (w >= 10) return 'medium'
  return 'low'
})

const gainClass = computed(() => {
  const g = result.value?.accuracy?.molchan_gain || 0
  if (g >= 5) return 'good'
  if (g >= 1) return 'medium'
  return 'low'
})

const rScoreClass = computed(() => {
  const r = result.value?.accuracy?.r_score || 0
  if (r >= 30) return 'good'
  if (r >= 0) return 'medium'
  return 'low'
})

const hasMatches = computed(() => {
  if (!result.value) return false
  return (result.value.matches_a?.length || 0) +
    (result.value.matches_b?.length || 0) +
    (result.value.matches_c?.length || 0) > 0
})

const currentMatches = computed(() => {
  if (!result.value) return []
  if (matchTab.value === 'a') return result.value.matches_a || []
  if (matchTab.value === 'c') return result.value.matches_c || []
  return result.value.matches_b || []
})

const smtHrDelta = computed(() => {
  const legacy = result.value?.accuracy?.legacy?.smt_hr || 0
  const newV = result.value?.accuracy?.tier_b?.precision || 0
  return Math.round((legacy - newV) * 10) / 10
})

const spatialHrDelta = computed(() => {
  const legacy = result.value?.accuracy?.legacy?.spatial_hr || 0
  const newV = result.value?.accuracy?.spatial_hr || 0
  return Math.round((legacy - newV) * 10) / 10
})

async function runBacktest() {
  loading.value = true
  result.value = null
  try {
    const url = chinaOnly.value ? '/api/backtest/china' : '/api/backtest'
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        days: days.value,
        window_days: windowDays.value,
        min_magnitude: minMag.value,
        top_k: topK.value,
        dist_km: distKm.value,
        mag_diff: 1.0,
      })
    })
    result.value = await r.json()
  } catch (e) {
    alert('回测失败: ' + (e.message || e))
  } finally {
    loading.value = false
  }
}

async function exportResult() {
  // 生成并下载Word(.docx)回测报告
  if (loading.value) return
  loading.value = true
  try {
    const r = await fetch('/api/export/backtest-docx', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        days: days.value,
        window_days: windowDays.value,
        min_magnitude: minMag.value,
        top_k: topK.value,
        china_only: chinaOnly.value,
        dist_km: distKm.value,
        mag_diff: 1.0,
      })
    })
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    const blob = await r.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    const now = new Date().toISOString().slice(0, 10)
    a.download = `地震预测大模型_回测报告_${now}.docx`
    a.click()
    URL.revokeObjectURL(url)
    alert('回测报告(.docx)已生成下载')
  } catch (e) {
    alert('导出失败: ' + (e.message || e))
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.backtest-view { max-width: 1500px; margin: 0 auto; }
.scope-note {
  margin-bottom: 12px;
  padding: 10px 14px;
  border-left: 3px solid #ff9800;
  background: rgba(255, 152, 0, 0.08);
  color: #d8c3a5;
  font-size: 12.5px;
  line-height: 1.7;
  border-radius: 0 8px 8px 0;
}
.scope-note code { color: #ffcc80; font-family: monospace; }

.cert-panel {
  margin-bottom: 14px;
  padding: 14px 16px;
  border: 1px solid rgba(76, 175, 80, 0.35);
  background: rgba(76, 175, 80, 0.07);
  border-radius: 10px;
}
.cert-title { font-size: 13px; color: #a5d6a7; margin-bottom: 10px; }
.cert-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
.cert-card {
  background: rgba(0, 0, 0, 0.18);
  border-radius: 8px;
  padding: 10px 12px;
}
.cert-mag { font-size: 13px; color: #81c784; margin-bottom: 6px; font-weight: 500; }
.cert-row { display: flex; justify-content: space-between; font-size: 12px; line-height: 1.9; color: #b0c0d0; }
.cert-row b { color: #e8f5e9; font-weight: 500; }
.cert-foot { margin-top: 10px; font-size: 11.5px; color: #8fa3b8; line-height: 1.7; }
.cert-foot code { color: #a5d6a7; font-family: monospace; }

.header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 10px; }
h2 { font-size: 20px; color: #64c8ff; margin: 0; }
h3 { font-size: 15px; color: #64c8ff; margin: 16px 0 10px; }
.controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.controls label { font-size: 12px; color: #8080a0; }
.num-input {
  width: 55px;
  padding: 4px 6px;
  background: rgba(20,25,50,0.8);
  border: 1px solid rgba(100,200,255,0.2);
  border-radius: 6px;
  color: #b0c0d0;
  font-size: 12px;
  outline: none;
  text-align: center;
}
.num-input.sm { width: 45px; }
.num-input:focus { border-color: rgba(100,200,255,0.6); }
.input-hint { font-size: 10px; color: #506080; }
.sel-region {
  padding: 4px 8px;
  background: rgba(20,25,50,0.8);
  border: 1px solid rgba(255,152,0,0.3);
  border-radius: 6px;
  color: #ff9800;
  font-size: 12px;
  outline: none;
  cursor: pointer;
}
.sel-region option { background: #1a1a3e; color: #c0d0e0; }
.btn-run { padding: 5px 16px; background: linear-gradient(135deg, rgba(100,200,255,0.2), rgba(100,200,255,0.1)); border: 1px solid rgba(100,200,255,0.3); border-radius: 8px; color: #64c8ff; cursor: pointer; display: flex; align-items: center; gap: 6px; font-size: 13px; }
.btn-run:hover { background: rgba(100,200,255,0.25); }
.btn-run:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-export {
  padding: 5px 14px;
  background: linear-gradient(135deg, rgba(76,175,80,0.2), rgba(76,175,80,0.1));
  border: 1px solid rgba(76,175,80,0.3);
  border-radius: 8px;
  color: #4caf50;
  cursor: pointer;
  font-size: 13px;
}
.btn-export:hover { background: rgba(76,175,80,0.25); }

.spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid rgba(100,200,255,0.2); border-top-color: #64c8ff; border-radius: 50%; animation: spin 0.8s linear infinite; }
.spinner.large { width: 28px; height: 28px; border-width: 3px; margin-bottom: 12px; }
@keyframes spin { to { transform: rotate(360deg); } }

.standard-banner {
  background: rgba(255,152,0,0.06);
  border: 1px solid rgba(255,152,0,0.15);
  border-radius: 8px;
  padding: 8px 16px;
  margin-bottom: 12px;
  font-size: 13px;
  color: #c08040;
}
.standard-pass { color: #4caf50; font-weight: 600; margin-left: 16px; }
.standard-fail { color: #ff5252; font-weight: 600; margin-left: 16px; }

.refresh-info { text-align: right; font-size: 12px; color: #506080; margin-bottom: 10px; }

.accuracy-panel { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
.acc-card { background: rgba(20,25,50,0.8); border: 1px solid rgba(100,200,255,0.1); border-radius: 10px; padding: 12px; text-align: center; }
.acc-card.primary { border-color: rgba(76,175,80,0.3); }
.acc-card.warn { border-color: rgba(255,152,0,0.2); }
.acc-label { display: block; font-size: 11px; color: #606080; margin-bottom: 4px; }
.acc-value { font-size: 26px; font-weight: 700; }
.acc-value.good { color: #4caf50; }
.acc-value.medium { color: #ff9800; }
.acc-value.low { color: #ff5252; }
.acc-detail { display: block; font-size: 11px; color: #506080; margin-top: 2px; }
.acc-formula { display: block; font-size: 10px; color: #3a5070; margin-top: 3px; font-family: monospace; }

/* 审核面板 */
.audit-panel { margin-bottom: 14px; }
.audit-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
.audit-card { border-radius: 10px; padding: 12px; text-align: center; }
.audit-card.missed { background: rgba(255,82,82,0.06); border: 1px solid rgba(255,82,82,0.2); }
.audit-card.false { background: rgba(255,193,7,0.06); border: 1px solid rgba(255,193,7,0.2); }
.audit-card.wrong { background: rgba(255,152,0,0.06); border: 1px solid rgba(255,152,0,0.2); }
.audit-card.summary { background: rgba(100,200,255,0.04); border: 1px solid rgba(100,200,255,0.15); }
.audit-title { display: block; font-size: 12px; color: #8090a0; margin-bottom: 4px; }
.audit-value { display: block; font-size: 24px; font-weight: 700; color: #c0d0e0; }
.audit-rate { display: block; font-size: 13px; color: #8090a0; margin-top: 3px; }
.audit-desc { display: block; font-size: 10px; color: #506080; margin-top: 3px; line-height: 1.4; }

.wrong-section { margin-bottom: 14px; }
.wrong-grid { display: grid; gap: 6px; }
.wrong-card {
  background: rgba(255,152,0,0.04);
  border: 1px solid rgba(255,152,0,0.1);
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  color: #c09060;
}
.wrong-card.missed-card {
  background: rgba(255,82,82,0.04);
  border: 1px solid rgba(255,82,82,0.1);
  color: #c06060;
}

.daily-section { margin-bottom: 14px; }
.daily-legend { display: flex; gap: 14px; margin-bottom: 8px; font-size: 11px; color: #607080; flex-wrap: wrap; }
.daily-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 8px; }
.daily-card { background: rgba(20,25,50,0.8); border: 1px solid rgba(100,200,255,0.1); border-radius: 8px; padding: 10px; }
.daily-card.daily-good { border-color: rgba(76,175,80,0.3); background: rgba(76,175,80,0.04); }
.daily-card.daily-ok { border-color: rgba(255,152,0,0.2); background: rgba(255,152,0,0.03); }
.daily-card.daily-low { border-color: rgba(255,82,82,0.2); background: rgba(255,82,82,0.03); }
.daily-date { font-size: 13px; color: #64c8ff; margin-bottom: 4px; }
.daily-stats { font-size: 11px; color: #8090a0; display: flex; flex-direction: column; gap: 2px; }
.daily-stats strong { color: #b0c0d0; }
.daily-hr { font-size: 20px; font-weight: 700; }
.daily-good .daily-hr { color: #4caf50; }
.daily-ok .daily-hr { color: #ff9800; }
.daily-low .daily-hr { color: #ff5252; }

.matches-section { margin-bottom: 14px; }
.matches-grid { display: grid; gap: 8px; max-height: 500px; overflow-y: auto; }
.matches-grid::-webkit-scrollbar { width: 4px; }
.matches-grid::-webkit-scrollbar-thumb { background: rgba(100,200,255,0.15); border-radius: 2px; }
.match-card {
  background: rgba(20,25,50,0.85);
  border: 1px solid rgba(100,200,255,0.12);
  border-radius: 8px;
  padding: 10px 14px;
  font-size: 12px;
  line-height: 1.7;
}
.match-row { display: flex; align-items: baseline; gap: 8px; }
.match-label { color: #5a6880; font-size: 11px; min-width: 70px; flex-shrink: 0; }
.match-value { color: #c0d0e0; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.match-coord { font-family: 'Consolas','Monaco',monospace; font-size: 12px; }
.match-coord.actual { color: #ffab40; }
.match-divider {
  height: 1px; background: linear-gradient(90deg, transparent, rgba(100,200,255,0.08), transparent);
  margin: 5px 0;
}
.match-date-row .match-value { color: #90caf9; }
.match-error-row .match-value { color: #81c784; }
.error-item {
  display: inline-block; padding: 1px 8px; border-radius: 4px;
  background: rgba(76,175,80,0.08); margin-right: 8px; font-size: 11px;
}
.error-item.pass { border: 1px solid rgba(76,175,80,0.3); }
.error-item.fail { background: rgba(255,82,82,0.08); border: 1px solid rgba(255,82,82,0.2); color: #ff6b6b; }
.mag-tag {
  display: inline-block; padding: 1px 6px; border-radius: 4px;
  font-size: 13px; font-weight: 700;
}
.mag-tag.pred { background: rgba(100,170,255,0.15); color: #64b5f6; }
.mag-tag.actual { background: rgba(255,152,0,0.15); color: #ffb74d; }

.empty, .loading { text-align: center; padding: 60px; color: #506080; font-size: 16px; }
.loading { color: #ff9800; display: flex; flex-direction: column; align-items: center; gap: 12px; }
.empty-icon { font-size: 40px; display: block; margin-bottom: 12px; }
small { color: #506080; font-size: 11px; }

/* SMT v2.0 三级面板 */
.tier-panel { margin-bottom: 14px; }
.tier-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.tier-card {
  border-radius: 12px;
  padding: 16px;
  text-align: center;
  position: relative;
}
.tier-card.tier-a { background: rgba(76,175,80,0.04); border: 1px solid rgba(76,175,80,0.2); }
.tier-card.tier-b { background: rgba(33,150,243,0.04); border: 1px solid rgba(33,150,243,0.25); }
.tier-card.tier-c { background: rgba(255,152,0,0.04); border: 1px solid rgba(255,152,0,0.2); }
.tier-badge {
  display: block;
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 4px;
}
.tier-a .tier-badge { color: #66bb6a; }
.tier-b .tier-badge { color: #42a5f5; }
.tier-c .tier-badge { color: #ffa726; }
.tier-threshold {
  display: block;
  font-size: 10px;
  color: #607080;
  margin-bottom: 12px;
}
.tier-metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 8px; }
.tier-metric { display: flex; flex-direction: column; align-items: center; }
.tier-num { font-size: 22px; font-weight: 700; color: #b0c0d0; }
.tier-a-num { color: #66bb6a; }
.tier-b-num { color: #42a5f5; }
.tier-c-num { color: #ffa726; }
.tier-f1 { font-size: 18px; color: #ba68c8 !important; }
.tier-sub { font-size: 10px; color: #506080; margin-top: 1px; }
.tier-hits { font-size: 11px; color: #607080; display: block; }

/* 加权面板 */
.weighted-panel { margin-bottom: 14px; }
.weighted-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
.weighted-card {
  background: rgba(20,25,50,0.8);
  border: 1px solid rgba(156,39,176,0.12);
  border-radius: 10px;
  padding: 14px;
  text-align: center;
}
.w-label { display: block; font-size: 12px; color: #8070a0; margin-bottom: 6px; }
.w-value { font-size: 24px; font-weight: 700; }
.w-value.good { color: #4caf50; }
.w-value.medium { color: #ff9800; }
.w-value.low { color: #ff5252; }
.w-desc { display: block; font-size: 9px; color: #506080; margin-top: 6px; line-height: 1.4; }

/* 匹配标签页 */
.match-tabs { display: flex; gap: 8px; margin-bottom: 10px; }
.match-tabs button {
  padding: 5px 14px;
  border: 1px solid rgba(100,200,255,0.1);
  border-radius: 6px;
  background: rgba(20,25,50,0.6);
  color: #607080;
  cursor: pointer;
  font-size: 12px;
  transition: all 0.2s;
}
.match-tabs button.active { border-color: rgba(100,200,255,0.4); color: #64c8ff; background: rgba(100,200,255,0.06); }
.match-tabs button:hover { border-color: rgba(100,200,255,0.2); }

.match-tier-row { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
.tier-tag {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 700;
}
.tag-a { background: rgba(76,175,80,0.15); color: #66bb6a; }
.tag-b { background: rgba(33,150,243,0.12); color: #42a5f5; }
.tag-c { background: rgba(255,152,0,0.12); color: #ffa726; }
.match-date { font-size: 12px; color: #90caf9; }
.match-weights { font-size: 10px; color: #8070a0; margin-left: auto; }
.match-card.match-a { border-left: 3px solid rgba(76,175,80,0.3); }
.match-card.match-b { border-left: 3px solid rgba(33,150,243,0.3); }
.match-card.match-c { border-left: 3px solid rgba(255,152,0,0.3); }

/* 对比表 */
.comparison-panel { margin-bottom: 16px; }
.comparison-panel h3 { font-size: 15px; color: #b0c0d0; margin: 0 0 10px 0; }
.comparison-table-wrap { overflow-x: auto; }
.comparison-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.comparison-table th {
  background: rgba(20,25,50,0.9);
  border-bottom: 2px solid rgba(100,200,255,0.15);
  padding: 8px 12px;
  color: #8090a0;
  text-align: center;
  font-weight: 500;
}
.comparison-table th small { color: #506080; font-weight: 400; }
.comparison-table td {
  padding: 8px 12px;
  border-bottom: 1px solid rgba(100,200,255,0.06);
  color: #c0d0e0;
  text-align: center;
}
.comparison-table td.label-col { text-align: left; color: #90caf9; font-weight: 500; min-width: 110px; }
.comparison-table td.col-legacy { background: rgba(255,152,0,0.03); }
.comparison-table td.col-new { background: rgba(33,150,243,0.03); }
.comparison-table td.col-delta { font-family: 'Consolas', monospace; font-weight: 600; }
.comparison-table td.note-col { text-align: left; font-size: 11px; color: #607080; }
.comparison-table td.positive { color: #ff9800; }
.comparison-table td.negative { color: #4caf50; }
.comparison-table td.smt-delta, .comparison-table td.spatial-delta { color: #ff9800; }
.comparison-table td.highlight { font-size: 20px; font-weight: 700; }
.col-legacy.highlight { color: #ffa726; }
.col-new.highlight { color: #42a5f5; }
.comparison-table td.hr-value { font-size: 24px; font-weight: 700; }
.col-legacy.hr-value { color: #ffa726; }
.col-new.hr-value { color: #42a5f5; }
</style>
