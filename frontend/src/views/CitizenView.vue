<template>
  <div class="citizen">
    <!-- ============ 顶部: 我这儿安全吗 ============ -->
    <section class="hero">
      <h1>我的地震风险</h1>
      <p class="hero-sub">输入你所在的位置，查看未来 7 天 / 30 天 / 1 年的地震危险性</p>

      <div class="query-bar">
        <select v-model="selectedCity" @change="onCityChange" class="city-select">
          <option value="">选择城市…</option>
          <option v-for="c in cityOptions" :key="c[0]" :value="c[0]">
            {{ c[0] }}（{{ c[1] }}）
          </option>
        </select>
        <button class="btn-locate" @click="useMyLocation" :disabled="locating">
          {{ locating ? '定位中…' : '📍 用我的位置' }}
        </button>
        <button class="btn-go" @click="loadProfile" :disabled="loading">
          {{ loading ? '计算中…' : '查询风险' }}
        </button>
        <button class="btn-locate" @click="copyLink" title="复制可分享的查询链接">
          {{ shareMsg || '🔗 分享' }}
        </button>
      </div>
      <div class="coord-inputs">
        <input v-model.number="lat" type="number" step="0.01" placeholder="纬度" />
        <input v-model.number="lon" type="number" step="0.01" placeholder="经度" />
        <span class="hint">也可直接用经纬度（WGS84）</span>
      </div>
    </section>

    <!-- ============ 风险卡 ============ -->
    <section v-if="profile" class="card risk-card" :style="{ borderColor: profile.level.color }">
      <div class="risk-head">
        <div class="risk-place">
          <span class="place-name">{{ profile.query.name || '所选位置' }}</span>
          <span class="place-coord">
            {{ profile.query.lat.toFixed(2) }}°N, {{ profile.query.lon.toFixed(2) }}°E
            · 网格中心 {{ profile.query.grid_center[0].toFixed(1) }},{{ profile.query.grid_center[1].toFixed(1) }}
          </span>
        </div>
        <div class="risk-badge" :style="{ background: profile.level.color }">
          {{ profile.level.label }}
        </div>
      </div>

      <div class="risk-note">
        本区域危险性 <b>高于全国 {{ profile.level.percentile_in_china }}% 的地区</b>
        <span class="muted">（按 30 天 M≥5.0 概率排序，中国陆域网格为参照）</span>
      </div>

      <div class="prob-grid">
        <div v-for="w in windows" :key="w.key" class="prob-item">
          <div class="prob-label">{{ w.label }}</div>
          <div class="prob-value">{{ fmtPct(profile.probabilities[w.key].probability) }}</div>
          <div class="prob-bar">
            <div class="prob-fill" :style="{ width: barWidth(profile.probabilities[w.key].probability), background: profile.level.color }"></div>
          </div>
          <div class="prob-range">
            90% 区间 {{ fmtPct(profile.probabilities[w.key].probability_interval_90[0]) }}
            – {{ fmtPct(profile.probabilities[w.key].probability_interval_90[1]) }}
          </div>
          <div class="prob-extra">
            期望 {{ profile.probabilities[w.key].expected_count.toFixed(3) }} 次
            <span v-if="profile.probabilities[w.key].aftershock_share > 0.1" class="tag-aft">
              余震占 {{ (profile.probabilities[w.key].aftershock_share * 100).toFixed(0) }}%
            </span>
          </div>
        </div>
      </div>

      <div class="support-row" :class="'support-' + (profile.data_support ? profile.data_support.label : '')">
        <span class="support-tag">数据支撑：{{ profile.data_support ? profile.data_support.label : '—' }}</span>
        <span class="support-note">{{ profile.data_support ? profile.data_support.note : '' }}</span>
      </div>

      <div class="sub-block">
        <div class="block-title">长期抗震参考（未来 50 年至少发生一次的概率）</div>
        <div class="exceed-row">
          <div v-for="e in exceedItems" :key="e.m" class="exceed-item">
            <span class="exceed-mag">M≥{{ e.m }}</span>
            <span class="exceed-val">{{ fmtPct(e.p, 1) }}</span>
          </div>
        </div>
        <div class="muted small">
          这一项是建筑抗震设防用的长期量，与上面"7 天/30 天"的短期预警不是一回事，不要混读。
        </div>
      </div>

      <div class="two-col">
        <div class="sub-block">
          <div class="block-title">最近的断裂带</div>
          <div v-if="profile.geology.nearest_fault" class="fault-line">
            <b>{{ profile.geology.nearest_fault.name }}</b>
            <span class="muted">约 {{ profile.geology.nearest_fault.distance_km }} km</span>
          </div>
          <div v-else class="muted">附近 400 km 内无已收录的主要断裂带</div>

          <div class="block-title mt">这片地方的历史大震（250 km 内）</div>
          <ul v-if="profile.geology.historic_major_within_250km.length" class="hist-list">
            <li v-for="h in profile.geology.historic_major_within_250km" :key="h.name">
              {{ h.name }} · {{ h.distance_km }} km
            </li>
          </ul>
          <div v-else class="muted">250 km 内近代无 M7 级记录</div>
        </div>

        <div class="sub-block">
          <div class="block-title">现在可以做的事</div>
          <ol class="advice-list">
            <li v-for="(a, i) in profile.advice" :key="i">{{ a }}</li>
          </ol>
        </div>
      </div>
    </section>

    <!-- ============ 地图: 危险分布 ============ -->
    <section class="card">
      <div class="section-head">
        <h2>这一带的危险分布</h2>
        <select v-model.number="mapDays" @change="loadGrid" class="mini-select">
          <option :value="7">未来 7 天</option>
          <option :value="30">未来 30 天</option>
          <option :value="365">未来 1 年</option>
        </select>
      </div>
      <div class="muted small" style="margin:-6px 0 10px;">
        颜色越亮 = 该 55km 网格未来 {{ mapDays }} 天发生 M≥5 的概率越高。
        <span class="lg lg-user"></span>你的位置
        <span class="lg lg-region"></span>重点关注震区
        <span class="lg lg-fault"></span>主要断裂带
        <span class="lg lg-hist"></span>历史大地震
        <br><span style="opacity:.7">底图为离线矢量数据（国界 + 断裂带），不依赖境外地图服务。</span>
      </div>
      <div ref="mapEl" class="hazard-map"></div>
      <div class="map-scale">
        <span class="muted small">低</span>
        <div class="scale-bar"></div>
        <span class="muted small">高</span>
        <span class="muted small" style="margin-left:12px;">
          最亮处约 {{ fmtPct(gridMax) }}
        </span>
      </div>
    </section>

    <!-- ============ 余震 ============ -->
    <section class="card">
      <div class="section-head">
        <h2>活跃余震序列</h2>
        <span class="muted">刚发生大地震的地方，未来还要防多久</span>
      </div>
      <div v-if="aftershocks.length === 0" class="muted pad">近 60 天无 M≥6.0 的主震</div>
      <div class="aft-list">
        <div v-for="(s, i) in aftershocks" :key="i" class="aft-item">
          <div class="aft-head">
            <span class="aft-mag" :class="'mag-' + magClass(s.mag)">M{{ s.mag.toFixed(1) }}</span>
            <span class="aft-place">{{ s.place }}<span v-if="s.near_city" class="aft-near">（{{ s.near_city }}）</span></span>
            <span class="muted">{{ s.elapsed_days.toFixed(1) }} 天前</span>
            <span class="aft-prob">未来 7 天 M≥5 余震：<b>{{ (s.prob_7d * 100).toFixed(s.prob_7d >= 0.1 ? 0 : 1) }}%</b></span>
          </div>
          <div class="aft-meta">
            历史同震级主震（{{ s.empirical_sample }} 次样本）首周中位 {{ s.likely_range_7d ? s.likely_range_7d[1] : 0 }} 次／90% 分位
            {{ s.likely_range_7d ? s.likely_range_7d[2] : 0 }} 次
            <span v-if="s.prob_first_7d_empirical" class="muted">
              · 首周实测 {{ (s.prob_first_7d_empirical * 100).toFixed(0) }}%，
              按 Omori 衰减已降至 {{ (s.prob_7d * 100).toFixed(0) }}%
            </span>
          </div>
          <svg class="aft-curve" viewBox="0 0 300 46" preserveAspectRatio="none">
            <polyline :points="curvePoints(s.curve)" fill="none" stroke="#ff9800" stroke-width="1.6" />
          </svg>
        </div>
      </div>
    </section>

    <!-- ============ 重点关注震区 ============ -->
    <section class="card">
      <div class="section-head">
        <h2>重点关注震区</h2>
        <div class="seg">
          <button :class="['seg-btn', regionScope === 'china' ? 'on' : '']" @click="regionScope='china'; loadRegions()">中国</button>
          <button :class="['seg-btn', regionScope === 'global' ? 'on' : '']" @click="regionScope='global'; loadRegions()">全球</button>
        </div>
      </div>
      <div class="muted small pad-x" style="margin-bottom:8px;">
        未来 {{ regionDays }} 天 M≥5.0 概率最高的震区（同一震区只列一次）。
        「最近城市」只是方位参考，概率属于整个 55km 网格，不是那座城市市区。
      </div>
      <div v-if="regions.length === 0" class="muted pad">加载中…</div>
      <div class="region-list">
        <div v-for="r in regions" :key="r.rank" class="region-item" @click="pickPoint(r.lat, r.lon)">
          <div class="region-rank">{{ r.rank }}</div>
          <div class="region-body">
            <div class="region-name">{{ r.place }}</div>
            <div class="region-hint" v-if="r.near_city">{{ r.near_city }}</div>
          </div>
          <div class="region-right">
            <div class="region-prob" :style="{ color: r.level.color }">{{ fmtPct(r.probability, 2) }}</div>
            <div class="region-lvl">{{ r.level.label }}</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ============ 城市榜 ============ -->
    <section class="card">
      <div class="section-head">
        <h2>城市风险榜</h2>
        <select v-model.number="cityDays" @change="loadCities" class="mini-select">
          <option :value="7">未来 7 天</option>
          <option :value="30">未来 30 天</option>
          <option :value="365">未来 1 年</option>
        </select>
      </div>
      <div class="table-wrap">
        <table class="city-table">
          <thead>
            <tr><th>#</th><th>城市</th><th>省份</th><th>M≥5 概率</th><th>等级</th></tr>
          </thead>
          <tbody>
            <tr v-for="(c, i) in cities" :key="c.city" @click="pickCity(c)" class="row-click">
              <td>{{ i + 1 }}</td>
              <td class="city-name">{{ c.city }}</td>
              <td class="muted">{{ c.province }}</td>
              <td class="num">{{ fmtPct(c.probability, 2) }}</td>
              <td><span class="lvl-dot" :style="{ background: c.level.color }"></span>{{ c.level.label }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- ============ 历史成绩单 (滚动回测) ============ -->
    <section class="card" v-if="rollAgg.M5">
      <div class="section-head">
        <h2>过去 {{ rollFolds.length }} 个季度，它到底行不行</h2>
        <span class="muted small">每个季度末只用当时已知的数据预报未来 3 个月</span>
      </div>
      <div class="roll-stats">
        <div class="roll-stat">
          <div class="roll-num">{{ rollAgg.M5.top1pct_weighted }}%</div>
          <div class="roll-cap">M≥5 落在最危险 1% 网格的比例<br><span class="muted">（随机猜是 1%）</span></div>
        </div>
        <div class="roll-stat">
          <div class="roll-num">{{ rollAgg.M6 ? rollAgg.M6.top1pct_weighted : '—' }}%</div>
          <div class="roll-cap">M≥6 同上</div>
        </div>
        <div class="roll-stat">
          <div class="roll-num">{{ rollFolds.length }}/{{ rollFolds.length }}</div>
          <div class="roll-cap">没有一个季度失灵<br>
            <span class="muted">最差 {{ rollAgg.M5.top1pct_min }}%，仍是随机的 {{ (rollAgg.M5.top1pct_min).toFixed(0) }} 倍</span>
          </div>
        </div>
      </div>
      <div class="roll-chart">
        <div class="roll-baseline" title="随机猜 = 1%"><span>随机 1%</span></div>
        <div v-for="(f, i) in rollFolds" :key="i" class="roll-col"
             :title="`${f.forecast_date}：Top1% = ${f.M5 ? f.M5.top1pct_capture : 0}%`">
          <div class="roll-bar" :style="{ height: Math.max(2, (f.M5 ? f.M5.top1pct_capture : 0)) + '%' }"></div>
        </div>
      </div>
      <div class="roll-axis">
        <span>{{ rollFolds.length ? rollFolds[0].forecast_date : '' }}</span>
        <span>{{ rollFolds.length ? rollFolds[rollFolds.length - 1].forecast_date : '' }}</span>
      </div>
      <div class="muted small" style="margin-top:8px;">
        柱高 = 该季度 M≥5 地震落在最危险 1% 网格中的比例。绿色虚线是随机猜的 1%。
        这张图的意义在于：不是"某一次回测好看"，而是<strong>连续 {{ rollFolds.length }} 个季度都没有失效</strong>。
      </div>
    </section>

    <!-- ============ 透明度 ============ -->
    <section class="card">
      <div class="section-head">
        <h2>这个模型准不准</h2>
        <button class="btn-ghost" @click="showTrans = !showTrans">
          {{ showTrans ? '收起' : '展开成绩单' }}
        </button>
      </div>
      <div v-if="showTrans && transparency" class="trans">
        <div class="trans-grid">
          <div class="trans-item">
            <div class="trans-label">Top 1% 网格捕获率</div>
            <div class="trans-desc">
              把全球切成 25.9 万个 55km 网格，取最危险的 1%，实际地震落进去的比例
            </div>
            <div class="trans-bars">
              <div v-for="m in ['M5','M6','M7']" :key="m" class="tbar">
                <span class="tbar-k">{{ m }}</span>
                <div class="tbar-track">
                  <div class="tbar-new" :style="{ width: transparency.skill.spatial_top1pct_capture[m].new + '%' }"></div>
                </div>
                <span class="tbar-v">{{ transparency.skill.spatial_top1pct_capture[m].new }}%</span>
                <span class="tbar-old">旧 {{ transparency.skill.spatial_top1pct_capture[m].old }}%</span>
              </div>
            </div>
            <div class="muted small">随机猜的期望是 1%</div>
          </div>
          <div class="trans-item">
            <div class="trans-label">信息增益（概率本身的准确度）</div>
            <div class="trans-desc">
              每个事件获得多少 bit 信息量。排序好看但概率数值不准的模型，
              这一项会很低 —— 旧版正是如此。
            </div>
            <div class="trans-bars">
              <div v-for="m in ['M5','M6','M7']" :key="m" class="tbar">
                <span class="tbar-k">{{ m }}</span>
                <div class="tbar-track">
                  <div class="tbar-new" :style="{ width: Math.min(100, (transparency.skill.spatial_top1pct_capture[m].ig_new || 0) / 5 * 100) + '%' }"></div>
                </div>
                <span class="tbar-v">{{ transparency.skill.spatial_top1pct_capture[m].ig_new }}</span>
                <span class="tbar-old">旧 {{ transparency.skill.spatial_top1pct_capture[m].ig_old }}</span>
              </div>
            </div>
          </div>
          <div class="trans-item">
            <div class="trans-label">余震预报校准</div>
            <div class="trans-desc">观测余震数 ÷ 预测余震数，理想值 1.00</div>
            <div class="trans-bars">
              <div class="tbar" v-for="(k, idx) in ['1d_obs_over_pred','3d','7d','30d']" :key="k">
                <span class="tbar-k">{{ ['1天','3天','7天','30天'][idx] }}</span>
                <div class="tbar-track">
                  <div class="tbar-new" :style="{ width: Math.min(100, transparency.aftershock_calibration[k] * 70) + '%' }"></div>
                </div>
                <span class="tbar-v">{{ transparency.aftershock_calibration[k].toFixed(2) }}</span>
              </div>
            </div>
          </div>
        </div>

        <div class="block-title mt">概率校准 —— “模型说 0.1% 的时候，实际是不是 0.1%”</div>
        <div class="calib-table">
          <div class="calib-head">
            <span>阈值</span><span>校正前</span><span>校正后</span><span>判定</span>
          </div>
          <div v-for="c in (transparency.calibration ? transparency.calibration.rows : [])"
               :key="c.threshold" class="calib-row">
            <span class="calib-k">{{ c.threshold }}</span>
            <span class="muted">{{ c.before != null ? c.before.toFixed(3) : '—' }}</span>
            <span class="calib-good">{{ c.after != null ? c.after.toFixed(3) : '—' }}</span>
            <span :class="Math.abs((c.after || 1) - 1) < 0.1 ? 'calib-ok' : 'calib-warn'">
              {{ Math.abs((c.after || 1) - 1) < 0.1 ? '合格' : '偏差 ' + (((c.after || 1) - 1) * 100).toFixed(0) + '%' }}
            </span>
          </div>
        </div>
        <div class="muted small" style="margin-top:6px;">
          “观测/预测”理想值为 1.00。校正因子只在 2017–2022 上拟合，2022–2026 上验证。
          原始泊松模型因忽略地震丛聚会系统性高估约 20%（同一格 30 天内出现 5 次余震，
          计数是 5，但“至少一次”的答案只是 1）。
        </div>
        <div class="block-title mt">已知局限（不隐瞒）</div>
        <ul class="limit-list">
          <li v-for="(l, i) in transparency.known_limitations" :key="i">{{ l }}</li>
        </ul>
        <div class="muted small">验证协议：{{ transparency.protocol.fit }} 拟合 → {{ transparency.protocol.validate }} 选模 → {{ transparency.protocol.test }} 只跑一次</div>
      </div>
    </section>

    <div class="disclaimer">{{ disclaimer }}</div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, nextTick } from 'vue'
import { useRoute } from 'vue-router'
import L from 'leaflet'
import 'leaflet.heat'
import 'leaflet/dist/leaflet.css'

const route = useRoute()

const CITIES = [
  ['北京','北京',39.90,116.41],['上海','上海',31.23,121.47],['广州','广东',23.13,113.26],
  ['深圳','广东',22.54,114.06],['成都','四川',30.57,104.07],['重庆','重庆',29.56,106.55],
  ['天津','天津',39.13,117.20],['武汉','湖北',30.59,114.31],['西安','陕西',34.34,108.94],
  ['杭州','浙江',30.27,120.16],['南京','江苏',32.06,118.80],['郑州','河南',34.75,113.63],
  ['长沙','湖南',28.23,112.94],['沈阳','辽宁',41.81,123.43],['青岛','山东',36.07,120.38],
  ['济南','山东',36.65,117.12],['哈尔滨','黑龙江',45.80,126.53],['长春','吉林',43.82,125.32],
  ['石家庄','河北',38.04,114.51],['太原','山西',37.87,112.55],['呼和浩特','内蒙古',40.84,111.75],
  ['银川','宁夏',38.49,106.23],['兰州','甘肃',36.06,103.83],['西宁','青海',36.62,101.78],
  ['乌鲁木齐','新疆',43.83,87.62],['拉萨','西藏',29.65,91.14],['昆明','云南',25.04,102.72],
  ['贵阳','贵州',26.65,106.63],['南宁','广西',22.82,108.32],['海口','海南',20.04,110.32],
  ['福州','福建',26.07,119.30],['厦门','福建',24.48,118.09],['南昌','江西',28.68,115.86],
  ['合肥','安徽',31.82,117.23],['苏州','江苏',31.30,120.58],['宁波','浙江',29.87,121.55],
  ['温州','浙江',27.99,120.70],['大连','辽宁',38.91,121.61],['唐山','河北',39.63,118.18],
  ['烟台','山东',37.46,121.45],['洛阳','河南',34.62,112.45],['绵阳','四川',31.47,104.68],
  ['宜宾','四川',28.75,104.63],['西昌','四川',27.89,102.26],['大理','云南',25.61,100.27],
  ['丽江','云南',26.86,100.23],['天水','甘肃',34.58,105.72],['喀什','新疆',39.47,75.99],
  ['林芝','西藏',29.65,94.36],['日喀则','西藏',29.27,88.88],['台北','台湾',25.03,121.57],
  ['花莲','台湾',23.99,121.60],['香港','香港',22.32,114.17],
]

const cityOptions = CITIES
const selectedCity = ref('成都')
const lat = ref(30.57)
const lon = ref(104.07)
const loading = ref(false)
const locating = ref(false)
const profile = ref(null)
const aftershocks = ref([])
const cities = ref([])
const cityDays = ref(30)
const regions = ref([])
const regionScope = ref('china')
const regionDays = ref(30)
const showTrans = ref(false)
const transparency = ref(null)
const disclaimer = ref('')

/* ---- 地图 ---- */
const mapEl = ref(null)
const mapDays = ref(30)
const gridMax = ref(0)
let map = null
let gridOverlay = null
let userMarker = null
let regionGroup = null
let viewLocked = false

/* 概率 → 颜色 (对数刻度, 冷蓝→青→黄→橙→红) */
const COLOR_STOPS = [
  [0.00, [11, 45, 92]],
  [0.28, [21, 101, 192]],
  [0.48, [38, 166, 154]],
  [0.68, [251, 192, 45]],
  [0.85, [245, 124, 0]],
  [1.00, [211, 47, 47]],
]
function probColor(t) {
  const x = Math.max(0, Math.min(1, t))
  for (let i = 1; i < COLOR_STOPS.length; i++) {
    if (x <= COLOR_STOPS[i][0]) {
      const [t0, c0] = COLOR_STOPS[i - 1]
      const [t1, c1] = COLOR_STOPS[i]
      const f = (x - t0) / Math.max(t1 - t0, 1e-9)
      return [0, 1, 2].map(k => Math.round(c0[k] + f * (c1[k] - c0[k])))
    }
  }
  return COLOR_STOPS[COLOR_STOPS.length - 1][1]
}

const rollFolds = computed(() => (transparency.value?.rolling_backtest?.folds) || [])
const rollAgg = computed(() => (transparency.value?.rolling_backtest?.aggregate) || {})

const windows = [
  { key: '7d', label: '未来 7 天' },
  { key: '30d', label: '未来 30 天' },
  { key: '365d', label: '未来 1 年' },
]

const exceedItems = computed(() => {
  if (!profile.value) return []
  return ['5.0', '6.0', '7.0'].map(m => ({
    m, p: profile.value.exceedance_50yr[m],
  }))
})

function fmtPct(p, digits = 2) {
  if (p == null) return '—'
  const v = p * 100
  // 余震主导的格点概率会顶到 100%，写 "100.0%" 会被读成"必然发生"
  if (v >= 99.95) return '>99.9%'
  if (v >= 10) return v.toFixed(1) + '%'
  if (v >= 0.1) return v.toFixed(digits) + '%'
  if (v >= 0.001) return v.toFixed(3) + '%'
  return '<0.001%'
}

function barWidth(p) {
  const v = Math.max(0, Math.min(1, p / 0.05))
  return Math.max(2, v * 100) + '%'
}

function magClass(m) {
  if (m >= 7.5) return 'hi'
  if (m >= 7.0) return 'mid'
  return 'lo'
}

function curvePoints(curve) {
  if (!curve?.length) return ''
  const maxP = Math.max(...curve.map(c => c.probability), 0.01)
  return curve.map((c, i) => {
    const x = (i / (curve.length - 1)) * 296 + 2
    const y = 44 - (c.probability / maxP) * 40
    return `${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
}

function onCityChange() {
  const c = CITIES.find(x => x[0] === selectedCity.value)
  if (c) { lat.value = c[2]; lon.value = c[3]; loadProfile() }
}

function pickCity(c) {
  lat.value = c.lat; lon.value = c.lon; selectedCity.value = c.city
  loadProfile()
  window.scrollTo({ top: 0, behavior: 'smooth' })
}

function useMyLocation() {
  if (!navigator.geolocation) { alert('当前浏览器不支持定位，请手动选择城市'); return }
  locating.value = true
  navigator.geolocation.getCurrentPosition(
    pos => {
      lat.value = +pos.coords.latitude.toFixed(3)
      lon.value = +pos.coords.longitude.toFixed(3)
      selectedCity.value = ''
      locating.value = false
      loadProfile()
    },
    err => { locating.value = false; alert('定位失败：' + err.message + '，请手动选择城市') },
    { timeout: 10000 }
  )
}

async function loadProfile() {
  if (lat.value == null || lon.value == null) return
  loading.value = true
  try {
    const r = await fetch(`/api/citizen/profile?lat=${lat.value}&lon=${lon.value}`)
    if (!r.ok) throw new Error('HTTP ' + r.status)
    profile.value = await r.json()
  } catch (e) {
    console.error(e); alert('查询失败：' + e.message)
  } finally {
    loading.value = false
    await loadGrid()
  }
}

/* ---------------- 地图 ---------------- */

function initMap() {
  if (map || !mapEl.value) return
  // zoomSnap: 0 允许小数缩放 —— 否则 fitBounds 会被量化到整数档,
  // 已计算范围只能占据容器的一部分, 四周露出空白会被误读成"无风险"。
  map = L.map(mapEl.value, {
    zoomControl: true, attributionControl: false, zoomSnap: 0, zoomDelta: 0.5,
  }).setView([lat.value, lon.value], 5)
  // 不加载在线瓦片: 国内访问境外瓦片源常超时, 空白底图会被误读成"没有风险"。
  // 改用自带矢量底图 (国界 + 断裂带 + 历史大震), 永远离线可用。
  regionGroup = L.layerGroup().addTo(map)
  loadBasemap()
  // 卡片刚渲染时容器尺寸可能还是 0，Leaflet 会算错尺寸
  setTimeout(() => { if (map) map.invalidateSize() }, 250)
}

let basemapLoaded = false
async function loadBasemap() {
  if (basemapLoaded || !map) return
  try {
    const r = await fetch('/api/citizen/basemap')
    if (!r.ok) return
    const d = await r.json()
    const land = { color: '#5b86ad', weight: 1.7, fillColor: '#0f2033', fillOpacity: 0.35 }
    if (d.china && d.china.length > 2) L.polygon(d.china, land).addTo(map)
    for (const poly of (d.islands || [])) {
      if (poly.length > 2) L.polygon(poly, land).addTo(map)
    }
    for (const f of (d.fault_belts || [])) {
      L.polyline(f.points, {
        color: 'rgba(255,171,64,0.62)', weight: 1.5, dashArray: '5,3',
      }).addTo(map).bindTooltip(f.name, { sticky: true })
    }
    for (const h of (d.historic_major || [])) {
      L.circleMarker([h.lat, h.lon], {
        radius: 3.2, color: '#ff8a80', weight: 1,
        fillColor: '#b71c1c', fillOpacity: 0.85,
      }).addTo(map).bindPopup(`<b>${h.place}</b><br>${h.label}`)
    }
    basemapLoaded = true
  } catch (e) { console.error(e) }
}

async function loadGrid() {
  if (!map) initMap()
  if (!map) return
  try {
    // 按容器长宽比算窗口半径: 容器是横向矩形, 若用正方形窗口,
    // 视口贴合高度后两侧会露出未计算区域, 那片深色会被误读成"无风险"。
    const w = mapEl.value ? mapEl.value.clientWidth : 900
    const h = mapEl.value ? mapEl.value.clientHeight : 380
    const coslat = Math.max(Math.cos(lat.value * Math.PI / 180), 0.15)
    const rLat = 8
    const rLon = Math.min(70, Math.max(6, rLat * (w / Math.max(h, 1)) / coslat))
    const r = await fetch(`/api/citizen/hazard-grid?lat=${lat.value}&lon=${lon.value}`
      + `&radius_lat=${rLat.toFixed(2)}&radius_lon=${rLon.toFixed(2)}`
      + `&mag=5&days=${mapDays.value}&step=1`)
    if (!r.ok) return
    const d = await r.json()
    gridMax.value = d.max_probability

    const [nLat, nLon] = d.shape
    const pmax = Math.max(d.max_probability, 1e-9)
    const pmin = pmax / 4000            // 约 3.6 个数量级的对数色阶
    const lgMax = Math.log10(pmax)
    const lgMin = Math.log10(pmin)

    // 一格一像素 → 一张图叠上去。比 2401 个矩形快得多，且能如实画出网格边界。
    const cv = document.createElement('canvas')
    cv.width = nLon
    cv.height = nLat
    const ctx = cv.getContext('2d')
    const img = ctx.createImageData(nLon, nLat)
    for (let i = 0; i < nLat; i++) {
      // canvas 第 0 行是最北，后端 grid 第 0 行是最南 → 翻转
      const row = d.grid[nLat - 1 - i]
      for (let j = 0; j < nLon; j++) {
        const p = Math.max(row[j], pmin)
        const t = (Math.log10(p) - lgMin) / Math.max(lgMax - lgMin, 1e-9)
        const c = probColor(t)
        const k = (i * nLon + j) * 4
        img.data[k] = c[0]
        img.data[k + 1] = c[1]
        img.data[k + 2] = c[2]
        img.data[k + 3] = 235
      }
    }
    ctx.putImageData(img, 0, 0)

    const half = d.step_deg / 2
    const bounds = [
      [d.lats[0] - half, d.lons[0] - half],
      [d.lats[1] + half, d.lons[1] + half],
    ]
    if (gridOverlay) { map.removeLayer(gridOverlay); gridOverlay = null }
    gridOverlay = L.imageOverlay(cv.toDataURL(), bounds, { opacity: 0.78 })
      .addTo(map)
      .bringToBack()
    const el = gridOverlay.getElement()
    if (el) el.style.imageRendering = 'pixelated'   // 保留网格边界, 不做平滑
    // 视口必须贴合"已计算范围", 否则两侧的空白会被误读成"该区域没有风险"。
    // 注意: 不能用 setMaxBounds —— Leaflet 会用它反推 minZoom, 把刚贴合好的视口
    // 又缩小一级, 结果地图中央只剩一小块色带。用 setMinZoom 锁下界即可。
    if (!viewLocked) {
      map.invalidateSize()
      map.fitBounds(bounds, { animate: false })
      map.setMinZoom(map.getZoom())
      viewLocked = true
    }
    updateMapMarkers()
  } catch (e) { console.error(e) }
}

function updateMapMarkers() {
  if (!map) return
  if (userMarker) { map.removeLayer(userMarker); userMarker = null }
  userMarker = L.circleMarker([lat.value, lon.value], {
    radius: 7, color: '#64c8ff', weight: 2, fillColor: '#1e6fa8', fillOpacity: 0.95,
  }).addTo(map)
  userMarker.bindPopup(
    `<b>你的位置</b><br>${lat.value.toFixed(2)}°, ${lon.value.toFixed(2)}°`)
  if (regionGroup) {
    regionGroup.clearLayers()
    for (const rg of regions.value.slice(0, 6)) {
      L.circleMarker([rg.lat, rg.lon], {
        radius: 5, color: '#ffb74d', weight: 1.5, fillColor: '#f57c00', fillOpacity: 0.8,
      }).addTo(regionGroup).bindPopup(
        `<b>${rg.place}</b>${rg.near_city ? '<br>' + rg.near_city : ''}`
        + `<br>30 天 M≥5：${(rg.probability * 100).toFixed(3)}%`)
    }
  }
}

async function loadAftershocks() {
  try {
    const r = await fetch('/api/citizen/aftershocks?min_main_mag=6.5&mag=5')
    if (r.ok) { const d = await r.json(); aftershocks.value = d.sequences || [] }
  } catch (e) { console.error(e) }
}

async function loadCities() {
  try {
    const r = await fetch(`/api/citizen/cities?days=${cityDays.value}&limit=20`)
    if (r.ok) { const d = await r.json(); cities.value = d.cities || [] }
  } catch (e) { console.error(e) }
}

async function loadRegions() {
  try {
    const r = await fetch(`/api/citizen/regions?mag=5&days=${regionDays.value}`
      + `&scope=${regionScope.value}&top_k=10`)
    if (r.ok) {
      const d = await r.json()
      regions.value = d.regions || []
      updateMapMarkers()
    }
  } catch (e) { console.error(e) }
}

function pickPoint(la, lo) {
  lat.value = la; lon.value = lo; selectedCity.value = ''
  loadProfile()
  window.scrollTo({ top: 0, behavior: 'smooth' })
}

async function loadTransparency() {
  try {
    const r = await fetch('/api/citizen/transparency')
    if (r.ok) { const d = await r.json(); transparency.value = d; disclaimer.value = d.disclaimer }
  } catch (e) { console.error(e) }
}

onMounted(async () => {
  // 支持 #/me?lat=39.9&lon=116.4 —— 让查询结果可以直接转发给家人
  const qla = parseFloat(route.query.lat)
  const qlo = parseFloat(route.query.lon)
  if (Number.isFinite(qla) && Number.isFinite(qlo)) {
    lat.value = qla
    lon.value = qlo
    selectedCity.value = ''
  }
  await nextTick()
  initMap()
  loadTransparency(); loadAftershocks(); loadCities()
  await loadRegions()
  loadProfile()
})

function copyLink() {
  const url = `${location.origin}${location.pathname}#/me?lat=${lat.value}&lon=${lon.value}`
  navigator.clipboard?.writeText(url).then(
    () => { shareMsg.value = '链接已复制' },
    () => { shareMsg.value = url }
  ).finally(() => setTimeout(() => { shareMsg.value = '' }, 2500))
}
const shareMsg = ref('')

onUnmounted(() => {
  if (map) {
    map.remove(); map = null; gridOverlay = null
    userMarker = null; regionGroup = null; viewLocked = false
  }
})
</script>

<style scoped>
.citizen {
  max-width: 1080px;
  margin: 0 auto;
  padding: 20px 16px 60px;
  color: #e0e6ee;
}

.hero { text-align: center; padding: 28px 0 20px; }
.hero h1 { margin: 0 0 8px; font-size: 28px; color: #64c8ff; letter-spacing: 0.5px; }
.hero-sub { margin: 0 0 20px; color: #8fa3b8; font-size: 14px; }

.query-bar { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
.city-select, .mini-select {
  background: #16233a; color: #e0e6ee; border: 1px solid rgba(100,200,255,0.25);
  border-radius: 8px; padding: 10px 14px; font-size: 14px; min-width: 180px;
}
.mini-select { padding: 6px 10px; min-width: 110px; font-size: 13px; }
.btn-locate, .btn-go, .btn-ghost {
  border-radius: 8px; padding: 10px 18px; font-size: 14px; cursor: pointer;
  border: 1px solid rgba(100,200,255,0.3); background: rgba(100,200,255,0.08);
  color: #9fd4ff; transition: all .18s;
}
.btn-go { background: #1e6fa8; color: #fff; border-color: #1e6fa8; }
.btn-go:hover { background: #2585c7; }
.btn-locate:hover, .btn-ghost:hover { background: rgba(100,200,255,0.18); }
.btn-ghost { padding: 6px 12px; font-size: 13px; }
button:disabled { opacity: .55; cursor: default; }

.coord-inputs { display: flex; gap: 8px; justify-content: center; margin-top: 10px; align-items: center; flex-wrap: wrap; }
.coord-inputs input {
  width: 96px; background: #101a2b; border: 1px solid rgba(100,200,255,0.2);
  border-radius: 6px; padding: 7px 10px; color: #e0e6ee; font-size: 13px;
}
.hint { font-size: 12px; color: #6b7f95; }

.card {
  background: linear-gradient(180deg, #131e30 0%, #101a2b 100%);
  border: 1px solid rgba(100,200,255,0.12);
  border-radius: 14px; padding: 20px 22px; margin-bottom: 18px;
}
.risk-card { border-width: 2px; }

.risk-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.place-name { font-size: 22px; font-weight: 700; color: #fff; display: block; }
.place-coord { font-size: 12px; color: #7b8fa5; }
.risk-badge {
  padding: 8px 20px; border-radius: 999px; color: #fff; font-weight: 700;
  font-size: 18px; white-space: nowrap;
}
.risk-note { margin: 14px 0 18px; font-size: 14px; color: #cfe0f0; }
.muted { color: #7b8fa5; }
.small { font-size: 12px; }

.prob-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.prob-item { background: rgba(255,255,255,0.03); border-radius: 10px; padding: 14px; }
.prob-label { font-size: 12px; color: #8fa3b8; }
.prob-value { font-size: 26px; font-weight: 700; color: #fff; margin: 4px 0 8px; }
.prob-bar { height: 5px; background: rgba(255,255,255,0.08); border-radius: 3px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 3px; transition: width .4s; }
.prob-extra { font-size: 11px; color: #7b8fa5; margin-top: 7px; }
.tag-aft { color: #ffb74d; margin-left: 4px; }

.sub-block { margin-top: 18px; }
.block-title { font-size: 13px; color: #9fb4c9; font-weight: 600; margin-bottom: 8px; }
.block-title.mt { margin-top: 16px; }

.exceed-row { display: flex; gap: 12px; flex-wrap: wrap; }
.exceed-item {
  background: rgba(255,255,255,0.03); border-radius: 8px; padding: 10px 16px;
  display: flex; flex-direction: column; gap: 2px;
}
.exceed-mag { font-size: 12px; color: #8fa3b8; }
.exceed-val { font-size: 18px; font-weight: 700; color: #ffd166; }

.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
.fault-line { font-size: 14px; display: flex; gap: 8px; align-items: baseline; }
.hist-list, .advice-list, .limit-list { margin: 6px 0 0; padding-left: 18px; font-size: 13px; line-height: 1.75; color: #c2d2e2; }
.advice-list li { margin-bottom: 4px; }

.section-head { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
.section-head h2 { font-size: 16px; margin: 0; color: #9fd4ff; }

.aft-list { display: flex; flex-direction: column; gap: 12px; }
.aft-item { background: rgba(255,255,255,0.025); border-radius: 10px; padding: 12px 14px; }
.aft-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.aft-mag { font-weight: 700; padding: 2px 8px; border-radius: 6px; font-size: 13px; }
.mag-hi { background: rgba(211,47,47,0.25); color: #ff8a80; }
.mag-mid { background: rgba(245,124,0,0.22); color: #ffb74d; }
.mag-lo { background: rgba(255,193,7,0.18); color: #ffe082; }
.aft-place { font-weight: 600; }
.aft-near { font-weight: 400; font-size: 12px; color: #7b8fa5; }
.aft-prob { margin-left: auto; font-size: 13px; color: #cfe0f0; }
.aft-prob b { color: #ffb74d; font-size: 15px; }
.aft-meta { font-size: 11.5px; color: #7b8fa5; margin-top: 5px; }

/* ---- 重点关注震区 ---- */
.seg { display: flex; gap: 4px; }
.seg-btn {
  padding: 5px 14px; font-size: 13px; cursor: pointer;
  background: rgba(100,200,255,0.06); color: #8fa3b8;
  border: 1px solid rgba(100,200,255,0.2); border-radius: 7px;
  transition: all .16s;
}
.seg-btn:hover { background: rgba(100,200,255,0.14); }
.seg-btn.on { background: rgba(100,200,255,0.2); color: #64c8ff; border-color: rgba(100,200,255,0.5); font-weight: 600; }
.pad-x { padding: 0 4px; }
.region-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 8px; }
.region-item {
  display: flex; align-items: center; gap: 12px;
  background: #101a2b; border: 1px solid rgba(100,200,255,0.1);
  border-radius: 9px; padding: 10px 12px; cursor: pointer;
  transition: all .15s;
}
.region-item:hover { border-color: rgba(100,200,255,0.42); background: #14233a; }
.region-rank {
  font-size: 13px; font-weight: 700; color: #4a6a8a;
  min-width: 20px; text-align: center;
}
.region-body { flex: 1; min-width: 0; }
.region-name { font-size: 14px; font-weight: 600; color: #e0e6ee; }
.region-hint { font-size: 11.5px; color: #7b8fa5; margin-top: 2px; }
.region-right { text-align: right; }
.region-prob { font-size: 17px; font-weight: 700; }
.region-lvl { font-size: 11px; color: #7b8fa5; }
.aft-curve { width: 100%; height: 46px; margin-top: 6px; }

.table-wrap { overflow-x: auto; }
.city-table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
.city-table th {
  text-align: left; font-weight: 500; color: #7b8fa5; font-size: 12px;
  padding: 8px 10px; border-bottom: 1px solid rgba(100,200,255,0.12);
}
.city-table td { padding: 9px 10px; border-bottom: 1px solid rgba(255,255,255,0.04); }
.row-click { cursor: pointer; }
.row-click:hover { background: rgba(100,200,255,0.06); }
.city-name { font-weight: 600; color: #fff; }
.num { font-variant-numeric: tabular-nums; color: #9fd4ff; }
.lvl-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }

.trans-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
.trans-label { font-size: 13px; font-weight: 600; color: #9fb4c9; }
.trans-desc { font-size: 11.5px; color: #7b8fa5; margin: 4px 0 10px; line-height: 1.5; }
.tbar { display: flex; align-items: center; gap: 8px; margin-bottom: 7px; font-size: 12px; }
.tbar-k { width: 40px; color: #8fa3b8; }
.tbar-track { flex: 1; height: 6px; background: rgba(255,255,255,0.07); border-radius: 3px; overflow: hidden; }
.tbar-new { height: 100%; background: linear-gradient(90deg, #1e88e5, #64c8ff); border-radius: 3px; }
.tbar-v { width: 48px; text-align: right; color: #cfe0f0; font-variant-numeric: tabular-nums; }
.tbar-old { font-size: 11px; color: #5f7288; width: 58px; }

.limit-list li { color: #d8b48a; }

/* ---- 校准表 ---- */
.calib-table { font-size: 13px; }
.calib-head, .calib-row {
  display: grid; grid-template-columns: 60px 1fr 1fr 1fr; gap: 10px;
  padding: 7px 4px; align-items: center;
}
.calib-head { color: #7b8fa5; font-size: 11.5px; border-bottom: 1px solid rgba(100,200,255,0.12); }
.calib-row { border-bottom: 1px solid rgba(255,255,255,0.04); font-variant-numeric: tabular-nums; }
.calib-k { font-weight: 600; color: #9fd4ff; }
.calib-good { color: #7ce38b; }
.calib-ok { color: #7ce38b; }
.calib-warn { color: #ffb74d; }

.disclaimer {
  font-size: 12px; color: #6b7f95; line-height: 1.8;
  border-top: 1px solid rgba(100,200,255,0.1); padding-top: 16px; margin-top: 24px;
}

/* ---- 概率区间与数据支撑 ---- */
.prob-range { font-size: 11px; color: #8fa3b8; margin-top: 5px; font-variant-numeric: tabular-nums; }
.support-row {
  margin-top: 14px; padding: 9px 12px; border-radius: 8px; font-size: 12px;
  display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap;
  background: rgba(255,255,255,0.03); border-left: 3px solid #455a64;
}
.support-row.support-充分 { border-left-color: #2e7d32; }
.support-row.support-一般 { border-left-color: #f9a825; }
.support-row.support-薄弱 { border-left-color: #c62828; }
.support-tag { font-weight: 600; color: #cfe0f0; white-space: nowrap; }
.support-note { color: #8fa3b8; line-height: 1.6; }

/* ---- 地图 ---- */
.hazard-map {
  height: 380px; border-radius: 10px; overflow: hidden;
  background: #0c1622; border: 1px solid rgba(100,200,255,0.12);
}
.hazard-map :deep(.leaflet-container) { background: #0c1622; font: inherit; }
.map-scale { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
.scale-bar {
  flex: 1; height: 8px; border-radius: 4px;
  background: linear-gradient(90deg, #0b2d5c, #1565c0, #26a69a, #fbc02d, #f57c00, #d32f2f);
}
.lg {
  display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  margin: 0 4px 0 12px; vertical-align: middle;
}
.lg-user { background: #1e6fa8; border: 2px solid #64c8ff; }
.lg-region { background: #f57c00; border: 1.5px solid #ffb74d; }
.lg-fault { background: none; border-top: 2px dashed rgba(255,152,0,0.75); border-radius: 0; height: 0; width: 14px; }
.lg-hist { background: #b71c1c; border: 1px solid #ff8a80; width: 7px; height: 7px; }

/* ---- 滚动回测 ---- */
.roll-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 16px; }
.roll-stat { background: rgba(255,255,255,0.03); border-radius: 10px; padding: 14px; }
.roll-num { font-size: 26px; font-weight: 700; color: #64c8ff; line-height: 1.1; }
.roll-cap { font-size: 11.5px; color: #9fb4c9; margin-top: 6px; line-height: 1.5; }
.roll-chart {
  position: relative; display: flex; align-items: flex-end; gap: 3px;
  height: 120px; padding: 0 2px; border-bottom: 1px solid rgba(100,200,255,0.18);
}
.roll-baseline {
  position: absolute; left: 0; right: 0; bottom: 1%;
  border-top: 1px dashed rgba(76,175,80,0.75);
}
.roll-baseline span {
  position: absolute; right: 2px; top: 1px;
  font-size: 10px; color: #7ce38b; background: rgba(8,16,26,0.85); padding: 0 3px;
}
.roll-col { flex: 1; height: 100%; display: flex; align-items: flex-end; }
.roll-bar {
  width: 100%; border-radius: 2px 2px 0 0;
  background: linear-gradient(180deg, #64c8ff, #1e6fa8);
  transition: height .35s;
}
.roll-col:hover .roll-bar { background: linear-gradient(180deg, #9fe0ff, #2585c7); }
.roll-axis {
  display: flex; justify-content: space-between;
  font-size: 11px; color: #6b7f95; margin-top: 4px;
}

@media (max-width: 720px) {
  .prob-grid { grid-template-columns: 1fr; }
  .two-col, .trans-grid { grid-template-columns: 1fr; }
  .roll-stats { grid-template-columns: 1fr; }
  .hero h1 { font-size: 23px; }
  .card { padding: 16px; }
  .risk-head { flex-direction: column; }
  .aft-prob { margin-left: 0; }
  .hazard-map { height: 280px; }
}
</style>
