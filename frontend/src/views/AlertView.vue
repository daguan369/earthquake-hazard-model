<template>
  <div class="alert-view">
    <!-- 顶部：模式说明（诚实性优先，第一屏就讲清楚是什么） -->
    <section class="hero">
      <div class="hero-head">
        <h1>避险指挥台</h1>
        <span class="mode-pill">EEW 地震预警 + 短临关注区</span>
      </div>
      <p class="hero-sub">
        地震<b>已经发生</b>后，抢在破坏性 S 波到达前给出秒级避险窗口；并附未来 24/72 小时概率性关注区。
      </p>
      <div class="honest-note">
        <span class="hn-icon">ⓘ</span>
        这不是地震预报。系统不预测未来某场地震的时间/地点/震级。
        预警只在震后基于台网速报参数计算，参数可能修订，请以中国地震局正式预警为准。
      </div>
      <div class="toolbar">
        <button class="btn btn-primary" @click="loadAll" :disabled="loading">
          {{ loading ? '拉取中…' : '🔄 刷新实时预警' }}
        </button>
        <button class="btn" @click="loadSimulate" :disabled="loading">
          ▶ 会宁 M5.8 回放演示
        </button>
        <label class="live-toggle">
          <input type="checkbox" v-model="autoRefresh" /> 每 15 秒自动刷新
        </label>
        <span class="poll-status" :class="current?.poll?.last_poll_ok ? 'ok' : 'bad'">
          {{ pollText }}
        </span>
      </div>
    </section>

    <!-- 最高预警横幅 -->
    <section v-if="highestBanner" class="banner" :class="'lv-' + highestBanner.toLowerCase()">
      <span class="banner-icon">{{ highestBanner === 'RED' ? '⚠' : '!' }}</span>
      <div>
        <div class="banner-title">当前最高预警：{{ highestLabel }}</div>
        <div class="banner-sub">{{ highestDesc }}</div>
      </div>
    </section>

    <!-- 当前 EEW 预警 -->
    <section class="block">
      <div class="block-head">
        <h2>当前活跃地震预警（震后秒级）</h2>
        <span class="block-meta" v-if="current">
          回溯 {{ current.generated_at }} · {{ current.active_count }} 起活跃 · 轮询间隔 {{ current.poll?.interval_sec }}s
        </span>
      </div>

      <div v-if="!current || !current.events?.length" class="empty">
        <div class="empty-icon">◎</div>
        <p>当前无仍在避险窗口内的 M≥5 预警</p>
        <p class="empty-sub">这表示近 {{ windowHours }} 小时内没有"破坏波尚未到达"的事件，不代表"未来不会地震"。下方如有已结束事件仅供回溯。</p>
      </div>

      <div v-for="ev in current?.events || []" :key="ev.event_id" class="quake-card">
        <div class="quake-head">
          <div class="quake-mag" :class="'m-' + magClass(ev.magnitude)">M{{ ev.magnitude.toFixed(1) }}</div>
          <div class="quake-info">
            <div class="quake-place">{{ ev.place || '震中待确认' }}</div>
            <div class="quake-coord">
              {{ ev.lat.toFixed(2) }}°N, {{ ev.lon.toFixed(2) }}°E · 深 {{ ev.depth_km.toFixed(0) }}km
              · 已过 {{ ev.elapsed_s }}s · {{ ev.source }}
            </div>
            <div class="quake-time">发震 {{ fmtCst(ev.origin_time_cst) }}（北京时间）</div>
          </div>
          <span v-if="ev.is_preliminary" class="prelim">速报·待修订</span>
        </div>

        <div class="quake-stats">
          <div class="stat">
            <div class="stat-label">受影响城市</div>
            <div class="stat-value">{{ ev.actionable_count }}</div>
          </div>
          <div class="stat">
            <div class="stat-label">VI度以上半径</div>
            <div class="stat-value">{{ ev.affected_radius_intensity6_km || '—' }}<small> km</small></div>
          </div>
          <div class="stat">
            <div class="stat-label">类别</div>
            <div class="stat-value small-text">震后预警</div>
          </div>
        </div>

        <!-- 避险倒计时表 -->
        <table class="target-table" v-if="ev.targets?.length">
          <thead>
            <tr>
              <th>城市</th><th>震中距</th><th>S波到时</th><th>剩余避险</th>
              <th>预估PGA</th><th>烈度(±1度)</th><th>等级 / 建议</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="t in ev.targets.slice(0, 12)" :key="t.city"
                :class="'row-' + t.level.toLowerCase().replace('_arrived','-arrived')">
              <td class="t-city">{{ t.city }}</td>
              <td>{{ t.epicentral_km }} km</td>
              <td>{{ t.s_arrival_s }} s</td>
              <td>
                <span v-if="!t.s_arrived" class="countdown">{{ t.s_remain_s }} s</span>
                <span v-else class="arrived">已到达</span>
              </td>
              <td>{{ t.pga_g }} g</td>
              <td>{{ t.intensity_label }}</td>
              <td>
                <span class="level-chip" :class="'chip-' + t.level.toLowerCase().replace('_arrived','')">
                  {{ t.level_name }}
                </span>
                <span class="action">{{ t.action }}</span>
              </td>
            </tr>
          </tbody>
        </table>
        <div class="blind-note" v-if="ev.targets?.some(t => t.s_arrived)">
          ⚠ 震中附近存在 EEW 盲区（破坏波先于预警到达）——这是物理极限，系统如实标注"已到达"，请依规范就地避险。
        </div>
      </div>

      <!-- 已结束事件（破坏波已过，仅回溯，不触发避险横幅） -->
      <details class="ended-box" v-if="current?.ended_events?.length">
        <summary>已结束事件 {{ current.ended_events.length }} 起（破坏波已到达，仅回溯，不构成避险预警）</summary>
        <table class="target-table">
          <thead><tr><th>震级</th><th>位置</th><th>发震(北京)</th><th>震源</th><th>状态</th></tr></thead>
          <tbody>
            <tr v-for="ev in current.ended_events" :key="ev.event_id">
              <td><span class="tl-mag" :class="'m-' + magClass(ev.magnitude)">M{{ ev.magnitude.toFixed(1) }}</span></td>
              <td class="t-city">{{ ev.place }}</td>
              <td>{{ fmtCst(ev.origin_time_cst) }}</td>
              <td>{{ ev.source }}</td>
              <td><span class="ended-chip">预警窗口已关闭</span></td>
            </tr>
          </tbody>
        </table>
      </details>
    </section>

    <!-- 短临关注区 -->
    <section class="block">
      <div class="block-head">
        <h2>短临关注区（未来 24/72 小时·概率性）</h2>
        <div class="seg">
          <button :class="{ active: watchHours === 24 }" @click="watchHours = 24; loadWatch()">24h</button>
          <button :class="{ active: watchHours === 72 }" @click="watchHours = 72; loadWatch()">72h</button>
        </div>
      </div>
      <div v-if="!watchData?.available" class="empty small">
        <p>{{ watchData?.note || '短临产物加载中…' }}</p>
      </div>
      <table class="target-table" v-else>
        <thead>
          <tr><th>#</th><th>区域</th><th>坐标</th><th>近24h</th><th>近72h</th><th>等级</th><th>评分</th></tr>
        </thead>
        <tbody>
          <tr v-for="(r, i) in watchData.regions" :key="i">
            <td>{{ i + 1 }}</td>
            <td class="t-city">{{ r.province }}</td>
            <td>({{ r.lat }}, {{ r.lon }})</td>
            <td>{{ r.p24_seq }}%</td>
            <td>{{ r.p72_seq }}%</td>
            <td><span class="level-chip" :class="'chip-' + r.level.toLowerCase()">{{ r.level_name }}</span></td>
            <td>{{ r.score }}</td>
          </tr>
        </tbody>
      </table>
      <div class="disclaimer-line" v-if="watchData?.available">
        {{ watchData.disclaimer }}
      </div>
    </section>

    <!-- 震后余震跟踪（公众避险服务） -->
    <section class="block">
      <div class="block-head">
        <h2>震后余震避险跟踪</h2>
        <span class="block-meta">历史实测频率 + Omori 衰减 · 独立于生产模型</span>
      </div>
      <div class="af-query">
        <label>主震震级 <input v-model.number="afMag" type="number" step="0.1" min="5" max="9" /></label>
        <label>已过天数 <input v-model.number="afElapsed" type="number" step="0.1" min="0" /></label>
        <button class="btn" @click="loadAftershock" :disabled="loading">查询余震风险</button>
        <button class="btn" @click="loadHuining" :disabled="loading">会宁 M5.8 跟踪</button>
      </div>
      <div v-if="aftershock" class="af-result">
        <div class="af-headline">{{ aftershock.headline }}</div>
        <div class="af-meta">
          经验分箱 {{ aftershock.empirical_bin }} · 样本 {{ aftershock.sample_size?.toLocaleString() }} 次主震
          · {{ aftershock.data_note }}
        </div>
        <div class="af-windows">
          <div v-for="w in aftershock.windows" :key="w.days" class="af-win">
            <div class="af-win-label">未来 {{ w.days }} 天</div>
            <div class="af-win-val">{{ w.prob_pct }}<small>%</small></div>
            <div class="af-win-exp">期望 {{ w.expected_count }} 次</div>
          </div>
        </div>
        <div class="af-disclaimer">{{ aftershock.disclaimer }}</div>
      </div>
      <div v-else class="empty small"><p>输入主震参数或点击"会宁 M5.8 跟踪"查看余震风险。</p></div>
    </section>

    <!-- 事件时间线 -->
    <section class="block">
      <div class="block-head">
        <h2>近期事件时间线</h2>
        <span class="block-meta">速报目录 · M≥{{ timelineMinMag }}</span>
      </div>
      <div v-if="!timeline?.events?.length" class="empty small"><p>近期无记录事件</p></div>
      <ul class="timeline" v-else>
        <li v-for="e in timeline.events.slice(0, 15)" :key="e.id">
          <span class="tl-mag" :class="'m-' + magClass(e.magnitude)">M{{ e.magnitude.toFixed(1) }}</span>
          <span class="tl-place">{{ e.place }}</span>
          <span class="tl-coord">({{ e.lat.toFixed(1) }}, {{ e.lon.toFixed(1) }})</span>
          <span class="tl-time">{{ e.time_cst }}</span>
          <span class="tl-src">{{ e.source }}</span>
        </li>
      </ul>
    </section>

    <footer class="footer">
      {{ disclaimer }}
    </footer>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, watch } from 'vue'
import axios from 'axios'

const current = ref(null)
const watchData = ref(null)
const timeline = ref(null)
const aftershock = ref(null)
const afMag = ref(5.8)
const afElapsed = ref(0.25)
const loading = ref(false)
const autoRefresh = ref(false)
const windowHours = ref(6)
const watchHours = ref(72)
const timelineMinMag = ref(3.0)
const disclaimer = ref('')

let timer = null

const pollText = computed(() => {
  const p = current.value?.poll
  if (!p) return '轮询状态未知'
  if (!p.last_poll_utc) return '尚未拉取'
  return `已拉取 ${fmtTime(p.last_poll_utc)} · 第 ${p.poll_count} 次${p.last_poll_ok ? '' : ' · 目录空'}`
})

const highestBanner = computed(() => current.value?.highest_level || null)
const highestLabel = computed(() => ({
  RED: '红色预警', ORANGE: '橙色预警', YELLOW: '黄色预警', BLUE: '蓝色预警'
}[highestBanner.value] || ''))
const highestDesc = computed(() => ({
  RED: '强烈震动区，立即就地避险，远离窗户与悬挂物。',
  ORANGE: '强震动区，立即采取避震动作。',
  YELLOW: '有感震动区，注意防护。',
  BLUE: '轻微震动，保持注意。'
}[highestBanner.value] || ''))

function magClass(m) {
  if (m >= 7) return '7'
  if (m >= 6) return '6'
  if (m >= 5) return '5'
  return 's'
}

function fmtCst(s) {
  if (!s) return '—'
  const d = new Date(s)
  if (isNaN(d)) return s
  return d.toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false })
}

function fmtTime(s) {
  if (!s) return '—'
  const d = new Date(s)
  if (isNaN(d)) return s
  return d.toLocaleTimeString('zh-CN', { hour12: false })
}

async function loadCurrent() {
  const { data } = await axios.get('/api/alert/current', { params: { window_hours: windowHours.value } })
  current.value = data
  if (data.disclaimer) disclaimer.value = data.disclaimer
}

async function loadWatch() {
  const { data } = await axios.get('/api/alert/watch', { params: { hours: watchHours.value } })
  watchData.value = data
}

async function loadTimeline() {
  const { data } = await axios.get('/api/alert/timeline', { params: { min_mag: timelineMinMag.value } })
  timeline.value = data
}

async function loadAftershock() {
  const { data } = await axios.get('/api/alert/aftershock', {
    params: { mag: afMag.value, elapsed_days: afElapsed.value }
  })
  aftershock.value = data
}

async function loadHuining() {
  const { data } = await axios.get('/api/alert/huining')
  aftershock.value = data
  afMag.value = 5.8
  afElapsed.value = Math.max(0, (Date.now() - new Date('2026-12-14T05:13:00+08:00').getTime()) / 86400000)
}

async function loadAll() {
  loading.value = true
  try {
    await Promise.all([loadCurrent(), loadWatch(), loadTimeline()])
  } catch (e) {
    console.error('避险指挥数据加载失败', e)
  } finally {
    loading.value = false
  }
}

async function loadSimulate() {
  loading.value = true
  try {
    const { data } = await axios.get('/api/alert/simulate', { params: { offset_sec: 10 } })
    current.value = {
      mode: 'REPLAY',
      generated_at: '会宁回放（发震后10秒）',
      active_count: 1,
      highest_level: highestFrom(data),
      events: [data],
      poll: current.value?.poll
    }
    disclaimer.value = data.replay_note + ' ' + data.disclaimer
    // 时间线也切到震中附近
    const { data: tl } = await axios.get('/api/alert/timeline', {
      params: { min_mag: 3.0, lat: 35.79, lon: 105.38, radius_km: 400 }
    })
    timeline.value = tl
  } catch (e) {
    console.error('回放失败', e)
  } finally {
    loading.value = false
  }
}

function highestFrom(imp) {
  const rank = { RED: 4, ORANGE: 3, YELLOW: 2, BLUE: 1 }
  let h = 'NONE'
  for (const t of imp.targets || []) {
    if (t.s_arrived || t.s_remain_s <= 0) continue
    const c = t.level.replace('_ARRIVED', '')
    if ((rank[c] || 0) > (rank[h] || 0)) h = c
  }
  return h
}

watch(autoRefresh, (on) => {
  if (timer) { clearInterval(timer); timer = null }
  if (on) timer = setInterval(() => loadCurrent().catch(() => {}), 15000)
})

onMounted(() => {
  loadAll()
  loadHuining().catch(() => {})
})
onUnmounted(() => { if (timer) clearInterval(timer) })
</script>

<style scoped>
.alert-view { max-width: 1180px; margin: 0 auto; }
.hero { padding: 8px 4px 20px; }
.hero-head { display: flex; align-items: center; gap: 14px; }
.hero h1 { font-size: 24px; margin: 0; }
.mode-pill { font-size: 12px; padding: 4px 10px; border-radius: 20px; background: rgba(100,200,255,0.12); color: #64c8ff; border: 1px solid rgba(100,200,255,0.3); }
.hero-sub { color: #aab8c8; margin: 10px 0; font-size: 14px; line-height: 1.6; }
.hero-sub b { color: #ffd166; }
.honest-note { background: rgba(255,209,102,0.08); border: 1px solid rgba(255,209,102,0.25); border-radius: 8px; padding: 10px 14px; font-size: 13px; color: #e8d9a8; line-height: 1.6; display: flex; gap: 10px; }
.hn-icon { color: #ffd166; font-weight: 700; }
.toolbar { display: flex; gap: 12px; align-items: center; margin-top: 16px; flex-wrap: wrap; }
.btn { background: rgba(100,200,255,0.1); color: #cfe6ff; border: 1px solid rgba(100,200,255,0.25); padding: 9px 16px; border-radius: 8px; cursor: pointer; font-size: 13px; }
.btn:hover { background: rgba(100,200,255,0.2); }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-primary { background: rgba(100,200,255,0.22); border-color: #64c8ff; }
.live-toggle { font-size: 13px; color: #aab8c8; display: flex; align-items: center; gap: 6px; cursor: pointer; }
.poll-status { font-size: 12px; margin-left: auto; }
.poll-status.ok { color: #66bb6a; }
.poll-status.bad { color: #ef9a9a; }

.banner { display: flex; gap: 14px; align-items: center; padding: 14px 18px; border-radius: 10px; margin-bottom: 18px; border: 1px solid; }
.banner.lv-red { background: rgba(244,67,54,0.12); border-color: rgba(244,67,54,0.5); }
.banner.lv-orange { background: rgba(245,124,0,0.12); border-color: rgba(245,124,0,0.5); }
.banner.lv-yellow { background: rgba(251,192,45,0.12); border-color: rgba(251,192,45,0.5); }
.banner.lv-blue { background: rgba(100,200,255,0.1); border-color: rgba(100,200,255,0.4); }
.banner.lv-none { display: none; }
.banner-icon { font-size: 26px; }
.banner-title { font-size: 16px; font-weight: 700; }
.banner-sub { font-size: 13px; color: #c8d4e0; margin-top: 2px; }

.block { background: rgba(26,26,62,0.5); border: 1px solid rgba(100,200,255,0.12); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
.block-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; flex-wrap: wrap; gap: 10px; }
.block h2 { font-size: 16px; margin: 0; }
.block-meta { font-size: 12px; color: #8090a0; }

.empty { text-align: center; padding: 30px; color: #8a98a8; }
.empty-icon { font-size: 36px; opacity: 0.4; }
.empty p { margin: 8px 0; }
.empty.small { padding: 16px; font-size: 13px; }
.empty-sub { font-size: 12px; color: #6a7888; }

.quake-card { border: 1px solid rgba(100,200,255,0.15); border-radius: 10px; padding: 16px; margin-bottom: 14px; background: rgba(10,14,39,0.4); }
.quake-head { display: flex; align-items: center; gap: 14px; }
.quake-mag { font-size: 30px; font-weight: 700; min-width: 92px; text-align: center; padding: 8px; border-radius: 8px; }
.m-7 { color: #fff; background: #b71c1c; }
.m-6 { color: #fff; background: #e53935; }
.m-5 { color: #fff; background: #f57c00; }
.m-s { color: #ffd166; background: rgba(255,209,102,0.15); }
.quake-info { flex: 1; }
.quake-place { font-size: 16px; font-weight: 600; }
.quake-coord { font-size: 12px; color: #90a0b0; margin-top: 3px; }
.quake-time { font-size: 12px; color: #708090; margin-top: 2px; }
.prelim { font-size: 11px; color: #ffb74d; border: 1px solid rgba(255,183,77,0.4); padding: 3px 8px; border-radius: 12px; }
.quake-stats { display: flex; gap: 30px; margin: 14px 0; padding: 10px 0; border-top: 1px solid rgba(100,200,255,0.1); border-bottom: 1px solid rgba(100,200,255,0.1); }
.stat-label { font-size: 11px; color: #8090a0; }
.stat-value { font-size: 20px; font-weight: 600; color: #64c8ff; }
.stat-value small { font-size: 12px; font-weight: 400; }
.stat-value.small-text { font-size: 14px; }

.target-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.target-table th { text-align: left; padding: 8px 6px; color: #8090a0; font-weight: 500; border-bottom: 1px solid rgba(100,200,255,0.15); }
.target-table td { padding: 8px 6px; border-bottom: 1px solid rgba(100,200,255,0.07); }
.t-city { font-weight: 600; color: #d0e0f0; }
.countdown { color: #4caf50; font-weight: 700; font-size: 14px; }
.arrived { color: #ef9a9a; }
.action { color: #8090a0; font-size: 11px; margin-left: 6px; }
.row-red { background: rgba(244,67,54,0.08); }
.row-orange { background: rgba(245,124,0,0.06); }
.level-chip { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 11px; }
.chip-red { background: rgba(244,67,54,0.25); color: #ffcdd2; }
.chip-orange { background: rgba(245,124,0,0.25); color: #ffe0b2; }
.chip-yellow { background: rgba(251,192,45,0.2); color: #fff9c4; }
.chip-blue { background: rgba(100,200,255,0.15); color: #cfe6ff; }
.blind-note { margin-top: 12px; font-size: 12px; color: #ffb74d; background: rgba(255,183,77,0.08); padding: 8px 12px; border-radius: 6px; }
.ended-box { margin-top: 16px; border-top: 1px solid rgba(100,200,255,0.12); padding-top: 12px; }
.ended-box summary { cursor: pointer; font-size: 13px; color: #8090a0; padding: 6px 0; }
.ended-chip { font-size: 11px; color: #7a8898; background: rgba(120,136,152,0.12); padding: 2px 8px; border-radius: 10px; }
.af-query { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 16px; }
.af-query label { font-size: 13px; color: #aab8c8; display: flex; align-items: center; gap: 6px; }
.af-query input { width: 70px; background: rgba(10,14,39,0.6); border: 1px solid rgba(100,200,255,0.25); color: #cfe6ff; padding: 6px 8px; border-radius: 6px; font-size: 13px; }
.af-result { background: rgba(10,14,39,0.4); border: 1px solid rgba(100,200,255,0.15); border-radius: 10px; padding: 16px; }
.af-headline { font-size: 16px; font-weight: 600; color: #ffd166; margin-bottom: 6px; }
.af-meta { font-size: 12px; color: #90a0b0; margin-bottom: 16px; }
.af-windows { display: flex; gap: 12px; flex-wrap: wrap; }
.af-win { flex: 1; min-width: 110px; text-align: center; background: rgba(100,200,255,0.06); border-radius: 8px; padding: 12px 8px; }
.af-win-label { font-size: 12px; color: #90a0b0; }
.af-win-val { font-size: 26px; font-weight: 700; color: #ff9800; margin: 4px 0; }
.af-win-val small { font-size: 14px; }
.af-win-exp { font-size: 11px; color: #708090; }
.af-disclaimer { font-size: 11px; color: #708090; margin-top: 14px; line-height: 1.6; }

.seg { display: flex; border: 1px solid rgba(100,200,255,0.2); border-radius: 8px; overflow: hidden; }
.seg button { background: transparent; color: #90a0b0; border: none; padding: 6px 14px; cursor: pointer; font-size: 12px; }
.seg button.active { background: rgba(100,200,255,0.2); color: #64c8ff; }
.disclaimer-line { font-size: 11px; color: #708090; margin-top: 10px; line-height: 1.6; }

.timeline { list-style: none; padding: 0; margin: 0; }
.timeline li { display: flex; align-items: center; gap: 12px; padding: 7px 4px; border-bottom: 1px solid rgba(100,200,255,0.07); font-size: 12px; }
.tl-mag { font-weight: 700; min-width: 48px; text-align: center; border-radius: 4px; padding: 2px 0; }
.tl-place { flex: 1; color: #d0e0f0; }
.tl-coord { color: #8090a0; }
.tl-time { color: #90a0b0; }
.tl-src { color: #708090; font-size: 11px; }

.footer { font-size: 11px; color: #6a7888; text-align: center; padding: 16px; line-height: 1.7; }
</style>
