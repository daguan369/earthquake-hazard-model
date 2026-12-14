<template>
  <div class="map-view">
    <!-- 地图搜索定位 -->
    <div class="map-search" ref="searchBoxRef">
      <input v-model="searchQuery" @keyup.enter="searchLocation"
             placeholder="输入经纬度搜索（如 35.0, 139.0 或 35°N, 139°E）..."
             class="search-input" />
      <button @click="searchLocation" class="search-btn">🔍 定位</button>
      <button @click="resetView" class="search-btn">🏠 复位</button>
    </div>

    <!-- 数据控制 -->
    <div class="map-controls">
      <button @click="refreshData" :disabled="refreshing" class="ctrl-btn">
        <span v-if="refreshing" class="spinner"></span>
        {{ refreshing ? '刷新中...' : '🔄 刷新数据' }}
      </button>
      <button @click="toggleHeatmap" class="ctrl-btn">
        {{ showHeatmap ? '🗺️ 隐藏热力' : '🔥 显示热力' }}
      </button>
      <button @click="toggleEDF" class="ctrl-btn" :class="{ active: showEDF }">
        {{ showEDF ? '📊 隐藏危险性场' : '📊 危险性场' }}
      </button>
      <button @click="toggleEpicenters" class="ctrl-btn" :class="{ active: showEpicenters }">
        {{ showEpicenters ? '🎯隐藏震中' : '🎯涡旋震中' }}
      </button>
    </div>

    <!-- 地图容器 -->
    <div id="map-container"></div>

    <!-- 图例 -->
    <div class="map-legend">
      <div class="legend-title">图例</div>
      <div class="legend-item"><span class="dot red"></span> 预警 M≥7</div>
      <div class="legend-item"><span class="dot orange"></span> 预警 M5~7</div>
      <div class="legend-item"><span class="dot yellow"></span> 预警 M&lt;5</div>
      <div class="legend-item"><span class="dot blue"></span> 近期地震</div>
      <div class="legend-item"><span class="dot cyan"></span> 涡旋震中</div>
      <div class="legend-divider"></div>
      <div class="legend-item"><span class="legend-hint">💡 点击标记查看详情</span></div>
      <div class="legend-item"><span class="legend-hint">💡 滚轮放大 / 拖拽移动</span></div>
    </div>

    <!-- 坐标提示 -->
    <div class="coord-tooltip" v-if="mouseCoord">
      {{ mouseCoord }}
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted, nextTick } from 'vue'
import { useRoute } from 'vue-router'
import axios from 'axios'
import L from 'leaflet'
// 引入 leaflet.heat 插件（副作用注册 L.heatLayer）
import 'leaflet.heat'
import { formatLat, formatLon, formatCoord } from '../utils/format.js'

const route = useRoute()
const searchBoxRef = ref(null)

const showHeatmap = ref(false)
const searchQuery = ref('')
const mouseCoord = ref('')
const refreshing = ref(false)
const showEDF = ref(false)
const showEpicenters = ref(false)
let map = null
let markersLayer = null
let heatLayer = null
let edfOverlay = null
let epicenterLayer = null

// ============================================================
// 地图初始化
// ============================================================
const initMap = () => {
  map = L.map('map-container', {
    center: [30, 110],
    zoom: 4,
    zoomControl: true,
    scrollWheelZoom: true,
    doubleClickZoom: true,
    dragging: true,
  })

  // 高德地图底图
  L.tileLayer('https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}', {
    subdomains: ['1', '2', '3', '4'],
    attribution: '&copy; 高德地图 | 地震危险性模型 v2.1.1',
    maxZoom: 18,
    minZoom: 2,
  }).addTo(map)

  markersLayer = L.layerGroup().addTo(map)

  // 阻止搜索框的鼠标事件冒泡到地图（修复无法输入问题）
  nextTick(() => {
    if (searchBoxRef.value) {
      const els = searchBoxRef.value.querySelectorAll('*')
      els.forEach(el => {
        L.DomEvent.disableClickPropagation(el)
        L.DomEvent.disableScrollPropagation(el)
      })
    }
  })

  // 鼠标移动时显示坐标
  map.on('mousemove', (e) => {
    mouseCoord.value = formatCoord(e.latlng.lat, e.latlng.lng)
  })
  map.on('mouseout', () => {
    mouseCoord.value = ''
  })

  loadWarnings()

  // 如果 URL 带有定位参数，飞行到目标
  checkRouteParams()
}

// ============================================================
// URL参数定位 (从预测/预警页面跳转过来)
// ============================================================
function checkRouteParams() {
  const { lat, lon, zoom } = route.query
  if (lat && lon && map) {
    const z = parseInt(zoom) || 6
    map.flyTo([parseFloat(lat), parseFloat(lon)], z, {
      duration: 1.5,
      easeLinearity: 0.25,
    })
    // 添加一个临时高亮标记
    const hlMarker = L.circleMarker([parseFloat(lat), parseFloat(lon)], {
      radius: 12,
      color: '#ff0',
      fillColor: '#ff0',
      fillOpacity: 0.3,
      weight: 3,
      dashArray: '5, 5',
    }).addTo(map)
    hlMarker.bindPopup(`
      <b>📍 目标位置</b><br>
      ${formatCoord(parseFloat(lat), parseFloat(lon))}
    `).openPopup()
    // 8秒后自动移除
    setTimeout(() => { map.removeLayer(hlMarker) }, 8000)
  }
}

// 监听路由变化
import { watch } from 'vue'
watch(() => route.query, () => {
  if (map) checkRouteParams()
})

// ============================================================
// 搜索定位
// ============================================================
function searchLocation() {
  if (!map || !searchQuery.value.trim()) return
  const q = searchQuery.value.trim()

  // 支持多种输入格式:
  // "35.0, 139.0" / "35.0 139.0" / "35°N, 139°E" / "35N, 139E"
  let lat, lon

  // 度分秒格式 (35°N, 139°E)
  const degMatch = q.match(/(-?\d+\.?\d*)\s*°?\s*([NSns]?)\s*[,，\s]\s*(-?\d+\.?\d*)\s*°?\s*([EWew]?)/)
  if (degMatch) {
    lat = parseFloat(degMatch[1])
    lon = parseFloat(degMatch[3])
    // 处理方向符
    if (degMatch[2] && degMatch[2].toLowerCase() === 's') lat = -Math.abs(lat)
    if (degMatch[4] && degMatch[4].toLowerCase() === 'w') lon = -Math.abs(lon)
  } else {
    // 纯数字格式
    const parts = q.split(/[,，\s]+/).filter(p => p.length > 0)
    if (parts.length >= 2) {
      lat = parseFloat(parts[0])
      lon = parseFloat(parts[1])
    }
  }

  if (isNaN(lat) || isNaN(lon)) {
    alert('无法解析坐标，请使用格式: 35.0, 139.0 或 35°N, 139°E')
    return
  }
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) {
    alert('坐标超出范围！纬度 -90~90, 经度 -180~180')
    return
  }

  // 飞行到目标位置
  map.flyTo([lat, lon], 7, {
    duration: 1.5,
    easeLinearity: 0.25,
  })

  // 添加搜索标记
  const sMarker = L.marker([lat, lon], {
    icon: L.divIcon({
      className: 'search-marker',
      html: '<div style="background:#ff0;width:16px;height:16px;border-radius:50%;border:3px solid #f80;animation:pulse 1.5s ease-out infinite;"></div>',
      iconSize: [22, 22],
      iconAnchor: [11, 11],
    })
  }).addTo(map)
  sMarker.bindPopup(`<b>🔍 搜索结果</b><br>${formatCoord(lat, lon)}`).openPopup()
  setTimeout(() => { map.removeLayer(sMarker) }, 10000)

  searchQuery.value = ''
}

function resetView() {
  if (map) {
    map.flyTo([30, 110], 4, { duration: 1 })
  }
}

// ============================================================
// 加载预警和地震数据
// ============================================================
const loadWarnings = async () => {
  if (!map) return
  refreshing.value = true
  try {
    const [warnRes, eventRes] = await Promise.all([
      axios.get('/api/warnings'),
      axios.get('/api/events', { params: { days: 7, min_magnitude: 3 } })
    ])

    markersLayer.clearLayers()
    // 清除热力图层
    if (heatLayer) {
      map.removeLayer(heatLayer)
      heatLayer = null
    }

    // 预警标记
    const warnings = warnRes.data.warnings || []
    // 热力点数据: [lat, lon, intensity]
    const heatPoints = []

    warnings.forEach(w => {
      let color = '#ffc107'
      if (w.magnitude >= 7) color = '#ff0000'
      else if (w.magnitude >= 5) color = '#ff9800'

      const intensity = ((w.percentile_global ?? 0) / 100) * (w.magnitude || 4) / 10
      heatPoints.push([w.lat, w.lon, intensity])

      const marker = L.circleMarker([w.lat, w.lon], {
        radius: Math.max(8, (w.magnitude || 4) * 3),
        color: color,
        fillColor: color,
        fillOpacity: 0.4,
        weight: 2,
        bubblingMouseEvents: false,
      })

      marker.bindPopup(`
        <div style="font-family: sans-serif; min-width: 200px;">
          <b style="color:#ff5252; font-size: 15px;">⚠️ 地震预警</b><br>
          <table style="margin-top: 6px; font-size: 13px; line-height: 1.8;">
            <tr><td style="color:#888;">构造上限</td><td><b style="color:#ff6b6b;">M${w.magnitude_capable?.toFixed(1) || w.magnitude?.toFixed(1) || '?'}</b></td></tr>
            <tr><td style="color:#888;">50年特征</td><td>M${w.magnitude_50yr?.toFixed(1) || '?'}</td></tr>
            <tr><td style="color:#888;">位置</td><td style="font-family: monospace; color:#80d0ff;">${formatCoord(w.lat, w.lon)}</td></tr>
            <tr><td style="color:#888;">窗口概率</td><td>${((w.probability || 0) * 100).toFixed(1)}%</td></tr>
            <tr><td style="color:#888;">年化概率</td><td>${((w.probability_annualised || 0) * 100).toFixed(1)}%</td></tr>
            <tr><td style="color:#888;">全球分位</td><td>${(w.percentile_global ?? 0).toFixed(1)}</td></tr>
          </table>
          <div style="margin-top:8px; font-size:11px; color:#607080;">
            💡 点击下方"放大查看"按钮定位
          </div>
        </div>
      `)

      // 点击标记 → 飞行缩放
      marker.on('click', () => {
        map.flyTo([w.lat, w.lon], 7, { duration: 0.8 })
      })

      markersLayer.addLayer(marker)
    })

    // 如果热力图开启，渲染热力层
    if (showHeatmap.value && heatPoints.length > 0) {
      heatLayer = L.heatLayer(heatPoints, {
        radius: 30,
        blur: 20,
        maxZoom: 10,
        gradient: {
          0.0: '#0000ff',
          0.3: '#00ff00',
          0.6: '#ffff00',
          0.8: '#ff8800',
          1.0: '#ff0000',
        }
      }).addTo(map)
    }

    // 历史事件
    const events = eventRes.data.events || []
    const displayEvents = events.slice(0, 500)
    displayEvents.forEach(e => {
      const marker = L.circleMarker([e.lat, e.lon], {
        radius: Math.max(3, (e.magnitude || 1) * 1.5),
        color: '#4fc3f7',
        fillColor: '#4fc3f7',
        fillOpacity: 0.3,
        weight: 1,
        bubblingMouseEvents: false,
      })

      marker.bindPopup(`
        <div style="font-family: sans-serif; min-width: 180px;">
          <b style="color:#4fc3f7;">${e.place || '未知地点'}</b><br>
          <table style="margin-top: 4px; font-size: 12px; line-height: 1.8;">
            <tr><td style="color:#888;">震级</td><td><b>M${e.magnitude?.toFixed(1)}</b></td></tr>
            <tr><td style="color:#888;">位置</td><td style="font-family: monospace; color:#80d0ff;">${formatCoord(e.lat, e.lon)}</td></tr>
            <tr><td style="color:#888;">深度</td><td>${e.depth_km?.toFixed(1)} km</td></tr>
            <tr><td style="color:#888;">时间</td><td>${new Date(e.time).toLocaleString('zh-CN')}</td></tr>
          </table>
        </div>
      `)

      marker.on('click', () => {
        map.flyTo([e.lat, e.lon], 8, { duration: 0.8 })
      })

      markersLayer.addLayer(marker)
    })

  } catch (e) {
    console.error('Failed to load map data:', e)
    alert('加载数据失败: ' + (e.message || e))
  } finally {
    refreshing.value = false
  }
}

const refreshData = () => {
  loadWarnings()
  if (showEDF.value) loadEDFLayer()
  if (showEpicenters.value) loadEpicenterLayer()
}
const toggleHeatmap = () => {
  showHeatmap.value = !showHeatmap.value
  loadWarnings()
}

// ============================================================
// EDF场叠加层（canvas渲染+图片覆盖）
// ============================================================
const toggleEDF = async () => {
  showEDF.value = !showEDF.value
  if (showEDF.value) {
    await loadEDFLayer()
  } else {
    removeEDFLayer()
  }
}

const loadEDFLayer = async () => {
  try {
    const res = await axios.get('/api/edf-field', { params: { fused: true } })
    const d = res.data
    const { nlat, nlon, lat_range, lon_range } = d.grid_info
    // 创建画布渲染EDF场（灰度 → 蓝红渐变）
    const canvas = document.createElement('canvas')
    canvas.width = Math.min(nlon * 2, 1440)   // 最大1440宽
    canvas.height = Math.min(nlat * 2, 720)
    const ctx = canvas.getContext('2d')
    const imgData = ctx.createImageData(canvas.width, canvas.height)
    const field = d.field  // 259200长度的数组

    // 双线性插值上采样 + 伪彩色映射
    const w = canvas.width, h = canvas.height
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        // 映射到原始网格坐标
        const gl = (y / h) * nlat
        const gl0 = Math.floor(gl), gl1 = Math.min(gl0 + 1, nlat - 1)
        const gw = (x / w) * nlon
        const gw0 = Math.floor(gw), gw1 = Math.min(gw0 + 1, nlon - 1)
        const fl = gl - gl0, fw = gw - gw0
        // 双线性插值
        const v00 = field[gl0 * nlon + gw0] || 0
        const v10 = field[gl1 * nlon + gw0] || 0
        const v01 = field[gl0 * nlon + gw1] || 0
        const v11 = field[gl1 * nlon + gw1] || 0
        const v0 = v00 * (1 - fw) + v01 * fw
        const v1 = v10 * (1 - fw) + v11 * fw
        const v = v0 * (1 - fl) + v1 * fl
        // 伪彩色: 蓝(0) → 青(0.3) → 绿(0.5) → 黄(0.7) → 红(1.0)
        const idx = (y * w + x) * 4
        const r = Math.round(v < 0.5 ? 0 : (v - 0.5) * 510)
        const g = Math.round(v < 0.3 ? v / 0.3 * 140 : v < 0.7 ? 140 + (v - 0.3) / 0.4 * 115 : 255)
        const b = Math.round(v < 0.3 ? 200 - v / 0.3 * 200 : 0)
        imgData.data[idx] = r
        imgData.data[idx + 1] = g
        imgData.data[idx + 2] = b
        imgData.data[idx + 3] = Math.round(v * 140 + 40)  // alpha 40-180
      }
    }
    ctx.putImageData(imgData, 0, 0)
    const dataUrl = canvas.toDataURL('image/png')
    // 图片覆盖
    const bounds = [[lat_range[0], lon_range[0]], [lat_range[1], lon_range[1]]]
    if (edfOverlay) map.removeLayer(edfOverlay)
    edfOverlay = L.imageOverlay(dataUrl, bounds, { opacity: 0.45, zIndex: 5 }).addTo(map)
  } catch (e) {
    console.error('EDF layer load error:', e)
    showEDF.value = false
  }
}

const removeEDFLayer = () => {
  if (edfOverlay) { map.removeLayer(edfOverlay); edfOverlay = null }
}

// ============================================================
// 涡旋震中标记层
// ============================================================
const toggleEpicenters = async () => {
  showEpicenters.value = !showEpicenters.value
  if (showEpicenters.value) {
    await loadEpicenterLayer()
  } else {
    removeEpicenterLayer()
  }
}

const loadEpicenterLayer = async () => {
  try {
    const res = await axios.get('/api/epicenters')
    const epicenters = res.data.epicenters || []
    if (epicenterLayer) map.removeLayer(epicenterLayer)
    epicenterLayer = L.layerGroup()
    epicenters.forEach(ep => {
      // 涡旋震中: 菱形标记 + 脉冲动画
      const marker = L.marker([ep.lat, ep.lon], {
        icon: L.divIcon({
          className: 'epicenter-marker',
          html: `<div style="width:14px;height:14px;background:linear-gradient(135deg,#0ff,#08f);transform:rotate(45deg);border:2px solid #0ff;box-shadow:0 0 10px #0ff;animation:epicenter-pulse 1.5s ease-in-out infinite;"></div>`,
          iconSize: [18, 18],
          iconAnchor: [9, 9],
        })
      }).addTo(epicenterLayer)
      marker.bindPopup(`
        <div style="font-family:sans-serif;min-width:200px;">
          <b style="color:#0ff;font-size:14px;">🌀 涡旋震中</b><br>
          <table style="margin-top:6px;font-size:12px;line-height:1.8;">
            <tr><td style="color:#888;">位置</td><td style="font-family:monospace;color:#0ff;">${formatCoord(ep.lat, ep.lon)}</td></tr>
            <tr><td style="color:#888;">涡旋强度</td><td>${(ep.vortex_strength || 0).toFixed(3)}</td></tr>
            <tr><td style="color:#888;">EDF值</td><td>${(ep.edf || 0).toFixed(4)}</td></tr>
            <tr><td style="color:#888;">|▽EDF|</td><td>${(ep.grad_mag || 0).toFixed(3)}</td></tr>
          </table>
        </div>
      `)
    })
    epicenterLayer.addTo(map)
  } catch (e) {
    console.error('Epicenter layer load error:', e)
    showEpicenters.value = false
  }
}

const removeEpicenterLayer = () => {
  if (epicenterLayer) { map.removeLayer(epicenterLayer); epicenterLayer = null }
}

// ============================================================
// 生命周期
// ============================================================
onMounted(initMap)
onUnmounted(() => {
  if (map) {
    map.remove()
    map = null
  }
})
</script>

<style scoped>
.map-view {
  position: relative;
  height: calc(100vh - 100px);
}

/* 搜索框 — 避开 Leaflet 默认缩放控件 (+/- 在 top:10px left:10px) */
.map-search {
  position: absolute;
  top: 10px;
  left: 55px;
  z-index: 1001;
  display: flex;
  gap: 6px;
  align-items: center;
  /* 确保鼠标事件不被地图捕获 */
  pointer-events: auto;
}
.search-input {
  width: 320px;
  padding: 8px 14px;
  background: rgba(20, 25, 50, 0.95);
  border: 1px solid rgba(100, 200, 255, 0.4);
  border-radius: 8px;
  color: #b0c0d0;
  font-size: 13px;
  outline: none;
  transition: border-color 0.2s;
  pointer-events: auto;
}
.search-input:focus {
  border-color: rgba(100, 200, 255, 0.8);
  box-shadow: 0 0 8px rgba(100, 200, 255, 0.2);
}
.search-input::placeholder { color: #406080; }
.search-btn {
  padding: 8px 14px;
  background: rgba(100, 200, 255, 0.15);
  border: 1px solid rgba(100, 200, 255, 0.3);
  border-radius: 8px;
  color: #64c8ff;
  cursor: pointer;
  font-size: 13px;
  white-space: nowrap;
  transition: background 0.15s;
  pointer-events: auto;
}
.search-btn:hover { background: rgba(100, 200, 255, 0.25); }

/* 控制按钮 */
.map-controls {
  position: absolute;
  top: 10px;
  right: 10px;
  z-index: 1000;
  display: flex;
  gap: 8px;
}
.ctrl-btn {
  padding: 8px 14px;
  background: rgba(20, 25, 50, 0.95);
  border: 1px solid rgba(100, 200, 255, 0.3);
  border-radius: 8px;
  color: #64c8ff;
  cursor: pointer;
  font-size: 13px;
  transition: background 0.15s;
  pointer-events: auto;
}
.ctrl-btn:hover { background: rgba(100, 200, 255, 0.2); }
.ctrl-btn:disabled { opacity: 0.5; cursor: not-allowed; }
.ctrl-btn.active { background: rgba(100, 200, 255, 0.3); border-color: rgba(100, 200, 255, 0.6); }

#map-container {
  width: 100%;
  height: 100%;
  border-radius: 12px;
  overflow: hidden;
}

/* 图例 */
.map-legend {
  position: absolute;
  bottom: 20px;
  left: 20px;
  z-index: 1000;
  background: rgba(20, 25, 50, 0.95);
  border: 1px solid rgba(100, 200, 255, 0.2);
  border-radius: 10px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 160px;
}
.legend-title {
  font-size: 13px;
  font-weight: 600;
  color: #64c8ff;
  margin-bottom: 4px;
}
.legend-item {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: #b0c0d0;
}
.legend-divider {
  border-top: 1px solid rgba(100, 200, 255, 0.1);
  margin: 2px 0;
}
.legend-hint {
  font-size: 10px;
  color: #506080;
}
.dot.cyan { background: #00e5ff; box-shadow: 0 0 6px rgba(0,229,255,0.5); }

.dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex-shrink: 0;
}
.dot.red { background: #ff0000; box-shadow: 0 0 6px rgba(255,0,0,0.5); }
.dot.orange { background: #ff9800; box-shadow: 0 0 6px rgba(255,152,0,0.5); }
.dot.yellow { background: #ffc107; }
.dot.blue { background: #4fc3f7; }

/* 坐标提示 */
.coord-tooltip {
  position: absolute;
  bottom: 10px;
  right: 10px;
  z-index: 1000;
  background: rgba(20, 25, 50, 0.92);
  border: 1px solid rgba(100, 200, 255, 0.2);
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 11px;
  color: #80d0ff;
  font-family: 'Consolas', 'Monaco', monospace;
  pointer-events: none;
}

/* 加载动画 */
.spinner {
  display: inline-block;
  width: 14px;
  height: 14px;
  border: 2px solid rgba(100,200,255,0.2);
  border-top-color: #64c8ff;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
</style>

<!-- 搜索标记动画 + 涡旋震中动画 (全局样式) -->
<style>
@keyframes pulse {
  0% { box-shadow: 0 0 0 0 rgba(255, 136, 0, 0.5); }
  70% { box-shadow: 0 0 0 20px rgba(255, 136, 0, 0); }
  100% { box-shadow: 0 0 0 0 rgba(255, 136, 0, 0); }
}
@keyframes epicenter-pulse {
  0% { box-shadow: 0 0 0 0 rgba(0, 229, 255, 0.7); }
  70% { box-shadow: 0 0 0 18px rgba(0, 229, 255, 0); }
  100% { box-shadow: 0 0 0 0 rgba(0, 229, 255, 0); }
}
.search-marker {
  background: transparent !important;
  border: none !important;
}
</style>
