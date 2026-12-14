/**
 * 坐标格式化工具 — 全局统一使用
 * 确保所有位置信息带东西经/南北纬标注
 */

/** 格式化纬度: 正值→N(北纬), 负值→S(南纬) */
export function formatLat(lat) {
  if (lat === null || lat === undefined || isNaN(lat)) return '-'
  const abs = Math.abs(lat)
  const dir = lat >= 0 ? 'N' : 'S'
  return `${abs.toFixed(2)}°${dir}`
}

/** 格式化经度: 正值→E(东经), 负值→W(西经) */
export function formatLon(lon) {
  if (lon === null || lon === undefined || isNaN(lon)) return '-'
  const abs = Math.abs(lon)
  const dir = lon >= 0 ? 'E' : 'W'
  return `${abs.toFixed(2)}°${dir}`
}

/** 格式化坐标对 */
export function formatCoord(lat, lon) {
  return `${formatLat(lat)}, ${formatLon(lon)}`
}

/** 格式化坐标对（高精度） */
export function formatCoordPrecise(lat, lon, decimals = 1) {
  if (lat === null || lat === undefined || isNaN(lat)) return '-'
  if (lon === null || lon === undefined || isNaN(lon)) return '-'
  const latDir = lat >= 0 ? 'N' : 'S'
  const lonDir = lon >= 0 ? 'E' : 'W'
  return `${Math.abs(lat).toFixed(decimals)}°${latDir}, ${Math.abs(lon).toFixed(decimals)}°${lonDir}`
}

/** 格式化影响范围 */
export function formatArea(area) {
  if (!area) return ''
  const parts = []
  if (area.min_lat != null) parts.push(`${Math.abs(area.min_lat).toFixed(1)}°${area.min_lat >= 0 ? 'N' : 'S'}`)
  if (area.max_lat != null) parts.push(`${Math.abs(area.max_lat).toFixed(1)}°${area.max_lat >= 0 ? 'N' : 'S'}`)
  if (area.min_lon != null) parts.push(`${Math.abs(area.min_lon).toFixed(1)}°${area.min_lon >= 0 ? 'E' : 'W'}`)
  if (area.max_lon != null) parts.push(`${Math.abs(area.max_lon).toFixed(1)}°${area.max_lon >= 0 ? 'E' : 'W'}`)
  if (parts.length >= 4) return `纬度 ${parts[0]}~${parts[1]}, 经度 ${parts[2]}~${parts[3]}`
  return parts.join('~')
}

/** 格式化预计时间 */
export function formatHours(h) {
  if (!h || h > 720) return '>30天'
  if (h < 24) return h.toFixed(1) + '小时'
  return (h / 24).toFixed(1) + '天'
}

/** 格式化时间戳 */
export function formatTimestamp(ts) {
  if (!ts) return '-'
  try {
    const d = new Date(ts)
    if (isNaN(d.getTime())) return ts
    return d.toLocaleString('zh-CN', {
      year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit',
      hour12: false
    })
  } catch {
    return ts
  }
}

/** 格式化Unix毫秒时间戳 → 可读日期 (处理USGS event time) */
export function formatDateTime(ts) {
  if (!ts) return '-'
  try {
    // USGS uses milliseconds, need to detect and normalize
    const ms = ts > 1e12 ? ts : ts * 1000
    const d = new Date(ms)
    if (isNaN(d.getTime())) return String(ts)
    return d.toLocaleString('zh-CN', {
      year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit',
      hour12: false, timeZone: 'UTC'
    }) + ' UTC'
  } catch {
    return String(ts)
  }
}

/** 相对时间 */
export function formatRelativeTime(ts) {
  if (!ts) return '-'
  try {
    const d = new Date(ts)
    if (isNaN(d.getTime())) return ts
    const now = Date.now()
    const diff = now - d.getTime()
    if (diff < 60000) return '刚刚'
    if (diff < 3600000) return `${Math.floor(diff / 60000)} 分钟前`
    if (diff < 86400000) return `${Math.floor(diff / 3600000)} 小时前`
    return `${Math.floor(diff / 86400000)} 天前`
  } catch {
    return ts
  }
}

export default { formatLat, formatLon, formatCoord, formatCoordPrecise, formatArea, formatHours, formatTimestamp, formatRelativeTime }
