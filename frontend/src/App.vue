<template>
  <div id="app-container">
    <nav class="navbar">
      <div class="nav-brand">
        <span class="brand-icon">🌍</span>
        <span class="brand-text">地震预测大模型</span>
        <span class="brand-sub">概率性危险性评估 · v2.1.1</span>
      </div>
      <div class="nav-links">
        <router-link to="/alert" class="nav-link alert-link">🚨 避险指挥</router-link>
        <router-link to="/me" class="nav-link me-link">🏠 我的风险</router-link>
        <router-link to="/" class="nav-link">📊 仪表盘</router-link>
        <router-link to="/map" class="nav-link">🗺️ 地图</router-link>
        <router-link to="/fp" class="nav-link fp-link">🌍 危险性</router-link>
        <router-link to="/predictions" class="nav-link">🔮 预测</router-link>
        <router-link to="/china" class="nav-link china-link">🇨🇳 中国</router-link>
        <router-link to="/backtest" class="nav-link">📊 回测</router-link>
        <router-link to="/data" class="nav-link">📡 数据</router-link>
      </div>
      <div class="nav-status">
        <span :class="['status-dot', serverOnline ? 'online' : 'offline']"></span>
        <span class="status-text">{{ serverOnline ? '在线' : '离线' }}</span>
      </div>
    </nav>
    <main class="main-content">
      <router-view />
    </main>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import axios from 'axios'

const serverOnline = ref(false)

onMounted(async () => {
  try {
    const res = await axios.get('/api/health')
    serverOnline.value = res.data.status === 'ok'
  } catch {
    serverOnline.value = false
  }
})
</script>

<style>
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: #0a0e27;
  color: #e0e0e0;
  min-height: 100vh;
}

#app-container {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

/* 导航栏 */
.navbar {
  display: flex;
  align-items: center;
  padding: 12px 24px;
  background: linear-gradient(135deg, #1a1a3e 0%, #0d1b2a 100%);
  border-bottom: 1px solid rgba(100, 200, 255, 0.15);
  gap: 24px;
}

.nav-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.brand-icon { font-size: 24px; }
.brand-text { font-size: 18px; font-weight: 700; color: #64c8ff; }
.brand-sub {
  font-size: 12px;
  color: rgba(100, 200, 255, 0.6);
  border-left: 1px solid rgba(100, 200, 255, 0.3);
  padding-left: 10px;
}

.nav-links {
  display: flex;
  gap: 8px;
  margin-left: auto;
}

.nav-link {
  padding: 8px 16px;
  border-radius: 8px;
  color: #b0c0d0;
  text-decoration: none;
  font-size: 14px;
  transition: all 0.2s;
}

.nav-link:hover, .nav-link.router-link-active {
  background: rgba(100, 200, 255, 0.12);
  color: #64c8ff;
}
.nav-link.china-link { color: #ff9800; }
.nav-link.china-link:hover, .nav-link.china-link.router-link-active {
  background: rgba(255, 152, 0, 0.12);
  color: #ff9800;
}
.nav-link.fp-link { color: #66bb6a; }
.nav-link.fp-link:hover, .nav-link.fp-link.router-link-active {
  background: rgba(76, 175, 80, 0.12);
  color: #66bb6a;
}
.nav-link.me-link { color: #ffd166; font-weight: 600; }
.nav-link.me-link:hover, .nav-link.me-link.router-link-active {
  background: rgba(255, 209, 102, 0.14);
  color: #ffd166;
}
.nav-link.alert-link { color: #ff6b6b; font-weight: 600; }
.nav-link.alert-link:hover, .nav-link.alert-link.router-link-active {
  background: rgba(255, 107, 107, 0.14);
  color: #ff6b6b;
}

.nav-status {
  display: flex;
  align-items: center;
  gap: 6px;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}
.status-dot.online { background: #4caf50; box-shadow: 0 0 6px #4caf50; }
.status-dot.offline { background: #f44336; }
.status-text { font-size: 12px; color: #808090; }

/* 主内容区 */
.main-content {
  flex: 1;
  padding: 20px;
}
</style>
