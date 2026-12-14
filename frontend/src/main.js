import { createApp } from 'vue'
import { createPinia } from 'pinia'
import { createRouter, createWebHashHistory } from 'vue-router'
import App from './App.vue'

// 页面组件 (先定义空占位)
import Dashboard from './views/Dashboard.vue'
import MapView from './views/MapView.vue'
import DataSources from './views/DataSources.vue'
import BacktestView from './views/BacktestView.vue'
import PredictionsView from './views/PredictionsView.vue'
import ChinaPredictionsView from './views/ChinaPredictionsView.vue'
import FirstPrinciplesView from './views/FirstPrinciplesView.vue'
import CitizenView from './views/CitizenView.vue'
import AlertView from './views/AlertView.vue'

const routes = [
  { path: '/', name: 'Dashboard', component: Dashboard },
  { path: '/alert', name: 'Alert', component: AlertView },
  { path: '/me', name: 'Citizen', component: CitizenView },
  { path: '/map', name: 'Map', component: MapView },
  { path: '/data', name: 'DataSources', component: DataSources },
  { path: '/backtest', name: 'Backtest', component: BacktestView },
  { path: '/fp', name: 'FirstPrinciples', component: FirstPrinciplesView },
  { path: '/predictions', name: 'Predictions', component: PredictionsView },
  { path: '/china', name: 'ChinaPredictions', component: ChinaPredictionsView },
]

const router = createRouter({
  history: createWebHashHistory(),
  routes,
})

const app = createApp(App)
app.use(createPinia())
app.use(router)
app.mount('#app')
