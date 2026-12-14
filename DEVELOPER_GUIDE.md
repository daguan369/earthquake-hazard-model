# 开发者指南 — 地震危险性模型 v2.1.1

> 适用版本：`v2.1.1-frozen-20261214`（指纹 `b6a3a55fca0cef11`）
> 本文件描述**当前**架构。v5.4 时代的 `physics_engine` EDF 链路已退出预测服务，
> 仅保留给 `/api/backtest*` 的历史对照，见第 7 节。

---

## 1. 三个必须理解的概念

1. **这是概率模型，不是预报器。** 输出是"某格未来 N 天至少一次 M≥m 的概率"，
   不是"某时某地会发生几级"。
2. **只有一个场。** 所有对外概率都来自 `hazard_model_v2`（MSK 多尺度核 + ETAS + 观测率锚定）。
   任何新增端点都必须经 `backend/api/production_api.py`，不得自己再拼一份场。
3. **只有一份格式化。** 列表字段（震级、概率、分级、地名）统一由
   `fp_routes._format_predictions()` 产生。改口径就改这一处，四个页面自动一致。

---

## 2. 数据流

```
USGS/CENC 目录 ──► catalog_store（去重 / 剔核试验 / 尾部增量）
                        │
                        ▼
              hazard_model_v2.spatial_field(m)   ← 多尺度高斯核 + 断层尾部地板
                        │                         + ETAS 余震 + 观测率锚定
                        ▼
              λ(M≥m) ──► probability(m, days) = 1 − exp(−λ)
                        │
                        ├─► /api/fp/*        （危险性页，原始口径）
                        ├─► production_api   （预测页 / 中国页 / 仪表盘 / 地图 / 导出）
                        └─► citizen_routes   （公众风险页）
```

**关键点**：`probability()` 含余震项；`exceedance_probability()` 是去掉余震的长期危险性。
两者不可混用于同一张榜单——混用会出现"年概率 < 30 天概率"的非嵌套结果。

---

## 3. 目录（只列与模型相关的）

```
backend/
├── api/
│   ├── main.py              FastAPI 装配、lifespan、健康检查、静态托管
│   ├── fp_routes.py         /api/fp/*  + _format_predictions（唯一格式化）
│   ├── production_api.py    统一出口：predictions/china/warnings/epicenters/edf
│   ├── citizen_routes.py    /api/citizen/*（公众风险）
│   ├── alert_routes.py      /api/alert/*（EEW 避险指挥）
│   └── routes.py            其余端点（事件/导出/回测/数据源状态）
└── core/
    ├── hazard_model_v2.py   生产模型：场组装、概率、区间、ETAS 参数
    ├── first_principles_engine.py  门面 + Kostrov 回退 + magnitude_capable
    ├── catalog_store.py     目录构建与缓存
    ├── fault_prior.py       GEM 断层 → 0.5° 地板尾部
    ├── etas.py              Omori-Utsu / Ogata 核
    ├── geo_regions.py       构造区命名 + 国界多边形掩码
    ├── physics_engine.py    [仅回测用] v5 场论引擎，不再服务预测
    └── config.py            权重、特征尺度、数据源口径（派生常量）
```

前端的 9 个视图：`Dashboard / PredictionsView / ChinaPredictionsView /
FirstPrinciplesView / MapView / CitizenView / AlertView / BacktestView / DataSources`。

---

## 4. 启动与最小验证

```bash
python tools/fetch_gem_faults.py     # 首次：下载 GEM 断层并构建先验
python run.py                        # http://localhost:8000
```

```bash
curl localhost:8000/api/health
python tools/contract_test.py        # 72 项前后端字段契约
python tools/check_province_labels.py
```

首次启动会拉约 20 万条历史事件建场（5–30 分钟，视网络）；之后走本地缓存。
前端开发模式用 `cd frontend && npm run dev`（5173，已配 `/api` 代理到 8000）。

---

## 5. 改代码的准入流程（硬性）

1. 改完先跑 `python freeze_certification.py`，**63 项必须全过**（它需要服务在线）；
2. 若改动影响场 / 率 / 校准，依次重跑
   `eval_production.py → eval_calibration.py → eval_stratified.py → rolling_backtest.py`，
   并把新数字同步到 `README.md` 第 2 节；
3. 跑 `python audit_full.py`，42 项必须全过；
4. 跑 `python freeze_manifest.py` 更新指纹，**在提交信息里写明指纹变化原因**；
5. 若只是改前端，至少跑 `npm run build` + `tools/contract_test.py`。

### 不能碰的不变量

- 三场（M5/M6/M7）逐格 `λ5 ≥ λ6 ≥ λ7`，且三个阈值共用同一尾部基；
- 概率必须在 [0,1]，不得输出绝对 0 以外的人工地板；
- `P(30d) ≤ P(365d)` 必须成立；
- 校准因子变化必须来自 `eval_calibration.py`，不得手改。

---

## 6. 新增数据源 / 端点

**数据源**：在 `fetchers/` 实现 `fetch()` 返回 `(360,720) float32`，在
`config.FUSION_WEIGHTS` 里给权重（0 = 预留）。注意：生产模型 `hazard_model_v2`
的主干**不使用** `FUSION_WEIGHTS` 做加权融合（那是 v5 的做法），
新源要真正生效必须进 `hazard_model_v2` 的场组装，并重跑第 5 节全流程。

**端点**：只读模型的操作放 `production_api.py` 里加函数，路由层薄封装；
不要直接 `import physics_engine`，也不要在路由里自己算概率。

---

## 7. 已知边界与历史包袱

| 项 | 现状 | 处理 |
|---|---|---|
| `/api/backtest*` | 仍是 v5 `physics_engine` 的 walk-forward，非认证口径 | 响应带 `frozen_baseline:false`，页面有横幅；认证指标看 `rolling_backtest.py` |
| `physics_engine.py` | 保留但不再服务预测 | 新代码不要依赖 |
| 历史脚本 | `test_tec_eval.py`、`compare_6d_7d.py` | 早期实验产物，保留作对照，**不属于现行链路**；运行会产生 `backtest_6d_vs_7d.json` 等本地文件，不入库 |
| GPS 应变场 | 可能滞后数十天 | `/api/health` 的 `field_freshness` 如实上报 |
| GEM 断层 | CC-BY-SA-4.0，不随仓库分发 | `tools/fetch_gem_faults.py` 本地生成 |
| 目录修订 | TEST 段指标随 USGS 补录漂移 ±0.2pp | 以版本清单日期为准 |

---

## 8. 常见故障

| 症状 | 原因 | 处理 |
|---|---|---|
| `freeze_certification.py` 连接被拒 | 它要请求 `127.0.0.1:8000` | 先 `python run.py` |
| 认证报"断层先验不可用" | 缺 `data/gem/*` | 跑 `tools/fetch_gem_faults.py` |
| 页面显示"离线" | 后端未就绪（建场中） | 等 `/api/health` 返回 200 |
| 预测页全为"极高" | Top-K 天然是同量级最危险格 | 看"全球分位"与"窗口概率"，不要只看分级 |
| 年化概率异常 | 对短窗概率做幂外推 | 必须用 `probability(m, 365)` |

---

## 9. 提交前自检清单

```bash
python -m py_compile backend/api/*.py backend/core/*.py
python tools/contract_test.py
python freeze_certification.py      # 63/63（需服务在线）
python audit_full.py                # 42/42
python tools/verify_fingerprint.py  # 指纹可复算
cd frontend && npm run build
```

以上全绿再提交；任何一项红，都不算完成。
