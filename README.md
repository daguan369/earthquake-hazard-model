# 地震危险性模型 v2.1.1（Earthquake Hazard Model）

> 把全球 259,200 个 0.5° 格点按"未来地震概率"排序的**概率性地震危险性评估系统**，
> 附带秒级地震预警（EEW）与公众避险界面。
>
> 版本：`v2.1.1-frozen-20261214`　指纹：`b6a3a55fca0cef11`　认证：63/63 通过

**这不是地震预报系统。** 它不预测"某天某地发生几级地震"，输出的是每个格点在未来 N 天的
超越概率与 50 年特征震级。任何把它当作确定性预报使用的行为都超出其能力边界。

---

## 1. 它解决什么问题

传统地震危险性图（PSHA）通常只到国家/区域尺度、更新周期以年计。本项目把同一套物理链条
（Kostrov 应变率 → Kanamori 矩震级 → Gutenberg–Richter 频度）落到 0.5° 全球网格上，
做到**逐格给概率、每日可复算、全流程可审计**。

三个出口：

| 出口 | 内容 | 时间尺度 |
|---|---|---|
| 危险性排序 | 每格未来 1 年 M≥5/6/7 超越概率 + 50 年特征震级 | 年际 |
| 秒级预警 EEW | 已发震事件的影响圈与处置建议 | 秒级 |
| 公众风险 | 输入坐标 → 本地概率、最近城市、余震背景 | 天级 |

---

## 2. 实测指标（TEST 段，2022–2026，只跑一次）

| 阈值 | Top-1% 格点捕捉率 | Top-5% 格点捕捉率 | 信息增益 | 旧版信息增益 |
|---|---|---|---|---|
| M≥5 | **62.0%** | 91.5% | **4.72 bit** | 2.82 bit |
| M≥6 | **65.4%** | 91.2% | **4.85 bit** | 3.35 bit |
| M≥7 | **60.9%** | 87.0% | **4.46 bit** | 1.65 bit |

- 全球年频度锚点：M≥5 = 1789.2 次/年，M≥6 = 149.0，M≥7 = 15.1（与观测一致）
- 概率校准斜率：1.002 / 1.061 / 1.019
- 划分协议：网格 ≤2013 建成 → 权重拟合 2013–2017 → 模型选择 2017–2022 → **TEST 2022–2026.85 只跑一次**
- 滚动回测：M≥5 加权 63.3%（最差折 54.5%）、IG 4.85；M≥6 加权 66.8%

> 目录尾部每日增量会让 TEST 段内的事件数有微调，复算结果通常在上述数值 ±0.2 个百分点内波动；
> 这不是模型漂移，而是 USGS 对近期事件的修订。日期与指纹固定，数字以此版本清单为准。

4.72 bit 的含义：随机盲猜需要约 26 个格子，才等价于模型给出的 1 个格子（2^4.72 ≈ 26）。

复算方式见第 6 节，数字全部来自 `data/production_accuracy.json`，代码中无硬编码。

---

## 3. 架构

```
USGS/CENC 目录 ─┐
GPS 应变 ───────┤
热红外/重力 ────┼→ 场组装 hazard_model_v2.assemble_field()
地磁/电离层 ────┘        │
                         ├→ 概率模型（三阈值共用同一尾部基）
                         ├→ ETAS 余震（Omori-Utsu + Ogata 空间核）
                         └→ FastAPI /api/fp/*  →  Vue 3 前端
                                /api/citizen/*
单端口 8000 同时托管 API 与前端 dist。
```

关键约束（改代码前必读）：

1. 三场概率之和精确为 1，零概率格必须为 0；
2. 逐格 λ(M≥5) ≥ λ(M≥6) ≥ λ(M≥7)，三个阈值必须共用同一尾部基；
3. 场组装只允许走 `hazard_model_v2.assemble_field()`，不得出现第二份地板/混合实现；
4. 影响场/率/校准的改动，必须依次重跑 `eval_production → eval_calibration → eval_stratified → rolling_backtest` 并重新冻结指纹。

---

## 4. 快速开始

### 本地运行

```bash
git clone https://github.com/daguan369/earthquake-hazard-model.git
cd earthquake-hazard-model

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
# 国内网络可加速： pip install -r backend/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

python tools/fetch_gem_faults.py # 下载 GEM 断层数据并构建先验（约 12 MB）
cd frontend && npm ci && npm run build && cd ..
# 国内网络可加速： npm ci --registry=https://registry.npmmirror.com

cp .env.template .env            # 可选，不填也能跑（公开数据源）
python run.py                    # http://localhost:8000
```

**首次运行的耗时分布**（实测，干净克隆）：

| 阶段 | 耗时 | 说明 |
|---|---|---|
| `python run.py` 到 `/api/health` 返回 200 | **约 10–20 秒** | 启动只注入前兆场与近期事件，不建历史目录 |
| 第一次请求 `/api/fp/predictions` | **约 2 分钟** | 从 USGS 分页拉取约 19 万条历史事件，落盘 `data/cache/*.npz`（约 42 MB） |
| 之后的每次请求 | 数秒 | 直接读本地缓存 |

也就是说：**打开页面很快，但第一次看预测/危险性结果要等一次目录构建**。
`data/cache/` 已被 `.gitignore` 排除，不会进仓库。

> 跳过 `fetch_gem_faults.py` 也能启动，但断层先验不可用会导致地板尾部退化，
> **此时结果不可与 README 第 2 节的指标对比**，`freeze_certification.py` 也会报错。

### Docker

```bash
docker compose up --build
# 或
docker build -t earthquake-hazard:2.1 .
docker run -p 8000:8000 -v "$(pwd)/data:/app/data" earthquake-hazard:2.1
```

国内网络建议换源（不改 Dockerfile，构建参数即可）：

```bash
docker build \
  --build-arg NPM_REGISTRY=https://registry.npmmirror.com \
  --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple \
  --build-arg APT_MIRROR=mirrors.aliyun.com \
  -t earthquake-hazard:2.1 .
```

> 镜像实测：`python:3.13-slim` + `node:22-alpine` 两阶段构建，产物 561 MB；
> 容器启动约 15 秒（挂载已有 data 时），单端口同时提供 API 与前端。

---

## 5. 接口

| 方法 | 端点 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查、字段新鲜度、数据源口径 |
| GET | `/api/fp/predictions?m=7&days=365&top_k=100` | **冻结基线**：M≥m 高风险震区 Top-K |
| GET | `/api/fp/aftershocks` | 余震短期概率 |
| GET | `/api/citizen/profile?lat=&lon=` | 任意坐标的综合风险 |
| GET | `/api/citizen/transparency` | 技能评分、校准、已知局限（审计用） |
| GET | `/api/alert/current` | 当前 EEW 事件与处置建议 |
| GET | `/api/predictions?days=30&top_k=50` | 预测页：与 `/api/fp/predictions` **同一模型、同一格点、同一数值** |
| GET | `/api/predict/china` | 中国页：v2 概率场 + 国界多边形掩码 |
| GET | `/api/warnings` | 仪表盘：窗口内高风险震区快照 |
| GET | `/api/edf-field` | 地图热力层：1 年 M≥5 超越概率场（按 p99.9 归一化） |

> 全部预测类端点已统一到 `hazard_model_v2`，仅存一份场组装实现
> （`backend/api/production_api.py` 为统一出口，内部复用 `/api/fp` 的格式化函数）。
> v2.1.1 起不再有"研究态第二引擎"，`physics_engine` 仅保留给 `/api/backtest` 的历史对照。

---

## 6. 如何验证它不是"自说自话"

```bash
python freeze_certification.py          # 63 项逐层可证伪检查（需服务在线）
python audit_full.py                    # 42 项全链路审计（率守恒、单调性、端点一致性）
python eval_production.py               # 在 TEST 段复算第 2 节全部指标
python tools/contract_test.py           # 72 项前后端字段契约（含三入口一致性）
python tools/verify_fingerprint.py      # 只读重算版本指纹，不写任何文件
python tools/check_province_labels.py   # 地名/省份反查回归（39 个城市）
```

`data/MODEL_VERSION.json` 记录 20 个核心代码文件与 9 个评估证据文件的 sha256、
模型参数、验证协议与版本指纹。当前指纹：`b6a3a55fca0cef11`，状态 `FROZEN`。

克隆后可直接核对（只读，不写任何文件）：

```bash
python tools/verify_fingerprint.py   # 重算指纹与清单指纹必须逐位相同
```

> 指纹的计算方式：对下列内容做规范化 JSON 后取 sha256 前 16 位——
> 20 个代码文件的哈希（先归一化 CRLF→LF，保证任何平台结果一致）、
> `FIELD_CFG`、观测年频度锚点、ETAS 标定参数。
> 因此“指纹一致”意味着**代码与模型参数都没被改动**，与训练数据版本无关。

---

## 7. 数据来源与许可

| 数据 | 来源 | 许可/说明 |
|---|---|---|
| 地震目录 | USGS ComCat | 美国政府公开数据（公有领域） |
| 断层 | GEM Global Active Faults | **CC-BY-SA-4.0**，要求署名并以相同方式共享派生作品 |
| 实时事件流 | EMSC Seismic Portal | 公开 WebSocket，需署名 |
| 中国速报 | CENC | **仅本地使用，不随本仓库分发** |
| GPS 应变 | Nevada Geodetic Lab | 公开数据，需署名 |

**本仓库不包含任何原始观测数据。** `data/` 下的缓存与场文件均被 `.gitignore` 排除，
仅保留体积很小的评估证据 JSON（约 240 KB），用于复算指标。

特别注意 GEM 数据的 CC-BY-SA-4.0 与本项目 PolyForm Noncommercial 的差异：
前者允许商用但要求派生作品同样以 CC-BY-SA 共享，后者禁止商用。
为避免条款冲突，`data/gem/` 下的 geojson 与派生的 `fault_prior_05deg.npz` **均不随仓库分发**，
由使用者运行 `tools/fetch_gem_faults.py` 在本机下载与派生，相应许可义务由使用者承担。
该先验仅用于地板尾部配额，不参与主干场权重拟合。

---

## 8. 已知限制（请勿忽略）

1. **不是确定性预报。** 短临确定性路线已被三次独立证据链否定（22 篇文献、预注册盲测、代码审计）；应力场 Top-5% 单元在消除空间混淆后 p=0.475，无时间预测力。
2. **回测页仍是历史引擎。** `/api/backtest`、`/api/backtest/china` 计算的是 v5 `physics_engine` 的 walk-forward，**不是** v2.1 的认证指标；认证口径请用 `rolling_backtest.py` 与 `eval_production.py`。回测页已显式标注，统一工作排在下一版本。
3. **输入侧不完美。** GPS 应变场可能滞后数十天（`/api/health` 会如实报告 `gps_strain_age_days`）；CMT 库仑应力层尚未激活。
4. **Top-K 榜单天然集中。** 全球 Top-10 按定义都在同一量级，`极高` 会占多数；要看区分度请看"全球分位"与"窗口概率"，不要只看分级标签。
5. **EEW 不替代官方预警。** 它基于公开速报参数估算影响圈，不具备预警工程授权的台网与时效。
6. **不得用于实际防灾决策。** 见第 9 节。

---

## 9. 许可证：禁止商用

本项目采用 **[PolyForm Noncommercial License 1.0.0](LICENSE.md)**。

- ✅ 允许：个人学习、学术研究、教学、公益组织、政府与公共安全机构使用、修改与分发
- ❌ 禁止：任何商业目的使用，包括但不限于付费产品、商业咨询、SaaS 收费服务、内部商业化部署
- 分发修改版本时必须保留本许可证与 `Required Notice`

> **术语说明**：本仓库源代码公开可见，但许可证禁止商业使用。按 OSI（Open Source Initiative）
> 的定义，禁止商用的许可证**不属于**"开源软件（Open Source）"，准确表述是
> **源码公开（source-available）**。本项目在文档中使用"开源"一词时，均指源代码公开，
> 不代表已获得 OSI 认证。

**商用授权请联系：1626729447@qq.com**（请在邮件中说明使用主体、使用场景与部署范围）。

第三方依赖许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 10. 免责声明

本软件按"现状"提供，不附带任何明示或暗示担保。地震危险性评估存在不可消除的不确定性，
模型输出**不得**作为人员疏散、工程设防、保险定价或任何生命财产决策的唯一依据。
作者不对因使用本软件产生的任何直接或间接损失承担责任。
