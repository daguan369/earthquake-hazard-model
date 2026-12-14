# 第三方依赖与许可声明

本项目自身采用 [PolyForm Noncommercial License 1.0.0](LICENSE.md)。
以下第三方组件遵循各自许可证，其条款优先于本项目许可证，适用于对应组件。

分发本项目的修改版本时，请同时保留本文件与各组件的版权声明。

## 后端（Python）

| 组件 | 版本 | 许可证 |
|---|---|---|
| FastAPI | 0.136.1 | MIT |
| Uvicorn | 0.47.0 | BSD-3-Clause |
| NumPy | 2.4.4 | BSD-3-Clause（含 0BSD / MIT / Zlib 组合） |
| SciPy | 1.17.1 | BSD-3-Clause |
| requests | 2.34.2 | Apache-2.0 |
| Pydantic | 2.13.4 | MIT |
| python-dotenv | 1.2.2 | BSD-3-Clause |
| aiohttp | 3.13.5 | Apache-2.0 AND MIT |
| httpx | 0.28.1 | BSD-3-Clause |
| python-docx | 1.2.0 | MIT |
| websocket-client | 1.9.2 | Apache-2.0 |
| urllib3 | 2.7.0 | MIT |

可选依赖：h5py（BSD-3-Clause）、pyshp（MIT）。

## 前端（JavaScript）

| 组件 | 版本 | 许可证 |
|---|---|---|
| Vue | 3.5.34 | MIT |
| Vue Router | 4.6.4 | MIT |
| Pinia | 2.3.1 | MIT |
| axios | 1.16.1 | MIT |
| Apache ECharts | 5.6.0 | Apache-2.0 |
| Leaflet | 1.9.4 | BSD-2-Clause |
| Leaflet.heat | 0.2.0 | BSD-2-Clause（Copyright © 2014 Vladimir Agafonkin） |
| Vite | 5.4.21 | MIT |
| @vitejs/plugin-vue | 5.2.4 | MIT |

## 数据

本仓库**不包含**任何原始观测数据。数据源及其条款见 README 第 7 节。
其中 USGS 数据属美国政府公有领域；GEM 全球活动断层数据库（GAF-DB）采用
**CC-BY-SA-4.0**（署名 + 相同方式共享），其派生的 `data/gem/fault_prior_05deg.npz`
不随本仓库分发，需由使用者本地生成；EMSC 事件流与 Nevada Geodetic Lab GPS 数据均要求署名；
CENC 速报数据仅允许本地使用，不得再分发。

## 引用

若在学术工作中使用本项目的模型或评估结果，请引用本仓库，并注明模型版本与指纹
（见 `data/MODEL_VERSION.json`），以便结果可复算。
