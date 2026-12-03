# 对照 CesiumJS 回归（scripts/cesium-parity）

把「引擎行为是否与 CesiumJS 一致」做成可重复运行的回归：同一机位、同一条合成鼠标事件，分别打到
CesiumJS 1.121.1 参照页与本引擎示例页，录制相机位姿逐步对比；外加并排截图供目视。
零第三方依赖（Node ≥ 22 的全局 `WebSocket` / `fetch`、`node:http`）。

## 何时跑

- 改了相机输入（左/中/右键、滚轮、惯性、修饰键）、`Camera.setView/flyTo` 朝向、投影/fov、拾取射线；
  左键拖拽（`Camera.spin3D` / `Viewer._beginPan`）改完跑 `left` 组；
- 改了地形/影像 LOD 或贴地（跑 `parity:shots` 看并排截图）；
- 升级 Chrome 后（WGSL 布局/对齐曾随版本漂移）。

## 前置

1. Node ≥ 22；本机 Chrome（默认 `C:\Program Files\Google\Chrome\Application\chrome.exe`，可用 `SC_CHROME` 覆盖）。
2. 引擎示例服务器：`npx vite --port 3010 --strictPort`（或 `--engine http://...`）。
3. 外网：参照页从 unpkg 加载 Cesium 1.121.1，影像用天地图（密钥沿用示例页的）；地形组两侧都用
   ArcGIS World Elevation3D（参照页 `?terrain=1`，引擎 `14_terrain.html?terrain=arcgis`）。
4. 录制期间**不要动鼠标**：有头 Chrome 会被外来输入污染（异常跳变先重跑该组）。

## 命令

```bash
npm run parity            # 默认组 camera,ctrl（中键 + Ctrl 组合，约 15 分钟）
npm run parity:all        # camera,flick,ctrl,terrain
npm run parity:shots      # 并排截图 P1–P5（目视）
node scripts/cesium-parity/run.mjs --groups left              # 左键 spin3D：椭球 + 地形 × P6/P7（约 8 分钟）
node scripts/cesium-parity/run.mjs --groups flick --skip-cesium   # 复用已有 Cesium 真值只重录引擎
```

输出：`.omc/parity/<时间戳>/` 下 `cesium_<组>_<机位>.json`、`engine_<组>_<机位>.json`、`report.json`、`side_by_side/`。
退出码：全 PASS → 0。

## 怎么读

- `[PASS|FAIL|INFO] <组>/<case>: 每步Δpitch偏差max … | 终态 C(pitch,heading,H) E(…) | 松手后变化 …`
  - 每步偏差 = 两边**同一事件**引起的 pitch/heading 增量之差（椭球 ≤0.05°，地形 ≤0.3°）；
  - 终态 C/E = 松手 2.5 s 后的 pitch / heading / 高度；
  - 松手后变化 = 惯性（Cesium 变 >1° 则引擎须 >0.5°；Cesium <0.2° 则引擎 ≤1°）。
- 左键 case（`cases_left.json`，`button: "left"`）改看**星下点**（pan 不改 pitch/heading）：每步
  `|Δlat_E/Δlat_C − 1| ≤ 3%`、`|Δlon|` 同（Cesium 该步位移 <2e-6° 跳过）；终态高度 ≤ max(50 m, 3%)（地形组
  同样判）；慢拖（按住 ≥400 ms）松手后两边星下点位移 ≤ 25% 单步；甩动两边都有惯性且方向一致。
- `[INFO]` 只报告：`mid_right300`、`flick_right40`（Cesium 自身在合成长拖/水平甩动下不稳定）。

## 已知 Cesium 怪癖（对照时必须知道）

| 现象 | 原因 | harness 对策 |
|---|---|---|
| 同一像素连按，后一段拖拽行为变怪（上拖冲到 1 m） | Cesium 用「按下位置变化」判定新拖拽并重置粘性状态（`_tiltOnEllipsoid/_looking/_tiltCenterMousePosition`） | 每个 case 按下位置错开 (7·idx, 3·idx) px |
| 粘性只在走过地形路径后生效 | 入口每帧按 `_tiltCenterMousePosition ≠ 按下位置` 复位，而该字段只由地形路径写入 | 引擎按同机制实现（`TiltState.pivotRecorded`） |
| 快速甩动有时无惯性 | 按住 ≥0.4 s 不启用（`inertiaMaxClickTimeThreshold`）；CDP 往返会把按住推到门槛附近 | 甩动不逐步读位姿；`press_to_release_ms ≥ 400` 自动重录一次 |
| 惯性累计角随帧率变化 | `maintainInertia` 按渲染帧离散求和（60/94/166 fps ≈ 30°/48°/83°） | 只判「有无惯性 + 方向 + 终态钳制」，不判总量 |
| 终态停在天顶前 0.5–0.6° | `rotateVertical` 的 EPSILON2（0.01 rad）平行带 | 钳制判据用 ±0.1° 只对 pitch<−89.5 的 Cesium 样本 |
| fov 60° 作用于宽高较大边 | Cesium `PerspectiveFrustum.fov` 规则 | 引擎 2026-12-03 起同规则（`Camera.tanHalfFovXY` / `frustum.fovy`）；参照页保持默认 |
| setView(pitch) 以大地法线为 0° | Cesium 大地 ENU 语义 | 引擎 2026-12-03 起同基准（旧地心径向基准差 0.17°@30°N） |
| 左键地形拖拽的步长随按下点地形高变 | Cesium 在地心球 R = \|P₀\| 上求交（P₀ = 按下位置的深度拾取点）：相机到 P₀ 越近每像素球面间距越小 | **已对齐**（2026-12-03）：引擎 `Camera.spin3D` 同样在 R = \|P₀\| 球上求交，P₀ = GBuffer 回读优先、解析「射线 ∩ 地形」回退；两侧用同一 DEM（见下） |
| 地形组两侧 DEM 不同则左键无从对比 | pan 步长 ∝ 相机到 P₀ 的距离；terrain_hubei 在 P6（宜昌山区）落在 N30E110 数据洞（高 64 m vs 真地形 ~470 m） | 引擎侧一律 `14_terrain.html?terrain=arcgis`（与参照页同源 ArcGIS World Elevation3D）；P3（14 km 大视域）引擎侧 ArcGIS 瓦片加载重、录制慢（按住时长失真，但慢拖本就无惯性、判定不受影响） |
| 地形组首个 case 步长偏小（引擎 P6 曾 0.934） | 相机跳到机位后地形 LOD 要 ~1 s 收敛（引擎 sampleHeight 0.14 s 633 m → 0.33 s 475 m），首个按下点落在粗层 | 地形组两侧先录一个零步按压 `warmup`（只等 2.5 s），对比时剔除 |
| strafe（地下 / 掠射）比光标滞后一帧 | `continueStrafing` 的 end = 按下位置 + Σ后续增量，首帧位移不计入 | 引擎照搬（`PanState.strafeEndX/Y`）；只在边缘场景触发，harness 不判 |
| 水下导航一拖就被弹到地形 / 椭球面 + 1 m | Cesium 碰撞检测 `screenSpaceCameraController.enableCollisionDetection` 默认 true，潜水页面需自行置 false | 引擎同名开关 `camera.enableCollisionDetection` 默认 true，**且**手势开始时已在地面 / 水面之下则整段（含惯性）自动停用（`armCollisionDetection` / `collisionArmed`，96 页潜水视角；已记录的偏离） |
| 水下左键 / 中键拖拽的「手感」 | Cesium 开关关时水下走粘性 strafe（力臂 ~2 m，每次拖拽厘米级、pitch 不变；中键水下会抬出 +30.6 m） | **已知差异**：引擎水下左 / 中拖 = 原地 look3D（位置不动、视线随光标转，pitch ≈ +2.9°/80 px）——对潜水视角更有用，未对齐 Cesium strafe；要拍板后再做 |
| 甩动用例每步比值偶发 0.909 | harness 在 mouseReleased 之后才读末步位姿，Cesium 的 maintainInertia 按帧应用，松手与读数之间插入一帧即多含一帧惯性 | 2026-12-03 已改为松手前读（`dragtest.mjs` drag() 快速模式）；若复现先重跑 |

## 怎么加 case / 机位

- 机位：`dragtest.mjs` 的 `POSES`（度 + 米）；用例：`cases*.json`（`dx/dy` CSS px，`steps`，`button`，`stepDelay`，`ctrl`）。
- 新组：在 `run.mjs` 的 `groupList` 分派里加一行，并把 Cesium 不稳定的 case 加进 `INFO_DEFAULT`。
- 想对比拾取/投影：`ENGINE_PICK_JS` / `ENGINE_PROJECT_JS` 环境变量注入 JS（含 `__P__` 占位），引擎侧拾取
  `viewer.scene.camera.pickGlobe(ndcX, ndcY)`，投影 `camera.viewProjectionMatrix.values`（列主序）。

## 文件

| 文件 | 作用 |
|---|---|
| `cdp.mjs` | 裸 CDP 封装（Tab：call/js/pump/waitJs/screenshot/keepAlive；4 ms recv 超时是关键） |
| `dragtest.mjs` | 录制：合成鼠标事件 + 两侧位姿采样 |
| `compare.mjs` | 逐 case 对比与口径 |
| `run.mjs` | 一键编排（静态托管参照页、探测引擎、录制、对比、report.json） |
| `side_by_side.mjs` | 并排截图（目视） |
| `serve.mjs` | 零依赖静态服务 |
| `cesium_input.html` | Cesium 1.121.1 参照页（`__setPose/__pose/__pick/__project/__tilesLoaded/__ctrl`） |
