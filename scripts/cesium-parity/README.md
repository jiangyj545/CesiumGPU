# 对照 CesiumJS 回归（scripts/cesium-parity）

把「引擎行为是否与 CesiumJS 一致」做成可重复运行的回归：同一机位、同一条合成鼠标事件，分别打到
CesiumJS 1.121.1 参照页与本引擎示例页，录制相机位姿逐步对比；外加并排截图供目视。
零第三方依赖（Node ≥ 22 的全局 `WebSocket` / `fetch`、`node:http`）。

## 何时跑

- 改了相机输入（左/中/右键、滚轮、惯性、修饰键）、`Camera.setView/flyTo` 朝向、投影/fov、拾取射线；
  左键拖拽（`Camera.spin3D` / `Viewer._beginPan`）改完跑 `left` 组；地下 / 水下分支（`Camera.pickPositionOnTerrain` /
  `_pickUndergroundExit` / `_tiltCenterUnderground`、`isCameraUnderground`）改完跑 `underwater` 组；滚轮锚点
  （`Camera.wheelAnchor` / `pickTerrainOnRay`）改完跑 `wheel` 组；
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
node scripts/cesium-parity/run.mjs --groups underwater        # 地下 / 水下：UG（ArcGIS 地形下）+ U5（海面下 5 m），约 6 分钟
node scripts/cesium-parity/run.mjs --groups wheel             # 滚轮锚点 @P6 地形：3 档漂移 + pickGlobe 水平差，约 3 分钟
node scripts/cesium-parity/run.mjs --groups flick --skip-cesium   # 复用已有 Cesium 真值只重录引擎
```

输出：`.omc/parity/<时间戳>/` 下 `cesium_<组>_<机位>.json`、`engine_<组>_<机位>.json`、`report.json`、`side_by_side/`。
退出码：全 PASS → 0。

## 怎么读

- `[PASS|FAIL|INFO] <组>/<case>: 每步Δpitch偏差max … | 终态 C(pitch,heading,H) E(…) | 松手后变化 …`
  - 每步偏差 = 两边**同一事件**引起的 pitch/heading 增量之差（椭球 ≤0.05°，地形 ≤0.3°；地下组一律 0.05°）；
  - 终态 C/E = 松手 2.5 s 后的 pitch / heading / 高度；
  - 松手后变化 = 惯性（Cesium 变 >1° 则引擎须 >0.5°；Cesium <0.2° 则引擎 ≤1°）。
- 左键 case（`cases_left.json`，`button: "left"`）改看**星下点**（pan 不改 pitch/heading）：每步
  `|Δlat_E/Δlat_C − 1| ≤ 3%`、`|Δlon|` 同（Cesium 该步位移 <2e-6° 跳过）；终态高度 ≤ max(50 m, 3%)（地形组
  同样判）；慢拖（按住 ≥400 ms）松手后两边星下点位移 ≤ 25% 单步；甩动两边都有惯性且方向一致。
- 地下组（`underwater_*`，compare `--underground`）：左键 = Cesium strafe（纯平移，pitch/heading 不变，力臂 =
  离地距离 |地形高 − 相机高|），中键 = 地下 pivot（按下射线上 max(dSurf/5, 100 m)）。终态高度 ≤ max(3%, 2 m)；
  左键每步按**位移矢量**比较：Cesium 该步 <1e-6° 只比绝对差 ≤2e-6°，否则 |ΔE − ΔC| ≤ max(3 m, 3%)。
  验收锚点：U5/UG 中键 down80 → pitch −20 → −48.16、高度 +39（pivot 100 m）；左键 right80 全不变；U5 左键 ≈ 0。
- 滚轮组（`wheel_*`）：`锚点 C(lon,lat,h) E(…) | 累计漂移 C/E px | 累计高度 … | pickGlobe 口径偏离真拾取 … m`。
  引擎每档锚点漂移 ≤ max(Cesium 漂移 + 2 px, 3 px) 且锚点在光标视线 ∩ 地形上；两侧每档高度变化不同是已知的
  距离度量差异（Cesium `zoomRate × 比例` vs 引擎 `exp(delta)`），只报告。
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
| 水下左键 / 中键拖拽的「手感」 | Cesium 开关关时地下走 strafe（力臂 = 离地距离 \|地形高 − 相机高\|，纯平移、pitch 不变）；中键 pivot = 按下射线上 max(dSurf/5, 100 m)（`getTiltCenterUnderground`），下拖 80 px 升高 ≈ 39 m | **已对齐**（2026-12-03）：引擎 `Camera.isCameraUnderground`（大地高严格 < 脚下地形高，无地形层取 0）；地下拾取 = `pickPositionOnTerrain` → `_pickUndergroundExit`（射线穿出地表点：平视 = 远侧出射 → 力臂改用离地距离；朝天 = 头顶地表近点）；`_tiltCenterUnderground` 同公式。`underwater` 组 UG/U5 × 5 case 固化 |
| 地下相机的 GBuffer 拾取不可用（引擎侧） | Cesium 深度拾取靠 pick pass 关背面剔除拿到远侧出射点；引擎 GBuffer 从地下回读落在离光标射线 270 m 的 h=0 点（UG）/ 零向量（U5） | `Viewer._beginPan` 在 `isCameraUnderground` 时跳过 `scene.pick`，一律解析拾取 |
| 地下组首个 case 的 strafe 力臂偏大（Cesium +31 m vs 引擎 +6 m） | Cesium `scene._globeHeight` 只在相机变化 / 含该点的瓦片被渲染时刷新：相机跳到地下机位时 LOD 还粗，缓存着 738 m（`globe.getHeight` 同时刻已 211 m），零步 warmup 不触发刷新 | 地下组两侧先录一个 **8 px 左拖** warmup（`UNDERGROUND_WARMUP`）——相机动了，下一 case 的 setPose 才会按收敛后的 LOD 重算 |
| 地下滚轮缩放的距离度量 | Cesium 地下：`zoomOnVector` 沿光标射线 `camera.move`，步长 = min(拾取距离, dSurf·max(\|n̂·d̂\|, 0.5)·2) 的比例；引擎 `zoomTo` 按 exp(delta) 朝锚点缩 | **未移植**（偏离，已记录）：引擎地下滚轮锚点仍走 `pickTerrainOnRay`/`pickGlobe`，步长度量与 Cesium 不同；待拍板 |
| 滚轮缩放的距离度量（地上） | Cesium `zoomRate = zoomFactor·(拾取距离 − minHeight)` × 比例，<2e6 m 还带 β 支「朝目标转」+ setView 重 imposition；引擎 `zoomTo` 朝锚点 exp(delta) 缩放、不重瞄准 | **已知差异**，只锚点来源对齐（`wheel` 组：锚点漂移 + pickGlobe 水平差），距离度量不判 |
| 甩动用例每步比值偶发 0.909 | harness 在 mouseReleased 之后才读末步位姿，Cesium 的 maintainInertia 按帧应用，松手与读数之间插入一帧即多含一帧惯性 | 2026-12-03 已改为松手前读（`dragtest.mjs` drag() 快速模式）；若复现先重跑 |

## 怎么加 case / 机位

- 机位：`dragtest.mjs` 的 `POSES`（度 + 米；地下机位 UG / U5 见其中的注释）；用例：`cases*.json`（`dx/dy` CSS px，`steps`，`button`，`stepDelay`，`ctrl`；地下组 `cases_underwater.json`）。
- 新组：在 `run.mjs` 的 `groupList` 分派里加一行，并把 Cesium 不稳定的 case 加进 `INFO_DEFAULT`。
- 想对比拾取/投影：`ENGINE_PICK_JS` / `ENGINE_PROJECT_JS` 环境变量注入 JS（含 `__P__` 占位），引擎侧拾取
  `viewer.scene.camera.pickGlobe(ndcX, ndcY)`，投影 `camera.viewProjectionMatrix.values`（列主序）。

## 文件

| 文件 | 作用 |
|---|---|
| `cdp.mjs` | 裸 CDP 封装（Tab：call/js/pump/waitJs/screenshot/keepAlive；4 ms recv 超时是关键） |
| `dragtest.mjs` | 录制：合成鼠标事件 + 两侧位姿采样（`POSES` 含地下机位 UG / U5） |
| `wheeltest.mjs` | 滚轮锚点录制（`recordWheel`）与对比（`compareWheel`）：锚点拾取 + 投影 + 3 档 mouseWheel 漂移 |
| `compare.mjs` | 逐 case 对比与口径（`--terrain` 放宽角度、`--underground` 地下口径） |
| `run.mjs` | 一键编排（静态托管参照页、探测引擎、录制、对比、report.json） |
| `side_by_side.mjs` | 并排截图（目视） |
| `serve.mjs` | 零依赖静态服务 |
| `cesium_input.html` | Cesium 1.121.1 参照页（`__setPose/__pose/__pick/__project/__tilesLoaded/__ctrl`） |
