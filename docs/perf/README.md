# 性能基准方法学与报告模板（CesiumGPU）

本文件是「性能工程与基准」的方法学说明与实测报告模板。**本文不含实测数字**：
实测结果由主会话按本模板落盘为 `bench-<YYYYMMDD>-<gpuSlug>.md`（放在 `docs/perf/` 目录下，
`gpuSlug` 为 GPU 名称的文件名安全写法）。指标定义、口径与局限以
`scripts/bench/compare-cesium.mjs` 的 `CAVEATS` 常量为准，本文只做复述与复现指引。

## 1. 工具与入口

| 工具 | 入口 | 说明 |
| --- | --- | --- |
| 引擎自测基准 | `npm run bench`（`node scripts/bench/run.mjs`） | 引擎侧场景（城市 3D Tiles、百万点、高斯泼溅）的帧时 / CPU / GPU 时间戳基准，带预算与基线门禁（`npm run bench:check`）。 |
| CesiumJS 对比 | `npm run bench:compare`（`node scripts/bench/compare-cesium.mjs`） | 与 CesiumJS 1.148.1 同机、同 Chrome、串行对比，产出 `compare.json` 与 `compare.md`。 |
| 对比页 | `scripts/bench/pages/cesium/` | 引擎侧 `cmp-*-engine.html` 与 CesiumJS 参照页 `cmp-*-cesium.html`，共用 `window.__bench` 协议。 |
| CesiumJS 获取 | `node scripts/bench/cesium-fetch.mjs [--offline]` | 拉取 / 校验 / 解包 CesiumJS 1.148.1 到本机缓存（不上库）。 |

相关源码：[compare-cesium.mjs](../../scripts/bench/compare-cesium.mjs)、
[cesium-fetch.mjs](../../scripts/bench/cesium-fetch.mjs)、
[bench-common.js](../../scripts/bench/pages/cesium/bench-common.js)、
[cmp-engine-common.js](../../scripts/bench/pages/cesium/cmp-engine-common.js)、
[compareCesium.spec.ts](../../tests/bench/compareCesium.spec.ts)。

## 2. 对比场景

两侧跑**同一份夹具、同一相机、同一视口（1280×720，dpr=1）、同一 Chrome**，串行执行，互不并发。

| 场景名 | 夹具（`fixtures` 下目录名） | 负载 | 特别设置 |
| --- | --- | --- | --- |
| `cmp-city-tiles` | `city-b3dm`（首选）或 `city-gltf`（回退） | 3D Tiles 城市模型，两侧均不挂影像 / 地形 | 两侧：天空盒、大气、雾、太阳、月亮、后处理（FXAA/bloom/godRays）全关、椭球面无光照置黑（CesiumJS 显式关 `globe.enableLighting` 且 `baseColor=黑`；引擎在 `initialize()` 前显式设 `globe.enableLighting=false`、`baseColor=黑`，并显式关 `postProcess`/`shadow`/`taa`）；两侧均保留默认方向光照明 3D Tiles 内容（引擎 `Scene` 默认 `DirectionalLight` intensity=1.2；CesiumJS 默认太阳光），仅地表椭球无光照置黑，引擎无天空盒/大气/雾/太阳/月亮 pass 可关；`maximumScreenSpaceError: 16`；禁相机输入；TAA 与阴影均不开；引擎对比页开启 `gpuTiming: true`。 |
| `cmp-points-1m` | `points-1m` | 1,048,576 点规范 pnts（同一根 ENU transform） | 引擎 `pointSizePx: 2` 且 `pointAttenuation: false`；CesiumJS `pointCloudShading: { attenuation: false }`（点尺寸映射是近似，见局限）。 |

- **相机**：由夹具 `tileset.json` 的根 `transform` 与 `boundingVolume.box` 在 Node 侧推导，
  命令行 `cam` 参数把同一组 `lon,lat,height,headingDeg,pitchDeg` 原样传给两侧页面。
  城市场景：位于根包围盒中心正南，俯仰 -35°，高度保证整个盒子落入 60° 水平视场；
  点云场景：位于中心正上方垂直俯视，高度留 10% 余量。两侧相机数值相同。
- **夹具路径**：默认 `--fixtures-dir` 为 `.omc/tmp/bench/fixtures/`。
  `scripts/bench/run.mjs` 默认把夹具放在 `<runDir>/fixtures/`；
  因此推荐先生成 `node scripts/bench/run.mjs --out .omc/tmp/bench`，
  或对比时显式传 `--fixtures-dir <runDir>/fixtures`。
- **城市回退**：`--city-variant auto`（默认）先找 `city-b3dm`；若 CesiumJS 侧对该 b3dm 失败，
  自动改用 `city-gltf` 重跑并在场景 `notes` 留痕。也可用 `--city-variant b3dm|gltf` 强制指定。

## 3. 方法

1. **获取 CesiumJS**：固定 1.148.1。`cesium-fetch.mjs` 先用 `npm view` 取 `dist.integrity`，
   再 `npm pack` 下载到独立临时目录、校验 sha512、用系统 `tar` 解包到独立空目录、
   检查无越界条目（含符号链接目标）后，只把 `Build/` 与许可文件迁入本机缓存目录。
   缓存有效则直接复用；`--offline` 且缓存缺失 / 无效时输出可识别的跳过结果
   （`skipped: true`、`reason: cesium-cache-missing`，退出码 0），不抛未处理异常。
2. **静态托管**：对比脚本启动一个临时 vite 开发服务器（`appType: 'mpa'`，root 为 `scripts/bench`），
   前置中间件以只读方式挂载 `/fixtures/`（夹具）与 `/cesium-build/`（CesiumJS 缓存构建），
   拒绝任何路径穿越（解码后再校验前缀与解析结果）。CesiumJS 页面用经典 `<script>` 加载
   `/cesium-build/Cesium.js`（`window.CESIUM_BASE_URL = '/cesium-build/'`）及其 `Widgets/widgets.css`；
   引擎页面通过 `/@fs/` 直接加载 `src/index.ts`（`?engineUrl=` 传入）。
3. **页面 ready 判据**（两侧一致：连续 10 帧稳态）：
   - 引擎侧：`Tileset3D` 已 `ready()`，`stats.drawn > 0`、`stats.requested === 0`、`stats.failed === 0` 连续 10 帧。
   - CesiumJS 侧：`Cesium3DTileset.fromUrl` 已 resolve，且 `tileset.tilesLoaded === true` 连续 10 帧。
   - `load.ms` = 页面开始（`window.__benchStart`）→ ready 的墙钟耗时。
   - 引擎侧对比页构造 `Tileset3D` 时显式传 `cacheCapacity: 1024`：`city-b3dm` 夹具完整工作集约
     160 条 content（80 个 l1 + 80 个 l0 祖先），引擎缺省容量 64 会把工作集每帧顶出 LRU 使
     `requested` 永不归零；该值只为容纳整个对比工作集，不改变 LOD 选择与采样帧。
   - 等待 ready 期间编排端每 5 s 轮询页面 `window.__benchDebug`（引擎侧 stats 时间线 + 错误）
     并写入日志；失败时最后现场随 `side-logs/<label>.log` 的 `diagPolls` 一并保存。
   - 两侧共同视觉设定见 `CAVEATS` 第 3 条：引擎对比页 `ViewerOptions.gpuTiming: true`；
     椭球面在 `viewer.initialize()` 之前置 `globe.enableLighting=false`、`globe.baseColor=黑`
     （`Globe.initialize()` 创建椭球图元时捕获该色），`postProcess`/`shadow`/`taa` 显式置 `false`；
     引擎缺省没有天空盒/大气/雾/太阳/月亮 pass。CesiumJS 参照页显式关
     skyBox/skyAtmosphere/fog/sun/moon/showGroundAtmosphere/fxaa，并设 globe 无光照、baseColor 黑。
4. **预热与采样**：ready 后再跑预热帧（`--warmup`，缺省城市场景 240 帧、点云 120 帧），
   随后采样 `--frames` 帧（缺省 300）。`--repeat N`（缺省 1）表示每个场景每一侧各起一次
   全新浏览器 profile 重复实测，汇总时对每次的中位数再取中位数，并给出 min–max 范围。
5. **浏览器**：本机 Chrome，`--headless=new`、`--disable-frame-rate-limit`、`--disable-gpu-vsync`、
   `--disable-background-timer-throttling`、`--disable-renderer-backgrounding`、`--disable-backgrounding-occluded-windows`、
   `--enable-unsafe-webgpu`、`--force-device-scale-factor=1`、`--window-size=1280,720`，每侧独立 `--user-data-dir`，
   经 CDP 驱动并在结束时按项目清理约定确认 Chrome 退出与 profile 删除。
6. **串行**：同一场景先引擎侧、后 CesiumJS 侧；两场景依次执行；任何一侧失败都记录到
   `check.failures`，另一侧照常完成，退出码为 1。

## 4. 指标定义

| 指标 | 定义 | 说明 |
| --- | --- | --- |
| `frame.medianMs` / `frame.p95Ms` | 页面内独立 `requestAnimationFrame` 循环记录的相邻帧时间戳间隔，取中位数 / p95（nearest-rank：排序后第 `ceil(0.95·n)` 个）。 | **参考指标**（两侧同法）：Chrome 已加 `--disable-frame-rate-limit --disable-gpu-vsync`，但无头下 rAF 仍可能被合成器节拍钳制（两侧常同为 ~6.1 ms、无区分度）；主对比指标是 `cpu.medianMs` 与 `load.ms`。 |
| `cpu.medianMs` / `cpu.p95Ms` | 主线程单帧引擎耗时。引擎侧 = 包裹后的 `Scene.render()` 同步耗时；CesiumJS 侧 = `scene.preRender` → `scene.postRender` 事件间耗时。 | **主对比指标**；口径近似而非恒等；不含合成与 GPU 排队。`performance.now()` 在非跨源隔离页面分辨率为 0.1 ms，CesiumGPU 单帧耗时贴近该量化下限时首位小数即噪声量级。 |
| `gpu` | 引擎对比页已启用 `ViewerOptions.gpuTiming: true`，适配器支持 timestamp-query 时从 `scene.gpuFrameSamples` 报出中位数（否则 `null`）；无节流下 GPU 回读延迟导致部分帧无样本（256 槽环形缓冲），报告以 `N=` 标注样本数；CesiumJS 侧恒为 `null`（不可比）。 | **不进入对比表**，只在报告里单列并注明不可对比。 |
| `load.ms` | 导航到 ready 的墙钟耗时（见第 3 节判据）。 | **主对比指标**；含各自库加载与解码路径差异，受缓存与 JIT 抖动影响。 |
| workload 与像素探针 | 两侧各自记录可见/选中瓦片、三角数、点数、`tileset.statistics` 等；中心 64×64 像素的非背景占比、亮度方差、均值（两侧同一公式）。 | 用于核对两侧确实在渲染同一负载；LOD 选择差异 > 20% 时必须先解释再谈帧时。 |

## 5. 实测报告模板

实测报告（`bench-<YYYYMMDD>-<gpuSlug>.md`）按下面的骨架填写，所有数字从同一次对比的
`compare.json` / `compare.md` 抄录，不手改、不四舍五入到失真、不跨次拼接。

```markdown
# CesiumGPU vs CesiumJS 1.148.1 同机性能对比（<GPU 型号>）

## 环境
| 项 | 值 |
| --- | --- |
| 日期 / 提交 | <占位> |
| CPU / 核心数 | <占位> |
| GPU / 驱动 | <占位> |
| 内存 | <占位> |
| OS / Chrome | <占位> |
| Node | <占位> |
| 视口 / dpr | 1280×720 / 1 |

## 两侧版本
- CesiumGPU：<占位：提交号与构建方式>
- CesiumJS：1.148.1（integrity：<占位>，来源：cache 或 download）

## 方法
- 预热帧 / 采样帧 / 重复次数：<占位>
- ready 判据：见 docs/perf/README.md 第 3 节（两侧各自连续 10 帧稳态）
- 启动方式：无头 Chrome，两侧同 flags（含 `--disable-frame-rate-limit --disable-gpu-vsync`）、同视口、串行

## 场景 cmp-city-tiles（夹具：<占位>；相机：<占位>）
| 指标 | CesiumGPU (WebGPU) | CesiumJS 1.148.1 (WebGL2) | 比值 GPU/JS | 备注 |
| --- | --- | --- | --- | --- |
| frame.medianMs | <占位> | <占位> | <占位> | 参考指标（可能被刷新节拍钳制） |
| frame.p95Ms | <占位> | <占位> | <占位> | |
| cpu.medianMs | <占位> | <占位> | <占位> | 主对比指标（口径近似） |
| cpu.p95Ms | <占位> | <占位> | <占位> | |
| load.ms | <占位> | <占位> | <占位> | 主对比指标（含库加载/解码差异） |

> GPU 时间戳：仅 CesiumGPU 侧（<占位：数值或「未启用/不可用」>）；CesiumJS 侧无同款公开 API，不可对比。

workload 核对与像素探针：从 compare.md 原样粘贴两张小表。
LOD 差异：<占位：若两侧三角数/点数差 > 20%，写明「同资产同机位、各引擎自有 LOD 选择」并解释>
场景注记：<占位：回退、重试等，无则写「无」>

## 场景 cmp-points-1m（夹具：<占位>；相机：<占位>）
（同上表格）

## 口径与局限
逐条照抄 compare.md 的「口径与局限」列表，不得删减；结论只陈述本次实测，
禁止无口径的「快 X 倍」表述。

## 结论
<占位：1–3 句，引用上面的数字与范围；明确写出哪些指标不可比。>
```

## 6. 口径与局限（固定清单）

实测报告必须包含以下全部条目（与 `compare-cesium.mjs` 的 `CAVEATS` 一致）：

1. **管线不同**：WebGPU（CesiumGPU，延迟 G-Buffer）vs WebGL2（CesiumJS，前向渲染）——帧时不可直接归因于引擎优劣。
2. **GPU 时间不可比**：GPU 时间戳只有 CesiumGPU 侧可测（对比页已启用 `gpuTiming`，支持 timestamp-query 时记录进 `scene.gpuFrameSamples`；无节流下 GPU 回读延迟导致部分帧无样本（256 槽环形缓冲），报告以 `N=` 标注样本数），CesiumJS 侧为 `null`（不可比）。
3. **两侧共同关闭**：无影像、无地形（椭球面）、天空盒/大气/雾/太阳/月亮全关、后处理（FXAA/bloom/godRays）关、TAA 与阴影关、禁相机输入；视口 1280×720 dpr=1。CesiumJS 侧显式关闭对应开关并设 `globe.enableLighting=false`、`globe.baseColor=黑`；CesiumGPU 侧无这些 pass 可关（天空盒/大气/雾/太阳/月亮），显式设 `globe.enableLighting=false`、`globe.baseColor=黑`、`postProcess.enabled=false`、`shadow.enabled=false`、`taa.enabled=false`；两侧均保留默认方向光照亮 3D Tiles 内容（引擎 `Scene` 默认 `DirectionalLight` intensity=1.2；CesiumJS 默认太阳光），仅地表椭球无光照置黑。
4. **cpu 口径差异与计时量化**：CesiumGPU 为 `Scene.render()` 同步耗时；CesiumJS 为 `preRender`→`postRender` 事件间耗时——近似而非恒等。`performance.now()` 在非跨源隔离页面分辨率为 0.1 ms，CesiumGPU 单帧耗时贴近该量化下限时首位小数即噪声量级。
5. **无头 Chrome 帧节拍限制**：两侧均用独立 rAF 时间戳间隔并以 `--disable-frame-rate-limit --disable-gpu-vsync --disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows` 启动，但无头 Chrome 下 rAF 仍可能被合成器节拍或同机并发负载钳制——主对比指标为 `cpu.medianMs` 与 `load.ms`，`frame.*` 只作参考；`--repeat` 大于 1 时给出各次范围。
6. **点尺寸映射近似**：`cmp-points-1m` 两侧点尺寸设置不同（引擎 `pointSizePx` 为固定 quad 半径；CesiumJS 用 `pointCloudShading` 默认点尺寸），填充率不可直接比。
7. **LOD 选择差异**：同资产同机位、各引擎自有 LOD 选择；CesiumJS 可见/选中瓦片数不是公开 API；若 workload 表里三角数/点数差 > 20%，须先看 workload 再解读帧时。
8. **load.ms 含库加载与解码路径差异**：CesiumJS 的 pnts 解码可能走 Worker、引擎在主线程——属真实差异但受缓存与 JIT 抖动影响。
9. **单次实测只代表当前环境**：结论只陈述本次实测，禁止无口径的「快 X 倍」。

## 7. 复现命令

首次运行（联网拉取并校验 CesiumJS 1.148.1，之后复用本机缓存）：

```bash
npm run bench:compare
```

离线运行（仅用本机缓存；缓存缺失时输出 `skipped: true`、`reason: cesium-cache-missing`，退出码 0）：

```bash
npm run bench:compare -- --offline
```

三次重复、指定场景与输出目录：

```bash
npm run bench:compare -- --repeat 3 --scene cmp-city-tiles
npm run bench:compare -- --out .omc/tmp/bench-cesium-runs/manual
```

显式指定夹具目录（`run.mjs` 默认把夹具放在 `<runDir>/fixtures/`）：

```bash
node scripts/bench/run.mjs --out .omc/tmp/bench
npm run bench:compare -- --fixtures-dir .omc/tmp/bench/fixtures
```

常用参数：

| 参数 | 缺省 | 含义 |
| --- | --- | --- |
| `--frames N` | 300 | 每侧采样帧数（预热之后）。 |
| `--warmup N` | 按场景（城市 240 / 点云 120） | 预热帧数。 |
| `--repeat N` | 1 | 每侧重复次数（各自全新浏览器 profile）。 |
| `--offline` | 关 | 不联网；缓存不可用时跳过对比（退出码 0）。 |
| `--scene A[,B]` | 全部两个场景 | 只跑指定场景（`--only` 同义）。 |
| `--city-variant auto\|b3dm\|gltf` | auto | 城市夹具选择；auto 先 b3dm 失败回退 gltf。 |
| `--fixtures-dir DIR` | `.omc/tmp/bench/fixtures` | 夹具根目录。 |
| `--out DIR` | `.omc/tmp/bench-cesium-runs/<时间戳>` | 证据输出目录。 |
| `--json` | 关 | stdout 只输出 result JSON（日志走 stderr）。 |
| `--keep` | 关 | 保留本次临时工作目录便于排查。 |

退出码：`0` 成功（含离线跳过）；`1` 任一场景失败或校验失败（结果 JSON 仍写出）；`2` 参数错误或内部异常。

换机复测步骤：

1. 安装依赖（Node 版本与上表一致），`npm ci` 后用 `npm run bench:list` 确认场景注册正常。
2. 确认机器空闲（关闭视频/构建等后台负载），显示器缩放设为 100%。
3. `node scripts/bench/run.mjs --out .omc/tmp/bench` 生成夹具。
4. `npm run bench:compare -- --repeat 3`；首次会联网拉取 CesiumJS 1.148.1 到本机缓存。
5. 检查输出目录里 `compare.json` 的 `check.ok === true`，按 `compare.md` 填写 `bench-<YYYYMMDD>-<gpuSlug>.md`。
6. 换机后结果只与该机环境绑定，不与其它机器的报告混表或求平均。

## 8. 输出与校验

- 输出目录（默认 `.omc/tmp/bench-cesium-runs/<时间戳>/`）：`compare.json`（完整结果）、`compare.md`（表格版报告）、`vite.log`（静态服务器日志）、失败侧的 `side-logs/<label>.log`。
- `check.ok` 要求所有选中场景两侧均成功、无页面错误 / CDP 异常、清理干净（Chrome 退出、profile 删除）。任一不满足即 `check.failures` 列出原因且退出码 1。
- 离线跳过时 `compare.json` 写 `skipped: true` 与 `skipReason: cesium-cache-missing`，`compare.md` 顶部有跳过说明。
- 单元测试：`npx vitest run tests/bench/compareCesium.spec.ts`（纯逻辑：integrity 解析校验、聚合与对比表生成、跳过判定、静态挂载路径穿越拒绝、相机推导、页面契约静态检查；不联网、不开浏览器）。

## 9. 引擎自测基准补充：splats-1m 变体、`--compare` 与门槛覆写

引擎自测基准（`npm run bench` / `npm run bench:check`）的详细用法见
[scripts/bench/README.md](../../scripts/bench/README.md)，自托管 GPU runner 的配置与标定见
[runner-setup.md](runner-setup.md)。本节只记录口径要点：

- **`splats-1m` 六个变体**：`full`（SplatModel 全量 1M，静止）、`fullOrbit`（同全量 + 轨道相机 heading 每帧 +0.5°）、
  `lod`（SplatLayer 仅剔除）、`budget200k`（SplatLayer 预算 200k）、`lodOrbit`（SplatLayer 仅剔除 + 轨道相机）、
  `budget200kOrbit`（SplatLayer 预算 200k + 轨道相机）；展开后的场景名 / `budgetKey` 为 `splats-1m:<variant>`。
- **orbit 口径才是量 LOD 收益的正确口径**：`SplatPass` 对静止相机走 static-camera 捷径，跳过逐帧投影/排序，
  静止的 `lod` 与 `full` 耗时几乎一样；只有 `lodOrbit` / `budget200kOrbit` 与 `fullOrbit` 三者同用运动相机，
  才能直接比较「全量 → 仅 LOD 剔除 → 200k 预算」的帧时差。
- **`--compare <prev.json>`**：`result.json` 里带上本次与上次逐场景关键指标（`gpu.medianMs` / `gpu.p95Ms` /
  `cpu.medianMs` / `cpu.p95Ms` / `frame.medianMs` / `load.ms`）的 Δ 与 Δ%，`report.md` 末尾输出对比表；
  **仅信息展示**，不参与预算判定与退出码，上次文件缺失 / 非法只记警告。
- **`minValidSamples` 按指标覆写**：`budgets.json` 中可写 `{ "gpu": 50 }` 这类对象，只放宽指定指标，未写的沿用
  `defaults` / 统一值（默认 60）；数值写法等价于三指标统一。`points-1m.minValidSamples.gpu = 50` 是帧计时 stride
  改动落地前的保守暂定值（实测 `points-1m` 的 GPU 有效样本 67–80）；`splats-1m:lodOrbit` / `splats-1m:budget200kOrbit`
  的 `limits` 已按真机实测标定（见 `budgets.json` 的 `calibrated.note`）。

