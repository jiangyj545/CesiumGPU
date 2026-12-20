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
   **引擎侧按「真渲染帧」计窗**（第四波 W4 起，见 4.1）：预热再等到至少 `max(60, WARMUP/4)` 次 `Scene.render`，
   采样等到 `--frames` 次 `Scene.render`（兜底 200000 rAF / 60 s），`state.samplingWindow` 留痕；CesiumJS 侧没有
   GPU 背压门控、rAF 帧 = 渲染帧，仍按 rAF 帧计（与旧口径等价）。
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

### 4.1 GPU 时间戳 stride 采样与「真渲染帧」采样窗：`N` 的统计口径

`ViewerOptions.gpuTimingStride`（`Scene` 构造选项同名；正整数，缺省 `1` = 逐帧采样，命令流与引入前
逐字节相同）：`Scene._gpuTimingSeq` 每次渲染帧自增（seq = 渲染帧序号），只有 `seq % stride === 0` 的帧才
编码起止时间戳括号（2 个空 compute pass + `resolveQuerySet` + `copyBufferToBuffer` + `mapAsync`）；非采样帧
零时间戳命令、零 `mapAsync`、不写待配对 cpuMs 表。非正整数在 `Viewer` / `Scene` 构造时抛 `RangeError`。

- **`N` 的统计口径 = 抽帧真值，不是均值、不是外推**：采样窗 `(seqMark, seqMarkEnd]` 内每个采样帧
  产出一个真实的逐帧 `gpuMs`；报告里的 `N=` 是窗内**成功回读**的样本个数，中位数 / p95 直接对这
  批样本求分位。非采样帧没有样本、不插值、也不记 0。stride>1 时 N 的理论上限是采样帧数
  （≈ 窗内渲染帧数 / stride），**不能把 stride 当成「样本数不变」的压缩**。
- **采样窗由 `scene._gpuTimingSeq` 界定**：页面在采样开始 / 结束时读 `_gpuTimingSeq`（每次 `Scene.render`
  自增；门控跳过的 rAF 不调 `Scene.render`、不推进），按 `(seqMark, seqMarkEnd]` 过滤样本；stride
  只改变窗内样本密度，不改变窗口边界语义。
- **采样窗按「真渲染帧」计（第四波 W4 起，全部引擎基准页）**：GPU 背压门控下 rAF 帧 ≠ 渲染帧——无节流 rAF
  只有 0.2–0.9 ms，而 `onSubmittedWorkDone` 的兑现延迟约 2 ms（同机负载高时更久），连 GPU 只要 0.06 ms 的轻场景
  也会被门控节到只有 ~5–10% 的 rAF 真渲染（实测 city-tiles 300 rAF 帧只剩 20 次 `Scene.render`；points-1m 300 渲染 / 4728 rAF）。按 rAF 帧数定窗
  会让 `N` 与 JIT 预热都随机器负载漂移，所以引擎基准页（`city-tiles` / `gltf-model` / `points-1m` / `splats-1m` /
  `terrain-imagery` 与对比页引擎侧）的 `sample()` 改为：预热 = `WARMUP` 个 rAF 且再等 `max(60, WARMUP/4)` 次
  真渲染（兜底 30 s）；采样窗 = 等 **`FRAMES`（300）次 `Scene.render`** 再收窗（兜底 200000 rAF / 60 s），期间每个
  rAF 间隔照记进 `frameMs`（`frame.*` 仍是 rAF 参考口径）。`state.samplingWindow` 记 `targetRenderedFrames /
  renderedFrames / rafFrames / capped / warmupCapped`；`capped: true`（采样窗撞 200000 rAF / 60 s 兜底）或
  `warmupCapped: true`（预热等待撞 30 s 兜底）会进 `check.warnings`（`sampling-window-capped:<场景>` /
  `sampling-warmup-capped:<场景>`，不单独判失败——样本数门槛仍须满足）。门控关闭 / 垂直同步页面 rAF 帧 = 渲染帧，与旧 rAF 口径逐帧等价。
- **points-1m 用 stride=1（缺省）**：门控 + 保持帧把提交速率钉在 GPU 消化速率上（在途 ≤ 2 帧），时间戳
  回读不再被饿死（真机回读到达率 100%），`N = 300 / 1 = 300`，硬门槛 `minValidSamples.gpu = 100` 留 3× 余量。
  第三波曾用 `gpuStride=4` 对抗无门控时的回读饿死（N 67–81），现在不再需要；stride 机制保留（页面
  `?gpuStride=` / `diag.mjs --gpu-stride` / 单测），供需要稀疏采样的场景或 A/B 对照使用。所有引擎基准页
  `stride=1`。
- **`N` 与 `frame` 样本数**：CPU / GPU 样本数 = 渲染帧数 = `FRAMES`（300，GPU 再 ÷ stride）；`frame` 样本数 =
  窗内 rAF 间隔数（门控下可达数千——`minValidSamples.frame = 60` 恒满足，但 `frame.*` 分位描述的是 rAF 节拍、
  不是出帧率；有效渲染帧率要看「渲染帧数 / 窗口墙钟」）。

### 4.2 GPU 背压感知帧门控：`ViewerOptions.gpuBackpressureGating`（缺省开启）

大白话：GPU 像一个排队机，`Scene.render()` 每画一帧就往队伍里放一帧活；如果 GPU 还没干完、队伍里
已经排了 2 帧没消化，这个 rAF 就不再塞新帧（跳过 `Scene.render`），而是把上一帧的「复印件」原样放回
画布，等 GPU 干完一帧再真画。以前的做法是硬塞——塞到交换链没缓冲时 `getCurrentTexture()` 直接把主线程
卡住，CPU 侧量到的 `render` 耗时里混进了「等 GPU」的时间（points-1m 的 CPU p95 尖峰 0.9–1.2 ms、单次
最长 160 ms 全是这个）。

- **机制**：`Scene.render()` 提交后调 `queue.onSubmittedWorkDone()` 登记一个「在途帧」，Promise 兑现即
  归还；在途帧数 ≥ 2（`GPU_GATE_MAX_IN_FLIGHT`）时本 rAF 记 `rendered=false`：不进帧间隔环 / FPS
  计数、自动画质按跳帧记录；`requestRenderMode` 下**不轮询也不消费**调度器脏标记（`shouldRender`
  返回 true 会清脏，清了不画 = 丢帧），脏状态保留到下一个空闲 rAF 补画。
- **为什么跳帧还要「保持帧重放」**：Chrome 的合成器要求每个 rAF 都交出一张画布帧。真机对照（points-1m，
  门控跳帧但不出帧）：600 个 rAF 里 211 个 rAF 间隔 >10 ms（p95 28.8 ms、中位 1.7 ms）——跳过出帧
  让 Chrome 把无节流 rAF 节流到 ~30 ms 一拍，比阻塞还糟；改成每个 rAF 都交帧后降到 12 个（p95 4.4 ms，
  含同机并发负载）。所以门控一旦发现「上一帧到下一个 rAF 还没干完」，就让 `Scene` 在每帧末尾把交换链
  成品 `copyTextureToTexture` 进内部「保持帧」纹理，被门控跳过的 rAF 把它原样拷回交换链再提交
  （`Scene.presentHeldFrame()`，不跑任何 pass）。像素 = 上一帧成品逐字节拷贝。只留存**显示帧**：
  `render({ temporal: false })`（SensorCam 非显示采集直接渲染主画布）不留存，保持帧不会被传感器机位
  画面覆盖。布防有**滞回撤防**：布防后连续 120 个空闲 rAF（`GPU_HOLD_DISARM_FRAMES`，此时在途帧为 0）
  即停掉留存并释放纹理——一次主线程卡顿导致的偶然布防约 2 s@60Hz 后自动退场。
- **上限为什么是 2 不是 1**：垂直同步 60 Hz 页面里 GPU 一帧 15 ms 加完成回调的调度延迟就可能跨过下
  一个 rAF，上限 1 会把临界场景从 60 fps 砍到 30 fps；上限 2 时只要 GPU 跟得上刷新率就永不跳帧。
  无节流 rAF（基准用 `--disable-frame-rate-limit --disable-gpu-vsync`）下提交速度远超 GPU 消化速度，
  队列深度被钉在 ≤ 2 帧——门控只在「GPU-bound + 去节流」这种组合下生效；GPU 每帧都在下一个 rAF 前
  干完的页面（垂直同步下的绝大多数页面）**永不布防**：`Scene` 不多编码任何命令、不多建任何纹理。
- **画布 usage**：门控开启时 `Context` 配置画布多带 `COPY_SRC | COPY_DST`（`ContextOptions.canvasHoldUsage`，
  供交换链 ↔ 保持帧互拷）；渲染路径与像素不受 usage 影响。页面若自行 `gpuCanvas.configure(...)` 覆盖了
  usage（示例页 / 基准页的像素探针会这么做），拷贝会被校验拒绝 → 保持帧**自动停用**并 `console.warn`
  一次（门控退化为纯跳帧，不抛、不刷 uncapturederror）。探针 reconfigure 时应带上
  `RENDER_ATTACHMENT | COPY_SRC | COPY_DST`。
- **兜底**：看门狗按**最早未兑现帧的提交时刻**（每个在途帧记自己的提交时刻，不是「计数从 0 变 1 的
  时刻」——持续 GPU-bound 时计数永远在 1↔2 之间摆动、不会归零）：最早一帧超过 2000 ms 仍未兑现 →
  强制解锁并 `console.warn` 只告警一次（`recover()` 换新设备后重置告警位；渲染不会因异常队列停摆）；
  主线程长停顿（相邻 rAF 间隔 > 1000 ms：同步长任务 / 长 GC / 断点 / 系统睡眠）不算「未兑现时长」——停顿
  结束时在途帧的提交时刻整体平移到当前时刻、看门狗从停顿结束后再计 2000 ms（不误报；代价：GPU 真挂死
  且 rAF 被拖到 > 1 s 一拍时看门狗不触发，那种页面本就冻结，只能靠 `device.lost` / TDR 路径）；
  `destroy()` / `recover()` 复位在途登记、撤防保持帧、以代际 token 丢弃迟到回调，recover 后保持帧
  停用位也重置（旧设备的瞬态失败不永久连坐新设备）；队列没有 `onSubmittedWorkDone`（测试桩 / 旧实现）
  → 自动停用门控。`gpuBackpressureGating: false` 关闭后画布配置、命令流与引入前逐字节相同。
- **对基准口径的影响**：`cpuMs`（`Scene.render` 同步耗时）不再含交换链等待——这是本波 points-1m
  CPU p95 下降的来源；被门控的 rAF 只付一次纹理拷贝的 CPU（≈0.05 ms）且不计入 `cpuMs`（它没调
  `Scene.render`）；`frameMs` 仍是 rAF 时间戳间隔（页面侧 `rafIntervalsUntilRenders` 逐 rAF 记，与出帧无关）。GPU 时间戳
  只量 GPU 忙碌时间，布防后的帧多一次保持帧拷贝（计入 `gpuMs`，1280×720 bgra8unorm 约 0.02–0.05 ms）。
  `viewer.getDiagnostics().viewer` 给出 `gpuBackpressureGating`（是否生效）、`gpuGatedFrames`（被门控跳过
  的 rAF 数）与 `gpuHeldFrames`（其中用保持帧填上的帧数），基准页把它们写进 `state`——**报告必须同时
  给出 gpuGatedFrames**：为 0 说明门控未触发、数字与关闭门控同口径；非 0 说明 CPU / 帧间隔指标是在
  门控下测得，门控跳过的 rAF 不含场景渲染。基准页采样窗因此按真渲染帧计（300 次 `Scene.render`，
  `state.samplingWindow` 给出 `renderedFrames / rafFrames / capped / warmupCapped`；见 4.1）。报告里 `fps` 行
  在门控生效（`state.gpuGatedFrames > 0`）时改标为「rAF 节拍 fps」并附采样窗真渲染帧数——它**不是**有效渲染
  帧率（有效渲染帧率 = `renderedFrames` / 采样窗墙钟）。CesiumJS 侧没有等价机制（GPU-bound
  时它的 rAF 会被交换链阻塞），对比页的帧间隔 / CPU p95 列须按 `CAVEATS` 读。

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
10. **引擎侧 GPU 背压感知帧门控**：`ViewerOptions.gpuBackpressureGating`（缺省开启）在无节流下 GPU 在途帧达上限的 rAF 不重绘、改把上一帧保持帧拷回交换链——`cpuMs` / `frameMs` 因此不含交换链等待，被门控跳过的 rAF 数见结果 `state.gpuGatedFrames`（Viewer 启动以来的累计值，含 ready / 预热阶段，不能与采样窗 rAF 帧数相减；窗内实际渲染帧数看 `state.samplingWindow.renderedFrames` / `rafFrames`）；CesiumJS 侧无等价机制。帧间隔 / CPU p95 列须按 `docs/perf/README.md` 4.2 读，两侧渲染帧率不可直接用 `frame.medianMs` 反推。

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
- **`minValidSamples` 按指标覆写**：`budgets.json` 中可写 `{ "gpu": 100 }` 这类对象，只覆写指定指标，未写的沿用
  `defaults` / 统一值（默认 60）；数值写法等价于三指标统一。第四波（W4）起 `points-1m.minValidSamples.gpu = 100`
  （硬指标 N ≥ 100）：该场景采样窗按 300 次真渲染帧计（见 4.1）且 `gpuStride=1`，N = 300，门槛留 3× 余量
  （旧口径 50 / stride=4 已过时）；
  `splats-1m:lodOrbit` / `splats-1m:budget200kOrbit` 的 `limits` 已按真机实测标定（见 `budgets.json` 的 `calibrated.note`）。

