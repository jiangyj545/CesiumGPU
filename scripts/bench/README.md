# 性能基准套件（scripts/bench）

离线确定性微基准：固定 1280×720 / dpr=1 / 独立无头 Chrome（`--headless=new --enable-unsafe-webgpu`），跑真实引擎场景，量 GPU 帧时（`timestamp-query`）、CPU 帧时（`Scene.render()` 同步耗时）、rAF 间隔、加载耗时与 GPU 回读像素探针，产出 `result.json` + `report.md`，并按「机器指纹化基线」做相对回归门禁（`--check`）。

## 快速开始

```bash
npm run bench:list                 # 列场景 + requires() 判定（不跑）
npm run bench                      # 冒烟：全部场景 × budgets.defaults.repeat（默认 1）
npm run bench -- --repeat 3 --write-baseline   # 标定：写 scripts/bench/baselines.json
npm run bench:check                # 门禁：--check --repeat 3
npm run bench -- --compare .omc/tmp/bench/<上次>/result.json   # 任意一次运行加趋势对比表（仅信息展示）
npm run bench:compare              # CesiumJS 1.148.1 同机对比（需缓存，见 docs/perf/README.md）
```

结果落 `.omc/tmp/bench/<YYYYMMDD-HHMMSS>/`（`--out <dir>` 可改）：`result.json`（schemaVersion 1）与 `report.md`。夹具、缓存与失败场景的 `vite.log` / `chrome.log` / `error.txt` 都在 `.omc/` 下（gitignored）。

## CLI 与退出码

`node scripts/bench/run.mjs [--list] [--scene a,b] [--json] [--out dir] [--repeat n] [--warmup n] [--frames n] [--check] [--require-baseline] [--write-baseline] [--force] [--update-fixtures] [--keep] [--compare <prev.json>] [--help]`

- `--list`：列场景与 `requires()` 判定，退出 0。
- `--json`：stdout 只出最终 result JSON，过程日志走 stderr。
- `--compare <prev.json>`：读上次运行落盘的 `result.json`，在 `report.md` 追加 `## 与上次对比（--compare）` 段（逐场景 `gpu.medianMs` / `gpu.p95Ms` / `cpu.medianMs` / `cpu.p95Ms` / `frame.medianMs` / `load.ms` 的 prev / current / Δ / Δ%，同时写进 `result.compare`）。**仅信息展示**，不参与预算判定与退出码；文件不存在 / JSON 非法 / 不是 bench result 只记日志并写 `compare.error`，不中断运行。
- `--keep`：保留成功场景的临时工作目录（`<runDir>/<scene>/`，含 vite/chrome 日志）；缺省成功且清理干净即删，失败目录始终保留。
- 退出码：`0` 全部通过（可有 warnings）｜`1` 场景硬失败或预算/回归失败（含 `--check` 下被 `requires()` 跳过的场景）｜`2` 用法或内部异常｜`3` 环境不可用（找不到浏览器 / 无 WebGPU adapter，不伪装 skip）。

## 场景（`scripts/bench/scenes/index.mjs`）

| 场景 | 内容 | 页面（`scripts/bench/pages/`） |
|---|---|---|
| `city-tiles` | 3D Tiles b3dm 城市（scale 2，160 瓦片 / 5120 栋），固定斜俯视 | `city-tiles.html` |
| `gltf-model` | 80×CesiumMilkTruck + 40×groundvehicle（120 实例） | `gltf-model.html` |
| `points-1m` | 3D Tiles pnts 点云 4×262144 = 1,048,576 点；GPU-bound 场景：所有引擎页采样窗按 300 次**真渲染帧**计（GPU 背压门控下 rAF 帧 ≠ 渲染帧），`gpuStride=1` 逐渲染帧采样 GPU 时间戳（见 `docs/perf/README.md` 4.1 / 4.2） | `points-1m.html` |
| `splats-1m` | 1,000,000 高斯 PLY；`variants`: `full` / `fullOrbit` / `lod` / `budget200k` / `lodOrbit` / `budget200kOrbit`（展开为 `splats-1m:<variant>`；`*Orbit` = 相机绕视点 heading 每帧 +0.5°。LOD 不可用时只测 `full` / `fullOrbit`，看 `lod.supported`） | `splats-1m.html` |
| `terrain-imagery` | 程序化 DEM + 本地单图影像（fidelity 降级说明见报告） | `terrain-imagery.html` |

**orbit 变体是衡量 LOD 收益的正确口径**：`SplatPass` 对静止相机会命中 static-camera 捷径（跳过逐帧投影/排序），
静止的 `lod` 与 `full` 耗时几乎相同；`lodOrbit` / `budget200kOrbit` 与 `fullOrbit` 使用同一轨道相机（每帧都变位姿），
三者才可直接横比（`lodOrbit` → 仅剔除 vs `budget200kOrbit` → 200k 预算，对照 `fullOrbit` 全量 1M）。
页面在 `setMode` 时先把相机复位到基准位姿与轨道相位，`sample` 等可见数稳定后再采样。

场景模块默认导出 `{ name, budgetKey?, requires(), run(ctx) }`；`ctx = { log, runDir, repeat, warmup, frames, args, repoRoot, scene, repeatIndex, withBenchSession(opts, fn) }`，`run` 返回 `{ ok, error?, details? }`。
`details` 接受 `gpuMs/cpuMs/frameMs` 数组、`timingSource`、`gpuFallbackReason`、`load:{ms,readyCriterion}`、`workload`、`probes`、`state`、`memory`、`cleanup`、`variants`、`lod`、`fixture`。

## 结果口径与护栏

- **主指标 = `gpu.medianMs` / `cpu.medianMs`**；`frame` 是 rAF 间隔参考（已加 `--disable-frame-rate-limit --disable-gpu-vsync`，无头下仍可能被合成器节拍卡住）。
- **GPU 样本可信度护栏**：有效样本中 `gpuMs <= 0` 占比 >50%，或中位 `gpuMs > max(frame 中位 × 1.5 + 0.5 ms, 50 ms)`（绝对值下限 50 ms：去帧率限制后 GPU-bound 帧的 GPU 耗时本就可大于 rAF 间隔，不按帧时倍数误伤）→ 丢弃 GPU 样本、`timingSource = raf-fallback`、`gpuFallbackReason = implausible-gpu-samples`（硬失败）。
- **硬失败（任何机器、任何模式）**：场景 error、`pageErrors` / `cdpErrors` 非空、探针 `nonBgRatio` / `variance` 低于阈值或缺失、cleanup 不净、有效样本 < `minValidSamples`、GPU 计时回退。
- **GPU 时间戳 stride 采样**：`ViewerOptions.gpuTimingStride`（正整数，缺省 `1` = 逐渲染帧采样）；`points-1m` 第四波起也用 `stride=1`（门控 + 保持帧下回读到达率 100%，不再需要抽帧），`?gpuStride=` / `diag.mjs --gpu-stride` 保留做 A/B。有效样本 `N` 是采样窗内成功回读的**抽帧真值**个数（不插值、不按窗内帧数外推，理论上限 ≈ 窗内渲染帧数 / stride）。所有引擎基准页的采样窗按**真渲染帧**计（页面等 `FRAMES` 次 `Scene.render` 再收窗，兜底 200000 rAF / 60 s；预热再等 `max(60, WARMUP/4)` 次真渲染）——门控跳过的 rAF 不渲染，rAF 帧数不再代表渲染帧数；`state.samplingWindow` 记 `targetRenderedFrames / renderedFrames / rafFrames / capped / warmupCapped`（`capped` / `warmupCapped` 为 true → `check.warnings` 的 `sampling-window-capped` / `sampling-warmup-capped`）；详见 `docs/perf/README.md` 4.1。
- **GPU 背压感知帧门控**（`ViewerOptions.gpuBackpressureGating`，缺省开启）：GPU 在途帧达 2 帧时该 rAF 跳过 `Scene.render`，改把上一帧保持帧拷回交换链（不跑 pass）；垂直同步下 GPU 跟得上刷新率的页面永不布防（命令流逐字节不变）。CPU / 帧间隔指标因此不含「等交换链」的时间，被门控的 rAF 不计入 `cpuMs`；基准页把 `state.gpuBackpressureGating` / `state.gpuGatedFrames` / `state.gpuHeldFrames` 写进结果（报告须给出）。`?gating=0` 关闭；`diag.mjs --gating 0|1` 做 A/B；详见 `docs/perf/README.md` 4.2。
- 环境指纹 `env.gpuFingerprint = <vendor>-<architecture>-chrome<major>-<W>x<H>`（viewport 经 CDP `Emulation.setDeviceMetricsOverride` 强制 1280×720，`env.viewportOverride` 记成功/false）；探测失败用 `unknown-…` 占位，永不为 null。

## 预算与判定（`scripts/bench/budgets.json`）

- `defaults`：`warmupFrames` / `sampleFrames` / `repeat` / `minValidSamples` / `maxBaselineSpreadPct` / `probes`。
- `minValidSamples` 写法：数值（如 `60`）= `gpu` / `cpu` / `frame` 三指标统一门槛；对象 `{ gpu?, cpu?, frame? }` = 按指标覆写，未写的指标沿用统一值。合并顺序：硬缺省 60 → `defaults.minValidSamples` → 场景段 `minValidSamples`（非法/缺失忽略回落）。当前 `points-1m` 用 `{ "gpu": 100 }`（第四波硬指标 N ≥ 100；该场景采样窗 = 300 次真渲染帧、`gpuStride=1` → N = 300，门槛留 3× 余量）。
- `scenes.<key>`：`warmupFrames`、`limits.max`（绝对上限，**仅参考机**：指纹前缀/浏览器主版本匹配 `referenceMachine` 才判，否则记 `limits-skipped-nonreference` 警告）、`regression`（`pct` + `minAbsMs`，判据 `delta > base × pct% 且 delta > minAbsMs`）、`probes`。可判指标：`gpu.medianMs` / `gpu.p95Ms` / `cpu.medianMs` / `cpu.p95Ms` / `frame.p95Ms` / `load.ms`（`BUDGET_METRICS`；基线条目写 `cpu.p95Ms` / `frame.p95Ms` 及各自 `spreadPct`，第四波硬指标即通过 `limits` 进门禁）。
- `--check` 追加：机器指纹匹配基线（`scripts/bench/baselines.json`）时判相对回归与参考机上限；不匹配只 warning `baseline-missing`（`--require-baseline` 升级为失败）；按指标噪声护栏——基线 `spreadPct[metric]` > `maxBaselineSpreadPct` 时只把该指标的回归失败降为 warning（旧基线单 `p95SpreadPct` 字段兼容读取）。
- 真实场景注册表必须全部登记在 `budgets.json`，缺段启动即报错。

## 基线标定

```bash
node scripts/bench/run.mjs --repeat 3 --write-baseline [--force]
```

按当前指纹合并写入 `scripts/bench/baselines.json`（每个场景存指标中位值 + `spreadPct` 每指标离散度 + 兼容字段 `p95SpreadPct`）；`--force` 允许 repeat < 3 并整体替换当前指纹段。`limits.max` 由主会话按实测重标（现为 `实测中位 ×（gpu 3 / cpu 5 / load 2.5）` 取整）。
`splats-1m:lodOrbit` / `splats-1m:budget200kOrbit` 的 `limits` 已按真机实测标定（`runId 20261219-080043`）；新变体首次标定前在 `--check` 下只告警（`baseline-scene-missing`），不会拿错键比较。

历史趋势：给任意一次运行加 `--compare <上次 result.json>` 即可在报告末尾看逐场景关键指标 Δ / Δ%（仅信息展示，不影响预算/退出码）。

## CI（`.github/workflows/bench.yml`）

`workflow_dispatch`（`scenes` / `check` / `repeat` / `compare`）+ 周一 04:00 UTC 定时；`runs-on: [self-hosted, gpu]`；步骤：`npm ci` → `--list` → `run.mjs --repeat 3 --out .omc/tmp/bench/run-<run_id> --check` →（可选）`compare-cesium.mjs --repeat 3 --offline` → 上传本次 run 目录与 `.omc/tmp/bench-cesium-runs/`（不传 cesium 缓存/历史 run）。不挂 PR/push。自托管 runner 的标签、Chrome / `E2E_BROWSER`、离线缓存与标定步骤见 [docs/perf/runner-setup.md](../../docs/perf/runner-setup.md)。

## 加场景

1. 新建 `scripts/bench/scenes/<name>.mjs`（默认导出 `{ name, budgetKey?, requires, run }`）并登记到 `scripts/bench/scenes/index.mjs`；
2. 在 `scripts/bench/budgets.json` 的 `scenes` 加同名段（probes / regression / limits）；
3. 页面放 `scripts/bench/pages/<name>.html`，通过 `withBenchSession` 起会话（见 `scripts/bench/lib/session.mjs`）；
4. `npm run bench:list` 确认 `[ready]`，真机标定后 `--write-baseline`。

## 归因工具 diag.mjs（逐帧分段计时 + 可选 CPU Profile）

大白话：`run.mjs` 只回答「一帧几毫秒、超没超预算」；`diag.mjs` 回答「这几毫秒花在哪一段代码、尖峰帧是哪一段突然变慢」。
它**不改引擎、不改基准页面**：页面 ready 后经 CDP `Runtime.evaluate` 注入一段自包含脚本，把 `Scene.render()` 调用链上的方法
（globe / terrainLayer / 影像层 update 与 `_flushUploads`、`_syncTilePrimitives` / `_syncTerrainPrimitives`、阴影、各 pass 的 `updateCamera` / `execute`、
effects、TAA / 后处理入口、GPU 时间戳 `beginFrame` / `endFrame` / `readback`、`Context.getCurrentTextureView` / `submit` / `writeBuffer`、
Viewer 循环里的 `preRender` / `clock.tick` / `_applyInertia` / `autoQuality.*`）逐个包一层 `performance.now()` 差值、按帧累加，
同时记 rAF 间隔与 longtask；`--profile` 时再用 CDP `Profiler`（100 µs 采样）采 `.cpuprofile` 并聚合 self / inclusive / GC 占比。

```bash
node scripts/bench/diag.mjs                                           # 两个场景，600 帧，120 帧预热
node scripts/bench/diag.mjs --scene points-1m --profile --frames 400  # 带 CPU Profile
node scripts/bench/diag.mjs --scene points-1m --gpu-stride 4           # 与第三波旧口径（stride 4）对比时间戳回读挤压；缺省已是 1
node scripts/bench/diag.mjs --scene points-1m --gating 0                # 关闭 GPU 背压门控做 A/B（缺省不传 = 页面缺省开启）
node scripts/bench/diag.mjs --repeat 2 --json > diag.json              # stdout 只出最终 JSON（日志走 stderr）
```

- 输出：`.omc/tmp/perf-diag/<runId>/<scene>[-r<k>]/{frames.json（逐帧表）, segments.json（分段统计 + 未命中清单）, profile.cpuprofile（--profile）, summary.md}`
  + 总 `summary.md` + `diag.json`（与 `--json` 同构）。
- 口径：帧边界 = Viewer 循环首步 `clock.tick`（无 clock 时退回 `viewer.preRender`；两者都链式包住、不改页面）；`preRender` 段 = 页面
  `viewer.preRender` 回调耗时（points-1m 的 `tileset.update` 落在里面）；`render` 段 = `Scene.render()`
  同步耗时（与 bench `cpuMs` 同口径）；尖峰帧 = `render ≥ p95`（nearest-rank），`summary.md` 给 spike vs normal 各段中位对比（Δ / Δ% / 倍数），
  `rafInterval` 同样切一遍。
- 实例捕获：页面里 `viewer / scene / tileset` 是 `<script type="module">` 的模块作用域变量、**不在 `window` 上**；注入脚本用与页面相同的模块
  URL 加载引擎（`import()`，失败则回退 `<script type="module">`；同一模块实例），临时包 `Viewer.prototype._applyInertia` /
  `Scene.prototype.updateDynamicEntities` /
  `Tileset3D.prototype.update` 捕获实例后立即还原原型，再在实例上挂计时。拿不到的对象（TAA / SSAO / postProcess 惰性创建、未挂地形 /
  影像）进「未命中」清单并给出路径，不猜路径。
- 退出码：0 成功｜1 场景失败 / 注入或捕获失败 / 页面或 CDP 报错 / 清理不净｜2 用法。独立入口，不影响 `npm run bench` / `--check`。

局限：方法包裹每段约 0.3 µs 开销（30+ 段 ≈ 10 µs/帧，远小于毫秒级指标，但别拿它和 bench 的绝对值逐位比）；分段嵌套（parent 段 inclusive
含子段，各段之和可 > render）；Profiler 100 µs 采样对 < 100 µs 的段只能看量级；`(program)` / `(idle)` 等 V8 伪帧单列、不进函数榜；
rAF 间隔来自注入脚本的独立 rAF tick，与帧序最多差一帧；聚合逻辑在 `scripts/bench/lib/diag.mjs`（纯函数，单测 `tests/bench/diag.spec.ts`）。

## 局限

- 无头 Chrome 的 rAF 节拍与调度抖动仍存在：门禁用 `--repeat 3` 取中位、按指标离散度护栏、相对回归为主。
- 只在本机同指纹下可横比；不同 GPU / 驱动 / 浏览器 / 视口的数字不可直接比较。
- `terrain-imagery` 用本地单图影像（非多级瓦片流送），属 fidelity 降级。
- 跨引擎对比（WebGPU vs WebGL2）见 `scripts/bench/compare-cesium.mjs` 与 `docs/perf/README.md` 的口径差异清单。
- **GPU 背压门控下的读数**：门控跳过的 rAF 不调 `Scene.render`，所以 `cpuMs` 只含真渲染帧、被门控的 rAF 只付一次保持帧拷贝；
  `frameMs` 仍是每个 rAF 的间隔（与出帧无关）。结果 `state.gpuGatedFrames / gpuHeldFrames / samplingWindow`
  （渲染帧数、窗口内 rAF 帧数）必须随数字一起读——GPU-bound 场景的有效渲染帧率 ≠ 1000 / frame.median（报告 `fps` 行在门控生效时会改标为「rAF 节拍 fps」并附采样窗真渲染帧数）。
  `diag.mjs` 同样按 rAF 记帧：被门控的 rAF 记为 render=0，会拉低 render 的 p50/p95，summary 头会打印门控留痕，
  看真渲染帧耗时请用分段表与 bench 的 cpuMs。
