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
| `points-1m` | 3D Tiles pnts 点云 4×262144 = 1,048,576 点 | `points-1m.html` |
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
- 环境指纹 `env.gpuFingerprint = <vendor>-<architecture>-chrome<major>-<W>x<H>`（viewport 经 CDP `Emulation.setDeviceMetricsOverride` 强制 1280×720，`env.viewportOverride` 记成功/false）；探测失败用 `unknown-…` 占位，永不为 null。

## 预算与判定（`scripts/bench/budgets.json`）

- `defaults`：`warmupFrames` / `sampleFrames` / `repeat` / `minValidSamples` / `maxBaselineSpreadPct` / `probes`。
- `minValidSamples` 写法：数值（如 `60`）= `gpu` / `cpu` / `frame` 三指标统一门槛；对象 `{ gpu?, cpu?, frame? }` = 按指标覆写，未写的指标沿用统一值。合并顺序：硬缺省 60 → `defaults.minValidSamples` → 场景段 `minValidSamples`（非法/缺失忽略回落）。当前 `points-1m` 用 `{ "gpu": 50 }`（引擎帧计时 stride 落地前的保守暂定值，待真机重标）。
- `scenes.<key>`：`warmupFrames`、`limits.max`（绝对上限，**仅参考机**：指纹前缀/浏览器主版本匹配 `referenceMachine` 才判，否则记 `limits-skipped-nonreference` 警告）、`regression`（`pct` + `minAbsMs`，判据 `delta > base × pct% 且 delta > minAbsMs`）、`probes`。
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

## 局限

- 无头 Chrome 的 rAF 节拍与调度抖动仍存在：门禁用 `--repeat 3` 取中位、按指标离散度护栏、相对回归为主。
- 只在本机同指纹下可横比；不同 GPU / 驱动 / 浏览器 / 视口的数字不可直接比较。
- `terrain-imagery` 用本地单图影像（非多级瓦片流送），属 fidelity 降级。
- 跨引擎对比（WebGPU vs WebGL2）见 `scripts/bench/compare-cesium.mjs` 与 `docs/perf/README.md` 的口径差异清单。
