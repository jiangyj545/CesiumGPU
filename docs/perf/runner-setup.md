# 自托管 GPU Runner 配置清单（bench / e2e）

大白话：仓库里有两个必须真显卡（GPU）才能跑的 CI 任务（性能基准 `bench` 与端到端测试 `e2e`），
GitHub 托管的免费机器没有显卡，所以它们只跑在你自己登记的一台「自托管 runner」（self-hosted runner：
装在你自己机器上、由 GitHub Actions 派活的守护进程）上。本文按仓库现有两个 workflow 的**实际配置**
列出这台机器要满足什么、怎么自检、标定了什么会失效。

> 事实来源：`.github/workflows/bench.yml`、`.github/workflows/e2e.yml`、`scripts/e2e/harness.mjs`
>（`findBrowser` / Chrome 启动参数）、`scripts/bench/lib/session.mjs`（`benchChromeArgs`）、
> `scripts/bench/budgets.json`（`referenceMachine`）与 `scripts/bench/README.md`。
> 本文不新增脚本名；所有命令均为 package.json 已有 script 或仓库已有入口。

## 1. Runner 注册与标签

- 两个 workflow 都用 `runs-on: [self-hosted, gpu]`，所以 runner 必须同时带 `self-hosted` 与 `gpu` 两个标签
  （注册 runner 时在 labels 里加 `gpu`）。
- 两个 workflow 都**不挂 PR / push 必过门禁**：只由 `workflow_dispatch`（手动触发）与每周定时触发
  （`e2e` 周一 03:00 UTC、`bench` 周一 04:00 UTC）。
- 一台机器同时只应跑一个 GPU 任务：两个 workflow 都会启动 WebGPU 无头 Chrome 做帧时/像素采样，
  并发会互相污染时间（bench 的 `budget` / 回归判定对抖动敏感）。保持 `concurrency` 语义上的串行即可
  （不要在同一 runner 上并行触发两个 workflow）。

## 2. 系统与工具链

- **Node 22**：两个 workflow 都用 `actions/setup-node@v4` 指定 `node-version: 22`，并启用 `cache: npm`；
  runner 本机需预装 Node 22（或允许 setup-node 下载），且 `npm ci` 能顺利执行（仓库已提交 lockfile）。
- **bash**：`bench.yml` 的 `Run benchmark gate` 步骤显式 `shell: bash`（拼 `args` 数组）。
  Windows runner 需要 Git for Windows 自带的 bash（`shell: bash` 默认走 Git bash）；Linux/macOS 天然有。
- **GPU 与驱动**：需要真 WebGPU adapter（`navigator.gpu.requestAdapter()` 成功、`timestamp-query` 可用，
  否则 bench 的 GPU 计时会回退到 rAF 并在报告里标 `raf-fallback`）。参考机标定环境是
  NVIDIA Blackwell + Chrome 158 + 1280×720；其它 GPU 能跑，但见第 6 节的「参考机」限制。
- **`e2e` 额外前置**：`e2e.yml` 在 `npm ci` 后先跑 `npm run build:lib`（lib-consumer 场景需要 `dist-lib`），
  再 `node scripts/e2e/run.mjs`。`bench.yml` 不需要 build。

## 3. 浏览器（Chrome）与 `E2E_BROWSER`

- 浏览器查找由 `scripts/e2e/harness.mjs` 的 `findBrowser()` 统一负责，bench 会话
  （`scripts/bench/lib/session.mjs`）复用同一个函数。查找顺序（以 Linux 为例）：
  1. 环境变量 `E2E_BROWSER`（**最先**，路径或命令名均可）；
  2. `google-chrome`、`google-chrome-stable`、`chromium`、`chromium-browser`（由 `which` 解析）。
  Windows 依次查 `E2E_BROWSER` 与 `C:\Program Files\Google\Chrome\Application\chrome.exe` 等默认路径
  （含 Edge 回退）；macOS 查 `E2E_BROWSER` 与 `/Applications/Google Chrome.app/...`。
- **建议**：在 runner 的服务环境里显式设置 `E2E_BROWSER=/path/to/chrome`，避免系统里装了多个浏览器时选错版本。
- **版本**：`scripts/bench/budgets.json` 的 `referenceMachine` 当前是
  `{ gpuFingerprintPrefix: "nvidia-", browserMajor: 158 }`。只有机器指纹（`vendor-architecture-chrome<major>-1280x720`）
  匹配参考机时，`limits.max` 绝对上限才参与判定；否则只记 `limits-skipped-nonreference` 警告，
  相对回归仍按 `baselines.json` 里本机指纹的基线判定。换 Chrome 大版本后需按第 6 节重新标定基线/上限。
- Chrome 启动参数由脚本自己加（`benchChromeArgs`），无需手工配置：
  `--headless=new`、`--enable-unsafe-webgpu`、`--no-sandbox`、`--disable-gpu-sandbox`、`--force-device-scale-factor=1`、
  `--window-size=1280,720`、`--disable-frame-rate-limit`、`--disable-gpu-vsync`、以及三条后台节流关闭 flag；
  viewport 还会经 CDP `Emulation.setDeviceMetricsOverride` 强制为 1280×720 / dpr 1。
- 无头 WebGPU 在新版 Chrome 上可能需要将 `chrome://flags/#enable-unsafe-webgpu` 对应 flag 放宽（脚本已带
  `--enable-unsafe-webgpu`）；若仍拿不到 adapter，先手工验证该 Chrome 能打开
  `navigator.gpu`（见第 5 节冒烟命令），不要把缺驱动误判成代码失败。

## 4. 离线依赖与缓存

- **CesiumJS 对比缓存**：`bench.yml` 的 `Run CesiumJS comparison (optional)` 步骤固定用
  `node scripts/bench/compare-cesium.mjs --repeat "${REPEAT}" --offline`。`--offline` 只读本机缓存
  （`scripts/bench/cesium-fetch.mjs` 的 `CACHE_ROOT_REL = .omc/tmp/bench-cesium`），缓存缺失/无效时输出
  `skipped: true, reason: cesium-cache-missing` 且退出码 0（不会失败，但也没有对比结果）。
  该缓存**不会**被 workflow 上传或下载（artifact 只传本次 run 与对比输出目录），所以需要对比时由 runner
  运维人员提前联网跑一次 `node scripts/bench/compare-cesium.mjs`（或 `node scripts/bench/cesium-fetch.mjs`）
  填充并保留 `.omc/tmp/bench-cesium/`；`compare` 输入勾选 `true` 且该目录在 runner 工作区外持久化时才能稳定复用。
- **夹具**：`splats-1m` 等夹具由场景脚本在 `.omc/tmp/bench/` 下确定性生成（缓存可复用；`--update-fixtures` 强制重生成），
  无需入 git。
- **node_modules**：setup-node 的 `cache: npm` 只缓存 npm 全局下载缓存；真正的安装由 `npm ci` 完成。
- **工作目录清理**：`bench` 的成功场景临时目录默认删除，失败场景保留在 run 目录（被 artifact 一并上传）；
  不传 `.omc/tmp/bench-cesium/` 缓存与历史 run，避免 artifact 膨胀。

## 5. 首次接入自检（按顺序跑）

```bash
node -v                                  # 期望 v22.x（workflow 固定 Node 22）
npm ci
npm run bench:list                       # 列场景 + requires()；期望全部 [ready]，budgetKey 与场景名对得上
node scripts/bench/run.mjs --scene city-tiles --repeat 1   # 冒烟（单场景 1 次，不判预算）
```

冒烟结果看日志/报告里的 `env.gpuFingerprint` 与 `env.browser`：

- `gpuFingerprint` 为 `null` / `unknown-…` 或 `timingSource = raf-fallback`：说明拿不到 WebGPU adapter，
  先查 GPU 驱动、Chrome 版本与是否设了 `E2E_BROWSER` 指向了带 WebGPU 的 Chrome。
- 参考机应看到 `nvidia-…-chrome158-1280x720`；若浏览器主版本不是 158，`limits.max` 会被跳过
  （`limits-skipped-nonreference` 警告），属于预期而非故障。
- `npm run bench:list` 若出现 `[skip ]`，按 `reason` 检查页面/夹具/浏览器环境。

可选的 e2e 自检：

```bash
npm run e2e:list                         # 列 e2e 场景（不跑）
npm run build:lib && npm run e2e         # 与 e2e.yml 的步骤一致
```

## 6. 标定、门禁与趋势对比

- **门禁**：`npm run bench:check`（即 `node scripts/bench/run.mjs --check --repeat 3`）。首次在 runner 上跑
  且本机指纹还没有基线时，只会得到 `baseline-missing` 警告（`--require-baseline` 才会升级为失败）。
- **标定基线**（在当前指纹下写 `scripts/bench/baselines.json`；按场景/变体的 `budgetKey` 写入）：

  ```bash
  node scripts/bench/run.mjs --repeat 3 --write-baseline
  ```

  要求 `--repeat >= 3`（否则需 `--force`）。新变体（如 `splats-1m:lodOrbit`、`splats-1m:budget200kOrbit`）
  首次真机标定后才会出现在本机指纹的基线里；在标定前 `--check` 只会告警、不会拿错键比。
- **阈值覆写**：`scripts/bench/budgets.json` 的 `defaults.minValidSamples` / 场景段 `minValidSamples`
  既可以是数字（三指标共用旧行为），也可以是 `{ "gpu": 100 }` 这类按指标对象（缺省指标回落到上一层的统一值，
  合并顺序：硬缺省 60 → `defaults` → 场景段）。第四波（W4）起 `points-1m.minValidSamples.gpu = 100`：引擎侧
  `gpuTimingStride` 与 GPU 背压门控已落地，所有引擎基准页 `gpuStride=1` 且采样窗按 `FRAMES` 次**真渲染帧**计（门控下 rAF 帧 ≠
  渲染帧；页面 `state.samplingWindow` 记 `renderedFrames / rafFrames / capped / warmupCapped`；`capped` / `warmupCapped` 进 `check.warnings`），points-1m 的 N = 300。`splats-1m:lodOrbit` / `splats-1m:budget200kOrbit`
  的 `limits` 已按真机实测标定（`runId 20261219-080043`）。
- **与上次对比（信息展示）**：在 `run.mjs` 任意一次运行加 `--compare <上次 result.json>`，
  报告的 `## 与上次对比（--compare）` 段会输出逐场景关键指标（`gpu.medianMs` / `gpu.p95Ms` / `cpu.medianMs` /
  `cpu.p95Ms` / `frame.medianMs` / `load.ms`）的 prev / current / Δ / Δ%；只写进 `result.compare` 与 `report.md`，
  **不参与预算判定与退出码**；上次文件缺失/不是 bench result 只记警告并在段内说明，不中断运行。
  例：`node scripts/bench/run.mjs --check --repeat 3 --compare .omc/tmp/bench/<上次>/result.json`。
  `bench.yml` 当前未自动传 `--compare`（artifact 里保留历次 `run-<run_id>/result.json`，可在手动触发时自行对比）。
- **归因诊断**：某场景超预算时跑 `node scripts/bench/diag.mjs --scene <场景> --profile`（不改引擎的逐帧分段计时 + CDP CPU Profile，
  输出 `.omc/tmp/perf-diag/<runId>/`；说明见 `scripts/bench/README.md`「归因工具 diag.mjs」）。

## 7. 两个 workflow 的固定事实（不要按记忆改脚本）

| 项 | `bench.yml` | `e2e.yml` |
| --- | --- | --- |
| 触发 | `workflow_dispatch`（输入 `scenes` / `check` / `repeat` / `compare`）+ 周一 04:00 UTC | `workflow_dispatch` + 周一 03:00 UTC |
| `runs-on` | `[self-hosted, gpu]` | `[self-hosted, gpu]` |
| `timeout-minutes` | 60 | 45 |
| Node | setup-node v4，Node 22，`cache: npm` | 同左 |
| 步骤 | `npm ci` → `node scripts/bench/run.mjs --list` → `run.mjs --repeat <repeat> --out .omc/tmp/bench/run-<run_id>`（`check=false` 时不加 `--check`；`scenes` 非空时加 `--scene`）→ 可选 `compare-cesium.mjs --repeat <repeat> --offline` | `npm ci` → `npm run build:lib` → `node scripts/e2e/run.mjs` |
| 上传 artifact | `bench-results-<run_id>`：`.omc/tmp/bench/run-<run_id>/` 与 `.omc/tmp/bench-cesium-runs/`（`if: always()`，缺失只 warn） | `e2e-results-<run_id>`：`.omc/tmp/e2e/`（`if: always()`，缺失只 warn） |

## 8. 常见失败对照

| 现象 | 先查什么 |
| --- | --- |
| `run.mjs` 退出码 3 / `environment-unavailable` | 浏览器找不到（`E2E_BROWSER`、安装路径）或拿不到 WebGPU adapter（驱动/无头 GPU 支持）。 |
| 全部场景 GPU 行 `n/a`、`timingSource=raf-fallback` | 同上看 adapter；或 `gpuMs` 触发可信度护栏（`implausible-gpu-samples`，会在报告原因列写出）。 |
| 只有 `limits-skipped-nonreference` 警告、整体 pass | 正常：runner 不是参考机（GPU 前缀/浏览器主版本不符），只判相对回归。 |
| `baseline-missing:…` 警告 / `--require-baseline` 失败 | 该指纹还没有 `baselines.json` 段：按第 6 节 `--write-baseline` 标定。 |
| `compare-cesium` 输出 `skipped: true` | `--offline` 且 `.omc/tmp/bench-cesium/` 缓存缺失/无效：联网预热一次缓存。 |
| `splats-1m:lodOrbit` / `splats-1m:budget200kOrbit` 回归失败或 `load.ms` 异常 | 先确认 `details.lod.supported` 为 true、变体都 `measured: true`；两者 `limits` 已实测标定，异常时对照基线的 repeat 离散度（`spreadPct`）判断是否为流送抖动。 |
