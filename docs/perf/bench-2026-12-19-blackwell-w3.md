# 第三波复测：稳态快路径 + 3DGS 环绕变体（NVIDIA Blackwell / Chrome 158）

日期 2026-12-19 ｜ 机器指纹 `nvidia-blackwell-chrome158-1280x720` ｜ 基线 `bfc768b` → 第三波工作树
｜ 最终门禁轮次 `runId 20261219-130955`（`npm run bench:check`，10 场景 PASS、0 告警）

本篇是 [主报告](./bench-2026-12-19-blackwell.md) 的第三波增补：同一台机器、同一套夹具与口径，
只记录第三波改动前后的差异。指标定义、局限与读法以主报告 §5 与 [方法学](./README.md) 为准，
本文不重复。**所有数字都是中位值（`--repeat 3`）**，`p95` 为采样帧的 95 分位。

## 1. 改了什么（与基准相关的部分）

| 改动 | 文件 | 机制 |
|---|---|---|
| `TerrainLayer` 稳态快路径 | `src/terrain/TerrainLayer.ts` | 相机 / 视口 / SSE / 失败退避窗不变且无在途请求、无代际变化时跳过 `_selectTiles` / 缝合 / 渲染集重建；新增只读 `meshGeneration` 代际 |
| `Globe` 地形图元同步快路径 | `src/scene/Globe.ts` | 以 `terrainLayer.meshGeneration` + 渲染集指纹判断「输入可能没变」，跳过逐瓦片比对与图元重建 |
| `ImageryLayer` 瓦片选择快路径 | `src/imagery/ImageryLayer.ts` | 稳态跳过 `_selectTiles` 重算（上传队列仍逐帧推进），脏时首帧强制慢路径 |
| `Tileset3D` 稳态 `update()` 快路径 | `src/tileset/Tileset3D.ts` | 相机 + 视口 + 状态指纹、脏代数、墓碑待销毁与待压平队列守卫 |
| `PointCloudPass` 复用 | `src/scene/passes/PointCloudPass.ts` | 参数写视图 / 可见数组 / 视锥平面 scratch 复用，管线按格式缓存（绑定组本就只建一次） |
| 3DGS 环绕变体 | `scripts/bench/scenes/splats1m.mjs` | `splats-1m:lodOrbit`、`splats-1m:budget200kOrbit`：与 `fullOrbit` 同一环绕相机，分别开分块 LOD 与 20 万预算 |

## 2. 引擎基准：第三波前（HEAD 基线）vs 第三波后（重标定基线）

下表「第三波后」取 `scripts/bench/baselines.json` 的 `--repeat 3` 中位值。基线由两轮合并：`runId 20261219-075350`
（city-tiles / points-1m / terrain-imagery）与 `runId 20261219-080043`（gltf-model + 6 个 splats 变体，重写该 7 行以压低离散度）；
最终门禁轮（`runId 20261219-130955`，晚于全部修复）的同项数字在正文给出，同机同口径、只差轮间抖动
（该轮 points-1m GPU 中位 0.999 / p95 1.002 ms、N=81，terrain-imagery CPU 中位 1.20 ms）。

| 场景 | GPU 中位 (ms) | GPU p95 (ms) | CPU 中位 (ms) | 帧 p95 (ms) | 加载 (ms) |
|---|---|---|---|---|---|
| city-tiles | 0.059 → 0.059 | 0.070 → 0.071 | 0.10 → 0.10 | 0.6 → 0.5 | 1003 → 1054 |
| gltf-model | 0.064 → 0.066 | 0.089 → 0.089 | 0.20 → 0.20 | 4.6 → 1.2 | 3898 → 3793 |
| points-1m | 1.010 → 1.168 | 3.102 → 3.025 | 0.10 → 0.10 | 1.7 → 2.3 | 954 → 1040 |
| splats-1m:full | 0.244 → 0.245 | 0.573 → 0.575 | 0.10 → 0.10 | 0.6 → 0.5 | 1202 → 1517 |
| splats-1m:fullOrbit | 0.553 → 0.547 | 1.747 → 1.876 | 0.10 → 0.10 | 0.7 → 0.5 | 427 → 530 |
| splats-1m:lod | 0.242 → 0.242 | 0.567 → 0.708 | 0.10 → 0.10 | 0.3 → 0.3 | 618 → 681 |
| splats-1m:budget200k | 0.084 → 0.084 | 0.095 → 0.095 | 0.10 → 0.10 | 0.3 → 0.3 | 552 → 617 |
| **terrain-imagery** | 0.278 → 0.278 | 0.300 → 0.440 | **2.50 → 1.50** | 4.1 → 4.2 | 3719 → 3995 |

新变体（无旧基线）：`splats-1m:lodOrbit` GPU 中位 0.521 / p95 2.401 ms，`splats-1m:budget200kOrbit`
GPU 中位 0.162 / p95 0.189 ms（预算版环绕比全量环绕 GPU 中位低 3.4×，代价是可见高斯数封顶 20 万）。

读法与结论：

- **terrain-imagery CPU 中位 2.50 → 1.50 ms（−40%）**，六轮复测落在 1.2–1.9 ms 区间（1.60 / 1.30 / 1.90 / 1.40 / 1.50 / 1.20）。设计目标
  `cpu.median ≤ 1.2 ms`（≥2×）**未达到**：剩下的 ~1.5 ms 不在选层 / 渲染集重建里，主要是影像瓦片
  上传、地形网格解码落栈后的 Primitive 构造与缝合，这些不在本波快路径覆盖面内。
- **points-1m 的 p95 尖峰没有实质改善**：帧 p95 在 1.1–2.3 ms 间抖动（旧基线 1.7；写基线轮 2.3、最终门禁轮 1.10），
  CPU p95 0.9–1.2 ms（最终门禁轮 0.90）。设计目标 `cpu.p95 ≤ 0.6 / frame.p95 ≤ 1.2` **未达到**。
  Tileset3D 快路径在 4 瓦片的工作集上省不到可测的量（稳态重算本来就只占 <0.1 ms）；设计稿归因的
  GPU 时间戳回读竞争 / 分配抖动需要 `?diag=1` 逐帧归因工具（T6）才能定量，本波未落地。
- **GPU 时间戳样本数 N = 67–81（`points-1m` 按指标门槛 `minValidSamples.gpu=50`，设计目标 ≥100）**：设计稿的
  GPU stride 采样（T5）未落地，仅落地了按指标下限；最终门禁轮 N=81。points-1m 的 GPU 中位 6 轮 0.999–1.168
  （峰峰 +16.9%，最终门禁轮 0.999），相对上一波基线 1.010 为 −1%~+16%。
- 其余场景在噪声范围内（CPU 计时量化步长 0.1 ms，0.1↔0.2 的跳变不代表回归）。

## 3. 门禁标定（`scripts/bench/budgets.json`）

- `limits.max` = ceil(基线中位 ×（gpu 3 / cpu 5 / load 2.5），0.01)：10 个场景均有独立 budgets 条目并按公式重写
  （本波补上 `splats-1m:lod` / `splats-1m:budget200k` 自己的 limits，不再回退到 `splats-1m`（full））。
- 基线来自两轮合并（见 §2）；`--force` 的整体替换语义是「替换当前指纹段」，第二轮用 `--scene gltf-model,splats-1m`
  合并写入。
- 所有场景 `cpu.medianMs` 回归护栏 `minAbsMs` 0.05 → 0.15：页面计时量化步长 0.1 ms，单步抖动（0.1↔0.2）放行，
  两个步长（0.1→0.3 / 0.2→0.4）即判回归。
- `terrain-imagery` 的 `cpu.medianMs` 护栏 `pct 40 / minAbsMs 0.5`：跨轮 1.2–1.9 ms，回退到优化前的
  2.5 ms 仍会被判回归。
- 两个环绕变体的 `load.ms` 回归护栏保持 35% / 150 ms：对最终基线，6 轮实测最大 +7.4%（budget200kOrbit）/ +18.9%
  （lodOrbit），无需放宽。
- spread 护栏叠加（既有机制，披露）：本轮基线 repeat 离散度 > 25% 的指标——`splats-1m:full gpu.p95Ms`（131.9%）、
  `splats-1m:lod gpu.p95Ms`（56.4%）、`terrain-imagery gpu.p95Ms`（38.0%）、`splats-1m:fullOrbit gpu.p95Ms`（29.3%）、
  `splats-1m:budget200kOrbit load.ms`（31.5%）——它们的相对回归失败降级为 warning，实际只由 2.5–3× 的绝对上限兜底。

## 4. 局限

- 单机单轮：所有数字来自同一台 i7-14700KF + NVIDIA Blackwell + Chrome 158，轮间抖动见上文；
  其它机器只做相对回归判定（`referenceMachine` 不匹配时 `limits.max` 跳过）。
- 快路径的「不改画面」由单测（`tests/terrain/terrainLayerFastPath.spec.ts`、`tests/scene/globeFastPath.spec.ts`、
  `tests/imagery/imageryLayerFastPath.spec.ts`、`tests/tileset/tileset3dFastPath.spec.ts`）与逐像素对比共同守门，
  基准本身不验证像素：基线树 `bfc768b` vs 改后 14 页（全局冻结时钟口径）——13 页直接逐像素一致
  （`pix-compare-w3baseH-w3mainH.json`），63_elevation 首轮抓到主树首帧过渡、复抓后逐像素一致
  （`pix-compare-w3baseH-w3mainH2.json`）；上一轮渲染冻结口径也给出 11 页直接一致 + 3 页冻结复跑一致
  （`pix-compare-w3base-w3main.json` / `pix-compare-w3baseG-w3mainG.json`）。
- 未达到的两项目标（terrain CPU ≤ 1.2 ms、points p95）与 N ≥ 100 的样本余量留到下一波：需要
  逐帧归因工具、GPU stride 采样与影像上传 / 图元构造路径的改造，不是阈值能解决的。
