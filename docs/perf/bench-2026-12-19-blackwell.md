# 性能基准实测报告 · 2026-12-19 · NVIDIA Blackwell / Chrome 158

> 本文只陈述**本次实测**的数字与口径；方法、术语、局限清单见[性能基准方法学](./README.md)。
> 复现：`npm run bench`（全量）、`npm run bench:check`（预算门禁）、`npm run bench:compare`（CesiumJS 同机对比）。
> 原始数据：`.omc/tmp/bench/<runId>/result.json`、`.omc/tmp/bench-cesium-runs/<runId>/compare.json`（gitignored，不入库）。
> 第三波的稳态快路径复测与 3DGS 环绕变体见增补篇：[bench-2026-12-19-blackwell-w3.md](./bench-2026-12-19-blackwell-w3.md)。

## 1. 环境

| 项 | 值 |
|---|---|
| 机器指纹 | `nvidia-blackwell-chrome158-1280x720`（参考机，`scripts/bench/budgets.json` 的 `referenceMachine`） |
| CPU / 内存 | Intel Core i7-14700KF（28 逻辑核）/ 196 GB |
| GPU | NVIDIA Blackwell 架构（适配器架构标识；支持 `timestamp-query`） |
| 浏览器 | Chrome 158.0.8127.108，无头（`--headless=new --enable-unsafe-webgpu`），1280×720 dpr 1，**解除帧率/VSync/后台节流**（5 个 flag，见 README） |
| Node / 构建 | Node v25.9.0、Vite 5.4.21、`main` = `136ca3a`（第一波 9 笔已推送）+ 本波工作树 |
| 采样 | 每场景预热 120–240 帧、采样 300 帧、重复 3 次取中位（`--repeat 3`） |

## 2. 引擎基准（`npm run bench -- --repeat 3 --write-baseline --force`）

GPU 时间 = WebGPU `timestamp-query` 夹住整帧编码（`Scene.render` 单 encoder：帧首/帧尾空 compute pass 写时间戳，提交后回读）；CPU 时间 = `Scene.render()` 同步耗时；帧间隔 = rAF 时间戳间隔（无节流）。N = 跨 3 次重复合并统计的有效 GPU 样本数（无节流下回读延迟会丢部分帧）。

| 场景 | 规模 | GPU 中位 (ms) | GPU p95 | N | CPU 中位 (ms) | 帧间隔中位 (ms) | 加载 (ms) |
|---|---|---|---|---|---|---|---|
| city-tiles | 160 块 b3dm（5120 栋），选中/绘制 39 瓦片 | **0.059** | 0.070 | 99 | 0.10 | 0.30 | 1003 |
| gltf-model | 120 个模型（80 个 .glb + 40 个 .gltf）/ 640 图元 | **0.064** | 0.089 | 119 | 0.20 | 0.30 | 3898 |
| points-1m | 1,048,576 点 / 4 个 pnts 瓦片 | **1.010** | 3.102 | 76 | 0.10 | 0.20 | 954 |
| splats-1m:full | 1,048,576 高斯，静态机位 | **0.244** | 0.573 | 118 | 0.10 | 0.20 | 1202 |
| splats-1m:fullOrbit | 同上，相机每帧转 0.5°（打破静态短路，每帧真投影+排序） | **0.553** | 1.747 | 159 | 0.10 | 0.20 | 427 |
| splats-1m:lod | 分块 LOD（视锥剔除后 649,698 高斯可见，4/8 块） | **0.242** | 0.567 | 279 | 0.10 | 0.10 | 618 |
| splats-1m:budget200k | LOD + 预算 20 万（93,798 高斯可见，1/8 块） | **0.084** | 0.095 | 301 | 0.10 | 0.20 | 552 |
| terrain-imagery | 合成山 DEM 403 瓦片 + 本地单图影像 1051 次请求 | **0.278** | 0.300 | 301 | 2.50 | 2.70 | 3719 |

读法（大白话）：这台机器上引擎本身非常快——城市 5 千栋建筑一帧 GPU 只要约 0.06 ms，一百万高斯静态 0.24 ms；把相机转起来后百万高斯每帧都要重投影+排序，涨到 0.55 ms；开了分块 LOD 加 20 万预算后只剩 0.084 ms（相对 fullOrbit 约 6.6×、相对静态 full 约 2.9×；画面只画了 9% 的高斯——**预算模式是有损的**）。`terrain-imagery` 的 CPU 2.5 ms 是地形/影像流送的主线程开销（不在 GPU），是后续优化方向。

### 2.1 3DGS 分块 LOD 对比

| 模式 | 可见高斯 | GPU 中位 | 相对 full |
|---|---|---|---|
| full（静态） | 1,048,576 | 0.244 ms | 1× |
| fullOrbit（每帧重投影+排序） | 1,048,576 | 0.553 ms | 2.3×（这才是「最贵路径」的真实成本） |
| lod（视锥剔除，无损） | 649,698 | 0.242 ms | ≈1×（静态机位下排序成本相同，差异被静态短路掩盖） |
| budget200k（预算裁剪，有损） | 93,798 | 0.084 ms | 0.34× |

## 3. 与 CesiumJS 1.148.1 同机对比（`npm run bench:compare -- --repeat 3`）

两侧同一台机器、同一无头 Chrome（同样 5 个去节流 flag）、同视口、同夹具、同机位；两侧均无影像/无地形（椭球置黑、无地表光照）、关天空盒/大气/雾/太阳月亮/FXAA/阴影/TAA、禁输入；**两侧都保留各自默认方向光照亮 3D Tiles 内容**（引擎 1.2/0.08，CesiumJS 太阳光 2.0，光强不同，见局限）。CesiumJS 来自 `npm pack cesium@1.148.1`（sha512 校验），离线缓存。

| 场景 | 指标 | CesiumGPU | CesiumJS 1.148.1 | 比值 GPU/JS |
|---|---|---|---|---|
| cmp-city-tiles（160 块 b3dm，两侧各选 80 瓦片；CesiumJS 三角 112,640） | frame.medianMs | 0.3 | 6.2 | 0.048 |
| | frame.p95Ms | 0.5 | 11.1 | 0.045 |
| | cpu.medianMs（主） | 0.1 | 5.8 | 0.017 |
| | cpu.p95Ms | 0.2 | 10.7 | 0.019 |
| | load.ms（主） | 642 | 1989 | 0.323 |
| | GPU 时间戳（仅引擎可测） | 0.063 ms（N=413） | null | 不可比 |
| cmp-points-1m（1,048,576 点 / 4 pnts 瓦片，两侧一致） | frame.medianMs | 0.3 | 0.3 | 1.0 |
| | frame.p95Ms | **2.2** | **0.7** | **3.14（引擎更差）** |
| | cpu.medianMs（主） | 0.1 | 0.2 | 0.50 |
| | cpu.p95Ms | **1.1** | **0.4** | **2.75（引擎更差）** |
| | load.ms（主） | 523 | 1885 | 0.277 |
| | GPU 时间戳（仅引擎可测） | 1.072 ms（N=130） | null | 不可比 |

**怎么读这张表（诚实版）**：
- 城市瓦片场景引擎明显更快：帧间隔与主线程耗时都低一个数量级，加载快 3 倍。这与架构差异一致（延迟渲染 + 批次合并 vs 前向逐瓦片绘制），也和两侧 LOD 都选中 80 瓦片的工作量一致。
- 百万点场景**互有胜负**：中位数持平/引擎略优（主线程 0.1 vs 0.2 ms，加载快 3.6 倍），但引擎侧 **p95 更差**（帧间隔 2.2 vs 0.7 ms、CPU 1.1 vs 0.4 ms）——说明引擎在点云路径上存在周期性尖峰（疑为每帧点云实例缓冲上传/排序），是明确的优化目标，不是「引擎全面更快」。
- 主线程中位数落在 `performance.now()` 的 0.1 ms 量化档位，单看首位小数是噪声量级；p95 更有参考价值。
- GPU 时间只有引擎能测（WebGPU `timestamp-query`），CesiumJS（WebGL2）无同款公开 API，**不可比**。

## 4. 预算门禁

- 基线：`scripts/bench/baselines.json`（按机器指纹键控，含每指标 `spreadPct`）；上限：`scripts/bench/budgets.json`（参考机 `limits.max` = ceil(实测中位 × gpu 3 / cpu 5 / load 2.5)，只在指纹前缀与 Chrome 主版本匹配 `referenceMachine` 时生效）。
- `npm run bench:check`（`--check --repeat 3`）本次结果：**8/8 pass，0 失败、0 警告**（`.omc/tmp/bench-check-final.log`，EXIT=0）。
- 判定规则：硬失败（场景错误/探针/cleanup/有效样本不足/GPU 计时不可信回退）任何机器都拦；相对回归需同时超过百分比与最小绝对差（gpu 0.02 ms / cpu 0.05 ms / load 150 ms）；噪声护栏按指标（离散度 >25% 只降级该指标）。

## 5. 局限与口径（必须一起读）

1. 单机单次实测（NVIDIA Blackwell 桌面卡 + i7-14700KF + Chrome 158 无头），**不代表其他硬件**；CI 需 self-hosted GPU runner。
2. 解除帧率限制后 `performance.now()` 精度 0.1 ms，CPU 中位数在量化档位；GPU 时间戳回读有延迟，无节流时基准场景 N 为 74–301（对比页含探针帧为 130–413；不是每帧都有样本，`N=` 标注）。
3. CesiumJS 对比：WebGPU 延迟渲染 vs WebGL2 前向渲染，帧时不可直接归因；两侧光照强度不同（引擎 1.2 vs CesiumJS 太阳 2.0）；引擎三角数未统计（n/a）；点云点尺寸映射近似（引擎固定 2 px quad，CesiumJS attenuation:false 默认尺寸）。
4. 夹具为合成数据（确定性种子）：城市为程序化白模、点云/高斯为合成分布、地形为合成 DEM + 单图影像（保真度低于真实瓦片流送）。
5. `splats-1m:budget200k` 为有损模式；`lod` 在静态机位下与 full 的差异被静态短路掩盖，比较 LOD 收益请看 `fullOrbit` 与 budget 两行。
6. GPU-bound 场景（如 points-1m）在无节流下有效 GPU 样本数可能接近 `minValidSamples=60` 门槛（本次 74–76），更慢的机器可能先报 `samples.gpu` 失败，需再增槽或调参。
7. 机器学习类负载/并发会话会影响数字：本报告在三路 AI 代理同时工作的机器上采集，CI 复跑时请在空闲 runner 上重新标定（`--write-baseline --force --repeat 3`）。
