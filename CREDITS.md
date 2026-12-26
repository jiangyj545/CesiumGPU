# CREDITS — 第三方来源与致谢

本文件记录 CesiumGPU 仓库中使用的第三方代码来源、算法参考、素材与外部服务的归属信息。配套的 `NOTICE` 文件（英文，Apache-2.0 第 4(d) 条风格）列出同等信息。

## 本项目与 CesiumJS 的关系

CesiumGPU 是**独立实现的 WebGPU 三维球引擎**：

- **API 对齐** CesiumJS（Viewer、Camera、Entity API 等），方便熟悉 CesiumJS 的开发者上手；
- **不含任何 CesiumJS 源码**（未复制、未翻译、未引用），**不依赖** CesiumJS 运行；
- 本仓库 `package.json` 自身许可证为 Apache-2.0。

以下三类信息互相独立：代码移植/算法参考（表 1）、素材（表 2）、依赖与外部服务（表 3）。凡未明确记录来源的条目均列入文末「待确认清单」；本文件**不猜测、不编造**来源或许可证。

## 分发边界

- **npm 包分发（主通道）**：`npm pack` / `npm publish` 只打包 `dist-lib/` 引擎库与 `LICENSE`、`NOTICE`、`CREDITS.md`、`README.md`（由 `package.json` 的 `files` 白名单硬性保证，`tests/build/packageManifest.spec.ts` 有测试守卫）。**`public/` 下的演示素材不随 npm 包分发**，sourcemap 同样排除在包外。`dist-lib/` 产物内随包分发的第三方 wasm 解码器（`draco3dgltf`，Apache-2.0；`meshoptimizer` 内嵌解码，MIT）属于依赖本体而非演示素材，其归属声明见 `NOTICE` 第 13 / 14 条，属合规分发。
- **仓库克隆 / 源码包分发**：`public/` 演示素材的合规风险仍然存在。文末「待确认清单」的 8 条未决素材已逐条登记「处置」列：权利人提出异议即移除，来源确认后同步更新本文件与 `NOTICE`。
- **源码侧归属已闭环**：tidewater / Radix 为 MIT（`NOTICE` 已含版权与许可声明），lerc 为 Apache-2.0，Hillaire 2020 仅算法同源未复制代码，threejs-water-pro 仅观感与参数参考未复制代码——**npm 分发层面不携带任何未决素材**。

## 表 1 · 代码移植与算法参考

### tidewater（WebGPU 海洋/大气/云演示项目，本地参考副本 `.omc/tmp/tidewater/`）

| 本仓库文件 | tidewater 源文件 | 内容与证据 |
|---|---|---|
| `src/shaders/OceanFFTShader.ts` | OceanFFT.js | 「算法忠实移植 tidewater OceanFFT.js」（头注 `src/shaders/OceanFFTShader.ts:2`）：多级联 Tessendorf 谱海洋、JONSWAP×方向谱（Horvath 参数化）、row/column 双 dispatch、256 点 radix-2 IFFT、Jacobian 泡沫 |
| `src/shaders/AtmosphereSkyShader.ts` | Atmosphere.js / Sky.js | 「忠实移植 tidewater Atmosphere.js / Sky.js」（头注 `src/shaders/AtmosphereSkyShader.ts:2-3`，多散射 kernel 注释 `:259`）：Hillaire 2020 物理大气，transmittance / multiScat / skyView 三级 LUT 链 |
| `src/shaders/CloudShader.ts` | CloudShader 头注「tidewater 观感追赶 Track C」（`src/shaders/CloudShader.ts:2`） | 观感追赶（Beer-Powder 散射 + 银边 + 半球环境光 + 3 方向能量传播的云渲染手法），非逐行移植 |
| `src/shaders/OceanCausticsShader.ts` | Caustics.js | 「移植 tidewater Caustics.js——Evan Wallace "WebGL Water" 同法」（头注 `src/shaders/OceanCausticsShader.ts:2-3`）：光子溅射光栅化焦散 |
| `src/shaders/FoamPatternShader.ts` | FoamTexture.js | 头注提及 tidewater（grep 命中）：GPU 程序化泡沫贴图（fbm 密度场阈值化） |
| （影响面） | — | grep 全仓：20+ 个 src 文件在注释中标注了 tidewater 来源（OceanFFTWater、UnderwaterFog、WakeField、BowSpray、SwashField、CausticsFloor 等 96 页海洋链路） |

**tidewater 许可证：MIT（2026-12-03 核实）**——本地参考副本本身无 LICENSE/README，经 GitHub 公开 API 追溯：副本与 [ledengmig29/tidewater-coast](https://github.com/ledengmig29/tidewater-coast)（仓库自身无许可证）的渲染模块同源，而该仓库 `THIRD_PARTY_NOTICES.md` 声明其 `src/tidewater/` 抽取自 **[dgreenheck/tidewater](https://github.com/dgreenheck/tidewater)**（commit `4811ba48d795197de5621985f404e765c0b7c0ef`），**Copyright (c) 2026 DRG Software Solutions LLC，MIT License**（上游自述其云实现改编自同一版权方的 Sky Pro WebGPU，亦为 MIT）。按 MIT 条款，本仓库须在分发时保留该版权声明与许可声明（见 `NOTICE`）。注意：同一版权方的另一产品 **Three.js Water Pro（"surfing"）为商业许可**，见下节。

### Hillaire 2020 大气渲染论文与参考实现

| 项目 | 说明 |
|---|---|
| 论文：Sébastien Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique"（Eurographics 2020） | `AtmosphereSkyShader.ts:2` 头注引用；本项目 WGSL 移植自 tidewater Atmosphere.js，未复制论文参考实现代码（算法同源：split-sum 近似 + 多散射 LUT 链） |
| 参考实现：https://github.com/sebh/UnrealEngineSkyAtmosphere | MIT（已核实：GitHub API license 端点 → MIT License）。仅算法同源，未复制代码 |

### threejs-water-pro（本地参考副本 `.omc/tmp/surfing/`）

| 项目 | 说明 |
|---|---|
| threejs-water-pro v1.1.0（"surfing"，Three.js FFT 海洋，DRG Software Solutions LLC） | 商业许可产品（LICENSE 首行 "Commercial License Agreement"，Copyright (c) 2025 DRG Software Solutions LLC，本地副本核实）。本项目**仅复刻其 TROPICAL 预设的观感与对齐参数**（fresnel.power 2.2、sparkle/wrap-SSS 等参数名，`src/shaders/OceanFFTShader.ts:973-975、1291-1360`），未复制其代码 |

### vue3-threejs（本地参考副本 `.omc/tmp/vue3-threejs/`）

| 项目 | 说明 |
|---|---|
| vue3-threejs（私人学习项目，package.json name "vue-project"） | 无 LICENSE、无仓库 URL、上游未记录。仅作**数值对齐参考**：foam.ts 的 foamCoverage 参数（`src/shaders/OceanFFTShader.ts:1152`、`src/effect/FoamFilamentsTexture.ts:8-11`）、weather.ts 的天象约定（`src/celestial/CelestialClock.ts:10`）。来源待确认 |

### Saltline（本地副本 `.omc/tmp/saltline/`，GitHub 镜像 realcodebear/saltline-fable-5.2）

| 项目 | 说明 |
|---|---|
| Saltline — Fable 5.2 FPS | AI 单提示词生成的单文件 FPS（Claude Fable 5.2，Felix Rieseberg 发布，本地 README 核实；仓库仅含 README.md + index.html，**无 LICENSE 文件**）。本项目仅提炼**技巧**（quality presets + adapter.info 选档、随机环境事件调度、音频 token 节流、合成海浪声景）落地为 `src/core/QualityTier.ts:2-3`、`src/core/Scheduler.ts:3-5`、`src/audio/AudioBus.ts:2`、`src/audio/OceanSoundscape.ts:2-3`，未复制代码。无许可证 → 仅思路参考，归属待确认 |

### Esri lerc.js（npm 包 `lerc` 2.0.0）

| 项目 | 说明 |
|---|---|
| Esri lerc.js | Apache-2.0（已核实：npm registry `registry.npmjs.org/lerc/latest` → Apache-2.0，repo Esri/lerc；Copyright 2015-2018 Esri，本地头注 `src/terrain/LercDecoder.ts:2-4` 同载）。LercDecoder 为格式/算法**移植裁剪**（只保留 F32 地形路径），须保留 Esri Apache-2.0 归属声明 |

### webgpu-cesium（外部仓库，思路参考）

| 项目 | 说明 |
|---|---|
| webgpu-cesium | src/ 内无对应归属注释（grep 零命中）；「基面即地形 / 裙边 / 缺瓦降级链」为**思路参考**，无代码移植、无上游链接记录 → 来源待确认 |

### Radix（sparkjsdev/radix，MIT）

| 本仓库文件 | Radix 源文件 | 内容与证据 |
|---|---|---|
| `src/splats/SplatPlyLoader.ts` | `src/core/ply.ts` | 标准 3DGS PLY 解析器：binary_little_endian / ascii → SplatData（每 65536 个高斯让出事件循环并回调进度）。相对 Radix 均为收窄：不支持点云 / 压缩 PLY，binary_big_endian 直接抛错，ascii 路径为新增；必要属性表注明对照 `ply.ts:116-131`。头注 `src/splats/SplatPlyLoader.ts:1`，出处说明 `:5-10`、`:22` |
| `src/splats/SplatSpzLoader.ts` | `src/core/spz.ts` | SPZ v1–v4（gzip 容器）解析器 → SplatData；坐标系扩展记录（RDF / RUB 原样保留，其它系名抛错）；SH 向量数表照抄 Radix，SPZ 坐标系名表经 Radix `axes.ts:28-45` 转自 nianticlabs/spz。头注 `src/splats/SplatSpzLoader.ts:1`，参数语义注释 `:25-27` |
| `src/splats/SplatSortKeys.ts` | `src/core/sort.ts` | 3DGS 排序键：距离 → IEEE 754 位模式 → 单调整数 q，键 = `(2^bits − 1) ^ q`，键升序即从远到近（back-to-front）；非有限 / 负距离收进无效键（全 1），独占最高 8 位数字位。头注 `src/splats/SplatSortKeys.ts:1`，键构造说明 `:6-8`、`:31` |
| `src/splats/SplatParams.ts` | `src/render/splatParams.ts` | 3DGS 单帧可调参数接口与缺省参数值（缺省值照搬 Radix，数值出处 `splatParams.ts:101-123`）以及 uniform 契约常量（如排序分块 256 B 步长）；本文件原缺 MIT 声明，本任务已在文件头补上。头注 `src/splats/SplatParams.ts:3-4` |
| `src/splats/SplatWords.ts` | `src/render/projection.tsl.ts`、`src/core/encoding.ts` | 投影字编解码的 JS 参考实现（每高斯 4×u32 = 16 B：16 位定点 NDC、20 位深度、12 位角度 / log 尺度、8 位不透明度、扩展 RGB），与 GPU 内核逐字段对应。头注 `src/splats/SplatWords.ts:1` |
| `src/splats/SplatProjectReference.ts` | Radix 的 TSL EWA 投影实现（头注未指名具体源文件） | EWA 投影的 JS 参考实现（设计稿 §4.5 八步：协方差 → 视空间 → 雅可比 → 低通补偿 → 椭圆界 → 球谐 → 剔除 → 编码），作 WGSL 投影内核的对照答案；与 Radix 的口径差异（米制深度、未移植 LoD 拉伸 / preBlurAmount / minContribution / 景深）列在头注。头注 `src/splats/SplatProjectReference.ts:1-11` |
| `src/shaders/SplatProjectShader.ts` | `src/render/projections.tsl.ts` 等 | WGSL compute 投影内核：每线程一个高斯，产出 16 B 投影字 + 24 位排序键；常量与位域在 WGSL 注释里逐个标注 Radix 行号（如 `projection.tsl.ts:466-546`、`gpu/encoding.tsl.ts:37-61`）。头注 `src/shaders/SplatProjectShader.ts:1`、WGSL 内 `:16-19` |
| `src/shaders/SplatSortShader.ts` | `src/wgpu/WgpuCompact.ts`、`WgpuRadixSort.ts`、`WgpuSplatSorter.ts`、`workgroupScan.ts` | WGSL 压缩 + 三趟 LSD（每趟 8 位）基数排序 compute 内核：直方图 / 块间扫描 / 散射，派发尺寸由 `write_dispatch_args` 在 GPU 上给出；工作组内 Hillis-Steele exclusive scan 移植自 `workgroupScan.ts:78-94`。头注 `src/shaders/SplatSortShader.ts:1-2`、WGSL 内 `:18-19` |
| `src/shaders/SplatDrawShader.ts` | `src/render/splatDraw.ts`、`src/render/projections.tsl.ts`、`src/render/projection.tsl.ts` | WGSL 绘制阶段顶点 / 片元着色器：按排序下标取字、解码投影字摆屏幕空间椭圆，片元按像素到椭圆中心的 σ 距离（z² = dot(uv, uv)）算不透明度并预乘输出；顶点映射注明照 `splatDraw.ts:179-226`。头注 `src/shaders/SplatDrawShader.ts:1`、WGSL 内 `:19-20` |

**Radix 许可证：MIT（2026-12-10 核实）**——版权 **Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.**；核实依据：本地参考副本 `.omc/tmp/radix/LICENSE`（副本提交 `3239102c2fc7208ce4c0d82328c3f7b1f22d4605`）。按 MIT 条款，本仓库须在分发时保留该版权声明与许可声明（全文见 `NOTICE` 第 12 条）。

### SmartImposter-WebGPU（SamG-Coder/SmartImposter-WebGPU，MIT）

| 本仓库文件 | 上游源文件 | 内容与证据 |
|---|---|---|
| `src/shaders/ForestMarchShader.ts` | `harness/src/techniques/forest/march.wgsl`、`harness/src/techniques/forest/shared.wgsl`、`harness/src/shaders/common.wgsl` | 植被替身（impostor）片元步进的 WGSL 移植：图集取帧与八面体映射、帧内落点判定与覆盖率采样、步进 / 回退细化（`atlas_uv / in_frame / solid / coverage_at / march_frame / pick_frame`）、每（像素, 帧, 株）随机数（`plant_lod_rand`）、哈希与八面体编码（`pcg / hash2 / rnd01`、`oct_* / hemi_oct_*`、`frame_basis / frame_dir`）、叶色变化（`tree_tint`）。与本仓库的口径差异（相机 UBO、单层 mip 链图集、深度写回 G-Buffer 等）逐条写在头注。头注 `src/shaders/ForestMarchShader.ts:45`，WGSL 内 `:334`、`:342`、`:969` |

**SmartImposter-WebGPU 许可证：MIT（2026-12-24 核实）**——版权 **Copyright (c) 2026 SamG-Coder**；核实依据：本地参考副本 `.omc/tmp/ref-untrusted/SmartImposter-WebGPU/LICENSE`（副本提交 `a7097fd7947a1d15a3873a9575be92decb92c033`）。按 MIT 条款，本仓库须在分发时保留该版权声明与许可声明（全文见 `NOTICE` 第 15 条）。**本仓库未使用其任何美术资产**：上游演示用的 Megascans 植被扫描模型与贴图不随本仓库分发，示例页 `public/examples/143_forestImpostor.html` 的 3 个树种全部由 `src/effect/ProceduralTree.ts` 程序化生成，替身图集在运行时由 `src/effect/ForestAtlas.ts` 现场烘焙。

## 表 2 · 素材

### CesiumJS 官方示例模型（Apache-2.0，Copyright Analytical Graphics, Inc. / Cesium GS）

| 仓库内文件 | 说明 |
|---|---|
| `public/data/model/CesiumAir/`（Cesium_Air.gltf/.glb）、`public/data/tilesets/demo/CesiumAir_l0/l1.glb` | CesiumJS SampleData 的 Cesium_Air 飞机模型（本仓库副本 generator：collada2gltf / Khronos glTF Blender I/O v1.0.5，转换产物）；Apache-2.0（已核实：GitHub API `api.github.com/repos/CesiumGS/cesium` → Apache-2.0） |
| `public/data/model/CesiumMan/`（Cesium_Man.gltf/.glb）、`public/data/model/threeGltf/CesiumMan.gltf`、`public/data/tilesets/demo/CesiumMan_l0/l1.glb` | CesiumJS SampleData 的 Cesium_Man 模型（COLLADA2GLTF 转换产物）；Apache-2.0（同上核实） |
| `public/data/model/CesiumMilkTruck/`（含 CesiumMilkTruck-kmc 变体）与 `tilesets/demo/CesiumMilkTruck_l0/l1.glb` | CesiumJS SampleData 的 CesiumMilkTruck 模型；Apache-2.0（同上核实） |
| `public/data/gltf/groundvehicle.gltf`、`public/data/model/GroundVehicle/GroundVehicle.glb` | CesiumJS SampleData 的 GroundVehicle 模型；gltf 内嵌 `copyright: "Copyright 2018 Analytical Graphics"`（本地文件核实）；Apache-2.0（同上核实） |

### SharedTestModels 3DGS 样例（CC0 1.0）

| 仓库内文件 | 说明 |
|---|---|
| `public/data/splats/scarf_v3.spz`（3D 高斯泼溅样例，SPZ 版本 3，180,345 个高斯，5,228,213 字节；随附 `public/data/splats/README.txt`） | 出处：SharedTestModels（https://github.com/raymondyfei/SharedTestModels ）。以下均 2026-12-10 核对：① 本文件与 Radix 示例镜像 `https://storage.googleapis.com/forge-dev-public/asundqui/radix/261015/spz/scarf_v3.spz` 上的对象逐字节相同（sha256、md5 一致）；② 该地址出自 Radix 仓库（sparkjsdev/radix，提交 3239102）`examples/spz/catalog.ts`，其第 1 行注释把这批样例标注为「CC0 samples from github.com/raymondyfei/SharedTestModels」——「出自 SharedTestModels」是经 Radix 目录注释转述的间接出处；③ 上游仓库文件树里没有 `scarf_v3.spz`，仓库里的 `scarf.spz` 是 SPZ 版本 4 编码、同为 180,345 个高斯（是否同一场景未核实），本文件是版本 3 编码。许可登记为 CC0 1.0 Universal，依据是 ② 的注释与上游仓库 `LICENSE`，本文件自身的许可未直接核实；上游 `LICENSE` 是 CC0 1.0 的法律文本，Statement of Purpose 与第 1–4 节齐全；与 Creative Commons 官方 `legalcode.txt` 逐词比对有 6 处差异（缺官方文本开头的标题与「非律师事务所」声明段、3 处措辞、末尾多一行链接），明细见 `NOTICE` 第 11 条。若权利人提出异议，本项目将立即移除该文件并替换为可核实许可的样例。 |

### EarthView-CesiumModelTool 转换模型（来源未记录）

| 仓库内文件 | 说明 |
|---|---|
| `public/data/gltf/CVN-76/ligen.gltf`（+ 纹理 CV16xx.jpg/png）、`public/data/gltf/J10C.gltf`、`public/data/gltf/MisYJ88.gltf`、`public/data/model/DF26/BN2.gltf`、`public/data/model/750kV变压器模型/…01.gltf`、`public/data/model/plane/z9.gltf` | generator 均为 EarthView-CesiumModelTool（本地 gltf asset 字段核实）。原始模型来源/作者/许可证**未记录** → 待确认 |

### 其它素材

| 仓库内文件 | 说明 |
|---|---|
| `public/data/gltf/city.gltf` + `city.buf.json` | generator "glTF-Transform v4.5.0"（本地核实）；原始来源/许可证未记录 → 待确认 |
| `public/data/model/triangle_ext.gltf` | generator "CesiumGPU external-bin demo"（本地核实）：项目自产演示几何，非外部素材 |
| 程序化生成内容（城市白模、点云山体、96 页船体等演示几何） | 项目代码程序化生成，**非外部素材** |
| `public/data/*.geojson/json`（china.geojson、buildings.geojson、flights.json、deqing.json、gis_osm_places_free_1.json、huangpuRever.json 等） | 来源未记录。其中 `gis_osm_places_free_1.json` 文件名符合 Geofabrik OSM 提取命名惯例，但未核实 → 待确认 |
| `public/data/custom_skybox/`（2 组 6 面 jpg 天空盒）、`public/data/images/`（gugong.jpg、leida.jpg、marker.png、poly-lake.jpg） | 来源未记录 → 待确认 |
| `public/data/json/mapbox_glyphs/Noto Sans CJK SC Regular/`（SDF 字形 pbf ×256 + 随附 `LICENSE.txt`） | **SIL OFL 1.1 开源字体，已核实（2026-12-24）**——替换原 Arial Unicode MS Regular 一套后重新生成。来源字体：**Noto Sans CJK SC Regular，Version 2.004**，上游 [notofonts/noto-cjk](https://github.com/notofonts/noto-cjk) tag `Sans2.004`（commit `523d033d6cb47f4a80c58a35753646f5c3608a78`）的 `Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf`（16,437,364 字节；下载件 git blob SHA-1 `dc15562470b4f842321894787a0d066879ccff8b`、sha256 `2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b`，与 GitHub API 给出的 tag 下 blob SHA-1 一致）。许可依据：字体 name 表 name ID 0 为 "© 2014-2021 Adobe (http://www.adobe.com/)."、name ID 13/14 声明 SIL Open Font License Version 1.1；上游 `LICENSE`（OFL 1.1 全文 4,301 字节，git blob SHA-1 `d952d62c065f3f35fb83a173496e90b21525aef3`）已逐字随附于 `Noto Sans CJK SC Regular/LICENSE.txt`。生成方式：按 Mapbox fontnik / `sdf-glyph-foundry` 的 `RenderSDF` 规格（24 px 无 hint、buffer 3 px、cutoff 25%、半径 8 px，`glyphs` protobuf，fontstack 名 `Noto Sans CJK SC Regular`）从该 OTF 重生成，range 文件名与原 Arial 一套完全相同（256 个）；结果 42,220 个字形（181 个非空 range + 75 个空占位）：CJK 统一表意 20,976、扩展 A 6,582、谚文音节 11,172、假名/标点/全角/兼容表意等其余。验证：256 个 pbf 全量回读结构 `bad=0`；真实 MapLibre GL JS 6.23.1 关闭本机表意字回退后加载本套字形，中文/拉丁/数字/标点/扩展 A 生僻字渲染正常（0 错误）。覆盖取舍：较原 Arial 一套新增 7,439 个码位（扩展 A 等），不再覆盖泰/老挝/藏/阿拉伯/印度系/亚美尼亚/格鲁吉亚、扩展希腊西里尔、中东欧变音拉丁字母、IPA 等 4,136 个非 CJK 次要文字码位；拉丁基本区、拉丁 1 区、CJK、谚文、假名、全角形式保留。不随 npm 分发。 |
| `public/data/json/mapbox_glyphs/Open Sans Regular/`（SDF 字形 pbf ×256，未改动） | **来源与版本未记录 → 待确认**（见待确认清单 #10）。Open Sans 字体家族现行许可为 SIL OFL 1.1（Google Fonts `ofl/opensans/OFL.txt`：Copyright 2020 The Open Sans Project Authors；早期版本曾用 Apache-2.0），但本套 pbf 由哪个版本、何种工具生成未核实。实测仅 15 个 range 非空、883 个字形，集中在拉丁/希腊/西里尔字母与标点，CJK 为 0 字形（空占位）。 |

### 实时天气数据（运行时在线获取，不随仓库分发）

示例 144「统一天气系统」的「拉取实时天气」按经纬度请求下列免 Key 公开天气接口；**仅在页面显式点击（或调试钩子 `fetchRealtime` 显式调用）时才请求**，引擎与测试运行时不自动联网（测试用本机探针响应的离线副本 `tests/dataSource/fixtures/realtimeWeather/openmeteo.json`、`metno.json`、`wttr.json`，采集于 2026-12-24）。请求只带取整到 0.01° 的经纬度与固定参数，不附带任何项目 / 用户信息。接入代码：`src/dataSource/RealtimeWeather.ts`。

| 服务 | 接口 | 许可 / 署名要求 | 说明 |
|---|---|---|---|
| Open-Meteo（主源） | `https://api.open-meteo.com/v1/forecast` | CC BY 4.0；署名「Weather data by Open-Meteo.com」（页面面板显示） | 全球预报，免 Key，CORS 放开 |
| MET Norway Locationforecast（备源） | `https://api.met.no/weatherapi/locationforecast/2.0/compact` | CC BY 4.0 / NLOD（挪威开放政府数据许可）；署名「Weather data from MET Norway」 | 全球预报，免 Key；服务条款要求可识别的 User-Agent（浏览器脚本不可改，使用浏览器自带 UA，故仅作备源） |
| wttr.in（兜底） | `https://wttr.in/<lat>,<lon>?format=j1` | 数据来自 World Weather Online；署名「Weather data via wttr.in (World Weather Online)」 | 免 Key；字段较粗（无降雪量 / 观测时间戳） |

## 表 3 · 依赖与外部服务

### 运行时依赖（package.json dependencies）

| 包名 | 许可证 | 核实方式 |
|---|---|---|
| `pngjs` ^7.0.0 | MIT | 已核实（npm registry `registry.npmjs.org/pngjs/latest` → MIT，repo github.com/pngjs/pngjs） |
| `draco3dgltf` 1.5.9 | Apache-2.0 | 已核实（本地 `node_modules/draco3dgltf/package.json`：version 1.5.9、license "Apache-2.0"、author "Google Draco Team"，repo github.com/google/draco）。用于 glTF `KHR_draco_mesh_compression` 网格解码（`src/loader/DracoDecoder.ts`、`src/loader/libAssetUrl.ts`）；wasm 解码器随库产物以相对 URL 加载 |
| `meshoptimizer` 1.3.0 | MIT | 已核实（本地 `node_modules/meshoptimizer/package.json`：version 1.3.0、license MIT、author Arseny Kapoulkine；其 LICENSE.md 载 "Copyright (c) 2016-2026 Arseny Kapoulkine"，repo github.com/zeux/meshoptimizer）。用于 glTF `EXT_meshopt_compression` 解码，解码器内嵌进库产物 |

### 仅开发期依赖（devDependencies，不进入运行时）

| 包名 | 用途 |
|---|---|
| typescript / vite / vitest / eslint（+ @typescript-eslint） | 构建 / 测试 / 代码检查 |
| typedoc | API 文档生成 |
| @webgpu/types | WebGPU 类型定义 |

### 使用的外部服务（示例页消费，非本仓库分发内容；许可证不在本文件判定）

| 服务 | 说明 |
|---|---|
| 天地图 img_w 影像瓦片服务 | 在线影像底图（示例中使用公开服务密钥；使用受天地图服务条款约束） |
| 本地 Mapnik 瓦片服务 | 离线影像瓦片（本地部署渲染） |
| ASTER GDEM 地形数据 | 地形高程数据源（离线地形服务的数据源） |
| ArcGIS WorldElevation3D 地形服务 | 仅参照对比页使用 |

## 待确认清单（需补充来源）

| # | 条目 | 已核查位置 | 需要补充 | 处置 |
|---|---|---|---|---|
| ~~1~~ | ~~tidewater 上游仓库与许可证~~ **已解决（2026-12-03）**：上游 dgreenheck/tidewater，MIT，Copyright (c) 2026 DRG Software Solutions LLC（经 ledengmig29/tidewater-coast 的 THIRD_PARTY_NOTICES.md 溯源，GitHub 公开 API 核实） | 见表 1 tidewater 节 | — | 已闭环（MIT，声明见 `NOTICE` 第 7 条） |
| 2 | EarthView-CesiumModelTool 模型原始来源（CVN-76 / J10C / MisYJ88 / DF26 / 750kV 变压器 / z9） | 各 gltf 的 `asset.generator` 字段（本地核实，无 copyright 字段） | 原始模型作者与许可证 | 仓库内演示用；不随 npm 分发；来源待所有者补充；异议即移除 |
| 3 | `city.gltf` 来源与许可证 | asset.generator "glTF-Transform v4.5.0"，无 copyright 字段 | 原始来源与许可证 | 仓库内演示用；不随 npm 分发；来源待所有者补充；异议即移除 |
| 4 | vue3-threejs 上游（foam.ts / weather.ts 数值参考） | `.omc/tmp/vue3-threejs/`（package.json name "vue-project"，无 license/repository 字段；README 为 Vue 脚手架模板文本） | 上游项目地址与许可证 | 仅数值对齐参考、未复制代码，非分发阻断项；上游补 LICENSE 后更新本表 |
| 5 | webgpu-cesium 上游仓库 URL | src/ 内 grep 零命中；无本地副本 | 仓库 URL 与许可证 | 仅思路参考、未复制代码，非分发阻断项；上游补 LICENSE / URL 后更新本表 |
| 6 | geojson/json 数据（china.geojson、buildings.geojson、flights.json、deqing.json 等）与 skybox/图片素材 | `public/data/` 目录盘点，文件内无版权字段 | 各文件来源与许可证 | 仓库内演示用；不随 npm 分发；来源待所有者补充；异议即移除 |
| ~~7~~ | ~~mapbox_glyphs 字形 pbf（Arial Unicode MS Regular）~~ **已解决（2026-12-24）**：原 Arial Unicode MS Regular 一套（256 个 pbf、38,917 个字形）已整目录 `git rm` 移出仓库——含商业字体家族数据的 pending 项关闭；替换为 SIL OFL 1.1 开源字体 **Noto Sans CJK SC Regular v2.004** 重生成的 `public/data/json/mapbox_glyphs/Noto Sans CJK SC Regular/`（同名 256 个 range 的 pbf + 随附 `LICENSE.txt`，来源 URL / 版本 / 许可核实见上表 2 与 `NOTICE` 第 16 条） | 表 2「其它素材」mapbox_glyphs 行；`public/data/json/mapbox4.json:39`（`{fontstack}` 占位，无需改）；全仓非 pbf 文本 `rg 'Arial Unicode'` 仅余本文件与 `NOTICE` 的历史说明 | — | 已闭环（OFL-1.1，版权与许可全文随附；不随 npm 分发）。2026-12-25 发版前 owner 决定并已执行重写 git 历史（`git filter-repo`），把原 Arial 字形从全部历史提交中清除；重写后仓库任意历史提交与各 tag 均不再含它 |
| 8 | Saltline 上游是否补发 LICENSE | `.omc/tmp/saltline/` 本地副本；GitHub 镜像仓库文件列表仅 README.md + index.html（repo-listing.json 核实） | 若上游补发许可证，重新评估「技巧提炼」的定位 | 仅技巧提炼、未复制代码，非分发阻断项；上游补 LICENSE 后更新本表 |
| 9 | `public/data/splats/scarf_v3.spz` 自身许可（未直接核实） | 间接依据只有两条：上游数据合集 SharedTestModels 的 `LICENSE` 是 CC0 1.0 文本；Radix 提交 `3239102` 的 `examples/spz/catalog.ts` 把这批样例标注为 CC0（见表 2 SharedTestModels 节） | 向 SharedTestModels 或 Radix 维护者确认该镜像文件的许可，或换成上游仓库里可直接核实的文件 | CC0 依据为 Radix catalog 注释转述（未直接核实）；不随 npm 分发；权利人异议即移除（与表 2 承诺一致） |
| 10 | mapbox_glyphs 字形 pbf 的另一套：`Open Sans Regular`（2026-12-24 处理 #7 时新登记） | `public/data/json/mapbox_glyphs/Open Sans Regular/` 目录盘点 + pbf 内 stack 名字段（`Open Sans Regular`）；仓库内无来源/生成工具/版本记录（改前 CREDITS 未登记这一套） | 由哪个 Open Sans 版本、何种工具生成，以对应到确切许可版本（Open Sans 早期版本曾用 Apache-2.0；Google Fonts 当前收录的版本为 SIL OFL 1.1，Copyright 2020 The Open Sans Project Authors）并随附相应许可文本 | 不随 npm 分发（仅仓库/演示页）；风险低（两版许可均允许再分发）；建议补登记来源，或与旧 Arial 一套同样用 OFL 版本重生成，或确认无人使用后删除（当前 `src/` 无任何字形消费代码） |

> 维护者补充来源后，请同步更新本文件与 `NOTICE`。
