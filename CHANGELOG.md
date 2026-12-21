# 更新日志

本项目首个版本 `0.1.0` 的条目已于 2026-12-20 定格；后续改动记入新的 `[Unreleased]` 段。格式遵循 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循语义化版本（SemVer）。

## [Unreleased]

### Added

- **GPU 背压感知帧门控（第四波 W4）**：`ViewerOptions.gpuBackpressureGating`（缺省 `true`）。`Scene.render()` 提交后以 `queue.onSubmittedWorkDone()` 登记在途帧，在途达 `GPU_GATE_MAX_IN_FLIGHT`（2）帧的 rAF 跳过 `Scene.render`（不进帧间隔环 / FPS 计数；`requestRenderMode` 下不轮询也不消费调度器脏标记），改由**保持帧**把上一帧成品原样拷回交换链（`Scene.retainPresentFrame()` / `Scene.presentHeldFrame()` / `Scene.hasHeldPresentFrame`）——每个 rAF 都交出一张画布帧，避免 Chrome 合成器把无帧可交的无节流 rAF 节流到 ~30 ms 一拍。门控开启时画布配置多带 `COPY_SRC | COPY_DST`（`ContextOptions.canvasHoldUsage`）；新增 `Context.getCurrentTexture()`。兜底：`onSubmittedWorkDone` 超过 2000 ms（`GPU_GATE_STALE_MS`）未兑现则强制解锁并告警一次；`destroy()` / `recover()` 复位并以代际 token 丢弃迟到回调；队列缺该 API（测试桩 / 旧实现）自动停用；保持帧拷贝被校验拒绝（页面自行 reconfigure 画布缺 usage）自动停用并告警一次。GPU 每帧都在下一个 rAF 前干完的垂直同步页面永不布防（命令流与像素逐字节不变）；`gpuBackpressureGating: false` 时画布配置与命令流与引入前逐字相同。诊断：`viewer.getDiagnostics().viewer.gpuBackpressureGating` / `gpuGatedFrames` / `gpuHeldFrames`。
- **GPU 时间戳 stride 采样（第四波 W4）**：`ViewerOptions.gpuTimingStride` / `Scene` 构造选项 `gpuTimingStride` / `resolveGpuTimingStride()`（正整数，缺省 1 = 逐帧；非法值构造时抛 `RangeError`）。只有帧序号（`scene._gpuTimingSeq` 逐帧自增）为 stride 倍数的帧才编码时间戳括号 / 回读 / 入 `scene.gpuFrameSamples`，非采样帧零命令、零 `mapAsync`。
- **性能归因工具 `scripts/bench/diag.mjs`**：逐帧分段计时（原型 / 实例方法注入，页面零改动）+ p50/p95/max、尖峰帧分段对比、可选 CDP CPU Profile（self / inclusive / GC），输出 `summary.md` / `frames.json` / `segments.json`；`--gating 0|1` 做门控 A/B、`--gpu-stride` 覆写 stride。基准页新增 `?gating` 与 `state.gpuBackpressureGating` / `gpuGatedFrames` / `gpuHeldFrames` 留痕。
- **96_oceanFFT 热带海面观感（W4-look）**：`AtmosphereSkyOptions.horizonHaze`（`tint` 线性 RGB / `weight` / `scale`，缺省 = 旧硬编码常量；写入 `SkyParams` @64/@76/@80，UBO 64→96 B，`atmSkyLuminanceHaze` 参数化、旧签名 `atmSkyLuminance` 保留）；`CausticsFloorOptions.causticGain`（`FloorParams.gain.x`，≤0 视为 1）；`BowSprayOptions.dropletAlpha` / `mistAlpha` / `dropletSizeM` / `mistSizeM`（缺省 = 导出常量）。

### Changed

- **96_oceanFFT 热带海面观感重做**（`OceanFFTShader` tropical 分支 + 页面参数；`look:'tropical'` 门控，`default` 档 / 其它 `AtmosphereSky` 页面逐字节零回归——48_ocean、138_pbrMaterials 逐像素 diffPx=0）：
  - 太阳高光：逐像素 `pow(NdotH, 6000)` 锐瓣（半角 0.9°，在 σ≈9° 的 12 m/s 海面上命中率 ~1% → 离散白点簇）改 **Cox-Munk 坡度统计光路** `pathP = exp(-½(m_u²/σ_u² + m_c²/σ_c²))`（σ²=0.003+1.92e-3·U / 0.003+1.007e-3·U，风速 U 由谱峰频率反解）× `pow(pathP,1.2)` × 像素坡度匹配 glint 的连续光路 `glitter`；细闪点 `sparkleNarrow` 复用宽瓣抗混叠 `widen`（指数 `6000/(rough·widen)`、峰值 `1.3/√widen`）并乘 `pixMatch`；高太阳（仰角 >~20°）`sunTint` 中性化。
  - 白冠：波峰门改按有效波高 Hs 归一（`Hs = 4√(0.303·α·g²·ωp⁻⁴)`，12 m/s ≈ 2.6 m），沿风向拉长的群带噪声 × 低频软边调制 × 远场 `swellBand` 排列，再乘 pattern 孔洞 `patMix` + 蕾丝噪声 `laceMix`（近场 1.1–3.7 m / 远场 4–9 m 双尺度，900–2500 m 淡出）、近景压 0.7 / 远场不透明度 `farGate` 0.92 且 >400–780 m 门限放宽（0.28/0.74→0.15/0.55）×`farOpaque` 2.9（800 m 俯视时白帽从淡蓝半透明抹痕变真白帽）；`foamMask` 阈值软边 ±0.04→±0.12（tropical）、`foamErode` 改 2.2 m 低频软侵蚀、近景（<90 m）泡沫压制 + 细碎调制（lacy 双尺度 1.4 m/14 m）；泡沫 `fN` 高频噪声 150–500 m 淡到常数 0.5（去盐椒颗粒）；**泡沫图案 `foamPattern` 按屏幕像素足迹手动选 mip**（纹素 5.5 cm、上限 mip 4，旧式恒 LOD 0 在 >50 m 每像素覆盖 5–30 纹素阈值化成「雪花」噪声；`look:'default'` 档 lod 恒 0 逐字节不变）。
  - 海面配色/氛围：反射压暗回调 0.70–0.95；波痕淡出 250–1500 → 800–3000 m；远海雾色压深蓝 (×0.30,0.52,0.86)；海床瓦片边界 175 m 渐隐（`edgeW`）；tropical 倒影扰动/权重收小；水下 `uwWater` 更深蓝、Snell 窗透射 ×1.0、uw 高光 ×0.2；细闪点乘 `pathP^0.5` 包络并提前淡出（250–700 m，去光路外孤立白点）。
  - 焦散/海床：`OceanCaustics` mip 链 3 → 6 级、`CausticsFloor` `lodMin` 上限 2 → 5（600–800 m 俯视足迹 1.3 m 不再欠滤成盐椒点）；水上远距沙洲（180→520 m）沙色收敛到 0.42–0.72 柔和斑驳（旧式 mip 均值经凸曲线 `cNet` 映射到 ≥2 线性 → tonemap 肩部裁成过曝白盘；水下与近岸路径不变）。
  - 96 页：默认时刻 15:00→15:30、英雄机位改朝 282° 对准真实星历太阳（相机在沙洲东北 450 m、俯仰 −10°）；天空 Mie 0.008 / rayleigh 1.6 / `horizonHaze{0.15,0.42,0.92; 0.55; 0.25 rad}`（近地平线到 ~25° 仰角的通透蓝）；积云 coverage 0.08 / density 0.95、卷云 0.05；bloom 阈值 1.0 / 强度 0.10；水色 deep `#1b6aa8` / shallow `#3fb4cc`；`depthFalloffM` 14；`rippleStrength` 1.0、`foamScale` 0.75；岸线泡沫 0.45 / 冲刷 0.5；倒影 RT 固定 1024；焦散增益 0.85；水下雾 intensity 3.0 / waterColor `[0.004,0.07,0.21]`、潜水机位俯仰 −25°→−15°（沙洲水下斜坡成远岸山脊 + 上方深蓝水体，近清远浊）；喷雾调暗调细（`BowSpray` 选项）；`__hooks.focusBoat()` 机位改 3/4 侧后（船航向预测点正南 75 m、高 22 m、俯仰 −14°，整船入画 + 开尔文尾迹 + 地平线天空）。

- **性能（第四波 W4，地形 / 图元绘制热路径与每帧固定开销）**：
  - `Globe`：地形 / 影像图元表改 `VersionedMap`（增删 / 换对象自增版本），`_sortedTerrain` / `_sortedImagery` / 稳态同步守卫由逐 key 哈希核对改为 O(1) 版本核对；`drawTiles` 同一管线段内组 0（相机）只绑一次（`Primitive.drawOpaque` 第三参 `cameraBound`，缺省仍每次绑，返回组 0 是否已绑）；单层集合不再每帧 `new Set`；极地方向常量 `POLAR_SIDES`。
  - `Primitive._updateModelUBO`：输入（模型矩阵 16 × f32、RTC 尾段 / `exactTranslation` 3 × f64、地表深度偏置开关）逐位未变直接早退，稳态不重算也不上传；上传字节与旧算法逐位相同。
  - `GBufferPass`：视锥按 `viewProjectionMatrix` 16 个 f32 位缓存复用；render pass 描述符 / 5 个颜色附件 / 深度附件跨帧复用（只更新 view）。
  - 每帧固定 UBO 逐位去重（与上次已上传载荷按 u32 逐位相同则跳过 `writeBuffer`，内容变化必传且字节逐位不变）：`Scene` 相机 UBO、`TransparentPass` 相机 UBO、`LightingPass` 相机 / 灯光 UBO、`OverlayPass` 相机 UBO、`BackgroundPass` UBO；`buildCameraRtcTail` 新增就地重填 `out` 壳（`createCameraRtcTailScratch()`）省每帧分配；`LightingPass` / `BackgroundPass` 的 render pass 描述符复用；`OverlayPass._segments` 原地清空。
  - `ShadowMap.updateFrame` 增加 `!this.enabled` 守卫（关闭时不跑级联拟合与 UBO 打包；开→关→开首帧即完整结果）；`SplatPass` 空集合早退；`EntityVisualizer.update` 无被跟踪实体早退；`Scene` `preFrameUpdaters` 空表跳过。
  - 基准：`points-1m` 场景 `minValidSamples.gpu` 50 → 100（第四波硬指标 N ≥ 100）；`points-1m` 的 `gpuStride` 4 → 1（门控 + 保持帧下回读不再饿死）；**所有引擎基准页的采样窗改按「真渲染帧」计**（门控 + 无节流 rAF 下即使 GPU 很轻的场景也只有 ~5–10% 的 rAF 真渲染（实测 city-tiles 300 rAF 只剩 20 次 Scene.render）：预热 = `WARMUP` rAF + 再等 `max(60, WARMUP/4)` 次真渲染，采样等 `FRAMES` 次 `Scene.render`，兜底 200000 rAF / 60 s，`state.samplingWindow` 记 `targetRenderedFrames / renderedFrames / rafFrames / capped / warmupCapped`（采样窗撞兜底 / 预热等待撞 30 s 兜底 → `check.warnings` 的 `sampling-window-capped` / `sampling-warmup-capped`）；门控关闭或垂直同步页与旧 rAF 口径逐帧等价）。
  - 基准门禁指标扩展：`budgets.json` 的 `limits` / `regression` 新增可判 `cpu.p95Ms` 与 `frame.p95Ms`（`BUDGET_METRICS` / `REPEAT_VALUE_METRICS` 同步，基线条目写入这两项及各自 `spreadPct`）；报告 `fps` 行在门控生效（`state.gpuGatedFrames > 0`）时改标为「rAF 节拍 fps」并附采样窗真渲染帧数，不再与有效渲染帧率混淆。

### Fixed

- `OceanFFTWater.execute()` 每帧重写 `RP[0..2]` 太阳方向（此前只在首次建资源时写一次：昼夜循环 / 预设切换时刻后天空、云、阴影已换太阳，海面高光/SSS/染色仍停在初始太阳）。
- 热带海面不透明遮挡查询（`OceanFFTShader` `binding 23`）的 `worldPos` 采样 UV 垂直翻转：`screenUV` 是 NDC y-up 而 G-Buffer 纹理行 0 在屏幕顶部，旧式漏翻使真实船位读到镜像位置（船被海面盖住）而镜像位置读到船（船形「天窗」）。
- `OceanFFTWater` 未绑定大气时的占位 UBO（`OceanFFTAtmoFallbackUBO`）64 B → `max(AtmosphereParams 64 B, SkyParams 96 B)`：关「大气反射」（`setSkyReflect(false)`）后 binding 18 的 96 B 布局校验失败并停帧。
- 96_oceanFFT 细丝泡沫贴图加载竞态：命中缓存时 `FoamFilamentsTexture.load()` 在 `const ocean = new …` 前兑现，`then` 里引用 `ocean` 抛 TDZ `ReferenceError` 被当作「加载失败」吞掉 → 细丝泡沫从未生效；改为 `ocean` 构造后再挂 `then`。
- `scripts/bench/diag.mjs` 写 `frames.json` 时顶层键 `frames` 重复（请求帧数覆盖帧数组），请求帧数改记 `requestedFrames`。
- 镜像同步 `.github/workflows/mirror-sync.yml` 对要求登录的 gitee 仓 clone 失败（`fatal: could not read Username for 'https://gitee.com'`）：GitHub 仓配置 `GITEE_USERNAME` / `GITEE_TOKEN` 两个仓库 Secret 时，clone 改用 Gitee 私人令牌 Basic 认证（凭据经 `git -c http.extraHeader` 传递，不拼进 URL、不打印到日志；clone 后清掉可能写入镜像仓 config 的凭据头，避免与推 GitHub 的 `GITHUB_TOKEN` 头叠加）；两个 Secret 都未配置时保持匿名克隆，只配一个直接报错退出。`GIT_TERMINAL_PROMPT=0` 让缺凭据 / 认证失败快速报错而不是等待输入。Secret 配置与私人令牌生成步骤见该文件顶部注释与 `docs/releasing.md`。

## [0.1.0] - 2026-12-20

### Added

- 合规文件：Apache-2.0 全文 `LICENSE`（版权行 `Copyright 2026 CesiumGPU contributors`，与 `NOTICE` 一致）。
- 治理文档：`CHANGELOG.md`（本文件）、`CONTRIBUTING.md`（贡献流程）、`SECURITY.md`（漏洞报告渠道）。
- 发布元数据（`package.json`）：`files` 白名单、`engines`、`repository` / `homepage` / `bugs`、`author` / `contributors`、`prepublishOnly` 与 `exports["./package.json"]` 子路径。npm 包只含 `dist-lib/` 引擎库与 `LICENSE` / `NOTICE` / `CREDITS.md` / `README.md`，`public/` 演示素材与 sourcemap 不随包分发。
- CI 新增两道发布防线：`node scripts/check-imports.mjs` 与 `npm run build:lib && node scripts/check-pack.mjs`（解析 `npm pack --dry-run --json` 断言包清单：含 LICENSE / NOTICE / CREDITS.md 与 dist-lib 产物及 draco wasm，不含 public/ src/ tests/ scripts/ docs/ 与 sourcemap）。
- 新增 `tests/build/packageManifest.spec.ts`：LICENSE、package.json、指南/ADR 文档事实、CREDITS 分发边界的回归守卫。
- WebGPU 能力检测与类型化初始化错误：`webgpuSupport` 模块（`detectWebGPUSupport()` / `WebGPUInitError`）、`Viewer.isWebGPUSupported()`，初始化失败时在画布容器上渲染 `[data-gpu-error]` 友好提示层；`viewer.onDeviceLost` 属性回调（`viewer.onDeviceLost = (info) => …`）与只读属性 `viewer.deviceLost`，`device.lost` 的 `'destroyed'` 原因静默处理；新增示例 `public/examples/webgpu-support.html` 与无 WebGPU e2e 场景 `no-webgpu-fallback`。
- PBR 材质与色彩管线：G-Buffer 新增 material / emissive 两通道；glTF `shadingModel: 'pbr'` 路由（GGX 高光 + 解析 IBL + 法线贴图 / ORM / 自发光 / MASK alpha / doubleSided）；场景缓冲统一线性 HDR、修复地表二次 gamma（`bypassGlobeSurface` 废弃）；`scene.pbr` 配置项；示例 `public/examples/138_pbrMaterials.html`、e2e 场景 `pbr-smoke`、指南 `docs/guides/pbr.md`。
- 真实资产兼容：glTF `KHR_draco_mesh_compression`（`draco3dgltf` wasm，Apache-2.0）/ `EXT_meshopt_compression`（`meshoptimizer`，MIT）/ sparse accessor / `TRIANGLE_STRIP`·`TRIANGLE_FAN` 拓扑 / `KHR_mesh_quantization`；3D Tiles `pnts` / `i3dm` / `cmpt` / 多内容 `contents[]` / 隐式瓦片（implicit tiling + subtree）；tileset 级 `extensionsRequired` 门禁；quantized-mesh `octvertexnormals` 法线与 `watermask` 扩展及 `sampleWaterMask()`。运行时依赖新增 `draco3dgltf` ^1.5.9 与 `meshoptimizer` ^1.3.0。
- 发布清单 `docs/releasing.md`（新）：owner 分步流程——干净树门禁与 `smoke:lib` / `check-pack` 验证、CHANGELOG 定格与版本号、打 tag 并推 gitee 主仓、`npm publish --dry-run` / `npm publish`（含 2FA 提示）、GitHub / Gitee Release、镜像同步与常见失败处理。
- 镜像同步：`scripts/sync-github.mjs`（owner 本地运行：校验工作树干净、`HEAD === gitee/main`、`origin` 指向 GitHub、打印 `git log origin/main..HEAD --oneline` 后执行 `git push origin HEAD:main --tags`；`--dry-run` 只校验并打印命令，不内嵌凭据）与 `.github/workflows/mirror-sync.yml`（GitHub 镜像仓侧每日定时 + 手动触发：无凭据 clone gitee 公开主仓后 `git push --mirror`，失败重试 2 次；凭据、写权限与首次 bootstrap 归 owner）。
- `smoke:lib` 新增 `esmNode` 判定：在无 DOM 的 Node 进程中直接 `import()` `dist-lib/cesiumgpu.es.mjs`，断言 11 个关键符号存在且 `Viewer` 为函数（验证 `.mjs` 命名与模块顶层无 DOM 硬依赖）。

- **数据源广度（W3）**：影像 Provider——WMTS GetCapabilities 自动协商（`WmtsImageryProvider.fromUrl` + `buildGetCapabilitiesUrl` / `parseWmtsCapabilities` / `resolveWmtsRequest`）、TMS（`TmsImageryProvider.fromUrl` / `parseTileMapResource` / `flipTmsY`）、ArcGIS MapServer（`ArcGisMapServerImageryProvider.fromUrl` / `parseArcGisMapServerInfo` / `arcgisLevelOffset`）、Bing Maps（`BingMapsImageryProvider.fromApiKey` / `parseBingMetadata` / `quadkeyFromTile`）、公共 `fetchTileBitmap`；轻量 XML 解析器 `parseXml` / `XmlElement`（新叶子层 `src/xml`）；示例 `public/examples/140_imageryProviders.html`。
- **Entity 六图元（W3）**：`wall` / `corridor` / `rectangle` / `ellipsoid` / `box` / `billboard`（`WallGraphics` / `CorridorGraphics` / `RectangleGraphics` / `EllipsoidGraphics` / `BoxGraphics` / `BillboardGraphics` + `WallGeometry` / `CorridorGeometry` / `BoxGeometry` / `EntityEllipsoidGeometry` / `GeodeticFrame`；`OverlayPass` 屏幕空间贴图 billboard）；示例 `142_entityGraphics.html`。
- **时间体系（W3）**：`Scene.clock`（缺省 `null`，不绑定时旧行为不变）、`TimeInterval` / `TimeIntervalCollection`、`ConstantProperty` / `SampledProperty`（`linear` / `lagrange` / `hermite` 插值与 `PropertyPackers`）、`entity.availability`；`Scene.preFrameUpdaters` / `addPreFrameUpdater` / `removePreFrameUpdater`。
- **CZML / KML 引擎级数据源（W3）**：`CzmlDataSource`（`load` / `loadString` / `czmlToEntities`，静态与采样属性、路径、时钟区间等子集，不支持项写入 `warnings`）、`KmlDataSource` / `parseKml` / `kmlToEntities`（Point / LineString / Polygon / MultiGeometry、样式、altitudeMode）；示例 `141_czmlKml.html`。
- **3D Tiles metadata 与 ion 入口（W3）**：`readTilesetMetadata` / `parseMetadataSchema` / `parseMetadataEntity` / `parsePropertyTable`（`3DTILES_metadata` 只读内联解析）、`IonResource.fromAssetId`（解析 Cesium ion 端点，token 脱敏，需自备访问令牌）。
- **材质与阴影深化（W3）**：局部光 PBR（`evaluateLocalLightingPbr` / `LOCAL_LIGHT_PBR_WGSL_MODULE`，GGX 直射，按 `gShadingModel` 与旧 Blinn-Phong 分派）；alpha 裁切阴影（`SHADOW_DEPTH_CUTOUT_SHADER`：PBR + alphaMode MASK 投影图元投出带孔影子）；glTF `KHR_materials_unlit`；glTF 节点 TRS 动画（`GltfAnimation` / `Model.playAnimation`，LINEAR / STEP / CUBICSPLINE）；示例 `139_gltfAnimation.html`。
- **性能优化第二波（W3）**：`TerrainLayer` 稳态选层 / 渲染集 / 缝合快路径与 `meshGeneration` 代际；`Globe` 地形图元同步快路径；`ImageryLayer` 瓦片选择快路径；`Tileset3D` 稳态 `update()` 快路径（相机 + 状态指纹、脏代数、墓碑待销毁守卫）；`PointCloudPass` 缓冲复用快路径。
- **基准套件（W3）**：`splats-1m` 环绕变体 `lodOrbit` / `budget200kOrbit`、`--compare <prev.json>` 逐场景关键指标 delta 表、逐指标 `minValidSamples`（`points-1m` 的 `gpu: 50`）；`docs/perf/runner-setup.md`。
- **设备丢失原地恢复（W3）**：`Context.recreate()`、`Scene.recover()`、`Viewer.recover()`（永不 reject，返回 `RecoverResult`）与 `Viewer.onRecover` / `RecoverReport`（`recovered` / `needsRemount`）；相机 / 光照 / 影像与地形图层 / 实体 / 阴影 / TAA / SSAO / 自动画质配置自动恢复，页面自挂图元 / tileset / 高斯 / 点云 / 特效 / 后处理在 `onRecover` 按 `needsRemount` 重挂；单测 `tests/renderer/contextRecover.spec.ts`、`tests/core/viewerRecover.spec.ts`，e2e 场景 `device-lost-recover` 与页面 `public/examples/device-lost.html`。
- **外部采用材料（W3）**：迁移指南 `docs/guides/migration-from-cesium.md`（第 16 篇指南）、英文 `README.en.md`、Sandcastle 式 `public/examples/playground.html`（仅 dev server）、文档站 `scripts/build-docs-site.mjs` + `.github/workflows/pages.yml`、镜像同步 `scripts/sync-github.mjs` + `.github/workflows/mirror-sync.yml`、Issue Forms（`.github/ISSUE_TEMPLATE/`）。

### Changed

- `package.json` 的 `main` 从 `src/index.ts`（Node 无法加载 TS，`require` 直接失败）改为 `dist-lib/cesiumgpu.umd.js`。消费矩阵：CommonJS `require('cesiumgpu')` 走 UMD（`main` / `exports.require`）；浏览器与打包器走 `exports.import` / `module`。
- **ESM 产物改名解锁 Node 原生 `import`**：库构建的 ESM 产物由 `dist-lib/cesiumgpu.es.js` 改为 `dist-lib/cesiumgpu.es.mjs`（仓库 `package.json` 不加 `type: module`，避免影响仓库内 `.js` 文件与 UMD 经典脚本的解析语义），`package.json` 的 `module` 与 `exports["."].import` 同步指向 `.mjs`，`types` 与 `require` 通道（`dist-lib/cesiumgpu.umd.js`）不变。Node ≥ 20 可直接 `import 'cesiumgpu'` 导入符号（模块顶层无 DOM 硬依赖；实际 WebGPU 渲染仍在浏览器环境进行）。同步更新 `vite.lib.config.ts` 产物命名、`scripts/check-pack.mjs` 必含清单、`scripts/smoke-lib-consumer.mjs`（新增 `esmNode`）与 `tests/build/` 下旧 `.es.js` 名断言。
- `CREDITS.md` 顶部新增「分发边界」节，待确认清单的 8 条未决素材逐条补充「处置」列（不删素材、不编造许可）。
- `TerrainLayer.setHeightModifier()` 返回值 `void` → `number`（本次几何变更的瓦片数；同引用 / 卸载无变化返回 0）。
- `SampledProperty.getValue()` 先校验 `time` 参数（类型 / 有限性）再检查空样本，错误信息更准确；`KML` 重复 placemark id 后缀从 `-1` 起递增并避让已有 id。
- `Scene.destroy()` 拆为 `_releaseGpu()` + CPU 收尾（行为与顺序不变），`Globe` / `ImageryLayer` / `ImageryLayerCollection` / `ShadowMap` 新增 `disposeGpu()` 供 `recover()` 复用。
- `README.md` 主题指南数 8 → 16 篇（含新增 PBR 与迁移指南）、示例端口 3001 → 3000（与 `vite.config.ts` 一致）、浏览器支持矩阵更新，并新增「许可证」段；`docs/guides/README.md` 补 ADR 0006 索引与端口修正。

### Fixed

- `JulianDate` 重写为与 Cesium 兼容的 noon-based 日数约定（`dayNumber` = 当天正午 JDN、`secondsOfDay` 从正午计，午夜 = 43200）：修 `fromDate()` 1/2 月 off-by-one、保留毫秒、非法 Date 抛错；新增 `fromIso8601` / `toIso8601` 等 ISO 辅助与 `SECONDS_PER_DAY`。
- `B3dmDecoder` 按 3D Tiles 官方规范解析 b3dm 头（版本 2+ 的 `byteLength` 位于偏移 8），并自动兼容仓库旧样例的非规范布局。

### Security

- 漏洞报告渠道见 `SECURITY.md`（GitHub 私有安全公告首选、gitee issue 概要兜底；维护者联系邮箱待所有者补充）。
