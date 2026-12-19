# 更新日志

本项目**尚未在 npm 首次发布**：`0.1.0` 是首个发布版本的预留版本号，`[Unreleased]` 中的条目将随首次发布一并对外；真正发布时由 owner 按 [docs/releasing.md](docs/releasing.md) 把 `[Unreleased]` 改为带实际发布日期的 `[0.1.0]` 段。格式遵循 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循语义化版本（SemVer）。

<!-- 版本对比链接占位：首次发布打 tag v0.1.0 后补充（本仓库此前无 tag）；发布步骤见 docs/releasing.md -->

## [Unreleased]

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
