# 更新日志

本项目**尚未在 npm 首次发布**：`0.1.0` 是首个发布版本的预留版本号，`[Unreleased]` 中的条目将随首次发布一并对外。格式遵循 [Keep a Changelog 1.1.0](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循语义化版本（SemVer）。

<!-- 版本对比链接占位：首次发布打 tag v0.1.0 后补充（本仓库此前无 tag） -->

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

### Changed

- `package.json` 的 `main` 从 `src/index.ts`（Node 无法加载 TS，`require` 直接失败）改为 `dist-lib/cesiumgpu.umd.js`；`module` / `types` / `exports` 入口路径不变。已知限制：Node 原生 `import 'cesiumgpu'` 本版仍不支持（`.js` 无 `type` 字段会被按 CJS 解析），Node 消费走 `require` 通道（UMD），浏览器与打包器消费走 `exports.import` / `module`。
- `CREDITS.md` 顶部新增「分发边界」节，待确认清单的 8 条未决素材逐条补充「处置」列（不删素材、不编造许可）。
- `README.md` 主题指南数 8 → 15 篇（含新增 PBR 指南）、示例端口 3001 → 3000（与 `vite.config.ts` 一致）、浏览器支持矩阵更新，并新增「许可证」段；`docs/guides/README.md` 补 ADR 0006 索引与端口修正。

### Fixed

- `B3dmDecoder` 按 3D Tiles 官方规范解析 b3dm 头（版本 2+ 的 `byteLength` 位于偏移 8），并自动兼容仓库旧样例的非规范布局。

### Security

- 漏洞报告渠道见 `SECURITY.md`（GitHub 私有安全公告首选、gitee issue 概要兜底；维护者联系邮箱待所有者补充）。
