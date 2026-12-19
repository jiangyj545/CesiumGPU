# CesiumGPU 指南（Guides）

按推荐阅读顺序排列。全部示例代码与 `src/` 源码签名一致；坐标约定统一为「归一化 ECEF（地球半径 = 1）」，详见[引擎架构](./architecture.md)第 4 节。

## 目录

| # | 指南 | 一句话简介 |
|---|---|---|
| 1 | [快速开始（Quick Start）](./quick-start.md) | 从零到可拖拽地球：Viewer 生命周期、相机、底图、实体、拾取的最小闭环 |
| 2 | [影像瓦片体系（Imagery）](./imagery.md) | `ImageryProvider` 抽象、XYZ / WMTS / TMS / ArcGIS / Bing 数据源、图层栈与 Web Mercator 瓦片坐标 |
| 3 | [Entity 数据模型（Entities）](./entities.md) | 声明式实体（点/线/面/标注 + wall/corridor/rectangle/ellipsoid/box/billboard）、时间体系（Clock/TimeInterval/SampledProperty/availability）、`EntityCollection`、GeoJSON / CZML / KML 加载 |
| 4 | [交互三件套（Interaction）](./interaction.md) | `ScreenSpaceEventHandler` 事件全表、`DrawHandler` 球面绘制、GPU 拾取 |
| 5 | [空间量测（Analysis）](./analysis.md) | `Measure` 距离/面积/高度纯计算、`MeasureCollection` 结果管理、绘制+量测组合 |
| 6 | [相机与飞行（Camera）](./camera.md) | heading/pitch 语义、`setView`/`flyTo`、防穿地飞行轨迹、Spline 路径漫游 |
| 7 | [特效系统（Effects）](./effects.md) | `IPass`/`EffectManager`、动态墙/扫描/粒子/天气、自定义特效 pass 与 unlit 管线 |
| 8 | [引擎架构（Architecture）](./architecture.md) | 4-pass 延迟渲染管线、目录结构、归一化 ECEF 坐标系约定、ADR 索引 |
| 9 | [地形与贴地（Terrain）](./terrain.md) | `TerrainProvider` 双格式（quantized-mesh/Terrarium）、`sampleHeight` 采样、拾取/量测/几何贴地 |
| 10 | [3DTiles 瓦片（3DTiles）](./3dtiles.md) | `Tileset3D` 树调度、b3dm/glb/pnts/i3dm/cmpt 分派与隐式瓦片、b3dm RTC_CENTER 与头布局兼容、glTF 压缩资产（Draco/meshopt/sparse）、tileset metadata 只读解析与 Cesium ion 资源（`IonResource`） |
| 11 | [时域抗锯齿（TAA）](./taa.md) | `scene.taa`：抖动 + 历史加权 + 邻域裁剪，参数表 / 调试视图 / 栈序与已知限制 |
| 12 | [级联阴影（Shadows）](./shadows.md) | `scene.shadow`：3 级联 CSSM、世界单位偏置、3×3 PCF / PCSS 软阴影，参数表 / 精度说明 / 已知限制 |
| 13 | [3D 高斯泼溅（Splat）](./splat.md) | `SplatModel` / `scene.splats`：SPZ / PLY 加载、站点摆放、GPU 投影排序绘制、参数与已知限制 |
| 14 | [场景就绪信号（Readiness）](./readiness.md) | `scene.whenReady()`：影像 / 地形 / 瓦片集 / TAA 的就绪判据、按需渲染泵帧、超时与停滞 |
| 15 | [PBR 材质与色彩管线（PBR）](./pbr.md) | `shadingModel:'pbr'` / `scene.pbr`：G-Buffer 材质通道、GGX + 解析 IBL、统一线性 HDR（修地表二次 gamma）、glTF 贴图 / 切线规则与已知限制 |
| 16 | [从 CesiumJS 迁移（Migration）](./migration-from-cesium.md) | 同名 API、改名对照（`Cesium3DTileset`→`Tileset3D` 等）、缺失能力清单、归一化 ECEF 与生命周期差异 |

## 其他文档

- **API 参考** — [docs/api/index.html](../api/index.html)（由 `npm run docs:api` 从 `src/index.ts` 生成）
- **设计决策（ADR）** — [docs/decisions/](../decisions/)：瓦片纹理池（0001）、GPU 拾取回读（0002）、compute 粒子（0003）、地形 Provider 双格式（0004）、影像破洞系统性修复（0005）、真机 GPU 模型可见性（0006）
- **文档一致性检查** — `node scripts/docs-check.mjs`（缺省仅提示；`--strict` 有问题退 1）：相对链接与标题锚点、`npm run` 脚本名、`cesiumgpu` 导入符号、仓库路径引用

## 示例

`public/examples/` 提供可运行页面（`npm run dev` 后访问 `http://localhost:3000/examples/`）：

| 页面 | 对应指南 |
|---|---|
| [welcome.html](http://localhost:3000/examples/welcome.html) | 引擎能力总览 |
| [01_imagery.html](http://localhost:3000/examples/01_imagery.html) | 影像瓦片体系 |
| [02_camera.html](http://localhost:3000/examples/02_camera.html) | 相机与飞行 |
| [94_tileset3d.html](http://localhost:3000/examples/94_tileset3d.html) | 3DTiles 瓦片（树调度 / b3dm LOD） |
| [03_geojson.html](http://localhost:3000/examples/03_geojson.html) | Entity / GeoJSON |
| [04_geometry.html](http://localhost:3000/examples/04_geometry.html) | 几何与图元 |
| [05_draw.html](http://localhost:3000/examples/05_draw.html) | 绘制与量测 |
| [14_terrain.html](http://localhost:3000/examples/14_terrain.html) | 地形与贴地 |
| [134_taa.html](http://localhost:3000/examples/134_taa.html) | 时域抗锯齿（T/R/D 快捷键开面板 / 复位 / 调试视图） |
| [135_shadow.html](http://localhost:3000/examples/135_shadow.html) | 级联阴影（S / F 快捷键开关阴影 / 切滤波，`window.__shadow` 远程驱动机位与太阳） |
| [136_gaussianSplatting.html](http://localhost:3000/examples/136_gaussianSplatting.html) | 3D 高斯泼溅（`?taa=1` / `?hdr=1` / `?tm=none` / `?hidden=1`，`window.__splat`） |
| [138_pbrMaterials.html](http://localhost:3000/examples/138_pbrMaterials.html) | PBR 材质（PBR/Legacy 切换、`window.__pbr` 探针） |
