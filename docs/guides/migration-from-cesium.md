# 从 CesiumJS 迁移（Migration from CesiumJS）

本指南面向已有 CesiumJS 应用的开发者：哪些 API 同名可用、哪些改了名字、哪些能力目前没有，
以及迁移前必须知道的坐标与生命周期差异。

> **口径声明**：本文对照表由 `scripts/api-surface/baseline.json`（2026-12-19，1819 个导出）
> 与 CesiumJS 1.148.1 常用 API **静态核对**得出，**未做逐 API 运行时对拍**。数据源类能力
> （CZML / KML / 时间属性 / 各影像 Provider）均为**子集实现**，支持范围以对应指南与加载时返回的
> `warnings` 为准。CesiumGPU 是仿 Cesium API 的独立实现，不是 CesiumJS 的 drop-in 替换。

## 目录

1. [先看三件事](#0-先看三件事)
2. [同名可用（直接替换 import）](#1-同名可用直接替换-import)
3. [改名与等价对照](#2-改名与等价对照)
4. [缺失与不兼容清单](#3-缺失与不兼容清单)
5. [最小对照示例](#4-最小对照示例)
6. [迁移检查清单](#5-迁移检查清单)
7. [口径声明](#6-口径声明)

---

## 0. 先看三件事

### 0.1 纯 WebGPU，无 WebGL2 回退

CesiumGPU 是纯 WebGPU 引擎，不提供 WebGL2 降级路径。需要支持 WebGPU 的浏览器（Chrome / Edge 113+
实测；Firefox 141+、Safari 26+ 为文档口径），且必须在 HTTPS 或 `localhost` 安全上下文运行。
WebGPU 不可用时 `Viewer.isWebGPUSupported()` 返回 `false`，`viewer.initialize()` 以
`WebGPUInitError`（带 `code`）reject。

### 0.2 坐标约定：归一化 ECEF

CesiumJS 全链路使用**米制 ECEF**；CesiumGPU 内部使用**归一化 ECEF（地球赤道半径 = 1.0，
1 单位 = 6378137 m）**，详见[引擎架构指南](./architecture.md)第 4 节。迁移时注意：

- `Cartesian3.fromDegrees(lon, lat, height)` 在两边都返回**米制** ECEF；
- 相机 `setView` / `flyTo` 的 `destination` 接受米制 `Cartesian3` 或 `{ lon, lat, height }` 字面量（内部换算）；
- `Entity` 的 `position` / 几何 `positions` 必须是**归一化** ECEF，需手动除以地球半径（见 §4 示例）；
- 3D Tiles 瓦片内容与地形网格由引擎内部换算，与相机保持同系；
- 其他长度量（如多边形 `height`、模型 `scale`）同样以归一化单位或按 `Camera.EARTH_SCALE` 换算。

### 0.3 生命周期：initialize / whenReady / recover

- `const viewer = new Viewer('cesiumContainer'); await viewer.initialize();` —— 必须 `await`，
  初始化完成前访问场景资源会得到空引用；
- 首屏就绪用 `await viewer.scene.whenReady({ timeoutMs: 20000 })`（永不 reject），替代固定 `sleep`，
  详见[场景就绪信号指南](./readiness.md)；
- 运行时设备丢失（`device.lost`）会停止渲染并回调 `Viewer.onDeviceLost`：页面可在回调里
  `viewer.destroy()` 后重建（无状态页面的首选），或调用 `viewer.recover()` 原地重建设备——
  相机 / 光照 / 影像与地形图层 / 实体自动恢复（`RecoverReport.recovered`）；页面自挂的
  `primitives` / `Tileset3D` / 高斯 / 点云 / 特效 / 后处理需在 `Viewer.onRecover` 中按
  `RecoverReport.needsRemount` 重挂（示例页 `public/examples/device-lost.html`）。

---

## 1. 同名可用（直接替换 import）

下列符号在 CesiumGPU 的导出基线中**同名存在**，可直接 `import { … } from 'cesiumgpu'`。
语义一致或接近的场景可沿用原代码，细节以对应指南为准。

| 类别 | 同名符号 | 说明 |
|---|---|---|
| 核心对象 | `Viewer`、`Scene`、`Camera`、`Clock`、`JulianDate`、`Ellipsoid`、`Color`、`Entity`、`EntityCollection`、`CallbackProperty` | 生命周期见 §0.3 |
| 数学 | `Cartesian2`、`Cartesian3`、`Cartesian4`、`Cartographic`、`Matrix4`、`Quaternion`、`CesiumMath`、`Transforms`、`BoundingSphere`、`HeadingPitchRange`、`HeadingPitchRoll` | `Cesium.Math` 改为顶层 `CesiumMath`（见 §2） |
| 数据源 | `GeoJsonDataSource`、`CzmlDataSource`、`KmlDataSource` | 均为子集实现；CZML / KML 的支持项与告警见 [Entities 指南](./entities.md) |
| 时间 | `Clock`、`JulianDate`、`TimeInterval`、`TimeIntervalCollection`、`SampledProperty`、`ConstantProperty`、`CallbackProperty` | `scene.clock` 缺省不绑定；`SampledProperty` 在采样区间外取端点样本（CesiumJS 返回 undefined），`getValue(number)` 为相对首样本的秒数 |
| 3D Tiles 元数据 | `readTilesetMetadata`、`parseMetadataSchema`、`parsePropertyTable`、`IonResource` | 只读解析 `3DTILES_metadata`；`IonResource.fromAssetId` 解析 Cesium ion 端点（自备 token），见 [3DTiles 指南](./3dtiles.md) |
| 影像 | `ImageryLayer`、`ImageryLayerCollection`、`ImageryProvider`、`TmsImageryProvider`、`ArcGisMapServerImageryProvider`、`BingMapsImageryProvider` | 图层栈在 `viewer.globe.layers`（见 §2）；后三者用 `fromUrl` / `fromApiKey` 异步工厂，见 [Imagery 指南](./imagery.md) |
| 地形 | `TerrainProvider`、`sampleTerrain`、`sampleTerrainMostDetailed` | 见 [Terrain 指南](./terrain.md) |
| 交互 | `ScreenSpaceEventHandler`、`ScreenSpaceEventType`、`ScreenSpacePosition`、`SceneTransforms`、`DrawHandler` | GPU 拾取返回 `PickResult`，见 [Interaction 指南](./interaction.md) |
| 量测 | `Measure`、`MeasureCollection` | 见 [Analysis 指南](./analysis.md) |
| 模型与图元 | `Model`、`Primitive`、`Cesium3DTileFeature`、`ParticleSystem`、`PolygonHierarchy` | `Cesium3DTileFeature` 经 `PickResult.feature` 取得；见 [PBR 指南](./pbr.md) |
| Entity 图元 | `PointGraphics`、`PolylineGraphics`、`PolygonGraphics`、`LabelGraphics`、`CylinderGraphics`、`PathGraphics`、`WallGraphics`、`CorridorGraphics`、`RectangleGraphics`、`EllipsoidGraphics`、`BoxGraphics`、`BillboardGraphics` | Entity 支持 point / polyline / polygon / label / model / path / cylinder / wall / corridor / rectangle / ellipsoid / box / billboard 十三类，见 [Entities 指南](./entities.md) |
| 相机 | `Camera`、`CameraFlightPath` | 方法见 [Camera 指南](./camera.md) |

## 2. 改名与等价对照

| CesiumJS | CesiumGPU | 说明 |
|---|---|---|
| `Cesium3DTileset` / `Cesium3DTileset.fromUrl` | `Tileset3D`（`new Tileset3D({ url, scene, … })`） | 就绪用 `await tileset.ready()`，每帧在 `viewer.preRender` 里调用 `tileset.update(viewer.camera, viewer.canvas.height)`，见 [3DTiles 指南](./3dtiles.md) |
| `UrlTemplateImageryProvider` | `XyzImageryProvider` | URL 占位符 `{z}/{x}/{y}/{s}`；内建 `osm()`、`tianditu()` 预设，见 [Imagery 指南](./imagery.md) |
| `OpenStreetMapImageryProvider` | `XyzImageryProvider.osm()` | 快捷预设 |
| `WebMapServiceImageryProvider` | `WmsImageryProvider` | 支持 WMS 1.1.1 / 1.3.0 轴序 |
| `WebMapTileServiceImageryProvider` | `WmtsImageryProvider` | KVP / REST 模板 |
| 多层复合影像源 | `CompositeImageryProvider` | 单瓦片叠加多层来源 |
| `SingleTileImageryProvider` | `viewer.globe.loadImageryFromUrl(url)` | 整球单图贴地 |
| `CesiumTerrainProvider` | `LocalQuantizedMeshProvider` | 本地 quantized-mesh 服务（**不是** Cesium ion） |
| `ArcGISTiledElevationTerrainProvider` | `LercTerrainProvider` | ArcGIS Terrain3D LERC1 解码 |
| `createWorldTerrainAsync` / `createWorldImageryAsync` | 无直接等价 | 引擎不内置 ion 默认 token，也没有 ion 影像 / 地形 provider；用 `TerrariumProvider`、`LocalQuantizedMeshProvider` 或自备服务 |
| `TileMapServiceImageryProvider` | `TmsImageryProvider.fromUrl(url)` | 读取 `tilemapresource.xml`；TMS 的 y 轴原点在南，引擎内部用 `flipTmsY` 换算 |
| `ArcGisMapServerImageryProvider` / `BingMapsImageryProvider` | 同名（`fromUrl` / `fromApiKey` 异步工厂） | Bing 需自备 API key，引擎不内置 |
| `IonResource.fromAssetId` / `Cesium3DTileset.fromIonAssetId` | `IonResource.fromAssetId(id, { accessToken })` → `toTilesetOptions()` → `new Tileset3D(...)` | 只解析端点与鉴权头（日志脱敏 token） |
| `viewer.imageryLayers` | `viewer.globe.layers` | `ImageryLayerCollection`：`addImageryProvider(...)` / `raiseToTop` / `remove` |
| `viewer.terrainProvider = p` | `viewer.globe.setTerrainProvider(p)` | `globe.terrainLayer` 为只读 getter，见 [Terrain 指南](./terrain.md) |
| `Cesium.Math` | `CesiumMath` | 顶层导出，无 `Cesium.*` 命名空间对象 |
| `viewer.scene.shadowMap` | `viewer.scene.shadow` | `ShadowMap`：3 级联 CSM、PCF / PCSS，见 [Shadows 指南](./shadows.md) |
| `PostProcessStage` 等后处理 | `scene.postProcess`（`PostProcessManager` / `PostProcessConfig`） | 见 [Effects 指南](./effects.md) 与 [Architecture 指南](./architecture.md) |
| glTF 模型（`Cesium.Model.fromGltfAsync`） | `Model.fromGltfAsync({ url, scene, modelMatrix, … })` | `shadingModel: 'pbr'` 开启 PBR，见 [PBR 指南](./pbr.md) |
| 3D 高斯泼溅（CesiumJS 1.130+ 实验能力） | `SplatModel` / `SplatLayer` | SPZ / PLY，GPU 投影与排序，见 [Splat 指南](./splat.md) |
| `Entity.wall`（`WallGraphics`） | 同名 `wall` graphics（`WallGeometry`） | 按位置与高度生成几何墙；带上涌流光效果的「动态墙」是特效 `DynamicWall`，见 [Entities 指南](./entities.md) 与 [Effects 指南](./effects.md) |
| Google Photorealistic 3D Tiles | `GoogleTiles3D` | 需自备访问凭据 |
| 倾斜摄影 OSGB（CesiumJS 需先转 3DTiles） | `OsgbTileset` | OSGB 直读（扩展能力） |
| 设备丢失后重建页面 | `Viewer.onDeviceLost` / `Viewer.recover()` | 见 §0.3 |

## 3. 缺失与不兼容清单

| 能力 | 现状（以当前导出基线为准） | 替代 / 说明 |
|---|---|---|
| Cesium ion 默认 token、`IonImageryProvider`、`createWorldImageryAsync` / `createWorldTerrainAsync` | 不内置默认 token，无 ion 影像 / 地形 provider 封装 | `IonResource.fromAssetId(id, { accessToken })` 只解析 3D Tiles 端点；影像 / 地形用 `TerrariumProvider` / `LocalQuantizedMeshProvider` 或自备服务 |
| CZML（`CzmlDataSource`） | 支持子集（静态 / 采样位置、路径、折线、点、标注、模型、时钟区间等） | 不支持的属性写入 `warnings`，不中断加载；详见 [Entities 指南](./entities.md) |
| KML（`KmlDataSource`） | 支持子集（Placemark 的 Point / LineString / Polygon / MultiGeometry、样式、altitudeMode） | 同上 |
| 时间属性体系 | 已有 `SampledProperty`（linear / lagrange / hermite）、`TimeInterval` / `TimeIntervalCollection`、`ConstantProperty`、`CallbackProperty`、`entity.availability`、`scene.clock` | 无 `CompositeProperty` / `ReferenceProperty` / `PositionPropertyArray` / `Spline` 等 |
| 部分 `*Graphics` | 已有 13 类：point / polyline / polygon / label / model / path / cylinder / wall / corridor / rectangle / ellipsoid / box / billboard | 缺 `PolylineVolumeGraphics` 等长尾类型，以 [Entities 指南](./entities.md) 为准 |
| 影像源 | 已有 XYZ / WMS / WMTS（含 GetCapabilities 自动协商）/ TMS / ArcGIS MapServer / Bing Maps / 单图 / 复合 | 无 Mapbox、无 ion 影像；Bing 需自备 key |
| 3D Tiles metadata（`3DTILES_metadata`） | 只读解析（schema / 内联 / propertyTable） | 不参与样式表达式与拾取属性注入，见 [3DTiles 指南](./3dtiles.md) |
| WebGL2 回退 | 不提供 | 仅支持 WebGPU 的浏览器，见 §0.1 |
| `Viewer` 构造即用（无需 initialize） | 不兼容 | 必须 `await viewer.initialize()`，见 §0.3 |
| 米制 ECEF 直接喂给 Entity | 不兼容 | Entity / 几何需归一化 ECEF，见 §0.2 |

## 4. 最小对照示例

CesiumJS 侧：

```typescript
import * as Cesium from 'cesium';

const viewer = new Cesium.Viewer('cesiumContainer');
viewer.camera.flyTo({ destination: Cesium.Cartesian3.fromDegrees(116.4, 39.9, 20_000_000), duration: 3 });
viewer.imageryLayers.addImageryProvider(
  new Cesium.UrlTemplateImageryProvider({ url: 'https://tile.example/{z}/{x}/{y}.png' }),
);
viewer.entities.add({
  polyline: {
    positions: [Cesium.Cartesian3.fromDegrees(116.4, 39.9, 0), Cesium.Cartesian3.fromDegrees(113.3, 23.1, 0)],
    width: 3,
    material: Cesium.Color.RED,
  },
});
```

CesiumGPU 侧：

```typescript
import { Viewer, Cartesian3, XyzImageryProvider, Entity, Color } from 'cesiumgpu';

const viewer = new Viewer('cesiumContainer');
await viewer.initialize();                                   // 必须 await
viewer.camera.flyTo({ destination: Cartesian3.fromDegrees(116.4, 39.9, 20_000_000), duration: 3 });
viewer.globe.layers.addImageryProvider(
  new XyzImageryProvider({ url: 'https://tile.example/{z}/{x}/{y}.png' }),
);
const toUnit = (lon: number, lat: number) => {               // Entity 坐标 = 归一化 ECEF
  const d = Cartesian3.normalize(Cartesian3.fromDegrees(lon, lat, 0), new Cartesian3());
  return new Cartesian3(d.x, d.y, d.z);
};
viewer.scene.entities.add(new Entity({
  polyline: { positions: [toUnit(116.4, 39.9), toUnit(113.3, 23.1)], width: 3, color: Color.RED },
}));
```

完整可运行版本与 Vite 配置见[快速开始指南](./quick-start.md)。

## 5. 迁移检查清单

- [ ] 工程接入 Vite 与 WGSL 内联插件（见[快速开始 · Vite 配置](./quick-start.md)）；
- [ ] `viewer.initialize()` 加 `await`，首屏判稳改用 `scene.whenReady()`；
- [ ] 坐标：Entity / 几何改归一化 ECEF；相机 `destination` 米制 `Cartesian3` 或字面量；
- [ ] provider 与挂载点替换：`viewer.globe.layers`、`viewer.globe.setTerrainProvider(...)`；
- [ ] 3DTiles：`Tileset3D` + 每帧 `tileset.update(...)`；
- [ ] CZML / KML 加载后检查返回的 `warnings`，逐条确认丢弃的属性可接受；
- [ ] 设备丢失处理：`onDeviceLost` 里选择 destroy 后重建，或 `recover()` + `onRecover` 按 `needsRemount` 重挂；
- [ ] 删除 Cesium ion / WebGL2 回退相关代码；
- [ ] 用示例页或 `whenReady` 复核首屏与交互（不以口头结论收尾）。

## 6. 口径声明

- 本文为**静态核对**（`scripts/api-surface/baseline.json`，2026-12-19，1819 个导出；
  CesiumJS 参照版本 1.148.1），未在运行时逐 API 对拍；同名不代表签名与行为逐项一致。
- 数据源类能力（CZML / KML / 时间属性 / 影像 Provider）为子集实现，逐 API 的签名与行为差异
  以对应指南与源码注释为准。
- 相关背景评估与性能实测见仓库内 `docs/perf/` 报告与系统评估记录（不随本文更新）。
