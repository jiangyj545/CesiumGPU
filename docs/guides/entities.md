# Entity 数据模型（Entities）

Entity 是 CesiumGPU 的地理数据抽象层，语义对齐 Cesium 的 `Entity` 子集：一个 Entity 描述"一个地理位置上的一组图形"（点 / 折线 / 面 / 标注），由 `EntityCollection` 集中管理、`EntityVisualizer` 负责翻译成 GPU 图元。

数据流总览：

```
GeoJSON 文件 ──load──▶ GeoJsonDataSource ──▶ EntityCollection（viewer.scene.entities）
                                                 │
                                                 ▼
                                          EntityVisualizer（Scene 内部创建）
                             ┌───────────────────┴───────────────────┐
                    polygon / polyline                          point / label
                    （世界空间图元）                            （屏幕空间公告板）
                             │                                       │
                  不透明 → G-Buffer Pass                     Overlay Pass
                  半透明 → WBOIT Transparent Pass            （billboard 绘制）
```

---

## 目录

1. [Entity 模型](#1-entity-模型)
2. [坐标约定：归一化 ECEF](#2-坐标约定归一化-ecef)
3. [四种图形（Graphics）](#3-四种图形graphics)
4. [EntityCollection 与响应式](#4-entitycollection-与响应式)
5. [GeoJSON 加载](#5-geojson-加载)
6. [EntityVisualizer 渲染路径](#6-entityvisualizer-渲染路径)
7. [性能与最佳实践](#7-性能与最佳实践)
8. [动态 Property（CallbackProperty）与 model / path（P0）](#8-动态-propertycallbackproperty与-model--pathp0)

---

## 1. Entity 模型

```typescript
import { Entity } from '../src/index';

export interface EntityOptions {
  id?: string;              // 缺省自动生成 RFC4122 v4 uuid
  name?: string;
  show?: boolean;
  showPointOnTop?: boolean; // 同时有 point 与其他图形时，点是否盖在最上
  position?: Cartesian3;    // 归一化 ECEF（点/标注锚点）
  point?: PointGraphics;
  polyline?: PolylineGraphics;
  polygon?: PolygonGraphics;
  label?: LabelGraphics;
}

const entity = new Entity({ name: '北京站' });
entity.id;    // 读取（构造时确定）
```

一个 Entity 的图形属性是**可写属性**——重新赋值会触发 `definitionChanged` 事件，EntityVisualizer 收到后自动重建该实体的 GPU 图元：

```typescript
entity.polygon = { hierarchy: { positions: [/* ... */] }, height: 0.001, color: Color.RED };
```

---

## 2. 坐标约定：归一化 ECEF

**引擎世界空间 = 归一化 ECEF**：地球赤道半径 = 1.0（1 单位 = `EARTH_SCALE` = 6 378 137 米）。

`Cartesian3.fromDegrees(lon, lat, h)` 返回的是**米制** ECEF（模长 ≈ 6.37e6），直接赋给实体会被画到"无限远处"。必须归一化：

```typescript
import { Cartesian3 } from '../src/index';

// lon/lat(度) + 高度(米) → 归一化 ECEF
// 约定与 GeoJsonDataSource 一致：单位径向方向 × (1 + height / EARTH_RADIUS)
function lonLat(lon: number, lat: number, heightMetres = 0): Cartesian3 {
  const dir = Cartesian3.normalize(Cartesian3.fromDegrees(lon, lat, 0), new Cartesian3());
  const scale = 1 + heightMetres / Cartesian3.EARTH_RADIUS;
  return new Cartesian3(dir.x * scale, dir.y * scale, dir.z * scale);
}

lonLat(116.4, 39.9);            // 地表点（模长 = 1）
lonLat(116.4, 39.9, 1000);      // 海拔 1 km
```

> `GeoJsonDataSource.load` 会**自动做这个换算**；手写 Entity 时才需要上述帮助函数。

面的 `height` 同样是归一化单位（不是米）：

```typescript
height: 3000 / Cartesian3.EARTH_RADIUS   // 抬升 3 km
```

---

## 3. 四种图形（Graphics）

### PointGraphics — 屏幕空间点

```typescript
export interface PointGraphics {
  color?: Color;
  pixelSize?: number;   // 屏幕像素直径；渲染层换算为世界单位
}
```

### PolylineGraphics — 折线

```typescript
export interface PolylineGraphics {
  positions?: Cartesian3[];  // 归一化 ECEF，≥ 2 个点
  width?: number;            // 像素宽（屏幕空间恒定，见下方说明）
  color?: Color;
}
```

> 折线为**屏幕空间恒定像素宽**（CesiumJS 语义）：`PolylineGeometry` 以 `screenSpaceWidth` 模式输出中心线 + 侧向向量，透明管线（`TransparentShader` 顶点着色器）按 `width × dpr / 2` 设备像素在投影后展开——任意相机距离下线宽恒为 `width` CSS 像素。

### PolygonGraphics — 多边形

```typescript
export interface PolygonGraphics {
  hierarchy?: PolygonHierarchy;
  height?: number;    // 归一化抬升（1 = 地球半径）；用于挤出/贴地判断
  color?: Color;
}

export interface PolygonHierarchy {
  positions: Cartesian3[];   // 外环，≥ 3 个点，不需要重复首尾点
  holes?: Cartesian3[][];    // 内环（洞）
}
```

### LabelGraphics — 标注

```typescript
export interface LabelGraphics {
  text?: string;
  font?: string;
  fillColor?: Color;
  show?: boolean;
}
```

### 组合示例

```typescript
const entities = viewer.scene.entities;

entities.add(new Entity({
  id: 'terminal-pek',
  name: '首都机场',
  position: lonLat(116.6, 40.08),
  point:   { color: Color.LIME, pixelSize: 10 },
  label:   { text: 'PEK', font: '16px sans-serif', fillColor: Color.WHITE },
}));
```

---

## 4. EntityCollection 与响应式

```typescript
class EntityCollection {
  /** 添加实体；id 冲突时抛错。返回加入的实体。 */
  add(entityOrOptions: Entity | EntityOptions): Entity;
  /** 移除实体，返回是否找到并移除。 */
  remove(entity: Entity): boolean;
  /** 清空。以单次 collectionChanged 通知全部移除。 */
  removeAll(): void;
  /** 按 id 查询，不存在返回 undefined。 */
  getById(id: string): Entity | undefined;

  /** 实体数量。 */
  get length(): number;
  /** 增删时触发，监听器收到 (added, removed, moved) 三个数组。 */
  readonly collectionChanged: Event;
}

class Event<Args extends unknown[] = unknown[]> {
  get numberOfListeners(): number;
  addListener(listener: (...args: Args) => void): void;
  removeListener(listener: (...args: Args) => void): void;
  raiseEvent(...args: Args): void;
}
```

监听集合变化（数据绑定的基础）：

```typescript
const { collectionChanged } = viewer.scene.entities;

collectionChanged.addListener((added, removed, moved) => {
  console.log(`+${added.length} -${removed.length} ~${moved.length}`);
});
```

监听单个实体变化：

```typescript
entity.definitionChanged.addListener((e, propertyName) => {
  console.log(`${e.id} 的 ${propertyName} 被重新赋值`);
});
```

---

## 5. GeoJSON 加载

`GeoJsonDataSource` 一次加载整个 FeatureCollection，自动换算坐标并生成实体：

```typescript
class GeoJsonDataSource {
  constructor(name: string);
  get name(): string;
  get entities(): EntityCollection;

  /**
   * 从 URL 或内存对象加载。
   * 支持：Point / MultiPoint / LineString / MultiLineString /
   *       Polygon / MultiPolygon（Feature 与 FeatureCollection）
   * 所有坐标自动转为归一化 ECEF。
   */
  static load(input: string | object, options?: GeoJsonLoadOptions):
    Promise<GeoJsonDataSource>;
}

export interface GeoJsonLoadOptions {
  /** 数据源名。URL 加载时默认取文件名，否则 'GeoJSON'。 */
  name?: string;
}
```

### URL 加载

```typescript
import { GeoJsonDataSource } from '../src/index';

const ds = await GeoJsonDataSource.load('/data/china-provinces.geojson');
// 载入后把实体并入场景集合
ds.entities;
// GeoJsonDataSource 自带 entities 集合，可直接遍历其内容并入 scene
```

### 内存对象加载

```typescript
const ds = await GeoJsonDataSource.load({
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      properties: { name: '样例区' },
      geometry: {
        type: 'Polygon',
        coordinates: [[[116, 39], [117, 39], [117, 40], [116, 40], [116, 39]]],
      },
    },
  ],
});
```

### 每要素样式（properties.style）

Feature 的 `properties.style` 成员会被读作**逐要素样式覆盖**，字段映射到对应 Graphics 属性：

```json
{
  "type": "Feature",
  "properties": {
    "name": "京广线",
    "style": { "color": "#ff4040", "width": 3 }
  },
  "geometry": {
    "type": "LineString",
    "coordinates": [[116.4, 39.9], [113.3, 23.1]]
  }
}
```

> GeoJSON 坐标是 `[lon, lat, height?]`（度/米）。加载器内部执行与第 2 节相同的归一化，面的 `height` 取环上首个位置的高度。

---

## 6. EntityVisualizer 渲染路径

`EntityVisualizer` 由 `Scene` 在初始化时**内部创建**（业务层一般不直接实例化）：

```typescript
// Scene.initialize() 内部
this._entityVisualizer = new EntityVisualizer(this._context, this.entities, this);
```

其宿主接口（`EntityVisualizerHost`）由 `Scene` 结构化满足：

```typescript
export interface EntityVisualizerHost {
  readonly primitives: PrimitiveCollection;
  /** 不透明图元走 G-Buffer 路径。 */
  addPrimitive(primitive: Primitive): void;
  /** 半透明图元走 WBOIT 透明路径。 */
  addTransparentPrimitive(primitive: Primitive): void;
}
```

### G-Buffer vs Overlay：谁走哪条路

| 图形 | 渲染路径 | 说明 |
|---|---|---|
| polygon / polyline（不透明） | **G-Buffer Pass** | 写入 Albedo/Normal/WorldPos，参与延迟光照，**可被 GPU 拾取** |
| polygon / polyline（半透明，alpha < 1） | **WBOIT Transparent Pass** | 加权混合无序透明 |
| point / label | **Overlay Pass** | 屏幕空间 billboard，按像素尺寸绘制，不参与 G-Buffer |

判定规则：构造图元时检查颜色 alpha（或面 `height` 决定挤出/贴地），`translucent` 为真走 `addTransparentPrimitive`，否则 `addPrimitive`。

### 响应式重建

- Entity `definitionChanged` → 只重建该实体的图元；
- Entity 从集合移除 → 其图元经 `PrimitiveCollection.remove` 回收（销毁 GPU buffer）；
- `destroy()` → 释放全部图元与事件监听。

几何构建入口（内部 `_buildVisuals`）：

- `polygon.hierarchy.positions.length >= 3` → `PolygonGeometry` 挤出/贴地面片；
- `polyline.positions.length >= 2` → `PolylineGeometry` 条带。

---

## 7. 性能与最佳实践

1. **复用 id**：需要跨帧更新（如车辆轨迹）时固定 `id`；重复 `add` 同 id 会抛错——先 `getById` 判断再 `remove` + `add`，或直接改属性触发 `definitionChanged`。
2. **面优先、线其次、点最后**：面和线是世界空间图元（一次绘制、可拾取），点是屏幕空间公告板（每实例开销更高）。
3. **半透明面数量控制**：WBOIT pass 每个半透明面都是一组累加绘制，大面积半透明面（如行政区划填色）尽量合并。
4. **批量静态数据用 GeoJSON**：一次 `load` 生成实体集合，比逐帧手工 `add` 更快也更易维护。
5. **折线宽度是米级世界宽度**：全球视角下 1 px ≈ 64 m；需要"恒定屏幕宽"的引导线可考虑 Overlay 层自绘。

---

## 相关文档

- [快速开始](./quick-start.md) — Entity 最小示例
- [交互三件套](./interaction.md) — 拾取 Entity 生成的图元
- [引擎架构](./architecture.md) — G-Buffer / WBOIT / Overlay 在整条管线中的位置
- [API 参考](../api/index.html) — `Entity` / `EntityCollection` / `GeoJsonDataSource` 完整签名

## 8. 动态 Property（CallbackProperty）与 model / path（P0）

### CallbackProperty：逐帧取值的字段

`position` / `orientation` / `polyline.positions` / `label.text` 均接受**纯值或任何带 `getValue` 的 Property**（`resolveProperty` 统一解析）：

```typescript
import { CallbackProperty, Entity } from './src/index';

const position = new CallbackProperty((time) => nextDronePosition(time));
const label = new CallbackProperty(() => `高度 ${alt().toFixed(0)} m`);

viewer.scene.entities.add(new Entity({
  position,                                  // 每帧轮询
  orientation: Transforms.headingPitchRollQuaternion(pos, h, p, r),
  point: { pixelSize: 8 },
  label: { text: label },
}));
```

渲染路径：`Scene.render` 每帧调用 `EntityVisualizer.update(time)` 轮询非常量 Property——polyline 几何按采样变化重建；point / label 由 `OverlayPass` 直接消费解析值；`Camera` 侧由 `EntityTracker` / `SceneTransforms` 自行解析。`isConstant: true` 可让消费方跳过重复采样。

### Entity.model（glTF 模型）

`model: { uri, scale?, minimumPixelSize? }`：`Model.fromGltfAsync` 只加载一次，之后每帧按 `position` + `orientation` 重算世界矩阵（`composeEntityModelMatrix` = ENU × 四元数 × Y-up 修正 × scale，复用 `Model.modelMatrix` 的既有惯例）。`minimumPixelSize`（CSS px）按相机距离放大模型保证最小屏幕尺寸。

`Entity.show` 每帧写入 `Model.show`——后者是**传播属性**：setter 同步全部子图元
（opaque + translucent），异步加载期建出的图元继承当前值（CesiumJS 同语义；
真机 GPU 亚像素坍缩与 show 传播背景见 `docs/decisions/0006-real-gpu-model-visibility.md`）。

### Entity.path（轨迹线）

`path: { leadTime?, trailTime?, width?, color?, resolution? }`：过去位置进 `PathHistory` 环形缓冲并按 `trailTime` 裁剪；`leadTime` 秒的未来位置由动态 position Property 在 `now + t` 采样（`sampleLeadPositions`）；整体渲成半透明 polyline（默认黄色 2 px）。采样/裁剪均为纯函数/纯类，node 可测（`tests/scene/entityPath.spec.ts`）。

### Entity.cylinder（P1：机头锥 / 圆柱）

```typescript
import { Entity, HeadingPitchRoll, Transforms, Cartesian3 } from './src/index';

const pos = Cartesian3.fromDegrees(116.4, 39.9, 120); // 米制 ECEF → 归一化后使用
viewer.scene.entities.add(new Entity({
  position,
  orientation: Transforms.headingPitchRollQuaternion(pos, HeadingPitchRoll.fromRadians(heading, pitch, roll)),
  cylinder: { length: 2000, topRadius: 0, bottomRadius: 300, color: Color.CYAN }, // 机头方向锥
}));
```

- 轴 = 实体局部 +Z（`composeEntityFrameMatrix`，无 glTF Y-up 修正）；identity 朝向 = 直立圆柱，`topRadius: 0` = 锥尖。
- `length / topRadius / bottomRadius` 均可接 CallbackProperty：签名（`CylinderGeometry.signature`）变化才重建几何，position/orientation 每帧只更新矩阵。
- `Transforms.headingPitchRollQuaternion` 现接受 `(origin, HeadingPitchRoll)` 对象或 `(origin, heading, pitch, roll)` 数字两种形式；`Quaternion.fromHeadingPitchRoll` 已对齐 Cesium 符号约定（heading 俯视顺时针、负 pitch 把局部 +Z 倒向 +X/东）。

## 9. 标注细节（P2-4：样式 / 锚点 / 可见性 / 贴地）

```typescript
import {
  Entity, LabelStyle, HorizontalOrigin, VerticalOrigin,
  DistanceDisplayCondition, HeightReference, Color,
} from './src/index';

viewer.scene.entities.add(new Entity({
  position,
  heightReference: HeightReference.CLAMP_TO_GROUND,      // 贴地（RELATIVE_TO_GROUND = 相对地）
  point: {
    pixelSize: 8,
    verticalOrigin: VerticalOrigin.BOTTOM,
    distanceDisplayCondition: new DistanceDisplayCondition(0, 50_000), // 50 km 内显示
    disableDepthTestDistance: Number.POSITIVE_INFINITY,  // 穿深始终可见
  },
  label: {
    text: '无人机-01',
    style: LabelStyle.FILL_AND_OUTLINE,                  // FILL / OUTLINE / 组合
    outlineColor: Color.BLACK, outlineWidth: 2,
    horizontalOrigin: HorizontalOrigin.LEFT,
  },
  polyline: { positions, disableDepthTestDistance: 5_000, blendOnTop: true }, // 线穿深可见 + 压在半透明面之上
}));
```

- **LabelStyle / 描边**：OUTLINE 烘焙白描边字形 + 8 向偏移平铺（`outlineWidth` 像素），FILL_AND_OUTLINE 先描边后填充，tint 着色（OverlayPass）。
- **pixelOffset**：`pixelOffset?: Cartesian2 | [x, y]`（point/label，可接 Property）逐像素偏移，与九宫锚点叠加（`billboardScreenOffset`）。
- **锚点**：`billboardAnchorOffset(h, v, w, h)` 九宫偏移（LEFT/CENTER/RIGHT × BASELINE/BOTTOM/CENTER/TOP）；label 未显式指定时保留旧行为（点上方 + lift）。
- **DistanceDisplayCondition**：near/far 双闭区间（米），每帧按相机距离判定，超窗不渲染。point/label（OverlayPass）与 **polyline/path/cylinder**（EntityVisualizer 逐帧 prim.show 门控，可接 CallbackProperty）均支持。
- **disableDepthTestDistance**：米；距离内忽略深度遮挡（billboard 走 OverlayPass 深度 0 通道，polyline 走 TransparentPass `depthCompare:'always'` 管线）；`Infinity` = 始终可见——`Entity.showPointOnTop` 的泛化。
- **polyline.blendOnTop**（缺省 `false`）：线以本色压在所有半透明层之上。半透明通道是 WBOIT（各层按 α² 加权平均），一条 α 0.95 的线压在 α 0.5 的面填充上会被掺进约 22% 的面色（「被填充盖住」的观感）；开启后该线不进加权平均，在合成之后按普通 alpha 混合绘制，深度仍按地形 / 不透明物测试（`disableDepthTestDistance` 照常生效）。给压在半透明面（集水区 / 分区 / 格网）之上的矢量线用；**声明压顶 = 断言这条线在所有半透明层之上**（水下的线、被半透明体积包住的线不要开）。直接建 `Primitive` 时用同名构造选项 / 字段。
- **HeightReference**：entity 级 `applyHeightReference`（径向重定标，压扁系 surfaceRadius），CLAMP_TO_GROUND = 地形高，RELATIVE_TO_GROUND = 当前海拔 + 地形高；无地形层时回退椭球（h=0）。billboard（OverlayPass）与几何（EntityVisualizer）共用同一实现。

### FlowArrow 流动箭头线（P2-6）

`polyline.material = { type: 'flow', ... }`（对齐 hexapod flightManager / waypointEditor 的航线可视化；设置后该 polyline 不再走普通 ribbon 图元，改由 FlowArrow 特效渲染）：

```typescript
viewer.scene.entities.add(new Entity({
  polyline: {
    positions: route, // 静态或 CallbackProperty 动态
    width: 6,                             // 恒定屏幕 CSS 像素（CesiumJS 语义）
    material: {
      type: 'flow',
      color: [0, 1, 1, 0.25],           // 半透明底线（hexapod 青色航线）
      arrowColor: [0, 1, 1, 0.95],      // 箭头
      speed: 1 / 3,                       // 周期/秒（hexapod duration=3 s）
      // repeatCount: 60,                 // 整条线箭头数（默认自适应）
    },
  },
}));
```

- **repeatCount**：hexapod `FlowArrowMaterialProperty` 对齐语义——**整条线上的箭头数**（≥1）；默认自适应 `max(1, round(线长_m / 100))`，即约每 100 m 一支箭头。`gap`（每归一化弧长单位的箭头数）保留为高级覆盖项，优先级高于 repeatCount。
- **width**：恒定**屏幕 CSS 像素**（CesiumJS polyline 语义）——顶点着色器按透视正确的屏幕空间展开；每段用本段切向的 side 逐段 butt 拼接（拐角外侧留小缺口，CesiumJS 同观感，拐角不膨胀），缩放视距不再改变线宽。
- **几何**：顶点携带累计弧长与展开基（`buildFlowArrowGeometry`，[x,y,z,arc,v,side.xyz] 布局，位置 = 纯中心线，side = 本段方向）；相位 `fract(arc·gap − t·speed)` 在 GPU 上滚动——时间驱动零几何重算，箭头朝向恒指 s 增大方向（相位只依赖标量弧长，天然不随段方向翻转）。
- **形状**：渐亮尾 + 三角头（常数与 hexapod FLOW_ARROW_SHADER 同值）。
- **深度遮挡**：特效采样 GBuffer 场景深度（`sceneDepthView`），被地形/地球遮住的片元丢弃——与 CesiumJS 折线的遮挡观感一致。
- **渲染**：EntityVisualizer 检测 `material.type === 'flow'`，改挂 `FlowArrowPolyline` IPass（EffectManager）；动态 positions 引用变化即重建几何（version 计数 → P2-5 按需渲染脏源）。特效挂载期间 requestRenderMode 自动持续渲染。

## 10. 六种实体图元：wall / corridor / rectangle / ellipsoid / box / billboard（W3）

六种图元都挂在 Entity 上；属性变更需**重赋整个 graphics 对象**（`entity.wall = { ... }`）触发 `definitionChanged` 重建。`wall` / `corridor` / `rectangle` 的高度是**米**（WGS84 椭球高），`ellipsoid` / `box` 的三轴尺寸也是米；`positions` / `position` 仍是归一化 ECEF。

| 字段 | 图形 | 关键参数（长度米 / 矩形度） | 渲染路径 |
|---|---|---|---|
| `wall` | 竖直幕墙 | `positions`、`minimumHeights` / `maximumHeights`（标量或逐点数组）、`closed`（末点连首点）、`heightReference: 'none' \| 'clampToGround'`、`sampleHeight` | 不透明 → G-Buffer；半透明 → WBOIT；缺省双面可见 |
| `corridor` | 定宽带 | `positions`、`width`（全宽，> 0）、`height`、`cornerType`（仅 `'miter'`） | 同上 |
| `rectangle` | 经纬矩形 | `coordinates: { west, south, east, north }`（**度**）、`height`、`extrudedHeight`（接受但忽略，告警一次） | 同上 |
| `ellipsoid` | 三轴椭球 | `radii: Cartesian3`（局部 X/Y/Z 半轴）、`color` / `material` | 同上；中心 = `position`，朝向 = `orientation`（identity 时局部 X/Y/Z = 东/北/天） |
| `box` | 三轴盒 | `dimensions: Cartesian3`（全尺寸）、`color` / `material` | 同上；朝向同 ellipsoid |
| `billboard` | 屏幕空间图标 | `image`（URL / data URI，按 URL 懒加载缓存）、`scale`、`width` / `height`（覆盖原生尺寸再乘 scale）、`color` 着色、`show`、锚点 / `pixelOffset` / `distanceDisplayCondition` / `disableDepthTestDistance` | Overlay Pass（恒定像素尺寸） |

```typescript
import { Color, Cartesian2, Cartesian3, VerticalOrigin } from './src/index';

const P = (lon: number, lat: number, hMetres: number) =>
  Cartesian3.fromDegreesNormalized(lon, lat, hMetres); // 归一化 ECEF（保留米制高度）

viewer.scene.entities.add({
  id: 'wall',
  wall: {
    positions: [P(116.38, 39.91, 0), P(116.40, 39.915, 0), P(116.42, 39.91, 0)],
    minimumHeights: 50,          // 标量（逐点共用）或与 positions 等长的数组
    maximumHeights: 700,
    color: new Color(1.0, 0.55, 0.15, 1.0),
  },
});
viewer.scene.entities.add({
  id: 'corridor',
  corridor: { positions: route, width: 420, height: 150, color: new Color(0.25, 0.6, 1.0, 0.85) },
});
viewer.scene.entities.add({
  id: 'rectangle',
  rectangle: { coordinates: { west: 116.39, south: 39.90, east: 116.42, north: 39.92 }, height: 100, color: Color.GREEN },
});
viewer.scene.entities.add({
  id: 'ellipsoid',
  position: P(116.40, 39.90, 900),
  ellipsoid: { radii: new Cartesian3(1500, 1000, 800), color: Color.RED },
});
viewer.scene.entities.add({
  id: 'box',
  position: P(116.43, 39.90, 500),
  box: { dimensions: new Cartesian3(1200, 900, 800), color: Color.YELLOW },
});
viewer.scene.entities.add({
  id: 'billboard',
  position: P(116.41, 39.905, 600),
  billboard: {
    image: dataUriOrUrl, scale: 1.0,
    verticalOrigin: VerticalOrigin.BOTTOM, pixelOffset: new Cartesian2(0, -6),
  },
});
```

**要点与限制**：
- `wall` 缺省双面可见（复制反转面）；`heightReference: 'clampToGround'` 时高度改为**相对地形**（逐点叠采样地形高，缺省从地表起），无地形采样器时回退 `'none'`。
- `corridor` 只实现 `'miter'` 拐角；`rectangle.extrudedHeight` 不支持（忽略并告警一次）；`rectangle` 按 ≤0.04° 网格细分（1°×1° → 25×25 格，格中点弦高 ≈0.9 m，小于 1.5 m 地表深度偏置；细分上限 64）。
- 六图元为**静态 graphics**（动态高度 Property 留待 W4）；`billboard.pixelOffset` 可接 Property。
- 底层几何类（`WallGeometry` / `CorridorGeometry` / `BoxGeometry` / `EntityEllipsoidGeometry`）可直接构造 `Primitive`；示例页 [142_entityGraphics](http://localhost:3000/examples/142_entityGraphics.html)。

## 11. 时间体系：Clock / TimeInterval / SampledProperty / availability（W3）

时间通路是**显式开启**的：`Scene.clock` 缺省 `null`（零行为变化），赋值 `viewer.scene.clock = viewer.clock` 后，`Scene.render` 每帧把 `clock.currentTime` 交给 `EntityVisualizer.update(nowSec, time)` 与 `OverlayPass.setTime(time)`，`SampledProperty` / `CallbackProperty` / `entity.availability` 才按 `JulianDate` 求值。

| 类型 | 职责 | 关键 API |
|---|---|---|
| `Clock` | 模拟时钟（`ViewerOptions.clock` / `viewer.clock`） | `currentTime`（`JulianDate`）、`multiplier`、`shouldAnimate`、`tick()`、`start()` / `stop()` / `toggle()` |
| `JulianDate` | 时间值 | `fromIso8601` / `now` / `toIso8601` / `addSeconds` / `secondsDifference` / `compare` |
| `TimeInterval` | 半开区间 `[start, stop)`（缺省左闭右开） | `contains(time)`、`clone()`、`isEmpty`、`TimeInterval.fromIso8601('start/stop', data?)` |
| `TimeIntervalCollection` | 有序不重叠区间集合 | `addInterval`（重叠抛错）、`removeInterval`、`removeAll`、`contains`、`findIntervalContainingDate`、`changed` |
| `SampledProperty` | 带时间戳的采样值（位置 / 朝向 / 颜色 / 数值） | `addSample(time, value)`、`getValue(time?)`、`setInterpolationOptions(...)` |
| `ConstantProperty` | 固定值包装（`isConstant: true`） | `value` / `setValue` 替换时触发 `definitionChanged` |
| `entity.availability` | 实体可见时间窗 | `entity.isAvailable(time?)`（无 availability 或空集恒 `true`） |

```typescript
import { JulianDate, SampledProperty, PropertyPackers, TimeInterval, TimeIntervalCollection } from './src/index';

// 1) 启用时间通路：绑定 viewer.clock 后实体属性与 availability 按 clock.currentTime 求值
const t0 = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
const clock = viewer.clock;           // 缺省 shouldAnimate=false（tick 但不推进）
clock.currentTime = t0;
clock.multiplier = 10;
clock.shouldAnimate = true;
viewer.scene.clock = clock;           // 关键一行：未绑定时所有 Property 保持 W3 前口径

// 2) SampledProperty：按时间采样的位置（缺省 linear；可切 lagrange / hermite）
const orbit = new SampledProperty(PropertyPackers.cartesian3);
orbit.setInterpolationOptions({ interpolationAlgorithm: 'lagrange', interpolationDegree: 2 });
for (let s = 0; s <= 120; s += 4) orbit.addSample(t0.addSeconds(s), samplePosition(s));
viewer.scene.entities.add({ id: 'satellite', position: orbit, point: { pixelSize: 10 } });

// 3) availability：只在 [t0+30 s, t0+75 s) 显示（左闭右开）
const window = new TimeIntervalCollection();
window.addInterval(TimeInterval.fromIso8601(
  t0.addSeconds(30).toIso8601() + '/' + t0.addSeconds(75).toIso8601()
));
viewer.scene.entities.add({ id: 'timed', position: P, box: { dimensions }, availability: window });
```

**要点与限制**：
- **零缺省影响**：`viewer.clock` 缺省 `shouldAnimate: false`（`Viewer` 每帧 `tick()` 但不推进），`Scene.clock` 缺省 `null`；未绑定 `Scene.clock` 时 `CallbackProperty` 收到 `undefined`、实体不按时间隐藏，画面逐位不变。
- **SampledProperty 语义**：`PropertyPackers` 提供 `number` / `cartesian2` / `cartesian3` / `quaternion` / `color`（也可传自定义 `PropertyPacker`）；重复时间的 `addSample` 替换旧样本；插值 `'linear'`（缺省）/ `'lagrange'`（最近 `degree + 1` 个样本，`degree` 缺省 2）/ `'hermite'`（有限差分切线的三次 Hermite，忽略 `degree`）；**超出样本范围钳制到最近端点样本**（与 CesiumJS 返回 undefined 不同）；`getValue()` 无参返回首样本，`getValue(number)` 按相对首样本的秒数解释；逐帧时间变化不触发 `definitionChanged`（消费方每帧轮询 `getValue`）。**quaternion 输出恒归一化**（线性 / Lagrange / Hermite 结果都会重新单位化，零模退化为恒等四元数并告警一次，避免 `Matrix4.fromQuaternion` 假设单位四元数导致的缩放）。
- **区间规则**：`TimeInterval` 缺省左闭右开（`isStartIncluded: true` / `isStopIncluded: false`）；`TimeIntervalCollection.addInterval` 遇到重叠直接抛错，集合始终按 start 排序。
- **availability 门控**：无 `availability` 或空集合 `isAvailable` 恒 `true`；`EntityVisualizer` 逐帧按 `scene.clock.currentTime` 门控 `show`（未给时间时恒可见）。
- 示例页 [142_entityGraphics](http://localhost:3000/examples/142_entityGraphics.html)（SampledProperty 轨道 + availability 时间窗 + 倍速控制）。

## 12. CZML / KML 数据源（W3）

两个数据源形状对齐 `GeoJsonDataSource`（`load` / `loadString`），产出 `entities`（`EntityCollection`）与 `warnings: string[]`——文档化子集之外的成员**跳过并记入 warnings，绝不静默丢弃**。解析器零 DOM 依赖（基于 `parseXml`，node 可测）。

```typescript
import { CzmlDataSource, KmlDataSource } from './src/index';

// CZML：URL、已解析 packet 数组（load 接受两者），或 JSON 文本（loadString 同步、不 fetch）
const czml = await CzmlDataSource.load('/data/mission.czml');   // 或 CzmlDataSource.load(packets)
// const czml = CzmlDataSource.loadString(czmlJsonText);

// KML：URL，或 '<' 开头的内联 XML 文本；loadString 同步
const kml = await KmlDataSource.load('/data/sites.kml');
// const kml = KmlDataSource.loadString(kmlXmlText);

// 实体入场景（EntityVisualizer 监听 scene.entities；同 id 不能重复 add）
for (const e of czml.entities.values) viewer.scene.entities.add(e);
for (const e of kml.entities.values) viewer.scene.entities.add(e);

// 文档时钟不会自动绑定：显式把 CzmlDataSourceClock 抄给 viewer.clock 并接入 scene.clock
viewer.scene.clock = viewer.clock;
if (czml.clock?.current) viewer.clock.currentTime = czml.clock.current.clone();
if (typeof czml.clock?.multiplier === 'number') viewer.clock.multiplier = czml.clock.multiplier;
viewer.clock.shouldAnimate = true;

// 不支持的成员逐条记录在 warnings
console.log(czml.warnings, kml.warnings);
```

### CzmlDataSource 支持的子集

- **packet 合并**：同 `id` 的后续 packet 覆盖前者的顶层键；`document` packet 的 `name` 与 `clock`（`interval` / `currentTime` / `multiplier` / `step`）写入 `czml.clock`（`CzmlDataSourceClock`：原始串 + 解析后的 `start` / `stop` / `current` `JulianDate`）。
- **position**：常量 `cartographicDegrees` / `cartographic` / `cartesian`，或采样（`epoch` + `[t, ...]` 元组）→ `SampledProperty`（`interpolationAlgorithm` / `interpolationDegree` 透传；**省略 `epoch` 的采样按 CZML 默认 epoch `2000-01-01T12:00:00Z` 解析并记 warning**）；**orientation**：常量或采样 `unitQuaternion`（插值输出重新归一化）。
- **availability**：`'start/stop'` ISO 8601 字符串（或数组）→ `TimeIntervalCollection`（左闭右开）；单条格式错误或与已有区间重叠的条目**跳过并记入 warnings**，不影响其余条目与整份文档加载。
- **graphics**：`point`、`billboard`、`label`、`polyline`（常量 `cartographicDegrees` 位置；仅 `solidColor` 材质）、`polygon`（`positions` / `holes` / `height`）、`model`（`gltf` URI / `scale` / `minimumPixelSize`）、`cylinder`、`path`。`verticalOrigin` 按 Cesium 枚举（CENTER=0 / BOTTOM=1 / BASELINE=2 / TOP=3）显式映射到引擎枚举（BASELINE=0 / BOTTOM=1 / CENTER=2 / TOP=3）；`horizontalOrigin` 两边顺序一致（LEFT=0 / CENTER=1 / RIGHT=2）；非法值告警并忽略。
- **颜色**：`{ rgba: [r,g,b,a] }`（0–255）、`{ rgbaf: [...] }`（0–1）、原始数组、CSS hex / `rgb()` 字符串；常量 `show`、`properties`、`description`。
- **高度保留**：与 GeoJSON 不同，地理坐标按 `1 + height / EARTH_SCALE` 归一化；`cartesian`（ECEF 米）除以 `EARTH_SCALE`。
- 纯函数入口：`czmlToEntities(packets, entities, clock?)` 返回 `{ name?, clock?, warnings }`（`CzmlParseResult`）。

### KmlDataSource 支持的子集

- Document / Folder / Placemark（`name`、`description`）；几何：Point、LineString、LinearRing（折线）、Polygon（内外环）、MultiGeometry（拆成 `id#n` 实体）。
- 样式：`Style` / `StyleMap`（`normal`）/ `styleUrl "#id"` + 内联 `Style` 覆盖（LineStyle / PolyStyle / IconStyle 的 `Icon/href` → billboard / LabelStyle）；KML 颜色 `aabbggrr`。
- `TimeStamp/when` 与 `TimeSpan/begin|end` → `availability`；`ExtendedData/Data` → `entity.properties`；`altitudeMode`：`clampToGround`（缺省，贴地）与 `absolute`。
- 纯函数入口：`parseKml(xml)` → `KmlModel`（`{ name?, placemarks, warnings }`）；`kmlToEntities(model, entities)` → `string[]`（警告）。

**已知限制**（均记入 `warnings`）：
- CZML 不支持：`reference` 属性、采样 `show`、采样 `polyline.positions`、`extrudedHeight`、image / grid / stripe 材质、`ellipse`、流式 packet 更新。
- KML 不支持：`gx:Track`、GroundOverlay、NetworkLink、Region/Lod、PhotoOverlay、`Model`、`Schema`/`SchemaData`；`relativeToGround` 按 `absolute` 处理并告警；`PolyStyle` 的 outline / `fill=0` 不生效（面仍填充）；`LabelStyle` scale ≠ 1 忽略并告警。
- 时钟与 availability：文档时钟与 `availability` 只在 `viewer.scene.clock` 绑定后才生效（见第 11 节）；示例页 [141_czmlKml](http://localhost:3000/examples/141_czmlKml.html)。
