# 引擎架构（Architecture）

4-pass 延迟渲染管线全貌、源码目录结构、归一化 ECEF 坐标系约定，以及关键设计决策（ADR）索引。

## 目录

1. [一图看懂：每帧渲染流程](#1-一图看懂每帧渲染流程)
2. [各 Pass 职责](#2-各-pass-职责)
3. [拾取路径（PickPass）](#3-拾取路径pickpass)
4. [归一化 ECEF 坐标系约定](#4-归一化-ecef-坐标系约定)
5. [目录结构](#5-目录结构)
6. [设计决策（ADR）索引](#6-设计决策adr索引)
7. [扩展点](#7-扩展点)
8. [混合与深度状态速查](#8-混合与深度状态速查)
9. [常见问题](#9-常见问题)

## 相关文档

- [快速开始](./quick-start.md) — 引擎最小示例
- [特效系统](./effects.md) — `IPass` / `EffectManager` 与自定义 pass 指南
- [影像瓦片体系](./imagery.md) — 图层栈与瓦片流送（管线第 0 步的供给方）
- [级联阴影](./shadows.md) — 阴影深度 pass（G-Buffer 之前）与 Lighting 里的接收端
- [API 参考](../api/index.html) — 完整类型签名

---

## 1. 一图看懂：每帧渲染流程

`Scene.render()` 的实际编排顺序（与 `src/scene/Scene.ts` 中步骤注释一一对应）：

```
                              ┌────────────────────────────────────┐
                              │  Viewer.render loop (每帧)          │
                              │  preRender 钩子 → Scene.render()    │
                              └────────────────┬───────────────────┘
                                               │
   ┌───────────────────────────────────────────┴──────────────────────────────┐
   │  0. 前置更新（每帧）                                                       │
   │     camera.update(dt) 飞行推进 · globe.update(camera) 瓦片流送/上传         │
   │     lightingPass.updateLights · transparentPass.updateCamera              │
   └───────────────────────────────────────────┬──────────────────────────────┘
                                               │  共享 1 个 GPUCommandEncoder
   ┌───────────────────────────────────────────┴──────────────────────────────┐
   │  1. G-Buffer Pass（不透明几何）                    GBufferPass             │
   │     ├─ MRT 0: Albedo    rgba8unorm（legacy 显示域 / PBR sRGB 编码）           │
   │     ├─ MRT 1: Normal    rgba16float（世界空间法线；w = 0 unlit / 0.5 地表 / 1 lit）│
   │     ├─ MRT 2: WorldPos  rgba32float（世界空间位置，带 COPY_SRC 供拾取回读）    │
   │     ├─ MRT 3: Material  rgba8unorm（R metallic / G roughness / B AO / A model÷255）│
   │     ├─ MRT 4: Emissive  rgba8unorm（sRGB 编码自发光，A = 0）                │
   │     └─ Depth:           depth32float（供后续所有 pass 只读测试）              │
   │     内容: Globe(球体+瓦片影像) → opaque 管线 / unlit 管线切换 → 其他图元       │
   │     ※ 旧五条管线（opaque/unlit/globe/terrain×2）对 MRT 3/4 设 writeMask:0；     │
   │       只有 PBR 管线（Model shadingModel:'pbr'）写材质通道，见 [pbr.md](./pbr.md) │
   └───────────────────────────────────────────┬──────────────────────────────┘
                                               │
   ┌───────────────────────────────────────────┴──────────────────────────────┐
   │  2. Lighting Pass（延迟光照，全屏三角形）           LightingPass            │
   │     读 G-Buffer → Blinn-Phong（shadingModel 0）/ GGX + 解析 IBL（1）→       │
   │     大气散射边缘 → Tone Mapping + Gamma → 输出到 swap-chain                │
   │     ※ HDR（postProcess 开）时场景 RT 为**线性**域，显示编码只在后处理发生一次  │
   └───────────────────────────────────────────┬──────────────────────────────┘
                                               │
   ┌───────────────────────────────────────────┴──────────────────────────────┐
   │  2.5 Overlay Pass（点/标注，屏幕空间）             OverlayPass             │
   │     depth-tested（读 G-Buffer 深度）· loadOp:'load' 画到 swap-chain        │
   │     ※ 刻意排在透明合成之前：让 WBOIT 结果盖过 billboard                      │
   └───────────────────────────────────────────┬──────────────────────────────┘
                                               │
   ┌───────────────────────────────────────────┴──────────────────────────────┐
   │  3. Transparent Accumulation Pass（WBOIT 累积）   TransparentPass          │
   │     ├─ 加权颜色积累  rgba16float                                           │
   │     └─ 透明度乘积    r8unorm          （读 G-Buffer 深度做深度测试）          │
   ├───────────────────────────────────────────────────────────────────────────┤
   │  4. Transparent Composite Pass（透明混合）        TransparentPass          │
   │     与不透明场景混合 → swap-chain                                           │
   │  4.5 Blend-On-Top Pass（可选：Primitive.blendOnTop）TransparentPass         │
   │     合成之后按普通 alpha 混合压顶（深度仍只读测试 G-Buffer）                   │
   └───────────────────────────────────────────┬──────────────────────────────┘
                                               │
   ┌───────────────────────────────────────────┴──────────────────────────────┐
   │  5. Effect Passes（叠加发光，最后画）              EffectManager            │
   │     DynamicWall / CircleScan / ParticleSystem / Weather / 自定义 IPass     │
   │     execute(encoder, swapChainView, time) · show 开关 · additive 混合      │
   └───────────────────────────────────────────┬──────────────────────────────┘
                                               │
                                    canvas.present() → 屏幕
```

补充：拾取（`Scene.pick`）走**独立的 PickPass**（按需懒创建，见第 3 节），不在每帧主管线内。

**TAA 的插入点（仅 `scene.taa.enabled === true` 时）**：在 Transparent 合成之后、Overlay 与
Effects 之前插入 **TAA Resolve**（读抖动后的场景色 + G-Buffer 深度 / worldPos，写输出与
rgba16float 历史 ping-pong），并把 Overlay 延后到 TAA 之后——标注因此压在半透明面与天空
之上（该栈序变化**只在 TAA 开启时生效**）。AtmosphereSky / CloudLayer / OutlineHalo 归
scene 层（TAA 之前）。TAA 关闭时帧图与上图逐条相同。详见 [taa.md](./taa.md)。

**阴影的插入点（仅 `scene.shadow.enabled === true` 且注册了 caster 时）**：在 G-Buffer **之前**、同一个
encoder 内先跑 3 个级联的 depth-only 深度 pass（`ShadowMap.execute`，caster 侧，每级联一张 depth32float），
随后 Lighting Pass 通过组 2（级联矩阵 / 阴影图 / 比较采样器）和组 1 的场景深度逐像素采样——接收端在
Lighting 里完成，没有独立的接收 pass。详见 [shadows.md](./shadows.md)。

**就绪信号（`scene.whenReady()`）不在管线内**：渲染循环内只在 `ctx.submit` 之后读几个计数（影像
`completeness`、地形 / 瓦片集在途、TAA 收敛帧），不改任何 pass、不创建 GPU 资源、不发渲染命令；
按需渲染时以「请求下一帧」的脏位泵瓦片上传。`scene.readiness` 可随时读，走同一条路径（可见影像层
刚变化时会像下一帧渲染一样重建合成层）。详见 [readiness.md](./readiness.md)。

## 2. 各 Pass 职责

| Pass | 文件 | 职责 | 关键资源 |
|---|---|---|---|
| G-Buffer | `src/scene/passes/GBufferPass.ts` | 收集不透明几何的 albedo / normal / worldPos / material / emissive + 深度 | 5 张 MRT 颜色纹理 + depth32float；`beginRenderPass(encoder)` 由 Scene 驱动；worldPos 的 w 通道承载地表深度偏置量、normal 的 w 承载着色标记，见本节末的取值表；material / emissive 两通道只由 PBR 管线写入（其他管线 `writeMask: 0`） |
| Lighting | `src/scene/passes/LightingPass.ts` | 延迟光照（legacy Blinn-Phong；PBR 像素按 shadingModel 分派 GGX + 解析 IBL；大气边缘、tonemap/gamma），输出到场景目标 | 读 G-Buffer 五张纹理；`updateLights(lights)` 每帧同步灯光；`setPbrActive` / `setPbrIblScale` / `setHdrOutput(hdr, outputLinear)` 由 Scene 每帧同步 |
| Overlay | `src/scene/passes/OverlayPass.ts` | Entity 的点/标注 billboard（屏幕空间），深度测试 | 读 G-Buffer 深度 + 文字图集纹理；已实现 `IPass` |
| Transparent | `src/scene/passes/TransparentPass.ts` | WBOIT 两段式：accumulation + composite；可选第三段「压顶混合」（`Primitive.blendOnTop`，合成之后按普通 alpha 混合画在全部 WBOIT 层之上）；lit 半透明图元的光向 = 场景首盏方向光（`setLightDirection(lights[0].direction)`，第 3 组 UBO；未提供时回退固定光向 (0.5, 1.0, 0.3)；只用 `lights[0]`、不计 `intensity` / `color`；unlit 图元与实体折线不读光） | rgba16float 加权色 + r8unorm 透明度乘积；`depthReadOnly` 只读深度 |
| TAA（可选） | `src/scene/passes/TAAPass.ts` | 时域抗锯齿 resolve：抖动场景色 + 深度 / worldPos 重投影 + YCoCg 邻域裁剪 + 历史混合；仅在 `scene.taa.enabled` 的时域帧惰性创建 | 抖动场景色（输入）+ rgba16float 历史 ping-pong + resolve 输出附件 |
| Effects | `src/effect/EffectManager.ts` | 特效统一挂载点，composite 之后逐个 execute | `Effect = IPass & { show: boolean }` |
| Pick | `src/picking/PickPass.ts` | id-encode 渲染 + 1×1 回读，GPU 拾取 | rgba8unorm 拾取纹理 + worldPos 回读 |

管线演进：主管线 4 pass 尚未迁移到 `IPass`（`GBufferPass` / `LightingPass` / `TransparentPass` 标记为 future，深度耦合 `Scene.render()` 编排）；**特效层已全面 `IPass` 化**——新增渲染能力优先实现 `IPass` 挂 `scene.effects`（见 [effects.md](./effects.md) 第 9 节）。

**G-Buffer 位置纹理（worldPos，rgba32float）的 w 通道取值表**（跨模块契约：`xyz` 是归一化 ECEF 位置，`w` 自
第③波起不再恒为 1.0——新增读这张纹理的代码先对照本表，改取值前先过一遍下面的全部读者）：

| w | 含义 | 谁写的 |
|---|---|---|
| `0` | 背景：该像素没有不透明几何（渲染通道每帧清成 0） | `GBufferPass` 渲染通道的清空值 |
| `(0.5, 0.87]` | 开了**地表深度偏置**的图元（贴地的实体线 / 面、原点离地 100 m 以内的 `Model`，见 [shadows.md](./shadows.md) 第 1 节）的像素：`w − 0.5 = min(δ × 8, 0.37)`，δ = 本片元实际施加的偏置量（深度单位，逐顶点求值后按屏幕线性插值）；`w` 恰为 `0.87` = 编码被钳 | `GBufferShader` 的五个片元入口（`gbufGroundBiasW`，漏一个那种图元上的影子就整体错位约 1.5 m） |
| `1.0` | 其余不透明几何（开关关着，或偏置量为 0） | 同上 |

| 读者 | 怎么用 w | 为什么不受影响 |
|---|---|---|
| `LightingShader` | `fs_main`：`w < 0.5` = 背景，走天空分支；带阴影的变体：`w < 0.875` = 偏置像素，按 w 闭式反解出真实视深再查阴影图 | 偏置像素的 w 最小约 `0.500002`，与 `1.0` 同在「有几何」一侧 |
| `WeatherFxShader` | `wp.w > 0.5` = 有几何（算雨雪离该像素的距离） | 同上 |
| `VideoProjection` | `wp.w < 0.5` 即 `discard`（背景不投视频） | 同上 |
| `TAAShader` / `OceanFFTShader` / `UnderwaterFogShader` / `PickPass` | 只读 `xyz`（重投影 / 海面的不透明场景遮挡源 / 水下雾的场景位置 / 拾取回读） | 不读 w；`PickPass` 在 TAA 开启时的自建附件写 `vec4(worldPosition, 1.0)` |

常量、WGSL 与 CPU 镜像的单一事实来源是 `src/shadow/shadowGroundBias.ts`；编码 / 反解与 WGSL 文本由
`tests/shadow/shadowGroundBias.spec.ts` 钉住。SSAO 不绑这张纹理（中心位置由深度重建）。

**G-Buffer 材质通道（material / emissive，rgba8unorm）与 normal.w 着色标记**（材质与色彩 PBR 改造 W1；
用法见 [pbr.md](./pbr.md)）：

| 通道 | 取值 | 谁写 | 谁读 |
|---|---|---|---|
| `material` | R = metallic、G = roughness、B = AO（glTF occlusion × 强度）、A = shadingModel ÷ 255（`0` = legacy Blinn-Phong、`1` = PBR）；渲染通道每帧清成 `(0,0,0,0)` ⇒ legacy | 只有 PBR G-Buffer 管线（`Primitive.isPbr`）；opaque / unlit / globe / terrain×2 五条旧管线对该目标 `writeMask: 0`（零带宽回归） | `LightingShader` 的 PBR 变体按 A 通道分派着色模型，legacy 像素公式与数值逐式不变 |
| `emissive` | sRGB 编码的自发光（`linearToSrgb(emissiveFactor × 纹理)`），A = 0 | 同上 | PBR 变体解码后加到颜色上 |
| `normal.w` | `0` = unlit（原色直出）/ `0.5` = 地表（`isGlobe` 三处特例）/ `1` = lit | 所有 G-Buffer 片元入口；PBR 管线写 `1`（法线 = 扰动后的世界法线，SSAO / TAA / 描边 / 传感器法线通道自动看到扰动法线） | `LightingShader` / `ToneMappingShader`（地表掩膜，已废弃）/ 描边等 |

**色彩域契约（统一线性 HDR）**：`postProcess.enabled && toneMapping !== 'none'` 时场景颜色 RT
（rgba16float）为**线性、可 >1** 的值，显示编码（曲线 + gamma 1/2.2）只在 `ToneMappingPass` 发生一次——
Lighting（地表 / lit / unlit）、Transparent（WBOIT 累积 / 压顶）、Overlay（标注）等写入方都由 `Scene.render`
每帧同步 `outputLinear`，在输出前 `pow(c, 2.2)` 转线性；天空 / 云 / 海洋本来就是线性。`toneMapping:'none'`
是调试直通（写入方输出显示域、不转换）；LDR（postProcess 关）= 显示域直通交换链，与引入前逐字节相同。
Detail 见 [pbr.md](./pbr.md)「色彩域」与 [effects.md](./effects.md) 第 11 节。

## 3. 拾取路径（PickPass）

拾取不占每帧主管线，`Scene.pick(x, y)` 懒创建 `PickPass` 并挂在 frameHooks 上：

```
scene.pick(x, y)
      │
      ▼
 ┌─────────────────────────────────────────────────┐
 │ PickPass（按需）                                  │
 │  ① id-encode shader：24-bit 图元 id 渲入          │
 │     rgba8unorm 拾取纹理（r/g/b 各 8 位）            │
 │  ② copyTextureToBuffer 回读 1×1 像素               │
 │  ③ worldPos（rgba32float）同像素回读               │
 └─────────────────────────────────────────────────┘
      │
      ▼
 PickResult { id, primitive, worldPosition, timing }
```

- id 编码 `r=id&255, g=(id>>8)&255, b=(id>>16)&255`，id=0 保留给背景；rgba8unorm 量化在整数字节值上**无损**（验证见 ADR-0002）；
- `worldPosition` 用 G-Buffer 的 worldPos（rgba32float，构造时带 `COPY_SRC`）回读，而非深度反投影（depth24plus 无法 1×1 回读）；
- 每帧最多 1 次回读的事件队列模式，避免 `mapAsync` 排队阻塞。

## 4. 归一化 ECEF 坐标系约定

**全引擎只用一套世界坐标**：归一化 ECEF，右手系，地心为原点，Z 轴指向北极：

> **1 个内部单位 = WGS84 赤道半径 = `Camera.EARTH_SCALE` = `Measure.EARTH_SCALE` = 6 378 137 米**
>
> 即地表点模长 ≈ 1.0（极区略扁，b/a = `Measure.POLAR_RATIO` ≈ 0.996647）。

由此衍生的一致性规则：

| API | 接受 / 返回 | 说明 |
|---|---|---|
| `Camera.position`、实体 `position`、图形 `positions` | 归一化 ECEF | 引擎世界空间 |
| `Cartesian3.fromDegrees(lon, lat, h)` | 返回**米制** ECEF | 需归一化后才可作为实体/量测输入 |
| `Camera.setView / flyTo` 的 `destination` | 米制 `Cartesian3` 或 `{ lon, lat, height }` | **内部自动换算**到归一化空间 |
| `Measure.distance / area / height` 输入 | 归一化 ECEF | 返回**米 / m²** |
| `scene.pick().worldPosition`、`DrawHandler` 的 `positions` | 归一化 ECEF | 可直接进量测 |
| 特效 `DynamicWallOptions.positions` | 归一化 ECEF | `height` 也是归一化单位 |
| `ParticleSystem` 的 `origin` | 米制 `Cartesian3` 或 `{ lon, lat, height }` | 内部归一化（normalizeOrigin） |
| `CircleScanOptions.center / radius` | 度 / 米 | 内部投影到 WGS84 椭球 |

归一化帮助函数（与 `GeoJsonDataSource` 同一约定）：

```typescript
function lonLat(lon: number, lat: number, heightMetres = 0): Cartesian3 {
  const dir = Cartesian3.normalize(Cartesian3.fromDegrees(lon, lat, 0), new Cartesian3());
  const scale = 1 + heightMetres / Cartesian3.EARTH_RADIUS;
  return new Cartesian3(dir.x * scale, dir.y * scale, dir.z * scale);
}
```

为什么归一化：WebGPU `float32` 在 6.37e6 量级下只有 ~0.5 m 精度（顶点抖动肉眼可见），归一化到 1.0 量级后世界空间计算全程保持毫米级精度；「米」只出现在 API 边界（量测结果、尺寸参数）。

## 5. 目录结构

```
src/
├── index.ts               # 公共 API 统一出口（仿 Cesium 顶层命名空间）
├── main.ts                # Vite 入口 demo
│
├── core/                  # 应用框架层
│   ├── Viewer.ts          #   容器/canvas/初始化/渲染循环/输入装配
│   ├── CameraFlightPath.ts#   flyTo 轨迹（大圆 + 抛物线 + 防穿地）
│   ├── Clock.ts           #   模拟时钟（JulianDate）
│   └── ScreenSpaceEventHandler.ts  # 鼠标/触摸事件抽象
│
├── scene/                 # 场景与渲染编排
│   ├── Scene.ts           #   ★ 渲染编排：5 步 pass 顺序
│   ├── Camera.ts          #   相机（orbit 控制 / setView / flyTo / 射线）
│   ├── Globe.ts           #   地球球体 + 瓦片影像绘制
│   ├── Primitive.ts       #   图元 + opaque/unlit 双管线构建
│   ├── EntityVisualizer.ts#   Entity → 图元的响应式桥
│   ├── DirectionalLight.ts / SunPosition.ts / EllipsoidGeometry.ts / Model.ts
│   └── passes/            #   GBufferPass / LightingPass / TransparentPass
│                          #   / OverlayPass / IPass（特效抽象）
│
├── effect/                # 特效（全部实现 IPass）
│   ├── EffectManager.ts   #   挂载点（add/remove/execute/destroy）
│   ├── DynamicWall.ts     #   动态墙
│   ├── CircleScan.ts      #   地表圆形扫描
│   ├── ParticleSystem.ts  #   GPU 计算粒子
│   └── Weather.ts         #   雨雪（相机锚定体积）
│
├── shaders/               # WGSL 着色器（字符串常量导出）
│   ├── GBufferShader.ts / LightingShader.ts / TransparentShader.ts
│   ├── OverlayShader.ts / PickShader.ts / SkyboxShader.ts
│   └── DynamicWallShader.ts / CircleScanShader.ts
│       / ParticleCompute.ts / WeatherShader.ts
│
├── imagery/               # 影像瓦片流送
│   ├── ImageryProvider.ts / XyzImageryProvider.ts   # 数据源抽象 + XYZ 实现
│   ├── ImageryLayer.ts / ImageryLayerCollection.ts  # 图层栈
│   ├── TileKey.ts         #   z/x/y 瓦片键（Web Mercator）
│   └── TileTextureCache.ts  # texture-per-tile + LRU 池（ADR-0001）
│
├── renderer/              # WebGPU 基础设施
│   ├── Context.ts         #   device/格式/缓冲上传封装
│   └── MipmapGenerator.ts #   render-based mip 链生成
│
├── picking/
│   └── PickPass.ts        # GPU 拾取（id 回读 + worldPos 回读，ADR-0002）
│
├── geometry/              # 参数几何
│   ├── GeometryPipeline.ts / PolygonGeometry.ts
│   ├── PolylineGeometry.ts / RectangleGeometry.ts
│
├── dataSource/            # 数据模型层
│   ├── Entity.ts / EntityCollection.ts / Event.ts
│   └── GeoJsonDataSource.ts
│
├── handler/
│   └── DrawHandler.ts     # 球面绘制（点/线/面/矩形）
│
├── analysis/
│   └── Measure.ts         # 量测纯计算 + MeasureCollection
│
├── loader/
│   └── GltfLoader.ts      # glTF/GLB 解析
│
├── math/                  # 数学库（仿 Cesium 命名）
│   ├── Cartesian2/3/4.ts / Matrix4.ts / Quaternion.ts
│   ├── Cartographic.ts / Ellipsoid.ts / Color.ts / JulianDate.ts
│   ├── CesiumMath.ts / EasingFunction.ts / Spline.ts / Transforms.ts
│
└── spikes/                # 技术验证页（不进公共 API）
```

依赖方向（自上而下单向）：`core → scene → {renderer, geometry, imagery, effect, picking, dataSource, handler, analysis, loader, math}`；`shaders` 被 scene/effect/picking 引用；`math` 位于最底层被所有层引用。

## 6. 设计决策（ADR）索引

| ADR | 主题 | 一句话结论 |
|---|---|---|
| [ADR-0001](../decisions/0001-tile-texture-pool.md) | 瓦片纹理方案：texture-per-tile + LRU 纹理池 | 每瓦片独立 256×256 纹理（完整 mip 链，render-based 生成）+ LRU 淘汰可行；`uploadsPerFrame` 限流控制帧尖峰 |
| [ADR-0002](../decisions/0002-gpu-picking-readback.md) | GPU 拾取：rgba8unorm 24-bit id + 1×1 回读 | id 编码经 rgba8unorm 往返**无损**；worldPos 用 G-Buffer rgba32float 回读（深度格式不可回读）；每帧最多 1 次回读 |
| [ADR-0003](../decisions/0003-compute-particles.md) | 粒子系统：compute shader GPU 模拟 | 单 storage buffer（32 B/粒子）in-place 更新，无需原子/双缓冲；正式版接入 G-Buffer 深度解决背面透出 |

写新 ADR：涉及「有多个可行方案、且后果不可轻易回退」的技术选型（纹理方案、拾取路径、模拟方式、混合策略等）时，在 `docs/decisions/` 新增 `NNNN-短标题.md`，沿用现有格式（状态 / 日期 / 关联 spike / 关联实现 / 背景 / 决策 / 验证数据）。

## 7. 扩展点

| 想扩展 | 入口 | 文档 |
|---|---|---|
| 新影像数据源 | 实现 `ImageryProvider` 接口（`requestTile` 失败 resolve null，绝不 reject） | [imagery.md](./imagery.md) |
| 新特效 | 实现 `IPass` + 挂 `scene.effects` | [effects.md](./effects.md) 第 9 节 |
| 自发光几何 | `Primitive` + `unlit: true`（G-Buffer 内切 unlit 管线） | [effects.md](./effects.md) 第 8 节 |
| 新绘制类型 | 参考 `DrawHandler`（LEFT_CLICK 加点 / RIGHT_CLICK、双击结束） | [interaction.md](./interaction.md) |
| 新量测类型 | `Measure` 加静态方法 + `MeasureCollection.createMeasurement` 分发 | [analysis.md](./analysis.md) |
| 飞行/漫游定制 | `CameraFlightPath` 或 `HermiteSpline`/`CatmullRomSpline` + `preRender` | [camera.md](./camera.md) 第 7 节 |
| 新 tileset 内容格式 | `Tileset3D` 的 `_contentLoader` 测试缝注入（类型 `TileContentLoader`，缺省 `loadTileContent`，见 `src/tileset/TilesetPrimitive.ts`）；kind 按扩展名 / data: URI MIME 判定（`TilesetContentLoader.resolveContent`） | [3dtiles.md](./3dtiles.md) |

## 8. 混合与深度状态速查

各 pass / 特效在 swap-chain 与 G-Buffer 深度上的状态一览（新增特效时对照选型）：

| Pass / 特效 | 混合 | G-Buffer 深度 | 时机 |
|---|---|---|---|
| G-Buffer（opaque 管线） | 不透明，写深度 | **写入** depth32float | 步骤 1 |
| G-Buffer（unlit 管线） | 不透明自发光，写深度 | **写入**（同一 MRT） | 步骤 1（管线切换） |
| Lighting | 不透明（全屏覆盖） | 不参与 | 步骤 2 |
| Overlay（点/标注） | 标准 alpha，`loadOp: 'load'` | 只读测试（点/标注被地形遮挡时剔除） | 步骤 2.5（**先于**透明合成，让 WBOIT 盖过 billboard） |
| WBOIT accumulation / composite | 加权累积 / 混合回写 | `depthReadOnly: true`（不可设 load/storeOp） | 步骤 3–4 |
| DynamicWall | **src-alpha / one** 叠加发光 | 无深度附件——片元内射线-单位球求交剔除远侧 | 步骤 5 |
| CircleScan | **(one, one)** 加法，无深度测试 | 无 | 步骤 5 |
| ParticleSystem | 加法发光 | `depthReadOnly` + `depthCompare: 'less'` 不写深度；billboard 取粒子中心点投影 z | 步骤 5 |
| Weather | rain: additive（alpha 0.35）；snow: 标准 alpha（0.8） | `setDepthView` 提供 G-Buffer 深度；未提供则跳过绘制（告警一次） | 步骤 5 |

两条硬约束（WebGPU 规范，均已在真机验证）：

1. `depthReadOnly: true` 的 depth attachment **不可**同时声明 `depthLoadOp` / `depthStoreOp`；
2. 同一 depth texture 在一个 encoder 内「先写后只读」合法（pass 边界有隐式 barrier），`TransparentPass` 与 `ParticleSystem` 都依赖这一点。

## 9. 常见问题

**Q: 为什么世界坐标要归一化？直接用米制 ECEF 不行吗？**
WebGPU `float32` 在 6.37e6 量级下仅有 ~0.5 m 精度，顶点会肉眼可见地抖动；归一化到 1.0 量级后全程毫米级精度。「米」只保留在 API 边界（量测结果、特效尺寸参数）。

**Q: 为什么 `Cartesian3.fromDegrees` 的输出不能直接给实体/量测？**
它返回米制 ECEF（模长 ≈ 6.37e6）。实体/量测/特效 positions 需要归一化（除以 `Cartesian3.EARTH_RADIUS`）；只有 `Camera.setView / flyTo` 的 `destination` 例外——内部自动换算。

**Q: 为什么特效画在最后（步骤 5）而 Overlay 反而在透明之前？**
特效是叠加发光（additive），画最后不被任何 pass 覆盖；Overlay 的点/标注若排在透明之后，会被 WBOIT 的半透明结果错误地盖住/穿透，所以刻意放在合成之前。

**Q: 为什么主管线 pass 还没迁移到 `IPass`？**
`GBufferPass` 是资源持有者（`beginRenderPass` 由 Scene 驱动），`TransparentPass` 是双子 pass 且与 `Scene.render()` 的条件分支耦合，迁移需要渲染编排重构——见 `IPass` 接口文档中的迁移状态表。特效层已全部 `IPass` 化，新能力请走特效路线。

**Q: 新增主管线 pass 的步骤？**
目前需改 `src/scene/Scene.ts` 的 `render()` 编排（插入步骤、申请纹理、处理 resize/destroy）；纯叠加型效果优先实现 `IPass` 挂 `scene.effects`，见 [effects.md](./effects.md) 第 9 节。

**Q: 拾取为什么不直接用深度反投影算世界坐标？**
深度附件是 depth24plus，WebGPU 不支持对它做 1×1 `copyTextureToBuffer` 回读；G-Buffer 的 worldPos 是 rgba32float 且构造时已带 `COPY_SRC`，直接同像素回读即可——完整推导见 [ADR-0002](../decisions/0002-gpu-picking-readback.md)。

## 附：名词表

| 术语 | 含义 |
|---|---|
| G-Buffer | Geometry Buffer，延迟渲染第一步输出的几何信息纹理集（albedo/normal/worldPos/depth） |
| WBOIT | Weighted Blended Order-Independent Transparency，加权混合式半透明排序无关渲染 |
| MRT | Multiple Render Targets，一次几何绘制同时写多张颜色纹理 |
| ECEF | Earth-Centered Earth-Fixed，地心地固坐标系（本引擎归一化，赤道半径 = 1） |
| IPass | 引擎统一的渲染 pass 抽象接口（特效层地基），见 [effects.md](./effects.md) |
| ADR | Architecture Decision Record，架构决策记录，见 `docs/decisions/` |
| swap-chain | WebGPU 画布交换链，`context.getCurrentTextureView()` 即其当前帧颜色目标 |
| readback | GPU→CPU 数据回传（`copyTextureToBuffer` + `mapAsync`），拾取的核心机制 |
