# 特效系统（Effects）

`IPass` 统一抽象、`EffectManager` 挂载点，以及动态墙 / 圆形扫描 / 粒子系统 / 天气四类内置特效，最后给出自定义特效 pass 的完整指南。

## 目录

1. [30 秒上手](#1-30-秒上手)
2. [IPass：统一渲染 Pass 抽象](#2-ipass统一渲染-pass-抽象)
3. [EffectManager：特效挂载点](#3-effectmanager特效挂载点)
4. [DynamicWall：动态墙](#4-dynamicwall动态墙)
5. [CircleScan：地表圆形扫描](#5-circlescan地表圆形扫描)
6. [ParticleSystem：GPU 计算粒子](#6-particlesystemgpu-计算粒子)
7. [Weather：雨雪天气](#7-weather雨雪天气)
8. [unlit 管线：自发光几何体](#8-unlit-管线自发光几何体)
9. [自定义特效 Pass 指南](#9-自定义特效-pass-指南)
10. [常见问题](#10-常见问题)
11. [色彩域契约与已知残留](#11-色彩域契约与已知残留)

## 相关文档

- [引擎架构](./architecture.md) — 特效在 4-pass 管线中的位置
- [交互三件套](./interaction.md) — 用拾取/绘制驱动特效位置
- [ADR-0003 粒子系统方案](../decisions/0003-compute-particles.md) — compute shader 选型依据
- [API 参考](../api/index.html) — `EffectManager` / 四类特效完整签名

---

## 1. 30 秒上手

所有特效实现 `IPass` 接口，统一挂在 `viewer.scene.effects`（一个 `EffectManager`）上：

```typescript
import { CircleScan } from './src/index';

const scan = new CircleScan(viewer.context, {
  center: { lon: 116.4, lat: 39.9 },
  radius: 300_000,
  color: [0.2, 0.9, 1.0, 0.85],
  speed: 2.0,
  rings: 3,
});
scan.setCamera(viewer.camera);       // 特效需要相机做投影
viewer.scene.effects.add(scan);      // 挂载后每帧自动执行

scan.show = false;                   // 隐藏（不销毁）
viewer.scene.effects.remove(scan);   // 从挂载点移除（不销毁）
scan.destroy();                      // 释放 GPU 资源
```

执行时机：`Scene.render()` 在 **Transparent composite 之后**逐个执行特效——特效多为叠加发光（emissive / additive），画在最后不被后续 pass 覆盖。

## 2. IPass：统一渲染 Pass 抽象

`IPass`（`src/scene/passes/IPass.ts`）是所有新增特效 pass 必须实现的接口：

```typescript
export interface IPass {
  /** 调试标签（也用于 RenderPass descriptor 的 label）。 */
  readonly label: string;

  /** 幂等初始化（管线 / bindGroup）。可安全重复调用。 */
  prepare(): void;

  /**
   * 执行单个 pass。
   * @param encoder - 当前帧共享的 command encoder
   * @param target  - 本 pass 的颜色输出（通常为 swap-chain view）
   * @param time    - 统一效果时间（秒，performance.now() / 1000），供动画特效使用
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void;

  /** 画布尺寸变化时调用（可选）。 */
  resize?(width: number, height: number): void;

  /** 释放 GPU 资源。调用后本 pass 不可再用。 */
  destroy(): void;
}
```

既有管线 pass 的迁移状态（接口文档中的原表）：

| Pass | 状态 |
|---|---|
| `OverlayPass` | 已实现 `IPass` |
| `GBufferPass` | future — 资源持有者，`beginRenderPass` 由 `Scene.render()` 驱动，无独立 execute |
| `LightingPass` | future — 签名接近但缺 label/prepare/resize，深度耦合 `Scene.render()` |
| `TransparentPass` | future — 双子 pass（accumulation + composite）拆分执行 |

特效层的 `Effect` 类型在 `IPass` 之上加了可见性开关：

```typescript
/** 特效的完整形状：一个 IPass 加上可见性开关。 */
export type Effect = IPass & { show: boolean };
```

四类内置特效都有 `show = true` 公开字段，`EffectManager` 依据它跳过 `execute`。

## 3. EffectManager：特效挂载点

`EffectManager`（`src/effect/EffectManager.ts`）：

```typescript
export class EffectManager {
  /** 挂载一个特效。不检查重复；同一实例重复 add 会执行两次。 */
  add(effect: Effect): Effect;

  /** 移除一个特效（不 destroy，生命周期归调用方）。 */
  remove(effect: Effect): boolean;

  /** 当前挂载的特效列表（只读视图）。 */
  get list(): readonly Effect[];

  /** 在 Transparent composite 之后执行所有可见特效。 */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void;

  /** 转发画布 resize 给所有支持 resize 的特效。 */
  resize(width: number, height: number): void;

  /** 销毁所有特效并清空列表。 */
  destroy(): void;
}
```

生命周期约定：

- `add` / `remove` 只管**挂载**；`destroy()` 由**调用方**负责（`remove` 不会释放 GPU 资源）；
- `viewer.destroy()` → `scene.destroy()` → `effects.destroy()` 会统一销毁所有特效；
- 时间统一由 Scene 传入（秒），特效自身不做时钟管理。

## 4. DynamicWall：动态墙

将地表路径挤出为垂直墙体，片元级渲染「底部亮、向上渐隐、横向光带从底往上涌」（T3.2，对齐 EV-Globe 的 `EV_DynamicWall`）。

```typescript
export interface DynamicWallOptions {
  /** 底边路径点，归一化 ECEF（地表，Earth radius = 1）。至少 2 个点。 */
  positions: Cartesian3[];
  /** 墙高，归一化单位（1 = 地球半径 ≈ 6378 km）。Default: 0.02（≈ 127 km） */
  height?: number;
  /** 墙体颜色 RGBA。Default: `[0.25, 0.75, 1.0, 0.9]`（青蓝色） */
  color?: [number, number, number, number];
  /** 流速（光带上涌速度倍率）。Default: 1.0 */
  speed?: number;
  /** u 沿路径累积长度的重复倍数。Default: 3 */
  repeat?: number;
  /**
   * 相机引用（必填）：墙体每帧自行从该相机读取 viewProj / camPos 上传 UBO。
   * 通常传 `viewer.scene.camera`。
   */
  camera: Camera;
}
```

用法：

```typescript
import { DynamicWall, Cartesian3 } from './src/index';

const wall = viewer.scene.effects.add(new DynamicWall(viewer.scene.context, {
  positions: [                          // 归一化 ECEF（地球半径 = 1）
    new Cartesian3(-0.728, 0.227, 0.648),
    new Cartesian3(-0.700, 0.180, 0.692),
    new Cartesian3(-0.660, 0.150, 0.735),
  ],
  height: 0.02,                         // ≈ 127 km
  color: [0.25, 0.75, 1.0, 0.9],
  speed: 1.0,
  repeat: 3,
  camera: viewer.scene.camera,          // 必填
}));

wall.show = false;  // 关闭
wall.destroy();     // 用完释放
```

实现要点：

- 几何为「底排贴地 + 顶排沿地表法线抬高 `height`」的三角带，每段 4 顶点 2 三角；uv 的 u = 累积线长 × repeat、v 底 0 / 顶 1；
- 绘制在 swap-chain 上，混合为 **src-alpha / one 的叠加发光**；
- 因 `IPass.execute` 无深度附件，片元内用**射线-单位球求交**剔除被地球遮挡的远侧墙体；
- 相机不经过 `EffectManager` 下发——构造时必须传 `camera`，每帧自行读取 `viewProj / camPos` 上传 UBO。

## 5. CircleScan：地表圆形扫描

在以 `center` 为圆心、`radius`（米）为半径的地表圆盘上绘制从中心周期性向外扩散的扫描波前（同心 `rings` 圈，每 `speed` 秒扫完一轮），附加中心恒亮光斑（T3.3，对齐 `EV_CircleScan`）。

```typescript
export interface CircleScanOptions {
  /** 圆心经纬度（度）。 */
  center: { lon: number; lat: number };
  /** 扫描半径（米）。默认 100_000。 */
  radius?: number;
  /** 扫描颜色（线性 RGBA，a 为基准不透明度）。默认青蓝色。 */
  color?: [number, number, number, number];
  /** 扫描周期（秒/轮）。默认 2.0。 */
  speed?: number;
  /** 同心环数（同时可见的波前圈数）。默认 3。 */
  rings?: number;
}
```

用法：

```typescript
const scan = new CircleScan(viewer.context, {
  center: { lon: 116.4, lat: 39.9 },
  radius: 300_000,
  color: [0.2, 0.9, 1.0, 0.85],
  speed: 2.0,
  rings: 3,
});
scan.setCamera(viewer.camera);       // 挂载后调用一次即可（viewProj 每帧重传）
viewer.scene.effects.add(scan);
```

实现要点：

- 圆盘为极坐标网格（径向 32 × 周向 64），逐顶点投影到 WGS84 椭球面——大半径下依然贴合地表、无悬浮；
- **additive（one, one）混合**直接画到 swap-chain，无深度测试；
- 相机通过 `setCamera(camera)` 提供（与 DynamicWall 的构造参数方式不同）。

## 6. ParticleSystem：GPU 计算粒子

compute pass 就地读写单 storage buffer（32 B/粒子），渲染为 instanced screen-aligned billboard，**加法混合 + G-Buffer 深度测试**（地球背面的粒子被遮挡不再透出）（T3.4，对齐 `EV_ParticleSystem`，选型见 [ADR-0003](../decisions/0003-compute-particles.md)）。

```typescript
export type ParticleMode = 'fire' | 'fountain' | 'fireworks' | 'smoke';

/** 发射器位置：米制 ECEF `Cartesian3`，或 `{ lon, lat, height }`（度 / 米）。 */
export type ParticleOrigin = Cartesian3 | { lon: number; lat: number; height?: number };

export interface ParticleOptions {
  /** 模式预设。默认 `'fire'`。 */
  mode?: ParticleMode;
  /** 粒子池容量（向上取整到 64 的倍数）。默认 10000。 */
  count?: number;
  /** 发射器位置。 */
  origin: ParticleOrigin;
  /** 发射速率（粒子/秒）。默认不限（count 全量激活）。 */
  emissionRate?: number;
  /** 所属场景：提供相机（billboard 投影）与 G-Buffer 深度（遮挡剔除）。 */
  scene: Scene;
}
```

用法：

```typescript
import { ParticleSystem } from './src/index';

const ps = new ParticleSystem(viewer.context, {
  scene: viewer.scene,             // 必须已 initialize（依赖 gbufferPass 深度）
  mode: 'fire',                    // 'fire' | 'fountain' | 'fireworks' | 'smoke'
  count: 10_000,                   // 粒子池容量
  origin: { lon: 116.391, lat: 39.907, height: 0 },
  emissionRate: 2000,              // 粒子/秒（省略 = count 全量激活）
});
viewer.scene.effects.add(ps);

ps.setOrigin(newOrigin);           // 动态移动发射器，已发射粒子保持原轨迹
console.log(ps.mode, ps.count);    // 反查当前模式 / 池容量
ps.destroy();                      // 释放全部 GPU buffer
```

四类模式预设（`ParticleSystem.presets`，静态可查）：

| mode | 重力 | 寿命 (s) | 形状 | 色带 | 视觉 |
|---|---|---|---|---|---|
| `fire` | 0.08 | 1.2–2.0 | cone | fire | 向上锥形喷发，白黄→橙红，强重力回落 |
| `fountain` | 0.06 | 1.8–2.5 | cone | water | 宽锥高抛物线，水蓝白 |
| `fireworks` | 0.035 | 1.5–2.6 | sphere（锥角 π） | multi | 爆点球形四散，多彩拖尾 |
| `smoke` | 0 | 3.5–6.0 | cone | smoke | 近零初速慢速上升，大尺寸灰白低 alpha |

实现细节：

- `emissionRate` 遵循 Little 定律预算：`rate × 平均寿命 ≈ 稳态活跃数`，封顶 `count`；
- 模拟与场景共用同一个 command encoder；`execute(…, time)` 内部由相邻帧差分得 `dt`，**clamp 到 0.1 s** 防止切后台返回时爆模拟；
- 深度接入：RenderPass 传 `depthView` + `depthReadOnly: true`（此时不可设 depthLoadOp/StoreOp），pipeline 层 `depthCompare: 'less'` 且不写深度；billboard 整体取粒子中心点投影 z 参与测试。

## 7. Weather：雨雪天气

相机锚定的雨/雪体积（T3.5，对齐 `EV_Rain / EV_Snow`）：静态种子点云完全在顶点着色器中动画（`p = boxOrigin + mod(seed*boxSize + velocity*t, boxSize)`），体积盒每帧平移到 `camPos + forward · depth/2`，雨雪因此**跟随相机而无需任何 CPU 逐粒子工作**。遮挡靠对 G-Buffer 深度做 GPU 深度测试。

```typescript
export type WeatherType = 'rain' | 'snow';

/** 天气体积尺寸（米），居中于相机前方。 */
export interface WeatherArea {
  width: number;    // 相机 right 轴向 extent
  height: number;   // 相机 up 轴向 extent
  depth: number;    // 相机 forward 轴向 extent
}

// 构造（options 含 type / intensity? / area? / sizeScale? / wind?）
new Weather(viewer.context, {
  type: 'rain',            // 'rain' | 'snow'
  intensity: 0.6,          // 密度 0..1，默认 1.0（clamp01）
  area: { width: 800, height: 600, depth: 800 },   // 米，默认 800/600/800
  sizeScale: 1.0,          // 粒子尺寸倍率，默认 1.0
  wind: 2.0,               // 风速 m/s；默认 rain 2.0 / snow 0.8
});
```

关键方法：

```typescript
weather.setCamera(viewer.camera);                                   // 必调（每帧在 execute 中重传投影）
weather.setDepthView(viewer.scene.gbufferPass!.textures.depthView); // 地形遮挡；resize 后需重设
weather.setIntensity(0.3);                                          // 运行时调密度
weather.show = false;                                               // 停止
weather.destroy();
```

雨/雪的差异：

| | rain | snow |
|---|---|---|
| 1 实例 | 1 条沿下落速度方向拉长的屏幕朝向四边形（长 = speed × 0.06 s） | 1 个带正弦摆动的软边圆形 billboard |
| 混合 | additive，alpha 0.35 | 标准 alpha 混合，alpha 0.8 |
| 默认风速 | 2.0 m/s | 0.8 m/s |

`setDepthView` 注意：canvas resize 后 G-Buffer 会重建纹理，需重新设置（官方注释建议在每帧 `preRender` 钩子中读取 `scene.gbufferPass!.textures.depthView`）。**未提供 depth view 时绘制被跳过**（仅告警一次）。

**天气 W4（波 C）可选升级** —— 上面写的是缺省旧路径（不调用任何新 API 时逐位不变）。四件事都可以按需打开，细节、常数与 uniform 布局见下文「统一天气系统」里的 `Weather` 条目：

| 升级 | 打开方式 | 一句话 |
|---|---|---|
| 世界空间锚定 + 连续密度 | 构造选项 `anchored: true` | 粒子盒仍跟相机，但格位相位由世界坐标决定 → 相机平移时雨滴 / 雪花留在原地；强度连续变化时密度连续（不再按 `round(maxCount·intensity)` 跳数）；相机贴地俯视、原盒可见粒子太少时自动压成「近地密集盒」（W4-R2） |
| 受光色 | `weather.setLighting(light)`（`WeatherLighting`） | 颜色 = 太阳色·sunScale·kSun + 天光 + 雾色·fogAmount，迎着太阳看多一项前向散射增亮；不调用 = 旧 `tint` 常量路径（`setColor`） |
| 软粒子淡出 | `weather.setSoftParticles(true)` | **显式 opt-in、缺省关**：粒子扎进地形 / 物体前 0.3–1.2 m 内渐隐，不再被深度测试硬切 |
| 屏幕空间定尺雨丝 / 吹雪条带 | 构造时传 `maxCount` | 上文「增强观感」（`WeatherSystem` 路径默认已开） |

- `WeatherLighting = { sunColor, sunScale?, ambient, fog, fogAmount?, sunDir? }`（线性 RGB；公共导出类型，自 `src/index.ts` 导出；`WEATHER_PARAMS_FLOATS = 96`、`WEATHER_DENSITY_SOFT_BAND = 0.04`、`weatherShaderSoftParticles()` 留深路径不进 barrel）。W4-R2 的近地密集盒导出在 `src/effect/Weather.ts`（`WEATHER_NEAR_GROUND_BOX / resolveAnchoredBox / AnchoredBoxParams / AnchoredBoxContext`），雨丝近距淡出常量 `WEATHER_RAIN_NEAR_FADE_M = [1.2, 4.0]` 在 `src/effect/WeatherSystem.ts` —— 均为模块内导出、**未进公共 barrel**（`src/index.ts` 未改，这 5 个符号不在 api-surface 基线里）。只读 getter：`anchored / lit / softParticles / softError`。
- **软粒子口径**：`Weather.setSoftParticles(on)` 在 `Weather` 上缺省关；`WeatherSystem` 不启用它 —— `WeatherSystemOptions.softParticles` **缺省 `false`**，不传 / 传 `false` 都不调 GPU（旧命令流不变），仅显式传 `true` 才对自建雨 / 雪调 `setSoftParticles(true)`。启用前在 WebGPU validation 作用域里校验 BGL / 管线 / 绑定组，不过（或深度视图不可采样）就自动回退到硬件深度测试并只告警一次（`softParticles` 保持 false、`softError` 记原因）。
- **为什么能同 pass 采样**：`Weather.execute` 自建的 render pass，其深度附件是 `{ view: depthView, depthReadOnly: true }`，**不设 `depthLoadOp` / `depthStoreOp`**（WebGPU 规范要求只读深度附件两者必须保持 undefined；多写会让每次 `beginRenderPass` 校验失败、整帧作废）。正因为它本来就是只读深度附件，软粒子变体才能在同一 pass 里把这张深度附件作 `texture_depth_2d` 采样（WebGPU 允许，不需要 `depthCopy`）。

```typescript
// 可选升级示例（不调用 = 缺省旧路径）
const rain = new Weather(viewer.context, {
  type: 'rain', maxCount: 8000, sizeScale: 16, scene: viewer.scene,
  anchored: true,                                  // 世界锚定 + 连续密度（需要每帧 setCamera）
});
rain.setLighting({                                 // 线性 RGB；入参先整体校验再写入（非法抛 TypeError / RangeError 且不改状态）
  sunColor: [1, 0.97, 0.9], sunScale: 0.6,         // 太阳直射色 × 倍率（颜色钳 [0, 4]、sunScale 钳 [0, 4]；缺省 1）
  ambient: [0.37, 0.43, 0.53],                     // 天光（已含天气的环境倍率）
  fog: [0.48, 0.53, 0.62], fogAmount: 0.25,        // 雾 / 空气光色与占比（fogAmount 缺省 0，钳 [0, 1]）
  sunDir: [0.43, 0.62, -0.65],                     // 指向太阳的单位方向（内部归一化；零向量抛 RangeError）；不给就没有前向散射
});
rain.setSoftParticles(true);                       // 可选：显式 opt-in（缺省关）；等一拍后 softParticles 才可能为 true
if (!rain.softParticles) console.warn(rain.softError); // 仅诊断：未启用 / 回退的原因
```

未做（留待后续）：远景雨幕、亮背景上的折射暗丝（`blendBias`）、雪 < 2 m 近距放大。

## 8. unlit 管线：自发光几何体

特效之外，`Primitive` 还有一条 **unlit 管线**用于「不受光照」的自发光几何体（如霓虹描边、光柱），在 G-Buffer pass 内切换：

```typescript
const prim = new Primitive(context, {
  vertices,
  indices,
  color: new Color(1.0, 0.6, 0.1, 1.0),
  unlit: true,        // ← 关键：走 unlit 管线，跳过延迟光照
});
scene.addOpaquePrimitive(prim);
```

渲染编排（`Scene.render()` G-Buffer 段摘录）：

```typescript
// 其他不透明图元：emissive 几何切换到 unlit 管线
// （两种管线的 bind group 布局兼容，无需重建资源）
const opaquePipeline = this._opaquePipeline;
const unlitPipeline  = this._unlitPipeline;
let currentPipeline  = opaquePipeline;
for (const prim of this.primitives.opaque) {
  const wanted = prim.unlit && unlitPipeline ? unlitPipeline : opaquePipeline;
  if (wanted !== currentPipeline) {
    pass.setPipeline(wanted);
    currentPipeline = wanted;
  }
  prim.drawOpaque(pass, this._cameraBindGroup);
}
```

选型对照：

| 需求 | 用法 |
|---|---|
| 场景中的自发光几何（描边、光柱、标记牌面片） | `Primitive` + `unlit: true`（进 G-Buffer，受深度排序） |
| 叠加发光的屏幕特效（墙、扫描、粒子、天气） | 实现 `IPass` 挂 `scene.effects`（composite 后画，叠加混合） |

## 9. 自定义特效 Pass 指南

实现一个最小可用的 `IPass` 特效（全屏叠加渐晕示例）：

```typescript
import type { IPass } from './src/index';
import { Context } from './src/index';

const WGSL = /* wgsl */ `
@group(0) @binding(0) var<uniform> params: vec4<f32>;   // (color.rgb, strength)
@group(0) @binding(1) var tSampler: sampler;
@group(0) @binding(2) var tInput: texture_2d<f32>;

struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -3.0), vec2(-1.0, 1.0), vec2(3.0, 1.0));
  var out: VsOut;
  out.pos = vec4(p[i], 0.0, 1.0);
  out.uv  = p[i] * 0.5 + 0.5;
  return out;
}

@fragment fn fs(in: VsOut) -> @location(0) vec4<f32> {
  let scene = textureSample(tInput, tSampler, in.uv);
  let d = distance(in.uv, vec2(0.5));
  let vignette = 1.0 - params.w * smoothstep(0.35, 0.85, d);
  return vec4(scene.rgb * vignette, 1.0);
}
`;

export class VignetteEffect implements IPass {
  readonly label = 'VignetteEffect';
  show = true;                       // EffectManager 依据它跳过 execute
  private _context: Context;
  private _pipeline: GPURenderPipeline | null = null;
  private _bg: GPUBindGroup | null = null;
  private _ubo: GPUBuffer | null = null;

  constructor(context: Context, color: [number, number, number], strength: number) {
    this._context = context;
    this._ubo = context.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // ... 创建 shader module / pipeline / bindGroup（见下文约定）
  }

  /** 幂等初始化；可安全重复调用 */
  prepare(): void { /* 管线/bindGroup 创建放这里或构造函数 */ }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (!this._pipeline) return;
    // ① 共享 encoder：不要 submit！只 record render pass
    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target,                                  // ② 直接画到 swap-chain view
        loadOp: 'load',                                // ③ load：叠加在已有画面上
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bg!);
    pass.draw(3);
    pass.end();
  }

  resize(width: number, height: number): void { /* 重建尺寸相关资源 */ }

  destroy(): void {
    this._ubo?.destroy();
    this._pipeline = null;
  }
}

// 挂载
viewer.scene.effects.add(new VignetteEffect(viewer.context, [1, 0.5, 0], 0.4));
```

约定与坑（全部来自内置特效的实现经验）：

1. **共享 command encoder**——`execute` 收到的 `encoder` 与场景各 pass 共用，绝不在此 `submit()`，只 record render pass；
2. **`loadOp: 'load'`**——特效画在 swap-chain 已有画面（光照/透明合成结果）之上，clear 会清空整帧；
3. **深度不可用**——`IPass.execute` 没有深度附件。需要地球遮挡剔除时，参考 `ParticleSystem` 把 `scene.gbufferPass.textures.depthView` 作为 `depthReadOnly: true` 的 depth attachment（此时不可设 depthLoadOp/depthStoreOp），或像 `DynamicWall` 在片元内做射线-单位球求交；
4. **相机自行获取**——`EffectManager` 不向特效推送相机；构造时收 `Camera` 引用（DynamicWall / Weather / ParticleSystem 方式）或提供 `setCamera()`（CircleScan 方式），每帧在 `execute` 内读取 `viewProj` 上传；
5. **时间只用 `time` 参数**——秒；需要 dt 就像 `ParticleSystem` 一样做帧间差分并 clamp（≤ 0.1 s，防切后台）；
6. **`show` 字段必填**——`Effect = IPass & { show: boolean }`，类型上即要求此字段；
7. **resize 与 destroy 对称**——canvas 缩放后 `EffectManager` 会转发 `resize`（可选实现）；`destroy` 后实例不可再用；
8. **`prepare()` 幂等**——管线/bindGroup 创建放这里可安全重复调用；`Weather` / `ParticleSystem` 选择在构造函数里建好（要求 `Context.initialize()` 已完成，构造时可校验 `context.initialized`，`ParticleSystem` 还会校验 `scene.gbufferPass` 存在）。

## 10. 常见问题

**Q: 特效画上去整个画面变黑/被清空？**
RenderPass 的 `loadOp` 写成了 `'clear'`。必须用 `'load'` 保留前一 pass 的合成结果。

**Q: 特效不动（静止画面）？**
`time` 参数来自 `Scene.render()` 的 `performance.now() / 1000`，确认没有绕过 `execute(…, time)` 自己缓存了时间；另检查 `show` 是否为 `true`。

**Q: 同一个特效 add 了两次？**
`EffectManager.add` 不查重——重复 add 会每帧执行两次（叠加发光加倍）。用 `list` 检查后再挂载。

**Q: 天气/粒子 resize 后消失或深度错乱？**
G-Buffer 纹理在 resize 时重建，`Weather.setDepthView` 需要重设（建议每帧 `preRender` 里重读 `scene.gbufferPass!.textures.depthView`）；`ParticleSystem` 每帧从 `options.scene` 现取深度，无需处理。

**Q: 为什么 DynamicWall 要在构造时传 camera，CircleScan 却用 setCamera？**
历史接口差异，二者语义等价（每帧重传 viewProj）。自定义特效任选其一并保持一致即可，参考第 9 节约定第 4 条。

## 雾染色 / 闪电（P2-7：FogEffect / LightningEffect）

对齐 hexapod weather-fog.js（scene.fog 密度/高度雾 + tint 染色）与 weather-lightning.js（急升-衰减-余辉闪白）：

```typescript
// 雾：距离 + 高度衰减，G-Buffer worldPos 提供像素距离/海拔
const fog = new FogEffect(viewer.context, { density: 0.45, heightFalloff: 0.12 });
fog.updateCamera(viewer.camera);
fog.setScenePosView(() => viewer.scene.gbufferPass?.textures.worldPosView ?? null);
viewer.scene.effects.add(fog);

// 闪电：手动 strike() 或随机自动序列（meanIntervalSec），双闪概率可调
const lightning = new LightningEffect(viewer.context, { intensity: 0.8, meanIntervalSec: 6 });
viewer.scene.effects.add(lightning);
viewer.preRender = () => lightning.step(1 / 60);
lightning.strike(); // 手动触发一闪
```

- 雾因子 `1 − exp(−density·dist·exp(−falloff·h))`（纯函数 `computeFogFactor`，WGSL 同式）；天空像素按 `skyTint` 淡染。
- 闪电包络 `lightningEnvelope`：attack 20ms 线性急升 → decay 80ms 主衰减 → afterglow 500ms 余辉；`step(dt)` 推进（泊松自动序列 + 双闪）。
- 两者为 EffectManager IPass（全屏 premultiplied 叠加），挂载即满足 P2-5 持续脏。

## 统一天气系统 WeatherSystem 与实时天气（W1 + W9）

**大白话**：以前「下雨」只是往画面上叠雨丝——太阳、天空、云、雾、曝光全不知道在下雨。`WeatherSystem` 是天气的
「大脑」：它只维护一份状态表 `WeatherState`（云量、雨、雪、风、能见度、闪电、曝光倍率……），每帧把这张表翻译成
各部件听得懂的旋钮；切天气时整张表在 `transitionSec` 秒内线性插值，所以太阳直射、天光、云的厚薄明暗、雾、曝光、
雨雪、闪电一起**连续**变化（W2-R8 起只有云量例外：它按「感知配速」推进 —— 过云盖成形带时放慢，见下文）。
`RealtimeWeather.ts` 负责把公开天气接口的观测换算成同一张表。**不挂 `WeatherSystem` 的
页面（12 / 99 / 90 / 96 / 143 …）行为完全不变**：所有新能力都是显式调用才启用的增量。

```typescript
import * as engine from '/src/index.ts';   // 示例页路径；库使用者从 'cesiumgpu' 导入同名符号

// 1) 状态 / 预设 / 纯函数（src/effect/WeatherState.ts；无 GPU 依赖）
const s: engine.WeatherState = engine.WEATHER_PRESETS.rain;      // 10 个冻结预设：clear / partlyCloudy / overcast / drizzle / rain / heavyRain / thunderstorm / snow / blizzard / fog（每项带 cloudType 云型，W2）
const mid = engine.lerpWeatherState(engine.WEATHER_PRESETS.clear, engine.WEATHER_PRESETS.thunderstorm, 0.5); // 风向走最短弧、preset 与 cloudType 在 0.5 切换
// W2-R8：WeatherSystem 的过渡里只有云量不走上面的线性插值 —— 改走 WeatherMath.coverAtProgress（感知配速，见下文「云量过渡的感知配速」）
const safe = engine.sanitizeWeatherState({ cloudCover: 7, windSpeedMs: Number.NaN }); // 越界钳制、非有限数回退、缺省回 clear

// 2) 驱动器（src/effect/WeatherSystem.ts）：自建雨 / 雪 / 闪电 / 雾并挂到 scene.effects，自己不建 GPU 管线
const weather = new engine.WeatherSystem({
  context: viewer.context, scene: viewer.scene, camera: viewer.camera,
  cloud: clouds, sky,                       // 可选：驱动 CloudLayer 或 VolumetricClouds / AtmosphereSky（不传 = 不驱动；W2 体积云见下）
  initialPreset: 'clear',                   // 构造即按该预设驱动一次；缺省 'clear'
  hazeColor: [0.52, 0.62, 0.78],            // 晴空雾色（线性辐射 RGB；缺省 0.62/0.72/0.86）
  fogArtFactor: 0.13,                       // 能见度标定基准（缺省 0.13）：σ = art·(V/40000)^0.6·3.912/V，能见度 ≤ 500 m 向浓雾区 0.10·3.912/V 混合，见 weatherFogSigma
  fogFloorAltM: 33,                         // 高度雾层参考海拔（米，通常 = 谷底最低高程）；缺省自动用 scene.sampleTerrainHeight 在相机周围 ±2 km 采最低点
  rainSizeScale: 16, snowSizeScale: 12,     // 粒子尺寸倍率（缺省雨 16 / 雪 12；旧选项 precipSizeScale 仍作共同回退）
  softParticles: false,                     // W4：雨雪软粒子淡出 —— 显式 opt-in、缺省 false（不启用，走既有硬件深度测试）；仅传 true 才对雨 / 雪调 setSoftParticles(true)；雨 / 雪内部以 anchored: true + 每帧 setLighting 受光色驱动
  volumetricFog: false,                     // 波 F-E1：可选 froxel 体积雾（缺省 false = 不 new 不 add；仅 quality 'high' 且显式 true 时自建，见「froxel 体积雾 `VolumetricFog`（波 F-E1）」）
  quality: 'high',                          // W8：天气质量档 'off' | 'low' | 'medium' | 'high'（构造期档，缺省 high；切档 = destroy + 重建，见「W8 · 天气质量档」）
});
viewer.preRender = () => { const now = performance.now(); weather.update((now - last) / 1000); last = now; }; // dt 系统内钳 ≤ 0.1 s
weather.setPreset('thunderstorm');                                // 缺省 8 s 平滑过渡（云量按感知配速 coverAtProgress：稀疏段加快、云盖成形带放慢；其余字段线性）
weather.setState({ windDirDeg: 90, gustMs: 4 }, { transitionSec: 3 }); // 部分字段：以当前目标预设为底叠上去再净化
weather.state; weather.target; weather.transition; weather.preset; weather.lightningFlash; // 只读视图
weather.setHidden(true); // 隐藏雨雪 / 闪电 / 云 / 雾做「无天气」对照（状态机与灯光照常）
weather.destroy();       // 恢复构造时快照的基准 + 移除并销毁自建特效（幂等）
```

**构造时的基准快照与恢复**：`scene.lights[*]` 的 `color / intensity / ambientIntensity`、`sky.sunIntensity`、
`scene.postProcess.exposure`、`cloud` 的 `coverage / density / tintLow / tintHigh / windDeg / windSpeed / show`（以及经
`setOvercast` 驱动的云量过载，`destroy()` 复位为 0）。传体积云 `VolumetricClouds` 时改记它的 `stats()` 基准（见下表体积云行与
「体积云」小节）。之后每帧只写「基准 × 状态倍率」或状态值：

| 部件 | 每帧写入（`s` = 当前插值态，`flash` = `lightning.flashLevel`；云是体积云宿主时下表的太阳灯 / 天光两行里的 `flash` 实为 `flash × 0.35`（`VC_FLASH_PULSE_SCALE`）、自建闪电整屏强度为 `LIGHTNING_INTENSITY_VOLUME_CLOUD = 0.045`（非体积云 0.85；波 G2-R2 终值），`setLightningFlash` 仍拿原值，自建闪电余辉 0.24 / 双闪 0.15（非体积云 0.30 / 0.20）—— 详见「闪电联动」） |
|---|---|
| `scene.lights[0]`（太阳） | `intensity = base × s.sunScale × (1 + flash × 1.2)`；`color` 向闪电色 `(0.78, 0.86, 1.0)` 按 `flash` 插值；所有灯 `ambientIntensity = base × s.ambientScale` |
| `AtmosphereSky` | `sunIntensity = base × (SKY_SUN_FLOOR + (1 − SKY_SUN_FLOOR)·s.sunScale^SKY_SUN_POWER) × (1 + flash × 0.6)`（`SKY_SUN_FLOOR = 0.12`、`SKY_SUN_POWER = 1.25`；`sunScale = 1`（晴）仍精确为 `base`，阴雨 / 雷暴段天光比旧折线 `0.25 + 0.75·sunScale` 亮一些）；`setStarIntensity` 不动。新增 `sunIntensity` 读写器；只在值变化时写，避免每帧触发 skyView LUT 重算 |
| `CloudLayer` | `coverage = s.cloudCover`；`tintHigh = base.tintHigh × k`、`tintLow = (base.tintLow·(1−cool) + cold·cool) × k × extra`，其中 `k = (1 − 0.6·s.cloudDarkness) × (0.2 + 0.8·s.ambientScale) × (1 + flash × 0.8)`（第三项 `CLOUD_AMBIENT_FLOOR` 是随天光压暗的补正）、`extra = 1 − 0.28·s.cloudDarkness`（雷暴云底更暗）、`cool = 0.35·s.cloudDarkness`、`cold = (0.78, 0.84, 1.0)`（云底偏青灰冷色）；`cloudDarkness = 0` 时 `extra = 1 / cool = 0` 逐位等于旧式；`setOvercast(smoothstep(0.55, 0.92, s.cloudCover))`（值没变不重复调：满云把云密度阈值压到 `mix(thrBase, −0.50, overcast)`、`densityEff ≥ 1`、远场 alpha 衰减 0.62→0.08、地平线渐隐带 `×(1 − 0.96·overcast)` 且下沿 `elLo = 0.015 − 0.050·overcast`（overcast = 1 → 云盖到地平线以下约 2°），云盖到近地平线）；`show = cloudCover > 0.02`；`setWind(来向角, s.windSpeedMs)` —— 状态的风是「吹向」（真北起顺时针），云层 `setWind` 的角是它自身切平面基上的「来向」，系统先算真东 / 真北的吹向矢量再投到云层基，云与雨雪同向漂移 |
| `VolumetricClouds`（W2 体积云分支；按「带 `setWeatherState` 方法」识别，与上一行互斥） | `setWeatherState({ cloudCover: s.cloudCover, cloudDarkness: s.cloudDarkness, cloudType: s.cloudType, windDirDeg: s.windDirDeg, windSpeedMs: s.windSpeedMs, show: !hidden && s.cloudCover > 0.02, cloudTypeMix? })`（`cloudTypeMix = { from, to, t }` 只在过渡中且起止云型不同时带，`t` = 过渡进度连续值 —— 见「云型过渡」）—— 风给**真北起顺时针的吹向原值**（不做上一行的来向角换算）；`setLighting({ sunIntensity: sky ? sky.sunIntensity : 5.5, ambient: lights[0].color × lights[0].ambientIntensity, hazeColor: _fogCur.tint })`（无灯 `ambient = (0, 0, 0)`；`hazeColor` = 当前天气雾色的线性 rgb，W2-R3；`VolumetricClouds.setLighting` 的 `hazeColor?` 省略 / `null` = 保持当前生效值，非法通道抛 `RangeError` 且不改状态；着色器里直接当线性雾色 `mix(S, hazeColor, hazeW)`，不再乘增益）；`setLightningFlash(flash)`（原值，不乘 0.35）、W6 R2 每帧 `setLightningBolt?.(origin, dirFlash)`（`dirFlash = max(clamp01(_lightning.flashLevel), clamp01(_bolt.flashLevel))`、`origin = bolt !== null && !_hidden ? bolt.lastStrikeOriginEcef : null`（不看 `bolt.show` / `_boltVisible`）；`origin` 长度 ≥ 3 且 `dirFlash > 0.0005` 且三项有限才传落点，否则 `(null, 0)`；旧宿主 `?.` 跳过）；含 `cloudTypeMix` 在内的各项值没变不重复调；`destroy()` 恢复构造时 `stats()` 记下的基准（`show` / 覆盖 / 云型 / 压暗 / 风 / 光照 / `hazeColor`）并 `setLightningFlash(0)` |
| 雨 / 雪 `Weather` | `setIntensity(clamp01)`、`show = intensity > 0.004`（雨雪同时存在，按强度显隐 → 雨↔雪可交叉淡变）；颜色（W4 受光色，每帧 `setLighting`，不再 `setColor`）：`sunColor·sunScale·kSun + ambient + fog·fogAmount`，太阳项再乘前向散射 `1 + kScatter·pow(saturate(dot(viewDir, toSun)), 8)` —— `sunColor = lights[0].color`（各通道钳 [0, 4]）、`sunScale = lights[0].intensity / 基准灯强`（含闪电增益：页面把灯的绝对强度设成多少都不影响标定，闪电时雨丝太阳项随灯一起变亮；无灯回状态 `sunScale` + 白光 + 无 `sunDir`）、`ambient = 粒子基色 × ambientScale`（雨基色 `(0.62, 0.72, 0.88)`、雪 `(0.95, 0.97, 1.0)`）、`fog = 状态 fogColor`、`fogAmount = 0.25`（`PRECIP_FOG_LIGHT`）、`sunDir = −normalize(lights[0].direction)`（灯的 `direction` 是光行进方向）；`kSun` 雨 0.35 / 雪 0.25、`kScatter` 雨 3.0 / 雪 1.5。参考稳态受光色（示例 144 灯色 (1, 0.97, 0.9)、不含散射增亮，线性 RGB）：雷暴 ≈ (0.44, 0.50, 0.59)（暗蓝 b > r）、中雨 ≈ (0.57, 0.64, 0.75)、晴 ≈ (1.13, 1.24, 1.41)、雪 ≈ (1.18, 1.20, 1.23)；亮度序 晴 > 毛毛雨 > 中雨 > 暴雨 > 雷暴，雷暴 < 0.8× 中雨；`setWind({ dirDeg, speedMs: windSpeedMs + gustMs × weatherGust(time) })`；每帧代做 `setCamera` 与 `setDepthView`（G-Buffer 深度视图，软粒子变体用它采样）。实例以 `anchored: true` 构造（世界锚定 + 连续密度 + 近地密集盒，见下）；`WeatherSystem` 不启用软粒子（`WeatherSystemOptions.softParticles` 缺省 `false`，仅显式传 `true` 才对两个实例 opt-in，见下；不传 = 既有硬件深度测试）。实例上限雨 8000 / 雪 16000（`maxCount`），雨丝尺寸倍率 16、雪花 12；近距淡出（粒子中心到相机的距离，区间内 smoothstep 淡出）：**雨固定 `WEATHER_RAIN_NEAR_FADE_M = [1.2, 4.0]` m、与 `rainSizeScale` 无关**（只挡贴脸 —— 屏幕空间定尺雨丝是 1.25 px 细线、近处不成板，旧的 `streakM×1.2 → ×4.0` ≈ 10.4 → 34.6 m 会把低空俯视机位前方 11–56 m 的可见雨丝整屏压暗）、雪 `flakeM×4 → flakeM×14`（`flakeM = WEATHER_SNOW_FLAKE_M(0.1 m) × snowSizeScale`；缺省倍率 12 → 4.8 → 16.8 m） |
| 雾 `FogEffect` | `setFogFields(fields, maxOpacity, mist)` + `setSkyVeil(skyVeil, horizonLift, skyAttenB?)` + `setColor(线性 RGB)`：**端点雾场逐像素线性混合**（R4，见下）；maxOpacity / skyVeil / skyAttenB / horizonLift / mist / 雾色全部按端点线性（不再每帧非线性鼓包）。σ = `weatherFogSigma(V, art)`：`art·(V/40000)^0.6·3.912/V`，能见度 ≤ 1600 m 起向浓雾区 `0.10·3.912/V` 平滑过渡（雾预设 σ(300) ≈ 1.30e-3 /m）；雾量 `min(1 − exp(−σ_eff·dist), maxOpacity)`（上限：雾 0.84、雪 0.80、晴 0.80、多云 0.82、阴 0.84、毛毛雨 0.85、中雨 0.86、暴雨 0.88、雷暴 1.00、暴雪 0.92）；**端点雾场逐像素线性混合（R4）**：过渡时保留起 / 止端点雾场 `f_i = {sigma, heightM, floorAltM, weight}`（权重按过渡进度线性、和为 1；中途改目标时保留当前端点组合并追加新目标为第 3 端点 → `weather.fogFieldBlend` 最多 3 个）；着色器对每个端点用固定 `H_i` 求该像素的等效 σ（`H_i ≤ 0` = 均匀场恒 `σ_i`；`H_i > 0` = 相对参考海拔 `floor_i` 的指数高度层 `σ(h) = σ_i·exp(−max(h − floor_i, 0)/H_i)` 沿视线的等效值 `σ_i·(G(hPix) − G(hCam))/(hPix − hCam)`，`G(h) = h ≤ floor ? h : floor + H(1 − exp(−(h − floor)/H))`，两端都在 floor 之上时改用指数差 `H·(e^(−(hCam−floor)/H) − e^(−(hPix−floor)/H))` 防相消），再 `σ_local = Σ w_i·σ_i(px) / Σ w_i` → 每个像素的 σ 对进度严格线性（单调、速率恒定、无过冲、无 H→0 开关跳变；单端点 `w = 1, H = 0` 与旧 `setVisibilityM` 逐位等价）；雾 H = 100 m、雪 800 m、雷暴 350 m 随闪电 0.5→4 次/分渐入、其余 0 → 雾沉谷底、山脊出雾。`WeatherMath.fogFieldSigmaAt / blendFogFields` 与着色器 `fogFieldSigma` 同式；旧的 `lerp(σ, σ_layered, smoothstep(0, 30, H))`（`applyHeightFalloff` + `WEATHER_FOG_LAYER_FADE_M = 30`）仅作兼容保留，生产路径已改为端点雾场、不再使用 H 权重；`floorAltM` 取 `fogFloorAltM` 选项，缺省用 `scene.sampleTerrainHeight` 在相机周围 ±2 km 采最低点（无采样回 0）；雾色 `= hazeColor·(1−w) + fogColor·kf·w`（**线性域**，w = smoothstep(σ_clear, σ_阴, σ)，`kf = weatherFogTintFactor(ambientScale, mist) × FOG_TINT_SCALE[preset]`：非浓雾区 = ambientScale，浓雾区 → 0.30 + 0.70·ambientScale；雷暴 `FOG_TINT_SCALE = 0.60` 且 `FOG_TINT_NEUTRAL = 1`——再取亮度 `lum = 0.2126r + 0.7152g + 0.0722b` 并微偏暖 `(1.02·lum, lum, 0.96·lum)`（`STORM_TINT_WARM`）→ 与乌云底同亮的中性微暖灰：线性 tint ≈ (0.1140, 0.1117, 0.1073)、显示 ≈ (73.6, 72.5, 71.2)，b−r ≈ −2.4）；像素 / 相机海拔用 WGS84 几何椭球高度；天空像素雾量：`veil = clamp(skyVeil − skyAttenB·0.75·(1 − exp(−elev/10°)), 0, 1)`（`skyAttenB = skyVeil·(1 − mist)`，与 skyVeil 各自按端点权重线性 → 每个仰角对进度都是线性的；mist = 1 的雾 / 暴雪衰减项为 0，头顶也被雾盖住）、`skyAlpha = min(veil + horizonLift·exp(−elev/2°), 1.0)`（不再被地形 `maxOpacity` 封顶），skyVeil 基准：晴 0.10 / 多云 0.25 / 阴 0.55 / 毛毛雨 0.57 / 中雨 0.60 / 暴雨 0.62 / 雷暴 0.80 / 雪 0.62 / 暴雪 0.68 / 雾 0.90，近地平线抬升 `horizonLift = max(0, maxOpacity − 0.04 − skyVeil)·smoothstep(0.10, 0.55, skyVeil)`（端点求值后随过渡线性；雷暴 `lift = 1.00 − 0.04 − 0.80 = 0.16`：地平线有效雾量 0.96、仰角 0.5° 处 ≈ 0.895，与地形侧 maxOpacity 1.00 差 0.04；高仰角处雾罩变薄（露出云底明暗）；雾 0.90 vs 上限 0.84 差 0.06）；地形侧与天空侧同一雾色 → 地平线不出现双色墙；**W2-R2 天空雾量仰角衰减 E0 可配**：`setSkyVeilE0(rad)` / 只读 `skyVeilE0`（缺省 `WEATHER_FOG_SKY_E0_RAD` = 10°，逐位不变；非法值抛 `RangeError` 且不改状态；`setExtinction / setFogFields / setVisibilityM` 复位天空公式时回缺省、`setParams / setDensity` 不改）—— 云是 `VolumetricClouds` 时 `WeatherSystem` 每帧（`setFogFields` 之后）设成 `WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD = 0.075` rad（≈ 4.3°），旧 `CloudLayer` / 无云保持缺省 10°，`destroy()` 恢复基准；雾 / 暴雪（mist = 1）没有仰角衰减、不受影响；**W5-D1**：`WeatherSystem` 每帧在 `setColor` 之后另发 `setScatter(…)` / `setFlow(…)` / `setFlowTime(_time)`（增益 `FOG_SCATTER_GAIN[preset]`、幅度 `FOG_FLOW_AMP[preset]`，过渡按端点线性插值；`sunDir` 优先 `sky.sunDirection`，否则 `−lights[0].direction` 归一；`sunColor = lights[0].color`；太阳仰角 `dot(相机径向, sunDir) ≤ 0`、无灯 / 无方向、gain ≤ 0（含 clear 预设 gain 0）→ `setScatter(null)`；amplitude 0（clear）→ `setFlow(null)`（clear → 两者皆 null，旧雾逐位回基线）；旧雾宿主 `?.` 跳过；`destroy()` 自建雾先 `setScatter(null) / setFlow(null) / setFlowTime(0)` 再销毁，复用雾回构造快照 `scatter / flow / flowTimeSec`）—— 见下「体积感雾（W5）」 |
| froxel 体积雾 `VolumetricFog`（波 F-E1；仅 `volumetricFog: true` 且 `quality: 'high'` 时自建，构造顺序在 `FogEffect` 之后、`LensDroplets` 之前） | `show = !hidden`；每帧 `_applyVolumetricFog()`：`setFog({ sigmaPerM: σ × VOLUMETRIC_FOG_SIGMA_GAIN[preset], heightScaleM: 雾层标高（≥ 1）否则 VOLUMETRIC_FOG_UNIFORM_HEIGHT_M 1200, baseAltM: 端点雾场第一段 floorAltM（本站 33 m）, noiseAmp: min(0.25, FOG_FLOW_AMP[preset]), ambientColor: 雾色 tint × σ_vf × VOLUMETRIC_FOG_AMBIENT_GAIN[preset] })`、`setSun(指向太阳单位向量, 首盏灯色 × 灯强, σ_vf × VOLUMETRIC_FOG_SUN_GAIN[preset])`（无太阳 / 无灯 → `setSun(null, [0, 0, 0], 0)`）、`setWind(windDirDeg, windSpeedMs)`；缺省不建（getter null、每帧零调用）；见下「froxel 体积雾 `VolumetricFog`」 |
| 地表 `LightingPass` | `setWeatherSurface({ wetness, snowCover, precipIntensity })`（`WeatherSystem` 每帧传 `precipIntensity = max(s.rainIntensity, s.snowIntensity)`；写 32 B `WeatherSurfaceParams`，组 0 binding 2）：湿 / 积雪是**材质态限速逼近**（不参与 8 s 线性插值）：上升 ≤ 0.15/s，回落 湿 ≤ 0.025/s、雪 ≤ 0.010/s；`state()` 的 `wetness / snowCover` 反映限速后的值（`transitionSec: 0` 的立即切换直接取目标值）；`destroy()` 复位全 0。天气 W3 起同一 UBO 还带动画时间与相机 16 m tile 锚点（`LightingPass` 自持、激活期间每帧在 `execute` 里重传），着色器据此出积水 / 雨滴涟漪 / 溅水，见下文「地表湿 / 积雪 / 积水 / 雨滴涟漪 / 溅水（天气 W3，R2 终态）」 |
| 闪电 `LightningEffect` | `lightningPerMin > 0` 时 `meanIntervalSec = 60 / rate`、`autoStep = true`、`show = true`；无雷时 `meanIntervalSec = 0`，余辉（`flashLevel > 0.0005`）散尽前继续自推进；`flashLevel` 同帧联动上表的太阳灯 / 天光 / 云色；自建实例的包络 `decay = 0.14 / afterglow = 0.30`、双闪概率 0.20（类缺省值不动；云是体积云宿主时 `afterglow = 0.24`、双闪 0.15）；W6：`onStrike`（仅主击、双闪不重复）同步转发 `this._bolt?.strike({ strength })`（本体同帧出几何 + 时间表；雷声由页面挂 `weather.lightningBolt.onStrike`，不要覆盖此转发） |
| `LightningBolt`（W6；缺省自建，`lightningBolt: false` 且未注入 `bolt` 时不存在；R2 终态） | 不参与状态插值：每帧 `show = !_hidden && _boltVisible`、`updateCamera(camera)`；强度与落点由 `_lightning.onStrike`（主击）→ `bolt.strike({ strength })` 驱动（自带 rng，与 `LightningEffect` 完全独立；显式 `strike({ seed })` 时落点走 `seed ^ BOLT_PLACEMENT_SEED_SALT` 独立子流、同 seed 同机位逐位可复现、不消耗实例 rng），`flashLevel` 按自己的多闪时间表衰减（`show = false` 期间仍按隐藏时钟 `nowSec` 推进、读取 `flashLevel` 惰性同步，不冻结）；深度 = 只读 G-Buffer 深度 getter 每帧重查；显隐由 `WeatherSystem.setLightningBoltVisible(on)` / `lightningBoltVisible` 标志控制（只关几何折线；整屏闪白 / 整层云闪 / 云内方位照亮 / 雷声照常）；见下「闪电本体 `LightningBolt`（W6）」 |
| `LensDroplets`（W7；仅 `lens: true` 时自建，挂 `scene.effects` 末尾 = 雾之后） | `show = !hidden`；`setIntensity(lensDropletIntensity({ rainIntensity: s.rainIntensity, snowIntensity: s.snowIntensity, elevationDot: lensCameraElevationDot(cam.position, cam.direction) }))`；折射源 = `scene.sceneColorHistory`；波 F-C 起输出「同域差值纯加色」（`dst + deltaRefr + hl`，不改写目标 alpha）；见下「镜头雨滴 `LensDroplets`（W7；波 F-C 重做）」 |
| GodRays（D2a；`godRays !== false` 且宿主 `postProcess.godRays` 存在时接管；R2 终态） | `postProcess.setSunDirection(指向太阳单位方向)`（优先 `sky.sunDirection`，否则 `−lights[0].direction` 归一；都无 → `null`）；`godRays.intensity = 快照基准 intensity × GOD_RAYS_INTENSITY_SCALE[state.preset]`、`godRays.threshold = 快照基准 threshold × GOD_RAYS_THRESHOLD_SCALE[state.preset]`、`godRays.weight = 快照基准 weight × GOD_RAYS_WEIGHT_SCALE[state.preset]`（三张倍率表 + 波 F-B 的绝对值表 `GOD_RAYS_SOFT_LIMIT` 均按预设查表、过渡中点切换）；`godRays.softLimit = GOD_RAYS_SOFT_LIMIT[state.preset]`（**绝对值 k，非倍率**；仅当宿主 `godRays` 对象有该可选字段时写，旧宿主 / 测试桩跳过、逐位不变）；`godRays.enabled = !hidden && scale > 0 && sin 仰角 > GOD_RAYS_MIN_ELEVATION_SIN(0.03) && 太阳投影在画面内（NDC 绝对值 ≤ 1）`；`decay / density / tint` 不写；`destroy()` 按快照整份写回 `enabled / intensity / decay / density / weight / threshold / tint`（宿主有 `softLimit` 字段时连同 `softLimit` 一并回写）并 `setSunDirection(null)`；见下「GodRays 太阳方向覆盖（D2a）」 |
| 曝光 | `scene.postProcess.exposure = base × s.exposureScale`（没有 `postProcess` 则跳过） |

`wetness` / `snowCover` / `precipIntensity` 由 `LightingPass.setWeatherSurface` 消费（见下文「地表湿 / 积雪 / 积水 / 雨滴涟漪 / 溅水（天气 W3，R2 终态）」）；`state()` 里的值带材质态滞后。

**云量过渡的感知配速（W2-R8 / R8c 终态）**：`transitionSec` 内除云量外的标量仍按进度 `p` 线性插值（`lerpWeatherState` 不变）；云量改走 `WeatherMath.coverAtProgress(from.cloudCover, target.cloudCover, p)`（`update()` 在 `lerpWeatherState` 之后覆写 `cloudCover`）。做法：给云量一个「相对画面变化速率」配速 `w(c) = coverPaceWeight(c)`，常量 `WEATHER_COVER_PACE`（`low 0.55` / `mid 0.90` / `deck 3.40`；带 `rise [0.34, 0.44]` / `deckIn [0.615, 0.665]` / `deckOut [0.86, 0.895]`，带间 smoothstep）—— 稀疏积云段（云量 < 0.34）画面变化慢 → 加快；积云变密段（0.44–0.615）≈ 自然配速；云盖成形带（0.665–0.86，≈ 体积云云盖权重 `deckW` 的过渡带 0.64 → 0.90 内收）整片天空明暗翻转 → 放慢到 1/3.4。实现：`T(c) = coverEaseCoord(c) = ∫₀^c w`（模块加载时预算 N = 1024 的累积表、表内线性插值；w ≥ 0.55 → T 严格递增），进度 `p` 处的云量 = `T⁻¹(T(from) + (T(to) − T(from))·p)`（表上二分 + 单元内线性插值求逆）；端点精确（`p ≤ 0` → from、`p ≥ 1` → to）、随 `p` 单调、无 NaN，`p` 非有限按 0、from / to 非有限按 0 并钳 0..1。派生数（clear → rain，云量 0.05 → 1.0；`T(0.05) = 0.0275`、`T(0.64) = 0.45123`、`T(0.90) = 1.26725`、`T(1) = 1.35725`）：云量在云盖成形带 [0.64, 0.90] 内花的时间占比 `(T(0.90) − T(0.64)) / (T(1) − T(0.05))` = 0.614（线性口径 0.274）；三段占比 积云段 0.05–0.64 = 0.319、成形带 0.614、满云盖 0.90–1 = 0.068（线性 0.621 / 0.274 / 0.105）；`p = 0.25 / 0.5 / 0.75` 处云量 0.5516 / 0.7144 / 0.8122（线性 0.2875 / 0.525 / 0.7625）；每 1/200 进度的最大步长 0.012089（线性步长的 2.54× = F 1.400 / low 0.55，出现在稀疏段；速率上界相应由 2.5× 提到 2.6×）。实测演进（主会话，144 页 ground 机位、8 s 过渡、逐 ~0.19 s 截天空带算相邻帧亮度 MAD；验收 = 检查方口径「相邻帧 MAD 最大 ÷ 全中位」≤ 1.5 且 1 s 抽样 ≤ 2）：R7 线性基线（最大 ÷ 全中位 / ÷ 左右邻区间 / 1 s 比）clear → rain 2.64 / 1.10 / 2.48、thunderstorm → clear 1.93 / 1.21 / 2.08、clear → overcast 3.42 / 1.13 / 2.63；中间版本：R8（`deck 2.10`）最大 ÷ 全中位 1.51 / 1.37 / 1.59 压线（1 s 1.35 / 1.24 / 1.44），R8b（`deck 2.90`，单次）1.39 / 1.33 / 1.39（邻区间 1.20 / 1.13 / 1.10、1 s 1.28 / 1.13 / 1.29）。终态（`deck 3.40`）同一构建两次实测（`r8c-trans` / `r8d-trans`）最大 ÷ 全中位：clear → rain 1.22–1.45、thunderstorm → clear 1.28–1.30、clear → overcast 1.41–1.54（两次相邻帧 MAD 最大 4.86–5.73 / 6.45–6.48 / 4.01–4.56；邻区间 1.03–1.34、1 s 抽样 1.13–1.30，两次全部进线）。读法（如实）：截屏法有测量噪声 —— 同一构建两次测量的「最大 ÷ 全中位」相差 0.02–0.23（clear → rain 0.23、thunderstorm → clear 0.02、clear → overcast 0.13）；每次截屏的真实过渡增量 Δtr 在 0.008 / 0.032 两级交替，两次逐区间 MAD 的相关系数仅 0.05–0.22；单次的 1.54 与 1.41 是同一构建；按单次口径 clear → overcast 一次过线、一次超线（1.54 > 1.5），`deck 2.90` 与 `deck 3.40` 统计等效（早段略快使早段 MAD 略升、云盖带更慢使带内略降），`deck 3.40` 的反向对 thunderstorm → clear 两次都更低（1.28–1.30 对 2.90 的 1.33），故取 `deck 3.40` 为终值；两次都稳定的指标是邻区间比与 1 s 抽样比。对照：检查方 R2 数据（硬开关时期）clear → rain 2.88、thunderstorm → clear 2.10，其「无跳变」对照 rain → thunderstorm 1.41；硬开关已由 R7 的 `deckW` 连续混合消除，配速后现水平与 1.41 的对照同级。中途改目标时 `_from` 是当前插值态 → 云量连续无跳变；`transition` 读数仍线性 0..1；过渡到点 / 立即生效分支仍是目标的逐位拷贝。纯函数与常量留在 `src/effect/WeatherMath.ts` 深路径（不进 barrel）。

**既有特效的增量（零回归：不调用新方法时逐位不变）**

- `Weather`（`src/effect/Weather.ts` + `src/shaders/WeatherShader.ts`，uniform 192 → 224 → 240 → 256 → 384 B，只在末尾追加 `tint @192` + `wind @208` + `look @224` + `view @240`（W2-R4：xy = 视口像素尺寸、w = 屏幕空间雨丝开关）+ W4 的 8 个 vec4：`lit @256`（xyz 太阳项颜色、w 受光模式开关）、`sky @272`（xyz 天光 + 雾光项 = ambient + fog·fogAmount、w 前向散射增益）、`sunDir @288`（xyz 指向太阳的单位方向、w 世界锚定 + 连续密度开关）、`drift @304`（xyz 世界格漂移相位、w 降水强度）、`anchorX @320` / `anchorY @336` / `anchorZ @352`（xyz 世界固定的盒轴、w 盒中心沿该轴相对相机的偏移）、`proj @368`（xy = 透视系数 A = far/(near−far)、B = far·near/(near−far)）；导出 `WEATHER_PARAMS_FLOATS = 96`；前 256 B 偏移逐位不动，旧路径新槽每帧显式写 0）：
  - `setColor(rgb)`：本实例（雨或雪）的粒子颜色改由 uniform 传入（线性 RGB），缺省值 = 旧常量 `RAIN_COLOR / SNOW_COLOR`；
  - `setWind({ dirDeg, speedMs })`：风是世界固定的（ENU「吹向」+ 米/秒），每帧在 `execute` 里用相机位置的局部东北天基换算到粒子盒局部轴；雨同时改为沿**大地法向**下落。**没调用过 = 旧相机轴常量风**（WGSL 旧表达式逐字保留在 `else` 分支）；
  - `setNearFade(startM, endM)`：离相机太近的粒子按 smoothstep 淡出（`style.zw`，缺省 0 = 关）；`WeatherSystem` 自动配置 —— 雨固定 `[1.2, 4.0]` m（`WEATHER_RAIN_NEAR_FADE_M`，与 `rainSizeScale` 无关），雪 `WEATHER_SNOW_FLAKE_M × snowSizeScale × [4, 14]`（缺省倍率 12 → 4.8 → 16.8 m）；
  - `maxCount`（`WeatherOptions`，缺省雨 20000 / 雪 8000）：传了即开启增强观感（`WeatherSystem` 路径：雨 8000 / 雪 16000）——雨 alpha 0.35→0.34、雪 alpha 0.8→0.9；**屏幕空间定尺雨丝**（增强路径 `view.w = 1`）：把粒子中心与沿速度前移 `streakLen` 的点投影到 NDC、在像素空间取方向，线宽 `RAIN_PX_WIDTH = 1.25 px`、线长 `clamp(投影长度, RAIN_PX_LEN_MIN = 30, RAIN_PX_LEN_MAX = 64) px`（线宽与线长都乘 `pxScale = clamp(view.y / 720, 0.75, 2.5)` 做分辨率 / HiDPI 缩放；线长再乘每实例随机 `mix(0.75, 1.25, rainHash(seed.w·61 + seed.x·13.7))`，片元 alpha 再乘每实例随机 `mix(0.70, 1.00, rainHash(seed.y·47 + seed.z·29.3 + 5))` 的 flat varying `alphaScale`（旧路径 / 雪恒 1.0））→ 720p 下任何机位都是 30–64 px（×0.75–1.25）× 1.25 px 的细斜线（长宽比中位 ≈ 21–23:1、≥ 20:1 占多数；近处不成板、远处不消失、不受「速度沿视线被透视压扁」影响、也不再是等长等亮的「针幕」）；方向 = 世界点 `world` 与沿速度前移 `streakLen` 的点分别乘 `viewProj` 投到 NDC 得 `n0 / n1`，`dirRaw = (n1 − n0)·0.5·view.xy`（NDC 差 × 半视口像素 → 含宽高比的真实像素向量），归一化即 `dirPx`、`perpPx = (−dirPx.y, dirPx.x)` 为其屏幕垂线（中心在近平面后 / 投影为零时取屏幕向下 (0, −1) 并整 quad 裁掉）；`RAIN_THICKNESS_SCALE_CAP = 3`（粗细按 `min(sizeScale, 3)` 封顶 → 0.18 m）只对旧路径 / 世界尺寸下界有意义；增强雪 55 m 内按距离封顶屏幕尺寸；风速 ≥ 9 m/s 时雪花 quad 沿水平风向拉伸 2–4×（`look.x`，缺省 1 = 关）呈横向吹雪条带；不传 → 旧常量与旧 WGSL 路径逐位不变（12 / 90 页）。
  - `anchored`（`WeatherOptions.anchored?: boolean`，缺省 `false` = 旧路径逐位不变；`WeatherSystem` 以 `anchored: true` 构造雨 / 雪；只读 `anchored`）：**世界空间锚定 + 连续密度**。粒子盒仍跟着相机，但格位相位由世界坐标决定（着色器 `wmod(seed·size + drift, size) − size/2`，`drift @304` 的 xyz 由 CPU 以 f64 每帧算好；**W4-R2 起 drift 是 ∫v dt 的分数相位**：`_phaseFrac += v·dt / S (mod 1)`（v = 沿锚定盒轴的速度、S = 当前生效盒尺寸），`driftX = wmod(fracX·Sx − camX, Sx)`、`driftZ = wmod(fracZ·Sz − camZ, Sz)`、`driftY = wmod(fracY·Sy − (camY + loY), Sy)`（`loY` = 盒底相对相机；密集盒竖向锚在地面，原盒时与旧式同分布；米，乘 `m2u` 写槽）→ 相机平移时雨滴 / 雪花留在世界原位、转头时下落方向不随相机转；阵风逐帧改速时粒子按实际累计位移前进（旧式 `wmod(速度·t − 相机世界坐标, size)` 在 `time` 钉死的取证帧里会随阵风漂移）。世界固定的盒轴在首帧建立（x = 相机水平右、y = 大地法向、z = 水平前），`wind @208` 的 xyz = 沿锚定盒轴的速度、w = 连续密度绘制比例（旧路径 0）。实例数不再 `round(maxCount·intensity)` 跳变，而按 `ceil(maxCount·min(1, intensity + WEATHER_DENSITY_SOFT_BAND))` 绘制（`WEATHER_DENSITY_SOFT_BAND = 0.04`），每实例保留权重 `keep = clamp((intensity + 带宽/2 − 名次) / 带宽, 0, 1)`（名次 = 实例哈希 × 绘制比例）乘进 alpha（权重 0 的整个 quad 裁掉）→ 强度连续变化时密度连续、期望保留数仍 = `maxCount·intensity`；需要每帧 `setCamera`，参考系在首帧建立，相机飞出上百公里后可重建 `Weather` 重置。
  - **步长规则（W4-R2；相位积分与盒权重平滑共用）**：`dt = time − 上一帧 time`；`time` 钉死（`dt = 0`）/ 回退（`time < 上一帧`）/ 非有限 → 不推进相位、盒权重保持（钉死 `time` 的取证帧严格静止；非有限 `time` 不污染基准，下一次有限 `time` 仍按与上一帧的差推进）；大跳只补 `maxPhaseStepSec = 0.5 s`。首帧 `_phaseFrac = 0`。实测（雨、水平风 5 m/s 向东、dt = 0.1 s）：竖向位移 −0.9000 m（9 m/s 下落）、水平两轴各 −0.3535 m。
  - **近地密集盒（W4-R2；`src/effect/Weather.ts` 导出常量 `WEATHER_NEAR_GROUND_BOX`、纯函数 `resolveAnchoredBox(ctx: AnchoredBoxContext): AnchoredBoxParams`、类型 `AnchoredBoxParams { sx, sy, sz, cx, cy, cz, weight, visibleFraction }` / `AnchoredBoxContext { areaW, areaH, areaD, fx, fy, fz, aglM, tanHalfFovY, visibleFractionAt?, visibleFraction? }`）**。**大白话**：锚定盒本来是挂在相机前方的大盒子（缺省 800 × 600 × 800 m，盒心在相机前向 400 m）；相机贴着地面往下看时盒子大半埋进地下，8000 条雨丝里看得见的不到 1 条。现在遇到这种情况就把盒子压扁成贴在地面之上、刚好罩住可见范围的小盒子，粒子数、颜色、WGSL 全不变 → 屏上雨丝 / 雪花变多、低空不再「没雨」。**启用条件**：`anchored: true`，且 `scene.sampleTerrainHeight` 可用、相机离地高度 `agl`（相机椭球高 − 相机正下方地形高，每帧采一次）> 0.05 m；否则一律原盒（尺寸 = `area`，缺省 800 × 600 × 800 m，盒心 = 前向 × depth/2）—— 旧非锚定路径不经此段。**决策**：预测器把 `predictSamples = 640` 个确定性 R3 低差异样本均匀撒在候选盒内，用相机真实 `viewProj` 投影（含近平面裁剪），累加「地面以上（相机大地法向上 ≥ −agl）· 在视锥内且 NDC 软边 `predictEdgeBand = 0.006` 内 · 近距淡出权重」的平均值 = 该盒的「可见占比」。原盒预测 `p0 ≥ 阈值` → `weight = 0`（盒槽与无地形时逐位相同）；否则 `p1 = 预测(w = 1) ≤ 阈值` → `weight = 1`；不然 `bisectIterations = 6` 次二分 `w` 使预测 ≈ 阈值（w 分辨率 2⁻⁶ ≈ 0.016）。阈值（判定与压缩目标同值 → 跨阈值连续、无密度台阶）：雨 `visibleFraction = 0.06`、雪 `snowVisibleFraction = 0.01`（雪是屏幕尺寸封顶的软绒毛，密集盒里每片面积是远景小雪的约 10 倍，同 0.06 会白幕）；缺预测器、`aglM` 为 null / 非有限 / ≤ 0、预测给 NaN / Infinity → 原盒。**几何（`w ∈ (0, 1]`；米，锚定盒轴 x = 水平右 / y = 大地法向 / z = 水平前）**：`pitch = asin(fy)`、`hv = atan(max(tanHalfFovY, 0.01))`、`topElev = pitch + hv`（视锥顶射线仰角）；竖向可见带 `loVis = −agl + floorMarginM(0.35)`、`hiVis = max(0, tanTop·halfD·(1 + fh))`（`tanTop = topElev > 0 ? min(tan(min(topElev, 1.3)), 8) : 0`，`fh = hypot(fx, fz)`，`halfD = areaD/2`）、`Svis = max(hiVis − loVis, minBandM = 3.0)`、`sy = areaH·(1 − w) + Svis·w`、`lo = lo0·(1 − w) + loVis·w`（`lo0` = 原盒底相对相机）、`cy = lo + sy/2`；横向只在顶射线落到地面（`topElev < −1e-4`）且落地较近时收缩：`dVis = agl / (−tan topElev)`（否则 ∞）、`ratio = dVis / (halfD·(1 + fh))`、`hGate = 1 − smoothstep(horizGateLow 0.45, horizGateHigh 0.80, ratio)`、`wh = w·hGate`、`Lvis = clamp(horizontalK 1.55·dVis, horizontalMinM 40, max(areaW, areaD))`、`centre = 0.5·dVis`、`sx = areaW·(1 − wh) + Lvis·wh`（`sz` 同理）、`cx = idCx·(1 − wh) + centre·(fx/fh)·wh`（`cz` 同理，`idC*` = 前向 × halfD）。**时间平滑**：`_boxW` 首帧直接取目标 w；之后 `w += (w目标 − w)·(1 − exp(−dt / boxSmoothSec 0.25))`（`dt ≤ 0` 保持）；`w < 1e-3` 吸附 0（盒槽逐位回原盒），`w > 1 − 1e-4` 吸附 1。仅 `w > 0` 时才写盒尺寸（`boxSize.xyz`）与盒心（`anchorX/Y/Z.w`）；实例数 `ceil(maxCount·min(1, intensity + 带宽))`、受光色、alpha、WGSL 全不变。**标定**（16:9 1280×720、fov 60° 横；R2 对账脚本实测，`I = 0.6` 时屏上可见实例期望数）：原盒预测可见占比（雨）ground 0.191 / A60 0.083 / mid 0.318 / far 0.308 → ground / A60 / mid / far 的雨雪全部 `w = 0` 原盒（可见雨丝 ≈ 908 / 439 / 1523 / 1521，雪 ≈ 1847 / 835 / 3184 / 3105）；A60 俯角 −20°：雪原盒预测 0.036 ≥ 0.01 仍原盒（可见 362），同机位雨（0.036 < 0.06）只竖向压缩为 800 × 376.3 × 800 m、盒心 (0, −92.5, 375.9) m（横向 800 不变；可见 ≈ 268）；**C12（离地 12 m、俯角 −30°）雨 `w = 1` → 盒 87.4 × 11.7 × 87.4 m、盒心 (0, −5.8, 28.2) m**（按公式 1.55 × 顶射线落地距离 ≈ 56.4 m ≈ 87.4 m、竖向 [地面 + 0.35, 相机高] = [−11.65, 0] m；旧盒可见雨丝 < 3 条 → 新盒 ≈ 302，为 A60 的 0.69 倍，暴雨 I = 1.0 同盒 ≈ 537）；**C12 雪（阈值 0.01）≈ 126.4 × 43.8 × 126.4 m、盒心 (0, −16.4, 45.6) m**，可见雪花 ≈ 92 片（旧盒 < 3 片）；drone30（离地 30 m、俯角 −25°）雨 ≈ 381.6 × 34.1 × 381.6 m（可见 ≈ 343）、drone30 俯角 −20° 雨 800 × 96.5 × 800 m（只竖向压缩，可见 ≈ 309）、drone60（离地 60 m、俯角 −30°）雨 ≈ 445.7 × 72.3 × 445.7 m（可见 ≈ 287）。**开销**（对账脚本 node 实测 `Weather.execute` 全量 CPU）：C12 压缩 ≈ 59 µs/帧、drone30 二分 ≈ 74 µs/帧、A60 识别原盒 ≈ 12.5 µs/帧。上列可见实例数 / 开销为单次实测代表值：实例种子随机 → 可见数逐次波动约 ±5%（C12 雪 N ≈ 90，波动 ±10）；CPU 耗时为 node 实测、随机器 / 负载波动（多次运行 C12 49–66 µs、A60 10.5–15 µs）。
  - `setLighting(light: WeatherLighting | null)`（W4 受光色，下一帧生效；不调用 = 旧 tint 常量路径逐位不变；只读 `lit`）：`WeatherLighting = { sunColor, sunScale?, ambient, fog, fogAmount?, sunDir? }`（线性 RGB；`sunScale` 缺省 1、`fogAmount` 缺省 0；`WeatherLighting` 为公共导出类型，自 `src/index.ts` 导出）。颜色 = `sunColor·sunScale·kSun + ambient + fog·fogAmount`，太阳项再乘前向散射增亮 `1 + kScatter·pow(saturate(dot(viewDir, toSun)), 8)`（`toSun` = `sunDir`；`kSun` 雨 0.35 / 雪 0.25，`kScatter` 雨 3.0 / 雪 1.5；不给 `sunDir` 该项为 0）→ 迎着太阳看雨丝发亮、背光不增。入参**先整体校验再写入**：非对象抛 `TypeError`，颜色通道非有限 / 非 `[r, g, b]`、`sunScale` / `fogAmount` 非有限、`sunDir` 非有限或零向量抛 `RangeError`，抛错不改状态；颜色钳 [0, 4]、`sunScale` 钳 [0, 4]、`fogAmount` 钳 [0, 1]、`sunDir` 归一化。传 `null` 回到旧 `tint` 常量路径（`setColor` 设定的颜色）。
  - `setSoftParticles(on: boolean)`（W4 软粒子淡出；`Weather` 上缺省关、不调用即零回归；只读 `softParticles` = 当前是否**真正启用**、`softError` = 最近一次校验失败原因）：开启后改用独立绑定组（binding 0 uniform + binding 1 `texture_depth_2d` 场景深度）与独立 WGSL 变体 `weatherShaderSoftParticles()`；`Weather.execute` 的通道本就是只读深度附件（`depthStencilAttachment` 只写 `view` + `depthReadOnly: true`，**不设 `depthLoadOp` / `depthStoreOp`** —— WebGPU 规范要求只读时两者必须保持 undefined，多写会让每次 `beginRenderPass` 校验失败、整帧作废）→ 同一 pass 里把这张只读深度附件直接作纹理采样（WebGPU 允许，不需要 `depthCopy`）。片元用同一组透视系数反解线性视距 `viewDist = B / (A + depth)`（A = `proj.x`、B = `proj.y`），场景与粒子视距差 `smoothstep(0.3, 1.2, (distScene − distPart)·W4_EARTH_SCALE_M)` 由 0 淡入到 1（`SOFT_FADE_NEAR_M = 0.3` / `SOFT_FADE_FAR_M = 1.2` m）→ 粒子扎进地形 / 物体前 1.2 m 起渐隐、不再被深度测试硬切；在 GPU validation 作用域里建 BGL + 管线，校验未通过 / 失败 / 深度视图不可采样时自动退回硬件深度测试（`softParticles` 保持 false，只告警一次，不抛错）；旧布局（旧 BGL / 旧模块 / 旧管线）始终保留；幂等，`destroy` 后 no-op。**显式 opt-in、缺省关，`WeatherSystem` 不启用**：`WeatherSystemOptions.softParticles` 缺省 `false`（传 `false` / 不传都不调 GPU，旧命令流不变），仅显式传 `true` 才对两个实例调 `setSoftParticles(true)`（opt-in 后仍可能因校验 / 深度视图不满足而自动回退，`Weather.softParticles` 反映是否真正启用）；基础模块不含任何纹理绑定（旧页面不受影响）。
- `FogEffect`（`src/effect/WeatherFx.ts` + `src/shaders/WeatherFxShader.ts`，UBO 16 → 32 → 44 → 60 floats / 240 B，依次追加 `camRight @64`、`camUp @80`（w = 地平线抬升量）、`camFwd @96`、`camFov @112`（tanHalfFovX/Y、天空仰角 E0、skyVeil，< 0 = 未启用新天空公式）、`fogFields : array<vec4<f32>, 3>` @128/@144/@160（每槽 `[sigma, heightM, floorAltM, weight]`，权重和为 1，未用槽 0）；**W5-D1 末尾再追加 4 个 vec4（@176 B 起）**：`fogScatter @44`（`[sunDir.xyz（世界 / 归一化 ECEF，指向太阳单位向量）, gain k]`，w ≤ 0 = 关）、`fogSunCol @48`（`[sunColor.rgb（线性辐射）, 0]`）、`fogPhase @52`（`[HG g1, HG g2, 双叶混合权重, 0]`，缺省 0.6 / −0.3 / 0.25 = `FOG_SCATTER_G1 / G2 / MIX`，与体积云 `vcDualPhase` 同值）、`fogFlow @56`（`[风平流位移东(米), 北(米), 流时间(秒, 诊断), 噪声幅度 amplitude]`，w ≤ 0 = 关）；导出 `WEATHER_FX_UNIFORM_FLOATS = 60`、`WEATHER_FX_FOG_FIELDS = 3`、`WEATHER_FX_FOG_FIELD_OFFSET = 32`、`WEATHER_FX_SCATTER_OFFSET = 44`、`WEATHER_FX_SUNCOL_OFFSET = 48`、`WEATHER_FX_PHASE_OFFSET = 52`、`WEATHER_FX_FLOW_OFFSET = 56`（×4 = 字节 176 / 192 / 208 / 224）；未调用新 API 时前 44 槽逐位不变、追加 16 槽每帧先清零再按需写入；旧 density 路径启用新 API 时把相机基写进旧版恒 0 的 16..26 与 28、29（30/31 仍 0；不调用新 API 仍全 0）；`cameraPos.w` 复用作 `maxOpacity`、`viewport.z` = `mist`（诊断）、`viewport.w` = `skyAttenB = skyVeil·(1 − mist)`、`camRight.w / camFwd.w` = 权重平均 H / floor（仅诊断，着色器改读 `fogFields`）；`params.w` 仍是模式开关；W2-R2 另加 `setSkyVeilE0(rad)` / 只读 `skyVeilE0`（`camFov.z` 读实例 E0，缺省 = `WEATHER_FOG_SKY_E0_RAD` 逐位不变））：
  `setFogFields(fields, maxOpacity = 1, mist = 0)`（端点雾场，见上）、`setSkyVeil(skyVeil | null, horizonLift = 0, skyAttenB?)`、`setVisibilityM(m, art?)`（内部转调 `setExtinction(σ, 1)`，σ = art × 3.912 / m）、`setExtinction(sigmaPerM, maxOpacity = 1)`（单端点 `H = 0, w = 1`）、`setMaxOpacity(t)`、`setHeightScaleM(heightM, floorAltM = 0, mist = 0)`、`setColor(rgb)`（线性 RGB）、`setSkyTint(t)`、**W5-D1 新方法**：`setScatter(s: FogScatter | null)` / 只读 `scatter`、`setFlow(f: FogFlow | null)` / 只读 `flow`、`setFlowTime(tSec)` / 只读 `flowTimeSec`（三者不被 `setFogFields / setExtinction / setParams / setDensity / setColor` 复位 → `WeatherSystem` 每帧在 `setColor` 之后下发；返回 / 读取均为副本）、只读 `visibilityM / visibilityArtFactor / extinction / maxOpacity / heightScaleM / floorAltM / fogMist / skyVeil / skyAttenB / horizonLift / fogFields`（`extinction / heightScaleM / floorAltM` 读数为权重平均）。能见度模式与旧 `density`
  路径互斥，以最后设置者为准（`setParams / setDensity` 回到旧路径）；旧 `density` 表达式与旧 `skyTint` 平铺原样保留（新天空公式只在 `skyVeil !== null` 时生效）。
- `WeatherMath`（`src/effect/WeatherMath.ts`）：新增 `FogField` / `WeightedFogField` 类型与 `fogFieldSigmaAt(field, hPix, hCam)`、`blendFogFields(fields, hPix, hCam)`（与着色器 `fogFieldSigma` 同式）；`WeatherSystem.fogFieldBlend` 只读返回当前端点雾场权重（≤ 3 个 `{ sigma, heightM, floorAltM, weight }`）；W5-D1 另加 `fogHenyeyGreenstein(cosTheta, g)`、`fogDualPhase(cosTheta, g1 = FOG_SCATTER_G1, g2 = FOG_SCATTER_G2, mix = FOG_SCATTER_MIX)`、`fogFlowOffsetM(windDirDeg, windSpeedMs, timeSec) → { eastM, northM }`（接口 `FogFlowOffsetM`）—— 见下「体积感雾（W5）」。公共导出增量：`fogDualPhase / fogHenyeyGreenstein / fogFlowOffsetM`、`WEATHER_FX_SCATTER_OFFSET / WEATHER_FX_SUNCOL_OFFSET / WEATHER_FX_PHASE_OFFSET / WEATHER_FX_FLOW_OFFSET`、`FOG_SCATTER_G1 / FOG_SCATTER_G2 / FOG_SCATTER_MIX / FOG_SCATTER_PHASE_NORM`、`FOG_NOISE_MAX_AMP / FOG_NOISE_SCALES_M / FOG_NOISE_WEIGHTS / FOG_NOISE_OCTAVE_OFFSETS / FOG_NOISE_FADE_LO / FOG_NOISE_FADE_HI / FOG_NOISE_REF_VIEWPORT_H` 与类型 `FogFlowOffsetM / FogScatter / FogFlow` 已进 barrel（`src/index.ts`）；`WEATHER_FX_UNIFORM_FLOATS`、`WEATHER_FX_FOG_FIELD_OFFSET` 仍只在 `WeatherFxShader.ts` 模块内导出。
- `LightningEffect`：`autoStep`（缺省 `false` = 现状；`true` 时 `execute` 用 `time` 参数差值推进，钳 ≤ `LIGHTNING_AUTO_STEP_MAX_DT` = 0.1 s）、
  `onStrike?: (strength) => void`（只在主击触发，双闪第二击与自动序列不重复回调）、只读 `flashLevel`（0..1，包络峰值归一化）；`strike(intensityScale)` 缩放本次闪击；自动节拍为无记忆指数间隔 `chance = 1 − exp(−dt / meanIntervalSec)`（dt 钳 ≤ 0.1 s，帧率无关；只读 `autoTimerSec` 仅作「距上次自动击」诊断量）；类缺省包络 `decay 0.08 / afterglow 0.5` 不动，`WeatherSystem` 自建实例设为 `0.14 / 0.30`（双闪概率 0.20；云是体积云宿主时余辉 0.24、双闪 0.15）。
- `AtmosphereSky.sunIntensity`（读写器）、`CloudLayer` 的 `coverage / density / windDeg / windSpeed / tintLow / tintHigh / overcast / eastDir / northDir` 只读器、`setTint(low, high)`、`setOvercast(amount)`（0..1，缺省 0 = 现状：`params0.w` 与烘焙 `CloudShadowParams.params.w` 同步下发，同值不重传；`cloudDensity` 阈值 `mix(thrBase, −0.50, overcast)`、远场 alpha 衰减 `mix(0.62, 0.08, overcast)`、`densityEff = y + (max(y, 1) − y)·overcast`（overcast = 1 时云密度 ≥ 1 → alpha 封满）、地平线渐隐带 `×(1 − 0.96·overcast)` 且下沿 `elLo = 0.015 − 0.050·overcast`（overcast = 1 → 下沿 −2.0°、−1.76° 即全量，云盖到地平线以下约 2°；overcast = 0 全部逐位退回旧式）；云体着色另按云底亮度自适应压冷：`stormDark = (1 − smoothstep(0.10, 0.32, luma(mCol)))·overcast`、`stormGain = mix((1,1,1), (0.80, 0.86, 0.96), stormDark)`、`mCol ×= stormGain`（远场混色项同乘；只压暗云——雷暴 / 暴雨 / 阴约 −15%、偏冷，亮灰白云与雪景不受影响；overcast = 0 逐位不变））。
- **地表湿 / 积雪 / 积水 / 雨滴涟漪 / 溅水（天气 W3，R2 终态；`src/scene/passes/LightingPass.ts` + `src/shaders/LightingShader.ts`，不新增 shader 变体）**：

  **大白话**：下雨时地面先变湿、变暗，水面反出天光发亮；雨越大，朝上的低洼处先积起一汪汪水，映出天空和太阳的高光；近处水面能看到雨滴砸出的一圈圈涟漪和波峰闪点，最近的朝上表面还能看到溅起的小水花。天晴地干（缺省全 0）时这些一律不算，画面和以前逐字节一样；雨雪混下或积雪（`snowCover ≥ 0.25`）时不再起涟漪 / 溅水。

  **专业说明（R2 终态；常数以源码字面值为准）**：TS 调参表 `WEATHER_SURFACE_TUNING`（`src/shaders/LightingShader.ts`，42 个键，模块内导出、未进 barrel）与 WGSL `WX_*` 常量块逐项同值，`tests/effect/weatherSurface.spec.ts` 钉住 TS↔WGSL 一致。R2 重标定的原因：暗天光下积水只压黑反照率 + 极窄反射，几乎看不见甚至越湿越暗 → 改为「天光代理 proxy 尺度的 Fresnel 反射 + 更宽的 F0 / 幂 / 增益 + 宽瓣太阳高光并封顶 + 放大涟漪与溅水」，并给反射类项加远距衰减防远眺泛亮。
  - **API 与 UBO（32 B，未变）**：`LightingPass.setWeatherSurface({ wetness?, snowCover?, precipIntensity? })`（钳 [0, 1]、非有限按 0、三项都没变直接返回、只写 UBO 不重建管线；`destroy()` 后 no-op）。`WeatherSurfaceParams` = 2 × vec4：`params @0` = `[wetness, snowCover, precipIntensity, tileIndexX]`、`anim @16` = `[timeSec, camRelX, camRelZ, tileIndexZ]`；常量 `WEATHER_SURFACE_UBO_BYTES = 32`、`WEATHER_SURFACE_PARAMS_FLOATS = 8`、`WEATHER_SURFACE_OFFSETS = { params: 0, anim: 16 }`、`WEATHER_TILE_M = 16`、`WEATHER_TIME_WRAP_SEC = 4096`；`packWeatherSurface(p, timeSec = 0, anchor = null)` 打包 8 floats（时间回绕 `[0, 4096)` s 保 f32 相位精度，缺省 / 非法按 0，返回 `Float32Array<ArrayBuffer>`）。UBO 绑在全部 16 个基础变体（+ 16 个 PBR 变体）共有的组 0 binding 2（`minBindingSize = 32`）；新建缓冲零初始化 = 缺省全 0。时间由 `LightingPass` 自持（`performance.now() / 1000`，不可用时退回 `Date.now() / 1000`；`WeatherSystem` 不参与）；`WeatherSystem._applySurface` 每帧传 `{ wetness, snowCover, precipIntensity: max(s.rainIntensity, s.snowIntensity) }`（湿 / 雪为限速后的材质态读数）。
  - **组 0 binding 3 只读深度**：`@group(0) @binding(3) var gWeatherDepth : texture_depth_2d`（`texture: { sampleType: 'depth' }`，仅 FRAGMENT；`LightingPass._createCameraBindGroup` 绑 `gbufferPass.textures.depthView`，缺 depthView 的测试桩不发该条）。它只在天气激活分支里被 `textureLoad`：用场景深度 + 投影反解相机相对位置 `relW`（同 CSSM 接收端公式）—— G-Buffer 的 `worldPos` 纹素是归一化 ECEF（±0.38 m 量化），不够亚米级涟漪 / 溅水用。`resize()` 只立即重建 BG1 并给组 0 打脏标记（不破坏「resize 只重建 G-Buffer 组」的既有契约），下次 `execute` 开头才用新 G-Buffer 的 depthView 重建 BG0（binding 3 换新视图），之后不再重建。激活期间（任一参数 > 0）`execute` 每帧用当前时间 + 锚点重传 UBO；未激活时 0 次额外上传（零写、零开销）。
  - **世界锚定的 16 m tile 坐标**：`weatherTileAnchor(camX, camZ)`（纯函数，f64）：`tileNorm = WEATHER_TILE_M / 6378137`，`tileX = floor(x / tileNorm)`、`relX = x − tileX·tileNorm`（z 同理）→ 相机所在 16 m tile 的整数索引 + tile 内局部坐标（负坐标 / 大坐标一致，`tile·tileNorm + rel` 还原相机位置）。`updateCamera` 每帧在相机 UBO 去重 early-return 之前更新锚点。着色器：`localRaw = (anim.yz + relW.xz)·6378137`（米），`carry = floor(localRaw / 16)`，`l = localRaw − carry·16`（tile 内局部米坐标，0..16），`tile = (params.w, anim.w) + carry` —— 跨 tile 连续、世界锚定，相机平移不带动花纹；`distM = length(relW)·6378137` 为片元视距。
  - **tile 噪声（高精度）**：`weatherTileHash(i)` 先把整数格索引 `mod 4096` 再进 `weatherHash21`（tile 索引可达 4e5 × 格数，大整数直接乘会丢 `fract` 精度）；`weatherTileVnoise(l, tile, cells)` 格索引 = `tile·cells + floor(l·cells / 16)`（相邻 tile 边界取同一格哈希）+ 值噪声 + smoothstep 插值。积水分布场 `weatherPuddleField(l, tile) = weatherTileVnoise(l, tile, 2)·0.70 + weatherTileVnoise(l, tile, 8)·0.30`（8 m 大斑块 + 2 m 细碎 → 0..1）。
  - **逐片元准备 `weatherSurfacePrepare(rawNormal, rawWorldPos, px)`**：`fs_main` 只在 `weatherSurface.params.x > 0 || .y > 0` 时调用；unlit 像素（`dot(rawNormal, rawNormal) < 0.5`）直接返回、不参与。结果写进 `var<private>` 逐片元状态 `gWeatherActive / gWeatherUp / gWeatherWetMask / gWeatherSnow / gWeatherPuddle / gWeatherRipple / gWeatherSplash / gWeatherWet / gWeatherRippleCrest / gWeatherFarFade`（初值全 0），同一片元内先 prepare 后 albedo / 辐射读取（PBR 二次调用复用同一组值）。`up = saturate(N·大地法向)`（归一化 ECEF 下大地法向 = `normalize(worldPos)`）、`liquid = 1 − snow`。
  - **湿与积雪（波 A 的 W2-F6 / W2-R2 原式保留）**：`wetMask = wet·(0.35 + 0.65·smoothstep(0, 0.6, up))`，反照率 `× mix(1, 0.62, wetMask)`（`weatherWetFactor`）；积雪 `weatherSnowAmount(snowCover, up, noise01) = clamp(snowCover·1.35, 0, 1) · smoothstep(0.42, 0.98, up + 0.55·(noise01 − 0.5))`，`noise01 = weatherSnowField(worldPos.xz) = weatherSnowNoise(xz·2000)·0.62 + weatherVnoise(xz·6000 + (3.1, 7.7))·0.38`（`weatherSnowNoise(p) = weatherVnoise(p)·0.65 + weatherVnoise(p·2.03 + (17.3, 9.1))·0.35`），雪 → 反照率 `mix(albedo, (0.82, 0.85, 0.90)·relief, snow)`（`relief = clamp(luminance(base) / 0.30, 0.55, 1.12)`）。
  - **积水（W3-R2）**：`pudAmt = smoothstep(0.35, 0.90, wet)`（纯函数 `weatherPuddleAmount(wetness)` 同式：R2 提前起量 —— 毛毛雨 0.50 少量、中雨 0.85 近乎成片、暴雨 1.00 满）；仅当 `pudAmt > 0 && distM < 20000 m` 时 `gWeatherPuddle = clamp(pudAmt · smoothstep(0.42, 0.64, n) · smoothstep(0.55, 0.90, up) · liquid, 0, 1)`（朝上表面 + 噪声成片阈值 + 积雪处不积水；20 km 外跳过）。反照率 `a = mix(a, (0.04, 0.05, 0.06), gWeatherPuddle·0.85)`（未变；`gWeatherPuddle` 仍按原式算出供反照率用，只在辐射端两处乘远距衰减）。
  - **雨滴涟漪（W3-R2）**：`rainOnly = 1 − smoothstep(0.06, 0.25, snowCover)`（积雪 ≥ 0.25 归零）；`rippleAmt = clamp(precip·1.2, 0, 1) · wet · liquid · rainOnly`（纯函数 `weatherRippleStrength(precipIntensity, wetness, snowCover = 0)` 同式：precip = 0 或 wet = 0 恒 0、雪景归零、在 1/1.2 处封顶）。仅当 `rippleAmt > 0 && distM < 140 m` 时叠两层 `weatherRippleLayer(l, tile, cells, time, rate, radiusM) -> vec3`（xy = `dir·ring` 法线梯度，z = 有符号环幅 `ring`）：A 层 `cells = 8`（2 m 格）`rate = 0.85` Hz、`radiusM = 0.52`；B 层 `cells = 16`（1 m 格）`rate = 1.4` Hz、`radiusM = 0.30`；`r2 = rA·0.62 + rB·0.38`。每格随机落点 `center = 0.3 + 0.4·(h1, h2)`（相对格宽），`ph = fract(time·rate + h1·7.31)`、环半径 `ringR = ph·radiusM`，`ring = sin((dist − ringR)·48)·exp(−dist·5.5)·(1 − ph)·smoothstep(0, 0.04, dist)`，返回 `vec3(dir·ring, ring)`。门控与淡出 `rfade = rippleAmt · smoothstep(0.15, 0.60, up) · (1 − smoothstep(40, 140, distM))`（40 m 起淡、140 m 归零：亚像素环纹不参与 → 远处不闪）；**法线扰动** `gWeatherRipple = tang(r2.x, 0, r2.y) · (rfade · 0.42)`（`tang = n3 − N·dot(n3, N)`，只进 `nW = normalize(N + gWeatherRipple)`，不改能量）；**波峰闪点** `gWeatherRippleCrest = clamp(max(r2.z, 0)·rfade, 0, 1)`（只取正环峰，供辐射加色）。
  - **溅水（W3-R2）**：`weatherSplashAt(l, tile, time)` —— **1.0 m 格**（每 tile `cells = 16`），每格随机相位 `h`、周期 `1.0 s`、生命 `0.34 s`（`life = 0.34 / 1.0` 周期）：`cyc = floor(time/1.0 + h)`、`ph = fract(time/1.0 + h)`、`gate = weatherTileHash(base·0.37 + (cyc·1.7 + 11, cyc·2.3 + 5))`（每周期重抽）、`splashOn = select(0, 1, ph < life && gate > 0.45)`（55% 格每周期出环）；`age = ph / life`；中心 `center = 0.36 + 0.28·(h2, h3)` m（环含高斯尾不越 1 m 格界）；亮环半径 `R = age·0.30 m`（0 → 0.30 m 线性扩散）、环宽 `WX_SPLASH_WIDTH = 0.05 m`：`u = (dist − R)/0.05`、`ring = exp(−u²)·(1 − age)`，返回 `ring·splashOn`。着色器：`rainGate = clamp(precip·1.2, 0, 1) · wet · rainOnly · liquid`，仅当 `rainGate > 0.02 && distM < 60 m` 时 `distFade = 1 − smoothstep(22, 60, distM)`（22 m 内全强、60 m 渐隐）、`gWeatherSplash = clamp(sp · rainGate · distFade · smoothstep(0.35, 0.80, up), 0, 1)`（只雨、朝上表面）。
  - **天光代理 `weatherSkyProxy()`**：`m = max(c.r, c.g, c.b)`（`c = lights[0].color.rgb`）、`tint = m > 1e-3 ? c / max(m, 1e-4) : (1.0, 0.97, 0.92)`（灯被压到 0 时退回基准灯色方向）、`proxy = tint · lights[0].ambientIntensity` —— 显示域尺度的「天光漫射强度」代理（旧写法 `lightColor × ambientIntensity` 含强度，只有约 1/4.8）。
  - **环境色 `weatherEnvColor(dir, upW)`**：非 AP 变体（示例 144 实走）= `weatherSkyProxy() · mix(1.6, 1.0, smoothstep(0, 0.6, clamp(dot(dir, upW), 0, 1)))`（`envHorizon 1.6 / envZenith 1.0`：反射越贴地平线越亮、朝上 ≥ 0.6 归 1.0）；AP 变体 = `clamp(atmAerialColor(dir, upW, normalize(aerialParams.sunDir)), max(proxy·0.75, 0.02), max(proxy·2.2, lo + 0.04))`（`envApLo 0.75 / envApHi 2.2`：暴雨 / 雷暴天 LUT 很暗、晴天又可能很亮 → 按代理钳幅，下限保暗天光积水可读、上限防过曝白爆）。
  - **远距衰减（R2-far）**：`gWeatherFarFade = mix(1.0, 0.20, smoothstep(220, 1000, distM))`（`farFadeLoM 220 / farFadeHiM 1000 / farFloor 0.20`）：220 m 内全强、1 km 起只剩 20%。**只乘四项新增反射类项**：湿膜 Fresnel 反射、积水 env 反射、积水太阳高光（在封顶之前）、涟漪波峰闪点。**不乘**：湿反照率（含积水水色 mix 与湿压暗）、非 PBR Blinn 湿光泽、sheen（`proxy·wetMask·0.04`，量级与前版几乎相同）、溅水（自带 22 → 60 m 淡出）。原因：近景验收（ground / A60 / C12）之外按距离衰减，避免远眺地面整体泛亮。
  - **辐射 `weatherSurfaceRadiance(normal, viewDir, worldPos)`**（`gWeatherActive > 0.5` 才 `color += …`；共用量 `pbrAtten = mix(1.0, 0.35, gWeatherPbr)`、`wetGain = mix(0.70, 1.45, gWeatherWet)`、`nW = normalize(N + gWeatherRipple)`）：
    - ① **非 PBR 湿膜 Blinn 光泽（未变）**：`eWet = mix(32, 180, wetMask)`、`kWet = mix(0.3, 1.4, wetMask)`，逐灯 `gain = pow(max(dot(nW, H), 0), eWet)·kWet − gGlobeSpecScale·pow(max(dot(N, H), 0), 32)·0.3` → `spec += max(gain, 0)·light.color·max(dot(N, L), 0)`，整体 `× liquid`（地表 `gGlobeSpecScale = 0` 取全额；legacy 图元只补「湿后 − 旧有」增量）。
    - ② **湿膜（非积水）天光**（`wetFilm = wetMask·(1 − gWeatherPuddle)·liquid > 0` 时；PBR / 非 PBR 都加）：sheen = `proxy · (wetMask · 0.04 · liquid · pbrAtten)`（不乘远距衰减）；Fresnel 反射 = `env(reflect(−V, nW)) · (Fw · wetFilm · wetGain · 0.38 · gWeatherFarFade · pbrAtten)`，`Fw = 0.02 + 0.98·(1 − clamp(dot(nW, viewDir), 0, 1))^5.0`（`filmF0 0.02 / filmPow 5.0 / filmGain 0.38`；`wetGain` 让反射随湿度继续上升）。
    - ③ **积水**（`gWeatherPuddle > 0`）：`F = 0.08 + 0.92·(1 − clamp(dot(nW, viewDir), 0, 1))^3.5`（`puddleF0 0.08 / puddlePow 3.5`）；env 反射 = `env(reflect(−V, nW)) · (F · puddle · wetGain · 1.05 · gWeatherFarFade · pbrAtten)`（`puddleGain 1.05`）；太阳高光逐灯 `pow(max(dot(nW, H), 0), 220)·light.color·max(dot(N, L), 0)` 求和 → `min(sun · (puddle · 4.0 · gWeatherFarFade · pbrAtten), 0.9)`（`puddleSunPow 220 / puddleSunGain 4.0 / puddleSunCap 0.9`；逐通道封顶，fade 在封顶前）。
    - ④ **涟漪波峰闪点**：`proxy · (gWeatherRippleCrest · 0.30 · gWeatherFarFade · pbrAtten)`（`rippleCrestGain 0.30`）。
    - ⑤ **溅水亮环（自发光加色）**：`(proxy · 0.34 + lights[0].color · 0.12) · gWeatherSplash`（`splashSkyGain 0.34 / splashSunGain 0.12`）。
  - **PBR 像素**（`PBR_MATERIAL_LOAD` 内，未变）：`gWeatherPbr = 1`；粗糙度 `rWetP = mix(gRoughness, 0.12 + 0.25·gRoughness, gWeatherWetMask)` → `gRoughness = mix(mix(rWetP, 0.04, gWeatherPuddle), 0.6, gWeatherSnow)`；基色走 `weatherLitAlbedo(线性基色, …)`；两处 `f0 = mix(mix(PBR_DIELECTRIC_F0, albedo, metallic), 0.02, gWeatherPuddle)`（`pbrDirectLight / pbrIndirect`）。GGX / IBL 本体仍用原法线 N；上列附加项除 ⑤ 溅水外均经 `pbrAtten = 0.35` 衰减（sheen 同乘）。
  - **噪声预算**：积水场 2 次 tile 值噪声（共 8 次 `weatherTileHash`；仅 `wet ≥ 0.35`、20 km 内、未积雪）；涟漪 2 层各 2 次 `weatherTileHash`（仅 `distM < 140 m`、在下雨、湿、未积雪）；溅水每格 4 次 `weatherTileHash`（仅 `distM < 60 m`、`rainGate > 0.02`）；积雪分布场（3 次 `weatherVnoise`）只在 `snowCover > 0` 时算，纯雨景 0 次且结果与代入 0 逐位相同。
  - **零值恒等 / 雪景**：缺省全 0 → `weatherSurfacePrepare` 不被调用、所有 `gWeather*` 保持 0 → `weatherLitAlbedo` 原样返回 base、`gWeatherActive = 0` 不进辐射分支、PBR 分支不进 → 旧画面逐位不变；`snowCover ≥ 0.25` → `rainOnly = 0` → 涟漪 / 溅水精确 0（雪反照率公式未动）。
  - **真机自测数据（主会话自测，非检查方结论）**：A60 隐藏降水的 heavyRain 帧：均值 50.57（湿关 25.23）、湿开 − 湿关 hi8 79.45% / hi15 59.03% / hi25 42.98% / dark8 0% / max +79.4 / min −2.3、localHi10 18.48% / localHi20 5.54%；rain 均值 50.49 / hi8 81.38% / localHi10 17.27%；drizzle hi8 46.55%；固定光照扫湿 hi8% 8.98 → 30.18 → 78.15 → 81.61；隐藏帧闪烁 MAD 0.0035–0.0082。far 地面带：clear 101.81 / rain 73.49 / thunderstorm 36.19 / snow 120.49 / fog 107.32（R1：101.77 / 71.87 / 34.32 / 120.70 / 107.86）。C12 隐藏降水逐帧瞬态：rain 5.6k–7.3k px/帧、heavy 12.0k–16.4k px/帧，dry / snow / blizzard 0。
  - **联动（R2）：预设微调** 抬近地雨景可读性 —— `heavyRain` `sunScale 0.15 → 0.21`、`ambientScale 0.50 → 0.60`、`exposureScale 0.80 → 0.85`；`rain` `exposureScale 0.85 → 0.88`（`sunScale 0.22`、`ambientScale 0.60` 未变）；其余预设与字段未动。单调性保持：`sunScale` 严格递减（… 毛毛雨 0.30 > 中雨 0.22 > 暴雨 0.21 > 雷暴 0.14），`ambientScale` / `exposureScale` 非增（毛毛雨 0.70 / 中雨 0.60 / 暴雨 0.60 / 雷暴 0.49；0.88 / 0.88 / 0.85 / 0.80）。
  - **导出与测试**：`WEATHER_SURFACE_TUNING` 与 `WEATHER_SURFACE_UBO_BYTES / WEATHER_SURFACE_PARAMS_FLOATS / WEATHER_SURFACE_OFFSETS / WEATHER_TILE_M / WEATHER_TIME_WRAP_SEC / weatherPuddleAmount / weatherRippleStrength / weatherTileAnchor / packWeatherSurface` 均导出在 `src/shaders/LightingShader.ts`（**深路径，不进 barrel**，公共导出无新增）；`LightingPass.setWeatherSurface` 是公开方法。测试 `tests/effect/weatherSurface.spec.ts`（18 条：32 B UBO 打包 / 偏移表 / 阈值纯函数 / tile 锚点 / 激活期间每帧重传且未激活 0 次上传 / resize 后惰性重建 BG0 / TS `WEATHER_SURFACE_TUNING` ↔ WGSL `WX_*` 逐项一致 / 32 个变体都声明绑定且新计算全在缺省关闭分支内）。

### 体积云 `VolumetricClouds`（W2；`src/effect/VolumetricClouds.ts` + `src/effect/CloudNoise.ts` + `src/shaders/VolumetricCloudShader.ts`）

**大白话**：以前的云（`CloudLayer`）是贴在一层「云层球壳」上的二维噪声，有云量、明暗和漂移，但云没有「厚度」——
太阳从侧面照不进云里，也长不出雷暴那种高云塔；它仍然保留，`WeatherSystem` 两种云都驱动。体积云换成一层真的有厚度的三维云：
相机射线从云底穿到云顶时一路采样三维噪声，每一步再朝太阳走几步，算「阳光被前面的云偷走多少」——所以云顶迎光发亮、云底发灰、
云边有银边、厚云内部有层次；再按天气把它捏成积云 / 层云 / 积雨云三种形状，并把云的影子每帧烘成一张阴影贴图投到地面。

**专业说明（最终实现与缺省值）**：

- 三段 WGSL（`src/shaders/VolumetricCloudShader.ts`，各自独立编译；参数 UBO `VcParams` = 384 → 400 B / 25 × vec4<f32>（W6 末尾追加 `bolt @384`：xyz = 闪电落点在锚点局部 ENU 的米坐标（与 `camPosL` 同锚点），w = 方位强度 0..1），偏移单一来源 `VC_PARAMS_OFFSETS`（`VC_PARAMS_UBO_BYTES = 400`、`VC_PARAMS_OFFSETS.bolt = 384`）；每帧顺序 = 云影 compute ③ → raymarch ① → 全分辨率合成 ②）：① `VC_RAY_WGSL` 低分辨率时域 pass —— 全屏三角，每纹素沿视线在云层壳内 raymarch（光线步进），与上一帧重投影的历史做 3×3 邻域钳制混合，写两张 RT：`rayA/rayB`（rgba16float：rgb = 内散射亮度 L，a = 透射率 T）与 `distA/distB`（r16float：散射加权平均命中距离 d̄，米；无云 = 0）；② `VC_COMPOSITE_WGSL` 全分辨率合成 —— 双线性上采样 L / T / d̄，读场景深度得 `sceneDist`，`w = 1 − smoothstep(0.97·sceneDist, 1.03·sceneDist, d̄)`（d̄ = 0 → w = 0），输出预乘 alpha `(L·w, (1 − T)·w)`，混合 one / one-minus-src-alpha 叠在已合成场景之上（天空之后）—— 山前的低云能遮山、山后的云被山挡住；透射率 > 0.998 且没有命中距离的像素直接输出全 0（无云处场景逐位不变）；③ `VC_SHADOW_WGSL` 云影 compute（见下「云影」）。密度函数（形状 / 高度剖面 / 侵蚀）写在文件内常量 `VC_DENSITY_WGSL` 一段里，ray 段与云影段各自拼接它（不写两份）；光照函数在同文件的 `VC_LIGHT_WGSL` 段（只有 ray 段拼接）。
- 噪声（`src/effect/CloudNoise.ts`，纯 CPU、确定性）：启动时一次性生成两份可平铺的 3D 体素（所有频率取整数周期 → 三轴无缝平铺；`createCloudNoise(seed?)` 缺省种子固定，同种子逐字节相同）—— 形状 64³ RGBA8（`CLOUD_SHAPE_NOISE_SIZE`；R = Perlin-Worley：4 倍频 Perlin fbm 用低频 Worley fbm 重映射 `remap(perlin, 0, 1, worleyFbm, 1)`，G/B/A = 倒置 Worley 三个倍频，周期 4 / 8 / 16）与细节 32³ RGBA8（`CLOUD_DETAIL_NOISE_SIZE`；四级倒置 Worley，周期 4 / 8 / 16 / 32）；`prepare()` 上传为 `texture_3d`（`rgba8unorm`，repeat + linear，`mipmapFilter: 'linear'`），两份纹理都带 3 级盒式 mip（`VC_NOISE_MIP_LEVELS = 3`：每级 2×2×2 邻域逐通道平均，形状 64³ → 32³ → 16³），被 raymarch / light march / 云影三处共用。标定周期（`VC_CALIBRATION`）：形状 `shapePeriodM 12000` 米（竖向拉伸 `shapeVerticalStretch 1.25`，见下条）、细节 `detailPeriodM 600` 米（随风 `detailWindFactor 1.6` 倍、向上 `detailUpwardMs 3` m/s 漂移，云形缓慢演化）。形状 / 天气纹理统一按 `shapeLod 0.75` 采样（落在 mip 0 与 mip 1 之间）：64³ 里周期 16 / 32 的 Perlin 每周期只占 4 / 2 个纹素、是孤立尖峰，三线性插值会把它们拉成直边；盒式 mip 抹平尖峰 → 团块轮廓圆滑。在 CPU 生成的原因：WebGPU 核心能力不保证 3D 存储纹理可写。
- 云形与密度（R5 起**乘式密度**；着色器文件 `src/shaders/VolumetricCloudShader.ts` 内的公共密度段 `VC_DENSITY_WGSL`，ray pass、light march 与云影 compute 共用同一份文本）：`密度 ∝ shape × P(h)`，云底 / 云顶的可视轮廓是光学厚度 τ ≈ 1 的等值面，由三维噪声与高度剖面共同决定 → 成团、圆润，不再是对噪声做水平切割。① 形状 `base`：三维**各向同性**采样 —— 纹理坐标 `((p.x, p.y, p.z) − 风偏移) / shapePeriodM`，竖向再除以 `shapeVerticalStretch 1.25`（竖向特征只比水平大约 1.25 倍 → 三维团块，不是竖直棱柱）；`lowFbm = g·0.625 + b·0.25 + a·0.125`（Schneider 2015），`base = clamp(remap(r, lowFbm − 1, 1, 0, 1) + shapeOct2Amp 0.5·(base2 − shapeOct2Mid 0.84), 0, 1)`，其中 `base2` 是**同一张形状纹理**按 `shapeOct2Freq 3.0` 倍频率、错位偏移 `(0.37, 0.71, 0.19)` 再采一次的同式结果（中频第二倍频：约 0.5–1 km 的圆拱团块叠在大团块的边界上 → 菜花状云顶 / 云底；大团块饱和到 1 的云芯不受影响）。② 云量阈值 `thr = clamp01(coverageThreshold(coverage) + thresholdBias)`：不是字面的 `1 − coverage`，而是按 base 场 3D 体素分位点标定的分段线性映射 `VC_COVERAGE_THRESHOLD_KEYS`（coverage 0 / 0.05 / 0.2 / 0.45 / 0.6 / 0.8 / 0.86 / 0.9 / 0.95 / 1 → 阈值 1.0 / 0.985 / 0.915 / 0.85 / 0.82 / 0.76 / 0.66 / 0.58 / 0.55 / 0.54，纯函数 `coverageThreshold(c)` 插值）再叠加云型 `thresholdBias` —— 字面阈值在 coverage 0.45 时已近乎满天。③ 等效阈值 `thrEff = clamp(thr − anvil·0.12·smoothstep(0.6, 1, h) + weatherGap·(1 − coverage)·(1 − W), 0, 0.999)`（云砧项：`anvil > 0` 的积雨云在顶部放宽阈值 → 云在顶部横向铺得更开，**不**缩放水平坐标；天气项见下条，`coverage = 1` 时为 0），`shape = saturate((base − thrEff) / (1 − thrEff))`。④ 高度剖面 `P(h)`（`h` = 归一化高度 `(alt − bottomM) / (topM − bottomM)` 钳 0..1，`W` = 着色器的云带 / 晴区掩码 `w`，`deckW` = 云盖权重见下条）：`P(h) = bottom(h) × mix(deckP, cbP, tw)`，其中 `deckP = mix(1 − smoothstep(startEff, endEff, h), 1, topWeight)` 是非积雨云 / 柱间低云盖的顶部因子、`cbP` 是积雨云的塔体 + 云砧剖面（见「积雨云真三维单体（W2-R9）」）—— 底部 `ramp = smoothstep(h0, h0 + bottomGrad, h)`、`h0 = bottomLift·(1 − W)`，`bottom(h) = mix(ramp, mix(deckBase 0.55, 1, ramp), deckW)`（零散云 `deckW = 0` 是云底密度渐起的 `ramp`；云盖 `deckW = 1` 的层底因子直接是 `deckBase`，不再从 0 渐起；三种云型当前 `bottomLift` 都是 0）；顶部：`tw = clamp(anvil / 0.35, 0, 1)`（积雨云强度：`anvil 0.35 → tw = 1`；积云 / 层云 `anvil 0` → `tw = 0`。R9 起全部积雨云专属项都由 `tw` 门控，`tw = 0` 时逐项逐位等于原式），`startEff = topStart·(1 − 0.55·tw·(1 − W))`、`drop = towerDrop 0.60·tw·(1 − W)`、`endEff = max(topEnd − drop, startEff + 0.10)`、`fall = 1 − smoothstep(startEff, endEff, h)`、`deckP = mix(fall, 1, topWeight)`（这里的 `W` 是着色器里的 `w`：云盖 `deckW = 1` 时 `w = smoothstep(weatherLo 0.8, weatherHi 0.9, S)`，`S` 为结构场）。非积雨云（`tw = 0`）：`startEff = topStart`、`endEff = topEnd`、`P = bottom × deckP` —— 积云 `topStart 0.10 → topEnd 0.52`、层云 `0.12 → 0.42`，`topWeight 0` → 到 `topEnd` 密度因子收到 0、`1` = 顶部不衰减。积雨云（`tw > 0`）的 `deckP` 只是「柱间低云盖」那一支：`W → 1`（强对流柱内）`startEff = 0.55`、`endEff = max(1.0 − 0, 0.55 + 0.10) = 1.0`；`W → 0`（柱间）`startEff = 0.55 × 0.45 = 0.2475`、`endEff = max(1.0 − 0.60, 0.2475 + 0.10) = 0.40` —— R9 起积雨云剖面 `topWeight = 0`，`deckP` 在 `endEff` 真正收到 0（旧值 0.10 留的顶部余量会把柱间低云盖的密度铺到 9.1 km 壳顶、俯视被切平）；塔体 / 云砧的顶面改由 `cbP` 给出（下条「积雨云真三维单体（W2-R9）」）。
- 云盖权重与结构场（天气场 / 结构场都只随水平位置变化、随风漂移）：① 云盖权重 `deckW`（R7-A）：纯函数 `deckWeight(coverage) = smoothstep(deckWLo 0.64, deckWHi 0.90, coverage) ∈ 0..1`，CPU 每帧算好写进 `VcParams.profile3.w`（取代旧的 `coverage > 0.8` 硬开关；常量 `deckCover` / WGSL `VC_DECK_COVER` 与剖面的 `cellVeil` 字段都已删除）。所有「云盖 vs 零散云」的差异在着色器里都按 `deckW` **连续混合**，没有任何以云量为条件的分支 → 云量在过渡中跨过阈值时两侧着色逐帧连续，不再单帧闪变。按预设的 `cloudCover`：晴 0.05 / 多云 0.45 / 雾 0.60 → `deckW = 0`（纯零散云）；雪 0.90 及更高的阴 / 毛毛雨 / 雨 / 暴雨 / 雷暴 / 暴雪 → `deckW = 1`（纯云盖）；过渡中（云量由 `WeatherSystem` 按感知配速推进，见「云量过渡的感知配速」）连续经过 0.64–0.90 的过渡带 —— 云盖成形带里画面变化最剧烈，配速在这里放慢到 1/3.4。② 天气强度 `W`（`vcWeatherBase`）：形状纹理按 `weatherFreq 0.142857`（= 1/7，周期 ≈ 84 km、特征 ≈ 15–40 km）水平再采一次（竖向切片 `weatherSliceZ 0.37`、偏移 `(0.4, 0.3)`，按 144 页机位挑的），取同一个 base 场，`W = smoothstep(weatherLo 0.8, weatherHi 0.9, baseW)`；晴区把阈值再抬最多 `weatherGap 0.22 × (1 − coverage)` → 云成带、晴区成片（没有它「多云」在远眺里会看成「阴」）。它是零散云的天气场（`deckW < 0.999` 时才采）。③ 云盖结构场 `S`（`vcDeckStruct`，`deckW > 0.001` 时才采）：形状纹理按 `deckStructFreq 1.1`（周期 = 12000 / 1.1 ≈ 10.9 km）、另一竖向切片 `0.71`、错位偏移 `(0.23, 0.61)` 再采一次，base 场过 `smoothstep(deckStructLo 0.70, deckStructHi 0.95, b)` → `S ∈ 0..1`。它与云量无关、始终起伏（coverage = 1 的雨 / 雷暴也读得出团块）。着色器里的云带 / 晴区掩码 `w = mix(smoothstep(weatherLo 0.8, weatherHi 0.9, 天气场), smoothstep(weatherLo 0.8, weatherHi 0.9, S), deckW)`（零散云取天气场、云盖取结构场）。结构场暗度 `st = mix(stBase, towerM, tw)`：`stBase = S^deckStructGamma 0.45`（< 1 → 中段更暗、亮槽更集中）；`towerM = smoothstep(towerLo 0.42, towerHi 0.80, S)`（对流柱掩码），`tw = clamp(anvil / 0.35, 0, 1)` 同上条 —— R7-B 的 `towerDrop 0.60 / towerLo 0.42 / towerHi 0.80` 三个常数 R9 仍在用；R7-B 的柱顶提亮系数（按 `h` 撤掉压暗的那一项）与旧「塔暗度」项已被 R9 删除，塔缘的「向阳侧亮」改由柱内 light march 与逆光银边 `rim` 决定（见「积雨云真三维单体（W2-R9）」）。积云 / 层云 `tw = 0` → `st = stBase`；积雨云 `tw = 1` → 柱内（`S ≥ 0.80`）`st = towerM = 1`、槽里（`S ≤ 0.42`）`st = 0` —— 比 `S^0.45` 陡，亮暗分明的对流柱与柱间云盖。④ 云盖三路同向调制（都按 `deckW` 连续混入，`deckW = 0` 时逐项退回零散云原式）—— `S = 0` 槽 / 间隙：亮、侵蚀深、透光多；`S = 1` 致密云团 / 云柱：暗、侵蚀浅、挡光。非积雨云（`tw = 0`）这三项就是原式：环境项 `cell = mix(1, mix(deckStructBright 2.2, deckStructDark 0.03, st), deckW)`；侵蚀幅度 `erodeScale = mix(1, mix(deckStructErodeGap 1.6, deckStructErodeCore 0.55, S), deckW)`；light march 的透光系数 `leak = mix(1, mix(deckStructExtGap 0.07, deckStructExtCore 1.3, st), deckW)`（τL 乘它）。积雨云（`tw > 0`）三项各自再按 `tw` 混入积雨云分支：`cell = mix(1, mix(deckCell, cbCell, tw), deckW)`（`deckCell = mix(deckStructBright 2.2, deckStructDark 0.03, st)`）、`erodeScale = mix(1, mix(deckStructErodeGap 1.6, deckStructErodeCore 0.55, S), deckW) × towerErode`、`leak = mix(1, mix(leakDeck, leakCb, tw), deckW)`（`leakDeck = mix(deckStructExtGap 0.07, deckStructExtCore 1.3, st)`）—— `cbCell / towerErode / leakCb` 见「积雨云真三维单体（W2-R9）」。
- 细节侵蚀与云盖不透明：① 细节侵蚀（`vcDensity`；`sdf = shape × P(h) ≤ 0` 时直接 0、不采细节纹理）：细节 Worley `wfbm = r·0.533333 + g·0.266667 + b·0.133333 + a·0.066667`，wispy → billowy 翻转 `billow = mix(wfbm, 1 − wfbm, clamp(h × billowGain 2.5, 0, 1))`（Schneider 2015），`erosion = billow × erodeAmt × (1 + h × erodeHeightGain 0.6)`，`erodeAmt = erode(云型) × (1 − lodErode 0.9·lod) × erodeScale`（`erodeScale` = 上条的结构场调制 `mix(1, mix(1.6, 0.55, S), deckW)`：云盖槽里更深、致密团块更浅；R9 起再乘 `towerErode = mix(1, cbTowerErode 0.7, towerHit)`、`towerHit = smoothstep(towerLo 0.42, towerHi 0.80, deckS) × tw` —— 积雨云对流柱里的侵蚀深度只有柱间的 0.7 倍、塔体更致密；`tw = 0` → `towerHit = 0`、`towerErode = 1`，逐位不变）；距离 LOD `lod = smoothstep(lodStartM 18000, lodFullM 45000, t)` → 远处只剩低频形状，不出亚像素碎片。软过渡：`body = saturate((sdf − erosion) / (1 − erosion))`、`d = smoothstep(0, 1, body × densityGain 1.15)`（云缘密度以零斜率渐起、云芯饱和到 1）。② 云盖不透明（按 `deckW` 连续混入）：层底剖面因子 `bottom = mix(ramp, mix(deckBase 0.55, 1, ramp), deckW)`（掠射视线不会整段落在密度坡里穿过去）；`sdf > 0` 处的密度下限 `floorD = deckFloor 0.5 × min(1, sdf / 0.4)`，最终密度 `mix(d, max(d, floorD), deckW × floorW)`，`floorW = mix(1, 1 − smoothstep(cbFloorTopLo 0.36, cbFloorTopHi 0.50, h), tw)` —— 云盖（`deckW = 1`）处侵蚀后的密度不低于下限，「暗云柱 / 亮槽」的层次只由光照（结构场三路调制）实现，不靠透明度；零散云（`deckW = 0`）仍是 `d`。积雨云（`tw = 1`）的密度地板只在低云盖 / 云底保留：`h ≤ 0.36` 全额、`0.36 → 0.50` 之间 `smoothstep` 渐撤、`h ≥ 0.50` 没有地板 → 云砧 / 塔顶由侵蚀噪声刻成团块状（俯视有起伏），低云盖仍不透明；`tw = 0` → `floorW = 1`、`deckW × floorW = deckW`，逐位不变。③ R5 的单体薄纱系数 `cellVeil` 已从 `CloudTypeProfile` 删除（剖面 8 字段）；`VcParams.profile3.w` 现在放的是云盖权重 `deckW`。
- 步进与光照（`VC_RAY_WGSL`；本条的常量名 = `VC_CALIBRATION` 的同名字段）：① 等距步长 `ds = len / steps`，样点 `t = t0 + (k + jitter)·ds`，起点整步抖动（interleaved gradient noise + 帧号黄金比例偏移）；光程从壳层入口 `t0` 起只取 `maxDistM 9000` 米（high 档 64 步 → 140.6 m/步）；视线光学厚度 `τ > tauExit 8.0` 即停；最远绘制距离随云盖权重连续外推：`renderMax = renderMaxM 55000 × (1e9 / 55000)^(deckW²)` —— 零散云（`deckW = 0`）在 55000 米停步（更远的云已被霾色淹没，不出地平线碎屑带），云盖（`deckW = 1`）不截断（一路铺到地平线、不漏蓝天），过渡带按指数连续变化、没有单帧台阶（`deckW` 0.06 → 约 57 km、0.33 → 约 160 km）。② 消光 `σ = densityScale × d`（`d` = 侵蚀后的密度，`densityScale = 0.06 × (1 + darknessDensityGain 0.5·cloudDarkness)`）；能量守恒积分 `L += T·Sc·(1 − e^{−σ·ds})`、`T *= e^{−σ·ds}`（`Sc` = 本样点的散射颜色，见 ⑤–⑧）。③ light march（`vcLightOpticalDepth(p, jit, lod, S)`）：朝太阳方向取 `lightSteps` 步，步长 `lightStepBaseM 30` 米起逐级 ×`lightStepGrowth 2.0`、起点半步抖动（high / medium 6 步覆盖 1890 米，low 4 步 450 米），走出壳层即停，得朝太阳方向光学厚度 τL；所有云型都读侵蚀后的密度（结构场 `S` 取主样点处的值、光程内视为常数；侵蚀刻出的团块间凹缝对光 march 可见：凹缝 / 薄处 τL 小 → 受光发亮，厚处 τL 大 → 只剩多次散射的灰蓝）。云盖项按 `deckW` 连续混入：light march 的距离 LOD `mix(lod, max(lod, deckLightLod 0.6), deckW)`、`τL × leak`（透光系数，见上条）、太阳项软上限 `lit = litRaw / (1 + litRaw·deckW / capEff)`，`capEff = mix(deckLitCap 0.12, cbTopCap 0.6, tw × towerM)`（`tw = 0` → `capEff = deckLitCap 0.12` 逐位不变；积雨云对流柱里上限不分高度抬到 0.6 → 受光面实打实地亮，见「积雨云真三维单体（W2-R9）」）—— 云底是连续的中等亮度 + 大尺度厚暗 / 薄亮，不是「暗灰底 + 锐利白斑」。④ 透射能量 `E(τL) = oct0 + octN`（单位太阳辐射下朝视线方向散射的能量，已含相函数）：`s0 = 双叶HG·e^{−τL}`、`oct0 = s0 / (1 + s0 / sunSoftCap 0.06)`（单次散射前向项软上限：朝太阳的正向尖峰被压到 ≤ 0.06 相函数单位 → 银边是柔和渐变）；`octN = (1/4π)·(0.9·e^{−τL/2} + 0.81·e^{−τL/4} + 0.729·e^{−τL/8}) + 0.35 / (1 + τL / 6)^1.6`（多重散射 octave 近似 `msA 0.5 / msB 0.9 / octaves 4` = 单次散射 + 3 个多重散射项，Hillaire 2016 / Frostbite；再加漫射泄漏 `msDiffC 0.35 / msDiffT 6.0 / msDiffP 1.6`：厚云里按 τL 缓慢衰减的太阳漫射光 → 柱子越厚越暗的宽渐变）。E 对 τL 单调递减、处处连续（云内明暗连续过渡，不用会在 τL ≈ 0.55 处翻转的 Beer-Powder）。双叶 Henyey-Greenstein 相函数（`phaseG1 0.6` 前向银边 / `phaseG2 −0.3` 后向，前向叶权重 `phaseMix 0.25`）。⑤ 太阳项 `sunColor = SUN_TINT (1.0, 0.97, 0.92) × sunGain × sunCal 0.45 × sunIntensity × (sunIntensity / referenceSunIntensity 5.5)^(sunResponse 0.6 − 1)`；环境项 `ambient × ambientGain × ambientCal 0.53 × ambEff^ambientResponse 0.5`（`ambEff = (1 − darknessAmbientLoss 0.35·cloudDarkness) × lum(ambient) / lum(DEFAULT_AMBIENT (0.62, 0.6014, 0.5704))`），着色器里再乘 `mix(ambientBottom 0.7, ambientTop 1.0, h) × exp(−ambientDepthK 0.15·τ) × mix(ambientCore 0.5, 1, 1 − dRaw) × cell`（`τ` = 已走进云内的视线光学厚度、`dRaw` = 侵蚀后密度、`cell` = 上条的结构场项（零散云恒 1；积雨云另有 `cbCell`，见「积雨云真三维单体（W2-R9）」）：云底略暗、云芯致密处暗、被侵蚀掏薄的缝隙透亮）；响应指数 < 1 让云底亮度随天气变暗得比直射光慢（否则阴 / 雨 / 雷暴整片死黑）。⑥ 闪电内亮：`flash0 = flashIn × flashGain 18.0 × (0.25 + 0.75·w²) × (1 − flashCore 0.6·smoothstep(0.5, 1, sdf)) × (0.5 + 0.5·h) × d`（`flashIn` = `setLightningFlash` 传入的 0..1；天气强处的高团块亮、致密云芯压暗、云顶更亮、乘密度 → 只在云体内发光，团块之间有亮芯 / 暗缝，不是整屏加白；这是非积雨云 `tw = 0` 的式子 —— 积雨云自 R9b 起把发光用的密度换成 `dFlash` 并再乘 `mix(1, cbFlashMul 2.1, tw)`，见「积雨云真三维单体（W2-R9）」⑥）—— **W6（波 D）把这一整项记作 `flashBase`（R2：驱动源改为 `boltDrive = max(vc.misc.x, directional)`，不再直接用 `vc.misc.x`），并令 `flash0 = flashBase × flashAtten`**：`directional = clamp(vc.bolt.w, 0, 1)`、`boltDhM = length(p.xy − vc.bolt.xyz.xy)`（`dH` = 采样点到落点的水平距离，米）、`boltRel = boltDhM / VC_BOLT_RADIUS_M`、`boltAtten = VC_BOLT_BASE 0.10 + VC_BOLT_GAIN 1.55·exp(−(boltRel·boltRel))` = `0.10 + 1.55·exp(−(dH/1600)²)`（dH = 0 → 1.65；dH = 1600 m → ≈ 0.670；3200 m → ≈ 0.128；≥ 4800 m → ≈ 0.100 底光）→ 落点正上方整根云塔显著更亮、水平远侧回落到 `VC_BOLT_BASE 0.10` 底光（波 F-D 把 `VC_BOLT_GAIN` 从 2.40 下调到 1.55：`0.10 + 1.55 = 1.65` 落在软上限 1.8 以内 —— 通道列云体不再被 ACES 肩部推成成片近白，给云内放电细丝留出对比度余量）；`flashAtten = select(1.0, mix(1.0, boltAtten, directional) + haloA·VC_DISCHARGE_ION_GAIN 0.30·directional, directional > 0)`（`haloA` = 云内放电通道的电离晕，见 ⑦）、`flashBase = boltDrive × VC_FLASH_GAIN(18) × flashMask × dFlash × mix(1.0, VC_CB_FLASH_MUL 2.1, tower)`、`flash0 = flashBase × flashAtten`；`directional = 0`（未调用 `VolumetricClouds.setLightningBolt` / 关闭）→ `boltDrive = vc.misc.x`、`flashAtten = 1.0` → 与旧式逐位一致；`directional > 0` 且 legacy 整层闪为 0（直接 `bolt.strike({ seed })`）→ `boltDrive = directional`，云只按方位项发光；只改云内发光、不是整屏加白，见下「闪电本体 `LightningBolt`（W6）」与「波 D R2 隔离 / 验证配方与主会话实测」；再过软上限 `flash = flash0 / (1 + flash0 / flashCap 1.8)`（R7-C：亮隙不饱和成纯白，保留暗团层次与蓝白渐变），乘颜色 `(0.8, 0.85, 1.0)`。⑦ 云盖色调：`tone = mix((1, 1, 1), deckTone (0.93, 0.98, 1.07), deckW)`，乘在太阳项 + 环境项上（中性偏冷的灰，抵消太阳 / 天光的暖色偏 → 雷暴落在暗蓝灰）。⑧ 远场大气透视：`aerial = (1 − e^{−t / aerialDistM 48000}) × aerialGain 0.5 × mix(1, deckAerialScale 0.45, deckW)`（云盖的远场雾色权重 × 0.45 → 近 / 中距离的云底保留自身灰度与团块结构，不被雾色洗成一片），`fade = 1 − smoothstep(mix(fadeStart 0.86, cbFadeTop 0.55, tw × above), 1, (t − t0) / maxDist)`，`hazeW = 1 − (1 − aerial)·fade`，散射颜色 `mix(S, hazeColor, hazeW)` —— 默认只收敛颜色、不淡消光（远云仍遮挡后方）；唯一例外是 R9 的 `endFade`（只对积雨云且相机在云层之上生效，见「积雨云真三维单体（W2-R9）」）；太阳在地平线以下（局部 `sunDirL.z ≤ 0.01`）无直射。
- **积雨云真三维单体（W2-R9 / R9b；WGSL 常量 `VC_CB_* / VC_ANVIL_* / VC_TOWER_LEAK` 与 `VC_CALIBRATION` 的 `towerLeak … cbRimSide` 及 `cbFlashMul / cbFlashSkel / cbFlashSdf` 同名逐值对账）**：全部由 `tw = clamp(anvil / 0.35, 0, 1)`（着色器里就叫 `tower`）门控 —— 积云 / 层云 `anvil 0 → tw = 0`，下面每一处 `mix(原式, 积雨云式, tw)` 都退回原式、薄纱加数为 0、银边分支不进入、`endFade ≡ 1`，**非积雨云逐位不变**（单测在真实噪声上取 44928 个采样点〔6 组云型 × 云量 × 24 × 24 水平格 × 13 层高〕用 `Object.is` 与 R7 原式逐位比对；`cloudTypeMix` 过渡中 `anvil` 逐帧线性插值 → `tw ∈ (0, 1)` 连续混入、没有台阶）。只有积雨云 `anvil 0.35 → tw = 1` 整项生效；`towerDrop 0.60 / towerLo 0.42 / towerHi 0.80` 沿用 R7-B，其余都是 R9 新常数。下文高度按 144 页 / 缺省的 `bottomM 3900 / topM 9100`（层厚 5200 m，0.01 层厚 = 52 m）折算。
  - ① **几何：云底 / 塔顶 / 云砧**（`vcShapeSdf` 返回 `vec4(sdf, w, S, base2)` —— 第 4 分量 `base2` 就是上条「云形与密度」① 的形状第二倍频场，供塔顶起伏用，不新增采样；`vcHeightProfile(h, w, S, base2)`）。**对流柱掩码** `towerM = smoothstep(towerLo 0.42, towerHi 0.80, S)`。**云底**：`liftCb = cbBaseLift 0.075 × (1 − towerM)`、`rampCb = smoothstep(liftCb, liftCb + cbBaseGrad 0.06, h)`、`bottom = mix(bottomDeck, rampCb, tw)` —— 塔芯（`towerM = 1`）`liftCb = 0`，云底从层底 3.9 km 往下垂；柱间 / 柱缘（`towerM = 0`）云底抬高 0.075 层厚 = 390 m、软坡 0.06 层厚 = 312 m → 仰视是向下垂落的圆拱云底，不再是水平切板。**薄纱**（抬升区下方的碎云幕；`vcShapeSdf` 里按同一条坡就地重算 `rampVeil`）：`veilAdd = cbVeil 0.012 × tw × (1 − rampVeil)`、`sdf = shape × P(h) + veilAdd` —— 与形状噪声无关的加性密度下限；在云盖里（`deckW = 1`、`h < 0.36`）再被密度地板抬到 `max(d, floorD) = 0.5 × 0.012 / 0.4 = 0.015`，雷暴（`cloudDarkness 0.83`）下 `σ = 0.06 × (1 + 0.5 × 0.83) × 0.015 ≈ 1.27e-3 /m`：陡视线在满额段只穿过约 390 m → τ ≈ 0.5（再加 312 m 软坡约 0.2，与柱间盖同色，不改变云底的圆拱轮廓）；掠射视线穿几 km → τ 远超 `tauExit 8.0`（9 km → ≈ 11.5）→ 远眺低仰角的云盖铺到地平线、不漏背景色。**塔顶**：`dome = smoothstep(cbDomeLo 0.30, cbDomeHi 0.70, base2)`、`topHi = mix(cbTopLo 0.84, cbTopHi 1.0, dome)`、`towerFall = 1 − smoothstep(topHi − cbTopSoft 0.12, topHi, h)` —— 塔顶收到 0 的高度随 `dome` 在 `h 0.84–1.0`（8.27–9.10 km）之间高低错落，密度自 `topHi − 0.12`（7.64–8.48 km）起圆拱收顶（`base2` 的周期 = 12000 / 3.0 = 4000 m → 公里级圆拱，不是硬边）。**云砧**：`anvM = smoothstep(anvilLo 0.25, anvilHi 0.55, S)`（足迹门槛 0.25–0.55，比对流柱的 0.42–0.80 宽 → 塔外成砧）、`anvBand = smoothstep(anvilBot 0.58, anvilTop 0.68, h) × (1 − smoothstep(topHi − anvilTopDrop 0.32, topHi − anvilTopDrop 0.32 + cbAnvilTopSoft 0.18, h))` —— 砧在 `h 0.58 → 0.68`（6.92–7.44 km）起坡、自 `topHi − 0.32` 起收顶、到 `topHi − 0.14` 收到 0（比塔顶的收顶高度低 0.14 层厚 = 728 m），砧面同样随 `dome` 起伏但低于塔顶 → 塔顶从砧面探出；**砧下低云盖抬到砧底**：`lidEnd = mix(endEff, max(endEff, anvilBot 0.58), tw × anvM)`、`deckCb = mix(deckP, 1 − smoothstep(startEff, lidEnd, h), anvM)`（砧与盖之间不留空隙 → 俯视透过砧面的侵蚀缺口看到的是下层云顶，不是背景）。**合式**：`cbP = max(mix(deckCb, towerFall, towerM), anvM × anvBand)`、`P = bottom × mix(deckP, cbP, tw)` —— 柱内取 `towerFall`、柱间取 `deckCb`、砧区再与 `anvBand` 取 max。
  - ② **密度**（`vcDensity`）：柱内侵蚀 `towerHit = smoothstep(towerLo 0.42, towerHi 0.80, deckS) × tw`、`towerErode = mix(1, cbTowerErode 0.7, towerHit)`（`deckS` = 主样点 / light march 处的结构场 `S`）—— 对流柱里的侵蚀深度只有柱间的 0.7 倍、塔体更致密；密度地板权重 `floorW = mix(1, 1 − smoothstep(cbFloorTopLo 0.36, cbFloorTopHi 0.50, h), tw)`，最终密度 `mix(d, max(d, floorD), deckW × floorW)` → 地板只在低云盖 / 云底（`h ≤ 0.36`，0.36 → 0.50 渐撤）保留；云砧 / 塔顶（`h ≥ 0.50`）没有地板、轮廓由侵蚀噪声刻成团块状 → 俯视有起伏，低云盖仍不透明；`tw = 0 → towerErode = 1、floorW = 1` 逐位不变。
  - ③ **光照**（`vcRaymarch`；`st = mix(stBase, towerM, tw)` 见上条）：**透光** `leakCb = mix(deckStructExtGap 0.07, towerLeak 0.6, towerM)`、`leak = mix(1, mix(leakDeck, leakCb, tw), deckW)`（`leakDeck = mix(deckStructExtGap 0.07, deckStructExtCore 1.3, st)`）—— 对流柱里 τL 只按 0.6 缩放，明暗交给真实 light march（6 步共 1.89 km）：受光边缘 τL ≲ 1 → 亮，云芯 τL ≳ 20 → 暗，向阳侧到云芯是宽渐变、背阳侧整面被挡。**太阳项软上限** `capEff = mix(deckLitCap 0.12, cbTopCap 0.6, tw × towerM)`、`lit = litRaw / (1 + litRaw × deckW / capEff)` —— 柱间盖仍是 0.12；对流柱里不分高度抬到 0.6，受光面实打实地亮、不再被 0.12 压平（调参时柱底 / 柱顶两个上限都收敛到 0.6，已合并成这一个常数，不再有按高度的插值）。**环境项** `topF = smoothstep(cbTopLitLo 0.60, cbTopLitHi 0.95, h)`、`deckCell = mix(deckStructBright 2.2, deckStructDark 0.03, st)`、`cbCell = mix(mix(cbLidAmb 2.4, cbLidTop 0.5, smoothstep(0, cbLidH 0.30, h)), mix(cbTowerAmb 0.03, cbTopAmb 1.0, topF), towerM)`、`cell = mix(1, mix(deckCell, cbCell, tw), deckW)` —— 柱间云盖 2.4（层底）→ 0.5（`h ≥ 0.30`）；对流柱柱底 0.03（暗，≈ 层云暗团）→ 柱顶 / 砧顶 1.0（`h ≥ 0.95`）→ 俯视时明暗主要由太阳项（light march）决定：受光坡亮、背光坡暗。
  - ④ **逆光银边 `rim`**（朝太阳仰视时塔缘向阳一侧的柔和亮边；只有 `sunOn && tw > 0 && deckW > 0 && 0.01 < towerM < 0.99` 的样点才进分支）：`sunSide = clamp((S − sAhead) / cbRimSide 0.25, 0, 1)`，其中 `sAhead` 是沿太阳方向的水平分量往前 `cbRimProbeM 600.0` 米处再采一次结构场 `vcDeckStruct(p.x + sunDirL.x × 600, p.y + sunDirL.y × 600)` —— 再往前就出了塔足迹（`S` 下降）= 向阳侧 → `sunSide → 1`；再往前更深入塔体（`S` 不降）= 背阳侧 → `sunSide = 0`；`rim = tw × deckW × cbRimGain 1.6 × max(cosT, 0)^cbRimPow 3.0 × exp(−τL × cbRimK 0.012) × 4·towerM·(1 − towerM) × sunSide`，合成 `S = (sunColor × (lit + rim) + ambient) × tone + (0.8, 0.85, 1.0) × flash`。读法：`4·towerM·(1 − towerM)` 只在塔缘过渡带非零（`towerM = 0.5` 最大，柱芯与柱外都是 0）→ 宽度是数百米的塔缘带、不是硬描边；`max(cosT, 0)^3.0` 只在朝太阳看的方向上亮；指数里的 `τL` 是 light march 返回的**未缩放**朝阳光学厚度（`leak` 只乘在 `vcSunLight(cosT, τL × leak)` 里），厚处被 `e^{−0.012·τL}` 压掉。全片只多这 1 次纹理采样（仅积雨云且样点在塔缘带内；非积雨云 / 带外 `rim ≡ 0`、零开销）。
  - ⑤ **云层之上俯视的末段渐隐 `endFade`**：`above = smoothstep(shell.y − 300, shell.y + 100, camZ)`（相机高度从壳顶下 300 m 到壳顶上 100 m 连续过渡；缺省 `topM 9100` → 8800–9200 m）；`fade = 1 − smoothstep(mix(fadeStart 0.86, cbFadeTop 0.55, tw × above), 1, (t − t0) / maxDist)` —— 俯视时渐隐起点从 0.86 提前到 0.55，远景平滑融进霾色；`endFade = mix(1, smoothstep(0, cbEndFadeLo 0.35, fade), tw × above)`，`scat = (1 − e^{−σ·ds}) × endFade`、`tau += σ·ds × endFade` —— 预乘亮度 `L` 与不透明度 `1 − T` 同时收敛到 0，高空俯视不再有 9 km 步进窗口末端的截断圆弧；`fade ≥ 0.35` 时 `endFade = 1`，消光不受影响 → 远处云盖仍是一整片霾色，不提前透出深色地面。相机在云层之下（`above = 0`）或非积雨云（`tw = 0`）→ `fade` 原式、`endFade ≡ 1`，与 R6 / R7 逐位相同（掠射云盖不透明）。
  - ⑥ **闪电内照亮补偿（R9b；同样 `tw` 门控）**：R9 的云底软坡、抬升区薄纱与塔 / 砧顶去地板，让云底前几个 τ 的发射体素密度 `d` 明显低于 R7（`flash0 ∝ d`），而薄纱照样吃掉视线透射 → 雷暴闪电照云变暗。修法是把**发光用的密度**与最终密度解耦：`dFlash = mix(d, max(d, cbFlashSkel 0.3 × clamp(sdf / cbFlashSdf 0.012, 0, 1)), tw)`（薄纱 / 软坡按云体骨架密度 0.3 发光：`cbFlashSdf = cbVeil 0.012` → 薄纱处 `clamp = 1`；云缘 `sdf → 0` 连续收到 0），`boltDhM = length(p.xy − vc.bolt.xyz.xy)`（`dH` = 采样点到落点的水平距离米）、`boltRel = boltDhM / VC_BOLT_RADIUS_M`、`boltDrive = max(vc.misc.x, directional)`、`flashBase = boltDrive × flashGain 18.0 × flashMask × dFlash × mix(1, cbFlashMul 2.1, tw)`（再补偿塔 / 砧顶去地板后的密度下降；`flashMask` 见「步进与光照」⑥），`boltAtten = VC_BOLT_BASE 0.10 + VC_BOLT_GAIN 1.55·exp(−(dH / VC_BOLT_RADIUS_M 1600)²)`、`flashAtten = select(1.0, mix(1.0, boltAtten, directional) + haloA·VC_DISCHARGE_ION_GAIN 0.30·directional, directional > 0)`、`flash0 = flashBase × flashAtten`（W6 R2 云内方位照亮：水平距离 dH 处高斯衰减，落点正上方 1.65、1R ≈ 0.670、2R ≈ 0.128、远侧保留 0.10 底光（波 F-D 起 `VC_BOLT_GAIN = 1.55`，R2 时为 2.40）；`vc.bolt.w = 0` 时 `boltDrive = vc.misc.x`、`haloA = 0`、`flashAtten = 1.0` 逐位同旧式），软上限 `flashCap 1.8` 与增益 `flashGain 18.0` 不动；`tw = 0` → 两个 `mix` 都是恒等 → `flashBase` 与 R7 逐位相同（`flashAtten = 1.0` 时 `flash0` 亦同）。
  - ⑦ **云内放电通道（波 F-D 引入、波 G1 锐化终态；`vcRaymarch` 内、同样只在 `directional > 0` 时计算）**：落点列上方的云里出现分叉的蓝白发光细丝（细丝核心 + 电离晕），随 `directional` 强度亮灭；`vc.bolt.w = 0`（未调用 `setLightningBolt` / `null` / 强度 0）时不进分支、`chanA = haloA = 0`、`hasHit = false` → 与波 D 逐位相同（静止帧零开销）。常量（`VolumetricCloudShader.ts` 模块导出 `VC_DISCHARGE_*`，WGSL 同名 const 同值，均未进 barrel）：`VC_DISCHARGE_BRANCHES = 6`、`VC_DISCHARGE_START_H = 0.04`、`VC_DISCHARGE_END_H = 0.85`、`VC_DISCHARGE_AMP_M = 1300`、`VC_DISCHARGE_CORE_RADIUS_M = 42`、`VC_DISCHARGE_HALO_RADIUS_M = 280`、`VC_DISCHARGE_CORE_GAIN = 10.5`、`VC_DISCHARGE_HALO_GAIN = 0.28`、`VC_DISCHARGE_ION_GAIN = 0.30`、`VC_DISCHARGE_CAP = 4.8`、`VC_DISCHARGE_SEGMENTS = 18`、`VC_DISCHARGE_PIERCE = 0.08`。
    - **几何**：高度带 `bandLo = mix(shell.x, shell.y, VC_DISCHARGE_START_H)` … `bandHi = mix(shell.x, shell.y, VC_DISCHARGE_END_H)`（144 页缺省层厚 5200 m → 约 4.11–8.32 km）；以落点列 `(bolt.x, bolt.y)` 为轴放 6 条分支：主通道 k = 0（方位 `az 0.6`、摆幅系数 `amp 0.25`、权重 `wgt 1.0`）近竖直略斜，分叉 k = 1 / 2 / 3 / 4 / 5（`az 2.5 / 4.1 / 5.4 / 3.3 / 6.05`、`amp 0.8 / 0.9 / 1.0 / 0.6 / 0.95`、`wgt 0.75 / 0.65 / 0.55 / 0.50 / 0.45`；k = 4 / 5 是波 G1 新增的两条不同方位 / 摆幅分叉 → 8° 机位也能多看到 ≥1 条）向各自方位张开；方位再按落点哈希抖动 ±0.25 rad（`az += (fract(seedH + k·0.618) − 0.5)·0.5`，`seedH = fract(sin(dot(bolt.xy, (12.9898, 78.233)))·43758.5453)` → 同落点同形、不同落点不同形）。每条分支取 18 段折线：第 j 个顶点 `u1 = (j + 1) / 18`、高度 `bandLo + u1·(bandHi − bandLo)`、水平偏移 `(cos az, sin az)·1300·amp·z1`，`z1 = zigS·(sin(u1·f1 + ph1)·0.65 + sin(u1·f2 + ph2)·0.35)`（`zigS = smoothstep(0, 0.18, u1)·(1 − 0.85·smoothstep(0.8, 1, u1))` → 底端钉在落点、顶端收回；`f1 = 8.4 + [0, 1.9)`（8.4–10.3）、`f2 = 18.3 + [0, 4.1)`（18.3–22.4）、相位 `ph1 / ph2` 都由 `seedH` 派生；波 G1 前为 `f1 5.3–6.4`、`f2 11.7–14.8` —— 折线更细密 → 读作锯齿细丝而不是直条带）→ 主通道摆幅 ≤ 325 m、分叉 ≤ 1040 / 1170 / 1300 / 780 / 1235 m（amp 0.6 → 780 m、amp 0.95 → 1235 m）；段端点共享（骨架连续）。
    - **解析求交（E2-R2）**：对每段折线调用 `vcRaySegDist(camPosL, rd, pPrev, p1, t0, endT)`（光线 `ro + t·rd` 与线段 `pa–pb` 的最近点对：先解无约束最近点，再「钳 s → 重投影 t（钳 `[tLo, tHi]`）→ 重投影 s」两轮收紧；近平行退化时先投 s 再投 t），全局取最近段：`chanA = bestW·exp(−(d/42)²)`（细丝核心）、`haloA = bestW·exp(−(d/280)²)`（电离晕）、`tHit`（命中深度，米）、`hasHit = true`。`chanA / haloA / tHit` 都是**每像素常量**（每像素 6 × 18 = 108 次线段最近点（上限 120），仅 `directional > 0` 帧），不受主步长欠采样影响、帧间稳定。发光 `discharge0 = ((0.78, 0.86, 1.0)·chanA·10.5 + (0.45, 0.60, 1.0)·haloA·0.28)·boltDrive`、过软上限 `dischargeE = discharge0 / (1 + discharge0 / 4.8)`（亮而不纯白：细丝中心 `chanA = haloA = 1`、`boltDrive = 1` 时峰值 `E′ ≈ (3.04, 3.15, 3.32)` radiance；蓝通道 `d0.b = 10.5 + 0.28 = 10.78` → ≈ 3.32）。
    - **并入射线积分**：主循环每步开头，若该步 `[t, t + ds]` 跨过 `tHit`，加 `Tdis·dischargeE·wStep`（`wStep = clamp((t + ds − tHit)/ds, 0, 1) + clamp((tHit − t)/ds, 0, 1)`，跨步合计恰为 1；**不乘 `1 − exp(−σ·ds)`** → 云隙 / 薄处也发光），穿云透射 `Tdis = exp(−tau·VC_DISCHARGE_PIERCE)`（`tau` = 进入本步前已累积的视线光学厚度；前方云仍压制但不归零：τ = 10 → ≈ 0.449、τ = 20 → ≈ 0.202），并置 `hitDone = true`。**循环后余量（E2-R3）**：主循环在 `tau > VC_TAU_EXIT` 处提前 break（或 `renderMax` / 走完 `endT`）而没跨过 `tHit` 时，`hasHit && !hitDone` → 再补一次 `res.radiance += exp(−tau·VC_DISCHARGE_PIERCE)·dischargeE`（用退出时的 `tau` 作 τ(tHit) 的上界估计 = 最亮估计）→ 通道沿全长都亮、遮挡只经 `Tdis` 衰减，云底最亮、向上渐弱；已在循环内计入的不重复。通道发光直接进 `res.radiance`，**不**加进散射源 `S`（不参与云体的散射加权）。
    - **电离晕加成到云体内亮**：`flashAtten = select(1.0, mix(1.0, boltAtten, directional) + haloA·VC_DISCHARGE_ION_GAIN 0.30·directional, directional > 0)` —— 波 G1 起电离晕收到 280 m 尺度 × 增益 0.30（原 420 m × 0.6）：只在通道两侧留下窄窄的电离晕、把附近云体略微提亮，不再把两侧铺成宽亮带；`directional = 0` → `haloA = 0` 且 `select` 取 1.0 → 与波 D 逐位一致。配套把 `VC_BOLT_GAIN` 从 2.40 下调到 **1.55**（见 ⑥）：2.40 时通道列云体在 ACES 肩部被推成成片近白（真机 p99 ≈ 217），细丝再亮也显不出来；留出对比度余量后近 / 远 atten 比 ≈ 16.5× 仍足够。
    - **三个历史坑**：① 前两版按「步进点 × 半径 70 m 高斯」求和，被 80–200 m 的主步长欠采样抹成宽斑（真机脊线占比反降：2.6% → 0.08%）→ 改每像素一次解析「光线–折线最近距离」；② 解析求交后真机仍只有云底一个亮点 —— 深部 `tHit` 落在 `tau > VC_TAU_EXIT` 截断之后，主循环走不到，加上 `PIERCE 0.24` 的透射只剩 2–15% → 加「循环后余量」并把 `PIERCE` 降到 0.08；③ 波 F-R3 终态（CORE 70 m / HALO 420 m × 0.6 / ION 0.6 / CAP 3.6 / SEGMENTS 10 / BRANCHES 4）在 8° 远眺机位读作一条「宽软灰白光带」—— 检查方波 F-R1：要放大 4× 才数得出分叉（29 条扫描线 15 条有脊、双脊仅 2 条）→ 波 G1 全缩半径 / 抬峰 / 加密锯齿 / 加两条分叉（终态实测见下）。
    - **UBO / 导出**：`VcParams` 仍 400 B（`bolt @384` 布局不变，无新槽）；`VC_DISCHARGE_*` 与 `VC_BOLT_*` 一样只在 `src/shaders/VolumetricCloudShader.ts` 模块导出（未进 barrel）。主会话实测与隔离配方见下「波 F 云内放电通道隔离 / 验证配方与主会话实测」。
- 时域累积：低分辨率 RT（`resolutionDiv`：high / medium = 1/2 视口、low = 1/4，向上取整）四张 ping-pong（`rayA/rayB`、`distA/distB`）；纯旋转重投影（本帧像素方向投到上一帧相机基 → 上帧 NDC → uv）+ 3×3 邻域钳制（rgb / T / d̄ 各自）；混合权重 `α = max(1/(n+1), α_min)`，`n` 为已累积帧数（上限 `historyCountMax 64`）；平移速度 > `fastTranslationMs 30` m/s 时 `α ≥ movingAlpha 0.3`（平移视差不补偿）；`setWeatherState / setLighting / setSunDirection` 写入后的下一帧 `α ≥ 0.35`（加速收敛）。CPU 逐帧判定历史不可用（权重 1）：首帧 / resize / `resetHistory()` / 帧间隔 > `historyGapSec 0.5` s / 相机基向量点积 < `historyBasisDot 0.9` / 单帧位移 > `teleportStepM 50` 米；`setWeatherState` 换云型也作废历史（带了 `cloudTypeMix` 则不作废，见「云型过渡」）。切机位（`setView` / `setCamera`）后调 `resetHistory()`：下一帧不采样历史。
- 坐标与已知取舍：① 一切在「锚点局部 ENU（米；x 东 / y 北 / z 天，原点 = 锚点椭球面点）」里算 —— 世界是归一化 ECEF（`Camera.EARTH_SCALE` = 6378137 米/单位），f32 直接做 |p|² − r² 精度不够，相机位置 / 基向量由 CPU（f64）换算到局部系再写 UBO；② 壳层按平面处理 `alt(t) = camZ + dirL.z·t`（视距 ≤ 20 km 内地球曲率下垂 ~31 m ≪ 云层厚度）—— 相机在云底之下、视线仰角 < 0 的像素进不了壳层，没有云（144 页远眺机位 pitch −10°：地平线以下是地形，云只出现在地平线以上；地平线以下若看到亮带，来自雾的天空雾层而不是云）；③ `taaLayer = 'scene'`：写在 TAA resolve 之前的线性 HDR 场景 RT（rgba16float），不实现 `CameraJitterAware`（半像素抖动偏差由 TAA resolve 吸收）；④ 云不读 skyView LUT，用 `hazeColor` 近似融进地平线霾带（`setLighting` 不给时 = `sunIntensity × hazePerSun (0.041, 0.064, 0.1)`；`WeatherSystem` 恒传当前天气雾色）；⑤ 自持 RT（ray / dist）格式固定（rgba16float / r16float），不接 `setTargetFormat`；写场景 target 的合成管线由 `setTargetFormat(format)` 重建（同格式幂等）；⑥ 不申请任何 WebGPU 可选特性；未 `setDepthView` 时 `execute` 警告一次并跳过（安全闸：无深度剔除的云会盖住地形）；⑦ 构造函数只校验并存值、不碰 device，GPU 资源全部在 `prepare()` 惰性创建；非法数值先校验再改状态（抛 `RangeError` / `TypeError`）。**已知取舍（如实登记）**：(a) 云层是平面壳层而不是球壳，只按锚点附近的视距标定；(b) 相机在云底之下时仰角 < 0 的像素无云；(c) 雷暴单体（R9）在云层之下只能读出「下半身」：相机在云底以下看到的是圆拱云底（塔基比柱间低约 390 m）、柱底暗 / 柱间亮的明暗和逆光银边（见「积雨云真三维单体（W2-R9）」），塔顶与云砧的顶面要升到云层之上（俯视，`above > 0`）才看得见；朝太阳仰视的机位整体偏暗（暗云底占画面多数）；(d) 云盖的结构是低频软团块（周期 ≈ 10.9 km 的结构场，远处再被距离 LOD 去掉细节侵蚀），不是锐利的单体轮廓；(e) 云盖（阴 / 雨 / 雪 / 雷暴）下的云影是整体压暗（云场连成一片、影贴图上没有可随云漂移的缝隙），只有碎云（晴 / 多云）下才有随云漂移的影斑；(f) 俯视远景的云顶远边仍近似一条直线（9 km 步进窗口末端；R9 已把它渐隐进霾色，不再是硬截断圆弧），塔顶起伏读的是形状第二倍频场（周期 4000 m）→ 圆拱状软凸起，不是砧状硬边。
- 云影：`VC_SHADOW_WGSL` compute 每帧一次，`shadowResolution²`（8×8 工作组）—— 每格对应云层中部（`(bottomM + topM) / 2` 椭球高的平面）上的一点，从它沿太阳方向把整个壳层等分 12 步（`VC_SHADOW_STEPS 12`，只用低频形状：`lod = 1`）积分消光 τ，`R = 1 − exp(−τ × shadowExtinctionK 0.015)`，写 `rgba8unorm`（R 通道 = 云遮挡 0..1，语义与 `CloudShader` 的 bake 一致：消费方 `lighting *= 1 − R × intensity`；太阳局部仰角过低、`sunDirL.z ≤ 0.02` 时不积分、无影）。**烘焙方区**（`_shadowRegion()`：compute、消费方 UBO、`cloudShadow` getter 三处同出一份结果）：中心 = **锚点地面点沿太阳方向上投到云层中部的点**（偏移 = 单位水平太阳方向 × s × midAlt，`s = |sunDir.xy| / sunDir.z` 钳到 `shadowMaxSlope 3.0`，即太阳仰角低于约 18.4° 后不再增大）；生效边长 `= max(shadowExtentM, 2·(shadowGroundHalfM 6500 + s·shadowTerrainMaxM 4800))` —— 太阳越低上投偏移越大、方区自动放大（纹素变粗），地面可见地形的上投点始终落在方区里。经 `cloudShadowSource`（`{ view, ubo, sampler }`，身份稳定；`prepare()` 前 / `destroy()` 后为 `null`；ubo = 96 B `CloudShadowParams`，布局单一来源 `CloudShader.ts`）走 Scene 的 `cloudShadowSource` 工厂每帧求值后喂 `LightingPass.setCloudShadowSource`，地形按 `shadowIntensity`（缺省 0.65）变暗；缺省 `shadowExtentM 24576` 米 / `shadowResolution 1024` → 约 24 米一个纹素。消费端 `cloudShadowFactor`（`src/shaders/CloudShader.ts`，对所有接云影的消费方 —— `LightingPass` 组 3 / `OceanFFT` —— 一致生效）对覆盖区做 **10% 边界羽化**：uv 距任一边 < 0.10 时阴影按 `smoothstep(0, 0.10, edge)` 淡出、出界（`edge ≤ 0`）恒 1 —— 方区扩大后边界不会在屏幕上切出直边暗块。**影强随云底压暗缩放**：云影 UBO 的 intensity 槽 `s[13] = shadowIntensity × cloudShadowStrength(cloudDarkness)`，纯函数 `cloudShadowStrength(d) = clamp(base 0.40 + gain 1.5·(d − ref 0.35), 0.40, 1)`（常量 `VC_SHADOW_STRENGTH = { base: 0.40, ref: 0.35, gain: 1.5 }`；`d` 非有限按 `ref` 处理 → `base`）。按预设的 `cloudDarkness`：晴 0 / 多云 0.10 / 雾 0.30 / 雪 0.35 → 0.40×（柔影）；毛毛雨 0.50 → 0.625×；阴 0.45 → 0.55×；暴雪 0.55 → 0.70×；雨 0.60 → 0.775×；暴雨 0.75 / 雷暴 0.83 → 1.00×（实影）。原因：薄而亮的云透过的漫射天光多、影本来就更柔；不缩放时雪景地面被云影压掉约 34% 亮度（积雪不再亮于晴天地面）。
- 天气驱动：`WeatherSystem` 的 `cloud` 选项同时接受 `CloudLayer` 与 `VolumetricClouds`（运行时按是否带 `setWeatherState` 方法识别，结构宿主不 `import` 运行时值）。体积云分支每帧写 `setWeatherState({ cloudCover, cloudDarkness, cloudType, windDirDeg, windSpeedMs, show, cloudTypeMix? })`（风是**真北起顺时针的吹向**原值，模块自己换局部东 / 北分量；`show = !hidden && cloudCover > 0.02`；`cloudType` 在过渡中取近端，过渡中且起止云型不同时另带 `cloudTypeMix` —— 见下「云型过渡」）、`setLighting({ sunIntensity: sky ? sky.sunIntensity : 5.5, ambient: lights[0].color × lights[0].ambientIntensity, hazeColor })`（无天空回 5.5；场景坏值兜底：非有限 / 负的 `sunIntensity` 回 5.5、光照通道收进 `[0, 1e6]`，不让宿主的 `RangeError` 打断一帧天气更新）、W2-R3 起同时带 `hazeColor = 当前天气雾色`（线性 rgb，即 `FogEffect` 混向的天空雾色 —— 同一个派生量 `_fogCur.tint`：晴天 = 晴空霾色、雷暴 = 中性化后的暗灰、雾预设 = 雾色；过渡 / 中途改目标时随派生量逐帧线性变化，`fog: false` 也照算；`destroy()` 写回构造时 `stats().hazeColor` 基准，读不到时不传该字段）、`setLightningFlash(clamp01(flashLevel))`（原值，见下「闪电联动」）；W6 R2 另有 `setLightningBolt?.(origin, dirFlash)`（`dirFlash = max(clamp01(_lightning.flashLevel), clamp01(_bolt.flashLevel))`、`origin = bolt !== null && !_hidden ? bolt.lastStrikeOriginEcef : null`（不看 `bolt.show` / `_boltVisible`）；`origin` 长度 ≥ 3 且 `dirFlash > 0.0005` 且三项有限才传落点，否则 `(null, 0)`；旧宿主无该方法 `?.` 跳过；`destroy()` 补 `(null, 0)`）；值没变不重复调。`setLighting` 的第三字段 `hazeColor?` 是可选的：**省略 / `undefined` / `null` = 保持当前生效值**（不清、不回落公式；从未给过时生效值 = 内建缺省 `sunIntensity × hazePerSun`），给了就与 `ambient` 同口径校验（三元组、各通道有限且在 `[0, 1e6]`，非法抛错且不改状态）；当前生效值可从 `stats().hazeColor` 读回。`destroy()` 恢复构造时 `stats()` 记下的基准（`show`、覆盖 / 云型 / 压暗 / 风、光照，并 `setLightningFlash(0)`、`setLightningBolt(null, 0)`）；灯 / 天空 / 曝光与旧分支共用恢复路径。`stats()` 返回只读快照 `VolumetricCloudStats`：`coverage / cloudType / show / quality / steps / lightSteps / rayWidth / rayHeight / frameCount / historyValid / windOffsetM / bottomM / topM / maxDistM / sunIntensity / ambient / hazeColor / lightningFlash / cloudDarkness / windDirDeg / windSpeedMs / lightningBoltIntensity / lightningBoltOriginEcef`（`lightningBoltIntensity / lightningBoltOriginEcef` = W6 `setLightningBolt` 的钳制强度与落点（归一化 ECEF），未设 / 关闭时 0 与 `null`；`hazeColor` = 当前生效的远场霾色，含内部缺省 `sunIntensity × hazePerSun`；基准快照读其中的 `show / coverage / cloudType / cloudDarkness / windDirDeg / windSpeedMs / sunIntensity / ambient / hazeColor`）。旧 `CloudLayer` 分支（`setCoverage / setTint / setWind / setOvercast / setShow` 与来向角换算）一行不改。
- 云型过渡（`cloudTypeMix`）：`VolumetricCloudWeather.cloudTypeMix?: CloudTypeMix | null`（`{ from, to, t }`，`from / to` 是两种云型）。给了就按 `t`（钳到 0..1）在 `from` / `to` 两套云型剖面的全部标量字段间线性插值（`lerpCloudTypeProfile`；端点精确返回端点值的拷贝），并且**不**因云型变化作废时域历史（过渡期间剖面逐帧连续变化、历史照常累积 → 不在切换点单帧跳变）；省略 / `undefined` / `null` = 直接用 `cloudType` 的剖面（换云型即作废历史）。`WeatherSystem` 只在**过渡中且起止云型不同**时带它，`t = t0 + (1 − t0)·p`（`p` = 过渡进度 0..1 的连续值；状态里的离散 `cloudType` 仍是 0.5 阈值的近端）；稳态 / 起止同型 / 过渡结束不传。过渡中途改目标时保持屏幕上正在显示的混合连续：新目标 = 旧终点 → 端点不变、`t0` = 当前进度（同一对续着走完）；新目标 = 旧起点（折返）→ 端点对调、`t0 = 1 − 当前进度`；第三种云型 → 当前权重大的那一端作起点、`t0 = 0`。
- 闪电联动：体积云模式下 `WeatherSystem` 自建闪电的整屏强度是 `LIGHTNING_INTENSITY_VOLUME_CLOUD = 0.045`（波 G2-R2 终值；波 F 时为 0.18，波 G-R1 一轮曾收到 0.07、已被 R2 取代；旧 `CloudLayer` 分支仍 0.85，其同时改为模块导出的 `LIGHTNING_INTENSITY` 值不变、未进 barrel），闪光瞬间灯光与天空的脉冲再乘 0.35（`VC_FLASH_PULSE_SCALE`；旧分支的脉冲 = 闪光原值、逐位不变）；传给云的 `setLightningFlash` 是不缩放的原值 —— 云区的抬升由云的闪电局部发光项（`flashGain 18.0`，再过软上限 `flashCap 1.8`）承担，整屏叠层与灯光 / 天空的脉冲相应减弱。波 G2 归因与再标定（主会话自测，非检查方结论；远眺 far 机位 / `thunderstorm`；上带 y 2..158 / 下带 y 240..712；云 ÷ 地 = Δsky ÷ Δgnd，判据 ≥ 1.2）分两类采样写清：① **钉住 rng 的手动 `strike()`**（`_lightning._rng = () => 1`、`__weather.strike()`、每次 5 个事件均值）只用于归因与因果对照 —— 波 F-R3 把 `VC_BOLT_GAIN` 降到 1.55 后云内照亮贡献只剩 **+26.75**，0.18 的整屏叠层反客为主 —— 峰值帧 Δsky **+32.40** / Δmid +7.20 / Δgnd **+42.18**（云 ÷ 地 **0.77**，地面比天空还亮）；把整屏叠层全关归因：Δsky **+26.75** / Δmid −0.01 / Δgnd **+1.79**（下半带 +42 几乎全来自叠层；受光雨丝 / 湿面 / 相机灯合计只 ~+1.8；0.18 下把灯全关，下带也只从 +42.18 降到 +39.35 → 灯 ≈ +2.8）；这一类采样下扫参 0.09 → +30.17 / +4.12 / +26.90（1.12）、0.08 → +28.77 / +3.45 / +24.70（1.16，按取整值粗算 1.17）、0.07 → +28.22 / +3.04 / +22.35（**1.26** ✓），0.07 最终构建复测 +27.58 / +2.90 / +22.01（**1.25** ✓）—— 波 G-R1 一轮据此取 0.07，但该值已被 R2 取代。② **不打桩的自然雷击**（同一 far / `thunderstorm` 预设、60 s 窗口、每击取首张可捕获帧）才是验收口径 —— 独立检查 G-R1 实测 0.07 只有 **1.176**（两轮 23 击、13 击单帧 < 1.2，区间 1.056–1.288）；R2 改按自然路径重标并取更保守的 **0.045**：主会话两轮 23 击 Δsky **+26.01** / Δmid +2.19 / Δgnd **+17.15**（云 ÷ 地 **1.516**，单帧 1.399–1.631，0/23 < 1.2；Δgnd 15.83–18.79 —— 下半带仍比叠层全关的 +1.79 高出一个量级，是 +12 下限的 1.4 倍）。两类的完整读数、扫参与写死的量法 / 验收口径见下「波 G · 打磨」。暗底余量（R7）：体积云宿主时自建闪电的包络余辉 `afterglow` 取 `LIGHTNING_AFTERGLOW_SEC` 的体积云专用覆盖值 0.24、双闪概率取 `LIGHTNING_DOUBLE_CHANCE` 的体积云专用覆盖值 0.15（旧 `CloudLayer` 分支保持 W1 现值 0.30 / 0.20；`attack 0.02 / decay 0.14` 两边相同）—— 实测雷暴 30 s 暗底（`flashLevel < 0.05`）占比 82.3%、离 > 80% 判据只剩 2 个百分点，收紧后期望暗底 ≈ 88.5%（旧参数期望 ≈ 87.0%）。另：旧 `CloudLayer` 对照**不接** `scene.cloudShadowSource`（示例 144 只在体积云模式接线，切回旧版时置 `null`）。
- 与雾的联动（W2-R2）：体积云算出来的明暗结构容易被雾的「天空雾量」糊住 —— 雾的天空像素雾量 `veil = skyVeil − skyAttenB·0.75·(1 − e^{−elev/E0})` 原本只有全局缺省 E0 = `WEATHER_FOG_SKY_E0_RAD`（10°，远眺机位可见的 0–8° 天空里雷暴 5° 处仍有 0.564）。`FogEffect.setSkyVeilE0(rad)` 让 E0 按实例可配（见上表雾行）；`WeatherSystem` 在云是体积云宿主时每帧（`setFogFields` 之后）把 E0 收到 `WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD = 0.075` rad（≈ 4.30°），旧 `CloudLayer` / 无云保持缺省 10° 不调该 setter（W1 R5 观感零回归），`destroy()` 恢复基准（自建雾回缺省、复用的雾回构造时 `skyVeilE0`）。雷暴 skyVeil 0.80、mist = 0 的天空雾量：0° 0.800 / 1° 0.675 / 2° 0.577 / 3° 0.499 / 5° 0.387 / 8° 0.293（缺省 E0：0.800 / 0.743 / 0.691 / 0.644 / 0.564 / 0.470）—— 地平线带（≤ 2°）仍被雾盖住、保住地形–天空衔接，3° 以上让云透出来；过渡中各仰角雾量仍对进度线性（E0 是常数，不插值）。

**构造示例（与示例 144 同款接线）**：

```typescript
import * as engine from '/src/index.ts';   // 库使用者从 'cesiumgpu' 导入同名符号
const scene = viewer.scene, context = viewer.context;
const sunDir: [number, number, number] = [0.43, 0.62, -0.65]; // 指向太阳的归一化 ECEF（这里只是示例值，换成真实太阳方向）

const clouds = new engine.VolumetricClouds({
  context, center: [117.66, 27.70], sunDirection: sunDir,
  bottomM: 3900, topM: 9100,                 // 云底 / 云顶椭球高（米）；topM 须 > bottomM + 200
  coverage: 0.45, quality: 'high',           // coverage 0..1；质量档 'low' | 'medium' | 'high'
});
clouds.setDepthView(() => (scene.gbufferPass ? scene.gbufferPass.getDepthView() : null)); // 安全闸：不设不画（绝不盖地形）
scene.effects.add(clouds);                   // 在 AtmosphereSky 之后挂载
scene.cloudShadowSource = () => clouds.cloudShadowSource; // 云影接到 LightingPass（地形）

const weather = new engine.WeatherSystem({ context, scene, camera: viewer.camera, cloud: clouds, sky });
// cloud 是 VolumetricClouds 时自动联动：状态的 cloudCover / cloudDarkness / cloudType / 风 / 显隐 → clouds.setWeatherState
// （预设过渡且起止云型不同时另带 cloudTypeMix，云型剖面按过渡进度逐字段插值）；sky.sunIntensity × 灯色 → clouds.setLighting
// （hazeColor = 当前天气雾色）；闪电闪光 → clouds.setLightningFlash（原值；整屏闪电强度 0.045、余辉 0.24 / 双闪 0.15、灯光 / 天空脉冲 × 0.35）；
// 同时把雾的「天空雾量」仰角衰减收到 WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD（0.075 rad）让云透出来。
// 换回 CloudLayer 实例即走旧分支（旧分支不接云影，scene.cloudShadowSource 要改回 () => null）。
weather.setPreset('thunderstorm');           // 状态里的 cloudType 决定云型（thunderstorm → cumulonimbus）
// 切机位后：scene.taa.reset(); clouds.resetHistory();
// 卸载：scene.effects.remove(clouds); weather.destroy(); clouds.destroy(); scene.cloudShadowSource = null;
```

**构造选项与缺省值（`VolumetricCloudsOptions`，`src/effect/VolumetricClouds.ts`）**：

| 选项 | 缺省 | 说明 |
|---|---|---|
| `context` / `center` | 必填 | WebGPU 上下文；锚点 `[经度, 纬度]`（度）= 局部 ENU 原点 |
| `sunDirection` | `[0.4, 0.5, 0.77]` | 指向太阳（归一化 ECEF，内部归一化） |
| `bottomM` / `topM` | `3900` / `9100` | 云底 / 云顶椭球高（米），`topM` 须 > `bottomM + 200` |
| `coverage` | `0.5` | 云量 0..1（接 `WeatherSystem` 后由状态的 `cloudCover` 驱动） |
| `cloudType` | `'cumulus'` | `'cumulus'` 积云 / `'stratus'` 层云 / `'cumulonimbus'` 积雨云 |
| `windDirectionDeg` / `windSpeedMs` | `0` / `9` | 吹向（真北起顺时针，0 = 北、90 = 东）/ 风速 m/s（接 `WeatherSystem` 后由状态的 `windDirDeg / windSpeedMs` 驱动，原值直传） |
| `quality` | `'high'` | `'low'` / `'medium'` / `'high'` |
| `shadowExtentM` / `shadowResolution` / `shadowIntensity` | `24576` / `1024` / `0.65` | 云影覆盖边长下限（米，`>= 256`；生效边长按太阳方向自动放大，见「云影」）/ 影贴图边长（像素，8 的倍数、`8..8192`；24576 m / 1024 ≈ 24 m 纹素）/ 云影强度 0..1（实际写入 UBO 的强度 = `shadowIntensity × cloudShadowStrength(cloudDarkness)`，见「云影」） |
| `sunGain` / `ambientGain` | `1` / `1` | 太阳散射 / 天光环境亮度校准 |
| `show` | `true` | 是否绘制 |

**质量档表（`VOLUMETRIC_CLOUD_QUALITY_PRESET`，导出供单测；档位是构造选项 `quality`，缺省 `'high'`）**：

| 档 | 内部 RT 分辨率（全分辨率 ÷ `resolutionDiv`，向上取整） | `steps`（主步进数） | `lightSteps`（light march 步数） | `alphaMin`（时域混合权重下限 α_min） |
|---|---|---|---|---|
| `low` | 1/4 | 24 | 4 | 0.35 |
| `medium` | 1/2 | 32 | 6 | 0.15 |
| `high` | 1/2 | 64 | 6 | 0.08 |

- **运行时切档（W8）**：`setQuality(quality: 'low' | 'medium' | 'high')` 可随时切换（不重建云对象 / 管线；非法值抛 `RangeError`、`destroy()` 后 no-op、同档幂等；换档即换 `_preset` 并 `resetHistory()` + `_dirty = true`，分辨率除数变化由下一帧 `_ensureTargets` 重建 ray / dist RT 与绑定组，同除数只换步数 / αmin；`stats().quality / steps / lightSteps` 与只读 `clouds.quality` 随档变；详见「W8 · 天气质量档」）。

**云型剖面与预设映射（`cloudTypeProfile(cloudType)`，8 个标量全写进 `VcParams` 的 `profile / profile2 / profile3.x / cover.w`；`profile3.w` 现在是云盖权重 `deckW`、不是剖面字段。过渡用 `lerpCloudTypeProfile`，见「云型过渡」）**：

| 云型 | 触发它的 `WeatherState.preset` | `bottomGrad` / `bottomLift` | `topStart` / `topEnd` / `topWeight` | `anvil` / `erode` / `thresholdBias` | 剖面含义（乘式密度 `P(h)`） |
|---|---|---|---|---|---|
| `'cumulus'` 积云 | `clear` / `partlyCloudy` | 0.09 / 0 | 0.10 / 0.52 / 0 | 0 / 0.42 / 0 | 云底在层厚 0.09（144 页 5200 m 层厚 ≈ 470 m）内密度渐起 → 下垂的团块；云顶自 0.10 起衰减、0.52 处收到 0（`h ≥ 0.52` 密度为 0 → 圆拱云顶）；侵蚀最强（云缘最碎）；`anvil = 0` → 无塔压低 |
| `'stratus'` 层云 | `overcast` / `drizzle` / `rain` / `heavyRain` / `fog` / `snow` / `blizzard` | 0.02 / 0 | 0.12 / 0.42 / 0 | 0 / 0.26 / 0 | 云底 0.02（≈ 100 m）内即满密度、侵蚀最浅 → 层底平坦不透明；云顶自 0.12 起衰减、0.42 处收到 0 |
| `'cumulonimbus'` 积雨云 | `thunderstorm` | 0.02 / 0 | 0.55 / 1.0 / 0 | 0.35 / 0.36 / 0 | `tw = anvil / 0.35 = 1` → 积雨云真三维单体（R9，公式见「积雨云真三维单体（W2-R9）」）：云底塔基 3.9 km、柱间抬约 390 m；塔顶随 `dome` 在 `h 0.84–1.0`（8.27–9.10 km）圆拱收顶；云砧在塔外成板、砧顶的收顶高度比塔顶低 728 m；柱间低云盖（`W → 0` 时 `endEff = topEnd − towerDrop 0.60 = 0.40`）在 `endEff` 真正收到 0（`topWeight 0`，不再留顶部余量）；`anvil 0.35` → 顶部阈值放宽 `0.35 × 0.12 = 0.042`（云在顶部横向铺得更开） |

**`WeatherState.cloudType` 与实时天气**：

- `WeatherState` 新增必填离散字段 `cloudType: CloudType`（`'cumulus' | 'stratus' | 'cumulonimbus'`；`CloudType` 定义在 `src/effect/VolumetricClouds.ts`，由 `src/effect/WeatherState.ts` 转出、公共 barrel 只从 `WeatherState.ts` 导出一次）。预设表：`clear / partlyCloudy → 'cumulus'`；`overcast / drizzle / rain / heavyRain / fog / snow / blizzard → 'stratus'`；`thunderstorm → 'cumulonimbus'`。`cloneWeatherState` 保留云型；`lerpWeatherState` 离散取近端（`t < 0.5` 取起点、否则取终点；端点逐位等于端点；`WeatherSystem` 过渡时另给体积云传 `cloudTypeMix` 做剖面插值，见「云型过渡」）；`sanitizeWeatherState` 缺失 / 非法 → `'cumulus'`、合法值保留。
- `cloudTypeFromObservation(obs)`（`src/dataSource/RealtimeWeather.ts` 导出的纯函数，`weatherStateFromObservation` 用它填 `cloudType`）：WMO 码是雷暴（95 / 96 / 99）→ `'cumulonimbus'`；否则 WMO 码属于降水类（51–57 毛毛雨 / 冻毛毛雨、61–69 雨 / 冻雨 / 雨夹雪、71–77 雪 / 米雪、80–90 阵雨 / 阵雪 / 冰雹阵）或实测 `precipitationMmH > 0` / `snowfallCmH > 0` 或 `cloudCover ≥ 0.8` → `'stratus'`；其余 → `'cumulus'`。三份实测夹具（Open-Meteo 阴 / MET Norway 阴 / wttr.in 薄雾）都落在 `'stratus'`。
- 公共导出（`src/index.ts`）：值 `VolumetricClouds`、`VOLUMETRIC_CLOUD_QUALITY_PRESET`、`cloudTypeFromObservation`、`WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD`、`WEATHER_FOG_SKY_E0_RAD`、`LIGHTNING_INTENSITY_VOLUME_CLOUD`；类型 `VolumetricCloudsOptions`、`VolumetricCloudWeather`、`CloudTypeMix`（被 `VolumetricCloudWeather.cloudTypeMix` 引用，typedoc 需要）、`VolumetricCloudQuality`、`VolumetricCloudQualityPreset`、`VolumetricCloudStats`、`CloudType`、`CloudTypeObservation`。标定常数与纯函数（`VC_CALIBRATION`、`VC_COVERAGE_THRESHOLD_KEYS`、`coverageThreshold`、`cloudTypeProfile` / `lerpCloudTypeProfile` / `CloudTypeProfile`、`deckWeight`、`cloudShadowStrength` / `VC_SHADOW_STRENGTH`）、噪声生成（`src/effect/CloudNoise.ts` 的 `createCloudNoise`）与着色器导出（`src/shaders/VolumetricCloudShader.ts` 的 `VC_PARAMS_UBO_BYTES`、`VC_PARAMS_OFFSETS`、三段 WGSL `VC_RAY_WGSL / VC_COMPOSITE_WGSL / VC_SHADOW_WGSL` 与入口点名 `VC_RAY_ENTRY / VC_COMPOSITE_ENTRY / VC_SHADOW_ENTRY / VC_VERTEX_ENTRY`）都留在各自模块的深路径，不进 barrel。W2-R9 没有新增 / 删除任何公共导出：积雨云的新常数都在 `VC_CALIBRATION` 里、随它留在深路径，`src/index.ts` 的导出面与 R8c 时相同。（W6 波 D：`VolumetricClouds.setLightningBolt` 是已有类的新方法、`stats()` 多 `lightningBoltIntensity / lightningBoltOriginEcef` 两项；`VC_BOLT_RADIUS_M / VC_BOLT_BASE / VC_BOLT_GAIN` 只在 `src/shaders/VolumetricCloudShader.ts` 模块内导出（WGSL 同名 const 同值），未进 barrel；波 F-D 的 12 个 `VC_DISCHARGE_*` 常量同样只在该模块导出 —— 波 D 的公共导出增量见下文「体积感雾（W5）」「闪电本体 `LightningBolt`（W6）」。波 G2：`LIGHTNING_INTENSITY = 0.85`（旧 `CloudLayer` 分支整屏叠层，值不变）由模块内 `const` 改为 `export const`，只在 `src/effect/WeatherSystem.ts` 深路径模块导出、未进 barrel，供 `tests/effect/weatherSystem.spec.ts` 钉值守卫。）
- 示例 144（`public/examples/144_weatherSystem.html`）默认挂体积云：工厂 `buildClouds('volumetric')` 传 `bottomM: CLOUD_BASE_M = 3900`、`topM: CLOUD_BASE_M + CLOUD_TOP_M = 9100`（`CLOUD_TOP_M = 5200`，雷暴云塔要高度）、`coverage: 0.45`、`quality: 'high'`，`setDepthView` 后 `scene.effects.add`；云影接线是 `scene.cloudShadowSource = () => (cloudKind === 'volumetric' ? clouds.cloudShadowSource : null)` —— 只有体积云模式接云影，旧的 `CloudLayer` 对照返回 `null`（不接）。面板「体积云：开 / 关」按钮（`data-testid="vc-toggle"`）与调试钩子 `window.__weather.setVolumetric(bool)` 走同一操作 `setCloudKind`：已是目标种类直接返回 → 记录当前目标预设 → 从 `scene.effects` 移除旧云 → 先销毁天气系统（恢复基准）再销毁旧云 → 新建并挂载 → 以记录的预设名与同一份构造选项（`weatherOptions`：`cloud / sky / initialPreset / hazeColor / fogArtFactor / fogFloorAltM / precipArea`）重建 `WeatherSystem` → 重设 `scene.cloudShadowSource` 代理 → `scene.taa.reset()` 与 `clouds.resetHistory()` → 更新 HUD。切机位（`setView` / `setCamera` 共用的 `applyCamera`）后也调 `clouds.resetHistory()`。`__weather.stats()` 新增 `cloud: { kind, ...VolumetricClouds.stats() }`（旧版只有 `{ kind: 'layer' }`）与 `cloudTopM`；HUD 多一行「云：体积（档位）· 云型 xxx」/「云：旧版 · 云型 xxx」（面板开关旁的读数同文案）。`window.__weatherReady` / `window.__DEMO_OK` 语义不变。

**实时天气（`src/dataSource/RealtimeWeather.ts`，dataSource 层；只在页面显式调用时联网）**

```typescript
const obs = await engine.fetchRealtimeWeather(27.70, 117.66, { timeoutMs: 8000 }); // 缺省链：Open-Meteo → MET Norway → wttr.in
weather.setState(engine.weatherStateFromObservation(obs), { transitionSec: 8 });
console.log(obs.provider, engine.describeWeather(obs.wmoCode), obs.attribution);    // 来源 · 天气文字 · 署名
```

- `normalizeOpenMeteo / normalizeMetNo / normalizeWttr`（纯函数）：把三家响应归一成 `WeatherObservation`
  （`cloudCover` 0..1、风速 m/s、能见度米、降水 mm/h、降雪 cm/h、`wmoCode` 统一为 WMO 4677 码；Open-Meteo 的单位读
  `current_units`，MET Norway 的 `symbol_code` 与 wttr.in 的 WWO 代码都映射到 WMO；`windDirDeg` 是**来向**）；
- `fetchRealtimeWeather(lat, lon, opts?)`：单源独立超时（缺省 8 s，含响应体解析），失败（超时 / 非 2xx / 坏 JSON /
  归一化抛错 / 字段全空）自动换下一源，全部失败抛错并逐条列出原因；`opts.fetchImpl` 供离线测试注入；
- `weatherStateFromObservation(obs)`：WMO 0–99 每个码都落到确定预设（未知码 → `overcast`），再用实测字段覆盖
  （云量 / 风速与阵风 0.4× / 风向 +180° 来向→吹向 / 能见度 / 雨强 `mm÷8` / 雪强 `cm÷4`；≤ 1°C 的雨一半给雪；
  实测明显更重时升级到 `blizzard / rain / heavyRain`；W2 起 `cloudType = cloudTypeFromObservation(obs)`：雷暴 → `cumulonimbus`、
  有雨 / 雪或云量 ≥ 0.8 → `stratus`、其余 `cumulus`）；`describeWeather(code)` 给中文天气文字（冻雨带低温提示）；
- `WeatherCache`：键 = 经纬度四舍五入到 0.05°（≈5 km），TTL 10 分钟；`put(obs, requestLat?, requestLon?)` 优先用**请求坐标**取键（与 `get(请求坐标)` 同一把键；响应回传坐标跨格时也能命中，10 分钟内同一点第二次点击 0 次网络请求），未给请求坐标时退回 `obs.latitude / obs.longitude`；
- 隐私：请求 URL 只带取整到 0.01° 的经纬度与固定参数；自定义请求头只给 MET Norway 加 `Accept: application/json`；
- 示例页 `public/examples/144_weatherSystem.html`：10 个预设按钮 + 三机位（远眺 2500 m AGL / 中景 500 m AGL / 近地由 `pickGroundView(demFn, anchor)` 从合成 DEM 选出：站在山脊 / 坡顶朝下坡山谷、+3° 仰角、离地 1.7 m、近平面 1 m）；云底 `cloudHeightM = CLOUD_BASE_M = 3900`（三机位椭球高都 ≤ 云底 − 600 m，`stats()` 输出 `camAltM / cloudBaseM / cloudClearanceM / cloudClearanceOK`）；左侧面板宽 ≤ 280 px、可折叠（`setPanelVisible(bool)`，收起只剩「面板 ▸」把手）；雾艺术系数 `FOG_ART = 0.13`（与 `weatherFogSigma` 标定基准一致）；高度雾层参考海拔 `fogFloorAltM = FOG_FLOOR_ALT_M = 33`（合成 DEM 谷底最低高程）；状态读数 + 「拉取实时天气」默认不联网；调试钩子 `window.__weather`（`setPreset / setState / state / target / stats / applyObservation / setView / setCamera / hideAll / fetchRealtime / setPanelVisible / pickGroundView`，W2 新增 `setVolumetric(bool)` 与 `cloudKind()`）、`window.pickGroundView` 与 `window.__weatherReady`；W2 起默认挂体积云 `VolumetricClouds`（面板「体积云：开 / 关」可切回旧版 `CloudLayer`，云影经 `scene.cloudShadowSource` 接到地形，；W5–W7 / D2a / 波 F 增量：面板「效果」行四个按钮 `boltToggle`（`data-testid="bolt-toggle"`，缺省「闪电本体：开」）/ `lensToggle`（`data-testid="lens-toggle"`，缺省「镜头雨滴：关」）/ `vfogToggle`（`data-testid="vfog-toggle"`，缺省「体积雾：关」，波 F-E1：`?vfog=1` 可开、非 high 档 disabled） / `soundToggle`（`data-testid="sound-toggle"`，缺省「声音：关」），文案随状态切「开 / 关」并同步 `.on` 类与 `aria-pressed`；`boltToggle` → `setBolt(on)` 经 `weather.setLightningBoltVisible(boltOn)` 写显隐标志（不重建；`hookBoltAudio()` 初始构造与每次重建后也调 `weather.setLightningBoltVisible(boltOn)`，不再直接写 `bolt.show` —— `_apply()` 每帧按 `!_hidden && _boltVisible` 重算；只关几何折线，整屏闪白 / 云内方位照亮 / 雷声照常，R2 起按钮真正生效）；`lensToggle` → `setLens(on)` 同 `setCloudKind` 套路：已是目标值早退 → 记录目标预设 `weather.target.preset` → `weather.destroy()` → `new WeatherSystem({ ...weatherOptions(presetName) })` → `hookBoltAudio()` → `updateFxUi()` / `updateHud()`（`weatherOptions` 追加 `lightningBolt: true, lens: lensOn, godRays: true`）；`soundToggle` → `setSound(on)`：开 → `startAudio()`（`bus.resume()` 后 `sc.start()`；`pointerdown` / `keydown` `{ once: true }` 作为用户手势再保险，声音关时不动），关 → `sc.update({ rainIntensity: 0, snowIntensity: 0, windSpeedMs: 0, gustMs: 0 })` 平滑归零、不 dispose；声音接线 = 页面自建 `bus = new AudioBus()`、`thunder = new ThunderSynth(bus)`、`sc = new WeatherSoundscape(bus)`（audio 是叶子层不进 barrel，示例页直接 `import` `/src/audio/*.ts`；构造不建 AudioContext），`hookBoltAudio()` 在 `weather.lightningBolt.onStrike` 上挂 `ev => { if (soundOn) thunder.play(ev.strength, ev.distanceM); }`（每次重建后重挂），`preRender` 里 `soundOn && now − soundAt > 120 ms` 时 `sc.update({ rainIntensity, snowIntensity, windSpeedMs, gustMs })` 对齐 `weather.state`，启动失败只 `console.error` 不影响渲染；`window.__weather` 追加 `setBolt(on = true)`、`setLens(on = false)`、`setSound(on = true)`、`setVFog(on = false)`（波 F-E1，重建路径同 `setLens`；非 high 档请求开返回 `false` 不重建）、`volumetricFog()`（读数，未挂载 `null`）、`strike()`（`weather.lightning.strike(1)`：屏上闪白 + 闪电本体 + 云内方位照亮 + 雷声）、`lightningBolt()`、`boltVisible()`（只读 = `weather.lightningBoltVisible`；R2 新增）、`lensDroplets()`、`soundOn()`（旧键不动）；**W8**：面板「质量」行四按钮 `wqOff / wqLow / wqMid / wqHigh`（`data-testid="wq-off / wq-low / wq-mid / wq-high"`，文案「关 / 低 / 中 / 高」）→ `setQuality(name)` 同 `setLens` 的重建路径（记录目标预设 → `weather.destroy()` → `new WeatherSystem({ ...weatherOptions(presetName), quality: name })` → 体积云且 `WEATHER_QUALITY_PRESETS[name].cloudQuality` 非 null 时显式 `clouds.setQuality(qc)` → `hookBoltAudio() / updateFxUi() / updateQualityUi() / updateVcUi() / updateHud()`，非法名返回 `null`、同档不重建）；`weatherOptions` 追加 `quality: wqName`；初始档 `weatherQualityFromUrl(location.search) ?? ({low:'low',mid:'medium',high:'high'}[qualityFromUrl(location.search)] ?? 'high')`（`?weather=` 优先于 `?q=`）；`window.__weather` 追加 `quality()`、`setQuality(name)`；HUD 多一行「质量：关 / 低 / 中 / 高」、`vcMode` 读 `clouds.quality`；off / low 档 `boltToggle` / `lensToggle` `disabled = true` 且 `title` 改 `WQ_NO_FX_TITLE`（「当前质量档不含此效果」），`setBolt` 无本体能力返回 `false`、`setLens(true)` 非 high 返回 `false` 不重建；`boltToggle` 的 `title` 改为「…；关掉只隐藏折线，整屏闪白 / 云内照亮 / 雷声照常」（修 R2 遗留）。署名见 `CREDITS.md` 表 2。

### 体积感雾（W5；`src/effect/WeatherFx.ts` + `src/shaders/WeatherFxShader.ts` + `src/effect/WeatherMath.ts`，由 `WeatherSystem` 驱动；波 F 终态）

**大白话**：以前的雾只是一层均匀的灰蓝色 —— 朝太阳看也不发亮，雾里也没有流动的层次。现在给雾加了两件事：① **太阳内散射** —— 迎着太阳看，雾会发暖发亮（太阳周围一圈亮晕），背对太阳偏冷灰，天空靠近太阳那一片也透出辉光；② **流动噪声** —— 地面的雾不再是一块平色，而是被风吹着一团团厚薄起伏地飘。晴天（clear）两样都彻底关闭，雾回到上一版的逐像素结果；雨 / 雾 / 雪等预设的朝阳增益按真机实测标定（波 D R2 定表、波 E 微调 rain、波 F 整体回拉，沿革见下）。不调用新 API（或 `WeatherSystem` 关掉雾）时，雾的输出与上一版逐字节相同。

**专业说明（终态；常数以源码字面值为准；所有新措辞里的「线性」都指线性 HDR 辐射，不是显示域）**：
- **共享 uniform 44 → 60 floats（240 B），末尾追加 4 个 vec4**（float 下标 ×4 = 字节）：`fogScatter @44`（176 B：`[sunDir.xyz（世界 / 归一化 ECEF，指向太阳的单位向量）, gain k]`，w ≤ 0 = 关）、`fogSunCol @48`（192 B：`[sunColor.rgb（线性辐射）, 0]`）、`fogPhase @52`（208 B：`[HG g1, HG g2, 双叶混合权重, 0]`，缺省 0.6 / −0.3 / 0.25 = `FOG_SCATTER_G1 / G2 / MIX`，与体积云 `vcDualPhase` 同值）、`fogFlow @56`（224 B：`[东移米, 北移米, 流时间秒（诊断）, 噪声幅度 amplitude]`，w ≤ 0 = 关）。`WEATHER_FX_UNIFORM_FLOATS = 60`、`WEATHER_FX_SCATTER_OFFSET = 44`、`WEATHER_FX_SUNCOL_OFFSET = 48`、`WEATHER_FX_PHASE_OFFSET = 52`、`WEATHER_FX_FLOW_OFFSET = 56`；`WEATHER_FX_FOG_FIELDS = 3`、`WEATHER_FX_FOG_FIELD_OFFSET = 32` 未动。未调用新 API → 追加 16 槽每帧先清零、前 44 槽与旧版逐位相同；旧 `density` 路径启用新 API 时把相机基写进旧版恒 0 的 16..26 与 28、29（30/31 仍 0；不调用新 API 仍全 0）。
- **`FogEffect` 新 API**：`setScatter(s: FogScatter | null)` / `get scatter()`；`setFlow(f: FogFlow | null)` / `get flow()`；`setFlowTime(tSec)` / `get flowTimeSec()`（缺省 0；两次 `execute` 之间不自行推进，`execute` 的 `time` 参数不参与；非有限忽略并保留原值、负值按 0；同值幂等）。三者与能见度 / 旧 density 路径正交，**不被 `setFogFields / setExtinction / setParams / setDensity / setColor` 复位**（`WeatherSystem` 每帧在 `setColor` 之后下发）；getter 返回副本、改它不影响实例；下一次 `execute` 生效。
  - `FogScatter { sunDir: [x, y, z]; sunColor: [r, g, b]; gain }`：`sunDir` 任意有限非零向量入口归一化（零 / 非有限 → 整条关闭，不把残缺方向归一成错方向）；`sunColor` 线性辐射 RGB（负 / 非有限 → 0，上限 64）；`gain ≤ 0` 或非有限 → 关闭（上限 64）。关闭 → 散射槽全 0 → 旧输出逐位不变。
  - `FogFlow { amplitude; windDirDeg; windSpeedMs }`：`amplitude` 钳 `[0, FOG_NOISE_MAX_AMP = 0.25]`（≤ 0 / 非有限 → 关闭）；`windDirDeg` = 风吹向方位（真北 0°、顺时针、东 90°，归一到 [0, 360)）；`windSpeedMs` 负 / 非有限 → 0（只调制、不平流）。
- **常量（`WeatherFxShader.ts`，进 barrel）**：`FOG_SCATTER_G1 = 0.6`、`FOG_SCATTER_G2 = -0.3`、`FOG_SCATTER_MIX = 0.25`、`FOG_SCATTER_PHASE_NORM = 4π`；`FOG_NOISE_MAX_AMP = 0.25`、`FOG_NOISE_SCALES_M = [160, 64, 40]`（米）、`FOG_NOISE_WEIGHTS = [1, 0.5, 0.25]`、`FOG_NOISE_OCTAVE_OFFSETS = [[0, 0, 0], [17.3, 5.1, 9.7], [41.7, 23.9, 3.3]]`、`FOG_NOISE_FADE_LO = 0.0625`、`FOG_NOISE_FADE_HI = 0.25`、`FOG_NOISE_REF_VIEWPORT_H = 1080`；WGSL 侧同名常量 `FOG_PI`、`FOG_SCATTER_PHASE_NORM`、`FOG_NOISE_SCALE0..2 / WEIGHT0..2 / FADE_LO / FADE_HI / REF_VIEWPORT_H` 逐值对应。
- **纯函数（`WeatherMath.ts`，进 barrel）**：`fogHenyeyGreenstein(cosTheta, g)` = `(1 − g²) / (4π·max(1 + g² − 2g·cosθ, 1e-4)^1.5)`（1/(4π) 归一；cosθ 非有限按 0、钳 [−1, 1]；g 钳 [−0.999, 0.999]、非有限按 0）；`fogDualPhase(cosTheta, g1 = FOG_SCATTER_G1, g2 = FOG_SCATTER_G2, mix = FOG_SCATTER_MIX)` = `mix(HG(cosθ, g1), HG(cosθ, g2), mix)`（mix 非有限按 0.25、钳 [0, 1]）；`fogFlowOffsetM(windDirDeg, windSpeedMs, timeSec) → { eastM, northM }` = `(v·t·sin dir, v·t·cos dir)`，`v·t = max(speed, 0)·max(time, 0)`（接口 `FogFlowOffsetM`）。与 WGSL `fogHg / fogDualPhase / fogFlowMul` 同式。
- **相函数标定（乘 4π 归一：各向同性 = 1）**：前向峰（cosθ = 1）≈ 7.604、侧向（cosθ = 0）≈ 0.503、后向（cosθ = −1）≈ 0.780（后向 > 侧向）；`fogDualPhase(−cos; g1, g2, m) = fogDualPhase(cos; −g1, −g2, m)`、前向 > 后向。
- **散射色（WGSL `fogScatterTint(cosT)`；线性辐射，不做 tone map）**：`fogSunCol.rgb · (fogDualPhase(cosT, fogPhase.x, fogPhase.y, fogPhase.z) · (FOG_SCATTER_PHASE_NORM · fogScatter.w))` = `sunColor · k · 4π · phase(cosθ)`（各向同性时 = `sunColor·k`；前向峰值 ≈ `sunColor·k·7.604`）。`cosθ`：地形像素用 `fogViewDir(uv, wp)` = 相机基 + NDC 反投影（`camFwd + camRight·ndc.x·tanHalfFovX + camUp·ndc.y·tanHalfFovY` 归一化，与天空分支同式；相机基缺失退回 `normalize(wp − cameraPos)`）；天空像素用该像素视线方向 `dv`。**天空像素的朝阳辉光与地形像素共用同一个 `fogScatterTint`**（同源、无色阶台阶）。最终雾色：地形 `(tint.rgb + fogScatterTint(cosθ)) · a`；天空 `(tint.rgb + skyGlow) · skyAlpha`（`skyGlow = fogScatterTint(cosθ)`，只在能见度天空公式分支 `skyAlpha ≥ 0` 且 `fogScatter.w > 0` 时；乘 `skyAlpha` 与地形乘 `a` 同构 —— 雾越厚内散射越强、雾越薄越淡）。门控：`u.fogScatter.w > 0` 才求值。
- **流动噪声（WGSL `fogFlowMul(worldM, footprintM, flow, amp)`；只调制地形像素的光学厚度，天空像素不受影响）**：采样点 `pM = wp.xyz·6378137 − eastW·flow.x − northW·flow.y`（`upW = normalize(cameraPos)`；`eastW = normalize((−upW.y, upW.x, 0))`、`northW = cross(upW, eastW)`，与 `enuBasisFromNormalizedEcef` 同式）→ 采样点减位移 = 图案沿吹向平移、世界锚定。3 个倍频的 3D 值噪声（`fogHashCell` 32 位整数格点哈希防 f32 退化；`fogValueNoise` = 8 角点 + smoothstep 三线性，输出 [0, 1]）：尺度 `160 / 64 / 40 m`、权重 `1 / 0.5 / 0.25`（和 `Σw = 1.75`，不随淡出重归一）、偏移 `(0,0,0) / (17.3, 5.1, 9.7) / (41.7, 23.9, 3.3)`：`v_i = fogValueNoise(pM / scale_i + offset_i) − 0.5`；逐倍频按像素足迹淡出 `fade_i = 1 − smoothstep(scale_i·0.0625, scale_i·0.25, footprintM)`，`footprintM = dist · (2·max(camFov.y, 0.0001) / 1080)`（160 m 倍频在足迹 10 → 40 m 淡出：1080p、tanHalfFovY 0.3248 时约对应 16.6 → 66.5 km 视距；40 m 倍频约 4.2 → 16.6 km；淡尽 → 权重 0 → `m = 1`）。`dev = (v0·w0 + v1·w1 + v2·w2) / 1.75`、`m = 1 + amp·2·dev` ∈ `[1 − amp, 1 + amp]`。只随平流平移、无独立时间演化。**调制**：`factor' = 1 − (1 − factor)^m`（等价光学厚度 `τ' = τ·m`；端点 0 → 0、1 → 1，对 factor 单调）；能见度模式下顺序 = 旧式封顶 `maxOpacity` → 噪声 → 再封顶一次 `maxOpacity`（饱和区只能向下）。门控：`u.fogFlow.w > 0` 才求值。
- **`WeatherSystem` 驱动表（具名导出，进 barrel；波 F 终值）**：`FOG_SCATTER_GAIN: Record<WeatherPresetName, number>` = clear 0 / partlyCloudy 0.05 / overcast 0.10 / drizzle 0.16 / rain 0.10 / heavyRain 0.13 / thunderstorm 0.08 / snow 0.10 / blizzard 0.15 / fog 0.22（晴 **0 = 不启用** → `setScatter(null)`，旧雾逐位回基线；其余向朝阳辉光倾斜：雾最亮、毛毛雨次之；增益不随灯强缩放，否则雷暴灯暗时朝阳散射看不见；波 F-B 把晴以外的九个键整体回拉约三成，原因与实测见下条）；`FOG_FLOW_AMP` = clear 0 / partlyCloudy 0.04 / overcast 0.08 / drizzle 0.12 / rain 0.16 / heavyRain 0.20 / thunderstorm 0.22 / snow 0.12 / blizzard 0.22 / fog 0.25（波 D R2 起未变）。过渡中按端点线性插值（`FogDerived.scatterGain / flowAmp`）。每帧 `_applyFogScatterFlow`：`sunDir` 优先 `sky.sunDirection`，否则 `−lights[0].direction` 归一；`sunColor = lights[0].color`（闪电时已向冷白插值）；太阳在相机地平线及以下（`dot(相机径向, sunDir) ≤ 0`）、无灯、无方向或 `gain ≤ 0` → `setScatter(null)`；`setFlow(amplitude > 0 ? { amplitude, windDirDeg: s.windDirDeg, windSpeedMs: s.windSpeedMs } : null)`；`setFlowTime(this._time)`（只由 `update(dt)` 推进 → 可确定性复现）。clear 预设 gain = 0 且 amplitude = 0 → `setScatter(null)` + `setFlow(null)`，散射 / 流动两分支都不求值。复用雾的 `FogBase` 快照新增 `scatter / flow / flowTimeSec`（副本），`destroy()` 还原；自建雾销毁前 `setScatter(null) / setFlow(null) / setFlowTime(0)` 再移除。旧雾实现没有这些方法时 `?.` 逐项跳过、不抛错。
- **零回归**：不调用 `setScatter / setFlow` → 追加 16 槽全 0、WGSL 新分支不求值（`u.fogScatter.w > 0` / `u.fogFlow.w > 0` 门控）→ 与上一版逐位相同；`WeatherSystem` 的 `fog: false` 或旧宿主不受影响。clear 预设两表皆为 0 → 走同一旧路径：主会话实测 clear far 对波 C R2 基线 allMAD 0.020（波 D R2）/ 0.049（波 E）/ 0.028（波 F），均为噪声级。
- **增益标定沿革与主会话实测（自测，非检查方结论）**：
  - **波 D R2**：R1 的旧增益表（clear 0.02 / partlyCloudy 0.03 / overcast 0.06 / drizzle 0.08 / rain 0.10 / heavyRain 0.11 / thunderstorm 0.12 / snow 0.06 / blizzard 0.09 / fog 0.09）真机上朝 / 背太阳差别过弱 → 重标为 R2 表（clear 0 / partlyCloudy 0.07 / overcast 0.15 / drizzle 0.24 / rain 0.17 / heavyRain 0.19 / thunderstorm 0.12 / snow 0.15 / blizzard 0.21 / fog 0.30）并把 clear 归 0。D3 朝 / 背太阳对比（`{ agl: 2500, heading: 225 }` vs `{ heading: 45 }`、`pitch −10`，skyTop 区）：rain 均值 +22.1%、R−B −6.97 vs −12.43（朝太阳更暖）；fog 均值 +19.2%、R−B −0.70 vs −5.62；snow 均值 +9.5%、R−B −5.20 vs −8.18；drizzle 均值 +23.5%。far 五景对波 C R2 基线：rain sky +8.4% / gnd +11.7%；thunderstorm sky +12.3% / gnd +11.6%（astral）；snow sky +3.1% / gnd +0.8%；fog sky +8.0% / gnd +7.8%。
  - **波 E-polish**：`rain` 0.17 → 0.14（检查方指出 far rain 比 R1 更亮，建议回 0.12–0.14）。D3 rain 均值 +19.06%（R−B −7.92 vs −12.87）、fog +19.2%、snow +9.43%；far 五景 clear allMAD 0.049、rain sky +7.0% / gnd +9.7%、thunderstorm +12.3% / +11.2%、snow +3.1% / +0.9%、fog +8.0% / +7.8%。
  - **波 F-B 回拉（终值；「大气收尾」）**：朝阳 / 背阳天顶带（`agl 2500`）与远眺雨 / 雾 / 雷暴仍整体偏亮 → 九个键下调：partlyCloudy 0.07 → 0.05、overcast 0.15 → 0.10、drizzle 0.24 → 0.16、rain 0.14 → 0.10、heavyRain 0.19 → 0.13、thunderstorm 0.12 → 0.08、snow 0.15 → 0.10、blizzard 0.21 → 0.15、fog 0.30 → 0.22（目标：晴不变、远眺雨 / 雾 ≤ +5% / +6%、雷暴 ≤ +8%；朝阳辉光仍可感知）。主会话实测：朝阳 / 背阳天顶带（`agl 2500`）rain **+14.96%**、fog **+15.63%**、snow **+6.51%**、drizzle **+17.60%**；远眺五景对波 C R2 基线 clear allMAD **0.028**、rain 天空 **+4.9%** / 地面 **+7.2%**（回拉前同口径复测 +6.9% / +9.9%）、thunderstorm **+8.3% / +7.8%**（原 +12.4% / +10.7%）、snow **+2.1% / +0.3%**、fog **+6.0% / +5.8%**（原 +8.0% / +7.9%）；全部约 165 fps、零错。
- **边界**：froxel（体素网格）体积雾是另一个独立可选 pass（见下「froxel 体积雾 `VolumetricFog`（波 F-E1）」）：纯加色叠加、不替换本节的 `FogEffect`；本节的雾仍是屏幕空间 post 层（G-Buffer 位置 + 深度 + 解析雾场），太阳内散射是解析相函数 × 太阳色，不做 3D 网格参与光照。

### 闪电本体 `LightningBolt`（W6；`src/effect/LightningBolt.ts` + `src/shaders/LightningBoltShader.ts`，+ 云内方位照亮 `VolumetricClouds.setLightningBolt`；R2 终态，波 F-D 增云内放电通道、波 G1 锐化为细亮锯齿细丝）

**大白话**：以前「闪电」只是整屏闪一下白，天上没有真的电光。现在补上了看得见的闪电本体：先在 CPU 上折出一根分叉的亮折线（主闪 + 一级分支 + 二级分支）并排一张多回击的时间表（先导弱闪 → 2–4 次强回击、间隔 60–120 ms、每次回击把整条闪电再拉亮一次后衰减），再画成始终正对屏幕的细亮线（冷白细核 + 蓝白外发光），被山挡住的部分会被地形深度正常遮挡；同时这道闪电的落点会让附近那团云内部更亮（云内方位照亮：落点正上方的云塔整根受照，水平离开按高斯衰减，R2 改为按**水平距离**算并重新标定）。它带着自己的随机数发生器，与原有的整屏闪白 `LightningEffect` 互不干扰。R2 另修三件事：① 外部能把「几何本体」真正关掉（`setLightningBoltVisible(false)`，只关折线；整屏闪白、云内照亮、雷声照常，重开恢复）；② 指定种子 `strike({ seed })` 时落点 / 几何 / 时间表全部确定可复现（自带独立子流，不消耗实例 rng）；③ 本体被隐藏时时间表不冻结（按隐藏时钟继续走，`flashLevel` 照常归零，重新显示不闪旧残光）。波 F-D 又在同一落点下给云内加了分叉的蓝白放电通道（解析折线近似，不再只是一个亮团），并把方位增益 2.40 降到 1.55 给细丝留对比度余量。波 G1 再把这条通道锐化成细亮锯齿细丝（6 条分支 × 18 段折线、核心 42 m、窄电离晕 280 m × 0.28、核心增益 10.5 / 软上限 4.8；`VC_BOLT_GAIN` 仍 1.55、电离晕加成 `ION_GAIN 0.30`）。

**专业说明（终态；常数以源码字面值为准）**：
- **类**：`class LightningBolt implements IPass`，`label = 'LightningBolt'`；**不声明 `taaLayer`** → EffectManager 归入 `'post'` 层（TAA resolve 之后、色调映射之前，线性 HDR 目标）：瞬时闪光不进 TAA 历史、不留拖尾。`onStrike?: (ev: LightningStrikeEvent) => void`（`LightningStrikeEvent = { seed, strength, distanceM, originEcef }` —— `seed` 本次实际使用的 uint32；`strike()` 内同步调用一次、同帧、在 `beginRenderPass` 之前）；`constructor(context, opts?: LightningBoltOptions)`、`LightningBoltOptions = { seed?; rng?; bottomM?: number | (() => number); terrain?: (lonDeg, latDeg) => m; scene?: { sampleTerrainHeight? }; minDistanceM?; maxDistanceM?; autoStep?; nowSec?: () => number }`（构造只存值、不碰 device；缺省种子取 `Math.random`，自带 mulberry32 `createLightningRng(seed)`，绝不复用 `LightningEffect` 的 rng；`bottomM` 缺省 `BOLT_DEFAULT_BOTTOM_M = 3900`；距离缺省 `BOLT_MIN_DISTANCE_M = 1500` – `BOLT_MAX_DISTANCE_M = 6000`；`autoStep` 缺省 true；`nowSec` = 隐藏期时钟（秒），缺省 `performance.now()/1000`（无 `performance` 时 `Date.now()/1000`），非函数回落缺省时钟）；`strike(opts?: LightningStrikeOptions)`、`step(dt)`、`updateCamera(camera)`、`setDepthView(view | getter | null)`、`resize(w, h)`、`setTargetFormat(fmt)`、`prepare()`、`execute(encoder, target, time)`、`destroy()`；只读 `flashLevel`（0..1）与 `lastStrikeOriginEcef`（最近一次落点归一化 ECEF；未闪 / 无相机 / destroy 后 = null）；`get/set autoStep`（缺省 true；可见时 `execute` 用相邻帧 time 差推进，首帧 / 切回 `dt = 0`，`dt` 钳 ≤ `BOLT_AUTO_STEP_MAX_DT = 0.1` s；切换时丢弃上一帧时间采样并重起隐藏锚点）；**`get/set show`（访问器，缺省 true）**：`show = false` 时不绘任何像素（`execute` 零编码 / 零写入），但时间表**不冻结** —— 见下「隐藏期时间表」。
- **隐藏期时间表（R2）**：`autoStep = true` 时，`show` 变 false 的瞬间记下隐藏时钟锚点 `_hiddenAnchor = _clock()`；此后 `flashLevel` getter 每次读取先 `_syncHiddenAge()`（按 `_clock()` 把流逝时间幂等补进年龄，累计超过 `durationSec + 0.001` 即失活 → 0）→ **隐藏中 `flashLevel` 照常上升 / 衰减归零、绝不冻结**；`show` 重新置 true 时先补算隐藏期流逝时间（过期即失活）并丢弃上一帧可见时间采样 → 重新显示不闪旧残光。`execute` 被直接调用且 `show = false` 时先 `_syncHiddenAge()` 按隐藏时钟幂等推进年龄、再零编码 / 零写入返回（不碰 encoder、不上传）。手动模式 `autoStep = false` 由调用方 `step(dt)` 控制（隐藏中触发 `strike` 时锚点仅在 `!show && autoStep` 时起算；`step(dt)` 后锚点重置到当前时钟）。
- **`strike()`（当帧同步）**：定落点 → 生成几何 + 时间表 → 打包实例 → 回调 `onStrike`；只做 CPU 记录与写盘标记（不 `beginRenderPass`、不碰 device），几何在随后的 `execute` 里才上传。`strength` 缺省 1（非有限按 1、钳 0..1；0 → 不发光但仍回调）。**种子确定性（R2 / D6b）**：显式 `seed`（有限数）→ `seed = Math.floor(seed) >>> 0`；落点用**独立确定性子流** `placementRng = createLightningRng((seed ^ BOLT_PLACEMENT_SEED_SALT) >>> 0)`（`BOLT_PLACEMENT_SEED_SALT = 0x9e3779b9`，`LightningBolt.ts` 模块导出、深路径、未进 barrel），**不读也不消耗**实例 rng；几何与时间表本来就由 `seed` 派生 → 同 seed + 同相机 / 地形 / 云底，两次 `strike` 的落点（`lastStrikeOriginEcef` 与事件 `originEcef`）、几何、时间表逐位一致。未传 seed → seed 从实例 rng 抽、落点继续消耗同一实例 rng（自然雷击每次不同，`strike({ strength })` 无 seed 行为不变）。`destroy` 后为空操作。只有 `placement !== null && placement.heightM ≥ BOLT_MIN_HEIGHT_M(80 m)` 才生成几何（地形贴着云底 → 无几何，但仍照常计时 / 回调 / 云方位照明）。`step(dt)` 推进时间表：累计超过 `durationSec + 0.001` 即失活（`flashLevel` 回 0 → `execute` 零编码早退）。
- **纯函数导出（进 barrel）**：`createLightningRng(seed)`；`buildStrokeSchedule(seed) → BoltSchedule { seed, strokes, returnCount, durationSec }`；`boltStrokeEnvelope(stroke, t)`；`lightningBoltFlashLevel(schedule, t, strength = 1)`；`generateLightningBolt(seed, opts = {}) → LightningBoltGeometry { seed, levels, startM, endM, branches, branchCount, secondaryCount, segmentCount, totalLengthM }`；`lightningPolylineLength(points)`；`placeLightningStrike(camera | null, rng, opts = {}) → LightningStrikePlacement | null { originEcef, distanceM, groundAltM, heightM, topAltM, basis, camRelEnuM }`；`buildLightningBoltInstances(geometry, basis?) → { instances, count }`；类型 `BoltStrokeKind`（`'leader' | 'return'`）、`BoltStroke { kind, t0, attack, decay, amplitude }`、`LightningPolyline { points, lengthM, energy, level: 0 | 1 | 2, parent, attachT }`、`LightningBoltGenOptions`、`LightningBoltInstanceData`、`BoltCameraLike`、`BoltTerrainSampler`、`BoltTerrainHost`、`LightningPlacementOptions`、`LightningStrikePlacement`。常量 `BOLT_PLACEMENT_SEED_SALT = 0x9e3779b9` 与其它 `BOLT_*` / `LIGHTNING_BOLT_*` 一样只在模块内导出（未进 barrel）。
- **多闪时间表（确定性纯函数：同 seed 同结果）**：先导（`t0 = 0`、`attack = 0.035 + rng·0.015` s（35–50 ms 慢上升）、`decay = 0.045`、峰值 `0.10–0.18`）+ **2–4 次回击**（`returnCount = 2 + floor(rng·3)`；首道最强 `0.88–1.0`、其后每道 × `0.68–0.82` 严格递减；`attack = 0.004–0.008` s；首道 `t0 = 0.05–0.065` s、相邻间隔 `BOLT_RETURN_GAP_MIN_SEC = 0.06` – `MAX = 0.12` s；每道 `decay = 0.040–0.060` s，受 `(BOLT_MAX_DURATION_SEC 0.6 − attack − t0) / BOLT_STROKE_TAIL_K 3.6` 封顶）。单道包络 `boltStrokeEnvelope`：`dt < attack` 线性升到 `amplitude`；随后 `amplitude·e^{−u/decay}·fade`，`u = dt − attack`，`tail = decay·3.6`（纯指数已衰到 e^−3.6 ≈ 2.7%），`fade = 1 − smoothstep(0.75·tail, tail, u)`，`u ≥ tail` 为 0。`lightningBoltFlashLevel = clamp01(Σ envelopes × clamp01(strength))`；`durationSec = max(t0 + attack + decay·3.6)` 恒 ∈ `[BOLT_MIN_DURATION_SEC 0.25, BOLT_MAX_DURATION_SEC 0.6]` s（活性：必然归零）。
- **折线几何（`generateLightningBolt`，CPU；WGSL 无递归）**：迭代中点位移逐级（每级每条线段插入横向 ±`seg·roughness`、竖向 ±`seg·roughness·BOLT_VERTICAL_JITTER 0.35` 抖动的中点；偏移 ∝ 当前段长；首尾端点原样不漂移；细化稳定）。主闪 `levels` 缺省 7（`opts.levels` 钳 1..10，设计区间 6–8；`roughness` 缺省 0.16、钳 ≤ 0.45）；**一级分支 2–3 条**（`opts.branches` 0..4）、**二级分支**默认每条一级分支约 60% 概率带一条（`opts.secondary` 0..4 上限）、分支级数 5–6（`opts.branchLevels` 钳 2..8；`branchRoughness` 缺省 0.17）；`topDrift` 缺省 `heightM × (0.05–0.20)` 随机方位。`branches[0]` 恒为主闪：`points` 首三点 = `startM`（顶端，云底），末三点 = `endM` = 地面落点 `[0, 0, 0]`；能量：主闪 1、一级分支 `0.42–0.62`、二级分支 = 父枝 × `0.55–0.75`。折线顶点是**落点锚点局部 ENU 米**（x 东 / y 北 / z 天，相对地面落点）。
- **落点（`placeLightningStrike`）**：方向 = 相机前向的水平分量 + 相机水平右向 × 横向偏移（偏移 ∈ ±`BOLT_FRAME_LATERAL_FRAC 0.62` 横向半视场 → 在画面内、不贴边）；距离：先取 `[min, max]` 随机水平距离 → 落点经纬度 → 地形高程 → 贴地点；若 3D 距离越界，按 `sqrt(D² − Δh²)` 修正水平距离后重采一次；地面 = `terrain(lon, lat)` / `scene.sampleTerrainHeight`（拿不到 / 非有限 → 0）；顶端 = `bottomM`，`heightM = bottomM − groundAltM`、`topAltM = groundAltM + max(0, heightM) ≤ bottomM`；`basis` = 落点真东北天单位向量；相机缺失 / 非有限 → `null`（不抛错）。落点随机数流由 `strike` 传入：显式 seed → 独立子流 `seed ^ BOLT_PLACEMENT_SEED_SALT`；否则 → 实例 rng。
- **实例缓冲（`buildLightningBoltInstances`）**：每条折线每段产出 2 个实例（先核心、后辉光）：每实例 `LIGHTNING_BOLT_INSTANCE_BYTES = 48`（12 floats）`[aPos xyz, bPos xyz, widthPx（条带半宽 px）, gain, r, g, b, falloff]`；宽度 = `halfPx × BOLT_WIDTH_SCALE_BY_LEVEL[level]`（`[1.0, 0.82, 0.64]` 主闪 / 一级 / 二级）；增益 = 折线能量 × 沿枝衰减（主闪不衰减；分支从根到梢线性降到 `1 − BOLT_BRANCH_TIP_FADE(0.45)`）× 核心 / 辉光 HDR 增益；上限 `LIGHTNING_BOLT_MAX_INSTANCES = 8192`（缺省几何约 300–900 段）。**`basis` 可选**：传入 `placement.basis` 时把每个 ENU 点旋到世界 ECEF 轴米 `east·pE + north·pN + up·pU`（与 UBO `camRel` 同系）；缺省 / `null` 保持局部 ENU（诊断用）。
- **着色器常量（`LightningBoltShader.ts`，模块内导出、未进 barrel）**：`LIGHTNING_BOLT_UBO_BYTES = 96`（24 floats：`viewProjRel` mat4x4 @0（64 B）、`camRel` vec4 @64（xyz = 相机相对落点的世界 ECEF 轴米坐标 `(cam − origin)·E`，w = 当前 `flashLevel`）、`viewport` vec4 @80（xy = 渲染目标像素尺寸））；`LIGHTNING_BOLT_INSTANCE_FLOATS = 12`、`LIGHTNING_BOLT_EARTH_SCALE_M = 6378137`、`LIGHTNING_BOLT_CLIP_EPS_W = 1e-8`；**核心细亮线** `LIGHTNING_BOLT_CORE_COLOR = [0.92, 0.96, 1.0]`、`CORE_HALF_PX = 3.5`、`CORE_FALLOFF = 5.0`、`CORE_GAIN = 2.4`；**外发光带** `GLOW_COLOR = [0.55, 0.70, 1.0]`、`GLOW_HALF_PX = 15.0`、`GLOW_FALLOFF = 2.5`、`GLOW_GAIN = 0.4`；WGSL `BOLT_EARTH_SCALE_M = 6378137.0`、`BOLT_CLIP_EPS_W = 1e-8`。横向高斯剖面 `exp(−falloff·across²)`，`FWHM = 2·halfPx·sqrt(ln2/falloff)`：核 ≈ 2.61 px（2–3 px 等效细亮线）、辉光 ≈ 15.80 px ≈ 6.06 × 核。
- **渲染**：屏幕朝向条带。顶点：两端点取相机相对偏移 `aPos − camRel`（世界 ECEF 轴米）÷ 6378137 → 归一化 ECEF 偏移 → 乘 `viewProjRel`（`viewProj` 平移列换成投影矩阵自己的第 4 列 `col3(P)`，与 Weather 锚定雨雪同式）→ clip；近平面阈值 `epsW = BOLT_CLIP_EPS_W`（归一化单位）：两端都在后 → 退化到裁剪体外；一端在后 → 沿段把该端夹到 `w = epsW`（同一参数作用于 xy / z）→ NDC → 像素空间 `spA / spB` → 段方向 `segDir`（退化取屏幕向下）与垂线 `segNrm` → 按 `widthPx` 像素偏移 `offPx = segNrm·(corner.x·max(widthPx, 0))` → `offNdc = offPx·2/res` → `pos = ((baseNdc.xy + offNdc)·baseClip.w, baseClip.z, baseClip.w)`（深度保持段上透视正确插值）→ 像素空间定宽、不随透视变粗。片元：`profile = exp(−falloff·across²)`、`k = profile·gain·flashLevel`，返回 `(rgb·k, k)`。**加色混合 one / one 写线性 HDR 目标**。深度：只读 G-Buffer 深度视图 `{ view, depthReadOnly: true }`（不设 `depthLoadOp` / `depthStoreOp`）+ `depthCompare: 'less'` / `depthWriteEnabled: false` 硬件逐片元地形遮挡；无深度视图（`setDepthView(null)` / getter 返回 null）→ 无深度兜底管线（仍可见，但不被地形遮挡）。`execute` 早退链：`destroy` / `show = false` → 返回、零编码（隐藏期时间表由隐藏时钟另算，见上）；`flashLevel ≤ 0.001` → 零编码命令早退；无相机 / 落点 / 几何 / 相机缺矩阵 → 返回。实例缓冲一次 `strike` 只上传一次，后续帧只更新 UBO（发光强度 + 相机相对位置 → 闪电世界固定、相机移动时钉在世界上）。
- **真机教训（实现注记）**：① 顶点与 `camRel` 必须同在**世界 ECEF 轴米**（先按 `placement.basis` 把 ENU 旋到世界轴；若两边都留在 ENU 轴，`viewProjRel` 会把折线投到视锥外、整条不可见）；② 进 `viewProjRel` 前必须 ÷ `EARTH_SCALE` 换成归一化单位（直接喂米 → `z_ndc ≈ 1 + 2.5e-5 > 1` 被远平面整条裁掉，只见闪白不见折线）；③ 近平面阈值 `epsW` 是归一化单位：`1e-3` 相当于 6378 m，会把 1–4.6 km 的闪电整条判到近平面之后（现 `1e-8` ≈ 0.064 m）。
- **`WeatherSystem` 接线（R2）**：`WeatherSystemOptions.lightningBolt?: boolean`（缺省 **true**；`false` = 不建不 add，整屏闪白 `LightningEffect` 与灯 / 天 / 云 / 地表联动照常）、`bolt?: LightningBolt | null`（可选注入复用：不重复 add、`destroy()` 时不销毁；给出时优先于 `lightningBolt`；仍喂相机与深度 getter）；`scene.effects` 顺序 `rain → snow → lightning → LightningBolt → fog → LensDroplets?`；自建 `new LightningBolt(context, { scene, bottomM: () => this._resolveBoltBottomM() })`（云底高：体积云宿主 `stats().bottomM` 优先，否则 3900），`setDepthView(this._boltDepthGetter())`（每帧重查 `gbufferPass.getDepthView()` → `textures.depthView`，抗 resize）；`this._lightning.onStrike = (strength) => { this._bolt?.strike({ strength }) }`（`LightningEffect.onStrike` 只在主击触发、双闪不重复；两个 rng 完全独立）；只读 `weather.lightningBolt`。**显隐 API（R2 / D1 修法）**：`weather.setLightningBoltVisible(on: boolean): void` 置标志 `_boltVisible`（缺省 true）并立即写 `bolt.show = !_hidden && on`；getter `weather.lightningBoltVisible` 返回该标志（`setHidden` 不改它）。`_apply()` 每帧只写 `bolt.show = !this._hidden && this._boltVisible`、`bolt.updateCamera(camera)` —— 不再无条件覆盖调用方 / 页面的意图。`setHidden(true)` 仍优先（`_hidden` 期间恒隐藏），恢复 `setHidden(false)` 后回到该标志。**关本体只关几何折线**：`strike()` 的整屏闪白、整层云闪、灯光 / 天空脉冲、云内方位照亮、`onStrike` 雷声与 `bolt.flashLevel` 时间表照常；`setLightningBoltVisible(true)` 后恢复几何。`lightningBolt: false`（无本体）/ 注入复用 / `destroy()` 后调用：只改标志、不抛错、不新建本体。`destroy()`：自建 → 移除并销毁；注入 → 不销毁仅解除引用；`this._lightning.onStrike = undefined`。雷声 / 云方位：页面挂 `bolt.onStrike = ev => thunder.play(ev.strength, ev.distanceM)`（每次 `strike` 一次；`hookBoltAudio()` 在重建后重挂，不要覆盖系统对 `_lightning.onStrike` 的转发）；体积云宿主每帧 `host.setLightningBolt?.(origin, dirFlash)`（见下与上表「VolumetricClouds」行）。
- **云内方位照亮（`VolumetricClouds.setLightningBolt(originEcef, intensity)`；R2 终态）**：`originEcef` = 落点归一化 ECEF（与相机 `position` 同系），内部换算到锚点局部 ENU 米写入 `VcParams.bolt @384`（`VC_PARAMS_UBO_BYTES = 400`、`VC_PARAMS_OFFSETS.bolt = 384`）；`intensity` 钳 0..1；`null` / 非三元组 / 非有限落点 / 强度 ≤ 0 或非有限 → `bolt` 槽全 0（权重恒 1.0 → 与旧式逐位一致；不抛错，供宿主每帧无条件下发）；`destroy()` 后为空操作。着色器常量（`src/shaders/VolumetricCloudShader.ts` 的 TS 导出 `VC_BOLT_RADIUS_M = 1600`、`VC_BOLT_BASE = 0.10`、`VC_BOLT_GAIN = 1.55`（波 F-D 起，R2 时为 2.40），WGSL 同名 const 同值，均未进 barrel）。**R2 三处根因修法**：
  - ① **水平距离**：`boltDhM = length(p.xy − vc.bolt.xyz.xy)`（`dH` = 云内采样点 `p` 到落点的东 / 北水平距离，米；`p` = 采样点锚点局部 ENU、落点在地面 z ≈ 0、云底 3900 m、云顶 9100 m）；`boltRel = boltDhM / VC_BOLT_RADIUS_M`；`boltAtten = VC_BOLT_BASE + VC_BOLT_GAIN·exp(−(boltRel·boltRel))` = `0.10 + 1.55·exp(−(dH/1600)²)`：dH = 0 → `0.10 + 1.55 = 1.65`（落在软上限 1.8 以内 —— 波 F-D 从 2.40 下调：2.40 时通道列云体被 ACES 肩部推成成片近白，细丝显不出来）；dH = 1600 m → `0.10 + 1.55·e^−1 ≈ 0.670`；dH = 3200 m → ≈ 0.128；dH ≥ 4800 m → ≈ 0.100（底光）；近 / 远 atten ≈ 16.5×。R1 用三维 `distance(p, bolt.xyz)` 恒 ≥ ~3.6 km → 权重恒 ≈ 0.395 近均匀且整体暗 3×，作废；R2 的 2.40 随波 F-D 作废。
  - ② **驱动源 `boltDrive = max(vc.misc.x, directional)`**（`directional = clamp(vc.bolt.w, 0, 1)`）：`flashBase = boltDrive × VC_FLASH_GAIN(18) × flashMask × dFlash × mix(1.0, VC_CB_FLASH_MUL 2.1, tower)`；`flashAtten = select(1.0, mix(1.0, boltAtten, directional) + haloA·VC_DISCHARGE_ION_GAIN 0.30·directional, directional > 0)`（`haloA` = 云内放电通道电离晕，波 F-D 新增、波 G1 起半径 280 m × 增益 0.30；`directional = 0` 时 `haloA = 0`）；`flash0 = flashBase × flashAtten`；`flash = flash0 / (1 + flash0 / VC_FLASH_CAP 1.8)`。语义：`directional = 0`（未调用 / null / 强度 0）→ `boltDrive = vc.misc.x`、`flashAtten = 1.0` → 与旧式逐位同式（整层旧行为不变）；自然雷击 / `__weather.strike()`（legacy 整层闪与 `bolt.w` 同源 ≈ 0.97）→ `boltDrive` 取 legacy，方位项只做空间再分配（近落点列 ×1.65、远侧 ×0.10 底光，另加电离晕加成）；直接 `bolt.strike({ seed })`（legacy 整层闪 = 0）→ `boltDrive = directional`，云只按方位项发光、无整屏叠层。R1 只取 `vc.misc.x` 会让直接 `bolt.strike()` 时 `flashBase = 0` → 方位项不发光，作废。
  - ③ **`WeatherSystem` 下发**：`flash = clamp01(this._lightning.flashLevel)` 只喂整层 `setLightningFlash` / `_vcFlash` 与灯 / 天 / 云脉冲（逐位不变）；方位强度 `dirFlash = max(clamp01(this._lightning.flashLevel), clamp01(this._bolt.flashLevel))`（新读本体自己的 `flashLevel`）；落点 `origin = bolt !== null && !this._hidden ? bolt.lastStrikeOriginEcef : null`（**不看 `bolt.show` / `_boltVisible`** → `setLightningBoltVisible(false)` 只关几何，不关整层闪照与云方位）；`origin != null && origin.length ≥ 3 && dirFlash > 0.0005 && origin 三项有限` → `host.setLightningBolt?.([origin[0], origin[1], origin[2]], dirFlash)`，否则 `host.setLightningBolt?.(null, 0)`。所以自然雷击 / `__weather.strike()` 两者同源同亮；直接 `bolt.strike({ seed })` 也驱动云内方位照亮且无整屏叠层；`setLightningBoltVisible(false)` 后 strike 仍整屏闪白 + 整层云闪 + 云内方位照亮，只无几何折线。旧宿主无该方法时 `?.` 跳过；`destroy()` 的体积云分支补 `(null, 0)`。原 `setLightningFlash` 语义 / 公式 / 读数不变；`stats()` 追加 `lightningBoltIntensity`、`lightningBoltOriginEcef`（= 最近一次 `setLightningBolt` 的钳制强度与落点）。隔离像素证据（`wd-r2-main/iso-view.cjs 8 p8b`）见下「波 D R2 隔离 / 验证配方与主会话实测」。
- **云内放电通道（波 F-D 引入、波 G1 锐化终态；`src/shaders/VolumetricCloudShader.ts` 的 `vcRaymarch`，仅 `directional > 0` 时计算）**：同一个落点 `bolt` 除了让「落点正上方云塔整体提亮」（上条的 `boltAtten`），还在云内叠出**分叉的蓝白发光细丝**：细丝核心半径 `VC_DISCHARGE_CORE_RADIUS_M = 42` m、窄电离晕 `VC_DISCHARGE_HALO_RADIUS_M = 280` m；6 条分支（`VC_DISCHARGE_BRANCHES`）× 18 段折线（`VC_DISCHARGE_SEGMENTS`）、高度带 `VC_DISCHARGE_START_H 0.04 → VC_DISCHARGE_END_H 0.85`、摆幅 `VC_DISCHARGE_AMP_M = 1300` m；发光增益 `VC_DISCHARGE_CORE_GAIN 10.5 / VC_DISCHARGE_HALO_GAIN 0.28`、软上限 `VC_DISCHARGE_CAP = 4.8`、穿云衰减 `VC_DISCHARGE_PIERCE = 0.08`；电离晕以 `haloA·VC_DISCHARGE_ION_GAIN(0.30)·directional` 加进上条的 `flashAtten`。波 F-R3 的 70 m / 420 m / 6.0 / 0.6 / 0.6 / 3.6 / 10 段 / 4 分支已作废（沿革见「体积云」⑦）。完整公式与历史坑见「体积云」小节「积雨云真三维单体」⑦；隔离配方与实测见下「波 F 云内放电通道隔离 / 验证配方与主会话实测」。
- **主会话 R2 实测（自测，非检查方结论）**：D1 点按钮后 `boltShow: false、boltVisible: false`、按钮「闪电本体：关」、`aria-pressed: false`、`scene.effects` 仍含 `LightningBolt` 但 `show = false`；关态 `strike`：`maxScreenFlash .973、maxCloudBoltI .973、maxBoltFlash .98、bolt.show = false`；重开后 `bolt.show = true`；`setBolt(false)` 后 `bolt.flashLevel` 仍按自身时间表衰减到 0。D6b：`seed 12345` 两次 `strike` 落点相同（距离 0.000 m）；`seed 7` vs `12345` 距 1638.9 m、`7` vs `99` 距 638.7 m；无 seed 两次 3017.9 m（自然雷击每次不同）；`seed 12345` 回击峰时刻 / 强度 `[42 ms .173] → [66 ms .956] → [175 ms .762] → [297 ms .514]`（0.6 s 内归零），`seed 7` 3 峰、`seed 99` 5 峰。R1 冒烟（历史）：强制 `strike` 时 `stats().lightningBoltIntensity` 峰 0.8674 / 0.8022 与 `lightningFlash` 同步、多回击 0.833 → 0.663 → 0.528 → … → 0.738，截图 `wc-d/d-bolt-s0-a.png`、`d-bolt-s1-b.png`、`bp-peak-7.png` 可见冷白主闪 + 分支 + 蓝白外发光、零报错。
- **导出（R2）**：`LightningBolt`、`createLightningRng`、`buildStrokeSchedule`、`boltStrokeEnvelope`、`lightningBoltFlashLevel`、`generateLightningBolt`、`lightningPolylineLength`、`placeLightningStrike`、`buildLightningBoltInstances` + 15 个类型（`LightningBoltOptions / LightningStrikeOptions / LightningStrikeEvent / BoltStrokeKind / BoltStroke / BoltSchedule / LightningPolyline / LightningBoltGeometry / LightningBoltGenOptions / LightningBoltInstanceData / BoltCameraLike / BoltTerrainSampler / BoltTerrainHost / LightningPlacementOptions / LightningStrikePlacement`）已进 barrel；`BOLT_PLACEMENT_SEED_SALT` 与 `BOLT_*`、`LIGHTNING_BOLT_*` 常量只在 `LightningBolt.ts` / `LightningBoltShader.ts` 模块内导出（未进 barrel）。`WeatherSystem` 新增实例方法 `setLightningBoltVisible(on)` 与只读 getter `lightningBoltVisible`（不改 barrel 导出名单）。

### 雷声与声景（W6 音频；`src/audio/ThunderSynth.ts` + `src/audio/WeatherSoundscape.ts`，纯 WebAudio、零音频资产，**不进 barrel**；波 F-A 电平修订）

**大白话**：声音是可选开关（示例 144 默认关，点「声音」按钮或首次点击 / 按键才启动，浏览器要求先有用户手势）。打开后：① 每次闪电落地会在 `距离 ÷ 343 m/s` 秒后响一声雷 —— 近处又炸又脆，越远越闷（低通截频越低）、越小声、拖得越长（2–6 s 的隆隆尾巴）；② 雨声、雪声、风声随天气状态连续变化：雨越大越响越厚，风越大越沉、阵风时一阵阵起伏。没有音频资产：噪声与包络全是程序合成。**波 F-A 修了「电平倒挂」**：以前直击贴脸的雷（0 m）比暴雨的雨声还轻 6.7 dB、暴雨雨床自己就快顶到 0 dBFS —— 现在把雷声抬响（峰值增益 0.85 → 2.0，超过 1 的部分交给总线压缩器限幅）、雨床砍半（0.5 → 0.25）、风声略降（0.4 → 0.3），雪声不动。**电平已经过离线渲染客观审计（25/25 通过），但听感（音色像不像雷 / 像不像雨、雷与雨的平衡）仍未经人耳验证 —— 必须由用户亲自试听 wav，AI 只能量化、不能替人耳判断。**

**专业说明（终态；常数以源码字面值为准；两个类均不进 `src/index.ts` barrel、只在 `src/audio/*` 深路径；只 `import type AudioBus`，属 audio 叶子层；`AudioBus` 未改；波 F-A 只改 3 个电平常量，API / 节点图 / 包络 / 滤波公式 / 测试口径均未变）**：
- **`ThunderSynth`**：`new ThunderSynth(bus: AudioBus, opts?: { seed?; maxConcurrent? })`（`THUNDER_DEFAULT_SEED = 0x7a3d1c5f`；`maxConcurrent` 缺省 `THUNDER_MAX_CONCURRENT = 8`，含延迟中的）；只读 `pendingCount`（延迟中）/ `activeCount`（正在响）；`play(strength = 1, distanceM = 0): void`；`dispose(): void`（幂等：停源、断接、清定时器）。构造不碰 WebAudio；噪声缓冲首次真正响雷才惰性生成。
  - **发声条件**：`disposed` / 总线无 `context` 或 `busInput` / `ctx.state !== 'running'`（未 resume、suspended）/ 峰值 ≤ `THUNDER_AUDIBLE_GAIN_FLOOR = 1e-4` / `activeCount + pendingCount ≥ maxConcurrent` → 静默 no-op（不抛错、不排程、不建任何节点）；延迟 = `setTimeout(delaySec(distanceM)·1000)`（0 → 当帧直接响；定时器触发时再核一次 disposed / context 未换且仍 running / 未超限）。
  - **纯函数**（具名导出，深路径）：`delaySec(d) = d / 343`（`THUNDER_SPEED_OF_SOUND_MPS = 343`；负 / NaN 按 0）；`gainForDistance(d) = clamp01(1 / ((1 + d/800) · (1 + d/12000)))`（`THUNDER_DISTANCE_REF_M = 800` 球面扩散、`THUNDER_ABSORPTION_M = 12000` 大气吸收；d = 0 → 1，+∞ → 0）；`sanitizeStrength(s) = clamp01(s)`；`envelopeDurationSec(d, strength = 1)`：`span = e^{−d/2500}`、`base = 2 + 4·(1 − span)`、`raw = base·(0.88 + 0.12·s)`、钳 `[2, 6]`（`THUNDER_MIN_DURATION_SEC = 2`、`THUNDER_MAX_DURATION_SEC = 6`、`THUNDER_TAIL_SCALE_M = 2500`）；`thunderPeakGain(strength, d) = 2.0 · clamp01(clamp01(strength) · gainForDistance(d))`（`THUNDER_PEAK_GAIN = 2.0`，值域 [0, 2.0]；强度 1、零距离 = 2.0 线性 = 直击 / 贴脸档，**超过 1 的部分由总线现有的压缩器（`AudioBus` 的 DynamicsCompressor）限幅**，越远仍按 `gainForDistance` 衰减；波 F-A 前为 0.85）；`lowpassCutoffHz(d) = 220 + (9000 − 220)·e^{−d/1500}` 钳 `[220, 9000]`（`THUNDER_CUTOFF_NEAR_HZ = 9000`、`FAR = 220`、`DECAY_M = 1500`）；`crackTailCutoffHz(d) = clamp(lowpassCutoffHz(d)·0.3, 220, 9000)`；`rumbleCutoffHz(d) = clamp(lowpassCutoffHz(d)·0.15, 90, 450)`（`RUMBLE_CUTOFF_MIN_HZ = 90 / MAX = 450`）；`crackLevelFor(d) = 0.25 + 0.65·e^{−d/1500}`（近 0.9 → 远 0.25）；`rumbleLevelFor(d) = 0.75 + 0.25·(1 − e^{−d/1500})`（近 0.75 → 远 1）；`thunderEnvelope(strength, d) → { crack, rumble, durationSec }`（`THUNDER_ENVELOPE_CURVE_HZ = 200` 点/秒、首尾为 0、各自峰值归一化、相位只由距离决定、强度只影响时长 —— 同参数逐位确定）；`synthesizeThunderNoise(length, seed)`。
  - **节点图（每次 `play` 一套，响完自动回收）**：惰性生成的 6.1 s 立体声噪声缓冲（棕噪泄漏积分 + 粉噪 Kellet，`THUNDER_NOISE_BUFFER_SEC = 6.1`）→ `AudioBufferSourceNode` → 两路并行：**脆响层** `crackLP`（lowpass，Q 0.7，频率 `lowpassCutoffHz(d)` → 在 `durationSec` 内 `exponentialRampToValueAtTime` 到 `crackTailCutoffHz(d)`：从「炸」过渡到「闷」）→ `crackGain`（`setValueCurveAtTime(env.crack × crackLevelFor(d), t0, durationSec)`）；**隆隆层** `rumbleLP`（lowpass，Q 0.9，恒定 `rumbleCutoffHz(d)`）→ `rumbleGain`（`env.rumble × rumbleLevelFor(d)`）→ 两路汇入 `outGain`（`gain = thunderPeakGain(strength, d)`）→ `bus.busInput`（总线主增益之前）。每声雷 1 源 + 2 低通 + 3 增益；`source.start(t0)`、`stop(tEnd + 0.05)`；`onended` 自动断开并回收计数。自持节点不走 `AudioBus.register / play`。
- **`WeatherSoundscape`**（连续声景：雨 / 雪 / 风三层）：`new WeatherSoundscape(bus)`（构造零副作用、无节点）；只读 `started` / `disposed`；`start(): Promise<void>`（`bus.resume()` → 建图；幂等，并发共享同一 Promise；失败后可重试；`dispose()` 之后 `start()` 直接 resolve `undefined`、不触总线不重建；总线未接线 → reject）；`update(state: WeatherSoundscapeState)`（`{ rainIntensity; snowIntensity; windSpeedMs; gustMs? }`；`start()` 之前 / `dispose()` 之后为安全 no-op；非有限 / 缺省按 0）；`dispose(): void`（幂等：停 5 个源 / LFO、断开全部 17 个节点；单节点失败 `console.error` 上报不吞）。
  - **节点图（`start()` 一次建好，全部增益 0 起步，`update()` 用 `setTargetAtTime` 平滑调参，不咔哒）**：白噪（2 s 循环、立体声、左右去相关）→ 雨 `rainHP(highpass)` → `rainLP(lowpass)` → `rainGain` → `rainMod` → `busInput`，`rainLfo`（正弦 `RAIN_SHIMMER_HZ = 0.43` Hz）→ `rainLfoDepth`（`RAIN_SHIMMER_DEPTH = 0.16`，乘性 1 ± 0.16 轻微颗粒起伏）→ `rainMod.gain`；同一白噪 → 雪 `snowLP`（lowpass `SNOW_LOWPASS_HZ = 1600`、Q `SNOW_LOWPASS_Q = 0.3`）→ `snowGain` → `busInput`；粉噪（Kellet 三极点近似）→ 风 `windHP`（highpass `WIND_HIGHPASS_HZ = 55`）→ `windLP`（lowpass）→ `windGain` → `windMod` → `busInput`，`windLfo` → `windLfoDepth` → `windMod.gain`（阵风起伏，乘性 1 ± depth）。共 17 节点 = 2 缓冲 + 3 bufferSource + 5 biquad + 7 gain + 2 sine LFO。
  - **纯函数**（具名导出，深路径）：`rainGainFor(r) = 0.25·r^1.3`（`RAIN_MAX_GAIN = 0.25`、`RAIN_GAIN_EXPONENT = 1.3`；波 F-A 前为 0.5）；`rainHighpassHzFor(r) = 1100 − (1100 − 260)·r`（`RAIN_HIGHPASS_MAX_HZ = 1100` → `MIN = 260`，随雨强单调不增）；`rainLowpassHzFor(r) = 4200 + (12000 − 4200)·r`（`RAIN_LOWPASS_MIN_HZ = 4200` → `MAX = 12000`）；`snowGainFor(s) = 0.14·s^1.2`（`SNOW_MAX_GAIN = 0.14`、`SNOW_GAIN_EXPONENT = 1.2`；波 F-A 未动）；`effectiveWindSpeed(w, gust = 0) = clamp(w + 0.5·gust, 0, 60)`（`WIND_GUST_SPEED_WEIGHT = 0.5`、`WIND_INPUT_MAX_MS = 60`）；`windGainFor(w) = 0.3·(1 − e^{−min(w, 60)/10})`（`WIND_MAX_GAIN = 0.3`、`WIND_GAIN_SCALE_MS = 10`；波 F-A 前为 0.4）；`windLowpassHzFor(w) = 180 + (1400 − 180)·(1 − e^{−w/10})`（`MIN = 180 / MAX = 1400`）；`windLfoHzFor(w) = 0.18 + (0.75 − 0.18)·(1 − e^{−w/10})`；`windGustDepthFor(w, gust = 0)`：`windPart = (1 − e^{−w/10})·0.5`、`gustPart = gust/(gust + 8)`（`WIND_GUST_HALF_MS = 8`）、`k = max(windPart, gustPart)`、`depth = 0.22 + (0.55 − 0.22)·k` 钳 `[0.22, 0.55]`（`WIND_LFO_DEPTH_BASE = 0.22 / MAX = 0.55`）。常量还有 `WIND_LFO_MIN_HZ = 0.18 / MAX = 0.75`、`RAIN_SMOOTHING_SEC = 0.35`、`SNOW_SMOOTHING_SEC = 0.5`、`WIND_SMOOTHING_SEC = 0.6`、`SOUNDSCAPE_NOISE_SEC = 2`。
  - **`update()` 写 8 个 AudioParam**（全部 `setTargetAtTime`）：雨增益 / 雨高通 / 雨低通（τ 0.35 s）；雪增益（τ 0.5 s）；风增益 `windGainFor(effectiveWindSpeed)` / 风低通 / 风 LFO 频率 / 风 LFO 深度 `windGustDepthFor(w, gust)`（τ 0.6 s）；有效风速 = `wind + 0.5·gust` 钳 60。
- **电平审计（波 F-A；主会话离线渲染实测，自测、非检查方结论；报告 `.omc/tmp/weather-f/audio/report.md`）**：方法 = headless Edge `OfflineAudioContext`（48 kHz / 16-bit 立体声）原样离线渲染真实引擎代码（`AudioBus` / `ThunderSynth` / `WeatherSoundscape` 经 esbuild 打包，`setTimeout` 映射回离线时间轴，滤波 / 包络曲线 / DynamicsCompressor 全是真实 WebAudio DSP；产物 `.omc/tmp/weather-f/audio/out/*.wav` + `metrics.json`，修前基线 `out_baseline/` + `metrics_baseline.json`）。
  - **缺陷（电平倒挂）**：修前直击雷（0 m）peak **−7.90 dBFS** / RMS −28.38，比暴雨雨床 peak **−1.17 dBFS** / RMS −12.17 还轻（直击 peak 比暴雨床低 **6.73 dB**；1500 m 雷 peak 低 13.29 dB）；暴雨床单独峰值余量只剩 0.87 dB，最坏混音 −0.22 dBFS。属「雷声过轻 + 雨床过响」。
  - **修正**（仅 3 个常量）：`THUNDER_PEAK_GAIN` 0.85 → **2.0**（线性 +7.4 dB）；`RAIN_MAX_GAIN` 0.5 → **0.25**（雨床 −6 dB）；`WIND_MAX_GAIN` 0.4 → **0.3**（−2.5 dB）；`SNOW_MAX_GAIN` 0.14 不动。候选 2.4 曾试：直击雷与最坏混音均削波（peak 1.060 / 1.121、clip 19 / 11 样本）→ 回退 2.0。
  - **修后实测**：直击雷（0 m）peak **−0.90 dBFS**（比暴雨床 peak −6.43 高 **5.52 dB**）、短时 100 ms RMS −10.20 dBFS（比暴雨床 RMS −18.01 高 7.81 dB）；1500 / 3500 / 5500 m 峰值 **−7.05 / −15.35 / −20.24 dBFS**、频谱质心 **162 → 76 → 47 Hz**（<150 Hz 能量 61.8% → 87.2% → 97.1%，越远越闷）、100 ms 峰 RMS −16.84 / −24.96 / −29.87 dBFS；延迟 `d/343` 在真实引擎路径逐位命中（setTimeout 捕获值 4373.178 / 10204.082 / 16034.985 ms），波形起音仅比理论晚 **6.2–6.7 ms**（总线压缩器 lookahead 与包络起音）；最坏混音（暴雨 + 风 + 3 记近雷叠放）peak **−0.48 dBFS**、float clip = 0 / WAV 饱和 = 0（全部 11 个 wav 零削波）；四个 loop（中雨 / 暴雨 / 雪 / 风）接缝 / 相邻最大步长 0.45 / 0.14 / 0.42 / 0.40（均 < 1 → 无 click）；`update` 雨 0→1→0 阶跃无爆音（上升 10–90% 1.18 s、回落 →10% 0.69 s）；稳态：暴雨 peak −6.43 / RMS −18.01、中雨 −12.91 / −24.81、风（12 m/s + 阵风 7）−13.73 / −29.19、雪（0.6）−24.48 / −36.49 dBFS；**25 / 25 项检查 PASS**。
- **示例 144 页面接线**：`import { AudioBus } from '/src/audio/AudioBus.ts'`、`ThunderSynth`、`WeatherSoundscape`；`const bus = new AudioBus(); const thunder = new ThunderSynth(bus); const sc = new WeatherSoundscape(bus);`（构造不建 AudioContext）；`startAudio()` = `Promise.resolve(bus.resume()).then(() => sc.start()).catch(err => console.error('[144] 声景启动失败（不影响渲染）', err))` —— 由「声音」按钮（首次开启即用户手势）或首次 `pointerdown` / `keydown`（`{ once: true }`，且仅 `soundOn` 时）触发；`hookBoltAudio()`：`weather.setLightningBoltVisible(boltOn)`（R2：不再直接写 `bolt.show`，经 `WeatherSystem` API 设显隐标志）、`bolt.onStrike = ev => { if (soundOn) thunder.play(ev.strength, ev.distanceM); }`（初始构造、切体积云、`setLens` 重建后都重挂）；`preRender` 约 120 ms 节流：`if (soundOn && now - soundAt > 120) { soundAt = now; const ws = weather.state; sc.update({ rainIntensity: ws.rainIntensity, snowIntensity: ws.snowIntensity, windSpeedMs: ws.windSpeedMs, gustMs: ws.gustMs }); }`；`setSound(false)` → `soundOn = false` 且 `sc.update({ rainIntensity: 0, snowIntensity: 0, windSpeedMs: 0, gustMs: 0 })` 平滑归零、**不 dispose**；`setSound(true)` → `startAudio()`。声音失败只 `console.error`，不影响渲染。面板按钮 `soundToggle`（`data-testid="sound-toggle"`，默认「声音：关」）、调试钩子 `window.__weather.setSound(on = true)` / `soundOn()`。
- **测试**：`tests/audio` 4 个文件 35 条（纯函数单调性 / 边界、节点图与门控、幂等与回收；波 F-A 只改常量，`tests/audio/thunderSynth.spec.ts` 随新电平更新钉值，条数以主会话 vitest 输出为准）。
- **未验证 / 未做**：**听感（音色是否「像雷 / 像雨」、雷与雨的听感平衡、远近闷响的主观舒适度）未经人耳验证** —— AI 只能给客观量化、不能替人耳判断；需用户亲自用播放器试听 `.omc/tmp/weather-f/audio/out/*.wav`（建议顺序：`thunder_close_1500m.wav` → `thunder_mid_3500m.wav` → `thunder_far_5500m.wav` → 三个 loop → `mix_thunderstorm_worst.wav`）。报告登记的非阻断后续：同距离两次雷用同一确定性噪声底与同相位包络（尾部多样性可打磨）；无 panner / 方位（不做 HRTF / 空间化、不随相机朝向平移声像）；`mix_thunderstorm_worst.wav` 余量 0.48 dB 偏薄（三记近雷重叠的极端情形）。

### 镜头雨滴 `LensDroplets`（W7；波 F-C 重做「同域差值纯加色」；`src/effect/LensDroplets.ts` + `src/shaders/LensDropletsShader.ts`）

**大白话**：下雨时抬头看，镜头前会挂上水珠：珠内的画面被鱼眼压缩、带一点色散和柔高光，像一小滴凸透镜；另外还有几列断续下滑的「头珠 + 小尾珠」水珠串。波 F 之前有两个真毛病：① 水珠里的画面取的是「雾之前」的场景，比屏幕上雾后的像素暗一截，旧做法又拿它整块替换目标像素 → 亮背景上冒出一颗颗发黑的「黑珍珠 / 烟色珠」；② 远眺、轻俯视机位几乎看不到水珠（旧曝光区间太窄），流痕还拖着蝌蚪状长尾。**现在（波 F-C R4 终态）改成**：屏幕原像素 100% 保留，只把「折射后的画面 − 原画面」的差值加回去（同域差值纯加色）—— 雾的亮基线不丢，珠内是珠心周围约 2 倍半径背景被压缩进来的图案，均匀背景上轻微净提亮（集光感）；流痕改成「头珠 + 最多两颗渐小的短泪珠」；强度仰角区间放宽到 `elevationDot ∈ [−0.62, 0.30]` → 远眺 / 轻俯视都有水珠，强俯视才趋零。雪天仍不结珠；不下雨或强度为 0 时完全不干活、不分配任何 GPU 资源。

**专业说明（终态；常数以源码字面值为准）**：
- **类**：`class LensDroplets implements IPass`，`label = 'LensDroplets'`、`taaLayer = 'post'`（TAA resolve 之后、色调映射之前；与 `FogEffect / LightningEffect` 同域，输入输出线性 HDR rgba16float）；`show`；`constructor(context: Context | null, options?: LensDropletsOptions { intensity?; refractionPx?; streakAmount? })`（构造只存值、不碰 device、不分配资源；缺省 `intensity = 0`、`refractionPx = LENS_DROPLET_REFRACTION_PX = 13`（钳 [0, 32]）、`streakAmount = 1`（钳 [0, 1]））；只读 `intensity`（`get intensity()`）与 `setIntensity(v)`（钳 [0, 1]，非有限 → 0）；只读 `cameraElevationDot`；`setWeatherInfluence(input: LensDropletInput | null | undefined): number`（按 `lensDropletIntensity` 设强度并返回；未给 `elevationDot` 用最近一次 `updateCamera` 存的相机仰角；`null` → 0）；`setTimeOverride(timeSec: number | null)` / 只读 `timeOverride`（钉死确定性时间，`null` / 非有限恢复用 `execute` 的 `time`）；`updateCamera(camera)`、`resize(w, h)`、`setSourceHistory(getter: () => GPUTextureView | null | null)`（别名 `bindSceneHistory`）、`setTargetFormat(format)`、`prepare()`、`execute(encoder, target, time)`、`destroy()`（幂等；之后 `prepare / execute` 空操作）。
- **纯函数（进 barrel）**：`lensDropletIntensity(input)`：`exposure = smoothstep(LENS_DROPLET_ELEVATION_MIN −0.62, LENS_DROPLET_ELEVATION_MAX 0.30, elevationDot)`、`intensity = clamp01(rainIntensity·exposure + LENS_DROPLET_SNOW_COEFFICIENT(0)·snowIntensity)`（`elevationDot` 缺省 / 非有限 → 1（全暴露）、钳 [−1, 1]；rain 缺省 / 非有限 / ≤ 0 → 恒 0，即使 snow > 0；雪天不结珠）；`lensCameraElevationDot(position, direction) = dot(normalize(direction), normalize(position))`（仰视 > 0、俯视 < 0；缺字段 / 零长度 / 非有限 → 1）；`lensSmoothstep(e0, e1, x)`；`lensHash21(x, y)`（正弦哈希，与 WGSL `lensHash21` 同式）；`lensDropletCell(cellX, cellY, timeSec, intensity) → LensDropletCell { present, offsetX, offsetY, radius, life, envelope }`（WGSL `lensBeads` 的 CPU 镜像，确定性）；`lensDomeNormal(rx, ry)`。类型 `LensDropletInput { rainIntensity?; snowIntensity?; elevationDot? }`、`LensDropletsOptions`、`LensDropletsVec3`、`LensDropletsCameraLike { position?; direction? }`、`LensDropletCell`。
- **常量（`LensDroplets.ts`，进 barrel；WGSL 同名 const 逐值对应）**：`LENS_DROPLET_ELEVATION_MIN = -0.62`（≈ −38.3° 以下 exposure = 0）、`LENS_DROPLET_ELEVATION_MAX = 0.30`（≈ 17.5° 以上 exposure = 1）、`LENS_DROPLET_SNOW_COEFFICIENT = 0`、`LENS_DROPLET_REFRACTION_PX = 13`、`LENS_DROPLET_GRID_CELLS = 12`、`LENS_DROPLET_BEAD_RADIUS_MIN = 0.09`、`LENS_DROPLET_BEAD_RADIUS_MAX = 0.3`、`LENS_DROPLET_BEAD_OFFSET_MAX = 0.09`、`LENS_DROPLET_BEAD_WOBBLE = 0.02`、`LENS_DROPLET_BEAD_SLIDE_MAX = 0.08`、`LENS_DROPLET_BEAD_DENSITY_MIN = 0.2`、`LENS_DROPLET_BEAD_DENSITY_MAX = 0.8`、`LENS_DROPLET_DOME_SLOPE = 0.92`；波 F-C 观感常量：`LENS_DROPLET_DISPERSION_PX = 0.35`、`LENS_DROPLET_REFR_GAIN = 1.55`、`LENS_DROPLET_GRAD_BASE = 1.1`、`LENS_DROPLET_GRAD_NY = 0.08`、`LENS_DROPLET_DARK_CLAMP = 0.3`、`LENS_DROPLET_CORE_SOFT = 0.55`、`LENS_DROPLET_ZOOM_PULL = 2`、`LENS_DROPLET_REFR_MAX_PX = 12`、`LENS_DROPLET_BLUR_PX = 2.2`、`LENS_DROPLET_SPEC_POW = 28`、`LENS_DROPLET_SPEC_GAIN = 0.8`、`LENS_DROPLET_SPEC2_POW = 42`、`LENS_DROPLET_SPEC2_GAIN = 0.32`、`LENS_DROPLET_RIM_POW = 2.2`、`LENS_DROPLET_FRESNEL_GAIN = 0.85`、`LENS_DROPLET_STREAK_COLS = 10`、`LENS_DROPLET_STREAK_ROWS = 3.5`、`LENS_DROPLET_STREAK_RADIUS_MIN = 0.004`、`LENS_DROPLET_STREAK_RADIUS_MAX = 0.0075`、`LENS_DROPLET_STREAK_DENSITY_MIN = 0.08`、`LENS_DROPLET_STREAK_DENSITY_MAX = 0.55`、`LENS_DROPLET_STREAK_TAIL_GAP = 2.2`、`LENS_DROPLET_STREAK_TAIL_RX1 = 0.55`、`LENS_DROPLET_STREAK_TAIL_RX2 = 0.38`、`LENS_DROPLET_STREAK_TAIL_ELONG = 1.25`、`LENS_DROPLET_STREAK_TAIL_GATE1 = 0.35`、`LENS_DROPLET_STREAK_TAIL_GATE2 = 0.65`；`LENS_DROPLETS_SHADER`、`LENS_DROPLETS_UNIFORM_FLOATS = 8`、`LENS_DROPLETS_UNIFORM_BYTES = 32`（由 `LensDroplets.ts` 再导出，均未进 barrel）。W7 首版的 `LENS_DROPLET_*` 旧值（缺省折射 8、仰角 −0.1 / 0.45、半径 0.07–0.22、偏移 0.14、下滑 0.1、密度上限 0.72、`DOME_SLOPE 0.85` 及 `CENTER_GAIN / ENV_REL / ENV_LIFT / CORE_ALPHA / REFR_ADD / CHROMA_GAIN / RIM_ALPHA / SHADE_FLOOR / STREAK_LEN_*` 等）全部作废。
- **强度标定（rain = 1 时的期望值，单测钉住）**：`elevationDot` −0.62 → 0、−0.5 → ≈ 0.047、−0.3 → ≈ 0.279、−0.17 → ≈ 0.484、0 → ≈ 0.750、+0.24 → ≈ 0.988、≥ 0.30 → 1。含义：水平远眺（pitch −10°，dot ≈ −0.17）≈ 0.48·rain、地平线 dot 0 ≈ 0.75·rain、轻俯视 dot −0.3 ≈ 0.28·rain、强俯视 dot ≤ −0.7 趋 0（不挡近地操作）；仰视 ≥ 17.5° 满曝光。主会话实测（rain 预设，各机位强度）：far **.284** / mid **.218** / ground **.491** / 仰 24° **.600** / 俯 20° **.133**。
- **UBO（32 B：2 × vec4，未变）**：`params = (intensity, timeSec, aspect = w/h, refrPx)`、`viewport = (widthPx, heightPx, streakAmount, 0)`；绑定 `@group(0) @binding(0)` uniform、`binding(1)` `srcTex : texture_2d<f32>`（= 折射源）、`binding(2)` 线性采样器（clamp-to-edge）。管线混合：`color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }`、`alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' }` —— **纯加色**：目标颜色 100% 保留、输出 alpha = 0 且不改写目标 alpha。
- **程序化水滴（无任何贴图资产；坐标 `p = (uv.x·aspect, uv.y)`，单位 = 屏高，uv.y 向下）**：
  - **珠滴层 `lensBeads`**：每屏高 12 × 12 哈希网格（WGSL `LENS_GRID_CELLS = 12`），每格至多一颗圆顶水滴：占用 `h0 ≤ density = mix(0.20, 0.80, intensity)`；生命周期 `life = fract(t·(0.045 + 0.05·h1) + h2)`、包络 `env = smoothstep(0, 0.14, life)·(1 − smoothstep(0.80, 1, life))`（淡入 → 停留 → 后半段受重力下滑 → 淡出；`env ≤ 0.001` 直接为空）；`size = 0.62 + 0.38·intensity`、半径 `rad = mix(0.09, 0.30, sqrt(h3))·size·(0.74 + 0.26·env)`（`sqrt(h3)` 偏中大珠）；下滑 `slide = smoothstep(0.55, 1, life)·0.08·(0.35 + 0.65·h4)`、微摆 `wob = (±0.02)·(sin(t·0.7 + h3·2π), cos(t·0.53 + h4·2π))`；滴心偏移 `= ±0.09 格 + 微摆 + (0, slide)`（偏移 + 抖动 + 下滑 + 半径 ≤ 0.48 格 < 0.5 格 → 不跨格被裁）；归一化局部坐标 `q = (f − off) / rad`、`rr = dot(q, q)`；圆顶 `shape = 1 − smoothstep(0.74, 1, rr)`、`cover = shape·env`（`≤ 0.0005` 为空）；法线 `nx = q.x·0.92`、`ny = q.y·0.92`、`nz = sqrt(max(1 − nx² − ny², 0))`（`LENS_DOME_SLOPE = 0.92`）；同时输出滴水中心 `(cx, cy) = 格心 + off`（供鱼眼缩小采样）。
  - **流痕层 `lensStreaks`**（波 F-C：断续珠串，去蝌蚪拖尾）：10 列（`LENS_STREAK_COLS = 10`、每列纵向 `LENS_STREAK_ROWS = 3.5` 格 / 屏高）细短水痕，列内横向位置固定：列占用 `r0 ≤ density = mix(0.08, 0.55, intensity)` 且 `streakAmount > 0.001`；列偏移 `xoff = (r1 − 0.5)·0.56` 列、横向局部 `xr = (fx − xoff) / 10`；下滑 `qy = p.y·3.5 − t·speed + r3`（`speed = 0.07 + 0.09·r2`，周期环绕），`d = fract(qy) − 0.86`（`d < −0.5` 时 +1 → 头珠附近取 0）、`dyH = d / 3.5`；`size = 0.65 + 0.35·intensity`、头珠半径 `rHead = mix(0.004, 0.0075, r2)·size`；**头珠**是圆滴 `qh = (xr, dyH)/rHead`、`c = 1 − smoothstep(0.74, 1, rh2)`；头部上方（`d < 0`）**最多两颗尾珠**（独立椭圆小珠，不是连续尾）：尾珠 1 横径 `rx1 = rHead·0.55`、纵径 `ry1 = rx1·1.25`、中心在头部上方 `rHead·2.2`、覆盖 `× 0.85`、仅 `r4 > 0.35` 的列出现；尾珠 2 横径 `rx2 = rHead·0.38`、纵径 `rx2·1.25`、中心在上方 `rHead·2.2·2 = rHead·4.4`、覆盖 `× 0.65`、仅 `r4 > 0.65` 的列出现；三颗里取覆盖最大者作为本像素的圆顶（法线 `best·0.92`、`nz = sqrt(max(1 − nx² − ny², 0))`）与滴心 `(bestCx, bestCy)`；`cover = clamp(bestC, 0, 1)·amount`（`≤ 0.0005` 为空）。`LENS_STREAK_TAIL_GAP 2.2 / RX1 0.55 / RX2 0.38 / ELONG 1.25 / GATE1 0.35 / GATE2 0.65`、`LENS_STREAK_RMIN 0.004 / RMAX 0.0075`。
  - **两层合成**：珠滴在前，流痕只补珠滴未覆盖处（`wB = bead.cover`、`wS = streak.cover·(1 − bead.cover)`、`cov = wB + wS`）；法线按覆盖度加权归一 `n_xy = (bead.n·wB + streak.n·wS) / cov`、`nz = sqrt(max(1 − nx² − ny², 0))`；滴心同理加权 `centerUv`。
- **片元 `fs_main`（R4「同域差值叠加」）**：`intensity ≤ 1e-4` 或总覆盖 `cov ≤ 0.0005` → `discard`（不写色）。记 `resScale = hPx / 1080`、`rel = uv − centerUv`。
  - **鱼眼缩小采样**：`zoomUv = centerUv + rel·LENS_ZOOM_PULL(2.0)` —— 滴心采滴心处、滴边收进约 2 倍半径的外围背景（周围一大圈被压缩进珠内）；再叠半球圆顶法线的折射偏移。
  - **折射偏移**：`refrPx = params.w·resScale·(0.55 + 0.45·inten)`（缺省 `params.w = 13` → 1080p 最大 13 px × (0.55 + 0.45·inten)）、`offRaw = (nx/aspect, ny)·(refrPx / hPx)`，像素长度超过 `LENS_REFR_MAX_PX·resScale`（12 px @1080p）时按比例缩回上限（护栏）；`refrUvG = clamp(zoomUv − offClamped)`（G 通道直通）。
  - **色散**：`dispDir = normalize((rel.x·aspect, rel.y))`（沿滴径向），`dispPx = LENS_DISPERSION_PX(0.35)·resScale`、`dispUv = (dispDir.x/aspect, dispDir.y)·(dispPx/hPx)`；`refrUvR = clamp(refrUvG − dispUv)`、`refrUvB = clamp(refrUvG + dispUv)`；三次 `textureSampleLevel(…, 0.0)`（显式 LOD 0）取 `R.r / G.g / B.b` → `refr = vec3(colR.r, colG.g, colB.b)`（珠心径向 ≈ 0 → 无色散）。
  - **原景基色 `base`**：3-tap 对角轻模糊（`baseC` = `in.uv`、`baseD / baseE` = `in.uv ± bUv`，`bUv = (blurPx/(aspect·hPx), blurPx/hPx)·0.70710678`，`blurPx = LENS_BLUR_PX(2.2)·resScale`，各 `textureSampleLevel(…, 0.0)`）→ `base = (baseC + baseD + baseE) / 3.0`；`refr` 与 `base` 同属 src 历史域。
  - **差值**：`lensW = smoothstep(0, LENS_CORE_SOFT(0.55), nz)`（滴内主体全权重、外缘经 `cov` 平滑归零）；`grad = LENS_GRAD_BASE(1.10) + ny·LENS_GRAD_NY(0.08)`（下缘更亮、上缘略收）；`deltaRaw = refr·(LENS_REFR_GAIN(1.55)·grad) − base`；`deltaFloor = −base·LENS_DARK_CLAMP(0.30)`（每通道负值最多扣掉原像素的三成 → 结构上不会整块变黑）；`deltaClamped = max(deltaRaw, deltaFloor)`；`deltaRefr = deltaClamped·(lensW·cov)`。均匀背景（refr ≈ base）上 `delta ≈ base·(1.55·grad − 1)` > 0 → 轻微净提亮（集光感）。
  - **高光（加色，不乘差值钳位）**：`n3 = (nx, ny, nz)`、`refl = reflect((0, 0, −1), n3)`；主光 `lightDir = normalize((−0.28, −0.55, 0.80))` → `spec = pow(max(dot(refl, lightDir), 0), LENS_SPEC_POW 28)·LENS_SPEC_GAIN 0.8`；二次反射点 `lightDir2 = normalize((0.42, 0.30, 0.86))` → `spec2 = pow(max(dot(refl, lightDir2), 0), LENS_SPEC2_POW 42)·LENS_SPEC2_GAIN 0.32`（位于主高光对侧右下，更小更弱）；Fresnel 亮环 `rim = pow(1 − nz, LENS_RIM_POW 2.2)·LENS_FRESNEL_GAIN 0.85`，按受光偏置 `lit = clamp(0.5 − 0.5·(nx·0.61 + ny·0.79), 0, 1)` 乘 `(0.35 + 0.65·lit)`（上左受光侧更亮）；`hlScale = (0.6 + 0.4·inten)·cov`；`hl = (1.0, 0.98, 0.94)·((spec + spec2 + rim·(0.35 + 0.65·lit))·hlScale)`。
  - **输出**：`return vec4(deltaRefr + hl, 0.0)` —— 最终颜色 = 目标原值 `dst` + `deltaRefr` + `hl`（`hl` 含 `cov` 权重）。非水滴像素 `discard`（目标上已有的雾 / 雨丝 / 闪白原样保留）。
- **`execute`**：`destroyed / failed` → 返回；`intensity ≤ 0` → 零编码早退（不取源、不 prepare、不写 uniform、不碰 encoder）；`!show` → 返回；history getter 返回 null → 本帧不画；首次真正绘制才 `prepare()`（UBO / 采样器 / BGL / 管线全部惰性创建）；UBO 8 floats（`inten, t, w/h, refractionPx, w, h, streakAmount, 0`）→ `writeBuffer` → `beginRenderPass(loadOp 'load' / store)` → `draw(3)`。画面只由 `time`（秒）驱动，可用 `setTimeOverride` 钉死。
- **折射源 = `scene.sceneColorHistory`（约束 + 波 F-C 两个历史坑）**：① history 是「TAA 之前、post 层特效之前」的干净场景色 —— **不含雾、不含雨丝（Weather 粒子是 post 特效）、不含闪白 / 水滴自身**；② TAA 开启时 history 底层是**带抖动（jitter）的帧**：滴内折射采样带亚像素抖动，属现状；③ 本 pass **不能**自己 `copyTextureToTexture(target)`（`execute` 只有 `GPUTextureView`、TAA + HDR 时 target 是 Resolve RT 无 COPY_SRC）→ 只读采样 Scene 拷好的 history；history 仅在 HDR + `postProcess.enabled` 时非空（关闭 / 未就绪 → 该帧零编码早退）。
  - **历史坑 ①「黑珍珠 / 烟色珠」**：history 是雾 / 闪白**之前**的 HDR 场景，比屏幕上雾后的像素暗 30–50 灰阶 —— 旧做法以高 alpha 把整块目标替换成折射色，亮背景（雾天、朝太阳）上就出现一颗颗发黑的珠子（波 F 一轮、三轮实测 far `dark>20` 1.5%、up24 1.9%）。修法 = 本节「同域差值纯加色」：只在同域里加 `refr·gain − base` 的差，dst 的雾亮基线 100% 保留，负差值再钳到 −0.30·base。
  - **历史坑 ②「量法必须去雨丝」**：验收统计不能用单帧直接对比开 / 关 lens —— 雨丝在动，帧差会带来对称的假暗 / 假亮 3–5%。口径应为「每状态取多帧逐像素时间中位数」或把雨丝隐藏后再比。
- **晴天零开销（三层保障）**：① `WeatherSystemOptions.lens` 缺省 `false` → 不建不 add、结构上零命令；② 已建但 `show = false` → EffectManager 跳过（不下发格式、不调 `execute`）；③ `execute` 首行 `intensity ≤ 0` 直接 return + 全部 GPU 资源懒建在 `prepare()` → 晴天一个 buffer / 管线都不分配。
- **`WeatherSystem` 接线（未变）**：`WeatherSystemOptions.lens?: boolean`（缺省 **false**）；仅 `true` 时构造 `new LensDroplets(context, { intensity: 0 })` → `setSourceHistory(() => scene.sceneColorHistory ?? null)` → `scene.effects.add(lens)`（`scene.effects` 顺序末尾 = 雾之后）；只读 `weather.lensDroplets`；`_applyLens` 每帧：`lens.show = !hidden`、`lens.setIntensity(lensDropletIntensity({ rainIntensity: s.rainIntensity, snowIntensity: s.snowIntensity, elevationDot: lensCameraElevationDot(cam.position, cam.direction) }))`；`destroy()`：`scene.effects.remove(lens)` + `lens.show = false` + `lens.destroy()` + 置 null。强度随状态过渡连续变化 → 雨起雨停平滑淡入淡出；W8 质量档 `lensDroplets: false`（off / low / medium）时不建。
- **示例 144 页面（未变）**：面板「效果」行按钮 `lensToggle`（`data-testid="lens-toggle"`，默认「镜头雨滴：关」）→ `window.__weather.setLens(on)`：记录目标预设 → `weather.destroy()` → 用同一份 `weatherOptions`（含 `lens: lensOn`）重建 `WeatherSystem` → `hookBoltAudio()` → `updateFxUi()` / `updateHud()`；`window.__weather.lensDroplets()` 返回当前实例。`weatherOptions` 追加 `lightningBolt: true, lens: lensOn, godRays: true`。返回值语义同 `setVFog`（见「froxel 体积雾 `VolumetricFog`」小节末）：同值调用直接返回当前偏好 `lensOn`（即使当前档已不挂载它），只有关 → 开且当前档 `lensDroplets` 不允许时才返回 `false`。
- **主会话实测（波 F-C 终态；自测，非检查方结论）**：rain 预设，每个状态取 11 帧逐像素**时间中位数**，lens 开 vs 关：变化（|Δ| > 8 灰阶）far **3.83%** / mid **3.93%** / ground **5.16%** / 仰 24° **6.46%** / 俯 20° **5.94%**；变亮 > +8 的像素数是变暗 > −8 的 **2.4–8.1 倍**（对称假暗消失，整体偏亮 = 集光）；整幅均值差 **+0.35 / +0.38 / +0.76 / +0.96 / +1.08**；dark > 20 仅 **0.25–0.98%**（一轮、三轮旧做法 far 1.5% / up24 1.9%）；零 GPU / page / console 错。五机位强度实测见上「强度标定」。观感（密度 / 大小 / 折射强度）为波 F-C 四轮观感路线的终态，独立检查结论以检查方裁决为准。
- **波 G3 撤回与量法证据（主会话自测，非检查方结论）**：`LENS_DROPLET_DARK_CLAMP` 试过 0.30 → 0.20 后**撤回**、维持 **0.30**（`LensDroplets.ts` / `LensDropletsShader.ts` 与波 F-C 终态逐字节相同）。隐藏降水（`_applyPrecip = () => {}` + `_rain.show = false`、5 帧逐像素中位数；`nr-c30-*` 中位数帧经 `g-nr-check.cjs` 按同口径重算）的水珠真压暗：dark > 35 像素占比 far **0%** / mid **0.007%** / ground **0%** / 仰 24° **0%** / 俯 20° **0%**；dark > 20 全档 ≤ 0.014%；dark > 8：far 0% / mid 0.02% / ground 0% / 仰 24° 0.27% / 俯 20° 0.01%（变暗侧全是 8–20 灰阶小差值；同帧「变亮 > +8」占 far 1.40% / mid 1.61% / ground 3.46% / 仰 24° 4.12% / 俯 20° 4.13%；0.20 试验帧 `nr-c20-*` 同法重算：dark > 35 最高 0.008%（mid）、dark > 20 最高 0.016%、dark > 8 最高 0.02%，结论相同）→ 水珠是纯加色差值，几乎不让任何像素变暗。**量法坑**：不隐藏降水、只取带雨时间中位数帧时，mid 会出现 ~0.8–0.9% 的 dark > 35 残差（终态构建 `lens-look3.json` mid 0.785%、波 F-C 首测 `f-lens4.log` mid 0.853%、把钳位试到 0.20 的带雨复跑 `f-lensg.log` mid 0.832% —— 钳位改成 0.20 也压不掉它；R2 纯加色版本同法也测到 0.878%，波 F-R1 所报 0.93% 同源）——那是雨丝运动的残差、不是水珠压暗；判「发黑」必须隐藏降水或改用无降水帧对比。终态复跑（`lens-look3.cjs` / `g-lens.log`，11 帧中位数）：变化（|Δ| > 8 灰阶）far **3.52%** / mid **3.68%** / ground **5.08%** / 仰 24° **5.99%** / 俯 20° **5.53%**，变亮 > +8 对变暗 > −8 为 **2.7 / 2.7 / 7.1 / 5.7 / 13.6 倍**，dark > 20 为 0.72% / 0.92% / 0.46% / 0.52% / 0.13%，整幅均值差 +0.34 / +0.37 / +0.76 / +0.93 / +1.15，零错；与波 F-C 首测同量级（同构建两次测有零点几个百分点的运行间波动）。若放到 0.20（带雨复跑 `f-lensg.log`），远眺水珠存在感读数为 3.60%（0.30 两次为 3.83% / 3.52%，3.60% 落在两次之间；阈值 3.5% 余量过薄，且这 0.23 个百分点的降幅落在 0.30 自身两次读数之差 0.31 之内）→ 撤回。详见下「波 G · 打磨」。
- **导出（未变）**：`LensDroplets`、`lensDropletIntensity`、`lensCameraElevationDot`、`lensSmoothstep` 与类型 `LensDropletsOptions / LensDropletInput / LensDropletsVec3 / LensDropletsCameraLike` 已进 barrel；`LENS_DROPLET_*` / `LENS_DROPLETS_*` 常量、`lensHash21 / lensDropletCell / lensDomeNormal` 与 `LensDropletCell` 只在模块内导出（未进 barrel；波 F-C 新增的观感常量同样是模块导出）。

### GodRays 太阳方向覆盖（D2a；`src/postprocessing/PostProcessManager.ts` + `WeatherSystem` 接管策略；R2 终态 + 波 F-B 高光软限幅）

**大白话**：以前「太阳在屏幕哪儿」只按墙上时钟算（真实当前时刻），页面摆的艺术太阳跟它对不上 → 体积光 / 镜头光斑可能出现在没有太阳的方向。现在后处理可以接受一个「太阳方向覆盖」：天气系统每帧把天空 / 雾散射用的同一个艺术太阳方向喂进去，GodRays 的径向光束和 LensFlare 的屏幕位置就都跟画面里的太阳同源了。不喂（或喂 null / 坏数据）时逐位回到旧墙钟路径，零行为变化。R2 又按天气给 GodRays 加了三张预设倍率表（**强度、亮度阈值、每步权重**）：阴雨 / 雾天的太阳被云挡暗，光柱缺「源像素」也缺能量 —— 阴雨 / 雾把阈值压低让天空亮区 / 日盘成为光源，同时提高强度与每步权重；晴天与雷暴保持关闭（×0）。**波 F-B 再加一道高光软限幅**：雾 / 雨朝太阳时调低阈值又加大强度，光柱把天空顶部冲成一片糊白（≥250 灰阶）—— 现在对光柱叠加项整体做软上限（越亮压得越多、暗部几乎不动），色相与层次保留、顶部纹理回来；并顺势把雾散射增益回拉（见「体积感雾（W5）」波 F-B 条）。

**专业说明（终态；常数以源码字面值为准；不 import postprocessing 层 —— 按结构子集调用）**：
- **`PostProcessManager` 新增/改动（R1 起不变）**：
  - `setSunDirection(dir: readonly [number, number, number] | null): void`：入参是**地球→太阳**方向（ECEF 单位方向，与 `AtmosphereSky.sunDirection` / `UnderwaterFog.setSunDirection` 同系同号；`DirectionalLight.direction` 是光传播方向须先取反）。合法 → 入口 `Math.hypot` 归一化并只存副本 `[x/len, y/len, z/len]`；`null` → 清空覆盖；**非法输入**（非数组 / 长度 ≠ 3 / 含非有限值 / `len < SUN_DIR_MIN_LENGTH = 1e-6`）→ **清空覆盖**回退墙钟、**不抛错、不保留旧值**。只决定「太阳在屏幕哪里」，**不写** `godRays / bloom / lensFlare / toneMapping / fxaa` 任何配置字段。
  - `get sunDirectionOverride(): readonly [number, number, number] | null`：返回覆盖副本（null = 未设置 → 墙钟默认）。
  - `static projectSunDirection(camera, sunDirection, margin = SUN_NDC_MARGIN (1.3)): { uv, ndc } | null`：按给定方向投影的纯函数，与 `projectSun` 同一套列主序 `viewProj` 算术（`_projectSunPoint`）；方向非法 → null；`w ≤ 0`（相机背后）或 `|ndc| > margin + SUN_NDC_EPSILON (1e-9)` → null（闭边界含舍入容差：`|ndc| = margin` 算可见）。返回 `uv = (nx·0.5 + 0.5, 0.5 − ny·0.5)`（纹理 y 向下）。
  - `static projectSun(camera, margin = SUN_NDC_MARGIN)`：**行为不变**（墙钟 `SunPosition.computeSunDirection(JulianDate.now())` 取反、不重新归一化，保留逐位结果）。`_projectSunForFrame(camera, margin)`：有覆盖走覆盖，否则走墙钟；`execute` 每帧只投影一次（`GODRAYS_SUN_NDC_MARGIN = 2.0`），**GodRays 与 LensFlare 共用这一次投影**（无跨帧缓存 → 覆盖当帧生效）。
  - 两处消费语义（既有，未改）：GodRays `enabled && sun` 时按 `fade = |ndc|max ≤ 1 ? 1 : max(0, 1 − (|ndc|max − 1)/(2.0 − 1))` 做屏外余晖衰减（`|ndc|max` 1 → 2.0 线性到 0）、`intensity × fade` 传入径向 march；LensFlare 沿用 `SUN_NDC_MARGIN = 1.3` 边界语义（`enabled && sun !== null && |ndc|max ≤ 1.3`）→ 覆盖后两类后处理与画面里的艺术太阳同源。`destroy()` 复位覆盖（`_sunDirOverride = null`）。
  - 常量：`SUN_NDC_MARGIN = 1.3`（既有，LensFlare 边界）、`GODRAYS_SUN_NDC_MARGIN = 2.0`、`SUN_DIR_MIN_LENGTH = 1e-6`、`SUN_NDC_EPSILON = 1e-9`（均为模块私有常量）；`godRays.enabled` 缺省仍 `false`（波 F-B 只给 `GodRaysParams` 增加可选 `softLimit`，缺省 0）。
- **高光软限幅 `softLimit`（波 F-B；引擎侧 `PostProcessConfig.ts` + `CompositeShader.ts` / `CompositePass.ts` / `PostProcessManager.ts`）**：
  - `GodRaysParams.softLimit?: number`（**可选**；缺省 / `undefined` = 0 = 关闭软限幅 = 旧直加逐位零回归，旧 `GodRaysParams` / `PostProcessConfig` 字面量不带该字段仍类型兼容）。语义：`g` = 光柱叠加项 `godRays.rgb × godRayIntensity`（已含 tint 与屏外余晖 fade），`luma(g) = dot(g, (0.2126, 0.7152, 0.0722))`（Rec.709 亮度权重），**`g' = g / (1 + k·max(luma(g), 0))`**（`k = softLimit`）—— 色相与相对层次保留；亮部（白 / 中性灰）单通道渐近上界 ≈ `1/k`，饱和单色上界 `1/(w_c·k)`（`w_c` = 该通道的 Rec.709 权重）。只压光柱叠加项本身，不改 `scene + bloom + flare`。
  - 净化（`sanitizePostProcessConfig`）：`softLimit` 非数值 / NaN / 非有限 → 0；负值夹 0、> 8 夹 8 → 合法域 `[0, 8]`。校验（`validatePostProcessConfig`）：`softLimit === undefined` 视为合法（缺省关闭）；写了且非有限或越界（< 0 或 > 8）才报 `godRays.softLimit 越界: …（合法域 [0, 8]）`。缺省配置对象 `godRays` 为 `{ enabled: false, intensity: 0.6, decay: 0.96, density: 0.92, weight: 0.45, threshold: 1.0, tint: [1.0, 0.93, 0.85], softLimit: 0 }`。
  - 着色器（`COMPOSITE_SHADER`，`CompositeParams` 原 pad 槽 `godRaySoftLimit: f32 // @52`，`COMPOSITE_PARAMS_OFFSETS.godRaySoftLimit = 52`，UBO 仍 `COMPOSITE_PARAMS_UBO_SIZE = 64` B）：`godAdd = godRays × params.godRayIntensity`；`gl = dot(godAdd, vec3(0.2126, 0.7152, 0.0722))`；`godAddLim = select(godAdd, godAdd / (1.0 + params.godRaySoftLimit * max(gl, 0.0)), params.godRaySoftLimit > 0.0)`；`color = scene + bloom·bloomIntensity + flareMasked + godAddLim`。`k = 0` → `select` 取原 `godAdd` → 与旧直加「`+ godRays × godRayIntensity`」逐位一致。
  - `CompositePass`：`godRaySoftLimit?: number`；打包时 `data[o.godRaySoftLimit >> 2] = (typeof softLimit === 'number' && Number.isFinite(softLimit)) ? softLimit : 0`（未传 / 非有限按 0）。`PostProcessManager.execute`：`let godRaySoftLimit = 0`，仅当 `godRays.enabled && sun !== null` 时取 `gr.softLimit ?? 0`（并与 `intensity × fade` 同步），其余情况保持 0。
- **`WeatherSystem` 接管策略（D2a；R2 终态 + 波 F-B）**：选项 `godRays?: boolean` 缺省 `true`；`options.godRays === false` 或宿主没有 `godRays` 对象（或 `intensity` 非有限数）→ 不接管、完全不碰。接管时构造期**整份快照** `postProcess.godRays`（`enabled / intensity / decay / density / weight / threshold / tint`（tint 另拷）+ 波 F-B 的可选 `softLimit`（缺省兜底 `num(g.softLimit, 0)`），缺省兜底 `decay 0.96 / density 0.92 / weight 0.45 / threshold 1.0 / tint [1,1,1]`；示例 144 基准 `intensity 0.6 / threshold 1.0 / weight 0.45 / softLimit 0`）。每帧 `_applyGodRays(state)`：
  - 太阳方向 `_sunDirTowardSun()`：优先 `sky.sunDirection`（归一化），否则 `−lights[0].direction`（灯的 direction 是光传播方向）；都无 / 非有限 → `null`。每帧 `host.setSunDirection?.(sun)` 写入（旧宿主没有该方法时 `?.` 只跳过覆盖）。
  - `godRays.intensity = 快照基准 intensity × GOD_RAYS_INTENSITY_SCALE[state.preset]`；`godRays.threshold = 快照基准 threshold × GOD_RAYS_THRESHOLD_SCALE[state.preset]`；`godRays.weight = 快照基准 weight × GOD_RAYS_WEIGHT_SCALE[state.preset]`（三张表均按 `state.preset` 查表、过渡中点在 0.5 切换，不做数值插值；基准取构造时快照值，不是写死的 0.6 / 1.0 / 0.45）。
  - `if ('softLimit' in gr) gr.softLimit = GOD_RAYS_SOFT_LIMIT[state.preset]`（**绝对值 k，不是倍率** —— 构造快照基准 `softLimit` 缺省 0，乘基准会恒 0；仅当宿主对象真的有该字段时写，旧宿主 / 旧桩 / 旧版 `PostProcessManager` 跳过、不抛错、逐位不变）。
  - `godRays.enabled = !hidden && scale > 0 && sun !== null && 太阳仰角 sin > GOD_RAYS_MIN_ELEVATION_SIN && 太阳投影在画面内`：仰角 `= dot(相机径向单位向量, sunDir)`（`_sunElevationSin`；相机位置缺失 / 非有限 / 零 → 1 不剔除）；画面内 `= 用相机 viewProj 列主序投影的 |NDC| ≤ GOD_RAYS_SCREEN_MARGIN (1.0)`（`w ≤ 0` / 无矩阵 → false；与 `projectSunDirection` 同算术，模块私有常量 1.0）；`scale = GOD_RAYS_INTENSITY_SCALE[preset]`。
  - **写 `enabled / intensity / threshold / weight`（+ 宿主有该字段时 `softLimit`）**；**不写** `decay / density / tint`。`destroy()`：快照整份写回 `enabled / intensity / decay / density / weight / threshold / tint`（含 threshold、weight；tint 逐通道）+ `if ('softLimit' in gr) gr.softLimit = gb.softLimit ?? 0`，并 `setSunDirection(null)` 清空覆盖。
- **四张预设表（`WeatherSystem.ts` 具名导出，进 barrel；终值）**：
  - `GOD_RAYS_INTENSITY_SCALE: Record<WeatherPresetName, number>` = clear 0 / partlyCloudy 1.0 / overcast 1.5 / drizzle 1.8 / rain 2.25 / heavyRain 2.25 / thunderstorm 0 / snow 1.0 / blizzard 1.0 / fog 3.4（× 构造快照基准 `intensity`；晴无光柱、雷暴全云覆盖关闭；雾最亮（E-polish：fog 4.0 → 3.4，防雾天过曝）；雨 / 暴雨 / 毛毛雨 / 阴中等；雪 / 暴雪 ×1.0 避免雪粒子被拉成人工拖尾。基准 0.6 时 → rain 1.35 / fog 2.04（≈ 2.0）/ snow 0.6）。
  - `GOD_RAYS_THRESHOLD_SCALE: Record<WeatherPresetName, number>` = clear 1 / partlyCloudy 0.75 / overcast 0.55 / drizzle 0.25 / rain 0.2 / heavyRain 0.2 / thunderstorm 1 / snow 0.9 / blizzard 0.9 / fog 0.5（× 快照 `threshold` 基准，缺省 1.0；E-polish：fog 0.45 → 0.5，与 intensity 3.4 配合避免顶部糊白；**< 1 = 更低的源像素门槛**：阴雨 / 雾的暗太阳下场景很少超过基准 1.0 → 光柱没有源像素；压低阈值让天空亮区 / 日盘成为光源。晴 / 雷暴 1 = 不参与）。
  - `GOD_RAYS_WEIGHT_SCALE: Record<WeatherPresetName, number>` = clear 1 / partlyCloudy 1.5 / overcast 2.0 / drizzle 2.4 / rain 3.0 / heavyRain 3.0 / thunderstorm 1 / snow 1.0 / blizzard 1.0 / fog 2.9（× 快照 `weight` 基准，缺省 0.45；光柱能量 ≈ intensity × weight 的乘积级：提高 weight 让每步径向 march 的贡献更实；基准 0.45 时 → rain 1.35 / fog 1.305 / snow 0.45。晴 / 雷暴 1 = 不参与）。
  - `GOD_RAYS_SOFT_LIMIT: Record<WeatherPresetName, number>`（**波 F-B 新增，进 barrel**）= clear 0 / partlyCloudy 0.5 / overcast 0.8 / drizzle 0.8 / rain 1.0 / heavyRain 1.0 / thunderstorm 0 / snow 0.6 / blizzard 0.8 / fog 1.2（软限幅**绝对值** k，直接写入 `postProcess.godRays.softLimit`，不做倍率、不插值；晴 / 雷暴 0 = 不参与。k = 1.0 时中性灰单通道上界 ≈ 1/1.0 = 1.0、k = 1.2 ≈ 0.83、k = 0.6 ≈ 1.67 —— 雾最亮也压得最狠，雨 / 暴雨次之，雪最轻）。
  - `GOD_RAYS_MIN_ELEVATION_SIN = 0.03`（≈ 1.72°；太阳贴近 / 低于地平线时关）。五张表 + 本常量均自 `src/index.ts` 再导出（桶导出沿革：R2 时 1942 = R1 1940 + `GOD_RAYS_THRESHOLD_SCALE` + `GOD_RAYS_WEIGHT_SCALE`；波 E W8 +5 → 1947；波 F 共 +14 → **1961**：`GOD_RAYS_SOFT_LIMIT` 1 + F-E1 的 `VOLUMETRIC_FOG_*` 4、`VolumetricFog / froxDistM / froxDsM / volumetricFogPhase` 4 与 5 个类型；`scripts/api-surface` 1947 → 1961）。R1 的旧强度表（clear 0 / partlyCloudy 0.25 / overcast 0.15 / drizzle 0.3 / rain 0.4 / heavyRain 0.35 / thunderstorm 0 / snow 0.35 / blizzard 0.15 / fog 0.6）作废。
- **示例 144 页面**：`weatherOptions` 含 `godRays: true`；`window.__weather.strike()` 等钩子不变；far 默认机位远处太阳不在画面内时 `godRays.enabled` 为 false，即使四张表仍按预设写入。
- **主会话实测（自测，非检查方结论）**：
  - **波 F-B 终态**（1280×720，朝太阳机位 `{ agl: 60, heading: 225, pitch: −20 }`，开 / 关 GodRays）：rain 全幅 lumMAD **3.50**（天空带 4.03 / 地面 2.99）、全幅均值 52.90 → 54.98；fog 全幅 lumMAD **1.70**（天空带 3.01 / 地面 0.06）、均值 105.23 → 106.87；snow 全幅 lumMAD **3.46**（天空带 4.96 / 地面 1.56）、均值 108.06 → 108.70。三者 **≥250 灰阶像素均为 0%**（修前 fog 顶部 2.9%、rain 0.91%）。调参扫描（`we-main/tune-soft.log`，相对 k = 0）：fog k = 0 天空带 ≥250 像素 0.675% → k ≥ 0.5 为 0%，k = 1.2 时全幅 lumMAD 0.94 / skyMAD 1.62（辉光仍清晰）；rain k = 0 全幅 ≥250 占 0.91%（太阳耀斑）→ k = 1.0 为 0%，相对 k = 0 的 MAD 3.32 / skyMAD 4.78（相对真 off 仍清晰）；snow 本就 0%。
  - 沿革（历史数值）：波 D R2（fog 行是 4.0 / 0.45 时）SUN 机位开 / 关：rain 全幅 lumMAD 4.256（R1 1.036）、均值 53.44 → 56.38；fog 8.39、均值 108.77 → 117.10（int 2.4 / thr 0.45 / weight 1.305）；snow 3.48、均值 108.02 → 108.93；thunderstorm disabled。波 E-polish：`GOD_RAYS_INTENSITY_SCALE.fog` 4.0 → **3.4**、`GOD_RAYS_THRESHOLD_SCALE.fog` 0.45 → **0.5**（`GOD_RAYS_WEIGHT_SCALE.fog` 2.9 不动；基准 0.6 / 1.0 / 0.45 下 int 2.04 ≈ 2.0、thr 0.5、weight 1.305）→ 波 E 终验（`we-main/atmo.log`）：fog 全幅 lumMAD 5.19、均值 108.77 → 113.90、天空带（y0–400）≥250 像素 5.29%（R2 12.56%）；rain 全幅 lumMAD 4.04、均值 53.13 → 55.96；snow 3.03。—— 这些数说明只调强度 / 阈值 / 权重压不住顶部溢出（fog 仍 5.29%），波 F-B 才改用软限幅。
- **边界**：GodRays 仍是既有屏幕空间径向 march（2D），只是太阳位置与天空同源、按三张倍率表调强度 / 阈值 / 权重、再对叠加项做软限幅；体积光照的 froxel 部分见下「froxel 体积雾 `VolumetricFog`（波 F-E1）」（独立可选 pass，纯加色叠加；同样不采样阴影贴图）。

### 波 D R2 隔离 / 验证配方与主会话实测（云内方位照亮 D7；主会话自测，非检查方结论）

**为什么需要隔离**：云内方位照亮与整屏闪白、整层云闪、闪电几何折线、自然雷击随机、TAA 时域残影混在同一条帧上 —— 直接截屏无法归因。R2 用「确定性种子 + 关几何 + 屏蔽整层闪 + 固定时刻 + TAA 收敛」五步把方位项单独留出来。

**隔离配方（`wd-r2-main/iso-view.cjs 8 p8b`；页面 144，雷暴预设）**：
1. far 机位朝上 `__weather.setCamera({ agl: 2500, heading: 8, pitch: 8, near: 30 })`，等雷暴预设 ≥ 9 s 过渡稳定。**不要**把 `lightningPerMin` 设 0 —— 它会经 `weatherFogHeightLayerM` 改变雾高把整景洗灰。自然自动雷击用 `s._lightning._rng = () => 1` 抑制（自然触发判定 `chance < 1` 恒不中；手动 `strike` 不受影响）；`s._lightning.params.intensity = 0` 只压整屏叠层，包络照常推进。
2. `s.setLightningBoltVisible(false)` 去掉折线（R2 API：只关几何本体；整屏闪白 / 整层云闪 / 方位照亮照常）。
3. 临时 `const vc = s._volumeCloud; vc.setLightningFlash = () => {};`（屏蔽整层脉冲，保留 `setLightningBolt`；测完恢复原方法）。
4. 确定性保持峰值：`const b = s.lightningBolt; b.autoStep = false; b.strike({ seed: 1234, strength: 1 }); b.step(0.071);` → `flashLevel` 恒 1.0（`step(0)` 可钉任意时刻；显式 `seed` 走 `seed ^ BOLT_PLACEMENT_SEED_SALT` 独立子流，落点可复现）；或走自然路径 `s.lightning.strike(1)`（legacy 包络 + `onStrike → bolt.strike`），在 `params.intensity = 0` + stub 下只剩云方位项。
5. 等约 2 s 让 TAA 收敛后截一帧，与同机位、同流程、同 seed 的基线帧（无方向光）做差分。

**实测（主会话自测，非检查方结论）**：seed 1234；`vc._params[96..99] = [539.478, 5247.672, 295.482, 1]`（落点锚点局部 ENU 米 x / y / z + 强度 1）；基线帧 `p8b-base.png`、方向帧 `p8b-dir.png`。
- 全幅 **lumMAD 39.49**，>8 灰阶占 **69.1%**。
- 云盖区 16 列 × 80 px 的亮度增量（基线 → 方向帧，列 0 → 15；每行 = 80 px 高）：
  - row0（y0–80）：26.6, 44.9, 51.8, 56.9, 62, 64.4, 66.7, 70, 69.7, 69.8, 68.1, 61.1, 51.3, 41.7, 36, 22.3
  - row1（y80–160）：41.5, 49.9, 60, 68.6, 76.3, 81.8, 86.2, 96, 111.8, 113.1, 107.5, 91.6, 71.6, 50.9, 39.1, 29.9
  - row2（y160–240）：39.3, 51.1, 62.8, 74.4, 87.5, 99.6, 113.1, 130.9, 140.8, 142, 139.1, 132.9, 102.7, 59.4, 38.3, 31.2
  - row3（y240–320）：41.4, 52, 67.1, 81.9, 89.8, 97.9, 104.5, 117.4, 127.9, 125.5, 112.6, 94.7, 70.5, 43.4, 48.9, 55.3
- 地面带 rows 4–8 仅 +2 ~ +35（底光 / 环境）。
- 读法：落点列（origin 投影 px596；地面投影 py1036 在画外，云塔在画内）**正上方云块** 基线 49–58 → 188–193（**+131 ~ +142**）；两侧远列仅 +31 ~ +51（如 delta 31.2 / 38.3 / 39.3 或 22.3 / 26.6）；峰值 / 边缘 ≈ **3–4×**，空间性肉眼可见。
- 被修掉的初次反例：旧三维距离 / 半径 2600 / 底光 0.30 时近列 119.2 vs 远侧 116.1 只差 +3 灰阶；再降到 BASE 0.10 仍偏铺满（radius 2600 全屏 +70 ~ +144）；最终 `VC_BOLT_RADIUS_M 1600` + 水平距离 `dH` 才局部化（1600 / 0.10 / 2.40；波 F-D 起 GAIN 降为 1.55，见上）。
- 整层旧行为对照：`vc.setLightningFlash(1)`（整层、`bolt.w = 0`）在同一 far 画面顶两行 +40 ~ +86 灰阶（证明整层照旧有效；R2 修改后由 spec `Object.is` / UBO 逐位守卫 + 检查方复测）。

**回归测试现状（主会话）**：`lightningBolt.spec.ts`（原 27 条，增 seed / show 隐藏衰减 / `nowSec` 等）、`volumetricClouds.spec.ts`（钉新常量 / 公式 / `boltDrive` 不变量）、`weatherSystem.spec.ts`（+ `setLightningBoltVisible` 组、`dirFlash = max` 组、新三表 / weight / destroy 恢复 / threshold、clear 归 null 等）、`weatherSystemPage.spec.ts`（+ 按钮关态 / 页面走 setter 断言）四文件共 **172 条全过**（tsc 0）。

### 波 F 云内放电通道隔离 / 验证配方与主会话实测（波 F-D 引入、波 G1 锐化终态；主会话自测，非检查方结论）

**为什么沿用隔离配方**：放电通道同样和整屏闪白、整层云闪、闪电几何折线、自然雷击随机混在同一条帧上 —— 沿用波 D R2 的隔离思路（确定性种子 + 关几何 + 屏蔽整层闪 + 固定时刻 + 稳定后截图），只把云内方位 / 放电项留出来。

**隔离配方（页面 144，`thunderstorm` 预设稳定 9 s，机位 `{ agl: 2500, heading: 8, pitch: 8 }`）**：
1. `_lightning._rng = () => 1`（抑制自然雷击）、`_lightning.params.intensity = 0`（只压整屏叠层，包络照常推进）。**不要**把 `lightningPerMin` 设 0 —— 它会经 `weatherFogHeightLayerM` 改变雾高把整景洗灰。
2. `setLightningBoltVisible(false)` 去掉折线；`vc.setLightningFlash = () => {}` 屏蔽整层脉冲（保留 `setLightningBolt`；测完恢复原方法）。
3. 确定性保持峰值：`const b = s.lightningBolt; b.autoStep = false; b.strike({ seed: 42 }); b.step(0.071);` → `flashLevel` 恒 1.0、落点可复现（显式 `seed` 走 `seed ^ BOLT_PLACEMENT_SEED_SALT` 独立子流）。
4. 与同机位、同流程、同 seed、`directional = 0`（`setLightningBolt(null, 0)`）的基线帧做差分；另做转头扫云区的相邻帧帧间差对比（基线 vs 放电）。

**实测（主会话，自测非检查方结论）**：
- **8° 机位（`disg8-verify.json` / `disg8`；主会话自测，非检查方结论）**：云区（矩形 x 240–1040、y 230–540，800×310）均值基线 **71.89** → 放电帧 **123.27**；全幅 lumMAD **41.86**（云区 51.41、云区 |Δ| > 8 占 87.4%）；1× 原图即见自云底亮点向上分出的多条**细亮蓝白锯齿分叉通道**、4× 放大为细亮蓝白折线；峰值显示亮度 **239.1**（脚点 (625, 215)）、≥250 灰阶像素 **0%**（亮而不纯白）。
- **分叉截面度量（`dis-metric.cjs`，同一隔离帧、seed 42）**：取云底亮点上方 15–230 px 的扫描线，脊 = 亮度 − 局部中位背景 > 18 且宽 3–70 px → **8°**：28 条扫描线 **26 条（93%）** 有 ≥1 条脊、**14 条（50%）** 有 ≥2 条脊、共 **47** 条脊、最宽 **31 px**（同帧基线仅 11 条 / 双脊 1 条）；**24°**：脚点 (652, 237) 亮度 **223.8**、31 条扫描线 **31 条（100%）** 有 ≥1 条脊、**29 条（94%）** 有 ≥2 条脊、共 **97** 条脊、最宽 **34 px**（基线 8 条 / 双脊 1 条）。
- **24° 机位（`disg24-verify.json` / `disg24`，同配方仅 `pitch: 24`）**：云区均值基线 **80.72** → 放电帧 **154.09（+73.37）**；全幅 lumMAD **62.33**（云区 |Δ| > 8 占 99.9%）；1× 原图整片云内呈一棵细亮分叉的「放电树」；≥250 灰阶像素 **0%**（`hotPct 0`）。
- **转头扫云区的帧间差**：8° 基线 **2.838** → 放电 **1.462**；24° 基线 **2.880** → 放电 **1.501**（实现注记：解析求交的 `chanA / haloA / tHit` 是每像素常量，帧间稳定、无欠采样闪烁）；fps **164.2**（8°）/ **165**（24°）、两机位零 GPU / page / console 错。
- **口径（如实）**：通道仍是**解析折线近似**（不是物理火花 / 流注模拟）：6 条分叉各由 18 段折线近似，形状只由落点哈希决定（同落点同形）、不随时间演化，只在 `boltDrive` 包络上亮灭；细丝经低分辨率时域累积后在 1× 下仍非 1 px 发丝（源码注释口径：8° / 24° 投影 FWHM ≈ 10–16 px），近景不如真实闪电细锐。波 G1 已把「宽软光带」的读感消掉（8° 有脊行 15/29 → 26/28 = 93%、双脊行 2/29 → 14/28 = 50%），但它是**观感锐化**而非物理模拟。波 F-R3 旧版数据（云区均值 71.8 → 123.5、29 条扫描线 15 条有脊、峰值 234.9、帧间差 2.62 → 1.45）仅作沿革对照。

### froxel 体积雾 `VolumetricFog`（波 F-E1；`src/effect/VolumetricFog.ts` + `src/shaders/VolumetricFogShader.ts`）

**大白话**：前面「体积感雾（W5）」的雾是一张屏幕空间的后处理幕布 —— 能算太阳照进雾里的散射，但它不知道「哪一段雾离相机多远」的一层层结构。froxel 体积雾把相机视野切成 **160 × 90 × 32** 个「雾格子」（froxel = frustum + voxel，离相机越远格子越长），用 compute 逐格算「这一小段雾里被太阳照亮了多少」（太阳单散射 + 太阳光穿过大气的透过率 + 随高度变稀的密度 + 可选的流动噪声），写进一张 3D 纹理；再由一个全屏合成 pass 沿每条视线把这些格子一段段串起来，叠到已经画好的 HDR 画面上。肉眼看到的是：**朝太阳方向的一层柔和辉光、近地更浓的高度雾幕、被风吹着流动的薄纱**。它是**独立可选**的一层 —— 默认谁也不挂（老页面零命令、零像素变化），要显式打开（且只在高质量档）；纯加色叠在现有雾上、**不替换** `FogEffect`；注入端**不采样阴影贴图**，所以没有树 / 建筑挡住光投出的真正光柱。

**专业说明（终态；常数以源码字面值为准）**：
- **定位 / 挂载**：独立可选 `IPass`（`label = 'VolumetricFog'`、`show = true`）；**不声明 `taaLayer`** → EffectManager 归 `'post'` 层（TAA resolve 之后、色调映射之前，线性 HDR 目标）。构造 `new VolumetricFog(context)` 只存 `context`、不碰 device，GPU 资源全部惰性到首帧 `execute` 的 `prepare()`。缺省不被任何页面挂载 → 零命令（不 new 不 add 不调用）。与 `FogEffect` 的关系：`extinction = 'off'`（缺省）是**纯加色**体积光层，与屏幕空间高度雾叠加；`'on'` 为预乘 alpha 消光合成（与 `FogEffect` 同开会双重雾，挂载时注意）；天气接线只用 `'off'`。
- **模块常量（`VolumetricFogShader.ts`，模块导出、未进 barrel）**：网格 `FROXEL_FOG_W = 160`、`FROXEL_FOG_H = 90`、`FROXEL_FOG_D = 32`、`FROXEL_FOG_WORKGROUP = 4`；切片 `FROXEL_FOG_NEAR_M = 2`、`FROXEL_FOG_FAR_M = 16000`、`FROXEL_FOG_FAR_RATIO = FAR_M / NEAR_M`（= 8000）、`FROXEL_FOG_LN_RATIO = ln(FAR_RATIO)`（≈ 8.9872）、`FROXEL_FOG_SLICE_R = FAR_RATIO^(1/32)`（≈ 1.3243）、`FROXEL_FOG_SLICE_DS_K = (r − 1)/√r`（≈ 0.2818，全 32 段长度之和精确 = FAR − NEAR）；相函数 `FROXEL_FOG_PHASE_G1 = 0.6`、`FROXEL_FOG_PHASE_G2 = -0.3`、`FROXEL_FOG_PHASE_MIX = 0.25`、`FROXEL_FOG_PHASE_NORM = 4π`（与 W5 `FOG_SCATTER_*` / 体积云 `vcDualPhase` 同值）；噪声 `FROXEL_FOG_NOISE_SCALE0_M = 120`、`FROXEL_FOG_NOISE_SCALE1_M = 40`、`FROXEL_FOG_NOISE_WEIGHTS = [1, 0.5]`、`FROXEL_FOG_NOISE_OFFSETS = [[0, 0, 0], [17.3, 5.1, 9.7]]`、`FROXEL_FOG_NOISE_MAX_AMP = 0.25`；缺省 `FROXEL_FOG_HEIGHT_SCALE_DEFAULT_M = 100`、`FROXEL_FOG_TEX_FORMAT = 'rgba16float'`、`FROXEL_FOG_UNIFORM_FLOATS = 40`、`FROXEL_FOG_UNIFORM_BYTES = 160`、`FROXEL_FOG_PARAMS_OFFSETS = { camPos: 0, camRight: 4, camUp: 8, camFwd: 12, sunDir: 16, sunColor: 20, fog: 24, flow: 28, ambient: 32, range: 36 }`（float 下标，×4 = 字节 @0 / 16 / 32 / 48 / 64 / 80 / 96 / 112 / 128 / 144）、`FROXEL_FOG_MIN_MARCH_STEPS = 8`、`FROXEL_FOG_MAX_MARCH_STEPS = 32`、`FROXEL_FOG_DEFAULT_MARCH_STEPS = 20`、`FROXEL_FOG_SUN_GAIN_DEFAULT = 1`、`FROXEL_FOG_MAX_DIST_DEFAULT_M = 16000`。着色器导出：`FROXEL_FOG_INJECT_SHADER`（compute 入口 `froxel_inject`）与 `froxelCompositeShader(extinction: boolean)`（全屏 fragment 入口 `fs_composite`；两种消光模式共用同一正文，只注入 `const FROXEL_EXTINCTION : bool = true/false` → 死代码消除 + 管线混合态对应）。WGSL 侧同名/同源常量：`FROXEL_PI = 3.141592653589793`、`FROXEL_PHASE_NORM`、`FROXEL_NEAR_M / FAR_M / FAR_RATIO / LN_RATIO / DS_K`、`FROXEL_EARTH_R = 6378137.0`、`FROXEL_NOISE_SCALE0..1 / WEIGHT0..1 / FADE_LO 0.0625 / FADE_HI 0.25`。
- **UBO（160 B = 10 × vec4，全 vec4 成员）**：`camPosW @0`（xyz = 相机归一化 ECEF 位置，w 保留 0）、`camRightT @16`（xyz = 右向，w = tanHalfFovX）、`camUpT @32`（xyz = 上向，w = tanHalfFovY）、`camFwdS @48`（xyz = 前向，w = 雾消光 σ）、`sunDirG @64`（xyz = 指向太阳的单位向量 ECEF，w = HG g1）、`sunColG @80`（rgb = 太阳色（线性辐射），w = HG g2）、`fogCfg @96`（x = baseAltM 参考海拔米、y = heightScaleM、z = noiseAmp、w = 双叶混合权重）、`flowCfg @112`（x = 风位移东米、y = 北米、z = 时间秒、w 保留 0）、`ambientG @128`（rgb = 环境内散射色（线性）、w = 太阳增益 k）、`rangeCfg @144`（x = 合成步数、y = 抖动 0/1、z = 最大行进距离米、w 保留 0）。
- **资源与绑定**：3D 纹理 `160 × 90 × 32`、**`dimension: '3d'`（必须显式写：漏了会 GPU 校验报错约 400 条且整屏黑 —— 真机踩过的坑）**、格式 `rgba16float`、usage `TEXTURE_BINDING | STORAGE_BINDING`，view 同样 `dimension: '3d'`。**compute（注入）BGL**：binding 0 uniform（COMPUTE）+ binding 1 `texture_storage_3d<rgba16float, write>`（`access: 'write-only'`、`viewDimension: '3d'`）；入口 `@compute @workgroup_size(4, 4, 4)`，dispatch `ceil(160/4) × ceil(90/4) × ceil(32/4) = 40 × 23 × 8` 个工作组，越界 `gid` 直接 return。**composite（合成）BGL**：binding 0 uniform、1 `texture_3d<f32>`（filtering，线性采样器）、2 filtering sampler、3 `texture_2d<f32>` unfilterable-float（G-Buffer worldPos，与 `FogEffect.setScenePosView` 同契约；取不到时绑 1×1 `rgba32float` 回退纹理 → w = 0 按天空处理）、4 non-filtering sampler。同一张 3D view 先 storage 写、后采样读，跨 pass 由 WebGPU 自动同步（同云影 compute → 采样先例）。scenePos 视图身份变化 → 只丢 composite 资源（下一帧 `prepare` 重建，丢 1 帧语义）；`setExtinction` / `setTargetFormat` 变化同样只重建 composite 资源（inject 复用）；`prepare()` 幂等，失败置 `_failed` 并 `console.error`，之后禁用、不抛错。
- **注入（`froxel_inject`；每个 froxel 一格，算出「每米内散射 + 段透射率」）**：
  - 切片与视线：`uv = ((gid.x + 0.5)/160, (gid.y + 0.5)/90)` → `ndc = (uv.x·2 − 1, 1 − uv.y·2)` → `dir = normalize(camFwd + camRight·ndc.x·tanHalfFovX + camUp·ndc.y·tanHalfFovY)`；`zN = (gid.z + 0.5)/32`（切片中心 s ∈ [0, 1]）→ 中心距离 **`tC = NEAR·(FAR/NEAR)^zN`**、段长 **`ds = tC·K`**（`K = (r − 1)/√r`）；世界点 `pW = camPos + dir·(tC / 6378137)`。
  - 密度：`hAlt = fogAltM(pW)`（几何椭球高，与 W5 `fogAltM` 同式）；**`ρ = exp(−max(hAlt − baseAltM, 0)/max(heightScaleM, 1))`**；`noiseAmp > 0` 时再乘噪声倍率 `m = 1 + amp·2·dev`（世界 ECEF 米坐标的 2 倍频 3D 值噪声）：`pM = pW·6378137 − eastW·flow.x − northW·flow.y`（世界锚定 + 风平流位移），`v_i = froxelValueNoise(pM/scale_i + offset_i) − 0.5`（`scale0 = 120 m`、`scale1 = 40 m`、权重 1 / 0.5），逐倍频按 froxel 足迹淡出 `fade_i = 1 − smoothstep(scale_i·0.0625, scale_i·0.25, footM)`（`footM = tC·(2·tanHalfFovY / 90)`），`dev = (v0·w0·fade0 + v1·w1·fade1) / (w0 + w1)`；`froxelHashCell` 为 32 位整数格点哈希 + `froxelValueNoise` 8 角点 smoothstep 三线性（与 W5 同法）；`noiseAmp ≤ 0` 不求值（`m = 1` 逐位等价）。`σ_local = σ·ρ`。
  - 光照（太阳单散射 + 环境）：`cosSun = clamp(dot(dir, sunDir), −1, 1)`；`phase = 4π·froxelDualPhase(cosSun, g1, g2, mix)`（4π 归一：各向同性 = 1、**正对太阳前向峰 ≈ 7.604**、侧向谷 ≈ 0.503、后向 ≈ 0.780 —— 「朝太阳方向的柔和辉光」就来自这里）；太阳透过率（**Chapman 近似**）`T_sun = exp(−min(σ·H·ρ / max(dot(sunDir, up), 0.05), 20))`（`up = normalize(camPos)`、`H = max(heightScaleM, 1)`、`sunMu` 下限 0.05、指数上限 20）；**每米内散射 `lPerM = sunColor·(gain·phase·T_sun)·ρ + ambientColor·ρ`**。
  - 写出：`textureStore(volumeOut, gid, vec4(lPerM, exp(−σ_local·ds)))` —— rgb = **每米**内散射（线性辐射率 / 米，已含相函数与太阳透过率），a = 该 froxel 段的透射率。存「每米」而不是「预乘段长」：合成端可按任意段长精确积分（被地形截断的末段也能按比例计），且 f16 的 a 下限 ≈ exp(−9.9) 足以表达稠密段。
- **合成（`fs_composite`；全屏三角，沿视线积分后叠加到 HDR 场景目标）**：读 G-Buffer `worldPos`（`textureSampleLevel(scenePosTex, posSmp, uv, 0.0)`）：`wp.w > 0.5` = 几何体 → `tEnd = min(maxDistM, distance(wp, camPos)·6378137)`；天空 / 无位置纹理（回退纹理 w = 0）→ `tEnd = maxDistM`（缺省 16000 m）；`tEnd ≤ 2 m` → 输出全 0。在 `[2 m, tEnd]` 内**对数均匀**分 `marchSteps` 段（缺省 20，API 钳 8–32；着色器内 `clamp(rangeCfg.x, 1, 32)`）：`f0 = (s + jit)/steps`、`t0 = 2·exp(LN_RATIO·f0)`、`t1 = min(2·exp(LN_RATIO·f1), tEnd)`、`f1 = min((s + 1 + jit)/steps, 1)`、`ds = t1 − t0`。抖动 `jit`：`dither = true`（缺省）→ `froxelIgNoise(uv)` = Interleaved Gradient Noise（`fract(0.06711056·px.x + 0.00583715·px.y + 0.61803398875·time)` 再过 `fract(52.9829189·ph)`，像素坐标 × (160, 90)、时间相位用黄金比）；关 → 固定 0.5。每段在 `tMid = sqrt(t0·t1)` 处线性采样 3D 纹理：`s4 = textureSampleLevel(volumeTex, volumeSmp, vec3(uv, zc), 0.0)`（`zc = clamp(log(tMid/2)/LN_RATIO, 0, 1)`）→ 反解 `σ = −log(clamp(s4.a, 1e-6, 1)) / max(tMid·K, 1e-3)`、`tr = exp(−σ·ds)`；`acc += trans·(s4.rgb·ds)`、`trans *= tr`（前后向能量守恒积分；`t1 ≥ tEnd` 即停）。
- **混合 / 输出 / `execute`**：`extinction = 'off'`（缺省）→ 返回 `vec4(acc, 0)`，color 混合 `one / one`（纯加色），alpha 槽 `one / one-minus-src-alpha` 且 src alpha = 0 → **不改目标 alpha**；`'on'` → 返回 `vec4(acc, clamp(1 − trans, 0, 1))`，color 混合 `one / one-minus-src-alpha`（预乘 alpha 同时消光），alpha 槽同。`execute(encoder, target, time)` 早退链：`destroyed || !show` → 返回；`!(σ > 0)` → **零编码早退**；`'off'` 且太阳未激活（`sunDir === null || gain ≤ 0`）且环境色全 0 → 早退；然后 `prepare()` → `_refreshBindGroup()` → 写 UBO（`time ≤ 0` / 非有限按 0；`flow.x/y = fogFlowOffsetM(windDirDeg, windSpeedMs, tSec)`；`ambient.w = 太阳激活 ? gain : 0`）→ `beginComputePass`（`froxel_inject`，dispatch 40 × 23 × 8）→ `beginRenderPass`（`loadOp: 'load'` / `storeOp: 'store'`，不 clear 场景目标）→ `draw(3)`。`destroy()` 幂等；之后 `execute` 空操作，CPU 读数仍可读。
- **类 API（`VolumetricFog.ts`；类 / 函数 / 类型已进 barrel）**：`label = 'VolumetricFog'`、`show = true`。setter：`setFog({ sigmaPerM, heightScaleM?, baseAltM?, noiseAmp?, ambientColor? })`（未给字段保留；σ 非有限 / ≤ 0 → 0 关闭、上限 64；`heightScaleM` 缺省 100、钳 [1, 100000]；`baseAltM` 钳 [−100000, 1000000]、缺省 0；`noiseAmp` 钳 [0, 0.25]、缺省 0；`ambientColor` 通道负 / 非有限 → 0、上限 64）；`setSun(dir | null, color, gain = 1)`（合法有限非零 `dir` 入口归一化；`null` / 非有限 / 零向量 → 关闭太阳项；`color` 同色通道规则；`gain` 钳 [0, 64]）；`setPhase({ g1, g2, mix })`（g 钳 ±0.999、mix 钳 [0, 1]，缺省 0.6 / −0.3 / 0.25）；`setWind(windDirDeg, windSpeedMs)`（方位归一到 [0, 360)，负 / 非有限风速 → 0）；`setMarchSteps(n)`（四舍五入并钳 [8, 32]，缺省 20）；`setDither(on)`（缺省 true）；`setExtinction('off' | 'on')`（缺省 `'off'`；变化时只丢 composite 资源）；`setScenePosView(getter: () => GPUTextureView | null)`；`setMaxDistM(m)`（钳 [4, 1000000]，缺省 16000）；`setTargetFormat(format)`（同格式幂等，变化时只丢 composite 资源）；`updateCamera(camera)`（位置 / 方向 / 上向 / `frustum.fov|aspectRatio` → 相机基 + tanHalfFovX/Y；缺字段按 0 退化）；`prepare()`、`execute(encoder, target, time)`、`destroy()`。只读 getter：`grid`（`{ width: 160, height: 90, depth: 32 }`）、`extinction`、`marchSteps`、`dither`、`sigmaPerM`、`fogParams`（副本）、`sun`（副本；`dir === null` 时 uniform 增益槽强制 0）、`phase`（副本）、`wind`（副本）、`maxDistM`。纯函数：`froxDistM(s01, nearM = 2, farM = 16000) = near·(far/near)^s`（s 钳 [0, 1]；`froxDsM(tCenterM) = max(t, 0)·K`；`volumetricFogPhase(cosTheta) = 4π·fogDualPhase(cosθ, 0.6, −0.3, 0.25)`。类型 `VolumetricFogCamera / VolumetricFogFogParams / VolumetricFogSun / VolumetricFogPhase / VolumetricFogWind`。
- **天气接线（`WeatherSystem`；`WeatherSystemOptions.volumetricFog?: boolean` 缺省 false）**：仅 `quality: 'high'` 且显式 `volumetricFog: true` 时 `new VolumetricFog(context)` → `setScenePosView(() => scene.gbufferPass ? scene.gbufferPass.textures.worldPosView : null)` → `scene.effects.add(vf)`（`scene.effects` 顺序：… → `FogEffect` → `VolumetricFog` → `LensDroplets`?）；只读 `weather.volumetricFog`（其余情况 / destroy 后为 `null`）。`WEATHER_QUALITY_PRESETS` 新列 **`volumetricFog`**：off / low / medium `false`、high `true`（仍需 `options.volumetricFog === true` 才建）。三张按预设表（`WeatherSystem.ts` 具名导出、进 barrel；过渡中与其它派生量一样**线性插值** —— `FogDerived.vfSigmaGain / vfSunK / vfAmbK`，做法同 `FOG_SCATTER_GAIN`，中点不硬切）：
  - `VOLUMETRIC_FOG_SIGMA_GAIN` = clear 0 / partlyCloudy 3 / overcast 5 / drizzle 7 / rain 8 / heavyRain 9 / thunderstorm 8 / snow 4 / blizzard 1 / fog 1 —— `σ_vf = 雾消光 σ × 本表`（晴 0 → 模块 `execute` 零编码早退）。
  - `VOLUMETRIC_FOG_SUN_GAIN` = clear 0 / partlyCloudy 0.12 / overcast 0.15 / drizzle 0.16 / rain 0.18 / heavyRain 0.20 / thunderstorm 0.22 / snow 0.20 / blizzard 0.20 / fog 0.25 —— 太阳项 `gain = σ_vf × 本表`（dimensionless，模块内钳 [0, 64]）。
  - `VOLUMETRIC_FOG_AMBIENT_GAIN` = clear 0 / partlyCloudy 0.04 / overcast 0.05 / drizzle 0.05 / rain 0.05 / heavyRain 0.055 / thunderstorm 0.06 / snow 0.06 / blizzard 0.08 / fog 0.13 —— `ambientColor = 雾色 tint × σ_vf × 本表`（线性 RGB 每米内散射）。
  - `VOLUMETRIC_FOG_UNIFORM_HEIGHT_M = 1200` —— 无高度分层的预设（雾层 `heightScaleM < 1`：partlyCloudy / overcast / drizzle / rain / heavyRain）用这层等效薄幕；有分层（雾 100 / 雪 / 雷暴 350 / 暴雪 800）直接用雾层标高。
  - 每帧 `_applyVolumetricFog()`（在 `_applyFog()` 之后、`_applyLens()` 之前；`_vfog === null` 直接 return → 每帧零调用）：`show = !hidden`；`setFog({ sigmaPerM: σ_vf, heightScaleM: hv, baseAltM: 端点雾场第一段的 floorAltM（无则回 _fogFloorCache / 0；示例 144 本站 33 m）, noiseAmp: min(0.25, flowAmp), ambientColor: [tint.r·σ_vf·vfAmbK, tint.g·σ_vf·vfAmbK, tint.b·σ_vf·vfAmbK] })`；太阳：方向 = `_sunDirTowardSun()`（与雾散射 / GodRays 同一个指向太阳的单位向量）、颜色 = 首盏灯 `color × intensity`、gain = `σ_vf·vfSunK` → `setSun(…)`，无太阳 / 无灯 → `setSun(null, [0, 0, 0], 0)`；`setWind(s.windDirDeg, s.windSpeedMs)`。`destroy()`：`scene.effects.remove(vf)` + `vf.destroy()` + 置 null（幂等）。缺省（不传 / false / 非 high 档）→ 不 new、不 add、每帧不调 → 零命令零回归。
- **示例 144 页面**：「效果」行新增按钮 `vfogToggle`（`data-testid="vfog-toggle"`，文案「体积雾：关 / 开」，`title` = froxel 体积雾说明；非 high 档 `disabled = true` 且 `title` 换 `WQ_NO_FX_TITLE`）。初值 `vfogOn = URL_PARAMS.get('vfog') === '1'`（缺省关；`?vfog=1` 可开）。`window.__weather.setVFog(on = false)`：同 `setLens` 的重建路径 —— 已是目标值早退；非 high 档请求开直接返回 `false` 不重建；记录目标预设 → `weather.destroy()` → 赋 `vfogOn` → `new WeatherSystem({ ...weatherOptions(presetName) })`（`weatherOptions` 追加 `volumetricFog: vfogOn`）→ `hookBoltAudio() / updateFxUi() / updateHud()` → 返回 `vfogOn`。`window.__weather.volumetricFog()` 读数：未挂载 → `null`；挂载时返回 `{ show, sigmaPerM, heightScaleM, baseAltM, noiseAmp, sunGain, sunDir, ambientColor, wind, marchSteps, extinction }`。**返回值语义（`setVFog` 与 `setLens` 相同，波 G 文档补注；以当前页面 `setVFog` / `setLens` 源码为准）**：同值调用（`next === vfogOn` / `lensOn`）直接返回**当前偏好**（`true` / `false`）、不重建 —— 即使当前档位已切到不挂载它的档：例如 `high` 上开过体积雾（或镜头雨滴）再切到 `medium`，偏好仍记着 `true`，此时再调 `setVFog(true)` / `setLens(true)` 仍返回 `true`（**记住偏好、不挂载**，`__weather.volumetricFog()` / `__weather.lensDroplets()` 读数为 `null`；按钮 `class="on"` 仅在「档位允许且偏好为真」时点亮，非 high 档 `disabled` 仍为真）；**只有**从关 → 开（`next === true` 且当前偏好为 `false`）且当前档能力表不允许（`WEATHER_QUALITY_PRESETS[wqName].volumetricFog` / `.lensDroplets` 为 `false`）时才返回 `false`、不重建；其余情况（开 → 关，或在允许的档位关 → 开）走「记录目标预设 → destroy → 更新偏好 → new WeatherSystem」重建路径并返回新偏好。`setBolt` 不同：当前档无 `lightningBolt` 能力时直接返回 `false`（不写标志）。
- **主会话真机实测（1280×720；自测，非检查方结论）**：缺省新开页 `scene.effects` = `AtmosphereSky, VolumetricClouds, Weather(rain), Weather(snow), LightningEffect, LightningBolt, FogEffect`（**无 `VolumetricFog`**），`lensDroplets()` / `volumetricFog()` 均 `null`。真页面 `__weather.setVFog(true)`：`effects` 追加 `VolumetricFog` 且排在 `FogEffect` 之后；雾预设朝太阳机位（`{ agl: 60, heading: 225, pitch: −20 }`）全幅均值 **107.15 → 118.46（+11.3）**、max 248、≥250 灰阶像素 **0%**；雾 far 均值 134.94 → 141.18（+4.6%）；fps 164.9（开）/ 165.0（关）；晴预设开启后对关闭帧 lumMAD **0.091**（σ = 0 零编码早退）；`medium` 档 `volumetricFog()` 为 `null`；关掉后 `effects` 恢复 7 项。全预设扫描（far 机位均值，前 → 后）：clear 114.88 → 114.84；partlyCloudy 117.10 → 119.86；overcast 92.26 → 96.37；drizzle 94.15 → 99.34；rain 87.66 → 93.27（ground 75.81 → 82.14；朝太阳 55.16 → 57.35）；heavyRain 88.54 → 95.16；thunderstorm 51.43 → 55.11；snow 132.17 → 135.27；blizzard 170.73 → 177.86；fog far 134.89 → 141.09（ground 157.36 → 161.74；朝太阳 107.14 → 118.43、max 248）；全部 ≥250 像素 0%、零 GPU / page / console 错、fps ≈ 162。
- **局限（如实）**：① 纯加色叠加在现有屏幕空间雾之上、**不替换** `FogEffect`；`extinction: 'on'`（预乘消光）形态已实现但**未接入天气**（天气接线只用 `'off'`；手动 `'on'` 与 `FogEffect` 同开会双重雾）。② 注入端只有太阳单散射 + Chapman 透过率 + 高度指数密度 + 3D 噪声，**不采样阴影贴图** → 没有树 / 建筑遮挡投出的真正光柱（crepuscular shafts）；实际观感是「朝太阳方向的前向散射辉光 + 高度雾幕 + 流动薄纱」。③ 无时域重投影（合成端只有 IG 抖动 + 时间相位）→ 强前向峰近看有轻微颗粒；froxel 网格固定 160 × 90 × 32，在超宽 / 高分屏上偏粗。④ 缺省关、仅 `high` 档、需显式开启 → 默认零开销（不 new / 不 add / 不调用）。

### W8 · 天气质量档（off / low / medium / high；波 E；`src/effect/WeatherSystem.ts` + `src/core/QualityTier.ts` + `src/effect/VolumetricClouds.ts`）

**大白话**：天气系统现在有「关 / 低 / 中 / 高」四档质量。高档就是之前做出来的全部效果；中档把最贵的几样（涟漪溅水、雾的流动、镜头雨滴）去掉；低档只留波 A 的老式雨雪粒子和灯 / 天 / 云 / 雾；关档只让天气状态自己走（雨多大、风多强、闪电几次都照常算），但屏幕上什么都不画。档位在构造时定（缺省高档），要换档就把天气系统销毁再重建。体积云自己的低 / 中 / 高三档也能在运行时切换了。

**专业说明（终态；常数以源码字面值为准）**：
- **四档特性表（`WEATHER_QUALITY_PRESETS`，`WeatherSystem.ts` 具名导出、进 barrel；全部 readonly；特性偏序 low ⊆ medium ⊆ high）**：

| 特性（实现点） | `off` | `low` | `medium` | `high`（缺省） |
|---|---|---|---|---|
| `effects`：挂载并驱动任何视觉特效 | `false`（只跑状态机） | `true` | `true` | `true` |
| 体积云档 `cloudQuality`（构造期对宿主 `setQuality`） | `null`（不接管云） | `'low'` | `'medium'` | `null`（不改宿主自身构造档） |
| 云说明值 `cloudResolutionDiv` / `cloudSteps` / `cloudLightSteps`（= `VOLUMETRIC_CLOUD_QUALITY_PRESET` 对应行；off 取 high 行） | 2 / 64 / 6 | 4 / 24 / 4（αmin 0.35） | 2 / 32 / 6（αmin 0.15） | 2 / 64 / 6（αmin 0.08） |
| 粒子受光色 `precipLit`（每帧 `Weather.setLighting`） | `false` | `false`（旧粒子不受光） | `true` | `true` |
| 粒子世界锚定 `precipAnchored`（构造 `anchored: true` + `setNearFade` 近淡出） | `false` | `false`（`anchored: false`、不调 `setNearFade`） | `true` | `true` |
| 湿膜 / 积雪 / 积水 `wetSurface`（`LightingPass.setWeatherSurface`） | `false` | `false`（从不调） | `true` | `true` |
| 涟漪 + 溅水 `wetRipples`（= `setWeatherSurface` 的 `precipIntensity > 0`） | `false` | `false` | `false`（`precipIntensity` 恒 0；wetness / snowCover 照传） | `true`（= max(雨强, 雪强)） |
| 雾（高度雾 / 端点雾场 / 天空雾量 / 雾色） | 不建雾 | 挂 `FogEffect` 照常 | 照常 | 照常 |
| 雾太阳内散射 `fogScatter`（`FogEffect.setScatter`） | `false` | `false`（从不调） | `true` | `true` |
| 雾流动噪声 `fogFlow`（`FogEffect.setFlow` / `setFlowTime`） | `false` | `false`（散射 / 流动两个 API 都从不调） | `false`（每帧 `setFlow(null)`、不调 `setFlowTime`） | `true` |
| 闪电本体 + 云内方位照亮 `lightningBolt`（自建 `LightningBolt`） | `false` | `false`（`weather.lightningBolt === null`） | `true` | `true` |
| 镜头雨滴 `lensDroplets`（仍需 `options.lens === true`） | `false` | `false`（getter null） | `false`（`lens: true` 也不建、getter null） | `true` |
| GodRays 天气策略 + 太阳方向覆盖 `godRays` | `false`（不快照不接管） | `false`（不快照不接管） | `true` | `true` |
| froxel 体积雾 `volumetricFog`（波 F-E1；自建 `VolumetricFog`，仍需 `options.volumetricFog === true`） | `false` | `false` | `false`（`volumetricFog: true` 也不建、getter null） | `true`（仅当显式传 `volumetricFog: true` 才建；缺省不建） |

- **构造期档与 API**：`WeatherSystemOptions.quality?: WeatherQuality`（`'off' | 'low' | 'medium' | 'high'`，缺省 `'high'` = 此前全部能力逐项不变；非法值构造抛 `RangeError`，先校验后建对象）；只读 `weather.quality`。**本版不做运行时切档方法** —— `anchored` / 是否建本体与镜头雨滴属构造期，切档请 `destroy()` 后用新 `quality` 重建。`WeatherQuality`（effect 层）与 `src/core/QualityTier.ts` 的 `WeatherQualityName` 是同一字面量联合（effect 层不 import core，两侧各自声明，spec 做双向赋值守卫）。`WeatherQualityPreset` 字段：`tier / effects / cloudQuality / cloudResolutionDiv / cloudSteps / cloudLightSteps / precipLit / precipAnchored / wetSurface / wetRipples / fogScatter / fogFlow / lightningBolt / lensDroplets / godRays / volumetricFog`。
- **显式选项优先级**：high / medium 下 `lightningBolt: false` / `bolt` 注入、`lens`、`godRays: false`、`fog: false | null | 实例` 照旧生效；low / off 忽略 `bolt` / `lightningBolt` / `lens` / `godRays`（`weather.lightningBolt === null`、`weather.lensDroplets === null`、不接管 GodRays）；波 F-E1 的 `volumetricFog: true` 只在 `high` 档生效（medium / low / off 即使传 true 也不建，`weather.volumetricFog === null`；不传 / `false` = 不 new 不 add）。
- **`off`（只跑状态机）**：仍构造雨 / 雪 / 闪电对象（CPU 态、getter 可用）但**不 `scene.effects.add`**；不建雾、也不接管传入的雾（等同 `fog: false` 路径）；不建 / 不接本体与镜头雨滴；不建 froxel 体积雾（`volumetricFog: true` 也忽略）；不快照不接管 GodRays；不对云宿主 `setQuality`；`_apply()` 首行 return（不写灯 / 天 / 云 / 曝光 / 地表 / 后处理）；`update()` 的预设 / 插值 / 实时天气状态照常推进；`destroy()` 只销毁不 remove、不写任何宿主基准（`_mountedEffects = false` → 跳过灯 / 天 / 云 / 地表 / 曝光 / GodRays 的基准恢复）。
- **`low`（波 A 能力 + 旧粒子；等同示例 12 / 99 页行为）**：挂 rain / snow / lightning / fog；rain / snow 构造 `anchored: false`、不调 `setNearFade`，`_applyPrecip` 不调 `setLighting`；从不调 `setWeatherSurface` / `setScatter` / `setFlow` / `setFlowTime`；不建本体、镜头雨滴与 froxel 体积雾；不接管 GodRays；云宿主有 `setQuality` → 构造期应用 `'low'` 并记入体积云基准，`destroy()` 恢复原档。整屏 legacy 闪电仍工作（主会话实测，自测非检查方结论：`strike` 时 `screenFlash .973`、`cloudBoltI 0`）。
- **`medium`**：粒子受光 + 世界锚定开；湿表面开但 `setWeatherSurface` 的 `precipIntensity` 恒 0（无涟漪 / 溅水，湿膜 / 积雪 / 积水保留）；雾散射照常、流动关（每帧 `setFlow(null)`、不调 `setFlowTime`）；本体 + 云内方位开；GodRays 开；`lens: true` 也不建（getter null）、`volumetricFog: true` 也不建（getter null）；云宿主 `setQuality('medium')`。
- **`high`**：`cloudQuality: null`（不改宿主自身构造档），其余特性全 true —— 缺省 = 此前全部能力逐项不变（镜头雨滴仍需 `options.lens === true`；froxel 体积雾仍需 `options.volumetricFog === true`，缺省不建）。
- **`VolumetricClouds.setQuality(quality: 'low' | 'medium' | 'high'): void`（W8；已有类的新方法、非 barrel 新名）**：运行时切换体积云质量，不重建云对象 / 管线。非法值抛 `RangeError`（先校验后改状态，任何字段不变）；`destroy()` 后安全空操作；同档幂等（直接 return：不重置历史、不置脏）。换档：`quality` 读数与 `_preset` 立即换成 `VOLUMETRIC_CLOUD_QUALITY_PRESET[quality]`（low：分辨率除数 4 / 主步 24 / 光照步 4 / αmin 0.35；medium：2 / 32 / 6 / 0.15；high：2 / 64 / 6 / 0.08）→ 每帧 UBO `misc.zw` 从 `_preset` 写入（主步 / 光照步下一帧生效）；调 `resetHistory()`（丢弃旧步数 / 旧分辨率的历史，下一帧 α = 1）并置 `_dirty = true`（历史混合权重抬到 ≥ 0.35 加速收敛）；分辨率除数变化（high / medium ↔ low）由下一帧 `execute` 的 `_ensureTargets` 按新 `resolutionDiv` 重建 ray / dist RT 与帧绑定组（旧 RT 销毁）；同除数（high ↔ medium）只换步数 / αmin，纹理与管线全部复用；管线 / 云影 compute / 噪声纹理与档位无关。`stats()` 的 `quality / steps / lightSteps` 随档变；只读 `clouds.quality`。
- **`QualityTier.weather` 与 URL 映射（`src/core/QualityTier.ts`）**：新 `export type WeatherQualityName = 'off' | 'low' | 'medium' | 'high'`；`QualityPreset` 增字段 `weather: WeatherQualityName`；`QUALITY_PRESETS` 映射 high → `'high'`、mid → `'medium'`、low → `'low'`（`off` 只能经 `?weather=off` 或显式 options 指定，不由 GPU 档位自动映射）；新纯函数 `weatherQualityFromUrl(search)` 解析 `?weather=off|low|medium|high`（四值之一原样返回；无参数 / 非法值 / 无 `URLSearchParams` → `null`）；与 `qualityFromUrl`（`?q=low|mid|high`）相互独立；`detectQualityPreset` 行为不变（返回的预设带 `weather`）。
- **示例 144 页面**：面板「质量」行四按钮 `wqOff / wqLow / wqMid / wqHigh`（`data-testid="wq-off" / "wq-low" / "wq-mid" / "wq-high"`，文案「关 / 低 / 中 / 高」，当前档 `class="on"` + `aria-pressed="true"`，`title` 说明各档内容）。档名 → 按钮 id 用显式映射 `WQ_BTN = { off: 'wqOff', low: 'wqLow', medium: 'wqMid', high: 'wqHigh' }`（medium 的按钮 id 是 `wqMid`，不能按档名拼接；`updateQualityUi` 与按钮 `onclick` 绑定都用 `$(WQ_BTN[k])`，全文不再有 `charAt(0).toUpperCase()` 拼法；R1 修复）；四键全覆盖、点击后 `quality` 改变且当前档按钮 `class="on"` + `aria-pressed="true"`、同档再点不重建。初始档 `weatherQualityFromUrl(location.search) ?? ({ low: 'low', mid: 'medium', high: 'high' }[qualityFromUrl(location.search)] ?? 'high')` —— `?weather=` 优先，其次 `?q=` 档位映射，缺省 `'high'`。`setQuality(name)`（非法名返回 `null`；同档直接返回、不重建）：记录目标预设 → `weather.destroy()` → `weather = new WeatherSystem({ ...weatherOptions(presetName), quality: name })` → 体积云且 `WEATHER_QUALITY_PRESETS[name].cloudQuality` 非 null 时显式 `clouds.setQuality(qc)`（幂等；放在新建之后，让新系统的体积云基准记下改档前的原档，`destroy()` 才能恢复）→ `hookBoltAudio()` / `updateFxUi()` / `updateQualityUi()` / `updateVcUi()` / `updateHud()` → 返回档名。`weatherOptions` 追加 `quality: wqName`（`setCloudKind` / `setLens` 重建沿用）；`__weather.quality()` 与 `__weather.setQuality(name)` 新钩子；HUD 多一行「质量：关 / 低 / 中 / 高」，`vcMode` 读 `clouds.quality`（`cloudLabel()` = `体积（${clouds.quality}）`）。off / low 档下 `boltToggle` / `lensToggle` `disabled = true`、`title` 改为 `WQ_NO_FX_TITLE = '当前质量档不含此效果'`；`setBolt(on)` 在当前档无本体能力时返回 `false`（不写标志）；`setLens(true)` 非 high 档返回 `false` 不重建（返回值语义补注：`setLens(true)` / `setVFog(true)` 的 `false` 只出现在「偏好为关、请求开、当前档不允许」时；若偏好已是开——例如 `high` 上开过再切到 `medium`——同值调用直接返回 `true`、不重建，但新档不挂载它、getter 为 `null`，见「froxel 体积雾 `VolumetricFog`」小节末）。`boltToggle` 的 `title` 改为 `BOLT_TITLE = '闪电几何本体（折线 + 分叉 + 多回击）；关掉只隐藏折线，整屏闪白 / 云内照亮 / 雷声照常'`（修 R2 遗留文案）；`lensToggle` 保持原 `title`，非 high 档被 `WQ_NO_FX_TITLE` 覆盖。
- **验收口径**：`off` = 状态机只读（`update()` 照常、无任何特效与宿主写入、destroy 不写基准）；`low` = 旧粒子、不出现任何波 C / D 新 API 调用（无 `setLighting` / `setNearFade` / `setWeatherSurface` / `setScatter` / `setFlow` / 本体 / 镜头雨滴 / GodRays）；`medium` = 无涟漪溅水（`precipIntensity` 恒 0）、无雾流动（`setFlow(null)`）、无镜头雨滴，其余同 high；`high` = 波 D R2 全部能力逐项不变，另允许可选的 froxel 体积雾（`options.volumetricFog === true` 才建，缺省不建 → 缺省行为与波 E 一致）。
- **E-polish（波 E 终验的定值）**：① `FOG_SCATTER_GAIN.rain` 0.17 → **0.14**（其余键不动；R2 检查方指出 rain far 比 R1 更亮 sky +8.4% / gnd +11.7%，建议回 0.12–0.14；见「体积感雾（W5）」）。② GodRays fog 防过曝：`GOD_RAYS_INTENSITY_SCALE.fog` 4.0 → **3.4**、`GOD_RAYS_THRESHOLD_SCALE.fog` 0.45 → **0.5**（`GOD_RAYS_WEIGHT_SCALE.fog` 2.9 不动；见「GodRays 太阳方向覆盖（D2a）」）。其它 E-polish 未做（`VC_BOLT_GAIN` 等保留 R2 值，列为后续可选）—— **波 F 起这些值已被取代**：`FOG_SCATTER_GAIN` 整体回拉（rain 0.10、fog 0.22 …）、GodRays 改由软限幅 `GOD_RAYS_SOFT_LIMIT` 压顶部（强度 / 阈值 / 权重三表保持本行定值）、`VC_BOLT_GAIN` 1.55，见「波 F 修订摘要」。
- **主会话波 E 终验（自测，非检查方结论；`we-main/tiers1.log`、`wet-tiers.log`，page / console / gpu / http 错误全 0）**：`?weather=off` → effects 仅 `AtmosphereSky > VolumetricClouds`、灯 1.4→1.4、曝光 0.7→0.7 不驱动、云保持 high 64 / 6、strike 峰全 0；`low` → effects `AtmosphereSky > VolumetricClouds > Weather(rain) > Weather(snow) > LightningEffect > FogEffect`（无 `LightningBolt`）、云 low 24 / 4、scatter / flow null、strike `screenFlash .973` / `cloudBoltI 0` / bolt null；`medium` → effects 含 `LightningBolt`、云 medium 32 / 6、scatter gain .14、flow null、bolt / lens true / false、godHost true、strike `screenFlash .9` / `cloudBoltI .982`；`high` → 云 high 64 / 6、flow amp .16、bolt / godHost true、strike `screenFlash .866` / `cloudBoltI .916`；四档 165.3–165.5 fps、medMs 6.1、worstMs ≤ 10.4。页面 `__weather.setQuality`：high → low → off → medium → high 重建零错（high→low：bolt false / cloud low；→off：effects 仅 `AtmosphereSky > VolumetricClouds`、云恢复 high；→medium：bolt true / cloud medium / lens false；→high：bolt true / cloud high）；非法名返回 `null` 不重建；`?weather=` 未知值 → fallback；`?q=low|mid|high` 映射 low / medium / high。湿表面 A60 heavyRain 隐藏降水 15.5 s：low `_rain.anchored = false`、`_snow.anchored = false`、`_rain.lit = false`、`surfaceActive = false`、无 `setWeatherSurface` 调用、地面区均亮 24.25；medium `active = true`、`setWeatherSurface({ wetness: 1, snowCover: 0, precipIntensity: 0 })`、anchored / lit true、地面 49.50；high `precipIntensity: 1`、地面 49.54；low vs high 全幅 lumMAD 26.03 / ov8 86.8%，medium vs high MAD 0.29（涟漪 / 溅水为细瞬态，由 `precipIntensity` 0 / 1 门控）。**R1 修复后真机点按（`we-main/clickq.log`）**：初始 high → 点「中」→ `quality` = medium、仅 `wq-mid` `.on` + `aria-pressed="true"`、目标预设保持 `thunderstorm`、`boltToggle` 可用 / `lensToggle` disabled →「低」→ low（`boltToggle` / `lensToggle` 均 disabled、`lightningBolt` / `lensDroplets` 均 null）→「高」→ high →「关」→ off（effects 仅 `AtmosphereSky > VolumetricClouds`）→ 再点「中」→ medium；同档再点不重建（同一 `WeatherSystem` 对象）；console / page / gpu / http 错误全 0。
- **导出与测试**：barrel 新增 5 个 —— 值 `WEATHER_QUALITY_PRESETS`、函数 `weatherQualityFromUrl`；类型 `WeatherQuality`、`WeatherQualityPreset`、`WeatherQualityName`（`VolumetricClouds.setQuality` 是已有类的新方法，不新增 barrel 名）。波 E 终验时 `src/index.ts` 导出总数 **1947** = 波 D R2 1942 + 5，当时与 `scripts/api-surface/baseline.json` 的 `exportCount 1947` 一致（波 F 共再 +14 → **1961**：`GOD_RAYS_SOFT_LIMIT` 1 + `VOLUMETRIC_FOG_SIGMA_GAIN / SUN_GAIN / AMBIENT_GAIN / UNIFORM_HEIGHT_M` 4 + `VolumetricFog / froxDistM / froxDsM / volumetricFogPhase` 4 + 类型 5；`scripts/api-surface/baseline.json` 重生成后 `exportCount 1961`；见「波 F 修订摘要」）。测试：`tests/core/qualityTier.spec.ts` 扩展（weather 映射、`weatherQualityFromUrl`、类型守卫）；`tests/effect/weatherSystem.spec.ts` 新增「波 E · W8 天气质量档」组（四档表 / 偏序 / 云数值对账 / off 状态机 / low·medium·high 门控 / 云宿主 `setQuality` 与 destroy 恢复 / 非法 `RangeError` / E-polish 值）；`tests/examples/weatherSystemPage.spec.ts` 新增 W8 组（按钮 / 重建路径 / disabled / title / `__weather` 钩子）；`tests/effect/volumetricClouds.spec.ts` 66 → 68（`setQuality`）。全量 vitest **352 文件 5017 条全过**（R2 为 5001，+16；`qualityTier` / `weatherSystem` / `weatherSystemPage` / `volumetricClouds` 四目标 spec 共 165 条，其中 `weatherSystemPage.spec.ts` 25 条含「不变量 · R1 修复」守卫（波 E R1 修复 +1））；门禁：tsc exit 0、eslint exit 0（0 error，2 既有 warning）、check-imports 0 违规（359 文件 / 1574 依赖）、typedoc exit 0（0 error，7 既有 warning）；api baseline 重生成 1947、report +0 −0 ~0。

### 波 F 修订摘要（观感与物理补齐 · 终态：音频电平 / GodRays 软限幅 / 雾散射回拉 / 镜头水珠重做 / 云内放电通道 / froxel 体积雾）

**大白话**：波 F（观感与物理补齐）共六个交付面 —— 前五个是「修硬伤」：雷声比雨声还轻（F-A）、雾天朝太阳糊白（F-B 软限幅）、远眺雨雾偏亮（F-B 回拉）、亮背景上镜头水珠发黑（F-C 重做）、闪电时云里只有一个亮斑（F-D 放电通道）；第六个是「补一层真体积」：可选的 froxel 体积雾（F-E1，新 pass `VolumetricFog`，缺省不挂载、显式开启且仅高质量档）。API 形状只多了可选字段 `godRays.softLimit`、`WeatherSystemOptions.volumetricFog`、新类 `VolumetricFog` 及配套表 / 函数 / 类型，barrel 共 +14。下表是改了什么、为什么；公式与常数以各自小节的终态为准。真机 / 离线数据均为主会话自测（非检查方结论）。

| 项 | 改了什么（终态） | 为什么 |
|---|---|---|
| F-A 音频电平（「雷声与声景」） | `THUNDER_PEAK_GAIN` 0.85 → **2.0**、`RAIN_MAX_GAIN` 0.5 → **0.25**、`WIND_MAX_GAIN` 0.4 → **0.3**（`SNOW_MAX_GAIN` 0.14 不动）；API / 节点图 / 包络 / 滤波不变 | 直击雷（0 m）peak −7.90 dBFS 比暴雨雨床 −1.17 dBFS 还轻 6.73 dB（电平倒挂）、暴雨床余量仅 0.87 dB；修后直击雷 −0.90 dBFS、最坏混音 −0.48 dBFS 零削波、25/25 检查 PASS。**听感（音色 / 平衡）未经人耳验证，需用户亲自试听 wav** |
| F-B GodRays 软限幅 + 雾散射回拉（「GodRays 太阳方向覆盖」「体积感雾」） | 新增 `GodRaysParams.softLimit?`：合成时 `g' = g / (1 + k·luma(g))`；按预设绝对值表 `GOD_RAYS_SOFT_LIMIT`（clear 0 / partlyCloudy 0.5 / overcast 0.8 / drizzle 0.8 / rain 1.0 / heavyRain 1.0 / thunderstorm 0 / snow 0.6 / blizzard 0.8 / fog 1.2）；`FOG_SCATTER_GAIN` 晴以外九键回拉（partlyCloudy 0.05 / overcast 0.10 / drizzle 0.16 / rain 0.10 / heavyRain 0.13 / thunderstorm 0.08 / snow 0.10 / blizzard 0.15 / fog 0.22） | 只调强度 / 阈值 / 权重压不住顶部溢出（波 E 时 fog 天空带 ≥250 像素仍 5.29%）；软限幅后朝太阳机位 fog / rain / snow 的 ≥250 像素均 0%（修前 fog 顶部 2.9%、rain 0.91%）；远眺雨 / 雾 / 雷暴天顶带偏亮 → 增益回拉（rain 天顶带 +14.96%、fog +15.63%、snow +6.51%、drizzle +17.60%） |
| F-C 镜头水珠重做（「镜头雨滴」） | 四轮观感路线终态「同域差值纯加色」：`out = dst + clamp(refr·(1.55·grad) − base, ≥ −0.30·base)·lensW·cov + hl`（输出 alpha 0），混合改 `color one/one` + `alpha zero/one`；鱼眼缩小采样 `ZOOM_PULL 2`、色散 0.35 px、3-tap 基色模糊 2.2 px；珠 0.09–0.30 格、密度上限 0.80、`DOME_SLOPE 0.92`；流痕改「头珠 + ≤2 颗短泪珠」；强度仰角区间 −0.1..0.45 → **−0.62..0.30**；`refractionPx` 缺省 8 → **13**；UBO 仍 32 B | 折射源 `sceneColorHistory` 是雾 / 闪白之前的 HDR 场景（比屏幕上雾后像素暗 30–50 灰阶），旧高 alpha 整块替换 → 「黑珍珠 / 烟色珠」（一轮、三轮 far `dark>20` 1.5% / up24 1.9%）；旧仰角区间远眺 / 轻俯视几乎无水珠；流痕蝌蚪尾。终态：变亮像素数是变暗的 2.4–8.1 倍、`dark>20` 0.25–0.98% |
| F-D 云内放电通道（「体积云」⑦ /「闪电本体」）**（波 F 终态记录；波 G1 已锐化：核心 70 → 42 m、电离晕 420 → 280 m × 0.28、核心增益 6.0 → 10.5 / 软上限 3.6 → 4.8、ION 0.6 → 0.30、段数 10 → 18、分支 4 → 6 —— 终态见下「波 G · 打磨」）** | 新增 `VC_DISCHARGE_*` 12 个常量与「光线–折线解析最近距离」发光项（核心 70 m / 电离晕 420 m、核心增益 6.0 / 晕 0.6 / 软上限 3.6 / 穿透 0.08；并入射线积分 + 循环后余量）；`flashAtten` 加 `haloA·0.6·directional`；`VC_BOLT_GAIN` 2.40 → **1.55**（正上方 1.65、1R ≈ 0.670、2R ≈ 0.128、≥3R ≈ 0.100、近 / 远 ≈ 16.5×） | 闪电时云内只有落点上方的亮团、没有「电光」（放电帧云区均值 71.8 → 123.5、分叉蓝白通道 29 条扫描线 15 条有脊）；2.40 时通道列云体被 ACES 肩部推成近白（p99 ≈ 217），细丝显不出来 → 降到 1.55 留对比度余量。口径：解析折线近似（非物理火花模拟）、宽度偏柔 |
| F-E1 froxel 体积雾（「froxel 体积雾 `VolumetricFog`」） | 新增独立可选 pass `VolumetricFog`（160×90×32 froxel、rgba16float 3D 纹理、compute `froxel_inject` 40×23×8 + 全屏 `fs_composite`）：太阳单散射 + Chapman 透过率 + 高度指数密度 + 2 倍频 3D 噪声；`extinction 'off'`（缺省）纯加色 / `'on'` 预乘消光；天气接线 `WeatherSystemOptions.volumetricFog`（缺省 false，仅 `quality: 'high'` 生效）+ 三张按预设表 `VOLUMETRIC_FOG_SIGMA_GAIN / SUN_GAIN / AMBIENT_GAIN`（0 / 3 / 5 / 7 / 8 / 9 / 8 / 4 / 1 / 1；0 / 0.12 / 0.15 / 0.16 / 0.18 / 0.20 / 0.22 / 0.20 / 0.20 / 0.25；0 / 0.04 / 0.05 / 0.05 / 0.05 / 0.055 / 0.06 / 0.06 / 0.08 / 0.13，过渡线性插值）+ `VOLUMETRIC_FOG_UNIFORM_HEIGHT_M = 1200`；`WEATHER_QUALITY_PRESETS` 增列 `volumetricFog`（仅 high true）；示例 144 `vfog-toggle` / `__weather.setVFog` / `volumetricFog()` | 让雾有「朝太阳的散射辉光 + 高度雾幕 + 流动薄纱」的真体积层次（雾预设朝太阳机位 107.15 → 118.46、+11.3、max 248、≥250 像素 0%；far 全预设上升、clear 114.88 → 114.84 不变；晴 σ = 0 零编码早退 lumMAD 0.091）。局限：纯加色叠加不替换 `FogEffect`；不采样阴影贴图（无真正光柱）；无时域重投影（近看轻微颗粒）；缺省关 |
| 导出 / 兼容 | barrel **+14** → `src/index.ts` 导出总数 **1961** = 波 E 终态 1947 + `GOD_RAYS_SOFT_LIMIT` 1 + `VOLUMETRIC_FOG_SIGMA_GAIN / SUN_GAIN / AMBIENT_GAIN / UNIFORM_HEIGHT_M` 4 + `VolumetricFog / froxDistM / froxDsM / volumetricFogPhase` 4 + 类型 `VolumetricFogCamera / VolumetricFogFogParams / VolumetricFogSun / VolumetricFogPhase / VolumetricFogWind` 5；`scripts/api-surface/baseline.json` 重生成后应为 `exportCount 1961`；`softLimit` 可选且缺省 0、`vc.bolt.w = 0` 时逐位同旧、`volumetricFog` 缺省 false 不 new 不 add、音频不进 barrel | 不设 `softLimit` / 不挂天气系统 / 不开 `lens` / `bolt.w = 0` / 不开 `volumetricFog` 的页面逐位不变 |

- **文档口径**：本摘要覆盖波 F 全部六个交付面（F-A / F-B / F-C / F-D / F-E1）；各小节已按最终代码整段替换或新增（旧值只在「沿革 / 历史坑」语境保留）；测试条数与全量回归以主会话 vitest / tsc 输出为准（本文不写未亲跑的数字）；`effects.md` / `CHANGELOG.md` 的逐值对账由 `.omc/tmp/weather-fix-r1/verify-d.cjs`（含 `vd-f.cjs` / `vd-e1.cjs`）与 `.omc/tmp/w2-wire-check/doc-check.cjs` 钉住。

### 波 G · 打磨（云内放电锐化 G1 / 自然雷击整屏叠层收小 G2 / G3 撤回；终态，主会话自测、非检查方结论）

**大白话**：波 F 独立检查（F-R1）指出两处观感差距：一是闪电时云里的放电通道在远眺机位看着像一条又宽又软的光带，要放大 4 倍才数得清分叉；二是自然雷击时整个画面被叠层刷亮，远处地面带亮得比云还多（背景亮度几乎翻倍）。波 G 只做两件「打磨」：G1 把通道的芯收细、亮度抬高、光晕几乎砍光、锯齿加密、分叉从 4 条加到 6 条 → 变成细亮的锯齿光丝；G2 把体积云宿主自建闪电的整屏叠层从 0.18 收到 **0.045** —— 第一轮按「钉住随机数的手动打闪」收到 0.07，独立检查（G-R1）发现让天气系统自己打雷（不打桩的自然雷击）时云 ÷ 地只有 1.18、判了不合格；第二轮改按自然雷击重新量：0.07 不行（23 击 1.176）、0.06 单帧最低 1.158、0.05 均值够了但单帧最低 1.201 压线 → 最终取 0.045，两轮 23 击云 ÷ 地均值约 1.52、每一击首帧最低 1.399（判据 ≥ 1.2），地面带增量从 +42 降到 +17 左右（仍高于 +12 下限）。第三项 G3（把镜头雨滴的负差值钳位从 0.30 放到 0.20）试过后**撤回**：隐藏降水后的真机归因证明水珠本身几乎不压暗任何像素，0.20 只会白白削薄远眺水珠的存在感。

| 项 | 改了什么（终态） | 为什么 / 实测 |
|---|---|---|
| G1 云内放电通道锐化（「体积云」⑦ /「闪电本体」④） | `VC_DISCHARGE_*` 新值：`BRANCHES` 4 → **6**（新增 k = 4：az 3.3 / amp 0.6 / wgt 0.50；k = 5：az 6.05 / amp 0.95 / wgt 0.45）、`SEGMENTS` 10 → **18**（每像素 6 × 18 = 108 段最近点，上限 120）、`CORE_RADIUS_M` 70 → **42**、`CORE_GAIN` 6.0 → **10.5**、`CAP` 3.6 → **4.8**（细丝中心峰值 `E′ ≈ (3.04, 3.15, 3.32)` radiance）、`HALO_RADIUS_M` 420 → **280**、`HALO_GAIN` 0.6 → **0.28**、`ION_GAIN` 0.6 → **0.30**；锯齿频率 `f1` 5.3–6.4 → **8.4–10.3**、`f2` 11.7–14.8 → **18.3–22.4**（`8.4 + fract(…)·1.9` / `18.3 + fract(…)·4.1`；摆幅 / 权重 / 相位式不变）；`START_H 0.04` / `END_H 0.85` / `AMP_M 1300` / `PIERCE 0.08` / `VC_BOLT_GAIN 1.55` / `VC_BOLT_RADIUS_M 1600` / `VC_BOLT_BASE 0.10` / `boltDrive` / 循环后余量 / `directional == 0` 逐位同旧，全部不动 | F-R1：8° 机位读作宽软光带（波 F-R3 终态 CORE 70 / HALO 420 × 0.6 / ION 0.6 / CAP 3.6 / SEGMENTS 10 / BRANCHES 4；29 条扫描线 15 条有脊、双脊 2 条，要 4× 放大才数得出分叉；R2 版「步进点高斯」0 条）。G1 终态：8° 云区均值 71.89 → 123.27、扫描线 26/28（93%）有 ≥1 条脊、**14/28（50%）** 有 ≥2 条脊、共 47 条脊、最宽 31 px；24° 31/31（100%）/ **29/31（94%）**、共 97 条脊、最宽 34 px；两机位 ≥250 灰阶像素均 0%、fps 164.2 / 165、零错；1× 原图即见细亮蓝白锯齿分叉通道、4× 放大为细亮蓝白折线 |
| G2 自然雷击整屏叠层 0.18 → **0.045**（「闪电联动」「构造示例」；波 G2-R2 终值） | `LIGHTNING_INTENSITY_VOLUME_CLOUD = 0.045`（体积云宿主自建闪电的整屏叠层强度）；旧 `CloudLayer` 分支 `LIGHTNING_INTENSITY = 0.85` 行为不变，波 G2 起改为 `export const`（仅 `WeatherSystem.ts` 模块导出、**未进 barrel**，供 spec 钉值守卫）；`VC_FLASH_PULSE_SCALE 0.35`、余辉 `0.24` / 双闪 `0.15`、包络、配色、`setLightningFlash` 原值全部不动；spec 加钉值与守卫（`toBe(0.045)`、`≤ 0.055`、`≥ 0.035`、`LIGHTNING_INTENSITY === 0.85`） | F-R1：远眺自然雷击地面带增量 +41.5~+44.4、背景近乎翻倍。归因（主会话自测，钉住 rng 的手动 `strike()`，见下表）：0.18 时 Δsky +32.40 / Δgnd +42.18（云 ÷ 地 0.77，地面比云还亮）；叠层全关 Δsky +26.75 / Δgnd +1.79 → 下半带 +42 几乎全来自整屏叠层。根因：波 F-R3 把 `VC_BOLT_GAIN` 2.40 → 1.55 后云内照亮贡献从 R2 的 +58~+73 降到 +26.75，叠层却还是 2.40 时代标的 0.18。**R2 再标定（口径更正）**：0.07 只在钉住 rng 的手动采样下达标（扫参 1.26、最终构建 1.25；检查方手动 11 击 1.247）—— 手动采样下收到 0.07 后 Δsky +27.58 / Δgnd +22.01（云 ÷ 地 1.25；扫参 0.07 档 1.26）；独立检查 G-R1 在不打桩的自然雷击路径上实测 0.07 两轮 23 击 Δsky +27.19 / Δgnd +23.13 = **1.176**（13/23 单帧 < 1.2）→ 判 FAIL；R2 改按自然路径重标（检查方运行期扫参 0.065 → 1.282、0.06 → 1.342 但 2/9 单帧 < 1.2 最低 1.158、0.05 → 1.545；主会话复核 0.05 单帧最低 1.201 压线）→ 终值 **0.045**：主会话自然路径两轮 23 击 Δsky +26.01 / Δmid +2.19 / Δgnd +17.15 = **1.516**（≈ 1.52），单帧 1.399–1.631、0/23 < 1.2，Δgnd 15.83–18.79 仍 ≥ +12 下限；判据 ≥ 1.2 ✓ |
| G3 镜头雨滴 `DARK_CLAMP 0.30` 维持不变（**撤回** 0.20 试验） | 最终无代码改动：`LENS_DROPLET_DARK_CLAMP = 0.3`（`−base·0.30` 负差值钳位）、`LensDroplets.ts` / `LensDropletsShader.ts` 与波 F 终态逐字节相同 | F-R1 曾报「mid 0.93% 像素变暗 > 35」→ 主会话隐藏降水归因（`_applyPrecip = () => {}` + `_rain.show = false`、5 帧逐像素中位数；`nr-c30-*` 中位数帧由本仓 `g-nr-check.cjs` 按同口径重算，水珠开 − 关）：dark > 35 像素占比 far **0%** / mid **0.007%** / ground **0%** / 仰 24° **0%** / 俯 20° **0%**；dark > 20 全档 ≤ 0.014%；dark > 8：far 0% / mid 0.02% / ground 0% / 仰 24° 0.27% / 俯 20° 0.01%（变暗侧全是 8–20 灰阶的小差值）→ 纯加色结构（`dst + deltaRefr`，每通道最多扣 0.30·base）本就不会整块压暗；不带雨中位数帧看到的 mid ~0.8–0.9% 是**雨丝移动**的残差（R2 纯加色版本的同一测法也测到 0.878%）；0.20 试验帧 `nr-c20-*` 同法 dark > 35 最高 0.008%（mid）、dark > 8 最高 0.02%（mid / ground），结论相同 → 0.20 的带雨复跑（`f-lensg.log`）远眺水珠存在感只读到 3.60%（0.30 两次为 3.83% / 3.52%，阈值 3.5% 余量过薄）→ 撤回 |
| 导出 / 文件 | **公共导出面不变**：`src/index.ts` / barrel 导出总数仍 **1961**、`scripts/api-surface/baseline.json` 仍 `exportCount 1961`（波 G 无新 barrel 导出；`LIGHTNING_INTENSITY` 仅深路径模块导出）；改动文件仅 `src/shaders/VolumetricCloudShader.ts`（常量 / 分支表 / 锯齿频率 / 注释）、`src/effect/VolumetricClouds.ts`（JSDoc）、`src/effect/WeatherSystem.ts`（`LIGHTNING_INTENSITY_VOLUME_CLOUD` 0.045、`LIGHTNING_INTENSITY` 导出、JSDoc）+ 对应 spec `tests/effect/volumetricClouds.spec.ts` / `tests/effect/weatherSystem.spec.ts`；无新增源码文件 | 不触发闪电路径的页面 / 帧逐位不变 |

**G2 归因与扫参 · 第一类采样：钉住 rng 的手动 `strike()`（主会话自测，非检查方结论；远眺 far 机位、`thunderstorm` 预设、`_lightning._rng = () => 1` + `__weather.strike()`，每次取 5 次峰值帧均值；带区：上带 y 2..158、中带 y ≈ 160..238、下带 y 240..712；「云 ÷ 地」= Δsky ÷ Δgnd，判据沿用波 B R5 / R5b「云 ÷ 地 ≥ 1.2」）。这一类采样只用于归因与因果对照，不用于验收：波 G-R1 一轮的 0.07 在此类采样下达标，已被 R2 取代，验收改看下「第二类采样：不打桩的自然雷击」**：

| 整屏叠层强度 | 基线 sky / mid / gnd | Δsky | Δmid | Δgnd | 云 ÷ 地 | 判定 |
|---|---|---|---|---|---|---|
| 0.18（波 F 终态） | 76.31 / 79.15 / 38.96 | +32.40 | +7.20 | +42.18 | 0.77 | ✗ 地面比天空亮 |
| 0（整屏叠层全关；归因） | 76.35 / 79.17 / 38.79 | +26.75 | −0.01 | +1.79 | — | 云内照亮 + 受光雨丝 / 湿面 / 相机灯只剩这些 |
| 0.09 | 76.33 / 79.00 / 38.92 | +30.17 | +4.12 | +26.90 | 1.12 | ✗ |
| 0.08 | 76.52 / 79.11 / 38.80 | +28.77 | +3.45 | +24.70 | 1.16 | ✗ |
| 0.07（扫参） | 76.65 / 79.08 / 38.77 | +28.22 | +3.04 | +22.35 | 1.26 | ✓（仅钉 rng 手动；R1 一轮值） |
| 0.07（最终构建复测；波 G-R1 一轮值，已被 R2 取代） | 78.18 / 79.14 / 38.82 | +27.58 | +2.90 | +22.01 | 1.25 | ✓（仅钉 rng 手动；R1 一轮值，已被 R2 取代） |

- 读数来源（第一类采样，钉住 rng 的手动 `strike()`）：`fa-base-far.json`（0.18）、`fa-nooverlay-far.json`（0）、`f-flashg.log`（0.09）、`fg-ov=0.08-far.json`、`fg-ov=0.07-far.json`、`fg07-base-far.json` 与 `g-flash07.log`（波 G-R1 一轮的最终构建 0.07 复测，5 次事件 Δsky 26.21–28.69、Δmid 2.72–3.25、Δgnd 21.41–22.96，已被 R2 取代）。0.08 行按未取整均值算比值 1.164（拿四舍五入后的 +28.8 / +24.7 粗算为 1.17），仍未到 1.2。显示域在暗地面上是非线性的：线性估算偏乐观，0.09 实测只有 1.12，所以取值必须实测选定；这一类采样把落点 / 回击的随机性钉死，掩盖了自然雷击的击间波动 → 不能作为验收依据。
- 归因细分（0.18 叠层底）：叠层全关后 Δgnd 只剩 +1.79；0.18 下把灯全关（`fa-nolights-far.json`）Δgnd 42.18 → 39.35 → 灯只占 ≈ +2.8；叠层关后隐藏降水 / 去湿（`fa-nooverlay+noprecip-far.json`、`fa-nooverlay+noprecip+nowet-far.json`）Δgnd 为 +2.39 / +2.04 —— 下半带 +42 里九成以上来自整屏叠层，而不是雨丝、湿地或灯。
- 源码守卫（`tests/effect/weatherSystem.spec.ts`）：`LIGHTNING_INTENSITY_VOLUME_CLOUD === 0.045`、`≤ 0.055`（波 G2-R2 守卫，防回弹：0.06 自然均值 1.342 看似够，但 2/9 单帧 < 1.2、最低 1.158；0.065 均值仅 1.282、最低 1.203 只高 0.003）、`≥ 0.035`（防被误关：叠层全关时下半带只剩 +1.8；0.035 估算 Δgnd ≈ +13 仍高于 +12 下限）、`LIGHTNING_INTENSITY === 0.85`（旧分支不动）。常量 JSDoc 保留两类采样的读数：手动扫参 0.07 → +28.2 / +22.4（1.26）为沿革；自然路径 0.07 两轮 1.176 → 终值 0.045（两轮 n=23：Δsky +26.01 / Δmid +2.19 / Δgnd +17.15 ≈ 1.52，单帧 1.399–1.631，0/23 < 1.2）。
- 口径（如实）：波 F 某版任务书里「自然雷击整幅均值 ≤ 基线 + 15」的写法与同一任务书要求的可见闪电亮度自相矛盾（整幅均值必然被闪电本身抬高，实测 +35.5~+37.3），**不构成缺陷**；实质判据是峰值帧高光不堆积（≥200 灰阶像素 0.012%、≥180 灰阶 0.07%，与基线持平）与云 ÷ 地 ≥ 1.2，按后者验收。0.045 下首帧下半带仍有 +17 左右增量（Δgnd +17.15），这是整屏闪白的预期观感，也是下半带 ≥ +12 下限的余量所在。

**G2 再标定 · 第二类采样：不打桩的自然雷击（验收口径；主会话数据标「主会话」，独立检查 G-R1 的读数标「检查方读数」，两类来源不混算）**：

- **量法口径**（写死）：「峰值帧」= 每击检测到 flash 后的**首张可捕获帧**（严格口径）；far 机位、`thunderstorm` 预设、**不打桩**（不覆写 `_lightning._rng`、不手动调 `strike()`，由天气系统按自然节奏落雷），60 s 窗口；上带 y 2..158、中带 y ≈ 160..238、下带 y 240..712；单帧比值 = 该帧 Δsky ÷ Δgnd；整轮比值 = 各击首帧 Δsky 均值 ÷ Δgnd 均值（= 各击首帧 Δsky 之和 ÷ Δgnd 之和）；「≥ 250 灰阶最大」= 各击首帧里 ≥ 250 灰阶像素占比的最大值。
- **验收口径**（写死）：自然不打桩 ≥ 20 击、每击首帧；整轮均值 ≥ 1.2 且 ≥ 80% 单帧 ≥ 1.2；下带 Δgnd ≥ +12；上带 Δsky ≥ +20；≥ 250 灰阶像素 ≤ 0.3%；零 GPU / page / console 错。

| 采样 / 整屏叠层强度 | 来源与样本 | Δsky | Δmid | Δgnd | 云 ÷ 地 | 单帧 < 1.2 | 单帧区间 | ≥ 250 灰阶最大 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| 自然 0.07（R1 一轮值，已被 R2 取代） | 检查方读数 `gn1.json`；n=12 | +27.44 | +3.07 | +23.11 | 1.187 | 6/12 | 1.056–1.262 | 0.0519% | ✗ 均值未到 1.2 |
| 自然 0.07（R1 一轮值，已被 R2 取代） | 检查方读数 `natural-flash.json`；n=11 | +26.92 | — | +23.15 | 1.163 | 7/11 | 1.083–1.288 | — | ✗ 均值未到 1.2 |
| 自然 0.07 两轮合并（R1 一轮值） | 检查方读数；n=23 | +27.19 | — | +23.13 | 1.176 | 13/23 | 1.056–1.288 | — | ✗ G-R1 阻断项 G2-a |
| 钉 rng 手动 0.07（对照，不算验收） | 检查方读数 `g07-base-far.json` / `gm1.json`；n=5 / 6 | +27.10 / +28.61 | +2.84 / +3.09 | +22.07 / +22.68 | 1.228 / 1.262 | 2/5 / 2/6 | 1.188–1.268 / 1.179–1.339 | — | 合并 11 击 1.247（4/11 单帧 < 1.2）；与自然 23 击再合并 34 击 1.198 正压阈值 |
| 自然 0.065 | 检查方读数 `gn065.json`；n=7 | +28.34 | +2.95 | +22.11 | 1.282 | 0/7 | 1.203–1.389 | 0.0572% | 均值够，单帧最低 1.203 仅高 0.003 |
| 自然 0.06 | 检查方读数 `gn06.json`；n=9 | +27.25 | +2.75 | +20.31 | 1.342 | 2/9 | 1.158–2.436 | 0.031% | ✗ 均值够但单帧最低 1.158（2/9 < 1.2） |
| 自然 0.05 | 检查方读数 `gn05.json`；n=11 | +27.43 | +2.25 | +17.75 | 1.545 | 0/11 | 1.396–2.205 | 0.0581% | 均值够、无一帧 < 1.2 |
| 自然 0.05（主会话复核） | 主会话 `gm05n.json`；n=10 | +27.02 | +2.27 | +17.77 | 1.521 | 0/10 | 1.201–2.876 | 0.0302% | 单帧最低 1.201 压线（Δgnd 11.89–18.98、Δsky 22.79–34.19） |
| 自然 0.045（终值）第一轮 | 主会话 `gm045n.json`；n=12 | +26.02 | +2.16 | +17.25 | 1.508 | 0/12 | 1.401–1.631 | 0.0498% | ✓（Δgnd 15.83–18.79） |
| 自然 0.045（终值）第二轮 | 主会话 `gm045n2.json`；n=11 | +26.00 | +2.22 | +17.04 | 1.525 | 0/11 | 1.399–1.629 | 0.0417% | ✓（Δgnd 16.43–18.15） |
| **自然 0.045（终值）两轮合并** | **主会话；n=23** | **+26.01** | **+2.19** | **+17.15** | **1.516** | **0/23** | **1.399–1.631** | **0.0498%** | **✓ 全部达标** |

- 读数来源与取整：主会话 `gm05n.json`（0.05）、`gm045n.json` / `gm045n2.json`（0.045 两轮）；检查方读数 `gn1.json` / `natural-flash.json`（0.07 两轮）、`gn065.json`、`gn06.json`、`gn05.json`、`g07-base-far.json` / `gm1.json`（手动对照）。比值一律按未取整均值算：第二轮 0.045 为 26.00091 / 17.04455 = 1.52547 → 1.525（拿四舍五入后的 +26.00 / +17.04 粗算为 1.526）；两轮合并 23 击为 26.01043 / 17.15304 = 1.51637 → 1.516（拿取整后的两轮均值相加 52.02 / 34.29 粗算为 1.517）—— 以未取整值为准。
- **结论：为什么取 0.045**：0.06 均值 1.342 看似够，但单帧最低 1.158（2/9 单帧 < 1.2）；0.065 均值更低（1.282、最低 1.203 只高 0.003）；0.05 均值 1.521–1.545、检查方 11 击无一帧 < 1.2，但主会话复核 10 击单帧最低 1.201 压线 —— 余量都不够稳。0.045 在主会话自然路径两轮 23 击里每一击首帧都 ≥ 1.39（1.399–1.631）、均值 1.516（≈ 1.52），同时下半带 Δgnd 仍 +17.15（15.83–18.79），是 +12 下限的 1.4 倍（叠层全关时下半带只剩 +1.79）→ 取 0.045，用更保守的档位换单帧余量，并保住整屏闪电的存在感。检查方修复建议为「取 0.06（自然均值约 1.29–1.34、下带 Δ ≈ +20 仍远高于 +12）；要单帧全部 ≥ 1.2 则取 0.05–0.055」，R2 取值 0.045 比其两个建议档都更保守（0.06 有 2/9 单帧 < 1.2，R2 不采用）；该终值为主会话自测选定，G-R1 阻断项 G2-a 是否关闭以检查方下一轮独立复查为准。
- **口径失误（如实登记）**：波 G-R1 一轮只测了钉住 rng 的手动 `strike()`（固定随机数、采样点固定）就取 0.07，并在本文写成「云 ÷ 地 1.25–1.26 ≥ 1.2」；独立检查指出在不打桩的自然雷击路径上 0.07 两轮 23 击只有 1.176、13/23 单帧 < 1.2、两类合并 34 击 1.198 正压阈值 → G-R1 FAIL（阻断项 G2-a）。根因是口径而不是读数噪声：钉住 rng 把落点 / 回击 / 方位的随机性固定掉了，而自然路径上每一击的云内照亮贡献本来就不同（0.07 单帧比值 1.056–1.288），云内照亮偏弱的那几击里叠层相对更抢眼。R2 起验收只认自然路径，手动采样只保留作归因对照。
- **同一击的帧间衰减（为什么只取首帧）**：同一击约 +300 ms 的第 2 帧（`j = 1`）云 ÷ 地已升到 4.36–4.69（主会话 0.045 第一轮：Δsky +24.96 / Δgnd +5.32 = 4.69，第二轮 4.39；0.05：+25.98 / +5.95 = 4.36；检查方 0.07 `gn1.json` 只有 2.31：+30.39 / +13.13，手动 `gm1.json` 为 5.05：+26.58 / +5.27）—— 云的定向辉光比地面全屏叠层衰减慢，所以比值随帧上升；验收只取每击首帧（对叠层最不利的那一帧），不拿后续帧抬高均值。

**G3 量法证据（主会话自测，非检查方结论；`lens-norain.cjs` / `lens-look3.cjs`）**：
- 真压暗归因（rain 预设，隐藏降水：`_applyPrecip = () => {}` + `_rain.show = false`，5 帧逐像素中位数，水珠开 − 关；读主会话落盘的 `nr-c30-*-on.png` / `nr-c30-*-off.png` 重算）：dark > 35 像素占比 far **0%** / mid **0.007%** / ground **0%** / 仰 24° **0%** / 俯 20° **0%**；dark > 20：far 0 / mid 0.014% / ground 0 / 仰 24° 0 / 俯 20° 0；dark > 8：far 0% / mid 0.02% / ground 0% / 仰 24° 0.27% / 俯 20° 0.01%。同帧里「变亮 > +8」占 far 1.40% / mid 1.61% / ground 3.46% / 仰 24° 4.12% / 俯 20° 4.13%，变化像素几乎全是变亮 → 水珠几乎不让任何像素变暗，「水珠发黑」不成立。0.20 试验帧（`nr-c20-*`）同法重算：dark > 35 最高 0.008%（mid）、dark > 20 最高 0.016%、dark > 8 最高 0.02%（mid / ground），结论相同。
- **量法坑**：不隐藏降水、只用带雨时间中位数帧时，mid 仍会有 ~0.8–0.9% 的 dark > 35 残差（终态构建 `lens-look3.json` mid 0.785%、波 F-C 首测 `f-lens4.log` mid 0.853%、把钳位试到 0.20 的带雨复跑 `f-lensg.log` mid 0.832% —— 钳位改成 0.20 也压不掉它；R2 纯加色版本同法也测到 0.878%，波 F-R1 所报 0.93% 同源）—— 那是雨丝运动的残差、不是水珠压暗。判「水珠发黑」必须隐藏降水，或改用无降水帧对比；否则会把雨丝噪声记到水珠账上。
- 撤回后终态复跑（`lens-look3.cjs` / `g-lens.log`，rain 预设、11 帧逐像素中位数、`DARK_CLAMP 0.30`）：变化（|Δ| > 8 灰阶）far **3.52%** / mid **3.68%** / ground **5.08%** / 仰 24° **5.99%** / 俯 20° **5.53%**；变亮 > +8 对变暗 > −8 为 **2.7 / 2.7 / 7.1 / 5.7 / 13.6 倍**（全面占优，整体偏亮 = 集光）；dark > 20 为 0.72% / 0.92% / 0.46% / 0.52% / 0.13%；整幅均值差（开 − 关）+0.34 / +0.37 / +0.76 / +0.93 / +1.15；零 GPU / page / console 错。与波 F-C 首测（变化 3.83 / 3.93 / 5.16 / 6.46 / 5.94%、dark > 20 0.25–0.98%）同量级 —— 镜头雨滴代码逐字节相同的两次测（波 F-C 构建 / 波 G 构建）相差零点几个百分点，属运行间波动。
- 若把 `DARK_CLAMP` 放到 0.20：带雨复跑（`f-lensg.log`）远眺水珠存在感（变化像素占比）读到 3.60%，比波 F-C 首测（`f-lens4.log`，0.30）的 3.83% 低 0.23 个百分点、离 3.5% 阈值只差 0.10 个百分点；但同为 0.30 的两次读数是 3.83% / 3.52%（`f-lens4.log` / 终态复跑 `g-lens.log`，两次本身相差 0.31），0.20 的 3.60% 落在这两次之间 —— 这 0.23 的降幅没有超出 0.30 自身的读数波动，不能算 0.20 的收益或代价；撤回的硬依据是「真压暗本来几乎为 0，放到 0.20 没有收益」；风险侧（远眺水珠变稀、离 3.5% 阈值余量变薄）只是辅助理由 → 撤回、保持 0.30。

- **文档口径**：波 G 终态 = G1（「体积云」⑦、「闪电本体」④、验证配方节与「波 G · 打磨」）+ G2-R2（闪电联动 / 构造示例 / 整屏叠层 `LIGHTNING_INTENSITY_VOLUME_CLOUD = 0.045`；0.18 为波 F 终态值，0.07 为波 G-R1 一轮值、只在钉住 rng 的手动采样下达标，均属沿革）+ G3 撤回（镜头雨滴常数不变，只补量法证据）。波 F 条目与各节出现的 0.18 / 0.07（G-R1 一轮值）/ 70 m / 420 m / 3.6 / 10 段 / 4 分支等旧值均为沿革。测试条数与全量回归以主会话 vitest / tsc 输出为准；逐值对账由 `.omc/tmp/weather-fix-r1/verify-d.cjs`（含 `vd-g.cjs` / `vd-gm.cjs`）与 `.omc/tmp/w2-wire-check/doc-check.cjs` 钉住。


## 11. 色彩域契约与已知残留

**口径（统一线性 HDR，材质与色彩 PBR 改造 W1）**

- **HDR 开启且 `toneMapping !== 'none'`**（`scene.postProcess.enabled`）：场景颜色 RT（rgba16float）是
  **线性、可 >1** 的值；显示编码（曲线 + gamma 1/2.2）只在 `ToneMappingPass` 发生一次。
  - 引擎侧写入方已全部转线性：Lighting（地表 / lit / unlit）、Transparent（WBOIT / 压顶）、Overlay（标注）、
    Background / Splat（早已按目标格式转换）；AtmosphereSky / Cloud / OceanFFT 本来就是线性。
  - 特效 `execute(encoder, target, time, targetFormat)` 的 `target` 因此也是**线性值**：叠加型特效（additive /
    自发光叠加）在线性域相加是正确做法；不透明覆盖或自带「颜色」参数的特效若按显示色写，会在
    线性域里显得偏亮（见下表「残留」）。
- **`toneMapping === 'none'`**（调试直通）与 **LDR**（`postProcess.enabled === false`）：场景目标是交换链，
  各写入方输出**显示域**、不做任何转换——与引入前逐字节相同（零回归）。
- 判据单一来源：`Scene.render()` 里 `outputLinear = postProcess.enabled && toneMapping !== 'none'`，
  经 `LightingPass.setHdrOutput(hdr, outputLinear)` / `TransparentPass.setOutputLinear` /
  `OverlayPass.setOutputLinear` 逐帧同步；Background / Splat 用同源判据 `setToneMapped`。
- 调用 `setTargetFormat('rgba16float')` 的自定义特效只跟随了目标格式，**不**代表它已把输出转线性——新特效
  请按上面的判据自行选择是否线性化，或按显示色语义设计并接受 HDR 下偏亮。

**已知残留（W1 不修，W2 统一评估）**

| 项 | 现状 | 影响 |
|---|---|---|
| 多数内置特效（OceanFFT 之外的 Weather / DynamicWall / CircleScan / FogEffect / LightningEffect / UnderwaterFog / 传感器后期等） | 输出仍是显示域 / 经验系数，未按 `outputLinear` 转换（例外：`WeatherSystem` 驱动的 `FogEffect` 能见度模式已按线性域给雾色、W5 的太阳内散射 / 朝阳辉光同样按线性辐射给 `(tint + sunColor·k·4π·phase)·a`，见上文天气系统节；W6 `LightningBolt` 与 W7 `LensDroplets`（波 F-C 起为同域差值纯加色，仍在线性 HDR 目标上做加法）输出亦为线性 HDR；波 F-E1 `VolumetricFog`（线性辐射率 / 米注入 + 线性合成）亦为线性 HDR） | HDR 页（当前实际启用 `postProcess` 的 4 个示例）打开这些特效时观感与原 LDR 页有差异；LDR 页不受影响 |
| 96 页海洋折射采样源 `scene.sceneColorHistory` | `_sceneColorRT` 的整帧拷贝在 HDR 下变为**线性**值 | OceanFFT 折射混合按旧显示域口径写；属「必须接受的画面变化」之一，需真机复核（见 `pbr.md` 已知限制） |
| 精确 sRGB EOTF vs gamma 1/2.2 | 引擎 PBR 解码 / 线性化 / `ToneMapping` 统一用 `pow(c, 2.2)` / `pow(c, 1/2.2)` | 与严格 sRGB 曲线在暗部差 ≤ 1–2/255，全链一致即可闭合 |
| 局部光对 PBR 像素 | W1 沿用 Blinn-Phong（`LOCAL_LIGHT_WGSL_MODULE` 被多份测试钉文本） | 点 / 聚光 / 矩形光在 PBR 模型上不是 GGX 高光，W2 处理 |
| 3D 高斯泼溅、粒子等与 HDR 曲线 | Splat 已按目标格式转线性；粒子叠加颜色仍为经验值 | HDR 页需逐页标定 |
| 雷声听感（波 F-A） | 电平已做离线渲染量化审计（直击雷 peak −0.90 dBFS、最坏混音 −0.48 dBFS 零削波、25/25 检查 PASS）；音色 / 雷雨平衡的**听感未经人耳验证** | AI 只能客观量化、不能替人耳判断；需用户亲自试听 `.omc/tmp/weather-f/audio/out/*.wav` |
| 云内放电通道（波 F-D 引入、波 G1 锐化终态） | **解析折线近似**（6 条分支 × 18 段的「光线–折线最近距离」高斯：细丝核心 42 m + 窄电离晕 280 m × 0.28 / 核心增益 10.5 / 软上限 4.8 / ION 0.30），**不是物理火花 / 流注模拟**；分叉形状只由落点哈希决定（同落点同形），不随时间演化，只在 `boltDrive` 包络上亮灭；细丝经低分辨率时域累积后仍非 1 px 发丝（源码注释口径：8° / 24° 投影 FWHM ≈ 10–16 px），近景不如真实闪电细锐；波 G1 已把 8° 的「宽软光带」读感消掉（扫描线有脊行 15/29 → 26/28 = 93%、双脊行 2/29 → 14/28 = 50%），属**观感锐化**而非物理模拟 | 8° 远眺 1× 原图即见细亮蓝白锯齿分叉通道（26/28 有 ≥1 条脊、14/28 有 ≥2 条脊、共 47 条），24° 31/31 与 29/31（共 97 条）；两机位 ≥250 灰阶像素 0%；近看仍不如真实闪电细锐 |
| 自然雷击整屏叠层（波 G2） | 体积云宿主自建闪电的整屏叠层收到 `LIGHTNING_INTENSITY_VOLUME_CLOUD = 0.045`（波 G2-R2 终值；沿革 0.18 → 一轮 0.07 → R2 0.045）；自然不打桩路径主会话两轮 23 击 Δsky +26.01 / Δmid +2.19 / Δgnd +17.15、云 ÷ 地 1.516（单帧 1.399–1.631、0/23 < 1.2）≥ 1.2；首帧下半带仍有 +17 左右增量（0.18 时为 +42），属整屏闪白的预期观感而非缺陷；旧 `CloudLayer` 分支仍 0.85（不接云内照亮，保持原样） | 叠层全关归因 Δgnd 仅 +1.79；G-R1 一轮的 0.07 只在钉住 rng 的手动采样下达标（1.25–1.26），自然路径仅 1.176（23 击、13 击单帧 < 1.2）已被 R2 取代；0.045 是同时满足「自然路径云 ÷ 地 ≥ 1.2 且单帧全部 ≥ 1.2 有余量」并保留整屏闪电存在感的档位（0.06 单帧最低 1.158、0.05 主会话单帧最低 1.201 压线） |
| 镜头雨滴压暗口径（波 G3 撤回） | `LENS_DROPLET_DARK_CLAMP` 维持 0.30（试过 0.20 后撤回，源码与波 F-C 终态逐字节相同）；带雨时间中位数帧上 mid 仍有 ~0.8–0.9% 的 dark > 35 像素，是雨丝运动的残差而不是水珠压暗 | 隐藏降水后水珠开 − 关的真压暗（dark > 35）far 0% / mid 0.007% / ground 0% / 仰 24° 0% / 俯 20° 0%（dark > 20 全档 ≤ 0.014%；dark > 8 最高 0.27% @ 仰 24° 且全是 8–20 灰阶小差值）；判「发黑」必须隐藏降水；0.20 没有收益（隐藏降水帧 `nr-c20-*` 同法真压暗 dark > 35 最高 0.008%），带雨复跑 `f-lensg.log` 远眺水珠存在感只读到 3.60%（0.30 两次为 3.83% / 3.52%，阈值 3.5% 余量过薄） |
| froxel 体积雾（波 F-E1） | ① 纯加色叠加在现有屏幕空间雾（`FogEffect`）之上、不替换它；`extinction: 'on'`（预乘消光）形态已实现但未接入天气（手动同开 = 双重雾）。② 注入端只有太阳单散射 + Chapman 透过率 + 高度指数密度 + 3D 噪声，**不采样阴影贴图** → 没有树 / 建筑遮挡投出的真正光柱（crepuscular shafts）。③ 无时域重投影（合成端只有 IG 抖动 + 时间相位）→ 强前向峰近看有轻微颗粒；网格固定 160×90×32，超宽 / 高分屏偏粗。④ 缺省关、仅 `high` 档、需显式开启 | 实际观感 = 朝太阳方向的前向散射辉光 + 高度雾幕 + 流动薄纱；默认零开销（不 new / 不 add / 不调用） |
