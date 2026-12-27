import { Context } from '../renderer/Context';
import { Camera } from '../scene/Camera';
import type { Scene } from '../scene/Scene';
import type { IPass } from '../scene/passes/IPass';
import { WEATHER_SHADER, weatherShaderSoftParticles } from '../shaders/WeatherShader';
import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { enuBasisFromNormalizedEcef } from './WeatherMath';

/**
 * Weather - camera-anchored rain / snow (T3.5, aligns EV-Globe EV_Rain / EV_Snow).
 *
 * Implementation: a static per-instance seed point cloud animated entirely in
 * the vertex shader (`p = boxOrigin + mod(seed*boxSize + velocity*t, boxSize)`).
 * The volume is a camera-space box translated every frame to
 * `camPos + forward * depth/2`, so rain/snow follow the camera without any
 * CPU per-particle work.  Occlusion is the GPU depth test against the G-Buffer
 * depth (particles behind terrain are never rasterised).
 *
 * - rain : 1 instance = 1 elongated screen-facing quad along the fall velocity
 *          (length = speed * 0.06 s), additive blend, alpha 0.35
 * - snow : 1 instance = 1 soft round billboard with sinusoidal sway,
 *          standard alpha blend, alpha 0.8
 *
 * All sizes are given in metres and converted to the engine's normalised ECEF
 * space (1 unit = {@link Camera.EARTH_SCALE} metres) internally.
 *
 * Usage:
 * ```ts
 * const weather = new Weather(viewer.context, { type: 'rain', intensity: 0.6, scene: viewer.scene });
 * weather.setCamera(viewer.camera);
 * // depth view is re-fetched from scene.gbufferPass every frame (resize-safe);
 * // without a scene, provide it manually: weather.setDepthView(...), re-set on resize.
 * viewer.scene.effects.add(weather); // show = true
 * weather.setIntensity(0.3);         // density 0..1
 * weather.show = false;              // stop
 * weather.destroy();
 * ```
 *
 * W1 可选升级（都不调用 = 旧行为逐位不变；`WeatherSystem` 内部会调用）：
 * - {@link Weather.setColor}：粒子颜色改由 uniform 传入（缺省 = 旧常量色），可随天光明暗；
 * - {@link Weather.setWind}：风是世界固定的（ENU，「吹向」方位 + 米/秒），每帧用相机位置的局部东北天基
 *   换算到粒子盒局部轴；雨同时改为沿**大地法向**下落（不再沿相机 up，俯视相机时雨不会往镜头方向斜落）；
 * - {@link Weather.setNearFade}：离相机太近的粒子淡出（近地机位避免贴脸大团）。
 *
 * W4（波 C）可选升级（同样：都不调用 = 旧行为逐位不变；`WeatherSystem` 只用前两项）：
 * - `WeatherOptions.anchored`：世界空间锚定 + 连续密度。粒子盒仍跟着相机，但格位相位由世界坐标决定
 *   （`wmod(seed·size + wmod(相位 − 相机世界坐标, size), size)`，相位 = ∫v dt 的分数相位（W4-R2：不再用 速度·time ——
 *   阵风速度逐帧变，钉死 time 取证时粒子不会再漂），CPU 以 f64 每帧算好），相机平移时雨滴 /
 *   雪花留在世界原位；实例保留权重 `keep = clamp((intensity + 带宽/2 − hash·绘制比例)/带宽, 0, 1)` 乘进
 *   alpha（0 的整个 quad 裁掉）→ 强度连续变化时密度连续，没有 `round(maxCount·intensity)` 的跳数；
 *   低空俯视（原盒可见占比 < 阈值）时盒压缩为近地密集盒（`WEATHER_NEAR_GROUND_BOX`），见其注释；
 * - {@link Weather.setLighting}：受光色 `太阳色·sunScale·kSun + 天光 + 雾色·fogAmount`，太阳项带前向散射
 *   `pow(saturate(dot(viewDir, toSun)), 8)` 增亮（迎着太阳看雨丝发亮、背光不增）；不调用 = 旧 tint 常量路径；
 * - {@link Weather.setSoftParticles}：软粒子淡出（片元读 G-Buffer 深度，场景与粒子视距差 0.3–1.2 m 内淡出）——
 *   **显式 opt-in、缺省关，`WeatherSystem` 不启用**；独立绑定组（binding 0 uniform + binding 1 `texture_depth_2d`）
 *   与独立 WGSL 变体；`execute` 的通道本来就是只读深度附件（只写 `view` + `depthReadOnly: true`，不设 depthLoadOp /
 *   depthStoreOp），同一 pass 里把该深度附件作纹理采样符合 WebGPU 用法规则，不需要额外拷贝；BGL / 管线 / 绑定组都先过
 *   validation 作用域，校验不过自动退回硬件深度测试（不抛错）。
 */

export type WeatherType = 'rain' | 'snow';

/** Weather volume dimensions in metres, centred in front of the camera. */
export interface WeatherArea {
  /** Extent along the camera right axis. */
  width: number;
  /** Extent along the camera up axis. */
  height: number;
  /** Extent along the camera forward axis. */
  depth: number;
}

export interface WeatherOptions {
  /** Precipitation kind. */
  type: WeatherType;
  /** Density 0..1; instance count = intensity * maxCount. Default 1. */
  intensity?: number;
  /** Volume size in metres. Default 800 x 600 x 800 (width/height/depth). */
  area?: Partial<WeatherArea>;
  /**
   * Visual size multiplier for streak length / thickness / flake size.
   * 1 = physically scaled (rain streak = 9 m/s * 0.06 s = 0.54 m); the
   * default engine near plane is far larger than real rain, so demos usually
   * raise this.  Default 1.
   */
  sizeScale?: number;
  /**
   * 实例上限（intensity = 1 时的粒子数）。缺省雨 20000 / 雪 8000。
   * W2-F7：传了本选项（天气系统路径：雨 / 雪实例上限由调用方给）即同时开启增强观感：
   * 雨 alpha 0.35→0.34，雨丝改为屏幕空间定尺（增强路径 `view.w = 1`）：线宽 1.25 px × 线长 30–64 px @720p
   * （随分辨率 ×clamp(view.y/720, 0.75, 2.5)；长度与粗细解耦，粗细不再随 sizeScale 世界尺寸放大），
   * 每实例再随机：长度 ×0.75–1.25、alpha ×0.70–1.00；雪 alpha 0.8→0.9、强风（≥ 9 m/s）时雪花沿水平风向拉成吹雪条带。
   * 不传 → 全部沿用旧常量与旧 WGSL 路径（12 / 90 页逐位不变）。
   */
  maxCount?: number;
  /**
   * W4：世界空间锚定 + 连续密度（缺省 false = 旧路径逐位不变）。
   * - true：粒子盒仍跟着相机，但每粒子的格位相位由**世界坐标**决定（世界固定的盒轴 = 首帧相机的水平右 / 大地法向 /
   *   水平前），相机平移时雨滴 / 雪花留在世界原位，转头时下落方向不随相机转；
   * - 实例数不再 `round(maxCount·intensity)` 跳变，而是每实例按哈希名次与强度做软阈值（保留权重 0..1 乘进 alpha）：
   *   强度连续变化时密度连续；期望粒子数仍 = maxCount·intensity；
   * - 需要每帧 `setCamera`（取相机位置 / 朝向建世界锚定系）。参考系在首帧建立；相机飞出上百公里后可重建 Weather 重置。
   */
  anchored?: boolean;
  /** Horizontal wind drift in m/s. Default 2 (rain) / 0.8 (snow). */
  wind?: number;
  /**
   * Owning scene. When provided the G-Buffer depth view is re-fetched from
   * `scene.gbufferPass.getDepthView()` every frame, so canvas resize
   * (which destroys and recreates the G-Buffer textures) needs no manual
   * re-binding — same pattern as ParticleSystem.
   */
  scene?: Scene;
}

/** Fall speed, m/s. */
const RAIN_FALL_SPEED = 9.0;
const SNOW_FALL_SPEED = 1.5;
/** Streak duration, s: length = speed * 0.06. */
const RAIN_STREAK_SECONDS = 0.06;
/** Rain streak cross-section width, m (before sizeScale). */
const RAIN_THICKNESS_M = 0.06;
/** Snow flake diameter, m (before sizeScale). */
const SNOW_FLAKE_M = 0.1;
/** 世界尺度：雨丝长度（米，sizeScale = 1 时）= 9 m/s × 0.06 s = 0.54 m。 */
export const WEATHER_RAIN_STREAK_M = RAIN_FALL_SPEED * RAIN_STREAK_SECONDS;
/** 世界尺度：雪花直径（米，sizeScale = 1 时）。 */
export const WEATHER_SNOW_FLAKE_M = SNOW_FLAKE_M;
/** Snow sway amplitude, m (before sizeScale). */
const SNOW_SWAY_M = 3.0;
/** Straight alpha. */
const RAIN_ALPHA = 0.35;
const SNOW_ALPHA = 0.8;
/** W2-F7：传了 `maxCount` 的增强观感（天气系统路径）用的 alpha。
 * R4：增强雨改为屏幕空间定尺（见 WeatherShader vs_rain：线宽 1.25 px@720p × clamp(view.y/720, 0.75, 2.5)、
 * 线长 clamp(投影长度, 30, 64) px × (0.75–1.25 每实例随机)、alpha × (0.70–1.00 每实例随机)）→ 0.34
 *（R4 冒烟：0.40 + 30000 实例叠成斜纹墙 → alpha ×0.74、长度上限收窄、线宽收细，实例数由 WeatherSystem 同步降到 8000）。 */
const RAIN_ALPHA_ENHANCED = 0.34;
const SNOW_ALPHA_ENHANCED = 0.9;
/** W2-F7（R3）：增强路径雨丝粗细倍率上限（0.06 m × 3 = 0.18 m）。R4 起增强雨的像素宽度由着色器按
 * 屏幕空间定尺（RAIN_PX_WIDTH），本值只对旧路径 / 世界尺寸下界有意义。 */
const RAIN_THICKNESS_SCALE_CAP = 3.0;
/** W2-F7：暴雪吹雪条带的最低风速（m/s）与拉伸上限。 */
const SNOW_STREAK_MIN_WIND_MS = 9;
const SNOW_STREAK_MAX_STRETCH = 4;
/** Max instance count = intensity 1.0 densities (per spec). */
const RAIN_MAX_COUNT = 20000;
const SNOW_MAX_COUNT = 8000;
/** 缺省粒子颜色（线性 RGB；与 WGSL 旧常量 RAIN_COLOR / SNOW_COLOR 同值，经 uniform 下发）。 */
const RAIN_COLOR: readonly [number, number, number] = [0.62, 0.72, 0.88];
const SNOW_COLOR: readonly [number, number, number] = [0.95, 0.97, 1.00];

/** WeatherParams uniform: mat4x4 + 24 x vec4 = 384 bytes（W1 末尾追加 tint + wind；W2-F7 末尾追加 look；W2-R4 末尾追加 view；
 * W4（波 C）末尾追加 lit / sky / sunDir / drift / anchorX / anchorY / anchorZ / proj —— 前 256 B 偏移逐位不动，旧路径新槽每帧显式写 0）。 */
export const WEATHER_PARAMS_FLOATS = 96;
const PARAMS_FLOATS = WEATHER_PARAMS_FLOATS;
const PARAMS_BYTES = PARAMS_FLOATS * 4;
/** uniform 浮点槽位（与 WeatherShader.ts 的 WeatherParams 偏移表同步）。 */
const SLOT_STYLE = 44;      // 176 B：elementSize, alpha, nearFadeStart, nearFadeEnd
const SLOT_TINT = 48;       // 192 B：rgb 粒子颜色, w 风模式开关
const SLOT_WIND = 52;       // 208 B：盒局部轴速度 xyz, w = 锚定模式连续密度绘制比例（旧路径 0）
const SLOT_LOOK = 56;       // 224 B：x 雪吹条带拉伸倍数（1 = 关）yzw 水平风在盒局部轴的方向
const SLOT_VIEW = 60;       // 240 B：xy 视口像素尺寸 (W, H)，z 预留，w 屏幕空间雨丝开关（增强 = 1 / 旧路径 0）
const SLOT_LIT = 64;        // 256 B：xyz 太阳项颜色（线性 rgb = sunColor·sunScale·kSun），w 受光模式（1 = 开）
const SLOT_SKY = 68;        // 272 B：xyz 天光项颜色（ambient + fog·fogAmount），w 前向散射增益（0 = 关）
const SLOT_SUNDIR = 72;     // 288 B：xyz 指向太阳的单位方向（世界 / 归一化 ECEF），w 世界锚定 + 连续密度（1 = 开）
const SLOT_DRIFT = 76;      // 304 B：xyz 世界格漂移相位（盒轴 x/y/z，归一化单位），w 降水强度 0..1
const SLOT_ANCHOR = 80;     // 320 B 起 3 个 vec4：anchorX / anchorY / anchorZ = xyz 世界固定的盒轴，w 盒中心沿该轴相对相机的偏移
// 锚定盒轴约定（锚定模式下 wind.xyz / look.yzw 都沿这组轴）：x = 首帧相机水平右，y = 大地法向，z = 水平前。
const SLOT_PROJ = 92;       // 368 B：xy = 透视投影系数 A = far/(near−far)、B = far·near/(near−far)（软粒子反解视距用；仅软粒子模式写）

/**
 * W4 连续密度软阈值带宽（强度单位 0..1）：实例保留权重 `keep = clamp((intensity + 带宽/2 − 名次) / 带宽, 0, 1)`，
 * 名次 = 实例哈希 × 绘制比例。每帧绘制 `ceil(maxCount·min(1, intensity + 带宽))` 个实例 → 期望保留数 = maxCount·intensity。
 */
export const WEATHER_DENSITY_SOFT_BAND = 0.04;

/** W4 受光项标定：粒子颜色 = 太阳色·sunScale·kSun + 天光·1 + 雾色·fogAmount；太阳项再乘 (1 + kScatter·前向散射因子)。 */
const RAIN_LIT_SUN_K = 0.35;
const SNOW_LIT_SUN_K = 0.25;
/** W4 前向散射增益：迎着太阳看时太阳项最多放大 (1 + kScatter) 倍（雨丝发亮、雪花泛白光）；无太阳方向时该项为 0。 */
const RAIN_LIT_SCATTER = 3.0;
const SNOW_LIT_SCATTER = 1.5;
/** W4 受光各通道上限（线性 rgb；页面把灯设成 HDR 大值时粒子不至于烧成纯白）。 */
const WEATHER_LIT_COLOR_MAX = 4;
/** W4 受光倍率上限（sunScale）。 */
const WEATHER_LIT_SCALE_MAX = 4;

/** W4 {@link Weather.setLighting} 的入参：雨丝 / 雪花的受光量（线性 rgb；CPU 每帧按天气状态算好交给 Weather）。 */
export interface WeatherLighting {
  /** 太阳直射色（线性 rgb）。 */
  sunColor: readonly [number, number, number];
  /** 太阳直射倍率（天气压暗 × 闪电增益；0 = 无直射）。缺省按 1。 */
  sunScale?: number;
  /** 天空环境辐射（线性 rgb；已含天气的环境倍率）。 */
  ambient: readonly [number, number, number];
  /** 雾 / 空气光颜色（线性 rgb）。 */
  fog: readonly [number, number, number];
  /** 雾光占比 0..1。缺省 0。 */
  fogAmount?: number;
  /** 指向太阳的单位方向（世界 / 归一化 ECEF 系）；给了才有前向散射增亮，缺省不算。 */
  sunDir?: readonly [number, number, number];
}

/** 校验后的受光量（有限、钳过的拷贝；sunDir 已归一化，缺省为 null）。 */
interface ResolvedLighting {
  sunColor: [number, number, number];
  sunScale: number;
  ambient: [number, number, number];
  fog: [number, number, number];
  fogAmount: number;
  sunDir: [number, number, number] | null;
}

/** W4 世界锚定系：首帧相机处的正交单位基（归一化 ECEF）+ 建系时的相机位置（格位相位的世界原点）。 */
interface WeatherAnchor {
  origin: [number, number, number];
  /** [x 轴, y 轴, z 轴]，每个是归一化 ECEF 单位向量。 */
  axes: [[number, number, number], [number, number, number], [number, number, number]];
}

/**
 * W4-R2 近地密集盒常量（米 / 占比 / 秒；供 docs 与单测对账，改这里要同步 effects.md 与 CHANGELOG）。
 * 背景：锚定盒竖向位置 = 相机 + 前向·depth/2；低空俯视（C12：离地 12 m、俯角 −30°）时前向向下分量把盒心压到地面以下
 * 200 m，600 m 高的盒只有 ~12 m 在地面以上且都在相机下方 → 8000 实例里落在可见楔形内的期望不到 1 个（实测雨丝 0.004% 像素）。
 * 方案（纯 CPU uniform 布置，不改 WGSL / 布局 / 实例数）：雨、雪都保持世界锚定的分数相位不变，把盒按权重 w 压缩成近地密集盒：
 * 竖向 [地面+余量, 相机可见上界]，横向在顶射线落到地面且较近时收缩为边的水平K×落地距离 的方盒并前移；w 由 640 点确定性
 * 可见占比预测 + 二分自适应选出，使可见占比 ≈ visibleFraction（A60 原盒真值 0.086 的 ~70%；同一阈值判定与目标 ⇒ 跨阈值连续无密度台阶）。
 * 原盒预测可见占比 ≥ visibleFraction（A60 0.083 / ground 0.19 / mid 0.32）→ w = 0，uniform 与 W4 原盒相同（尺寸/盒心/实例数/受光色全不变）。
 * 权重另经 boxSmoothSec 指数平滑（dt ≤ 0 钉死 / 回退时保持），避免预测器样本进出视锥时盒形逐帧抖动。
 */
export const WEATHER_NEAR_GROUND_BOX = Object.freeze({
  /** 可见占比阈值（判定与压缩目标同值，雨）：原盒预测 ≥ 此值 → 不压缩；< 此值 → 压缩到预测 ≈ 此值。 */
  visibleFraction: 0.06,
  /**
   * 雪专用阈值（判定与目标同值）：雪是屏幕尺寸封顶的软绒毛（≤55 m 半径封顶 ≈12.5 px@720p），近地密集盒里每片面积是远景小雪的
   * ~10 倍量级 → 同 0.06 会白幕。波 H-R2：0.01 → 0.004（沿革：波 C R2 0.01 → 波 H-R1 试 0.006）。
   * 旧值 0.01 按「可见片数」估算（C12 约 96 片、覆盖 ≈2.5% ≈ 2× A60），但独立检查真机实测（自然帧 − 隐藏降水帧的像素覆盖）
   * 给出 C12 雪 9.80% ≈ A60 2.52% 的 3.9×、ground 3.62% 的 2.7×：近地软绒毛单片的屏幕面积大，片数估算法系统性低估了覆盖。
   * 预测器对阈值的响应是台阶式的（6 次二分 → w 只取 1/128 的奇数倍），C12（离地 12 m、俯角 −30°）主会话真机扫参（示例 144，
   * 单帧自然帧对隐藏降水帧 |ΔRGB| 均值 > 12 的像素占比；A60 原盒不随阈值变）：
   *   阈值 ≥ 0.0048 / 0.006 / 0.01 → w = 121/128、盒 126.4 × 43.8 × 126.4 m：雪 9.95%、暴风雪 15.57% → 波 H-R1 的 0.006 与 0.01 同盒，是空操作；
   *   0.0032–0.0046（终选 0.004 在平台中段）→ w = 117/128、盒 148.7 × 62.2 × 148.7 m、盒心 (0, −22.5, 55.6) m：雪 4.54%（≈ 砍半）、暴风雪 8.64%（≈ A60 3.96% 的 2.2×）；
   *   0.002–0.003（0.0025）→ 盒 170.9 × 80.6 × 170.9 m：雪 2.02%、暴风雪 3.97% ≈ A60 3.6% → 近地加密消失（过校正）；
   *   ≤ 0.0015（0.001）→ 盒 204.3 × 108.2 × 204.3 m：雪 2.18%、暴风雪 2.17%（更低于 A60）。
   * 所以取 0.004：覆盖约砍半、仍比 A60 远景密（雪 3.3× / 暴风雪 2.2×），且同盒平台宽 0.0014。
   * A60/far/ground/mid 雪原盒预测 ≥ 0.036 → 仍 w = 0 原盒（C6 远景/A60 雪相位分布不变）；终值以独立检查实测为准。
   */
  snowVisibleFraction: 0.004,
  /** 密集盒底离地余量（米）：不把粒子放到地面以下被深度剔除。 */
  floorMarginM: 0.35,
  /** 密集盒竖向最小高度（米）：贴地机位不退化。 */
  minBandM: 3.0,
  /** 密集盒水平边长（米）= horizontalK × 顶射线落地距离。 */
  horizontalK: 1.55,
  horizontalMinM: 40,
  /** 水平收缩门控：落地距离 / 原盒水平前向可达距离 ≤ low 全收缩，≥ high 不收缩（含顶射线在地平线以上的情况）。 */
  horizGateLow: 0.45,
  horizGateHigh: 0.80,
  /** 单帧最大步长（秒，相位积分与权重平滑共用）：time 钉死 / 回退不推进；切后台大跳只补 0.5 s。 */
  maxPhaseStepSec: 0.5,
  /** 压缩权重指数平滑时常数（秒）：w += (w目标 − w)·(1 − e^(−dt/τ))；w < 1e-3 吸附到精确 0（恢复原盒），w > 1−1e-4 吸附到 1。 */
  boxSmoothSec: 0.25,
  /** 二分迭代次数（w 分辨率 2^-6 ≈ 0.016）。 */
  bisectIterations: 6,
  /** 可见占比预测：R3 低差异样本数（640：A60/ground 误差 ≤4%，小占比 ≤23%）、NDC 边缘软过渡带宽（NDC 单位，≈720p 1.3 px）。 */
  predictSamples: 640,
  predictEdgeBand: 0.006,
});

/** W4-R2 锚定盒参数（米制；锚定盒轴 x=水平右 / y=大地法向 / z=水平前，相对首帧锚定系）。 */
export interface AnchoredBoxParams {
  /** 有效回绕周期 / 盒尺寸（米）。 */
  sx: number; sy: number; sz: number;
  /** 盒中心相对相机的偏移（米，锚定盒轴）。 */
  cx: number; cy: number; cz: number;
  /** 压缩权重 0..1（0 = 原 W4 盒逐位不变；1 = 完全近地密集盒）。 */
  weight: number;
  /** 诊断：原盒（w=0）预测可见占比。 */
  visibleFraction: number;
}

/** W4-R2 `resolveAnchoredBox` 入参。 */
export interface AnchoredBoxContext {
  areaW: number; areaH: number; areaD: number;
  /** 相机前向在锚定盒轴上的分量（单位向量）。 */
  fx: number; fy: number; fz: number;
  /** 相机离地高度（米）；null / 非有限 / ≤0 → 未知地形，不压缩。 */
  aglM: number | null;
  /** 纵向半视场角正切（= 1 / proj[5]）。 */
  tanHalfFovY: number;
  /** 预测器：给定压缩权重 w 返回可见占比估计 0..1（缺省 → 不压缩，只做原盒）。 */
  visibleFractionAt?: (w: number) => number;
  /** 可见占比阈值 / 目标覆盖（缺省 = WEATHER_NEAR_GROUND_BOX.visibleFraction 雨值；雪由调用方传 snowVisibleFraction）。 */
  visibleFraction?: number;
}

function smooth01(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** 给定压缩权重 w 的锚定盒几何（米）。w = 0（或地形未知）→ 原 W4 盒：尺寸 = area，盒心 = 前向·depth/2。 */
function anchoredBoxAtWeight(ctx: AnchoredBoxContext, w: number): { sx: number; sy: number; sz: number; cx: number; cy: number; cz: number } {
  const { areaW, areaH, areaD, fx, fy, fz } = ctx;
  const halfD = areaD * 0.5;
  const idCx = fx * halfD, idCy = fy * halfD, idCz = fz * halfD;
  const agl = ctx.aglM;
  if (!(w > 0) || agl === null || !Number.isFinite(agl) || agl <= 0) {
    return { sx: areaW, sy: areaH, sz: areaD, cx: idCx, cy: idCy, cz: idCz };
  }
  const C = WEATHER_NEAR_GROUND_BOX;
  const fh = Math.hypot(fx, fz);
  const pitch = Math.asin(Math.max(-1, Math.min(1, fy)));
  const hv = Math.atan(Math.max(ctx.tanHalfFovY, 0.01));
  const topElev = pitch + hv;
  const dReach0 = halfD * (1 + fh);
  const tanTop = topElev > 0 ? Math.min(Math.tan(Math.min(topElev, 1.3)), 8) : 0;
  const upReach = tanTop * dReach0;
  const lo0 = idCy - areaH * 0.5;
  const topBelow = topElev < -1e-4;
  const dVis = topBelow ? agl / (-Math.tan(topElev)) : Number.POSITIVE_INFINITY;
  const ratio = Number.isFinite(dVis) ? dVis / Math.max(dReach0, 1e-3) : Number.POSITIVE_INFINITY;
  const hGate = 1 - smooth01(C.horizGateLow, C.horizGateHigh, ratio);
  // 竖向：可见带 = [地面 + 余量, 顶射线可见上界]（顶射线在地平线以下时上界 = 相机高度 0 → 全在相机下方、地面以上）
  const loVis = -agl + C.floorMarginM;
  const hiVis = Math.max(0, upReach);
  const sVis = Math.max(hiVis - loVis, C.minBandM);
  const sy = areaH * (1 - w) + sVis * w;
  const lo = lo0 * (1 - w) + loVis * w;
  const cy = lo + sy * 0.5;
  // 横向：仅当顶射线落到地面且落地距离较近时才收缩（前移盒心到可见楔形上）；否则保持原横向尺寸与盒心
  const wh = w * hGate;
  const lVis = Math.min(Math.max(C.horizontalK * (Number.isFinite(dVis) ? dVis : 0), C.horizontalMinM), Math.max(areaW, areaD));
  const dirX = fh > 1e-4 ? fx / fh : 0, dirZ = fh > 1e-4 ? fz / fh : 0;
  const centre = 0.5 * (Number.isFinite(dVis) ? dVis : 0);
  return {
    sx: areaW * (1 - wh) + lVis * wh,
    sy,
    sz: areaD * (1 - wh) + lVis * wh,
    cx: idCx * (1 - wh) + centre * dirX * wh,
    cy,
    cz: idCz * (1 - wh) + centre * dirZ * wh,
  };
}

/**
 * W4-R2 近地密集盒决策（纯函数）：原盒【预测】可见占比 ≥ visibleFraction → 原盒（w=0，返回逐位 = 原 W4 盒）；
 * 否则二分压缩权重 w 使预测可见占比 ≈ visibleFraction（全压缩 w=1 仍不够 → w=1；判定与目标同值 ⇒ 边界连续）。
 * 预测单调性不保证：二分取「预测仍 < 阈值」的最大端与上界中点，预测器给 NaN/Infinity → 退回原盒。
 * 返回的是瞬时目标权重；逐帧平滑在 Weather.execute 内做（本函数无状态、可单测）。
 */
export function resolveAnchoredBox(ctx: AnchoredBoxContext): AnchoredBoxParams {
  const C = WEATHER_NEAR_GROUND_BOX;
  const predict = ctx.visibleFractionAt;
  const agl = ctx.aglM;
  const g0 = anchoredBoxAtWeight(ctx, 0);
  const identity: AnchoredBoxParams = { ...g0, weight: 0, visibleFraction: 0 };
  if (typeof predict !== 'function' || agl === null || !Number.isFinite(agl) || agl <= 0) return identity;
  const target = typeof ctx.visibleFraction === 'number' && Number.isFinite(ctx.visibleFraction) && ctx.visibleFraction > 0
    ? ctx.visibleFraction : C.visibleFraction;
  const p0 = predict(0);
  identity.visibleFraction = Number.isFinite(p0) ? p0 : 0;
  if (p0 !== p0 || !(p0 < target)) return identity;
  const p1 = predict(1);
  if (!Number.isFinite(p1)) return identity;
  let w: number;
  if (p1 <= target) {
    w = 1;
  } else {
    let lo = 0, hi = 1;
    for (let i = 0; i < C.bisectIterations; i++) {
      const mid = (lo + hi) * 0.5;
      if (predict(mid) < target) lo = mid; else hi = mid;
    }
    w = (lo + hi) * 0.5;
  }
  if (!(w > 0)) return identity;
  return { ...anchoredBoxAtWeight(ctx, w), weight: w, visibleFraction: identity.visibleFraction };
}

/** 可见占比预测用的确定性 R3 低差异样本（[0,1)³；与实例 seed 无关）。 */
const _ANCHOR_VIS_SAMPLES = ((): Float32Array => {
  const n = WEATHER_NEAR_GROUND_BOX.predictSamples;
  // R3 低差异序列的生成元 g = 1.22074408460575946…（x⁴ = x + 1 的实根）；写成最短可往返 f64 字面量（与旧字面量同一 f64，eslint no-loss-of-precision）。
  const g = 1.2207440846057596;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    out[i * 3] = (0.5 + (i + 1) / g) % 1;
    out[i * 3 + 1] = (0.5 + (i + 1) / (g * g)) % 1;
    out[i * 3 + 2] = (0.5 + (i + 1) / (g * g * g)) % 1;
  }
  return out;
})();
const _aglEcef = new Cartesian3();
const _aglCarto = new Cartographic();

/**
 * W4-R2 可见占比预测（纯函数）：把盒内 R3 样本投到当前相机（完整 viewProj + 相机位置，f32 世界坐标仅作统计估计），
 * 累加「在视锥内（NDC 软边）· 在地面以上（相机大地法向上 ≥ −agl）· 近距淡出权重」的平均值。
 * 作用：① 原盒（w=0）够密 → 不压缩；② 二分压缩权重 w 使可见占比 ≈ target；③ 防止压缩过头（过密）。
 */
function predictAnchoredVisible(
  box: { sx: number; sy: number; sz: number; cx: number; cy: number; cz: number },
  axX: readonly number[], axY: readonly number[], axZ: readonly number[],
  upGeo: readonly number[], aglM: number,
  viewProj: ArrayLike<number>, px: number, py: number, pz: number, m2u: number,
  nearFade: readonly [number, number],
): number {
  const n = _ANCHOR_VIS_SAMPLES.length / 3;
  const band = WEATHER_NEAR_GROUND_BOX.predictEdgeBand;
  const nearS = nearFade[0], nearE = nearFade[1];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const lx = _ANCHOR_VIS_SAMPLES[i * 3]! * box.sx - box.sx * 0.5 + box.cx;
    const ly = _ANCHOR_VIS_SAMPLES[i * 3 + 1]! * box.sy - box.sy * 0.5 + box.cy;
    const lz = _ANCHOR_VIS_SAMPLES[i * 3 + 2]! * box.sz - box.sz * 0.5 + box.cz;
    // 相机相对偏移（ECEF 米）
    const ex = axX[0]! * lx + axY[0]! * ly + axZ[0]! * lz;
    const ey = axX[1]! * lx + axY[1]! * ly + axZ[1]! * lz;
    const ez = axX[2]! * lx + axY[2]! * ly + axZ[2]! * lz;
    const up = ex * upGeo[0]! + ey * upGeo[1]! + ez * upGeo[2]!;
    if (aglM + up <= 0) continue;                       // 地面以下：被地形深度剔除
    const wx = px + ex * m2u, wy = py + ey * m2u, wz = pz + ez * m2u;
    const cw = viewProj[3]! * wx + viewProj[7]! * wy + viewProj[11]! * wz + viewProj[15]!;
    if (cw <= 1e-7) continue;                            // 相机后方 / 近平面上
    const nx = (viewProj[0]! * wx + viewProj[4]! * wy + viewProj[8]! * wz + viewProj[12]!) / cw;
    const ny = (viewProj[1]! * wx + viewProj[5]! * wy + viewProj[9]! * wz + viewProj[13]!) / cw;
    const nz = (viewProj[2]! * wx + viewProj[6]! * wy + viewProj[10]! * wz + viewProj[14]!) / cw;
    if (nz < 0 || nz > 1) continue;
    const fx2 = Math.min(1, Math.max(0, (1 - Math.abs(nx)) / band));
    const fy2 = Math.min(1, Math.max(0, (1 - Math.abs(ny)) / band));
    let keep = fx2 * fx2 * (3 - 2 * fx2) * fy2 * fy2 * (3 - 2 * fy2);
    if (keep <= 0) continue;
    if (nearE > nearS) {
      const dist = Math.hypot(ex, ey, ez);
      const t = Math.min(1, Math.max(0, (dist - nearS) / (nearE - nearS)));
      keep *= t * t * (3 - 2 * t);
    }
    sum += keep;
  }
  return sum / n;
}

/** Instance seed: vec4 (position seed xyz + phase w). */
const SEED_FLOATS = 4;

export class Weather implements IPass {
  readonly label: string;

  /** Visibility switch consumed by EffectManager. */
  show = true;

  private readonly _context: Context;
  private readonly _type: WeatherType;
  private readonly _areaM: WeatherArea;
  private readonly _sizeScale: number;
  private readonly _windMs: number;
  private readonly _maxCount: number;
  /** W2-F7：构造时传了 `maxCount` → 增强观感（亮丝 alpha / 吹雪条带）；缺省 false = 旧路径逐位不变。 */
  private readonly _enhanced: boolean;

  private _intensity: number;
  private readonly _scene: Scene | null;
  private _camera: Camera | null = null;
  private _depthView: GPUTextureView | null = null;
  /** W1：粒子颜色（线性 RGB）；缺省 = 旧常量色。 */
  private _tint: [number, number, number];
  /** W1：世界风（ENU「吹向」方位 + 米/秒）；null = 未调用 setWind（旧相机轴常量风）。 */
  private _worldWind: { dirDeg: number; speedMs: number } | null = null;
  /** W1：近距淡出区间（米；[0, 0] = 关）。 */
  private _nearFadeM: readonly [number, number] = [0, 0];
  /** W4：世界锚定 + 连续密度（构造选项 anchored；缺省 false = 旧路径逐位不变）。 */
  private readonly _anchored: boolean;
  /** W4：受光量（setLighting 之后非 null；null = 旧 tint 常量路径）。 */
  private _lighting: ResolvedLighting | null = null;
  /**
   * W4 软粒子（显式 opt-in，缺省关）：`_softWanted` = 调用方要求开启；`_softActive` = 软 BGL / 管线 / 绑定组已通过
   * validation 作用域校验、真正在用（只有它才切到软变体管线；校验未过 / 失败 → 自动退回旧硬件深度测试）。
   */
  private _softWanted = false;
  private _softActive = false;
  /** 软粒子不可用的原因（诊断读数；null = 未失败）。 */
  private _softError: string | null = null;
  /** 软粒子绑定组当前对应的深度视图（G-Buffer 深度随 canvas resize 重建 → 视图换了就按新视图重建）。 */
  private _softDepthView: GPUTextureView | null = null;
  /** W4：世界锚定系（首帧锚定执行时建立；之后世界固定）。 */
  private _anchor: WeatherAnchor | null = null;
  /**
   * W4-R2：锚定模式的分数相位（每轴 ∈ [0,1)）= ∫v dt 按当前有效周期折算的分数部分（锚定盒轴 x/y/z）。
   * 每帧只按 v·dt / S 增量推进（dt = time − 上一帧 time，≤0 不推进）→ ① 位置按真实速度积分（阵风不再被 time 放大、不会
   * 在钉死 time 时因阵风每帧漂移）；② 周期 S 自适应变化时相位分数连续 → 粒子随盒缩放平滑滑动，不整体重排。
   */
  private readonly _phaseFrac: [number, number, number] = [0, 0, 0];
  /** W4-R2：上一帧 execute 的 time（null = 尚未建立）；time 不变 / 回退 → 不推进相位（pinned-time 取证可得到严格静止帧）。 */
  private _phaseLastTime: number | null = null;
  /** W4-R2：近地密集盒当前（已平滑）压缩权重 0..1；首帧直接取目标值，之后按 dt 指数平滑（dt ≤ 0 保持），<1e-4 吸附到 0（原盒）。 */
  private _boxW = 0;
  private _boxWInit = false;

  private readonly _paramsBuffer: GPUBuffer;
  private readonly _seedBuffer: GPUBuffer;
  private readonly _quadBuffer: GPUBuffer;
  /** 旧布局（单 binding 0 uniform）：始终可用 —— 未开软粒子 / 软粒子校验未通过 / 被关闭时都用它（零回归基线）。 */
  private readonly _legacyBgl: GPUBindGroupLayout;
  private readonly _legacyBindGroup: GPUBindGroup;
  /** 旧布局管线（setTargetFormat 按新目标格式重建）。 */
  private _legacyPipeline: GPURenderPipeline;
  /** 软粒子布局（binding 0 uniform + binding 1 texture_depth_2d）：只有 setSoftParticles(true) 且校验通过后非 null。 */
  private _softBgl: GPUBindGroupLayout | null = null;
  private _softPipeline: GPURenderPipeline | null = null;
  private _softBindGroup: GPUBindGroup | null = null;
  /** 软粒子校验在途标记：`_softEpoch` = 激活代号（每次重新激活 +1，旧代号的异步结果作废）；`_softBgPendingView` = 正在建绑定组的深度视图。 */
  private _softEpoch = 0;
  private _softBgPendingView: GPUTextureView | null = null;
  /** T5 真 HDR：场景目标格式（null = 未下发跟随 preferredFormat 旧行为）；setTargetFormat 会重建旧管线（软粒子已启用时一并重验）。 */
  private _targetFormat: GPUTextureFormat | null = null;

  private readonly _params = new Float32Array(PARAMS_FLOATS);
  private _warnedNoDepth = false;
  private _warnedSoft = false;
  private _destroyed = false;

  constructor(context: Context, options: WeatherOptions) {
    if (!context.initialized) {
      throw new Error('Weather: Context.initialize() must complete first.');
    }

    this._context   = context;
    this._type      = options.type;
    this._intensity = clamp01(options.intensity ?? 1.0);
    this._areaM = {
      width:  options.area?.width  ?? 800,
      height: options.area?.height ?? 600,
      depth:  options.area?.depth  ?? 800,
    };
    this._sizeScale = Math.max(options.sizeScale ?? 1.0, 0.01);
    this._windMs    = options.wind ?? (this._type === 'rain' ? 2.0 : 0.8);
    const countCap = options.maxCount;
    this._enhanced = countCap !== undefined;
    this._maxCount  = typeof countCap === 'number' && Number.isFinite(countCap) && countCap >= 1
      ? Math.floor(countCap)
      : (this._type === 'rain' ? RAIN_MAX_COUNT : SNOW_MAX_COUNT);
    this._anchored  = options.anchored === true;
    this._scene     = options.scene ?? null;
    this._tint      = this._type === 'rain' ? [...RAIN_COLOR] : [...SNOW_COLOR];
    this.label      = `Weather(${this._type})`;

    if (!Number.isFinite(this._areaM.width) || this._areaM.width  <= 0 ||
        !Number.isFinite(this._areaM.height) || this._areaM.height <= 0 ||
        !Number.isFinite(this._areaM.depth)  || this._areaM.depth  <= 0) {
      throw new Error('Weather: area width/height/depth must be positive metres.');
    }

    const device = context.device;

    // ── Uniform + geometry buffers ─────────────────────────────────────────
    this._paramsBuffer = device.createBuffer({
      label: `${this.label}.Params`,
      size: PARAMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Static seed cloud, pre-generated once; animation is shader-side only.
    this._seedBuffer = device.createBuffer({
      label: `${this.label}.Seeds`,
      size: this._maxCount * SEED_FLOATS * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    context.writeBuffer(this._seedBuffer, 0, this._createSeedData());

    // 4-vertex quad (triangle strip), corner in [-1,1].
    this._quadBuffer = device.createBuffer({
      label: `${this.label}.Quad`,
      size: 32,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    context.writeBuffer(
      this._quadBuffer, 0,
      new Float32Array([-1, -1,  1, -1,  -1, 1,  1, 1]),
    );

    // ── Render pipeline (instanced quads; blending by weather type) ────────
    this._legacyBgl = this._createBgl(false);
    this._legacyPipeline = this._buildRenderPipeline(false);
    this._legacyBindGroup = device.createBindGroup({
      label: `${this.label}.BG`,
      layout: this._legacyBgl,
      entries: [{ binding: 0, resource: { buffer: this._paramsBuffer } }],
    });
  }

  /** W4：绑定组布局 —— 旧模式只有 binding 0（uniform）；软粒子模式加 binding 1（G-Buffer 深度，片元只读采样）。 */
  private _createBgl(soft: boolean): GPUBindGroupLayout {
    const entries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    ];
    if (soft) {
      entries.push({ binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d', multisampled: false } });
    }
    return this._context.device.createBindGroupLayout({ label: soft ? `${this.label}.SoftBGL` : `${this.label}.BGL`, entries });
  }

  /**
   * W4-R2：相机离地高度（米）= 相机椭球高 − `scene.sampleTerrainHeight(相机经纬度)`（与 WeatherSystem 雾层取地形同一入口，
   * 这里只取相机正下方那一点）。没有 scene / 没有地形采样 / 读数非有限 / 相机在地面以下 → null（= 不启用近地密集盒）。
   * 每帧一次（仅锚定雨 / 雪调用），开销可忽略。
   */
  private _cameraAglM(px: number, py: number, pz: number): number | null {
    const scene = this._scene as unknown as { sampleTerrainHeight?: (lon: number, lat: number) => number } | null;
    if (!scene || typeof scene.sampleTerrainHeight !== 'function') return null;
    const scale = Camera.EARTH_SCALE;
    _aglEcef.x = px * scale; _aglEcef.y = py * scale; _aglEcef.z = pz * scale;
    const carto = Cartographic.fromCartesian(_aglEcef, _aglCarto);   // height 为归一化单位（米 ÷ EARTH_SCALE）
    if (!Number.isFinite(carto.height) || !Number.isFinite(carto.longitude) || !Number.isFinite(carto.latitude)) return null;
    const groundM = scene.sampleTerrainHeight(carto.longitude * 180 / Math.PI, carto.latitude * 180 / Math.PI);
    if (typeof groundM !== 'number' || !Number.isFinite(groundM)) return null;
    const agl = carto.height * scale - groundM;
    return Number.isFinite(agl) && agl > 0.05 ? agl : null;
  }

  /** Density 0..1 (instance count = intensity * maxCount). */
  get intensity(): number {
    return this._intensity;
  }

  /** Weather kind ('rain' | 'snow'). */
  get type(): WeatherType {
    return this._type;
  }

  /** W2-F7：实例上限（intensity = 1 时的粒子数；缺省雨 20000 / 雪 8000，或构造参数 maxCount）。 */
  get maxCount(): number {
    return this._maxCount;
  }

  setIntensity(v: number): void {
    this._intensity = clamp01(v);
  }

  /**
   * W1：粒子颜色（线性 RGB；下一帧生效）。缺省是旧常量色（雨 0.62/0.72/0.88、雪 0.95/0.97/1.00）。
   * 非有限通道回退当前值，负值钳 0；不切换风模式。
   */
  setColor(rgb: readonly [number, number, number]): void {
    for (let i = 0; i < 3; i++) {
      const c = rgb[i];
      if (typeof c === 'number' && Number.isFinite(c)) this._tint[i] = c < 0 ? 0 : c;
    }
  }

  /** W4：是否世界锚定 + 连续密度模式（构造选项 `anchored`）。 */
  get anchored(): boolean {
    return this._anchored;
  }

  /** W4：当前是否受光模式（调用过 {@link setLighting} 且未传 null 清空）。 */
  get lit(): boolean {
    return this._lighting !== null;
  }

  /**
   * W4：软粒子淡出当前是否**真正启用**（显式 {@link setSoftParticles}(true) 且 BGL / 管线 / 绑定组已通过 WebGPU validation
   * 作用域校验）。缺省 false；校验未通过 / 失败时自动退回硬件深度测试并保持 false（原因见 {@link softError}）。
   */
  get softParticles(): boolean {
    return this._softActive;
  }

  /** W4：软粒子不可用的原因（最近一次校验失败信息；未失败 = null）。 */
  get softError(): string | null {
    return this._softError;
  }

  /**
   * W4：受光色（下一帧生效）。调用后粒子颜色由光照量算出（线性 rgb）：
   *   雨： `sunColor·sunScale·0.35 + ambient + fog·fogAmount`；雪：`sunColor·sunScale·0.25 + ambient + fog·fogAmount`；
   *   太阳项再乘前向散射增亮 `1 + kScatter·pow(saturate(dot(viewDir, toSun)), 8)`（雨 3.0 / 雪 1.5；无 sunDir 该项 0）。
   * 入参先整体校验再写入（抛错不改状态）：非对象抛 TypeError；颜色通道非有限 / 非 [r,g,b]、sunScale / fogAmount 非有限、
   * sunDir 非有限或零向量抛 RangeError。颜色钳 [0, 4]、sunScale 钳 [0, 4]、fogAmount 钳 [0, 1]、sunDir 归一化。
   * 传 `null` → 回到旧 `tint` 常量路径（`setColor` 设定的颜色）。不调用 = 旧路径逐位不变。
   */
  setLighting(light: WeatherLighting | null): void {
    if (light === null) {
      this._lighting = null;
      return;
    }
    if (!light || typeof light !== 'object') {
      throw new TypeError('Weather.setLighting: 需要 WeatherLighting 对象（或 null 回到旧 tint 路径）');
    }
    const sunColor = resolveLitRgb(light.sunColor, 'sunColor');
    const ambient = resolveLitRgb(light.ambient, 'ambient');
    const fog = resolveLitRgb(light.fog, 'fog');
    const sunScaleIn = light.sunScale ?? 1;
    const fogAmountIn = light.fogAmount ?? 0;
    if (typeof sunScaleIn !== 'number' || !Number.isFinite(sunScaleIn)) {
      throw new RangeError(`Weather.setLighting: sunScale 须为有限数，收到 ${String(light.sunScale)}`);
    }
    if (typeof fogAmountIn !== 'number' || !Number.isFinite(fogAmountIn)) {
      throw new RangeError(`Weather.setLighting: fogAmount 须为有限数，收到 ${String(light.fogAmount)}`);
    }
    let sunDir: [number, number, number] | null = null;
    if (light.sunDir !== undefined) {
      const d = light.sunDir;
      if (!Array.isArray(d) || d.length < 3) throw new RangeError('Weather.setLighting: sunDir 须为 [x, y, z]');
      for (let i = 0; i < 3; i++) {
        if (typeof d[i] !== 'number' || !Number.isFinite(d[i])) throw new RangeError('Weather.setLighting: sunDir 通道须为有限数');
      }
      const len = Math.hypot(d[0], d[1], d[2]);
      if (!(len > 1e-9)) throw new RangeError('Weather.setLighting: sunDir 不能是零向量');
      sunDir = [d[0] / len, d[1] / len, d[2] / len];
    }
    this._lighting = {
      sunColor, ambient, fog, sunDir,
      sunScale: Math.min(Math.max(sunScaleIn, 0), WEATHER_LIT_SCALE_MAX),
      fogAmount: Math.min(Math.max(fogAmountIn, 0), 1),
    };
  }

  /**
   * W4：软粒子淡出 —— **显式 opt-in，缺省关**（`WeatherSystem` 不调用；老页面零回归）。
   *
   * 开启条件（全部满足才真正启用，否则自动退回现有硬件深度测试、不抛错，`softParticles` 保持 false、`softError` 记原因）：
   * - `setSoftParticles(true)` 显式调用；`Weather.execute` 每帧提供 `setDepthView(view)`（或 scene 的 G-Buffer `getDepthView()`），
   *   该深度视图须是**可采样的 depth-only 2D 视图**（depth32float，TEXTURE_BINDING usage，非 multisampled），例如
   *   `scene.gbufferPass.getDepthView()`；手工传入不可采样的视图会在校验作用域里失败并自动回退。
   * - 渲染通道由 `Weather.execute` 自己创建，本来就是只读深度附件（`depthStencilAttachment: { view, depthReadOnly: true }`，
   *   不写深度、**不设 depthLoadOp / depthStoreOp** —— 规范要求只读时两者必须 undefined）→ 同一 pass 里把这张深度附件同时作
   *   `texture_depth_2d` 采样满足 WebGPU 对只读深度附件的用法规则（不需要 VegetationPass 式 depthCopy）。
   *   若日后有人改成可写深度附件，校验会失败并自动回退。
   *
   * 启用后的对象：独立 BGL（binding 0 uniform + binding 1 `texture_depth_2d` depth/FRAGMENT）、独立 WGSL 变体
   * `weatherShaderSoftParticles()`（`softDepthFade` 里 `textureLoad` 场景深度，按 `viewDist = B / (A + depth)` 反解线性视距，
   * 与粒子视距差 0.3–1.2 m 内淡入）、按投影系数（`proj` 槽）与深度视图身份重建的绑定组。旧布局（旧 BGL / 旧模块 / 旧管线）
   * 始终保留 —— 软粒子未启用、校验未通过或被关闭时一律用它。幂等；destroy 后 no-op。
   */
  setSoftParticles(enabled: boolean): void {
    const on = !!enabled;
    if (this._destroyed || on === this._softWanted) return;
    this._softWanted = on;
    this._softEpoch++;
    this._softActive = false;
    this._softBindGroup = null;
    this._softBgPendingView = null;
    this._softDepthView = null;
    this._softBgl = null;
    this._softPipeline = null;
    if (on) {
      this._softError = null;
      this._beginSoftActivation();
    }
  }

  /**
   * 在 validation 作用域内创建软 BGL + 软管线；作用域通过才启用（异步一拍后才 `_softActive = true`，此前 execute 继续用旧管线）。
   * 失败（视图 / 格式 / 布局不被接受，或异常）→ `_failSoft` 自动退回硬件深度测试并只警告一次。测试桩无错误作用域 API 时同步启用。
   */
  private _beginSoftActivation(): void {
    const device = this._context.device;
    const scoped = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    if (!scoped) {
      this._softBgl = this._createBgl(true);
      this._softPipeline = this._buildRenderPipeline(true);
      this._softActive = true;
      return;
    }
    device.pushErrorScope('validation');
    const epoch = ++this._softEpoch;
    let bgl: GPUBindGroupLayout | null = null;
    let pipe: GPURenderPipeline | null = null;
    let thrown: unknown = null;
    try {
      bgl = this._createBgl(true);
      this._softBgl = bgl;
      pipe = this._buildRenderPipeline(true);
    } catch (e) { thrown = e; }
    let popped: Promise<GPUError | null>;
    try { popped = device.popErrorScope(); } catch (e) { popped = Promise.resolve(null); thrown ??= e; }
    void popped.then((err: GPUError | null) => {
      // 期间被关闭 / 又重新激活（旧代号作废）→ 丢弃这批对象（不碰当前状态），保持旧管线
      if (this._destroyed || !this._softWanted || epoch !== this._softEpoch) return;
      if (err || thrown || bgl === null || pipe === null) {
        this._failSoft(err ? (err.message || String(err)) : String(thrown ?? 'soft pipeline rejected'));
        return;
      }
      this._softBgl = bgl;
      this._softPipeline = pipe;
      this._softActive = true;
    }, (reason: unknown) => {
      if (this._destroyed || !this._softWanted || epoch !== this._softEpoch) return;
      this._failSoft(String(reason));
    });
  }

  /** 软粒子不可用：退回旧布局（硬件深度测试），只 console.warn 一次，不抛错。 */
  private _failSoft(reason: string): void {
    this._softEpoch++;
    this._softActive = false;
    this._softWanted = false;
    this._softBgl = null;
    this._softPipeline = null;
    this._softBindGroup = null;
    this._softBgPendingView = null;
    this._softDepthView = null;
    this._softError = reason;
    if (!this._warnedSoft) {
      this._warnedSoft = true;
      console.warn(`${this.label}: soft particles unavailable (${reason}) - falling back to hardware depth test.`);
    }
  }

  /** 软粒子激活期间：按当前深度视图在 validation 作用域内建绑定组；通过前（或失败）该帧仍走旧硬件深度测试。 */
  private _ensureSoftBindGroup(depthView: GPUTextureView): void {
    if (this._softBindGroup !== null && this._softDepthView === depthView) return;      // 已有可用绑定组
    if (this._softBgPendingView === depthView) return;                                  // 同一视图的校验在途
    this._softDepthView = depthView;
    this._softBindGroup = null;
    const device = this._context.device;
    const bgl = this._softBgl;
    if (bgl === null) return;
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this._paramsBuffer } },
      { binding: 1, resource: depthView },
    ];
    if (typeof device.pushErrorScope !== 'function' || typeof device.popErrorScope !== 'function') {
      this._softBindGroup = device.createBindGroup({ label: `${this.label}.SoftBG`, layout: bgl, entries });
      return;
    }
    this._softBgPendingView = depthView;
    device.pushErrorScope('validation');
    let bg: GPUBindGroup | null = null;
    let thrown: unknown = null;
    try { bg = device.createBindGroup({ label: `${this.label}.SoftBG`, layout: bgl, entries }); } catch (e) { thrown = e; }
    let popped: Promise<GPUError | null>;
    try { popped = device.popErrorScope(); } catch (e) { popped = Promise.resolve(null); thrown ??= e; }
    const settle = (): void => { if (this._softBgPendingView === depthView) this._softBgPendingView = null; };
    void popped.then((err: GPUError | null) => {
      settle();
      // 期间被关闭 / 换了深度视图（resize）→ 这次结果作废（新视图会重新走一遍）
      if (this._destroyed || !this._softActive || this._softDepthView !== depthView) return;
      if (err || thrown || bg === null) {
        this._failSoft(err ? (err.message || String(err)) : String(thrown ?? 'soft bind group rejected'));
        return;
      }
      this._softBindGroup = bg;
    }, (reason: unknown) => {
      settle();
      if (this._destroyed || !this._softActive || this._softDepthView !== depthView) return;
      this._failSoft(String(reason));
    });
  }

  /**
   * W1：世界固定的风。`dirDeg` = 风吹向的方位角（0 = 北、顺时针），`speedMs` = 风速（米/秒）。
   * 调用后每帧 `execute` 用相机位置的局部东北天（ENU）基把风换算到粒子盒局部轴；雨的下落方向同时
   * 改为沿大地法向（相机位置归一化）。非有限值抛 RangeError（不改动状态）；负风速钳 0。
   * 未调用过 → 保持旧行为（盒局部 x/z 常量风、沿相机 up 下落）。
   */
  setWind(wind: { dirDeg: number; speedMs: number }): void {
    if (!wind || typeof wind !== 'object'
        || !Number.isFinite(wind.dirDeg) || !Number.isFinite(wind.speedMs)) {
      throw new RangeError(`Weather.setWind: dirDeg / speedMs 须为有限数，收到 ${wind && wind.dirDeg}, ${wind && wind.speedMs}`);
    }
    this._worldWind = { dirDeg: wind.dirDeg, speedMs: Math.max(0, wind.speedMs) };
  }

  /**
   * W1：近距淡出——粒子中心到相机的距离在 `[startM, endM]`（米）内由 0 淡入到 1，`startM` 以内全透明
   * （近地机位避免贴脸大团）。缺省 `[0, 0]` = 关。`endM ≤ startM` 或非有限值抛 RangeError（不改动状态）。
   */
  setNearFade(startM: number, endM: number): void {
    if (!Number.isFinite(startM) || !Number.isFinite(endM) || startM < 0 || endM <= startM) {
      throw new RangeError(`Weather.setNearFade: 须满足 0 ≤ startM < endM（米），收到 ${startM}, ${endM}`);
    }
    this._nearFadeM = [startM, endM];
  }

  /** Provide the camera the volume follows (required before execute). */
  setCamera(camera: Camera): void {
    this._camera = camera;
  }

  /**
   * Provide the G-Buffer depth view used for terrain occlusion.  Re-call after
   * canvas resize (the G-Buffer recreates its textures): e.g. every frame in a
   * `preRender` hook read `scene.gbufferPass.textures.depthView`.  Without a
   * depth view the draw is skipped (a one-time warning is logged).
   */
  setDepthView(view: GPUTextureView | null): void {
    this._depthView = view;
    if (view !== null) this._warnedNoDepth = false;
  }

  /**
   * T5 真 HDR: target format delivery (optional EffectManager protocol;
   * Scene.render calls it every frame with the current render target format).
   * On change the render pipeline is rebuilt (buffers / BGL / bind group are
   * format-independent and reused as-is); same format returns early (idempotent).
   * Call paths without this protocol keep the previous preferredFormat behavior.
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || format === (this._targetFormat ?? this._context.preferredFormat)) return;
    this._targetFormat = format;
    this._legacyPipeline = this._buildRenderPipeline(false);
    if (this._softWanted) {
      // 软粒子已显式开启 / 激活中：软管线按新格式重建并重新过 validation 作用域；完成前回退旧管线
      this._softActive = false;
      this._softBindGroup = null;
      this._softBgPendingView = null;
      this._softDepthView = null;
      this._softBgl = null;
      this._softPipeline = null;
      this._beginSoftActivation();
    }
  }

  /** IPass: GPU resources are built in the constructor; nothing to do. */
  prepare(): void {
    /* resources are created eagerly in the constructor */
  }

  /**
   * IPass: canvas resize (the G-Buffer already recreated its depth texture in
   * Scene.resize before this runs) — drop the cached depth view so a destroyed
   * view is never re-bound. With `scene` held, execute() re-fetches anyway.
   */
  resize(): void {
    this._depthView = null;
    this._softDepthView = null;
    this._softBindGroup = null;
    this._softBgPendingView = null;
  }

  /**
   * IPass: refresh camera-dependent uniforms and draw the instanced particles
   * composited over `target` (loadOp load), depth-tested against the G-Buffer.
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed || !this._camera || !this.show) return;

    // W4 连续密度（anchored）：画 ceil(maxCount·min(1, intensity + 带宽)) 个实例，未保留的实例在顶点着色器里按
    // 软阈值裁掉（keep = 0 → quad 裁到屏外）→ 强度连续变化时密度连续。非锚定 / intensity = 0：旧 round 公式（逐位不变）。
    const count = this._anchored && this._intensity > 0
      ? Math.min(this._maxCount, Math.ceil(this._maxCount * Math.min(1, this._intensity + WEATHER_DENSITY_SOFT_BAND)))
      : Math.round(this._maxCount * this._intensity);
    if (count <= 0) return;

    const cam = this._camera;
    // Accessing viewProjectionMatrix flushes lazy camera matrix updates.
    const viewProj = cam.viewProjectionMatrix.values;

    // ── Camera basis (normalised ECEF) ─────────────────────────────────────
    const px = cam.position.x, py = cam.position.y, pz = cam.position.z;
    let fx = cam.direction.x, fy = cam.direction.y, fz = cam.direction.z;
    let fm = Math.hypot(fx, fy, fz);
    if (fm < 1e-12) { fx = 0; fy = 0; fz = -1; fm = 1; }
    fx /= fm; fy /= fm; fz /= fm;

    let rx = fy * cam.up.z - fz * cam.up.y;  // cross(forward, up)
    let ry = fz * cam.up.x - fx * cam.up.z;
    let rz = fx * cam.up.y - fy * cam.up.x;
    let rm = Math.hypot(rx, ry, rz);
    if (rm < 1e-12) { rx = 1; ry = 0; rz = 0; rm = 1; } // degenerate: nadir + parallel up
    rx /= rm; ry /= rm; rz /= rm;

    const ux = ry * fz - rz * fy;            // cross(right, forward)
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    // ── Box in front of the camera ─────────────────────────────────────────
    const m2u = 1.0 / Camera.EARTH_SCALE;
    const bw = this._areaM.width  * m2u;
    const bh = this._areaM.height * m2u;
    const bd = this._areaM.depth  * m2u;
    const halfDepth = bd * 0.5;
    const ox = px + fx * halfDepth;
    const oy = py + fy * halfDepth;
    const oz = pz + fz * halfDepth;

    // ── Motion / style, normalised units ───────────────────────────────────
    const isRain      = this._type === 'rain';
    const fallSpeed   = (isRain ? RAIN_FALL_SPEED : SNOW_FALL_SPEED) * m2u;
    const windSpeed   = this._windMs * m2u;
    const streakLen   = RAIN_FALL_SPEED * RAIN_STREAK_SECONDS * this._sizeScale * m2u;
    // W2-F7（R3）：增强路径把雨丝「粗细」与「长度」解耦 —— 长度 streakLen 仍 = 0.54×sizeScale
    // （scale 16 → 8.64 m）；粗细只按 min(sizeScale, 3.0) 放大（0.06×3 = 0.18 m，长宽比 48:1；
    // 720p 下 50 m≈4.0 px、100 m≈2.0 px、300 m≈0.66 px 宽，中景为细长斜线、远眺不糊成布）。
    // 旧路径（不传 maxCount）仍 × sizeScale，逐位不变；雪仍按 _sizeScale。
    const thickScale  = isRain && this._enhanced ? Math.min(this._sizeScale, RAIN_THICKNESS_SCALE_CAP) : this._sizeScale;
    const elementSize = (isRain ? RAIN_THICKNESS_M : SNOW_FLAKE_M) * thickScale * m2u;
    const swayAmp     = isRain ? 0.0 : SNOW_SWAY_M * this._sizeScale * m2u;
    // W2-F7：增强观感（传了 maxCount）才用新 alpha；缺省 = 旧常量 0.35 / 0.8。
    const alpha       = isRain
      ? (this._enhanced ? RAIN_ALPHA_ENHANCED : RAIN_ALPHA)
      : (this._enhanced ? SNOW_ALPHA_ENHANCED : SNOW_ALPHA);

    const u = this._params;
    u.set(viewProj, 0);
    u[16] = px; u[17] = py; u[18] = pz; u[19] = 0;
    u[20] = rx; u[21] = ry; u[22] = rz; u[23] = 0;
    u[24] = ux; u[25] = uy; u[26] = uz; u[27] = 0;
    u[28] = fx; u[29] = fy; u[30] = fz; u[31] = 0;
    u[32] = ox; u[33] = oy; u[34] = oz; u[35] = 0;
    u[36] = bw; u[37] = bh; u[38] = bd; u[39] = time;
    u[40] = fallSpeed; u[41] = swayAmp; u[42] = isRain ? streakLen : 0; u[43] = windSpeed;
    u[44] = elementSize; u[45] = alpha;
    // W1 —— 追加字段（都追加在既有 uniform 块末尾；缺省值时与旧版逐位相同）。
    // 近距淡出区间（归一化单位；未调用 setNearFade 时 [0, 0] → style.w == style.z → 着色器不进淡出分支）。
    u[SLOT_STYLE + 2] = this._nearFadeM[0] * m2u;
    u[SLOT_STYLE + 3] = this._nearFadeM[1] * m2u;
    // 粒子颜色（缺省 = 旧常量色，CPU 侧取值与 WGSL 旧字面量逐位相同）。
    u[SLOT_TINT] = this._tint[0]; u[SLOT_TINT + 1] = this._tint[1]; u[SLOT_TINT + 2] = this._tint[2];
    const ww = this._worldWind;
    // W2-F7：look = 雪吹条带拉伸倍数（1 = 关，旧路径）+ 水平风盒局部方向（yzw）。
    const look = { snowStretch: 1.0, dir: [0, 0, 0] };
    if (ww === null) {
      u[SLOT_TINT + 3] = 0; // 旧路径：相机轴常量风 + 沿相机 up 下落
      u[SLOT_WIND] = 0; u[SLOT_WIND + 1] = 0; u[SLOT_WIND + 2] = 0; u[SLOT_WIND + 3] = 0;
    } else {
      // W2-F7 暴雪吹雪条带：雪 + 增强观感 + 强风（≥ 9 m/s）：拉伸 2 → 4（风速 9 → 21 m/s 线性）。
      if (!isRain && this._enhanced && ww.speedMs >= SNOW_STREAK_MIN_WIND_MS) {
        const t = Math.min(Math.max((ww.speedMs - SNOW_STREAK_MIN_WIND_MS) / 12, 0), 1);
        look.snowStretch = 2 + (SNOW_STREAK_MAX_STRETCH - 2) * t;
      }
      // 世界风模式：风（吹向水平）+ 沿大地法向的下落，合成 ECEF 速度后再投到粒子盒局部轴（right, up, forward）。
      const enu = enuBasisFromNormalizedEcef(px, py, pz);
      const rad = ww.dirDeg * Math.PI / 180;
      const vE = ww.speedMs * Math.sin(rad) * m2u;   // 东向分量 m/s → 归一化/秒
      const vN = ww.speedMs * Math.cos(rad) * m2u;   // 北向分量
      const vU = -(isRain ? RAIN_FALL_SPEED : SNOW_FALL_SPEED) * m2u; // 沿大地法向的下落
      const wx = enu.east[0] * vE + enu.north[0] * vN + enu.up[0] * vU;
      const wy = enu.east[1] * vE + enu.north[1] * vN + enu.up[1] * vU;
      const wz = enu.east[2] * vE + enu.north[2] * vN + enu.up[2] * vU;
      u[SLOT_TINT + 3] = 1;
      u[43] = 0; // 旧标量风不参与（着色器走 wind 分支）
      u[SLOT_WIND] = wx * rx + wy * ry + wz * rz;
      u[SLOT_WIND + 1] = wx * ux + wy * uy + wz * uz;
      u[SLOT_WIND + 2] = wx * fx + wy * fy + wz * fz;
      u[SLOT_WIND + 3] = 0;
      // W2-F7 暴雪吹雪条带：雪 + 增强观感 + 强风（≥ 9 m/s）时，把雪花 quad 沿水平风向拉伸。
      if (look.snowStretch > 1) {
        // 水平风（去掉沿大地法向的下落分量）→ ECEF → 盒局部轴方向（right, up, forward）。
        const hx = enu.east[0] * vE + enu.north[0] * vN;
        const hy = enu.east[1] * vE + enu.north[1] * vN;
        const hz = enu.east[2] * vE + enu.north[2] * vN;
        let lx = hx * rx + hy * ry + hz * rz;
        let ly = hx * ux + hy * uy + hz * uz;
        let lz = hx * fx + hy * fy + hz * fz;
        const ll = Math.hypot(lx, ly, lz);
        if (ll > 1e-12) { lx /= ll; ly /= ll; lz /= ll; } else { lx = 0; ly = 0; lz = 0; }
        look.dir[0] = Number.isFinite(lx) ? lx : 0;
        look.dir[1] = Number.isFinite(ly) ? ly : 0;
        look.dir[2] = Number.isFinite(lz) ? lz : 0;
      }
    }
    u[SLOT_LOOK] = look.snowStretch;
    u[SLOT_LOOK + 1] = look.dir[0];
    u[SLOT_LOOK + 2] = look.dir[1];
    u[SLOT_LOOK + 3] = look.dir[2];
    // W2-R4：视口像素尺寸 + 屏幕空间雨丝开关 —— 只在增强路径（传了 maxCount）写非零；旧路径恒 0，
    // 着色器 view.w > 0.5 的分支不进 → 旧 vs_rain 逐位不变。非有限视口按 0（着色器有 1 px 下界兜底）。
    const vw = this._context.drawingBufferWidth, vh = this._context.drawingBufferHeight;
    u[SLOT_VIEW] = this._enhanced && isRain && Number.isFinite(vw) ? vw : 0;
    u[SLOT_VIEW + 1] = this._enhanced && isRain && Number.isFinite(vh) ? vh : 0;
    u[SLOT_VIEW + 2] = 0;
    u[SLOT_VIEW + 3] = this._enhanced && isRain ? 1 : 0;

    // ── W4（波 C）末尾追加槽 64..95：未开启的项每帧显式写 0（旧路径 0..63 逐位不变）──
    for (let i = SLOT_LIT; i < PARAMS_FLOATS; i++) u[i] = 0;
    if (this._softWanted) {
      // W4 软粒子（已显式开启）：片元用 viewDist = B / (A + depth) 反解线性视距 → 要投影矩阵的 A = proj[10]、B = proj[14]。
      // 激活前的过渡帧 / 校验失败后软模块不在用，这两个数不产生任何效果。
      const pm = cam.projectionMatrix.values;
      u[SLOT_PROJ] = pm[10]; u[SLOT_PROJ + 1] = pm[14];
    }
    const lit = this._lighting;
    if (lit !== null) {
      // 受光：lit = 太阳项（sunColor·sunScale·kSun；前向散射在 fs 里再乘 1 + sky.w·scatter）；sky = 天光 + 雾色·fogAmount。
      const sunK = lit.sunScale * (isRain ? RAIN_LIT_SUN_K : SNOW_LIT_SUN_K);
      u[SLOT_LIT]     = lit.sunColor[0] * sunK;
      u[SLOT_LIT + 1] = lit.sunColor[1] * sunK;
      u[SLOT_LIT + 2] = lit.sunColor[2] * sunK;
      u[SLOT_LIT + 3] = 1;
      const fa = lit.fogAmount;
      u[SLOT_SKY]     = lit.ambient[0] + lit.fog[0] * fa;
      u[SLOT_SKY + 1] = lit.ambient[1] + lit.fog[1] * fa;
      u[SLOT_SKY + 2] = lit.ambient[2] + lit.fog[2] * fa;
      u[SLOT_SKY + 3] = lit.sunDir === null ? 0 : (isRain ? RAIN_LIT_SCATTER : SNOW_LIT_SCATTER);
      if (lit.sunDir !== null) {
        u[SLOT_SUNDIR]     = lit.sunDir[0];
        u[SLOT_SUNDIR + 1] = lit.sunDir[1];
        u[SLOT_SUNDIR + 2] = lit.sunDir[2];
      }
    }
    if (this._anchored) {
      // ── W4 世界空间锚定 + 连续密度 ────────────────────────────────────────────
      // 锚定系：首帧相机的「水平右 / 大地法向 / 水平前」（归一化 ECEF 单位向量）。之后世界固定 —— 相机平移 / 转头都不改这组轴；
      // 粒子格位相位 = wmod(∫v dt − 相机世界坐标, 盒尺寸)，相机平移只改相位 → 粒子留在世界原位。
      let anchor = this._anchor;
      if (anchor === null) {
        const enu = enuBasisFromNormalizedEcef(px, py, pz);
        const upN = enu.up;
        // 前向 → 水平前（去掉沿大地法向的分量）；正俯视 / 仰视退化时用局部北向兜底。
        const fUp = fx * upN[0] + fy * upN[1] + fz * upN[2];
        let hx = fx - upN[0] * fUp, hy = fy - upN[1] * fUp, hz = fz - upN[2] * fUp;
        let hl = Math.hypot(hx, hy, hz);
        if (!(hl > 1e-6)) {
          const nn = enu.north;
          const nUp = nn[0] * upN[0] + nn[1] * upN[1] + nn[2] * upN[2];
          hx = nn[0] - upN[0] * nUp; hy = nn[1] - upN[1] * nUp; hz = nn[2] - upN[2] * nUp;
          hl = Math.hypot(hx, hy, hz);
        }
        if (hl > 1e-9) { hx /= hl; hy /= hl; hz /= hl; } else { hx = 0; hy = 1; hz = 0; }
        // x 轴（水平右）= cross(水平前, 大地法向)：与原相机基 right = cross(forward, up) 同手性 → 旧画面左右不镜像。
        const ax = hy * upN[2] - hz * upN[1];
        const ay = hz * upN[0] - hx * upN[2];
        const az = hx * upN[1] - hy * upN[0];
        anchor = { origin: [px, py, pz], axes: [[ax, ay, az], [upN[0], upN[1], upN[2]], [hx, hy, hz]] };
        this._anchor = anchor;
      }
      const axX = anchor.axes[0], axY = anchor.axes[1], axZ = anchor.axes[2];
      // 相机在锚定系里的位移（米；f64，相对建系原点）→ 投到锚定盒轴。
      const rM = Camera.EARTH_SCALE;
      const dcx = px - anchor.origin[0], dcy = py - anchor.origin[1], dcz = pz - anchor.origin[2];
      const camX = (dcx * axX[0] + dcy * axX[1] + dcz * axX[2]) * rM;
      const camY = (dcx * axY[0] + dcy * axY[1] + dcz * axY[2]) * rM;
      const camZ = (dcx * axZ[0] + dcy * axZ[1] + dcz * axZ[2]) * rM;
      // 粒子速度（米/秒，沿锚定盒轴 x/y/z）：世界风（ENU 吹向）+ 沿大地法向下落 → ECEF → 锚定盒轴；无 setWind 时沿用旧常量风（盒轴）。
      const fall = isRain ? RAIN_FALL_SPEED : SNOW_FALL_SPEED;
      let vX: number, vY: number, vZ: number;
      if (ww !== null) {
        const enu = enuBasisFromNormalizedEcef(px, py, pz);
        const rad = ww.dirDeg * Math.PI / 180;
        const vE = ww.speedMs * Math.sin(rad), vN = ww.speedMs * Math.cos(rad), vU = -fall;
        const wx = enu.east[0] * vE + enu.north[0] * vN + enu.up[0] * vU;
        const wy = enu.east[1] * vE + enu.north[1] * vN + enu.up[1] * vU;
        const wz = enu.east[2] * vE + enu.north[2] * vN + enu.up[2] * vU;
        vX = wx * axX[0] + wy * axX[1] + wz * axX[2];
        vY = wx * axY[0] + wy * axY[1] + wz * axY[2];
        vZ = wx * axZ[0] + wy * axZ[1] + wz * axZ[2];
      } else {
        vX = this._windMs; vY = -fall; vZ = this._windMs * 0.6;
      }
      // ── W4-R2 盒几何：原 W4 盒 / 近地密集盒（地形已知且原盒预测可见占比 < 阈值时按权重 w 压缩；阈值雨 0.06 / 雪 0.006（波 H-R1），地形未知 aglM=null → 原盒）──
      const boxCtx: AnchoredBoxContext = {
        areaW: this._areaM.width, areaH: this._areaM.height, areaD: this._areaM.depth,
        fx: fx * axX[0] + fy * axX[1] + fz * axX[2],
        fy: fx * axY[0] + fy * axY[1] + fz * axY[2],
        fz: fx * axZ[0] + fy * axZ[1] + fz * axZ[2],
        aglM: this._cameraAglM(px, py, pz),
        tanHalfFovY: 1 / Math.max(cam.projectionMatrix.values[5], 1e-3),
        visibleFraction: isRain ? WEATHER_NEAR_GROUND_BOX.visibleFraction : WEATHER_NEAR_GROUND_BOX.snowVisibleFraction,
      };
      if (boxCtx.aglM !== null) {
        const upGeo = enuBasisFromNormalizedEcef(px, py, pz).up;
        const aglM = boxCtx.aglM;
        boxCtx.visibleFractionAt = (w) => predictAnchoredVisible(
          anchoredBoxAtWeight(boxCtx, w), axX, axY, axZ, upGeo, aglM, viewProj, px, py, pz, m2u, this._nearFadeM,
        );
      }
      const plan = resolveAnchoredBox(boxCtx);
      // 共用步长 dt = time − 上一帧 time；≤ 0（钉死 / 回退 / 非有限）→ dt = 0：相位不推进、盒权重保持（pinned-time 取证得严格静止帧）。
      let dt = 0;
      if (Number.isFinite(time)) {
        const lastT = this._phaseLastTime;
        if (lastT !== null && time > lastT) dt = Math.min(time - lastT, WEATHER_NEAR_GROUND_BOX.maxPhaseStepSec);
        this._phaseLastTime = time;
      }
      // 压缩权重：首帧（或尚未初始化）直接取目标；之后按 dt 指数平滑 → 相机移动导致预测器样本进出时盒形连续变化，不逐帧跳盒。
      if (!this._boxWInit) { this._boxW = plan.weight; this._boxWInit = true; }
      else if (dt > 0) this._boxW += (plan.weight - this._boxW) * (1 - Math.exp(-dt / WEATHER_NEAR_GROUND_BOX.boxSmoothSec));
      let wEff = this._boxW;
      if (wEff < 1e-3) wEff = 0; else if (wEff > 1 - 1e-4) wEff = 1;
      // 生效盒：wEff = 0 → plan 的原盒（= 原 W4 盒）；否则按平滑后权重取几何。
      const box = wEff === plan.weight
        ? { sx: plan.sx, sy: plan.sy, sz: plan.sz, cx: plan.cx, cy: plan.cy, cz: plan.cz }
        : anchoredBoxAtWeight(boxCtx, wEff);
      // 相位推进：位置 = ∫v dt（阵风不再被 time 放大；周期取生效盒尺寸，S 变化时相位分数连续）。
      if (dt > 0) {
        this._phaseFrac[0] = wmod(this._phaseFrac[0] + vX * dt / box.sx, 1);
        this._phaseFrac[1] = wmod(this._phaseFrac[1] + vY * dt / box.sy, 1);
        this._phaseFrac[2] = wmod(this._phaseFrac[2] + vZ * dt / box.sz, 1);
      }
      const f0 = this._phaseFrac;
      // 漂移（米 → 归一化单位）：横向 = 分数相位·周期 − 相机位移（盒随相机、格位世界固定）；竖向带底 loY（相对相机）的
      // 世界坐标 O_y = camY + loY → 密集盒的格位锚在地面（相机升降粒子不动），原盒则随相机（与 W4 相同）。
      const loY = box.cy - box.sy * 0.5;
      const driftX = wmod(f0[0] * box.sx - camX, box.sx) * m2u;
      const driftY = wmod(f0[1] * box.sy - (camY + loY), box.sy) * m2u;
      const driftZ = wmod(f0[2] * box.sz - camZ, box.sz) * m2u;
      // 连续密度：绘制比例 drawFrac = min(1, intensity + 带宽)；CPU 画 ceil(maxCount·drawFrac) 个实例，其余由 VS 软阈值裁掉。
      const drawFrac = Math.min(1, this._intensity + WEATHER_DENSITY_SOFT_BAND);
      u[SLOT_SUNDIR + 3] = 1;
      u[SLOT_DRIFT] = driftX; u[SLOT_DRIFT + 1] = driftY; u[SLOT_DRIFT + 2] = driftZ; u[SLOT_DRIFT + 3] = this._intensity;
      // 盒尺寸 / 盒心（相对相机，投到锚定盒轴）；wEff = 0 时与 W4 原盒相同（尺寸沿用上面写的 area 尺寸）。
      if (wEff > 0) {
        u[36] = box.sx * m2u; u[37] = box.sy * m2u; u[38] = box.sz * m2u;
      }
      u[SLOT_ANCHOR]     = axX[0]; u[SLOT_ANCHOR + 1] = axX[1]; u[SLOT_ANCHOR + 2] = axX[2]; u[SLOT_ANCHOR + 3] = box.cx * m2u;
      u[SLOT_ANCHOR + 4] = axY[0]; u[SLOT_ANCHOR + 5] = axY[1]; u[SLOT_ANCHOR + 6] = axY[2]; u[SLOT_ANCHOR + 7] = box.cy * m2u;
      u[SLOT_ANCHOR + 8] = axZ[0]; u[SLOT_ANCHOR + 9] = axZ[1]; u[SLOT_ANCHOR + 10] = axZ[2]; u[SLOT_ANCHOR + 11] = box.cz * m2u;
      // 速度走 wind.xyz 分支（tint.w = 1）；锚定模式下 wind 即锚定盒轴分量，w = 绘制比例（连续密度用）。
      u[SLOT_TINT + 3] = 1;
      u[SLOT_WIND] = vX * m2u; u[SLOT_WIND + 1] = vY * m2u; u[SLOT_WIND + 2] = vZ * m2u; u[SLOT_WIND + 3] = drawFrac;
      u[43] = 0;
      // 相机相对投影：把 viewProj 的第 4 列（平移列，含 r15 = −f·eye）换成投影矩阵自己的第 4 列 col3(P) = (0, 0, B, 0)
      // （B = proj[14]）：viewProj_rel·[rel, 1] = P·[R·rel; 1]，与旧路径 P·V·[C + rel, 1] 数学相等，但全程只乘小数量级的
      // 相机相对偏移 rel → 没有 1.0 量级坐标的大数相消（f32 下 1 ULP ≈ 0.4–0.76 m）。
      const pm = cam.projectionMatrix.values;
      u[12] = 0; u[13] = 0; u[14] = pm[14]; u[15] = 0;
      // 吹雪条带方向（look.yzw）：水平风沿锚定盒轴（旧分支是相机盒轴）。
      if (look.snowStretch > 1 && ww !== null) {
        const enu = enuBasisFromNormalizedEcef(px, py, pz);
        const rad = ww.dirDeg * Math.PI / 180;
        const vE = ww.speedMs * Math.sin(rad), vN = ww.speedMs * Math.cos(rad);
        const wxh = enu.east[0] * vE + enu.north[0] * vN;
        const wyh = enu.east[1] * vE + enu.north[1] * vN;
        const wzh = enu.east[2] * vE + enu.north[2] * vN;
        let lx = wxh * axX[0] + wyh * axX[1] + wzh * axX[2];
        let ly = wxh * axY[0] + wyh * axY[1] + wzh * axY[2];
        let lz = wxh * axZ[0] + wyh * axZ[1] + wzh * axZ[2];
        const ll = Math.hypot(lx, ly, lz);
        if (ll > 1e-12) { lx /= ll; ly /= ll; lz /= ll; } else { lx = 0; ly = 0; lz = 0; }
        u[SLOT_LOOK + 1] = Number.isFinite(lx) ? lx : 0;
        u[SLOT_LOOK + 2] = Number.isFinite(ly) ? ly : 0;
        u[SLOT_LOOK + 3] = Number.isFinite(lz) ? lz : 0;
      }
    }
    this._context.writeBuffer(this._paramsBuffer, 0, u);

    // ── Draw (composite over the scene, depth-tested) ──────────────────────
    // Depth view is re-fetched every frame when a scene is held: the G-Buffer
    // destroys and recreates its textures on canvas resize, so a cached view
    // would go stale and invalidate the whole command buffer (same pattern as
    // ParticleSystem). Falls back to the setDepthView cache otherwise.
    const depthView = this._scene
      ? (this._scene.gbufferPass?.getDepthView() ?? null)
      : this._depthView;
    if (!depthView) {
      if (!this._warnedNoDepth) {
        this._warnedNoDepth = true;
        console.warn(`${this.label}: no depth view (scene or setDepthView) - skipping draw.`);
      }
      return;
    }

    // W4 软粒子（显式 opt-in；缺省 `_softActive = false` → 走下面的旧管线 / 旧绑定组）：激活后才有软绑定组（校验在途或失败时
    // 仍走旧硬件深度测试）。软绑定组绑定同一张深度视图（本 pass 的只读深度附件）到 binding 1，视图随 resize 重建时按身份重建。
    if (this._softActive) this._ensureSoftBindGroup(depthView);
    const useSoft = this._softActive && this._softPipeline !== null && this._softBindGroup !== null && this._softDepthView === depthView;
    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view:    target,
        loadOp:  'load',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthView,
        // Read-only: the G-Buffer depth was already written this frame (and
        // consumed read-only by the transparent pass); a writable re-use in
        // the same encoder would invalidate the whole command buffer.
        // W4 软粒子也依赖这一条：只读深度附件（depthReadOnly: true）才允许同 pass 作 texture_depth_2d 采样。
        // 规范硬约束：depthReadOnly 为 true 时 depthLoadOp / depthStoreOp 必须保持 undefined（写 loadOp 真机必报
        // validation error、整帧命令作废）→ 这里只写 view + depthReadOnly 两个字段，旧路径（波 A 起）与软粒子路径共用同一形状。
        depthReadOnly: true,
      },
    });
    pass.setPipeline(useSoft ? this._softPipeline! : this._legacyPipeline);
    pass.setVertexBuffer(0, this._quadBuffer);
    pass.setVertexBuffer(1, this._seedBuffer);
    pass.setBindGroup(0, useSoft ? this._softBindGroup! : this._legacyBindGroup);
    pass.draw(4, count);
    pass.end();
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._softWanted = false;
    this._softActive = false;
    this._softBgl = null;
    this._softPipeline = null;
    this._softBindGroup = null;
    this._softBgPendingView = null;
    this._softDepthView = null;
    this._paramsBuffer.destroy();
    this._seedBuffer.destroy();
    this._quadBuffer.destroy();
  }

  /**
   * Build the render pipeline: `soft = false` → 旧布局（`WEATHER_SHADER` + `_legacyBgl`，label 与 W4 之前一致，逐位不变）；
   * `soft = true` → 软粒子变体（`weatherShaderSoftParticles()` + `_softBgl`，多一条 binding 1）。目标格式取 `_targetFormat`，
   * 缺省跟随 preferredFormat。其余（顶点 / 片元入口、混合、只读深度测试）两种布局相同。
   */
  private _buildRenderPipeline(soft: boolean): GPURenderPipeline {
    const device = this._context.device;
    // W4：软粒子模式用独立变体（多一个 texture_depth_2d 绑定与 softDepthFade 深度读取体）；否则旧模块（逐字不变）。
    const module = this._context.createShaderModule(
      soft ? weatherShaderSoftParticles() : WEATHER_SHADER,
      soft ? `${this.label}.SoftModule` : `${this.label}.Module`,
    );
    const isRain = this._type === 'rain';
    return device.createRenderPipeline({
      label: soft ? `${this.label}.SoftPipeline` : `${this.label}.Pipeline`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [soft ? this._softBgl! : this._legacyBgl] }),
      vertex: {
        module,
        entryPoint: isRain ? 'vs_rain' : 'vs_snow',
        buffers: [
          {
            // Per-vertex quad corner.
            arrayStride: 8,
            stepMode: 'vertex',
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
          },
          {
            // Per-instance seed vec4.
            arrayStride: 16,
            stepMode: 'instance',
            attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
          },
        ],
      },
      fragment: {
        module,
        entryPoint: isRain ? 'fs_rain' : 'fs_snow',
        targets: [{
          format: this._targetFormat ?? this._context.preferredFormat,
          blend: isRain
            ? { // additive: pale streaks glow over the lit scene
                color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
                alpha: { srcFactor: 'one',       dstFactor: 'one', operation: 'add' },
              }
            : { // standard alpha for soft white flakes
                color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                alpha: { srcFactor: 'one',       dstFactor: 'one-minus-src-alpha', operation: 'add' },
              },
        }],
      },
      primitive: { topology: 'triangle-strip' },
      // Depth-test against the G-Buffer depth; never write it.
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'less',
      },
    });
  }

  /**
   * Per-instance seeds: xyz = uniform position seed in [0,1) per box axis,
   * w = random phase in [0,1) for the snow sway sin/cos.
   */
  private _createSeedData(): Float32Array<ArrayBuffer> {
    const data = new Float32Array(this._maxCount * SEED_FLOATS);
    for (let i = 0; i < data.length; i++) {
      data[i] = Math.random();
    }
    return data;
  }
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** W4：受光颜色通道净化 —— 必须是长度 ≥ 3 的数值数组，三通道有限，负值归 0、上限钳 WEATHER_LIT_COLOR_MAX。 */
function resolveLitRgb(v: unknown, name: string): [number, number, number] {
  if (!Array.isArray(v) || v.length < 3) throw new RangeError(`Weather.setLighting: ${name} 须为 [r, g, b]`);
  for (let i = 0; i < 3; i++) {
    if (typeof v[i] !== 'number' || !Number.isFinite(v[i])) throw new RangeError(`Weather.setLighting: ${name} 通道须为有限数`);
  }
  const c = (x: number): number => (x < 0 ? 0 : x > WEATHER_LIT_COLOR_MAX ? WEATHER_LIT_COLOR_MAX : x);
  return [c(v[0] as number), c(v[1] as number), c(v[2] as number)];
}

/** W4：正模（与 WGSL wmod 同式；CPU 侧以 f64 算世界格漂移相位）。 */
function wmod(x: number, y: number): number {
  return x - y * Math.floor(x / y);
}

export default Weather;
