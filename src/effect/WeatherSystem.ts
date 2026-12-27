/**
 * WeatherSystem —— 统一天气驱动器（W1；纯 CPU 状态机，自己不建任何 GPU 管线/Pipeline）。
 *
 * 大白话：它拿着唯一一份「天气状态」（`WeatherState`），每帧把这份状态翻译成各个部件听得懂的旋钮：
 * 太阳灯亮几成、天光暗几成、云有多厚多黑、雾有多浓什么色、雨雪多大风往哪吹、闪电多久打一次、曝光补偿多少。
 * 切天气不是硬切，而是在 `transitionSec`（缺省 8 秒）内把整张表从旧值连续插到新值，所以所有部件一起连续变。
 * W2-R8 起云量是例外：它按「感知配速」`coverAtProgress`（{@link WEATHER_COVER_PACE}）推进 —— 稀疏积云段加快、
 * 云盖成形带（云量 0.64 → 0.90，体积云 deckW 从 0 升到 1 的地方）放慢，让画面变化速率在 8 s 里摊平；其余字段仍线性。
 *
 * 专业版：
 * - 构造时对场景做**基准快照**（`scene.lights[*]` 的 color / intensity / ambientIntensity、`sky.sunIntensity`、
 *   `scene.postProcess.exposure`、`cloud` 的 coverage / density / tintLow / tintHigh / windDeg / windSpeed / show），
 *   之后每帧只写「基准 × 状态倍率 / 状态值」，`destroy()` 逐项恢复基准并移除自建特效；
 * - 自建雨、雪两个 `Weather`（构造后同时存在，按 `rainIntensity` / `snowIntensity` 设强度，0 时 `show = false`）、
 *   一个 `LightningEffect`（仅 `lightningPerMin > 0` 时自动节拍；`flashLevel` 每帧联动太阳灯 / 天光 / 云色）、
 *   一个 `FogEffect`（能见度模式）；三者都 `scene.effects.add`。`fog: false` 不建雾；传现成 `FogEffect` 则复用
 *   （不重复 add），`destroy()` 时恢复它原来的模式与参数；
 * - 每帧 `update(dt)`（dt 钳到 ≤ 0.1 s）只做两件事：按时间推进插值（不按帧数），然后把当前态推给各部件；
 * - 分层：effect 层内部只依赖同层文件与 `scene` / `renderer` 的类型，不引 `dataSource`；观测数据 → 状态的映射
 *   在 `dataSource/RealtimeWeather.ts`（`weatherStateFromObservation`），页面拿到 `Partial<WeatherState>` 后调 `setState`。
 * - W2 体积云：`cloud` 选项同时接受 `CloudLayer` 与 `VolumetricClouds`。带 `setWeatherState` 方法的宿主走体积云分支
 *   （`_applyVolumeCloud`：`setWeatherState / setLighting / setLightningFlash`，风向直接给真北吹向原值；构造时用
 *   `stats()` 记基准，`destroy()` 恢复），旧 `CloudLayer` 分支（`setCoverage / setTint / setWind / setOvercast / setShow`
 *   与来向角换算）一行不改、行为逐位不变。
 * - W2-R2 雾的天空雾量联动：云是体积云宿主时，每帧在 `fog.setFogFields` 之后把雾的天空雾量仰角衰减 E0 收到
 *   {@link WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD} = 0.075 rad（≈ 4.3°）—— 让 3° 以上天空透出云的结构，≤ 2° 地平线带仍被雾盖住
 *   （保住地形–天空衔接）；旧 `CloudLayer` / 无云分支保持缺省 E0（10°，不调新 setter、命令流不变）；`destroy()` 恢复基准。
 * - W2-R3 远场霾色：体积云分支的 `setLighting` 还带 `hazeColor = this._fogCur.tint`（当前天气雾色，线性 rgb，与 FogEffect 同一个派生量；
 *   晴 = 晴空霾色、雷暴 = 中性暗灰；过渡 / 重定目标逐帧跟随；`destroy()` 写回构造时 `stats().hazeColor` 基准，读不到则不传）。
 * - W2-R5 体积云宿主的三处差异：自建闪电整屏强度 {@link LIGHTNING_INTENSITY_VOLUME_CLOUD} = 0.045（波 G2-R2 终值，旧分支 0.85）；灯光 / 天空的闪电脉冲
 *   × `VC_FLASH_PULSE_SCALE` 0.35（`setLightningFlash(flash)` 不缩放）；`setWeatherState` 过渡中带 `cloudTypeMix = { from, to, t }`
 *   （t = 连续过渡进度；稳态 / 同型不传；中途改目标从当前显示的混合续上）。旧 `CloudLayer` / 无云分支逐位不变。
 * - W2-R7 体积云宿主的闪电暗底余量：自建闪电的余辉 `afterglow` 0.30 → 0.24（`LIGHTNING_AFTERGLOW_SEC` 的体积云专用覆盖值
 *   `LIGHTNING_AFTERGLOW_SEC_VOLUME_CLOUD`）、双闪概率 0.20 → 0.15（`LIGHTNING_DOUBLE_CHANCE_VOLUME_CLOUD`）—— R2 实测雷暴 30 s
 *   暗底（flashLevel < 0.05）占比 82.3%、离 > 80% 判据只剩 2 个百分点（该窗 10 次上升脉冲 = 泊松偏高）；收紧后期望暗底 ≈ 88.5%。
 *   旧 `CloudLayer` 分支保持 W1 现值 0.30 / 0.20 不动；`attack 0.02 / decay 0.14` 两边相同。
 * - W2-R8 云量过渡「感知配速」：`update()` 里 `lerpWeatherState(from, target, p)` 之后只覆写 `cloudCover` =
 *   `coverAtProgress(from.cloudCover, target.cloudCover, p)`（`WeatherMath`：配速 w(c) 过云盖成形带放慢、稀疏段加快，
 *   沿 T(c) = ∫w 等距推进再逆变回去）。其余字段（暗度 / 雨雪 / 雾 / 光 / 风 / 闪电 / 曝光）仍按 p 线性；`lerpWeatherState`
 *   本身不动；p = 1 / 立即生效分支仍是目标的逐位拷贝；中途改目标时 `_from` 是当前插值态 → 云量连续、无跳变。
 * - W4（波 C）降水粒子：自建雨 / 雪以 `anchored: true` 构造（世界空间锚定 + 连续密度，粒子不贴镜头、强度过渡不跳数）；软粒子淡出
 *   **缺省关、本系统不启用**（仅当显式传 `softParticles: true` 才 opt-in —— 见 `Weather.setSoftParticles` 的启用条件与自动回退）；
 *   每帧 `_applyPrecip` 按当前状态算受光量交给 `Weather.setLighting`：
 *   太阳项 = 首盏灯颜色 ×（当前灯强 / 基准灯强）、天光项 = 粒子基色（雨偏冷蓝 / 雪近白）× ambientScale、雾光项 = 状态
 *   fogColor × 0.25，太阳方向 = −lights[0].direction（雨丝前向散射用）→ 晴亮、阴灰、雷暴暗蓝、雪亮白；闪电时随灯一起变亮。
 *   雨 → 雪过渡时两个实例并存、强度各自线性（交叉淡变）。
 *
 * 用法：
 * ```ts
 * const weather = new WeatherSystem({ context: viewer.context, scene: viewer.scene, camera: viewer.camera, sky, cloud });
 * viewer.preRender = () => { const now = performance.now(); weather.update((now - last) / 1000); last = now; };
 * weather.setPreset('rain');                         // 8 s 平滑过渡
 * weather.setState({ windDirDeg: 90, gustMs: 4 }, { transitionSec: 3 });
 * weather.destroy();                                 // 恢复构造时的灯光 / 天空 / 云 / 曝光基准
 * ```
 */
import type { Context } from '../renderer/Context';
import type { Camera } from '../scene/Camera';
import type { Scene } from '../scene/Scene';
import type { DirectionalLight } from '../scene/DirectionalLight';
import { FogEffect, LightningEffect, type FogFlow, type FogScatter } from './WeatherFx';
import { LightningBolt, BOLT_DEFAULT_BOTTOM_M, type BoltCameraLike, type BoltTerrainHost } from './LightningBolt';
import { LensDroplets, lensDropletIntensity, lensCameraElevationDot, type LensDropletsCameraLike } from './LensDroplets';
import { VolumetricFog } from './VolumetricFog';
import { FROXEL_FOG_NOISE_MAX_AMP } from '../shaders/VolumetricFogShader';
import { Weather, WEATHER_SNOW_FLAKE_M, type WeatherArea, type WeatherLighting, type WeatherOptions } from './Weather';
import type { CloudLayer } from './CloudLayer';
import type { VolumetricClouds } from './VolumetricClouds';
import type { AtmosphereSky } from './AtmosphereSky';
import {
  enuBasisFromNormalizedEcef,
  FOG_VISIBILITY_ART_FACTOR,
  weatherFogHeightLayerM,
  weatherFogMist,
  weatherFogSigma,
  weatherFogTintFactor,
  coverAtProgress,
  WEATHER_FOG_ART_FACTOR,
  WEATHER_FOG_SKY_E0_RAD,
  WEATHER_FOG_TINT_END_M,
  WEATHER_FOG_VISIBILITY_REF_M,
  type WeightedFogField,
} from './WeatherMath';
export type { WeightedFogField as WeatherFogField } from './WeatherMath';
import {
  WEATHER_PRESETS,
  cloneWeatherState,
  isWeatherPresetName,
  lerpWeatherState,
  sanitizeWeatherState,
  type CloudType,
  type WeatherPresetName,
  type WeatherState,
} from './WeatherState';

/** `update(dt)` 每帧最多推进的秒数（切后台回来不让过渡 / 闪电补跳）。 */
export const WEATHER_MAX_DT_SEC = 0.1;
/** 缺省过渡时长（秒）。 */
export const WEATHER_DEFAULT_TRANSITION_SEC = 8;
/** 闪电瞬间混入太阳灯的闪光色（偏冷蓝白）。 */
const FLASH_COLOR: readonly [number, number, number] = [0.78, 0.86, 1.0];
/** 闪光联动增益：太阳直射 / 云色 / 天空各按 flashLevel 加成的幅度。 */
const FLASH_SUN_GAIN = 1.2;
const FLASH_CLOUD_GAIN = 0.8;
const FLASH_SKY_GAIN = 0.6;
/**
 * W1-R1-R2 晴天 `sunIntensity` 曲线：`base × (SKY_SUN_FLOOR + (1 − SKY_SUN_FLOOR)·sunScale^SKY_SUN_POWER) × (1 + flash·0.6)`。
 * sunScale = 1 → 1（晴不变）；低 sunScale（阴 / 雨 / 雷暴）比旧线性 0.25+0.75·sunScale 更暗（雷暴 0.14 → 系数
 * 0.195 对旧 0.3475），压暗雷暴露出的低层晴空亮蓝带，天空带亮度比 ≤0.55。
 */
const SKY_SUN_FLOOR = 0.12;
const SKY_SUN_POWER = 1.25;
/**
 * 云色随天光的下限：云 tint = base × (1 − 0.6·cloudDarkness) × (CLOUD_AMBIENT_FLOOR + (1 − floor)·ambientScale)。
 * 任务书原式只有第一项（雷暴云色仍剩 46%，在 HDR + ACES 链上偏亮）；置 1 即回到任务书原式。
 */
const CLOUD_AMBIENT_FLOOR = 0.2;
/**
 * W1-R1（F2 云色）：雷暴云底更暗更冷 —— `tintLow` 额外乘 `mix(1.0, 0.72, darkness)`，并以
 * `darkness × 0.35` 的权重把色相向青灰冷色 (0.78, 0.84, 1.0) 偏一点（两者都乘在同一个 k·extra 上，
 * 不抬亮）。`darkness = 0` 时两项分别为 1 与 0 → 旧公式逐位不变。
 */
const CLOUD_LOW_DARK_MIN = 0.72;
const CLOUD_LOW_COLD_MIX = 0.35;
const CLOUD_LOW_COLD: readonly [number, number, number] = [0.78, 0.84, 1.0];
/** 粒子强度低于此值不画（show = false）。 */
const PRECIP_SHOW_MIN = 0.004;
/**
 * W2：没有接天空（`sky` 未给）时喂给体积云的太阳强度缺省值 —— 与示例 144 晴天 `AtmosphereSky.sunIntensity = 5.5`
 * 同量纲（线性 HDR 辐射），让体积云不依赖天空也能按晴天基准自发光。
 */
const SUN_FALLBACK = 5.5;
/**
 * W2：喂给体积云的光照上界（与 `VolumetricClouds.setLighting` 的校验上界 1e6 一致）。天空 / 灯是页面可随意改写的
 * 对象，坏读数（NaN / 负值 / 超上界）在这里收进合法域 —— 宿主对非法值抛 RangeError，不能让一帧的坏读数打断天气更新。
 */
const VC_LIGHT_MAX = 1e6;
/**
 * W2-R2：云是体积云宿主（`VolumetricClouds`，带 `setWeatherState`）时，本系统给雾规定的「天空雾量仰角衰减 E0」
 * （弧度）≈ 4.30°（缺省 `WEATHER_FOG_SKY_E0_RAD` = 10°）。着色器雾量
 * `veil(elev) = skyVeil − skyAttenB·0.75·(1 − e^{−elev/E0})`，非浓雾区 skyAttenB = skyVeil → `skyVeil·(0.25 + 0.75·e^{−elev/E0})`：
 * 雷暴 skyVeil 0.80 —— 0° 0.800 / 1° 0.675 / 2° 0.577 / 3° 0.499 / 5° 0.387 / 8° 0.293
 * （缺省 E0 时 0.800 / 0.743 / 0.691 / 0.644 / 0.564 / 0.470：远眺机位可见的 0–8° 天空被糊成灰幕，体积云的明暗结构出不来）。
 * 收紧后地平线带（≤ 2°）仍被雾盖住（保住 W1 的地形–天空衔接），3° 以上让云透出来。旧 `CloudLayer` 分支保持缺省 E0
 * （W1 R5 PASS 的观感零回归）。雾 / 暴雪（mist = 1）没有仰角衰减，E0 对它们无影响。
 */
export const WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD = 0.075;
/** 粒子受光底色（线性 rgb；= Weather 的缺省色，W4 起作「天光色」基色 × ambientScale）。 */
const RAIN_TINT: readonly [number, number, number] = [0.62, 0.72, 0.88];
const SNOW_TINT: readonly [number, number, number] = [0.95, 0.97, 1.0];
/**
 * W4：雨雪受光色里的雾光占比（`雾色·fogAmount`，雾色 = 状态 `fogColor`：晴亮蓝 / 阴灰 / 雷暴暗蓝 / 雪亮白）——
 * 给雨丝 / 雪花一点随天气走的空气光色偏（雨 ≈ 旧亮度、雷暴比旧暗约 25–30%、晴更亮、雪更白）。光照各通道上限同 Weather。
 */
const PRECIP_FOG_LIGHT = 0.25;
const PRECIP_LIGHT_MAX = 4;
/** 晴空雾色缺省（线性 RGB；地平线天色。页面可用 `hazeColor` 覆盖成自己天空的地平线色）。 */
const DEFAULT_HAZE_COLOR: readonly [number, number, number] = [0.62, 0.72, 0.86];
/** 缺省粒子尺寸倍率（W1-R1：雨 16 → 雨丝 8.6 m；雪 12 → 雪花 1.2 m）与实例上限。 */
const DEFAULT_RAIN_SIZE_SCALE = 16;
const DEFAULT_SNOW_SIZE_SCALE = 12;
const WEATHER_RAIN_MAX_COUNT = 8000;
const WEATHER_SNOW_MAX_COUNT = 16000;
/**
 * W4-R2：雨丝近距淡出区间（米，粒子中心到相机）。旧值 streakM×1.2..×4.0（rainScale 16 → 10.37→34.56 m）是 W2-R3 给
 * 「世界尺寸」雨丝防贴脸大条用的；R4 起增强雨为屏幕空间定尺 1.25 px 细线、近处不成板，且低空俯视机位（C12：离地 12 m、
 * 俯角 −30°）可见雨丝集中在相机前方 11–56 m，旧区间会把它们整屏压暗 → 收到只挡贴脸 1.2→4.0 m。雪仍用 flakeM×4..×14（未改）。
 */
export const WEATHER_RAIN_NEAR_FADE_M: readonly [number, number] = Object.freeze([1.2, 4.0] as const);
/** W2-R5：旧 `CloudLayer` / 无云分支的自建闪电整屏叠层强度（波 G2 起导出仅供 spec 钉值守卫；行为不变：0.85）。 */
export const LIGHTNING_INTENSITY = 0.85;
/**
 * W2-R5：云是体积云宿主（`VolumetricClouds`）时自建闪电的整屏叠层强度（旧 `CloudLayer` 分支仍是 0.85）。
 * 体积云自己有「云内照亮」（`setLightningFlash`），整屏再叠 0.85 会把云区与地面一起洗亮（真机：云区 +79~82/255、
 * 地面 +103~112/255，云 ÷ 地 ≈ 0.71–0.78，判据 > 1.2）→ 0.30（R5）；R5b 真机复测比值 1.01–1.10 仍不够，再收到 0.18，
 * 并配合灯光 / 天空脉冲压低（见 `_apply` 的 `VC_FLASH_PULSE_SCALE`）；云区 / 天空的抬升由云的闪电项承担。
 * 波 G（G2）再收到 0.07：波 F-R3 把云内照亮增益 `VC_BOLT_GAIN` 2.40 → 1.55（给细丝留对比度）后，云内照亮贡献从
 * R2 的 +58~+73 降到 +26.75，0.18 的整屏叠层反客为主 —— 真机归因（far / thunderstorm / strike ×5 峰值帧，flash-attr.cjs）
 * 整屏叠层全关 → Δsky +26.75 / Δgnd +1.8（下半带 +42 几乎全来自叠层；受光雨丝 / 湿面 / 相机灯只占 ~+1.8）。
 * 手动扫参（**钉住 rng 的手动 strike**，Δsky / Δgnd，云 ÷ 地判据 ≥ 1.2，沿用波 B R5/R5b）：0.18 → +32.4 / +42.2（0.77）、0.09 → +30.2 / +26.9（1.12）、
 * 0.08 → +28.8 / +24.7（1.17）、0.07 → +28.2 / +22.4（1.26）✓（显示域在暗地面上是非线性的，线性估算偏乐观 → 0.09 不到 1.2）。
 * 波 G2-R2：独立检查（round G-R1 FAIL · G2-a）指出 1.26 只对钉住 rng 的手动采样成立 —— 不打桩的自然雷击路径 0.07 两轮 23 击
 * Δsky +27.19 / Δgnd +23.13 = 1.176（13/23 单帧 < 1.2，单帧 1.056–1.288）；钉住 rng 手动 11 击 1.247（4/11 单帧 < 1.2）；
 * 合并 34 击 1.198 正压阈值 → 余量不够。自然路径扫参：0.065 → 1.282（7 击，最低 1.203）；0.06 → 1.342（9 击，2 帧 < 1.2，最低 1.158）；
 * 0.05 → 1.521（n=10，0/10 < 1.2，但单帧最低 1.201 压线）。
 * 读数出处：上面自然路径扫参 0.065 / 0.06 两档 = 独立检查方 G-R1 读数（`.omc/tmp/weather-check/wg/gn065.json` / `gn06.json`）；
 * 0.05 一行 = 主会话读数（`.omc/tmp/weather-check/we-main/gm05n.json`），独立检查方同参数读数 `wg/gn05.json` = 1.545、n=11、单帧最低 1.396。
 * 终值 0.045（自然路径两轮 n=23：Δsky +26.01 / Δmid +2.19 / Δgnd +17.15 ≈ 1.52；单帧 1.399–1.631，0/23 < 1.2；Δgnd 区间 15.83–18.79）
 * —— 兼顾「云 ÷ 地 ≥ 1.2 有余量」与「下半带 Δgnd ≥ +12 仍可见」（叠层全关时下半带仅 +1.8）。自然路径 = 不打桩、每击首张可捕获帧。
 * 终值独立复核（独立检查 G-R2，静默基线 4 轮共 45 击）：Δsky +27.076 / Δmid +2.100 / Δgnd +16.964 = 1.596，单帧 1.384–1.822，
 * 0/45 < 1.2；剔除闪电本体 1.670；钉 rng 手动 6 击 1.698。
 */
export const LIGHTNING_INTENSITY_VOLUME_CLOUD = 0.045;
/**
 * W2-R5：体积云宿主时灯光（首盏灯直射强度与向闪电色的插值）与天空 `sunIntensity` 闪电脉冲的整体缩放
 * （R5 0.5 → R5b 0.35：灯 1.2 → 0.42、天 0.6 → 0.21）—— 地面的闪亮主要来自这两处；传给云的
 * `setLightningFlash(flash)` 仍是原值（不缩放）。旧 `CloudLayer` 分支不乘（脉冲 = flash，逐位不变）。
 */
const VC_FLASH_PULSE_SCALE = 0.35;
/** 双闪概率（W1-R1 由 0.35 调到 0.20：与 afterglow 0.30 配合，暗底帧占比期望 ≈ 87%、>80% 判据留出泊松余量）。 */
const LIGHTNING_DOUBLE_CHANCE = 0.20;
/**
 * W1-R1：WeatherSystem 自建闪电的包络时间常数（类缺省 0.08 / 0.5 不动 → 旧页面零回归）。
 * 主击衰减 0.08 → 0.14（更厚实）；余辉 0.5 → 0.30：任务书初值 0.8 时单次 flashLevel ≥ 0.05 长达约 1.31 s，
 * 加双闪后 12 次/分（30 s 期望 6 次）暗帧占比只有 ~72%，达不到 >80% 判据，故按离线核算收紧到 0.30
 * （单次约 0.58 s，双闪 +0.30 s；期望暗帧 ≈ 87%）。
 */
const LIGHTNING_DECAY_SEC = 0.14;
const LIGHTNING_AFTERGLOW_SEC = 0.30;
/**
 * W2-R7：体积云宿主时自建闪电的余辉（`LIGHTNING_AFTERGLOW_SEC` 的体积云专用覆盖值；旧 `CloudLayer` 分支仍 0.30）。
 * R2 实测雷暴 30 s 暗底（flashLevel < 0.05）占比 82.3%，判据 > 80% 只剩 2 个百分点（该窗 10 次上升脉冲 = 泊松偏高）：
 * 主击后 flashLevel 最后一次 ≥ 0.05 的时刻随余辉前移（0.30 → 约 0.59 s；0.24 → 约 0.53 s），期望暗底占比 ≈ 87.0% → ≈ 88.5%。
 */
const LIGHTNING_AFTERGLOW_SEC_VOLUME_CLOUD = 0.24;
/** W2-R7：体积云宿主时自建闪电的双闪概率（`LIGHTNING_DOUBLE_CHANCE` 的体积云专用覆盖值；旧 `CloudLayer` 分支仍 0.20）—— 同上，暗底余量。 */
const LIGHTNING_DOUBLE_CHANCE_VOLUME_CLOUD = 0.15;

/** 地表材质态（湿 / 雪）限速逼近目标态：上升 / 回落速率（每秒）。 */
export const WEATHER_WET_RISE_PER_SEC = 0.15;
export const WEATHER_SNOW_RISE_PER_SEC = 0.15;
export const WEATHER_WET_FALL_PER_SEC = 0.025;
export const WEATHER_SNOW_FALL_PER_SEC = 0.010;

/**
 * 能见度模式雾量上限（按预设；越恶劣封顶越高）。
 * R2 调参：雾 0.95→0.84、雪 0.88→0.80（白墙 / 亮雾糊平；配合相对谷底高度层与下调的 σ）。
 * R3 调参：雷暴 0.86→0.92 —— 天空侧 horizon 有效雾量 = skyVeil(1.0) 与地形 cap 差 0.08（衔接判据内）；
 * 分层雾下地形远山 alpha 远低于 cap，地形侧无变化（仿真四项统计逐位相同）。
 */
const FOG_MAX_OPACITY: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0.80, partlyCloudy: 0.82, overcast: 0.84, drizzle: 0.85, rain: 0.86,
  heavyRain: 0.88, thunderstorm: 1.00, snow: 0.80, blizzard: 0.92, fog: 0.84,
};
/**
 * 能见度模式天空雾占比基准 skyVeil（地平线处；向上按仰角衰减 1/4，浓雾区取消衰减）。
 * R4 提分：雷暴 1.00→0.80 —— 1.0 时中高仰角也被雾色盖平成均匀暗灰幕（y40–195 行均色恒定），
 * 降到 0.80 后 8° 处雾罩 0.427（云底明暗纹理透出）；同时 maxOpacity 0.92→1.00 使 lift = 1.00−0.04−0.80 = 0.16，
 * 地平线有效雾量 0.96（0.5° 0.895、0.75° 0.881），配中性偏暖雾色仍把亮蓝带压到 b−r ≈ 9–11、亮度贴近云顶 ±5。
 */
const FOG_SKY_VEIL: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0.10, partlyCloudy: 0.25, overcast: 0.55, drizzle: 0.57, rain: 0.60,
  heavyRain: 0.62, thunderstorm: 0.80, snow: 0.62, blizzard: 0.68, fog: 0.90,
};
/**
 * 状态雾色（`fogColor × kf`）的按预设亮度系数：雷暴 0.60（配合 ambientScale 0.49：线性亮度 ≈ 0.112，显示 ≈ 72.5，
 * 与 R4 的 (71,73,78) 同亮，但经下面的中性化变成中性微暖灰）。
 */
const FOG_TINT_SCALE: Readonly<Record<WeatherPresetName, number>> = {
  clear: 1, partlyCloudy: 1, overcast: 1, drizzle: 1, rain: 1,
  heavyRain: 1, thunderstorm: 0.60, snow: 1, blizzard: 1, fog: 1,
};
/** 雷暴中性雾色的微偏暖通道系数（显示约 (73.6,72.5,71.2)，b−r ≈ −2.4）。 */
const STORM_TINT_WARM: readonly [number, number, number] = [1.02, 1.0, 0.96];
/**
 * 按预设把状态雾色中性化（R4 提分 · 雷暴 = 1）：取亮度灰 `lum = 0.2126r+0.7152g+0.0722b` 并微偏暖
 * `(1.02·lum, lum, 0.96·lum)` → 显示约 (73.6,72.5,71.2)、b−r ≈ −2.4（旧 (71,73,78) b−r +6.6）。地平线残余晴空偏蓝，
 * 中性略暖的雾色把带内 b−r 压到 ≤12；地形侧地平线下雾带也从蓝灰回到中性灰。
 */
const FOG_TINT_NEUTRAL: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 0, overcast: 0, drizzle: 0, rain: 0,
  heavyRain: 0, thunderstorm: 1, snow: 0, blizzard: 0, fog: 0,
};
/** 地平线衔接：天空侧近地平线雾量与地形侧 maxOpacity 的目标差（≤ 0.08 判据取 0.04 留余量）。 */
const FOG_HORIZON_GAP = 0.04;
/** 地平线抬升随 skyVeil 渐入的区间（晴 / 多云不抬升，阴雨雷暴雪雾在过渡中平滑抬起）。 */
const FOG_LIFT_VEIL_LO = 0.10;
const FOG_LIFT_VEIL_HI = 0.55;
/**
 * W5-D1：雾的太阳内散射增益 k（按预设；每帧透传给 `FogEffect.setScatter({ sunDir, sunColor, gain })` —— 线性辐射，
 * 雾色附加项 ≈ sunColor · k · 4π · phase(cosθ)（各向同性 1、前向峰 ≈ 7.6、后向 ≈ 0.78）。
 * 晴 `0` = **不启用**（`setScatter(null)`，旧输出逐位不变）；其余向朝阳辉光倾斜（雾最亮、毛毛雨次之）；
 * 雷暴 0.12 保持不动（远眺已偏亮）；增益不随灯强缩放（否则雷暴灯暗时朝阳散射看不见）。
 * 过渡中按端点线性插值（FogDerived.scatterGain）；drift 表 `FOG_FLOW_AMP` 不受影响。
 * 波 E-polish：rain 0.17 → 0.14；波 F 大气收尾（远眺亮度回拉，目标：晴不变、雨/雾 ≤ +5%/+6%、雷暴 ≤ +8%）：
 * rain 0.14 → 0.10、thunderstorm 0.12 → 0.08、fog 0.30 → 0.22、drizzle 0.24 → 0.16、overcast 0.15 → 0.10、
 * snow 0.15 → 0.10、blizzard 0.21 → 0.15、heavyRain 0.19 → 0.13、partlyCloudy 0.07 → 0.05（朝阳辉光仍可感知）。
 */
export const FOG_SCATTER_GAIN: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 0.05, overcast: 0.10, drizzle: 0.16, rain: 0.10,
  heavyRain: 0.13, thunderstorm: 0.08, snow: 0.10, blizzard: 0.15, fog: 0.22,
};
/**
 * W5-D1：雾的流动噪声幅度（按预设；±amplitude 调制地形像素雾量，0 = 关闭；上限 FOG_NOISE_MAX_AMP 0.25）。
 * 风的吹向 / 风速直接取状态 `windDirDeg / windSpeedMs`；过渡中按端点线性插值（FogDerived.flowAmp）。
 */
export const FOG_FLOW_AMP: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 0.04, overcast: 0.08, drizzle: 0.12, rain: 0.16,
  heavyRain: 0.20, thunderstorm: 0.22, snow: 0.12, blizzard: 0.22, fog: 0.25,
};
/**
 * 波 F-E1：froxel 体积雾的消光增益（按预设；σ_vf = 天空雾消光 σ × 本表，0 = 体积雾零编码早退）。
 * 语义与 {@link FOG_SCATTER_GAIN} 同类：主会话真机扫 10 预设 × 多机位标定（vfog-smoke.cjs：before→after 全幅均值
 * 上升幅度按天气强度递增、零 GPU / page / console 错、fps≈162）；晴 0 = 完全不画（缺省路径逐位不变）。
 * 过渡中按端点线性插值（FogDerived.vfSigmaGain）。
 */
export const VOLUMETRIC_FOG_SIGMA_GAIN: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 3, overcast: 5, drizzle: 7, rain: 8, heavyRain: 9, thunderstorm: 8, snow: 4, blizzard: 1, fog: 1,
};
/**
 * 波 F-E1：froxel 体积雾的太阳前向散射增益系数（按预设；sunGain = σ_vf × 本表；dimensionless，模块内钳 [0,64]）。
 * 太阳项每米 = sunColor·gain·(4π·dualHG)·T_sun·ρ（正对太阳峰 ≈ 7.604）→ 与 {@link VOLUMETRIC_FOG_SIGMA_GAIN} 相乘后
 * 得到「雨幕 / 雾幕上的太阳辉光」。终值来自主会话真机标定（同上）。
 */
export const VOLUMETRIC_FOG_SUN_GAIN: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 0.12, overcast: 0.15, drizzle: 0.16, rain: 0.18,
  heavyRain: 0.20, thunderstorm: 0.22, snow: 0.20, blizzard: 0.20, fog: 0.25,
};
/**
 * 波 F-E1：froxel 体积雾的环境项颜色系数（按预设；ambientColor = 雾色 tint × σ_vf × 本表；线性 RGB 每米内散射）。
 * fog 最大（0.13：整层体积薄幕），雨族小（0.05–0.055：只给雨幕一点底亮）；晴 0。终值来自主会话真机标定（同上）。
 */
export const VOLUMETRIC_FOG_AMBIENT_GAIN: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 0.04, overcast: 0.05, drizzle: 0.05, rain: 0.05,
  heavyRain: 0.055, thunderstorm: 0.06, snow: 0.06, blizzard: 0.08, fog: 0.13,
};
/**
 * 波 F-E1：预设 `heightScaleM < 1`（无高度分层：partly / overcast / drizzle / rain / heavyRain 为 0）时体积雾的等效标高（米）。
 * > 1 的预设（雾 100 / 雪 / 雷暴 350 / 暴雪 800）直接用雾的高度层；等效标高给无分层天气一层薄幕而不是全屏糊。
 */
export const VOLUMETRIC_FOG_UNIFORM_HEIGHT_M = 1200;
/**
 * D2a / W6：GodRays 光柱强度的按预设倍率（× 构造时快照的 `postProcess.godRays.intensity` 基准；0 = 关闭）。
 * 晴无光柱；雷暴全云覆盖关闭；雾最亮（×3.4）；雨 / 暴雨 / 毛毛雨 / 阴中等；雪 / 暴雪 ×1.0（避免雪粒子被拉成人工拖尾）。
 * 终值来自主会话真机调参（wd-r2-main/tune-gr.cjs：基准 intensity 0.6 → rain 1.35 / snow 0.6；E-polish tune-fog.cjs：fog 4.0 → 3.4
 * 即 int 2.04、thr 0.5、w 1.305 → 开 / 关 lumMAD 8.32 → 5.09、均值 117.2 → 113.9、天空带 ≥250 像素 12.6% → 4.96%，顶部保留纹理）；
 * 按 `state.preset` 查表（过渡中点切换）。
 */
export const GOD_RAYS_INTENSITY_SCALE: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 1.0, overcast: 1.5, drizzle: 1.8, rain: 2.25,
  heavyRain: 2.25, thunderstorm: 0, snow: 1.0, blizzard: 1.0, fog: 3.4,
};
/**
 * D2a：GodRays 亮度阈值的按预设倍率（× 构造时快照的 `postProcess.godRays.threshold` 基准，缺省基准 1.0；< 1 = 更低的源像素门槛）。
 * 阴雨 / 雾的暗太阳下场景很少超过基准 1.0 → 光柱没有源像素（R1 实测 rain 仅 MAD 1.37、fog 0.18）；压低阈值让天空亮区 / 日盘成为光源
 * （终值：rain 0.20 / fog 0.50 / snow 0.90，实测开 / 关全幅 lumMAD ≈ 4.5 / 5.09 / 3.5）。晴 / 雷暴 1 = 不参与。
 * E-polish：fog 0.45 → 0.50（与 intensity fog 3.4 配合，避免顶部糊白）。
 */
export const GOD_RAYS_THRESHOLD_SCALE: Readonly<Record<WeatherPresetName, number>> = {
  clear: 1, partlyCloudy: 0.75, overcast: 0.55, drizzle: 0.25, rain: 0.2,
  heavyRain: 0.2, thunderstorm: 1, snow: 0.9, blizzard: 0.9, fog: 0.5,
};
/**
 * D2a：GodRays 单样本权重的按预设倍率（× 构造时快照的 `postProcess.godRays.weight` 基准，缺省基准 0.45）。
 * 光柱能量 ≈ intensity × weight 的乘积级：提高 weight 让每步径向 march 的贡献更实（终值 rain ×3.0 → 1.35、fog ×2.9 → 1.305、
 * snow ×1.0 → 0.45）；晴 / 雷暴 1 = 不参与。与 intensity / threshold 表一起按 `state.preset` 查表。
 */
export const GOD_RAYS_WEIGHT_SCALE: Readonly<Record<WeatherPresetName, number>> = {
  clear: 1, partlyCloudy: 1.5, overcast: 2.0, drizzle: 2.4, rain: 3.0,
  heavyRain: 3.0, thunderstorm: 1, snow: 1.0, blizzard: 1.0, fog: 2.9,
};
/**
 * 波 F-B：GodRays 过曝软限幅的按预设**绝对值** k（不是倍率；写入 `postProcess.godRays.softLimit`，0 = 关闭 → 合成逐位不变）。
 * > 0 时引擎侧（godRays-d-godrays 轨）做 `g' = g/(1 + k·lum(g))`：单通道渐近上界 ≈ 1/k —— 压顶部天带 ≥250 灰阶的糊白
 * （主会话真机扫描 we-main/tune-soft.log，fog/rain/snow 朝太阳机位 k∈{0,.5,.8,1,1.2,1.5,2,3}）：
 *   fog  k=0 天空带 ≥250 像素 0.675% → k≥0.5 为 0%；k=1.2 全幅 lumMAD 0.94 / skyMAD 1.62（相对 k=0，辉光仍清晰）；
 *   rain k=0 有 0.91% 全幅 ≥250（太阳耀斑）→ k=1.0 为 0%、MAD 3.32 / skyMAD 4.78（相对真 off 仍清晰）；snow 本就 0%。
 * 晴 / 雷暴 0 = 不参与。旧 PostProcessManager / 测试宿主没有 `softLimit` 字段时跳过写入（不抛错、逐位不变）。
 */
export const GOD_RAYS_SOFT_LIMIT: Readonly<Record<WeatherPresetName, number>> = {
  clear: 0, partlyCloudy: 0.5, overcast: 0.8, drizzle: 0.8, rain: 1.0,
  heavyRain: 1.0, thunderstorm: 0, snow: 0.6, blizzard: 0.8, fog: 1.2,
};
/** GodRays 开启的太阳仰角下限（sin 仰角 = dot(相机径向单位向量, 指向太阳单位向量)；太阳贴近 / 低于地平线时关）。 */
export const GOD_RAYS_MIN_ELEVATION_SIN = 0.03;
/** GodRays 开启的太阳画面判定：太阳方向经相机 viewProj 投影后的 |NDC| 上限（画面内；与 PostProcess 的投影同算术）。 */
const GOD_RAYS_SCREEN_MARGIN = 1.0;

/**
 * W8：天气质量档名（构造期档；缺省 `'high'` = 现状逐项不变）。与 `core/QualityTier.ts` 的 `WeatherQualityName` 是同一字面量联合
 * （effect 层不得 import core → 两侧各自声明，spec 做双向赋值守卫防漂移）。
 */
export type WeatherQuality = 'off' | 'low' | 'medium' | 'high';

/** W8：一档天气质量的特性开关与说明性云参数（{@link WEATHER_QUALITY_PRESETS} 的行；全部 readonly）。 */
export interface WeatherQualityPreset {
  readonly tier: WeatherQuality;
  /** 是否挂载并驱动任何视觉特效（`off` = 只跑状态机：不 add、不建雾 / 本体 / 镜头、不接管 GodRays、`_apply` 首行返回）。 */
  readonly effects: boolean;
  /** 体积云档（宿主带 `setQuality` 时构造期即应用并记入体积云基准，destroy 恢复原档；`null` = 不改宿主自身构造档）。 */
  readonly cloudQuality: 'low' | 'medium' | 'high' | null;
  /** = `VOLUMETRIC_CLOUD_QUALITY_PRESET[cloudQuality]` 的 resolutionDiv / steps / lightSteps（硬编码说明值；WeatherSystem 只 `import type`，spec 对账）。 */
  readonly cloudResolutionDiv: number;
  readonly cloudSteps: number;
  readonly cloudLightSteps: number;
  /** 粒子受光色 `Weather.setLighting`（太阳 / 天光 / 雾色 / 前向散射）。 */
  readonly precipLit: boolean;
  /** 世界锚定 + 连续密度 + 近地密集盒 + 近淡出（构造期：`WeatherOptions.anchored` / `setNearFade`；false = 旧粒子行为）。 */
  readonly precipAnchored: boolean;
  /** 湿膜 / 积雪 / 积水（`setWeatherSurface`；false = 从不调）。 */
  readonly wetSurface: boolean;
  /** 涟漪 + 溅水（= `setWeatherSurface` 的 `precipIntensity > 0`；false 时 precipIntensity 恒 0 但 wetness / snowCover 照传）。 */
  readonly wetRipples: boolean;
  /** 雾太阳内散射（`FogEffect.setScatter`）。 */
  readonly fogScatter: boolean;
  /** 雾流动噪声（`FogEffect.setFlow` / `setFlowTime`；false 时 medium 仍下发 `setFlow(null)`，low 两者皆 false → 从不调）。 */
  readonly fogFlow: boolean;
  /** 闪电几何本体 + 云内方位照亮（自建 `LightningBolt`；false 时 `lightningBolt === null`，忽略 `bolt` / `lightningBolt` 选项）。 */
  readonly lightningBolt: boolean;
  /** 允许镜头雨滴（仍需 `options.lens === true`；非 high 档不建，`lensDroplets === null`）。 */
  readonly lensDroplets: boolean;
  /** GodRays 天气策略 + 太阳方向覆盖（`postProcess.godRays` 快照接管；false 时不快照不接管）。 */
  readonly godRays: boolean;
  /** 波 F-E1：允许 froxel 体积雾（仍需 `options.volumetricFog === true`；非 high 档不建，`volumetricFog === null`）。 */
  readonly volumetricFog: boolean;
}

/**
 * W8：天气质量四档预设（`off` 仅显式指定；`low` / `medium` / `high` 与 GPU 档位 high / mid / low 映射）。
 * 特性偏序 low ⊆ medium ⊆ high；`high` = 此前全部能力（缺省，逐项不变）。体积云三行数值与
 * `VOLUMETRIC_CLOUD_QUALITY_PRESET[low|medium|high]` 对账（off 不接管云，说明值取 high 行）。
 * 本版不做运行时切档（anchored / 是否建 bolt·lens 属构造期）→ 页面切档走 destroy + 重建。
 */
export const WEATHER_QUALITY_PRESETS: Readonly<Record<WeatherQuality, WeatherQualityPreset>> = {
  off: {
    tier: 'off', effects: false, cloudQuality: null, cloudResolutionDiv: 2, cloudSteps: 64, cloudLightSteps: 6,
    precipLit: false, precipAnchored: false, wetSurface: false, wetRipples: false, fogScatter: false, fogFlow: false,
    lightningBolt: false, lensDroplets: false, godRays: false, volumetricFog: false,
  },
  low: {
    tier: 'low', effects: true, cloudQuality: 'low', cloudResolutionDiv: 4, cloudSteps: 24, cloudLightSteps: 4,
    precipLit: false, precipAnchored: false, wetSurface: false, wetRipples: false, fogScatter: false, fogFlow: false,
    lightningBolt: false, lensDroplets: false, godRays: false, volumetricFog: false,
  },
  medium: {
    tier: 'medium', effects: true, cloudQuality: 'medium', cloudResolutionDiv: 2, cloudSteps: 32, cloudLightSteps: 6,
    precipLit: true, precipAnchored: true, wetSurface: true, wetRipples: false, fogScatter: true, fogFlow: false,
    lightningBolt: true, lensDroplets: false, godRays: true, volumetricFog: false,
  },
  high: {
    tier: 'high', effects: true, cloudQuality: null, cloudResolutionDiv: 2, cloudSteps: 64, cloudLightSteps: 6,
    precipLit: true, precipAnchored: true, wetSurface: true, wetRipples: true, fogScatter: true, fogFlow: true,
    lightningBolt: true, lensDroplets: true, godRays: true, volumetricFog: true,
  },
};

/** 是否合法天气质量档名（构造期校验用）。 */
function isWeatherQuality(v: unknown): v is WeatherQuality {
  return v === 'off' || v === 'low' || v === 'medium' || v === 'high';
}

/** `WeatherSystem` 构造选项。 */
export interface WeatherSystemOptions {
  context: Context;
  scene: Scene;
  camera: Camera;
  /** 云层（`CloudLayer` 或体积云 `VolumetricClouds`）；缺省 null = 不驱动云。体积云按结构宿主（带 `setWeatherState` 方法）识别。 */
  cloud?: CloudLayer | VolumetricClouds | null;
  /** 天空（`AtmosphereSky`）；缺省 null = 不驱动天光。 */
  sky?: AtmosphereSky | null;
  /** 雾：缺省自建 `FogEffect` 并加入 scene.effects；`false` = 不建雾；传现成实例 = 复用（不重复 add）。 */
  fog?: FogEffect | false | null;
  /** 初始预设（缺省 `'clear'`，立即生效、无过渡）。 */
  initialPreset?: WeatherPresetName;
  /** 晴空雾色（线性 RGB，缺省 `(0.62, 0.72, 0.86)`）：能见度高时雾色向它靠（FogEffect 在线性 HDR 场景域混合）。 */
  hazeColor?: readonly [number, number, number];
  /** 能见度 → 消光系数的艺术系数（缺省 {@link WEATHER_FOG_ART_FACTOR}=0.13，见 `weatherFogSigma`）。 */
  fogArtFactor?: number;
  /**
   * 雨雪粒子尺寸倍率（W1 遗留：同时给雨 / 雪；仅当未给对应的 rainSizeScale / snowSizeScale 时生效）。
   * 新代码请用 {@link rainSizeScale} / {@link snowSizeScale}。
   */
  precipSizeScale?: number;
  /** 雨丝尺寸倍率（缺省 16 → 雨丝约 8.6 m）；非有限 / 非正回缺省。 */
  rainSizeScale?: number;
  /** 雪花尺寸倍率（缺省 12 → 雪花约 1.2 m）；非有限 / 非正回缺省。 */
  snowSizeScale?: number;
  /** 雨雪粒子体积（米）；缺省用 `Weather` 的 800 × 600 × 800 盒。 */
  precipArea?: Partial<WeatherArea>;
  /**
   * W4：雨雪软粒子淡出 —— **缺省 false，不启用**（走既有硬件深度测试；W4 裁定本轮天气系统不启用软粒子）。
   * 仅当页面显式传 `true` 才 opt-in：对自建雨 / 雪调 `setSoftParticles(true)`；此时 `Weather` 用独立 BGL 把同一张只读深度附件
   * （G-Buffer depthView）作 `texture_depth_2d` 采样，并先过 WebGPU validation 作用域 —— 深度视图不可采样 / pass 不满足只读深度
   * 附件条件时自动退回硬件深度测试、不抛错（`Weather.softParticles` 保持 false、`Weather.softError` 记原因）。
   */
  softParticles?: boolean;
  /** 过渡 / 闪击选项（测试可注入确定性 rng）。 */
  lightningRng?: () => number;
  /**
   * W6：是否自建闪电几何本体 `LightningBolt` 并挂到 `scene.effects`（顺序：闪电之后、雾之前）。**缺省 true**；
   * `false` = 不建不 add（整屏闪白 `LightningEffect` 与灯 / 天 / 云 / 地表联动照常）。它与 `LightningEffect` 的 rng 完全独立。
   */
  lightningBolt?: boolean;
  /** W6：注入 / 复用现成的 `LightningBolt`（不重复 add、destroy 时不销毁）；给出时优先于 `lightningBolt`。 */
  bolt?: LightningBolt | null;
  /**
   * W7：镜头雨滴 `LensDroplets`（挂 `scene.effects` 末尾，雾之后）。**缺省 false** = 不建不 add（晴天零开销）；
   * `true` 才自建（强度每帧由 `lensDropletIntensity({ rainIntensity, snowIntensity, elevationDot })` 给出）。
   */
  lens?: boolean;
  /**
   * D2a：是否接管 `scene.postProcess.godRays`（缺省 true；宿主没有 `godRays` 对象时自动跳过）。接管期间每帧按天气预设表
   * {@link GOD_RAYS_INTENSITY_SCALE} × 快照基准 intensity 写 `enabled / intensity`，并把艺术太阳方向写入
   * `postProcess.setSunDirection(...)`（太阳同源）；`destroy()` 恢复构造时快照并清空覆盖。`false` = 完全不碰宿主。
   */
  godRays?: boolean;
  /**
   * 波 F-E1：froxel 体积雾 `VolumetricFog`（160×90×32 视锥体素；太阳单散射 + Chapman 透过率 + 3D 噪声调密度）。**缺省 false** =
   * 不 new、不 add、零命令（缺省路径零回归）。仅 `high` 档生效（`WEATHER_QUALITY_PRESETS[quality].volumetricFog`；medium / low / off
   * 即使传 true 也不建，{@link WeatherSystem.volumetricFog} 为 null）。开启时挂 `scene.effects`（雾之后、镜头雨滴之前），每帧由
   * {@link VOLUMETRIC_FOG_SIGMA_GAIN} 等三张表驱动；**纯加色叠加在现有雾之上**——与 `FogEffect` 同开是「高度 / 光照雾 + 体积辉光」
   * 叠加，不替换 `FogEffect`；`destroy()` 移除并销毁。
   */
  volumetricFog?: boolean;
  /**
   * W8：天气质量档（**构造期档**；缺省 `'high'` = 现状逐项不变）。`off` 只跑状态机不挂任何特效；`low` = 旧粒子 + 灯 / 天 / 云 / 雾
   * （波 A 能力）；`medium` / `high` 逐项见 {@link WEATHER_QUALITY_PRESETS}。非法值构造抛 `RangeError`。
   * 本版不做运行时切档（anchored / 是否建 bolt·lens 属构造期）→ 切档请 `destroy()` 后重建。`low` / `off` 下 `bolt` / `lens` /
   * `godRays` 选项被忽略（`lightningBolt === null`、`lensDroplets === null`、不接管 GodRays）；high / medium 下显式选项优先级照旧。
   */
  quality?: WeatherQuality;
  /**
   * W1-R1-R2：高度雾层的参考海拔 floorAltM（米，通常是锚点地形最低处 / 盆地谷底的真实椭球高）。密度剖面
   * `σ(h) = σ·exp(−max(h − floorAltM, 0)/H)`：参考高度及以下雾最浓，往上按 H 衰减 → 远眺相机在雾层之上时
   * 谷底成雾海、山脊逐层露出（雾预设 / 雪 / 雷暴的层次都靠它）。不给（或非有限）时自动用相机周围 ±2 km
   * 地形采样的最低点估算；无地形采样（桩场景）回 0 = 相对椭球面。
   */
  fogFloorAltM?: number;
}

type Rgb = [number, number, number];
interface LightBase { color: Rgb; intensity: number; ambientIntensity: number }
interface CloudBase { coverage: number; density: number; tintLow: Rgb; tintHigh: Rgb; windDeg: number; windSpeed: number; show: boolean }
interface FogBase {
  visibilityM: number | null; visArt: number; density: number; heightFalloff: number;
  tintColor: [number, number, number, number]; skyTint: number; show: boolean;
  sigma: number | null; maxOpacity: number | null; skyVeil: number | null; horizonLift: number; heightScaleM: number | null;
  floorAltM: number | null; fogMist: number | null;
  /** W2-R2：构造时的天空雾量仰角 E0（弧度；`FogEffect.skyVeilE0`，旧实现无此读数时取缺省）。 */
  skyE0: number;
  /** W5-D1：构造时的太阳内散射 / 流动噪声 / 流时间快照（旧雾实现读不到 → null / null / 0）；destroy 逐项还原。 */
  scatter: FogScatter | null; flow: FogFlow | null; flowTimeSec: number;
}
/**
 * W5-D1：FogEffect 新 API 的结构子集（旧雾实现 / 测试桩没有这些成员时逐项跳过，不抛错）。
 * 三者与能见度 / 旧 density 模式正交，不会被 `setFogFields / setColor / setParams / setDensity` 复位 → 每帧在 `setColor` 之后下发。
 */
interface FogScatterHost {
  setScatter?(s: FogScatter | null): void;
  setFlow?(f: FogFlow | null): void;
  setFlowTime?(timeSec: number): void;
  scatter?: FogScatter | null;
  flow?: FogFlow | null;
  flowTimeSec?: number;
}
/** D2a：`postProcess.godRays` 的结构子集（`GodRaysParams`；不 import postprocessing 层）。 */
interface GodRaysHost {
  enabled: boolean; intensity: number; decay: number; density: number; weight: number; threshold: number; tint: [number, number, number];
  /** 波 F-B：过曝软限幅绝对值 k（可选；引擎 godRays-d-godrays 轨新增；0 = 关闭）。旧 PostProcessManager / 测试桩没有时不写不抛、逐位不变。 */
  softLimit?: number;
}
/** D2a：后处理宿主的太阳同源入口（`PostProcessManager.setSunDirection` 的结构子集；旧实现没有该方法时只跳过覆盖）。 */
interface SunDirectionHost {
  setSunDirection?: (dir: readonly [number, number, number] | null) => void;
}
/** 快照 `postProcess.godRays`（逐字段拷贝，tint 另拷一份）；`options.godRays === false` 或宿主缺 `godRays` → null（不接管）。 */
function snapshotGodRays(pp: SunDirectionHost | null | undefined, enabled: boolean): GodRaysHost | null {
  if (!enabled || !pp || typeof pp !== 'object') return null;
  const g = (pp as unknown as { godRays?: Partial<GodRaysHost> | null }).godRays;
  if (!g || typeof g !== 'object' || typeof g.intensity !== 'number' || !Number.isFinite(g.intensity)) return null;
  const num = (v: unknown, fallback: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
  const tintIn: unknown = g.tint;
  const tint = Array.isArray(tintIn) ? tintIn : [1, 1, 1];
  return {
    enabled: !!g.enabled, intensity: g.intensity, decay: num(g.decay, 0.96), density: num(g.density, 0.92),
    weight: num(g.weight, 0.45), threshold: num(g.threshold, 1.0), softLimit: num(g.softLimit, 0),
    tint: [num(tint[0], 1), num(tint[1], 1), num(tint[2], 1)],
  };
}
/**
 * W1-R1：雾派生量（按过渡进度线性插值）：σ / 雾量上限 / 天空占比 / 高度层标高 / 雾色（线性辐射 rgb）。
 */
interface FogDerived {
  sigma: number; maxOpacity: number; skyVeil: number; skyB: number; horizonLift: number; heightScaleM: number; mist: number; tint: [number, number, number];
  /** W5-D1：太阳内散射增益 k 与流动噪声幅度（按端点预设查表，过渡中与其余派生量一样线性插值）。 */
  scatterGain: number; flowAmp: number;
  /** 波 F-E1：froxel 体积雾的消光增益 / 太阳前向散射系数 / 环境项系数（按端点预设查表，过渡中线性插值 → 中点不硬切）。 */
  vfSigmaGain: number; vfSunK: number; vfAmbK: number;
}

/** 空气侧标量（maxOpacity / skyVeil / skyB / horizonLift / 雾色 / tint …）的端点线性插值；σ / H / floor 由端点雾场权重单独混合。 */
function mixSkyB(skyVeil: number, mist: number): number {
  return skyVeil * (1 - mist);
}

/** 端点近地平线抬升量：`max(0, maxOpacity − gap − skyVeil)·smoothstep(lo, hi, skyVeil)`（端点求值后线性插值）。 */
function horizonLiftFor(maxOpacity: number, skyVeil: number): number {
  return Math.max(0, maxOpacity - FOG_HORIZON_GAP - skyVeil) * smoothstep(FOG_LIFT_VEIL_LO, FOG_LIFT_VEIL_HI, skyVeil);
}
/** 曝光宿主（`PostProcessManager` 的结构子集；不 import postprocessing 层）。 */
interface ExposureHost { exposure: number }
/** 地表材质宿主（LightingPass 的结构子集；B 路实现，可选链调用防先后落地）。 */
interface SurfaceHost { setWeatherSurface?: (p: { wetness: number; snowCover: number; precipIntensity: number }) => void }
/** 云量过载宿主（CloudLayer 的结构子集）。 */
interface OvercastHost { setOvercast?: (v: number) => void }
/** W2-R2：雾的天空雾量仰角 E0 宿主（`FogEffect.setSkyVeilE0` / `skyVeilE0` 的结构子集；旧雾实现没有时不驱动 E0）。 */
interface FogSkyE0Host { setSkyVeilE0(rad: number): void; skyVeilE0?: number }

/** 读雾实例当前的天空雾量仰角 E0（弧度）；没有 `skyVeilE0` 读数 / 非有限 / 非正时取缺省 {@link WEATHER_FOG_SKY_E0_RAD}。 */
function fogSkyE0Of(fog: FogEffect): number {
  const v = (fog as unknown as Partial<FogSkyE0Host>).skyVeilE0;
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : WEATHER_FOG_SKY_E0_RAD;
}

/** W5-D1：读雾实例的散射 / 流动 / 流时间快照（副本；旧雾实现没有这些读数时 → null / null / 0）。 */
function snapshotFogScatterFlow(fog: FogEffect): { scatter: FogScatter | null; flow: FogFlow | null; flowTimeSec: number } {
  const h = fog as unknown as FogScatterHost;
  const sc = h.scatter;
  const fl = h.flow;
  let scatter: FogScatter | null = null;
  if (sc && typeof sc === 'object' && Array.isArray(sc.sunDir) && Array.isArray(sc.sunColor)) {
    scatter = { sunDir: [sc.sunDir[0], sc.sunDir[1], sc.sunDir[2]], sunColor: [sc.sunColor[0], sc.sunColor[1], sc.sunColor[2]], gain: sc.gain };
  }
  let flow: FogFlow | null = null;
  if (fl && typeof fl === 'object') flow = { amplitude: fl.amplitude, windDirDeg: fl.windDirDeg, windSpeedMs: fl.windSpeedMs };
  const t = h.flowTimeSec;
  return { scatter, flow, flowTimeSec: typeof t === 'number' && Number.isFinite(t) ? t : 0 };
}

/**
 * W2 体积云宿主的结构子集（`VolumetricClouds` 按契约满足；这里只定义结构类型，不 import 它的运行时值）。
 * 运行时用「带 `setWeatherState` 方法」识别体积云分支（旧 `CloudLayer` 没有这个方法）。
 */
interface VolumeCloudHost {
  show: boolean;
  setShow(v: boolean): void;
  setWeatherState(s: VolumeCloudWeather): void;
  setLighting(l: VolumeCloudLighting): void;
  setLightningFlash(v: number): void;
  /** W6（波 D 轨 B）：云内闪电方位照亮（落点归一化 ECEF + 强度 0..1；null / ≤0 = 关闭）。旧宿主没有时跳过。 */
  setLightningBolt?(originEcef: readonly [number, number, number] | null, intensity: number): void;
  /** W8：构造期 / 运行时质量档切换（`VolumetricClouds.setQuality`；旧宿主没有时跳过）。destroy 按体积云基准的原档恢复。 */
  setQuality?(quality: 'low' | 'medium' | 'high'): void;
  /** W8：宿主当前质量档（只读；`VolumetricClouds.quality` 返回 'low'|'medium'|'high'；读不到 / 非法 → 基准记 null，destroy 不恢复）。 */
  quality?: unknown;
  stats(): VolumeCloudStats;
}
/**
 * W2-R5：云型混合（过渡中两种云型剖面按 `t` 插值，`VolumetricClouds.setWeatherState` 的可选字段）。
 * `t` = 过渡进度 0..1（连续值），不是 `lerpWeatherState` 那个 0.5 阈值判定后的离散 `cloudType`。
 */
interface VolumeCloudTypeMix { from: CloudType; to: CloudType; t: number }
/** 体积云的一次性天气写入（`VolumetricClouds.setWeatherState` 的形状；`windDirDeg` = 真北起顺时针的吹向）。 */
interface VolumeCloudWeather {
  cloudCover: number; cloudDarkness: number; cloudType: CloudType; windDirDeg: number; windSpeedMs: number; show: boolean;
  /** W2-R5：仅过渡中且起止云型不同时带（稳态 / 同型不传）。 */
  cloudTypeMix?: VolumeCloudTypeMix;
}
/**
 * 体积云光照写入（`sunIntensity` 与 `AtmosphereSky.sunIntensity` 同量纲；`ambient` = 线性 RGB 天光）。
 * W2-R3：可选 `hazeColor` = 远场大气透视混向的霾色（线性 RGB）；省略 = 宿主保持内部现值（`VolumetricClouds` 缺省为该模块的
 * `sunIntensity × hazePerSun`）。本系统在体积云分支恒传当前天气雾色（`_fogCur.tint`）。
 */
interface VolumeCloudLighting {
  sunIntensity: number; ambient: readonly [number, number, number];
  hazeColor?: readonly [number, number, number];
}
/**
 * 体积云 `stats()` 里本系统读的字段。`cloudDarkness / windDirDeg / windSpeedMs / hazeColor` 是契约之外的扩展读数
 * （`VolumetricClouds.stats()` 已带；别的宿主若没有：风与压暗的基准回落到 `VolumetricClouds` 的构造缺省 0° / 9 m/s / 0，
 * `hazeColor` 读不到则 `destroy()` 不传该字段 = 宿主保持内部现值）。
 */
interface VolumeCloudStats extends VolumeCloudLighting {
  coverage: number;
  cloudType: CloudType;
  show: boolean;
  cloudDarkness?: number;
  windDirDeg?: number;
  windSpeedMs?: number;
  hazeColor?: readonly [number, number, number];
  /** W6：云底高（椭球高，米；`stats()` 的可选读数，缺省回落 `BOLT_DEFAULT_BOTTOM_M` 3900 —— 闪电本体顶端不超过它）。 */
  bottomM?: number;
}
/** 体积云基准快照（构造时由 `stats()` 记录；`destroy()` 恢复）。`hazeColor` = 构造时的远场霾色（读不到为 null）。 */
interface VolumeCloudBase {
  coverage: number; cloudDarkness: number; cloudType: CloudType; windDirDeg: number; windSpeedMs: number; show: boolean;
  sunIntensity: number; ambient: Rgb; hazeColor: Rgb | null;
  /** W8：构造时宿主的原质量档（读不到 → null）；本系统改过档（`_vcQualityApplied`）时 destroy 用 setQuality 恢复。 */
  quality: 'low' | 'medium' | 'high' | null;
}

/** 从预设名查表（未知名按 clear 兜底）。 */
function presetLookup(table: Readonly<Record<WeatherPresetName, number>>, name: WeatherPresetName | string): number {
  return Object.prototype.hasOwnProperty.call(table, name) ? table[name as WeatherPresetName] : table.clear;
}

/**
 * 雾色（线性辐射 rgb）：FogEffect 是 `'post'` 层特效，在 TAA resolve 后的 HDR 场景 RT（rgba16float）上、
 * postProcess（exposure × ACES × gamma）**之前**与场景混合 —— 所以这里给的是**线性域**颜色，不能再转
 * sRGB / 预先乘曝光（否则会被二次 tone map，雾整体偏亮 +15~+33/255，地面亮度顺序反转）。
 * - 晴空雾色：`hazeColor`；
 * - 状态雾色：`fogColor × kf`，kf = weatherFogTintFactor(ambientScale, mist(V))；
 * - 两者按 σ 归一化权重 `w = smoothstep(σ_clear, σ_阴, σ)` 混合（σ_阴 = σ(V=12000 m)）。
 * 天空侧与地形侧用同一个雾色 → 地平线不出现双色墙。
 */
function computeFogTint(s: WeatherState, sigma: number, art: number, haze: Rgb): [number, number, number] {
  const mist = weatherFogMist(s.visibilityM);
  // 按预设的雾色亮度系数（雷暴 0.60）+ 中性化（雷暴：与云底同亮的中性微暖灰）；其余预设不变。
  const kf = weatherFogTintFactor(s.ambientScale, mist) * presetLookup(FOG_TINT_SCALE, s.preset);
  const w = smoothstep(weatherFogSigma(WEATHER_FOG_VISIBILITY_REF_M, art), weatherFogSigma(WEATHER_FOG_TINT_END_M, art), sigma);
  const f = s.fogColor;
  let fr = f[0] * kf, fg = f[1] * kf, fb = f[2] * kf;
  if (presetLookup(FOG_TINT_NEUTRAL, s.preset) > 0.5) {
    const lum = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;
    fr = lum * STORM_TINT_WARM[0]; fg = lum * STORM_TINT_WARM[1]; fb = lum * STORM_TINT_WARM[2];
  }
  return [
    haze[0] * (1 - w) + fr * w,
    haze[1] * (1 - w) + fg * w,
    haze[2] * (1 - w) + fb * w,
  ];
}

/** 由一个状态（端点 / 稳态）求雾派生量。 */
function deriveFog(s: WeatherState, art: number, haze: Rgb): FogDerived {
  const mist = weatherFogMist(s.visibilityM);
  const sigma = weatherFogSigma(s.visibilityM, art);
  const skyVeil = presetLookup(FOG_SKY_VEIL, s.preset);
  const maxOpacity = presetLookup(FOG_MAX_OPACITY, s.preset);
  return {
    sigma,
    maxOpacity,
    skyVeil,
    skyB: mixSkyB(skyVeil, mist),
    horizonLift: horizonLiftFor(maxOpacity, skyVeil),
    heightScaleM: weatherFogHeightLayerM(s.snowIntensity, mist, s.lightningPerMin),
    mist,
    tint: computeFogTint(s, sigma, art, haze),
    scatterGain: presetLookup(FOG_SCATTER_GAIN, s.preset),
    flowAmp: presetLookup(FOG_FLOW_AMP, s.preset),
    vfSigmaGain: presetLookup(VOLUMETRIC_FOG_SIGMA_GAIN, s.preset),
    vfSunK: presetLookup(VOLUMETRIC_FOG_SUN_GAIN, s.preset),
    vfAmbK: presetLookup(VOLUMETRIC_FOG_AMBIENT_GAIN, s.preset),
  };
}

function cloneFogDerived(d: FogDerived): FogDerived {
  return {
    sigma: d.sigma, maxOpacity: d.maxOpacity, skyVeil: d.skyVeil, skyB: d.skyB, horizonLift: d.horizonLift,
    heightScaleM: d.heightScaleM, mist: d.mist, tint: [d.tint[0], d.tint[1], d.tint[2]],
    scatterGain: d.scatterGain, flowAmp: d.flowAmp,
    vfSigmaGain: d.vfSigmaGain, vfSunK: d.vfSunK, vfAmbK: d.vfAmbK,
  };
}

function lerpFogDerived(a: FogDerived, b: FogDerived, p: number): FogDerived {
  const mix = (x: number, y: number): number => x + (y - x) * p;
  return {
    sigma: mix(a.sigma, b.sigma),
    maxOpacity: mix(a.maxOpacity, b.maxOpacity),
    skyVeil: mix(a.skyVeil, b.skyVeil),
    skyB: mix(a.skyB, b.skyB),
    horizonLift: mix(a.horizonLift, b.horizonLift),
    heightScaleM: mix(a.heightScaleM, b.heightScaleM),
    mist: mix(a.mist, b.mist),
    tint: [mix(a.tint[0], b.tint[0]), mix(a.tint[1], b.tint[1]), mix(a.tint[2], b.tint[2])],
    scatterGain: mix(a.scatterGain, b.scatterGain),
    flowAmp: mix(a.flowAmp, b.flowAmp),
    vfSigmaGain: mix(a.vfSigmaGain, b.vfSigmaGain),
    vfSunK: mix(a.vfSunK, b.vfSunK),
    vfAmbK: mix(a.vfAmbK, b.vfAmbK),
  };
}

/** 端点派生量 → 雾场（σ, H, floor）。 */
function fieldFromDerived(d: FogDerived, floorAltM: number): WeightedFogField {
  return { sigma: d.sigma, heightM: d.heightScaleM, floorAltM, weight: 1 };
}

/**
 * 连续多次中途改目标时的容量折叠（uniform 只有 3 个端点槽）：当前已有 3 个端点还要再追加新目标时，
 * 把权重最小的两个端点合并为 1 个「加权参数」近似场（σ / H / floor 按权重平均，权重相加），再追加新端点。
 * 正常的第一次中途改目标（2 端点 → 3 端点）不触发折叠，完全精确；过渡结束坍缩回单端点。
 */
function collapseFogPieces(pieces: readonly WeightedFogField[]): WeightedFogField[] {
  if (pieces.length <= 2) return pieces.map((p) => ({ ...p }));
  const sorted = pieces.map((p) => ({ ...p })).sort((a, b) => a.weight - b.weight);
  const a = sorted[0], b = sorted[1];
  const w = a.weight + b.weight;
  if (!(w > 0)) return [{ ...sorted[sorted.length - 1], weight: 1 }];
  const merged: WeightedFogField = {
    sigma: (a.weight * a.sigma + b.weight * b.sigma) / w,
    heightM: (a.weight * a.heightM + b.weight * b.heightM) / w,
    floorAltM: (a.weight * a.floorAltM + b.weight * b.floorAltM) / w,
    weight: w,
  };
  return [merged, ...sorted.slice(2).map((p) => ({ ...p }))];
}

/** 限速逼近：cur → target，每步最多上升 rise·dt / 下降 fall·dt。 */
function approachRate(cur: number, target: number, dt: number, rise: number, fall: number): number {
  const d = target - cur;
  if (d > 0) return cur + Math.min(d, rise * dt);
  if (d < 0) return cur - Math.min(-d, fall * dt);
  return cur;
}

/** 有限正数或 undefined。 */
function positiveOrUndef(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : undefined;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

function sanitizeRgb(rgb: readonly [number, number, number] | undefined, fallback: readonly [number, number, number]): Rgb {
  if (!rgb) return [fallback[0], fallback[1], fallback[2]];
  return [0, 1, 2].map((i) => {
    const c = rgb[i];
    return typeof c === 'number' && Number.isFinite(c) ? Math.max(0, c) : fallback[i];
  }) as Rgb;
}

/**
 * 阵风时间包络（纯函数）：3 个不可公度频率的正弦叠加，输出 [0, 1]——大多数时间在中段、偶尔起峰。
 * `WeatherSystem` 用它算瞬时风速 `windSpeedMs + gustMs × weatherGust(time)` 喂给雨雪粒子。
 */
export function weatherGust(timeSec: number): number {
  const t = Number.isFinite(timeSec) ? timeSec : 0;
  return clamp01(0.5 + 0.35 * Math.sin(t * 0.7 + 1.1) + 0.3 * Math.sin(t * 1.9 + 0.3) + 0.2 * Math.sin(t * 4.3 + 2.2));
}

/**
 * 统一天气驱动器。生命周期：`new WeatherSystem(...)`（快照基准 + 建雨雪 / 闪电 / 雾并挂到 `scene.effects`）
 * → 每帧 `update(dt)` → `destroy()`（恢复基准 + 移除自建特效；幂等）。
 */
export class WeatherSystem {
  readonly label = 'WeatherSystem';

  private readonly _scene: Scene;
  private readonly _camera: Camera;
  /** W8：天气质量档名（构造期定；缺省 'high'）与对应预设行。 */
  private readonly _quality: WeatherQuality;
  private readonly _q: WeatherQualityPreset;
  /** W8：是否把自建雨 / 雪 / 闪电（及自建雾）挂到 `scene.effects`（= `_q.effects`；off 档 false → destroy 只 destroy 不 remove）。 */
  private readonly _mountedEffects: boolean;
  /** W8：构造期是否对体积云宿主调过 `setQuality`（改过才在 destroy 按 `_volumeBase.quality` 恢复原档）。 */
  private _vcQualityApplied = false;
  /** 旧 `CloudLayer` 分支的云（体积云宿主为 null；两条分支互斥）。 */
  private readonly _cloud: CloudLayer | null;
  /** W2 体积云分支的宿主（旧 `CloudLayer` 时为 null）。 */
  private readonly _volumeCloud: VolumeCloudHost | null;
  private readonly _sky: AtmosphereSky | null;
  private readonly _fog: FogEffect | null;
  private readonly _fogOwned: boolean;
  private readonly _rain: Weather;
  private readonly _snow: Weather;
  private readonly _lightning: LightningEffect;
  /** W6：闪电几何本体（`lightningBolt:false` 且未注入 → null；注入复用不归本系统销毁）。destroy 后置 null。 */
  private _bolt: LightningBolt | null = null;
  private _boltOwned = false;
  /**
   * W6 R2：闪电几何本体的显隐标志（true = 随天气显示；`setHidden` 仍优先）。页面 / 外部经 {@link setLightningBoltVisible}
   * 控制 —— `_apply()` 只写 `bolt.show = !_hidden && _boltVisible`，不再覆盖调用方意图。只关几何本体：整屏闪白、云内方位
   * 照亮、灯 / 天 / 云脉冲、`onStrike` 雷声与 `bolt.flashLevel` 时间表照常。
   */
  private _boltVisible = true;
  /** W7：镜头雨滴（仅 `lens:true` 时自建并挂在雾之后；缺省 null）。destroy 后置 null。 */
  private _lens: LensDroplets | null = null;
  /** 波 F-E1：froxel 体积雾（仅 `quality` 档表允许且 `options.volumetricFog === true` 时自建并加入 scene.effects；缺省 / 其余档 null）。 */
  private _vfog: VolumetricFog | null = null;
  /** D2a：GodRays 接管宿主（`scene.postProcess` 的结构子集）与构造时快照；不接管时均为 null。 */
  private _godRaysHost: (ExposureHost & SunDirectionHost & { godRays?: GodRaysHost | null }) | null = null;
  private readonly _godRaysBase: GodRaysHost | null;
  private readonly _hazeColor: Rgb;
  private readonly _fogArt: number;
  /**
   * W2-R2：本系统给雾下发的天空雾量仰角 E0（弧度）：体积云宿主 → {@link WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD}；
   * 否则（旧 `CloudLayer` / 无云）= 雾的构造基准（复用雾取它原来的 `skyVeilE0`，自建雾取缺省）。
   */
  private readonly _fogSkyE0: number;
  /** 雾实例是否带 `setSkyVeilE0`（旧雾实现没有时跳过 E0 驱动）。 */
  private readonly _fogHasE0: boolean;
  /** 云是否带 setOvercast（B 路可选 API）；_overcastSet 记录上次下发值（稳态不重复调）。 */
  private readonly _hasOvercast: boolean;
  private _overcastSet = 0;
  /** W1-R1-R2：高度雾层参考海拔（选项值；null = 自动采样相机周围地形最低点）。 */
  private readonly _fogFloorOpt: number | null;
  private _fogFloorCache: number | null = null;
  private readonly _fogFloorCam = [Number.NaN, Number.NaN, Number.NaN];

  // ── 基准快照（构造时记录；destroy() 恢复）──
  private readonly _lightBase = new WeakMap<DirectionalLight, LightBase>();
  private readonly _skyBase: number | null;
  private readonly _cloudBase: CloudBase | null;
  /** W2：体积云基准快照（构造时 `stats()` 记下；`destroy()` 恢复）。 */
  private readonly _volumeBase: VolumeCloudBase | null;
  /** W2：体积云稳态去重缓存（值没变不重复调 setter）。 */
  private _vcWeather: VolumeCloudWeather | null = null;
  private _vcLight: { sunIntensity: number; ambient: Rgb; hazeColor: Rgb } | null = null;
  private _vcFlash = Number.NaN;
  /**
   * W2-R5：当前过渡的云型混合端点（null = 稳态 / 起止同型 → 不传 `cloudTypeMix`）。
   * 混合权重 `t = t0 + (1 − t0)·p`（p = 过渡进度）；`t0` = 本次改目标那一刻的混合权重，
   * 让「改目标」后的混合从屏幕上正在显示的比例续上（见 `_retargetCloudMix`）。
   */
  private _vcMix: { from: CloudType; to: CloudType; t0: number } | null = null;
  private readonly _fogBase: FogBase | null;
  private readonly _exposureHost: ExposureHost | null;
  private readonly _exposureBase: number | null;

  // ── 状态机 ──
  private _state: WeatherState;
  private _from: WeatherState;
  private _target: WeatherState;
  /** 本次过渡已走过的时间（秒）与总时长（秒；0 = 已稳定）。 */
  private _t = 0;
  private _dur = 0;
  /** 系统累计时间（阵风相位）。 */
  private _time = 0;
  /** W1-R1：空气侧雾派生量（按过渡进度线性插值；稳态 = _fogTo）。 */
  private _fogFrom: FogDerived;
  private _fogTo: FogDerived;
  private _fogCur: FogDerived;
  /**
   * W1-R1-R4：端点雾场与权重（≤3 个，权重之和 1）。着色器逐像素 `σ_local = Σ w_i·σ_field_i`；
   * 过渡时权重从 `_fogPieceW0` 线性走到 `_fogPieceW1`（普通过渡：旧端点权重 (1−u)·w0_i → 0，新端点 0 → 1）。
   */
  private _fogPieces: WeightedFogField[] = [];
  private _fogPieceW0: number[] = [];
  private _fogPieceW1: number[] = [];
  /** W1-R1：地表湿 / 积雪读数（限速逼近目标态，不随 8 s 线性插值）。 */
  private _wetness = 0;
  private _snowCover = 0;
  /** 隐藏开关（`setHidden`）：true = 雨 / 雪 / 闪电 / 云 / 雾一律不画（状态机与灯光 / 天空 / 曝光照常驱动）。 */
  private _hidden = false;
  private _destroyed = false;

  constructor(options: WeatherSystemOptions) {
    if (!options || !options.context || !options.scene || !options.camera) {
      throw new TypeError('WeatherSystem: 需要 { context, scene, camera }');
    }
    const { context, scene, camera } = options;
    // W8：质量档（构造期定；缺省 'high' = 现状逐项不变；非法值抛 RangeError —— 消息风格同现有 TypeError）。
    const qualityIn = options.quality === undefined ? 'high' : options.quality;
    if (!isWeatherQuality(qualityIn)) throw new RangeError(`WeatherSystem: 未知天气质量档 ${String(qualityIn)}`);
    const q = WEATHER_QUALITY_PRESETS[qualityIn];
    this._quality = qualityIn;
    this._q = q;
    this._mountedEffects = q.effects;
    this._scene = scene;
    this._camera = camera;
    // W2：体积云分支判定 —— 带 `setWeatherState` 方法的宿主即 VolumetricClouds（旧 CloudLayer 没有它）。
    const cloudIn = options.cloud ?? null;
    const volumeHost = cloudIn && typeof (cloudIn as unknown as Partial<VolumeCloudHost>).setWeatherState === 'function'
      ? (cloudIn as unknown as VolumeCloudHost) : null;
    this._volumeCloud = volumeHost;
    this._cloud = volumeHost ? null : (cloudIn as CloudLayer | null);
    this._sky = options.sky ?? null;
    this._hazeColor = sanitizeRgb(options.hazeColor, DEFAULT_HAZE_COLOR);
    const art = options.fogArtFactor;
    this._fogArt = positiveOrUndef(art) ?? WEATHER_FOG_ART_FACTOR;
    // 旧分支（coverage / density / tintLow / tintHigh / windDeg / windSpeed / show）只在 CloudLayer 时快照；体积云另记（见下）。
    this._hasOvercast = !!(this._cloud && typeof (this._cloud as unknown as OvercastHost).setOvercast === 'function');
    this._overcastSet = 0;
    const floorOpt = options.fogFloorAltM;
    this._fogFloorOpt = typeof floorOpt === 'number' && Number.isFinite(floorOpt) ? floorOpt : null;

    // ── 基准快照：任何写入之前 ──
    this._skyBase = this._sky ? this._sky.sunIntensity : null;
    const cloud = this._cloud;
    this._cloudBase = cloud ? {
      coverage: cloud.coverage, density: cloud.density,
      tintLow: cloud.tintLow, tintHigh: cloud.tintHigh,
      windDeg: cloud.windDeg, windSpeed: cloud.windSpeed, show: cloud.show,
    } : null;
    // W2：体积云基准 —— 构造时用 stats()（coverage / cloudType / sunIntensity / ambient …）记下，destroy() 恢复。
    this._volumeBase = volumeHost ? WeatherSystem._snapshotVolumeCloud(volumeHost) : null;
    // W8：体积云宿主按档切质量（low → 'low'、medium → 'medium'；high / off 的 cloudQuality 为 null → 不碰宿主构造档）。
    // 原档已记入 `_volumeBase.quality`（仅改过才在 destroy 恢复）；在 _apply 之前调用（宿主自行重置历史 / 管线）。
    if (volumeHost && q.cloudQuality !== null && typeof volumeHost.setQuality === 'function') {
      volumeHost.setQuality(q.cloudQuality);
      this._vcQualityApplied = true;
    }
    for (const light of scene.lights) this._snapshotLight(light);
    const pp = (scene as unknown as { postProcess?: ExposureHost & SunDirectionHost & { godRays?: GodRaysHost | null } }).postProcess;
    this._exposureHost = pp && typeof pp.exposure === 'number' ? pp : null;
    this._exposureBase = this._exposureHost ? this._exposureHost.exposure : null;
    // D2a（W6/E）：GodRays 基准快照 —— 必须在任何写入之前（构造末尾的 _apply() 会按天气改写 enabled / intensity 并设太阳方向覆盖）。
    // options.godRays === false 或宿主没有 godRays 对象（测试桩 { exposure: 0.7 } / 旧 PostProcessManager）→ 不接管、完全不碰。
    // W8：off / low 档 `_q.godRays === false` → 同样不快照不接管（high / medium 才按 options.godRays 走）。
    const grBase = snapshotGodRays(pp, q.godRays && options.godRays !== false);
    this._godRaysHost = grBase && pp ? pp : null;
    this._godRaysBase = grBase && pp ? grBase : null;

    // ── 自建雨 / 雪（同时存在，按强度显隐）──
    // W4：anchored = 世界空间锚定 + 连续密度（粒子不再贴在镜头上、强度过渡不跳数）。
    // 软粒子淡出缺省关（W4 裁定：本系统不启用；传 false / 不传都不调 GPU，旧命令流不变）；仅显式传 softParticles: true 才 opt-in。
    const legacyScale = positiveOrUndef(options.precipSizeScale);
    const rainScale = positiveOrUndef(options.rainSizeScale) ?? legacyScale ?? DEFAULT_RAIN_SIZE_SCALE;
    const snowScale = positiveOrUndef(options.snowSizeScale) ?? legacyScale ?? DEFAULT_SNOW_SIZE_SCALE;
    const rainOpts: WeatherOptions & { maxCount?: number } = {
      type: 'rain', intensity: 0, scene, sizeScale: rainScale, area: options.precipArea, maxCount: WEATHER_RAIN_MAX_COUNT, anchored: q.precipAnchored,
    };
    const snowOpts: WeatherOptions & { maxCount?: number } = {
      type: 'snow', intensity: 0, scene, sizeScale: snowScale, area: options.precipArea, maxCount: WEATHER_SNOW_MAX_COUNT, anchored: q.precipAnchored,
    };
    this._rain = new Weather(context, rainOpts);
    this._snow = new Weather(context, snowOpts);
    this._rain.show = false;
    this._snow.show = false;
    this._rain.setSoftParticles(options.softParticles === true);
    this._snow.setSoftParticles(options.softParticles === true);
    // W4-R2：雨丝近距淡出只挡贴脸 [1.2, 4.0] m（原 W2-R3 streakM×1.2..×4.0 ≈ 10.37→34.56 m 是给「世界尺寸」雨丝防贴脸大条用的；
    // R4 起增强雨是屏幕空间定尺 1.25 px 细线，近处不再成板；10–35 m 淡出反而把低空俯视机位 C12 的可见雨丝段整屏压暗）。
    // 雪近淡出保持原值（flakeM×4..×14 = 4.8→16.8 m；雪 C6 的 ground/A60/far 雪盒仍原盒）。低空俯视的密集盒在 Weather 内按类型阈值处理：
    // 雨 0.06（C12 压缩）、雪 0.01（仅当原盒预测可见占比 < 0.01 才压缩，A60/far/ground 雪不受影响）。
    // W8：近淡出属「世界锚定」能力（precipAnchored）→ low / off 不调 setNearFade（旧粒子行为）。
    if (q.precipAnchored) {
      this._rain.setNearFade(WEATHER_RAIN_NEAR_FADE_M[0], WEATHER_RAIN_NEAR_FADE_M[1]);
      const flakeM = WEATHER_SNOW_FLAKE_M * snowScale;
      this._snow.setNearFade(flakeM * 4, flakeM * 14);
    }
    if (q.effects) {
      scene.effects.add(this._rain);
      scene.effects.add(this._snow);
    }

    // ── 自建闪电（显示时由 autoStep 自己按帧推进；缺省隐藏）──
    this._lightning = new LightningEffect(
      context,
      // W2-R5：体积云宿主用减弱的整屏叠层（LIGHTNING_INTENSITY_VOLUME_CLOUD）；旧 CloudLayer 分支保持 0.85。
      // W2-R7：体积云宿主另用暗底余量的双闪概率 0.15（旧分支 0.20，见 LIGHTNING_DOUBLE_CHANCE_VOLUME_CLOUD）。
      { intensity: this._volumeCloud ? LIGHTNING_INTENSITY_VOLUME_CLOUD : LIGHTNING_INTENSITY, color: [FLASH_COLOR[0], FLASH_COLOR[1], FLASH_COLOR[2]], meanIntervalSec: 0, doubleStrikeChance: this._volumeCloud ? LIGHTNING_DOUBLE_CHANCE_VOLUME_CLOUD : LIGHTNING_DOUBLE_CHANCE },
      options.lightningRng,
    );
    // W1-R1：单次闪光更像雷（主击衰减 / 余辉加长）；类缺省值不动（旧页面零回归）。
    // W2-R7：体积云宿主余辉收到 0.24（LIGHTNING_AFTERGLOW_SEC_VOLUME_CLOUD，暗底余量）；旧 CloudLayer 分支仍 0.30。
    this._lightning.envelope.decay = LIGHTNING_DECAY_SEC;
    this._lightning.envelope.afterglow = this._volumeCloud ? LIGHTNING_AFTERGLOW_SEC_VOLUME_CLOUD : LIGHTNING_AFTERGLOW_SEC;
    this._lightning.show = false;
    if (q.effects) scene.effects.add(this._lightning);

    // ── W6：闪电几何本体（缺省自建；顺序 = 闪电之后、雾之前）。自带 rng，与 LightningEffect 的 rng 完全独立。──
    // W8：`_q.lightningBolt === false`（low / off）→ 不建不 add，忽略 `bolt` / `lightningBolt` 选项（getter 返回 null）；
    // medium / high 照旧（注入优先）。
    const boltIn = q.lightningBolt ? (options.bolt ?? null) : null;
    if (boltIn) {
      // 注入 / 复用：不重复 add、destroy 时不销毁；仍喂相机与深度视图 getter（抗 resize）。
      this._bolt = boltIn;
      this._boltOwned = false;
      boltIn.updateCamera(camera);
      if (typeof boltIn.setDepthView === 'function') boltIn.setDepthView(this._boltDepthGetter());
    } else if (q.lightningBolt && options.lightningBolt !== false) {
      const bolt = new LightningBolt(context, {
        scene: scene as unknown as BoltTerrainHost,
        bottomM: () => this._resolveBoltBottomM(),
      });
      bolt.setDepthView(this._boltDepthGetter());
      scene.effects.add(bolt);
      this._bolt = bolt;
      this._boltOwned = true;
    }
    // 主击转发：LightningEffect.onStrike 只在主击起始触发（双闪第二击是延续，不重复触发）→ 本体同帧出几何，强度原样透传
    // （Own 侧钳 0..1）。页面 / 外部要排雷声请挂 `weather.lightningBolt.onStrike`（本体每次 strike 一次），不要覆盖本转发。
    this._lightning.onStrike = (strength: number) => { this._bolt?.strike({ strength }); };

    // ── 雾：自建 / 不建 / 复用现成实例（不重复 add）──
    // W8：off 档不建雾也不接管传入的雾（等同 fog:false 路径：不快照、不驱动、destroy 不碰它）。
    if (options.fog === false || options.fog === null || !q.effects) {
      this._fog = null;
      this._fogOwned = false;
      this._fogBase = null;
    } else if (options.fog) {
      this._fog = options.fog;
      this._fogOwned = false;
      const p = this._fog.params;
      this._fogBase = {
        visibilityM: this._fog.visibilityM, visArt: this._fog.visibilityArtFactor ?? FOG_VISIBILITY_ART_FACTOR,
        density: p.density, heightFalloff: p.heightFalloff,
        tintColor: [p.tintColor[0], p.tintColor[1], p.tintColor[2], p.tintColor[3]], skyTint: p.skyTint, show: this._fog.show,
        sigma: this._fog.extinction, maxOpacity: this._fog.maxOpacity, skyVeil: this._fog.skyVeil,
        horizonLift: this._fog.horizonLift ?? 0, heightScaleM: this._fog.heightScaleM,
        floorAltM: this._fog.floorAltM, fogMist: this._fog.fogMist,
        skyE0: fogSkyE0Of(this._fog),
        ...snapshotFogScatterFlow(this._fog),
      };
      this._fog.setScenePosView(() => (scene.gbufferPass ? scene.gbufferPass.textures.worldPosView : null));
    } else {
      this._fog = new FogEffect(context, { density: 0.5, heightFalloff: 0.0002, tintColor: [0.7, 0.75, 0.82, 1], skyTint: 0 });
      this._fogOwned = true;
      this._fogBase = null;
      this._fog.setScenePosView(() => (scene.gbufferPass ? scene.gbufferPass.textures.worldPosView : null));
      scene.effects.add(this._fog);
    }
    // W2-R2：E0 驱动准备 —— 体积云宿主用收紧的 E0；旧 CloudLayer / 无云用雾的构造基准（缺省时不调 setter，命令流不变）。
    this._fogHasE0 = this._fog !== null
      && typeof (this._fog as unknown as Partial<FogSkyE0Host>).setSkyVeilE0 === 'function';
    this._fogSkyE0 = this._volumeCloud
      ? WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD
      : (this._fogBase ? this._fogBase.skyE0 : WEATHER_FOG_SKY_E0_RAD);

    // ── 波 F-E1：froxel 体积雾（可选，缺省关；仅 high 档 + volumetricFog:true 时自建，挂 fog 之后、镜头雨滴之前）──
    // 纯加色叠加在现有雾之上（不替换 FogEffect）；构造只存 context（不碰 device），全部 GPU 资源惰性到首帧 execute；
    // 缺省路径不 new / 不 add / 每帧不调 → 零命令零回归。σ = 0（晴）时模块自身 execute 零编码早退。
    if (q.volumetricFog && options.volumetricFog === true) {
      const vf = new VolumetricFog(context);
      vf.setScenePosView(() => (scene.gbufferPass ? scene.gbufferPass.textures.worldPosView : null));
      scene.effects.add(vf);
      this._vfog = vf;
    }

    // ── W7：镜头雨滴（缺省关；仅 lens:true 时自建，挂 scene.effects 末尾 = 雾之后 → 水滴盖在雾 / 雨丝 / 闪白之上）──
    // 折射源 = scene.sceneColorHistory（TAA 前、不含 post 层特效的干净场景色；TAA 开时带抖动）：惰性 getter，每帧重查，
    // 后处理关闭 / 未就绪返回 null → LensDroplets 该帧零编码早退；全部 GPU 资源在它首次真正渲染时才分配。
    // W8：镜头雨滴只在 high 档允许（`_q.lensDroplets`；medium / low / off 即使 `options.lens === true` 也不建，getter 返回 null）。
    if (q.lensDroplets && options.lens === true) {
      const lens = new LensDroplets(context, { intensity: 0 });
      lens.setSourceHistory(() => (scene as unknown as { sceneColorHistory?: GPUTextureView | null }).sceneColorHistory ?? null);
      scene.effects.add(lens);
      this._lens = lens;
    }

    // ── 初始状态：预设立即生效（无过渡）──
    const initial = isWeatherPresetName(options.initialPreset) ? options.initialPreset : 'clear';
    this._state = cloneWeatherState(WEATHER_PRESETS[initial]);
    this._from = cloneWeatherState(this._state);
    this._target = cloneWeatherState(this._state);
    this._wetness = this._state.wetness;
    this._snowCover = this._state.snowCover;
    this._fogCur = deriveFog(this._state, this._fogArt, this._hazeColor);
    this._fogFrom = cloneFogDerived(this._fogCur);
    this._fogTo = cloneFogDerived(this._fogCur);
    // 初始稳态：单端点雾场（权重 1）；floor 取选项或相机周围最低地形估算（桩场景 0）。
    this._fogPieces = [fieldFromDerived(this._fogCur, this._resolveFogFloor())];
    this._fogPieceW0 = [1];
    this._fogPieceW1 = [1];
    this._apply();
  }

  /**
   * 销毁（幂等）：恢复构造时的基准 —— 所有灯（color / intensity / ambientIntensity）、`sky.sunIntensity`、
   * `cloud`（coverage / density / tintLow / tintHigh / windDeg / windSpeed / show）、`scene.postProcess.exposure`；
   * 体积云（W2）则恢复 `show`、`setWeatherState` 的 coverage / 云型 / 压暗 / 风、`setLighting` 的光照（含构造时的远场霾色
   * `hazeColor`；`stats()` 读不到时不传该字段）并把闪电清零；
   * 从 `scene.effects` 移除并销毁自建雨 / 雪 / 闪电（及自建雾）；复用的雾恢复其原模式与参数、不销毁。
   * W2-R2：体积云驱动时收紧过的雾天空仰角 E0 也一并恢复基准（自建雾回缺省 {@link WEATHER_FOG_SKY_E0_RAD}、复用的雾回构造时的 `skyVeilE0`）。
   * 注意：基准按灯对象身份记录 —— 构造之后才替换进 `scene.lights` 的灯，以它首次被本系统看到时的值作基准。
   */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    const scene = this._scene;
    // W8：off 档（_q.effects === false）从没写过任何宿主状态 → destroy 不恢复灯 / 天空 / 云 / 地表 / 曝光 / GodRays。
    if (this._mountedEffects) {
    // 1. 灯光基准
    for (const light of scene.lights) {
      const b = this._lightBase.get(light);
      if (!b) continue;
      light.color = [b.color[0], b.color[1], b.color[2]];
      light.intensity = b.intensity;
      light.ambientIntensity = b.ambientIntensity;
    }
    // 2. 天空
    if (this._sky && this._skyBase !== null) this._sky.sunIntensity = this._skyBase;
    // 3. 云
    const cb = this._cloudBase;
    if (this._cloud && cb) {
      this._cloud.setTint(cb.tintLow, cb.tintHigh);
      this._cloud.setWind(cb.windDeg, cb.windSpeed);
      this._cloud.setDensity(cb.density);
      this._cloud.setCoverage(cb.coverage);
      this._cloud.setShow(cb.show);
      // W1-R1：云量过载复位（缺省 0 —— 若 B 路 CloudLayer 有 setOvercast；构造时基准恒 0）。
      if (this._hasOvercast) {
        (this._cloud as unknown as OvercastHost).setOvercast?.(0);
        this._overcastSet = 0;
      }
    }
    // 3a. 体积云（W2）：恢复构造时 stats() 记下的基准 —— 显隐、闪电清零、覆盖 / 云型 / 压暗 / 风、光照。
    if (this._volumeCloud && this._volumeBase) {
      const vc = this._volumeCloud, vb = this._volumeBase;
      vc.setShow(vb.show);
      vc.setLightningFlash(0);
      vc.setLightningBolt?.(null, 0);
      vc.setWeatherState({
        cloudCover: vb.coverage, cloudDarkness: vb.cloudDarkness, cloudType: vb.cloudType,
        windDirDeg: vb.windDirDeg, windSpeedMs: vb.windSpeedMs, show: vb.show,
      });
      // W2-R3：远场霾色一并恢复构造时基准；基准读不到（非 VolumetricClouds 宿主）时不传该字段 = 宿主保持内部现值。
      vc.setLighting({
        sunIntensity: vb.sunIntensity, ambient: [vb.ambient[0], vb.ambient[1], vb.ambient[2]],
        ...(vb.hazeColor ? { hazeColor: [vb.hazeColor[0], vb.hazeColor[1], vb.hazeColor[2]] } : {}),
      });
      // W8：构造期改过体积云质量档才按构造时原档（_volumeBase.quality）恢复；原档读不到（旧桩）→ 不调 setQuality。
      if (this._vcQualityApplied && vb.quality !== null && typeof vc.setQuality === 'function') {
        vc.setQuality(vb.quality);
      }
    }
    // 3b. 地表材质态复位为全 0（不再湿 / 不再积雪 / 无降水）。W8：wetSurface=false（low / off）从不调 setWeatherSurface。
    if (this._q.wetSurface) this._surfaceHost()?.setWeatherSurface?.({ wetness: 0, snowCover: 0, precipIntensity: 0 });
    // 4. 曝光
    if (this._exposureHost && this._exposureBase !== null) this._exposureHost.exposure = this._exposureBase;
    // 4a. D2a GodRays：恢复构造时快照（enabled / intensity 及全部未动字段；tint 逐通道写回）并清空太阳方向覆盖。
    if (this._godRaysHost && this._godRaysBase) {
      const gr = this._godRaysHost.godRays;
      const gb = this._godRaysBase;
      if (gr) {
        gr.enabled = gb.enabled;
        gr.intensity = gb.intensity;
        gr.decay = gb.decay;
        gr.density = gb.density;
        gr.weight = gb.weight;
        gr.threshold = gb.threshold;
        gr.tint[0] = gb.tint[0];
        gr.tint[1] = gb.tint[1];
        gr.tint[2] = gb.tint[2];
        if ('softLimit' in gr) gr.softLimit = gb.softLimit ?? 0;   // 波 F-B：软限幅基准回写（旧宿主无该字段时跳过）
      }
      this._godRaysHost.setSunDirection?.(null);
    }
    } // W8：结束 if (this._mountedEffects)（off 档不恢复任何宿主基准）
    // 5. 雨 / 雪 / 闪电（自建 → 移除并销毁）
    for (const w of [this._rain, this._snow]) {
      if (this._mountedEffects) scene.effects.remove(w);   // W8：off 档从未挂载 → 只销毁不 remove
      w.show = false;
      w.destroy();
    }
    if (this._mountedEffects) scene.effects.remove(this._lightning);   // W8：off 档未挂载
    this._lightning.autoStep = false;
    this._lightning.show = false;
    this._lightning.onStrike = undefined;
    this._lightning.destroy();
    // 5a. W6 闪电本体（自建 → 移除并销毁；注入复用 → 不销毁，仅解除引用；本体自己的 onStrike 是页面钩子，不在此清）
    const bolt = this._bolt;
    if (bolt) {
      if (this._boltOwned) {
        scene.effects.remove(bolt);
        bolt.show = false;
        bolt.destroy();
      }
      this._bolt = null;
    }
    // 6. 雾
    const fog = this._fog;
    if (fog) {
      if (this._fogOwned) {
        // W2-R2：自建雾销毁前把 E0 放回缺省（纯 CPU 字段；实例仍被外部引用时读数是干净的）。
        if (this._fogHasE0 && this._volumeCloud) (fog as unknown as FogSkyE0Host).setSkyVeilE0(WEATHER_FOG_SKY_E0_RAD);
        // W5-D1 / W8：自建雾销毁前把驱动过的散射 / 流动 / 流时间复位到缺省（low 档两特性皆无 → 从不调这三个 setter）。
        const fhOwned = fog as unknown as FogScatterHost;
        if (this._q.fogScatter) fhOwned.setScatter?.(null);
        if (this._q.fogFlow) { fhOwned.setFlow?.(null); fhOwned.setFlowTime?.(0); } else if (this._q.fogScatter) fhOwned.setFlow?.(null);
        scene.effects.remove(fog);
        fog.destroy();
      } else if (this._fogBase) {
        const fb = this._fogBase;
        // 顺序：先 setParams / setDensity 回旧路径并还原参数，再（若原来是能见度模式）切回能见度模式。
        fog.setDensity(fb.density);
        fog.setParams({ heightFalloff: fb.heightFalloff, tintColor: fb.tintColor, skyTint: fb.skyTint });
        if (fb.visibilityM !== null) fog.setVisibilityM(fb.visibilityM, fb.visArt);
        else if (fb.sigma !== null) fog.setExtinction(fb.sigma, fb.maxOpacity ?? 1);
        if (fb.maxOpacity !== null && fb.visibilityM !== null) fog.setMaxOpacity(fb.maxOpacity);
        if (fb.heightScaleM !== null && fb.heightScaleM > 0) fog.setHeightScaleM(fb.heightScaleM, fb.floorAltM ?? 0, fb.fogMist ?? 0);
        if (fb.skyVeil !== null) fog.setSkyVeil(fb.skyVeil, fb.horizonLift);
        // W2-R2：E0 回构造基准（体积云驱动把它改过；或复用的雾本来就不是缺省）—— 旧分支 + 缺省时不调，保持原命令流。
        if (this._fogHasE0 && (this._volumeCloud !== null || fb.skyE0 !== WEATHER_FOG_SKY_E0_RAD)) {
          (fog as unknown as FogSkyE0Host).setSkyVeilE0(fb.skyE0);
        }
        // W5-D1 / W8：散射 / 流动 / 流时间回构造时快照（复用的雾不残留本系统写过的散射 / 风 / 时间；旧雾实现无这些方法 → 跳过）。
        // low 档两特性皆无 → 从不调这三个 setter；medium 只驱动过 scatter + setFlow(null)、没动过流时间 → 只还原被改过的。
        const fh = fog as unknown as FogScatterHost;
        if (this._q.fogScatter) fh.setScatter?.(fb.scatter);
        if (this._q.fogFlow) { fh.setFlow?.(fb.flow); fh.setFlowTime?.(fb.flowTimeSec); } else if (this._q.fogScatter) fh.setFlow?.(fb.flow);
        fog.show = fb.show;
      }
    }
    // 6a. 波 F-E1 froxel 体积雾（仅 volumetricFog:true 且 high 档时自建 → 移除并销毁；幂等）
    const vf = this._vfog;
    if (vf) {
      scene.effects.remove(vf);
      vf.destroy();
      this._vfog = null;
    }
    // 7. W7 镜头雨滴（仅 lens:true 时自建 → 移除并销毁）
    const lens = this._lens;
    if (lens) {
      scene.effects.remove(lens);
      lens.show = false;
      lens.destroy();
      this._lens = null;
    }
  }

  /**
   * W2 体积云基准快照（构造时调用一次）：`stats()` 给出 coverage / cloudType / sunIntensity / ambient / hazeColor；
   * `show` 读公开字段；`cloudDarkness / windDirDeg / windSpeedMs` 读 `stats()` 的可选扩展字段，缺失时回落到
   * `VolumetricClouds` 的构造缺省（压暗 0、吹向 0°、风速 9 m/s）。非有限数一律回退，快照本身恒合法。
   * `hazeColor`（W2-R3）不是三元有限数数组时记 null（destroy 不传该字段，宿主保持内部现值）。
   */
  private static _snapshotVolumeCloud(host: VolumeCloudHost): VolumeCloudBase {
    const st = host.stats();
    const num = (v: unknown, fallback: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
    const hc: unknown = st.hazeColor;
    const hazeColor: Rgb | null = Array.isArray(hc) && hc.length === 3
      && hc.every((c) => typeof c === 'number' && Number.isFinite(c))
      ? [hc[0] as number, hc[1] as number, hc[2] as number] : null;
    // W8：宿主原质量档（`VolumetricClouds.quality`；旧桩 / 读不到 → null = destroy 不恢复质量档）。
    const qRaw: unknown = (host as unknown as { quality?: unknown }).quality;
    const quality: 'low' | 'medium' | 'high' | null = qRaw === 'low' || qRaw === 'medium' || qRaw === 'high' ? qRaw : null;
    return {
      show: host.show,
      coverage: st.coverage,
      cloudDarkness: num(st.cloudDarkness, 0),
      cloudType: st.cloudType,
      windDirDeg: num(st.windDirDeg, 0),
      windSpeedMs: num(st.windSpeedMs, 9),
      sunIntensity: st.sunIntensity,
      ambient: [st.ambient[0], st.ambient[1], st.ambient[2]],
      hazeColor,
      quality,
    };
  }

  /**
   * 地表材质宿主（LightingPass；可选链）。优先公开别名 `scene.lightingPass`；当前 Scene 把 LightingPass
   * 存为私有字段 `_lightingPass`（只在构造时赋值一次），没有公开 getter 时读它兜底 —— 两者都没有（无光
   * 照 pass 的桩场景 / 未初始化）返回 null，本系统照常驱动其余部件。
   */
  private _surfaceHost(): SurfaceHost | null {
    const s = this._scene as unknown as { lightingPass?: SurfaceHost | null; _lightingPass?: SurfaceHost | null };
    return s.lightingPass ?? s._lightingPass ?? null;
  }

  /** 云量过载：overcast = smoothstep(0.55, 0.92, cloudCover)；值没变不重复调（CloudLayer setter 会重算几何 / 重传 UBO）。 */
  private _applyOvercast(s: WeatherState): void {
    if (!this._hasOvercast || !this._cloud) return;
    const ov = smoothstep(0.55, 0.92, s.cloudCover);
    if (ov === this._overcastSet) return;
    this._overcastSet = ov;
    (this._cloud as unknown as OvercastHost).setOvercast?.(ov);
  }

  // ── 内部：状态机与逐帧下发 ────────────────────────────────────────────────

  private _snapshotLight(light: DirectionalLight): LightBase {
    const base: LightBase = {
      color: [light.color[0], light.color[1], light.color[2]],
      intensity: light.intensity,
      ambientIntensity: light.ambientIntensity,
    };
    this._lightBase.set(light, base);
    return base;
  }

  /** 换目标：从当前插值态出发（中途改目标无跳变；W2-R8 云量从当前值按感知配速继续，其余字段线性）；时长缺省 8 s，非法 / 负值按缺省，0 = 立即生效。 */
  private _retarget(target: WeatherState, transitionSec?: number): void {
    if (this._destroyed) return;
    const sec = typeof transitionSec === 'number' && Number.isFinite(transitionSec) && transitionSec >= 0
      ? transitionSec : WEATHER_DEFAULT_TRANSITION_SEC;
    // W2-R5：云型混合端点 —— 必须在 _t / _dur 被重置之前按旧过渡的进度算（中途改目标不跳）；sec ≤ 0 的立即切换没有过渡。
    const vcMix = sec > 0 ? this._nextCloudMix(target.cloudType) : null;
    this._from = cloneWeatherState(this._state);
    this._target = target;
    this._t = 0;
    this._dur = sec;
    this._vcMix = vcMix;
    // 雾派生量：起点 = 当前插值值（中途改目标连续），终点 = 目标态的派生量。
    this._fogFrom = cloneFogDerived(this._fogCur);
    this._fogTo = deriveFog(target, this._fogArt, this._hazeColor);
    const floor = this._resolveFogFloor();
    if (sec <= 0) {
      this._state = cloneWeatherState(target);
      this._dur = 0;
      this._fogCur = cloneFogDerived(this._fogTo);
      this._fogFrom = cloneFogDerived(this._fogTo);
      this._fogPieces = [fieldFromDerived(this._fogTo, floor)];
      this._fogPieceW0 = [1];
      this._fogPieceW1 = [1];
      // 立即生效：地表湿 / 积雪也直接取目标值（限速只在带时长的过渡里生效）。
      this._wetness = target.wetness;
      this._snowCover = target.snowCover;
      this._apply();
      return;
    }
    // W1-R1-R4 端点雾场：改目标那一刻「正在生效的端点组合」原样保留（不是参数快照），新目标追加为第 3 个端点；
    // 权重随新进度 u 线性：旧端点 (1−u)·w_i → 0，新端点 0 → 1 → 每个像素的 σ_local(u) 分段线性、连续、无过冲。
    // 已有 3 个端点时（连续两次以上中途改目标）先把权重最小的两个折叠为 1 个近似场，容量保持 ≤ 3。
    const old = collapseFogPieces(this._fogPieces);
    const next: WeightedFogField[] = old.map((p) => ({ ...p }));
    next.push({ ...fieldFromDerived(this._fogTo, floor), weight: 0 });
    this._fogPieceW0 = old.map((p) => p.weight);
    this._fogPieceW0.push(0);
    this._fogPieceW1 = old.map(() => 0);
    this._fogPieceW1.push(1);
    for (let i = 0; i < next.length; i++) next[i].weight = this._fogPieceW0[i];
    this._fogPieces = next;
  }

  /**
   * W2-R5：改目标时新的云型混合端点（见 `_vcMix`）。屏幕上正在显示的混合是 `lerp(prev.from, prev.to, tCur)`
   * （`tCur` = 旧过渡当前的混合权重）；新过渡的混合 `t` 从 `t0` 续到 1：
   * - 新目标型 = 旧终点型 → 端点不变、`t0 = tCur`（同一对继续走完，不回到 0）；
   * - 新目标型 = 旧起点型（折返）→ 端点对调、`t0 = 1 − tCur`（`lerp(to, from, 1 − tCur)` ≡ 当前显示）；
   * - 第三种型 → 两端点里权重大的那个作起点、`t0 = 0`（一对端点只能表示两种剖面；残差 ≤ 0.5，取「权重最大的端点」
   *   与状态里离散 `cloudType` 的 0.5 阈值同口径）。
   * 没有进行中的混合（稳态）→ 起点 = 当前状态的 `cloudType`；起止同型 → null（不传 `cloudTypeMix`）。
   */
  private _nextCloudMix(to: CloudType): { from: CloudType; to: CloudType; t0: number } | null {
    const prev = this._vcMix;
    if (prev && this._dur > 0) {
      const p = Math.min(1, Math.max(0, this._t / this._dur));
      const tCur = prev.t0 + (1 - prev.t0) * p;
      if (to === prev.to) return { from: prev.from, to: prev.to, t0: tCur };
      if (to === prev.from) return { from: prev.to, to: prev.from, t0: 1 - tCur };
      return { from: tCur < 0.5 ? prev.from : prev.to, to, t0: 0 };
    }
    const from = this._state.cloudType;
    return from === to ? null : { from, to, t0: 0 };
  }

  /**
   * 高度雾层的参考海拔（米）：选项 `fogFloorAltM` 优先；未给时用 `scene.sampleTerrainHeight` 在相机周围
   * ±2 km（中心 + 8 方向 × 1/2 km）采样取最低正高程，并缓存到相机移动 > 100 m；无地形采样（桩场景）回 0。
   */
  private _resolveFogFloor(): number {
    if (this._fogFloorOpt !== null) return this._fogFloorOpt;
    const p = this._camera.position;
    const cached = this._fogFloorCache;
    if (cached !== null) {
      const dx = p.x - this._fogFloorCam[0], dy = p.y - this._fogFloorCam[1], dz = p.z - this._fogFloorCam[2];
      if (dx * dx + dy * dy + dz * dz < (100 / 6378137) * (100 / 6378137)) return cached;
    }
    let out = 0;
    const sampler = (this._scene as unknown as { sampleTerrainHeight?: (lon: number, lat: number) => number }).sampleTerrainHeight;
    if (typeof sampler === 'function' && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)) {
      const r = Math.hypot(p.x, p.y, p.z);
      if (r > 1e-6) {
        const lon = Math.atan2(p.y, p.x) * 180 / Math.PI;
        const lat = Math.asin(Math.min(1, Math.max(-1, p.z / r))) * 180 / Math.PI;
        const mPerDegLat = 111132.95, mPerDegLon = 111319.49 * Math.max(0.05, Math.cos(lat * Math.PI / 180));
        let minH = Number.POSITIVE_INFINITY;
        for (const dist of [0, 1000, 2000]) {
          const n = dist === 0 ? 1 : 8;
          for (let i = 0; i < n; i++) {
            const a = (2 * Math.PI * i) / 8;
            const h = sampler(lon + (Math.cos(a) * dist) / mPerDegLon, lat + (Math.sin(a) * dist) / mPerDegLat);
            if (typeof h === 'number' && Number.isFinite(h) && h > 0 && h < minH) minH = h;
          }
        }
        if (Number.isFinite(minH)) out = minH;
      }
    }
    this._fogFloorCache = out;
    this._fogFloorCam[0] = p.x; this._fogFloorCam[1] = p.y; this._fogFloorCam[2] = p.z;
    return out;
  }

  /** 把当前插值态推给全部部件（顺序：灯 → 天空 → 云 → 地表材质 → 雨雪 → 雾 → 镜头雨滴 → 闪电 → 曝光 → GodRays）。 */
  private _apply(): void {
    if (!this._q.effects) return; // W8：off 档只跑状态机 —— 不写灯 / 天 / 云 / 曝光 / 地表 / 后处理 / 任何特效
    const s = this._state;
    const flash = clamp01(this._lightning.flashLevel);
    // W6：闪电本体显隐 = !_hidden && _boltVisible（setHidden 优先；页面 / 外部用 setLightningBoltVisible 关几何而不关整体闪照）；
    // 无活闪光时它自己的 execute 零编码早退。每帧喂当前相机（Scene 只在渲染期注入，这里保证 preRender 里手动
    // lightning.strike() 时本体也已有相机可取落点）。
    if (this._bolt) {
      this._bolt.show = !this._hidden && this._boltVisible;
      this._bolt.updateCamera(this._camera as unknown as BoltCameraLike);
    }
    // W2-R5：体积云宿主时灯光 / 天空的闪电脉冲压低（VC_FLASH_PULSE_SCALE 0.35）；旧 CloudLayer / 无云分支 pulse === flash，逐位不变。
    // 传进 _applyLights / _applySky 的 pulse 只改这两处：首盏灯直射强度增益、向闪电色插值、天空 sunIntensity 增益；
    // 云分支（含 setLightningFlash）仍拿原值 flash（不缩放）。
    const pulse = this._volumeCloud ? flash * VC_FLASH_PULSE_SCALE : flash;
    this._applyLights(s, pulse);
    this._applySky(s, pulse);
    this._applyCloud(s, flash);
    this._applySurface(s);
    this._applyPrecip(s);
    this._applyFog();
    this._applyVolumetricFog();
    this._applyLens(s);
    this._applyLightning(s, flash);
    this._applyExposure(s);
    this._applyGodRays(s);
  }

  /** W1-R1：每帧下发地表材质态（湿 / 积雪限速读数 + 降水强度）；LightingPass 缺省全 0 → 输出逐位不变。 */
  private _applySurface(s: WeatherState): void {
    if (!this._q.wetSurface) return; // W8：low / off 从不调 setWeatherSurface（无湿膜 / 积雪 / 积水）
    this._surfaceHost()?.setWeatherSurface?.({
      wetness: s.wetness,
      snowCover: s.snowCover,
      // W8：medium 无涟漪 / 溅水（precipIntensity 恒 0；wetness / snowCover 照传）；high 照旧 = max(雨, 雪)
      precipIntensity: this._q.wetRipples ? Math.max(s.rainIntensity, s.snowIntensity) : 0,
    });
  }

  /** 灯光：第 0 盏（太阳）直射 × sunScale × (1 + flash·1.2) 并向闪电色插值；所有灯 ambient × ambientScale。 */
  private _applyLights(s: WeatherState, flash: number): void {
    const lights = this._scene.lights;
    for (let i = 0; i < lights.length; i++) {
      const light = lights[i];
      const base = this._lightBase.get(light) ?? this._snapshotLight(light);
      light.ambientIntensity = base.ambientIntensity * s.ambientScale;
      if (i !== 0) continue;
      light.intensity = base.intensity * s.sunScale * (1 + flash * FLASH_SUN_GAIN);
      const c = base.color;
      const col = light.color; // 就地写（不每帧新建数组；下游灯光 UBO 有逐位去重）
      col[0] = c[0] + (FLASH_COLOR[0] - c[0]) * flash;
      col[1] = c[1] + (FLASH_COLOR[1] - c[1]) * flash;
      col[2] = c[2] + (FLASH_COLOR[2] - c[2]) * flash;
    }
  }

  /**
   * 天空：`sunIntensity = base × (SKY_SUN_FLOOR + (1 − SKY_SUN_FLOOR)·sunScale^SKY_SUN_POWER) × (1 + flash·0.6)`
   * （sunScale = 1 → 旧式 ×1 不变；低 sunScale 比旧线性更暗 → 雷暴 / 雨的低层晴空蓝带压暗）；不动星空强度。
   */
  private _applySky(s: WeatherState, flash: number): void {
    const sky = this._sky;
    if (!sky || this._skyBase === null) return;
    const sun = Math.max(0, s.sunScale);
    const v = this._skyBase * (SKY_SUN_FLOOR + (1 - SKY_SUN_FLOOR) * Math.pow(sun, SKY_SUN_POWER)) * (1 + flash * FLASH_SKY_GAIN);
    if (sky.sunIntensity !== v) sky.sunIntensity = v; // 只在变化时写：避免每帧触发 skyView LUT 重算
  }

  /**
   * 云：coverage / 风向风速 / show + tintHigh = base × (1 − 0.6·darkness) × (0.2 + 0.8·ambientScale) × (1 + flash·0.8)；
   * tintLow 同式再 × mix(1.0, 0.72, darkness) 并向青灰冷色 (0.78, 0.84, 1.0) 偏 darkness×0.35（F2 乌云底）+ setOvercast。
   */
  private _applyCloud(s: WeatherState, flash: number): void {
    // W2：体积云宿主走独立分支（不碰旧 CloudLayer 的 setter / 来向角换算）；下面整段旧分支逐位不变。
    if (this._volumeCloud) { this._applyVolumeCloud(s, flash); return; }
    const c = this._cloud;
    const base = this._cloudBase;
    if (!c || !base) return;
    // 稳态（值没变）不调 setter：CloudLayer 的每个 setter 都会重算派生几何并重传 UBO。
    if (c.coverage !== s.cloudCover) c.setCoverage(s.cloudCover);
    const windDeg = this._cloudWindDeg(c, s);
    if (c.windDeg !== windDeg || c.windSpeed !== s.windSpeedMs) c.setWind(windDeg, s.windSpeedMs);
    const k = (1 - 0.6 * s.cloudDarkness) * (CLOUD_AMBIENT_FLOOR + (1 - CLOUD_AMBIENT_FLOOR) * s.ambientScale)
      * (1 + flash * FLASH_CLOUD_GAIN);
    const lo = base.tintLow, hi = base.tintHigh, curLo = c.tintLow, curHi = c.tintHigh;
    // W1-R1（F2）：云底更暗更冷（darkness=0 → extra=1、cool=0 → 与旧公式逐位相同）。
    const d = s.cloudDarkness;
    const extra = 1 + (CLOUD_LOW_DARK_MIN - 1) * d;      // mix(1.0, 0.72, darkness)
    const cool = d * CLOUD_LOW_COLD_MIX;                 // 向冷色偏一点的权重
    const loScale = k * extra;
    const loR = (lo[0] * (1 - cool) + CLOUD_LOW_COLD[0] * cool) * loScale;
    const loG = (lo[1] * (1 - cool) + CLOUD_LOW_COLD[1] * cool) * loScale;
    const loB = (lo[2] * (1 - cool) + CLOUD_LOW_COLD[2] * cool) * loScale;
    if (curLo[0] !== loR || curLo[1] !== loG || curLo[2] !== loB
        || curHi[0] !== hi[0] * k || curHi[1] !== hi[1] * k || curHi[2] !== hi[2] * k) {
      c.setTint([loR, loG, loB], [hi[0] * k, hi[1] * k, hi[2] * k]);
    }
    // W1-R1：云量过载（B 路 CloudLayer.setOvercast 可选 API；缺省 0 = 现状）。
    this._applyOvercast(s);
    c.setShow(!this._hidden && s.cloudCover > 0.02);
  }

  /**
   * W2 体积云分支：把同一份天气状态写给 `VolumetricClouds`（结构宿主 `VolumeCloudHost`）。
   * - 天气：`setWeatherState({ cloudCover, cloudDarkness, cloudType, windDirDeg, windSpeedMs, show })` —— 风直接给状态里的
   *   「真北起顺时针吹向」原值（`VolumetricClouds` 自己换局部东 / 北分量），不做旧分支那套来向角换算；
   *   `show = !hidden && cloudCover > 0.02`；
   * - 光照：`setLighting({ sunIntensity: sky ? sky.sunIntensity : SUN_FALLBACK, ambient: lights[0].color × lights[0].ambientIntensity })`
   *   （`_applySky` 已先写好晴天 / 阴雨 / 闪光后的 `sky.sunIntensity`；无天空回 `SUN_FALLBACK = 5.5`、无灯 `ambient = [0, 0, 0]`；
   *   场景坏值兜底：非有限 / 负的 `sunIntensity` 回 `SUN_FALLBACK`，光照各通道收进 `[0, VC_LIGHT_MAX]`）；
   *   W2-R3 起同时带 `hazeColor`（远场大气透视霾色）= `_fogCur.tint`（当前天气雾色，线性 rgb，与 FogEffect 同一个派生量）；
   * - 闪电：`setLightningFlash(flash)`（`flash = clamp01(lightning.flashLevel)`，云内照亮用；不缩放）。
   * - 云型过渡（W2-R5）：**过渡中**且起止云型不同时 `setWeatherState` 额外带 `cloudTypeMix: { from, to, t }`（`t` = 过渡进度 0..1 连续值，
   *   不是 0.5 阈值的离散 `cloudType`；稳态 / 同型不传；改目标时的起点与起始权重见 `_nextCloudMix`）。
   * 稳态（值没变）不重复调 setter —— 照旧分支「稳态不调」的风格：体积云 setter 只存值 + 标脏，省掉无谓的脏标记 / 历史重置。
   */
  private _applyVolumeCloud(s: WeatherState, flash: number): void {
    const host = this._volumeCloud;
    if (!host) return;
    // W2-R5：云型混合 —— 过渡中且起止云型不同才带 cloudTypeMix（from / to = 混合端点，t = 0..1 连续进度，不是 0.5 阈值离散值）。
    // 稳态 / 过渡结束 / 起止同型：mix = null → 不带该字段（只传离散 cloudType）。
    let mix: VolumeCloudTypeMix | null = null;
    const m = this._vcMix;
    if (m && this._dur > 0) {
      const p = Math.min(1, Math.max(0, this._t / this._dur));
      // t = t0 + (1 − t0)·p ∈ [0, 1]（再钳一次防浮点越界；宿主对越界值抛 RangeError）
      mix = { from: m.from, to: m.to, t: Math.min(1, Math.max(0, m.t0 + (1 - m.t0) * p)) };
    }
    const w: VolumeCloudWeather = {
      cloudCover: s.cloudCover, cloudDarkness: s.cloudDarkness, cloudType: s.cloudType,
      windDirDeg: s.windDirDeg, windSpeedMs: s.windSpeedMs,
      show: !this._hidden && s.cloudCover > 0.02,
      ...(mix ? { cloudTypeMix: mix } : {}),
    };
    const pw = this._vcWeather;
    const pm = pw?.cloudTypeMix;
    if (!pw || pw.cloudCover !== w.cloudCover || pw.cloudDarkness !== w.cloudDarkness || pw.cloudType !== w.cloudType
        || pw.windDirDeg !== w.windDirDeg || pw.windSpeedMs !== w.windSpeedMs || pw.show !== w.show
        || (pm?.from ?? null) !== (mix?.from ?? null) || (pm?.to ?? null) !== (mix?.to ?? null)
        || (pm?.t ?? null) !== (mix?.t ?? null)) {
      this._vcWeather = w;
      host.setWeatherState({
        cloudCover: w.cloudCover, cloudDarkness: w.cloudDarkness, cloudType: w.cloudType,
        windDirDeg: w.windDirDeg, windSpeedMs: w.windSpeedMs, show: w.show,
        ...(mix ? { cloudTypeMix: { from: mix.from, to: mix.to, t: mix.t } } : {}),
      });
    }
    const lights = this._scene.lights;
    const l0 = lights.length > 0 ? lights[0] : null;
    const chan = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? (v > VC_LIGHT_MAX ? VC_LIGHT_MAX : v) : 0);
    const amb: Rgb = l0
      ? [chan(l0.color[0] * l0.ambientIntensity), chan(l0.color[1] * l0.ambientIntensity), chan(l0.color[2] * l0.ambientIntensity)]
      : [0, 0, 0];
    // 场景坏值兜底：天空 sunIntensity 非有限 / 负值 → SUN_FALLBACK（晴天基准）；超过上界 → 钳到 VC_LIGHT_MAX。
    const rawSun = this._sky ? this._sky.sunIntensity : SUN_FALLBACK;
    const sunIntensity = typeof rawSun === 'number' && Number.isFinite(rawSun) && rawSun >= 0
      ? (rawSun > VC_LIGHT_MAX ? VC_LIGHT_MAX : rawSun)
      : SUN_FALLBACK;
    // W2-R3：远场大气透视的霾色 = 当前天气雾色（线性 rgb）—— 与 FogEffect 混向的天空雾色是同一个派生量 `_fogCur.tint`
    // （晴天 = 晴空霾色、雷暴 = 中性化后的暗灰、雾预设 = 雾色；过渡 / 中途改目标时随派生量逐帧线性变化；fog:false 也照算）。
    // 否则体积云拿到的是模块内部的晴天蓝霾色，雷暴 / 雨的远云被染成亮蓝碎点。通道同样收进 [0, VC_LIGHT_MAX]。
    const t = this._fogCur.tint;
    const haze: Rgb = [chan(t[0]), chan(t[1]), chan(t[2])];
    const pl = this._vcLight;
    if (!pl || pl.sunIntensity !== sunIntensity
        || pl.ambient[0] !== amb[0] || pl.ambient[1] !== amb[1] || pl.ambient[2] !== amb[2]
        || pl.hazeColor[0] !== haze[0] || pl.hazeColor[1] !== haze[1] || pl.hazeColor[2] !== haze[2]) {
      this._vcLight = { sunIntensity, ambient: amb, hazeColor: haze };
      host.setLighting({
        sunIntensity, ambient: [amb[0], amb[1], amb[2]], hazeColor: [haze[0], haze[1], haze[2]],
      });
    }
    if (this._vcFlash !== flash) {
      this._vcFlash = flash;
      host.setLightningFlash(flash);
    }
    // W6（云内方位照亮）：落点取闪电本体最近一次落点（归一化 ECEF）；强度 dirFlash = max(flash, bolt.flashLevel)
    //   - flash = _lightning.flashLevel（只喂整层 setLightningFlash / _vcFlash 与灯 / 天 / 云脉冲，逐位不变）；
    //   - bolt.flashLevel = 本体自己的多回击时间表（直接 bolt.strike() 不驱动 LightningEffect 包络时，云照样按本体回击方位发亮；
    //     自然雷击 / __weather.strike() 时两者同源、dirFlash 取两者较大）。
    // 方位门控：只有 _hidden、无本体（lightningBolt:false / 未注入）、尚无落点、或 dirFlash ≤ 0.0005（余辉指数尾 e^-40 仍 > 0，
    // 阈值与 _applyLightning 的 decaying 同口径）才传 (null, 0)。注意**不看 bolt.show**：setLightningBoltVisible(false) 只关几何
    // 本体，不关云内方位照亮 / 整屏闪白（隔离观测时可借它去掉折线干扰）。
    const bolt = this._bolt;
    const boltFlash = bolt ? clamp01(bolt.flashLevel) : 0;
    const dirFlash = Math.max(flash, boltFlash);
    const origin = bolt !== null && !this._hidden ? bolt.lastStrikeOriginEcef : null;
    if (origin != null && origin.length >= 3 && dirFlash > 0.0005
        && Number.isFinite(origin[0]) && Number.isFinite(origin[1]) && Number.isFinite(origin[2])) {
      host.setLightningBolt?.([origin[0], origin[1], origin[2]], dirFlash);
    } else {
      host.setLightningBolt?.(null, 0);
    }
  }

  /**
   * 天气风向（吹向，真北起顺时针）→ `CloudLayer.setWind` 的「来向角」。
   * `CloudLayer` 的漂移偏移直接加在切平面噪声坐标上，所以图案朝 `−(cos deg, sin deg)` 走；
   * 其 0°/90° 参考基是云层自己的 `eastDir` / `northDir`（不一定是真东 / 真北）。这里先算真东 / 真北的
   * 吹向矢量，投到云层基得到来向的 (east, north) 分量，再取 atan2 → 云与雨雪朝同一方向漂。
   */
  private _cloudWindDeg(c: CloudLayer, s: WeatherState): number {
    const p = this._camera.position;
    const enu = enuBasisFromNormalizedEcef(p.x, p.y, p.z);
    const rad = s.windDirDeg * Math.PI / 180;
    const dE = Math.sin(rad), dN = Math.cos(rad);
    const dot = (a: readonly [number, number, number], b: readonly [number, number, number]): number =>
      a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const ed = c.eastDir, nd = c.northDir;
    // 吹向矢量在云层基上的分量（东、北）→ 取反 = 来向
    const driftE = dE * dot(ed, enu.east) + dN * dot(ed, enu.north);
    const driftN = dE * dot(nd, enu.east) + dN * dot(nd, enu.north);
    const deg = Math.atan2(-driftN, -driftE) * 180 / Math.PI;
    return deg < 0 ? deg + 360 : deg;
  }

  /** 雨 / 雪：强度与显隐、受光色、世界风（平均风 + 阵风）、相机与深度视图。 */
  private _applyPrecip(s: WeatherState): void {
    const rain = s.rainIntensity, snow = s.snowIntensity;
    const w = this._rain, sn = this._snow;
    w.setIntensity(rain);
    sn.setIntensity(snow);
    w.show = !this._hidden && rain > PRECIP_SHOW_MIN;
    sn.show = !this._hidden && snow > PRECIP_SHOW_MIN;
    // W4 受光色（每帧按当前状态算，交给 Weather.setLighting；雨 / 雪交叉淡变时两个实例并存、各自的强度连续 —— 见构造处 anchored）：
    //   颜色 = 太阳色·sunScale·kSun + 天光色·ambientScale·1 + 雾色·fogAmount（kSun 在 Weather 内：雨 0.35 / 雪 0.25）
    // - 太阳项取首盏灯：_applyLights 已把强度写成 基准·sunScale·(1 + flash·增益)、颜色向闪电色插值 → 这里用「当前 / 基准」
    //   的比值当 sunScale（页面把灯的绝对强度设成多少都不影响标定；闪电时雨丝跟着灯一起亮）；无灯回状态 sunScale 与白光；
    // - 天光色 = 粒子基色（雨偏冷蓝 / 雪近白）× ambientScale（阴灰、雷暴暗、雪亮白）；
    // - 雾色 = 状态 fogColor（晴亮蓝 / 阴灰 / 雷暴暗蓝 / 雪亮白）× PRECIP_FOG_LIGHT；
    // - 太阳方向 = −lights[0].direction（灯的 direction 是光行进方向）→ 前向散射：迎着太阳看雨丝发亮、背光不增。
    // 取代 W1 的 tint 公式（不再 setColor）；场景坏读数（NaN / 负 / 超上界）收进 [0, PRECIP_LIGHT_MAX]，不让一帧坏读数打断更新。
    const lights = this._scene.lights;
    const l0 = lights.length > 0 ? lights[0] : null;
    const lb = l0 ? (this._lightBase.get(l0) ?? this._snapshotLight(l0)) : null;
    const chan = (v: number): number => (typeof v === 'number' && Number.isFinite(v) ? Math.min(PRECIP_LIGHT_MAX, Math.max(0, v)) : 0);
    let sunScale = s.sunScale;
    const sunColor: Rgb = [1, 1, 1];
    let sunDir: Rgb | null = null;
    if (l0) {
      if (lb && lb.intensity > 1e-9 && Number.isFinite(l0.intensity)) sunScale = Math.max(0, l0.intensity / lb.intensity);
      sunColor[0] = chan(l0.color[0]); sunColor[1] = chan(l0.color[1]); sunColor[2] = chan(l0.color[2]);
      const d = l0.direction;
      if (d && Number.isFinite(d[0]) && Number.isFinite(d[1]) && Number.isFinite(d[2])) {
        const h = Math.hypot(d[0], d[1], d[2]);
        if (h > 1e-9) sunDir = [-d[0] / h, -d[1] / h, -d[2] / h];
      }
    }
    const amb = chan(s.ambientScale);
    const fogC = s.fogColor;
    const lighting = (tint: readonly [number, number, number]): WeatherLighting => ({
      sunColor, sunScale,
      ambient: [chan(tint[0] * amb), chan(tint[1] * amb), chan(tint[2] * amb)],
      fog: [chan(fogC[0]), chan(fogC[1]), chan(fogC[2])],
      fogAmount: PRECIP_FOG_LIGHT,
      ...(sunDir ? { sunDir } : {}),
    });
    // W8：粒子受光色属 precipLit（low 档旧粒子不受光 → 从不调 setLighting；medium / high 照旧：太阳 / 天光 / 雾色 / 前向散射）。
    if (this._q.precipLit) {
      w.setLighting(lighting(RAIN_TINT));
      sn.setLighting(lighting(SNOW_TINT));
    }
    const speed = Math.max(0, s.windSpeedMs + s.gustMs * weatherGust(this._time));
    w.setWind({ dirDeg: s.windDirDeg, speedMs: speed });
    sn.setWind({ dirDeg: s.windDirDeg, speedMs: speed });
    const depthView = this._scene.gbufferPass ? this._scene.gbufferPass.textures.depthView : null;
    for (const fx of [w, sn]) {
      fx.setCamera(this._camera);
      fx.setDepthView(depthView);
    }
  }

  /**
   * 雾（W1-R1）：能见度模式新入口 —— σ / maxOpacity / skyVeil / 高度层标高都取按过渡进度线性插值的派生量
   * （σ 不再由插值后的能见度反推）；雾色是**线性辐射**：`hazeColor·(1−w) + fogColor·kf·w`，kf 见
   * WeatherMath.weatherFogTintFactor（阴雨雷暴 = 天光倍率；浓雾区平滑过渡到 0.30 + 0.70·ambientScale），
   * 由 σ 归一化权重 w 混合。FogEffect 位于 TAA 后的 HDR 场景 RT、postProcess（曝光 × ACES × gamma）之前，
   * 线性混合后由后处理统一转到显示域（显示器雾色 ≈ 仿真 toneRgb(fogColor·kf, 曝光)）。
   * 天空侧与地形侧用同一个雾色 → 地平线不出现双色墙；近地平线抬升量让天空侧雾量与 maxOpacity 衔接。
   */
  private _applyFog(): void {
    const fog = this._fog;
    if (!fog) return;
    fog.show = !this._hidden;
    const d = this._fogCur;
    // W1-R1-R4：端点雾场（σ / H / floor 各端点固定值 + 权重）逐像素线性混合；maxOpacity / mist 是当前（线性）标量。
    fog.setFogFields(this._fogPieces, d.maxOpacity, d.mist);
    // W2-R2：天空雾量仰角 E0 —— setFogFields 每帧把天空公式（含 E0）复位为缺省，所以体积云宿主在它之后重设收紧的 E0；
    // 旧 CloudLayer 分支保持缺省 E0（不调 setter，命令流不变）；复用的雾若构造时就是非缺省 E0，这里替它守住原值。
    if (this._fogHasE0 && (this._volumeCloud !== null || this._fogSkyE0 !== WEATHER_FOG_SKY_E0_RAD)) {
      (fog as unknown as FogSkyE0Host).setSkyVeilE0(this._fogSkyE0);
    }
    // 近地平线抬升：端点值（晴 0、雷暴 0、阴 0.25 …）按进度线性插值 —— 天空各量（skyVeil / skyB / lift）全为端点线性。
    fog.setSkyVeil(d.skyVeil, d.horizonLift, d.skyB);
    // 线性域雾色（端点值按过渡进度线性插值；见 computeFogTint）。
    fog.setColor(d.tint);
    // W5-D1：太阳内散射 / 流动噪声 / 流时间 —— 必须在 setColor 之后每帧下发（FogEffect 的这些状态不被 setFogFields / setColor 复位）。
    this._applyFogScatterFlow(fog);
  }

  /**
   * W5-D1：雾的散射 / 流动逐帧下发（旧雾实现没有这些方法时 `?.` 逐项跳过，不抛错）。
   * - 散射：sunDir = 指向太阳单位向量（优先 `sky.sunDirection`，否则 −lights[0].direction）；sunColor = 首盏灯当前颜色（线性；
   *   闪电时已向冷白插值）；gain = `FogDerived.scatterGain`（端点按 FOG_SCATTER_GAIN 查表、过渡线性插值）。太阳在相机
   *   地平线及以下（dot(相机径向, sunDir) ≤ 0）、无灯、无方向或 gain ≤ 0 → `setScatter(null)`（旧输出逐位不变）。
   * - 流动：amplitude = `FogDerived.flowAmp`（FOG_FLOW_AMP，过渡线性插值；0 → null 关闭），风取状态 `windDirDeg / windSpeedMs`（吹向）。
   * - 流时间 = 系统累计 `_time`（只由 update(dt) 推进 → 可确定性复现）。
   */
  private _applyFogScatterFlow(fog: FogEffect): void {
    const q = this._q;
    if (!q.fogScatter && !q.fogFlow) return;                 // W8：low 档两特性皆无 → 从不调 setScatter / setFlow / setFlowTime
    const s = this._state;
    const d = this._fogCur;
    const fh = fog as unknown as FogScatterHost;
    if (q.fogScatter) {
      let scatter: FogScatter | null = null;
      const sun = this._sunDirTowardSun();
      const lights = this._scene.lights;
      const l0 = lights.length > 0 ? lights[0] : null;
      if (sun !== null && l0 !== null && d.scatterGain > 0 && this._sunElevationSin(sun) > 0) {
        const c = l0.color;
        if (c && Number.isFinite(c[0]) && Number.isFinite(c[1]) && Number.isFinite(c[2])) {
          scatter = { sunDir: [sun[0], sun[1], sun[2]], sunColor: [c[0], c[1], c[2]], gain: d.scatterGain };
        }
      }
      fh.setScatter?.(scatter);
    }
    if (q.fogFlow) {
      fh.setFlow?.(d.flowAmp > 0 ? { amplitude: d.flowAmp, windDirDeg: s.windDirDeg, windSpeedMs: s.windSpeedMs } : null);
      fh.setFlowTime?.(this._time);
    } else {
      fh.setFlow?.(null);                                     // W8 medium：散射照常、流动关（下发 setFlow(null)；不调 setFlowTime）
    }
  }

  /**
   * 波 F-E1：froxel 体积雾逐帧下发（仅 `_vfog` 存在时；缺省 / 非 high 档 / off 档直接 return → 每帧零调用）。
   * - σ_vf = 天空雾消光 σ × {@link VOLUMETRIC_FOG_SIGMA_GAIN}（0 = 模块 execute 零编码早退）；
   * - 标高 = 雾高度层 `heightScaleM >= 1` 时用雾层；否则用 {@link VOLUMETRIC_FOG_UNIFORM_HEIGHT_M}（无分层天气的等效薄幕）；
   * - 参考海拔 = 端点雾场第一段的 floorAltM（构造时 `fogFloorAltM` 选项 / 地形估算），无雾场时回 `_fogFloorCache` / 0；
   * - 噪声幅度 = `min(FROXEL_FOG_NOISE_MAX_AMP, flowAmp)`（与雾流动同一状态量，上限 0.25）；
   * - 环境项 = 雾色 tint × σ_vf × {@link VOLUMETRIC_FOG_AMBIENT_GAIN}（线性 RGB 每米内散射）；
   * - 太阳项：sunDir = `_sunDirTowardSun()`（与雾散射 / GodRays 同源）；sunColor = 首盏灯色 × 灯强；
   *   gain = σ_vf × {@link VOLUMETRIC_FOG_SUN_GAIN}；无太阳 / 无灯 → `setSun(null, …)` 关闭太阳项；
   * - 风取状态 `windDirDeg / windSpeedMs`；显隐随 `_hidden`；
   * - 阴影源（波 H-C）= `scene.shadow.receiverBinding()`（CSSM 级联阴影，喂给 froxel 注入的太阳项；未启用 / 无 caster / 未就绪 → null
   *   → 雾无影）；桩场景没有 `shadow` 字段时按 null 下发；同一对象引用每帧零开销（VolumetricFog.setShadowSource 身份比较）。
   */
  private _applyVolumetricFog(): void {
    const vf = this._vfog;
    if (!vf) return;
    vf.show = !this._hidden;
    const d = this._fogCur;
    const s = this._state;
    const sigmaVf = d.sigma * d.vfSigmaGain;
    const hv = d.heightScaleM >= 1 ? d.heightScaleM : VOLUMETRIC_FOG_UNIFORM_HEIGHT_M;
    const piece0 = this._fogPieces.length > 0 ? this._fogPieces[0] : null;
    const floorAlt = piece0 !== null && typeof piece0.floorAltM === 'number' ? piece0.floorAltM : (this._fogFloorCache ?? 0);
    vf.setFog({
      sigmaPerM: sigmaVf, heightScaleM: hv, baseAltM: floorAlt,
      noiseAmp: Math.min(FROXEL_FOG_NOISE_MAX_AMP, d.flowAmp),
      ambientColor: [d.tint[0] * sigmaVf * d.vfAmbK, d.tint[1] * sigmaVf * d.vfAmbK, d.tint[2] * sigmaVf * d.vfAmbK],
    });
    const sun = this._sunDirTowardSun();
    const lights = this._scene.lights;
    const l0 = lights.length > 0 ? lights[0] : null;
    const c = l0 ? l0.color : null;
    if (sun !== null && l0 !== null && c !== null
        && Number.isFinite(c[0]) && Number.isFinite(c[1]) && Number.isFinite(c[2])) {
      const li = typeof l0.intensity === 'number' && Number.isFinite(l0.intensity) ? l0.intensity : 1;
      vf.setSun([sun[0], sun[1], sun[2]], [c[0] * li, c[1] * li, c[2] * li], sigmaVf * d.vfSunK);
    } else {
      vf.setSun(null, [0, 0, 0], 0);
    }
    vf.setWind(s.windDirDeg, s.windSpeedMs);
    // 波 H-C：froxel 太阳项的 CSSM 阴影源。测试桩 _scene 可能没有 shadow 字段 / receiverBinding 方法 → 可选防御，一律不抛。
    const shadowHost = (this._scene as Partial<Scene>).shadow;
    const shadowSrc = shadowHost && typeof shadowHost.receiverBinding === 'function' ? shadowHost.receiverBinding() : null;
    vf.setShadowSource(shadowSrc);
  }

  /**
   * W7：镜头雨滴强度（仅 `lens:true` 时存在）：`lensDropletIntensity({ rainIntensity, snowIntensity, elevationDot })` =
   * clamp01(rain × smoothstep(−0.1, 0.45, dot(normalize(camera.direction), normalize(camera.position))))；雪系数 0、雨 0 恒 0。
   * 显隐随 `_hidden`（隐藏时 EffectManager 跳过该 pass，不下发格式也不调 execute）。
   */
  private _applyLens(s: WeatherState): void {
    const lens = this._lens;
    if (!lens) return;
    lens.show = !this._hidden;
    const cam = this._camera as unknown as LensDropletsCameraLike;
    const elevationDot = lensCameraElevationDot(cam.position, cam.direction);
    lens.setIntensity(lensDropletIntensity({ rainIntensity: s.rainIntensity, snowIntensity: s.snowIntensity, elevationDot }));
  }

  /**
   * D2a：GodRays 天气策略（仅接管宿主存在时；不 import postprocessing 层）。每帧：
   * - `postProcess.setSunDirection(指向太阳单位方向)`（与天空 / 雾散射同一个艺术太阳；null = 无 → 清空覆盖）；
   * - `godRays.intensity = 快照基准 intensity × GOD_RAYS_INTENSITY_SCALE[state.preset]`（表按预设查，过渡中点在 0.5 切换）；
   * - `godRays.threshold = 快照基准 threshold × GOD_RAYS_THRESHOLD_SCALE[state.preset]`（阴雨 / 雾压低源像素门槛；晴 / 雷暴 1）；
   * - `godRays.weight = 快照基准 weight × GOD_RAYS_WEIGHT_SCALE[state.preset]`（加大每步 march 贡献；晴 / 雷暴 1）；
   * - `godRays.softLimit = GOD_RAYS_SOFT_LIMIT[state.preset]`（波 F-B 过曝软限幅**绝对值** k，非倍率；仅当宿主有该可选字段时写，
   *   旧宿主 / 旧桩跳过不抛；0 = 关闭逐位不变；晴 / 雷暴 0）；
   * - `godRays.enabled = !hidden && scale > 0 && 太阳仰角 sin > GOD_RAYS_MIN_ELEVATION_SIN && 太阳投影在画面内（|NDC| ≤ 1）`。
   * 不写 decay / density / tint（destroy 按快照整份写回，含 enabled / intensity / threshold / weight / softLimit（有该字段时））。
   */
  private _applyGodRays(s: WeatherState): void {
    const host = this._godRaysHost;
    const base = this._godRaysBase;
    if (!host || !base) return;
    const sun = this._sunDirTowardSun();
    host.setSunDirection?.(sun);
    const gr = host.godRays;
    if (!gr) return;
    const scale = presetLookup(GOD_RAYS_INTENSITY_SCALE, s.preset);
    gr.intensity = base.intensity * scale;
    gr.threshold = base.threshold * presetLookup(GOD_RAYS_THRESHOLD_SCALE, s.preset);
    gr.weight = base.weight * presetLookup(GOD_RAYS_WEIGHT_SCALE, s.preset);
    // 波 F-B：过曝软限幅（可选字段）：直接取表值（**绝对值 k，不是倍率** —— 构造快照 base.softLimit 缺省 0，乘基准会恒 0 从未生效）；
    // 仅当宿主对象真的有 softLimit 字段时写（旧宿主 / 旧桩跳过，逐位不变不抛）。destroy 仍按快照 gb.softLimit ?? 0 恢复。
    if ('softLimit' in gr) gr.softLimit = presetLookup(GOD_RAYS_SOFT_LIMIT, s.preset);
    const on = !this._hidden && scale > 0 && sun !== null
      && this._sunElevationSin(sun) > GOD_RAYS_MIN_ELEVATION_SIN && this._isSunInView(sun);
    gr.enabled = on;
  }

  /** 指向太阳的单位方向（归一化 ECEF）：优先 `sky.sunDirection`，否则 −lights[0].direction（灯的 direction 是光传播方向）；都无 → null。 */
  private _sunDirTowardSun(): Rgb | null {
    const sky = this._sky as unknown as { sunDirection?: unknown } | null;
    const sd = sky && sky.sunDirection;
    if (Array.isArray(sd) && sd.length >= 3) {
      const sx = Number(sd[0]), sy = Number(sd[1]), sz = Number(sd[2]);
      if (Number.isFinite(sx) && Number.isFinite(sy) && Number.isFinite(sz)) {
        const h = Math.hypot(sx, sy, sz);
        if (h > 1e-9) return [sx / h, sy / h, sz / h];
      }
    }
    const lights = this._scene.lights;
    const d = lights.length > 0 ? lights[0].direction : null;
    if (d && Number.isFinite(d[0]) && Number.isFinite(d[1]) && Number.isFinite(d[2])) {
      const h = Math.hypot(d[0], d[1], d[2]);
      if (h > 1e-9) return [-d[0] / h, -d[1] / h, -d[2] / h];
    }
    return null;
  }

  /** 太阳在相机所在地的仰角正弦 = dot(相机径向单位向量, sunDir)；相机位置缺失 / 非有限 / 零 → 1（不剔除）。 */
  private _sunElevationSin(sunDir: readonly [number, number, number]): number {
    const p = this._camera.position as { x?: number; y?: number; z?: number } | null | undefined;
    const px = p ? p.x : undefined, py = p ? p.y : undefined, pz = p ? p.z : undefined;
    if (typeof px !== 'number' || typeof py !== 'number' || typeof pz !== 'number'
        || !Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) return 1;
    const h = Math.hypot(px, py, pz);
    if (!(h > 1e-9)) return 1;
    return (px * sunDir[0] + py * sunDir[1] + pz * sunDir[2]) / h;
  }

  /** 太阳方向是否在画面内：与 PostProcessManager.projectSunDirection 同一套列主序 viewProj 投影；w ≤ 0（背后）/ 无矩阵 → false。 */
  private _isSunInView(dir: readonly [number, number, number]): boolean {
    const m = (this._camera as unknown as { viewProjectionMatrix?: { values?: ArrayLike<number> } }).viewProjectionMatrix?.values;
    if (!m || m.length < 16) return false;
    const sx = dir[0], sy = dir[1], sz = dir[2];
    const cx = m[0] * sx + m[4] * sy + m[8] * sz + m[12];
    const cy = m[1] * sx + m[5] * sy + m[9] * sz + m[13];
    const cw = m[3] * sx + m[7] * sy + m[11] * sz + m[15];
    if (!(cw > 0)) return false;
    const nx = cx / cw, ny = cy / cw;
    return Math.abs(nx) <= GOD_RAYS_SCREEN_MARGIN && Math.abs(ny) <= GOD_RAYS_SCREEN_MARGIN;
  }

  /** W6：闪电本体的只读 G-Buffer 深度 getter（抗 resize：每次画时重查 scene.gbufferPass；桩场景 / 无 G-Buffer → null = 无深度测试管线）。 */
  private _boltDepthGetter(): () => GPUTextureView | null {
    return () => {
      const gb = this._scene.gbufferPass as unknown as
        { getDepthView?: () => GPUTextureView | null; textures?: { depthView?: GPUTextureView } } | null;
      if (!gb) return null;
      if (typeof gb.getDepthView === 'function') return gb.getDepthView() ?? null;
      return gb.textures?.depthView ?? null;
    };
  }

  /** W6：闪电本体的云底高（米）：体积云宿主 `stats().bottomM` 优先，否则缺省 3900（`BOLT_DEFAULT_BOTTOM_M`）。 */
  private _resolveBoltBottomM(): number {
    const vc = this._volumeCloud;
    if (vc) {
      try {
        const st = vc.stats() as unknown as { bottomM?: unknown };
        if (typeof st.bottomM === 'number' && Number.isFinite(st.bottomM)) return st.bottomM;
      } catch (err) {
        console.error('[WeatherSystem] 读取 volumeCloud.stats() 的云底高失败，闪电几何回落缺省云底:', err);
      }
    }
    return BOLT_DEFAULT_BOTTOM_M;
  }

  /** 闪电：rate > 0 时自动节拍（meanInterval = 60 / rate）+ 自推进；无雷时仅让余辉衰减完。 */
  private _applyLightning(s: WeatherState, flash: number): void {
    const l = this._lightning;
    const rate = s.lightningPerMin;
    if (rate > 0) {
      l.params.meanIntervalSec = 60 / rate;
      if (!l.autoStep) l.autoStep = true;
      l.show = !this._hidden;
      return;
    }
    l.params.meanIntervalSec = 0;
    const decaying = flash > 0.0005;
    if (l.autoStep !== decaying) l.autoStep = decaying;
    l.show = decaying && !this._hidden;
  }

  /** 曝光：`postProcess.exposure = base × exposureScale`（无 postProcess 跳过）。 */
  private _applyExposure(s: WeatherState): void {
    if (this._exposureHost && this._exposureBase !== null) {
      this._exposureHost.exposure = this._exposureBase * s.exposureScale;
    }
  }

  // ── 公开 API ───────────────────────────────────────────────────────────────

  /** 当前插值态（只读副本：改它不影响系统）。 */
  get state(): WeatherState {
    return cloneWeatherState(this._state);
  }

  /** 目标态（过渡终点；只读副本）。 */
  get target(): WeatherState {
    return cloneWeatherState(this._target);
  }

  /** 过渡进度 0..1（无过渡 / 已稳定 = 1）。 */
  get transition(): number {
    return this._dur > 0 ? Math.min(1, this._t / this._dur) : 1;
  }

  /** 当前插值态所属预设名（`< 50%` 取起点预设，之后取终点预设）。 */
  get preset(): WeatherPresetName {
    return this._state.preset;
  }

  /** W8：当前天气质量档（构造期定；`'off' | 'low' | 'medium' | 'high'`，缺省 `'high'`）。 */
  get quality(): WeatherQuality {
    return this._quality;
  }

  /** 闪电闪光联动强度 0..1（`LightningEffect.flashLevel`；供 HUD / 检查脚本读）。 */
  get lightningFlash(): number {
    return this._lightning.flashLevel;
  }

  /** 自建的闪电特效（只读引用：页面可手动 `strike()` 或改 `envelope` 节奏；生命周期归本系统）。 */
  get lightning(): LightningEffect {
    return this._lightning;
  }

  /** W6：闪电几何本体（自建或注入的 `LightningBolt`；`lightningBolt:false` 且未注入 / destroy 后为 null）。只读引用。 */
  get lightningBolt(): LightningBolt | null {
    return this._bolt;
  }

  /**
   * W6 R2：开关闪电**几何本体**（缺省 true）。立即把 `bolt.show` 设为 `!_hidden && on`，之后每帧 `_apply()` 保持该组合，
   * 不再覆盖这里设置的值。`false` 时：本体不绘几何（EffectManager 跳过 / 零编码），但 `lightning.strike()` 的整屏闪白、
   * 云内方位照亮（仍用本体最近一次落点 + `max(lightning.flashLevel, bolt.flashLevel)`）、灯光 / 天空 / 云脉冲与 `onStrike`
   * 雷声照常；`setLightningBoltVisible(true)` 后恢复几何。`setHidden(true)` 期间恒隐藏（`_hidden` 优先），恢复隐藏后回到本标志。
   * `lightningBolt:false`（无本体）或注入复用 / destroy 后调用：只改标志、不抛错、不新建本体。
   */
  setLightningBoltVisible(on: boolean): void {
    this._boltVisible = !!on;
    if (this._bolt) this._bolt.show = !this._hidden && this._boltVisible;
  }

  /** W6 R2：闪电几何本体的开关标志（见 {@link setLightningBoltVisible}；缺省 true，`setHidden` 不改变它）。 */
  get lightningBoltVisible(): boolean {
    return this._boltVisible;
  }

  /** W7：镜头雨滴（仅构造选项 `lens: true` 时非 null；destroy 后为 null）。只读引用。 */
  get lensDroplets(): LensDroplets | null {
    return this._lens;
  }

  /** 波 F-E1：froxel 体积雾（仅 `quality: 'high'` 且构造选项 `volumetricFog: true` 时非 null；缺省 / 其余档 / destroy 后为 null）。只读引用。 */
  get volumetricFog(): VolumetricFog | null {
    return this._vfog;
  }

  /**
   * 一键隐藏 / 恢复本系统驱动的可见特效（雨、雪、闪电、云、雾）：用于「无天气」对照截图。
   * 只影响 `show` 开关 —— 状态机、过渡、灯光 / 天空 / 曝光照常；复用的雾在 `destroy()` 时恢复它原来的 `show`。
   */
  setHidden(hidden: boolean): void {
    const v = !!hidden;
    if (v === this._hidden || this._destroyed) return;
    this._hidden = v;
    this._apply();
  }

  /** 当前是否处于隐藏态（见 {@link setHidden}）。 */
  get hidden(): boolean {
    return this._hidden;
  }

  /** 是否已销毁。 */
  get destroyed(): boolean {
    return this._destroyed;
  }

  /**
   * 平滑切到内置预设。`transitionSec`（缺省 8 s）：从当前插值态过渡到该预设（W2-R8：云量按感知配速 `coverAtProgress`，其余线性）；0 = 立即生效。
   * 未知预设名抛 RangeError（不改状态）；系统已销毁则忽略。
   */
  setPreset(name: WeatherPresetName, opts: { transitionSec?: number } = {}): void {
    if (!isWeatherPresetName(name)) throw new RangeError(`WeatherSystem.setPreset: 未知预设 ${String(name)}`);
    this._retarget(cloneWeatherState(WEATHER_PRESETS[name]), opts ? opts.transitionSec : undefined);
  }

  /**
   * 设置目标态（部分字段）：以 `partial.preset`（或当前目标预设）的预设值为底，叠 `partial` 后净化
   * （越界钳制 / 非有限回退 / 未知预设名忽略），再从当前插值态平滑过渡 `transitionSec`（缺省 8 s）。
   * 例：`setState({ preset: 'rain', windDirDeg: 90 })`、`setState({ lightningPerMin: 6 }, { transitionSec: 2 })`。
   */
  setState(partial: Partial<WeatherState>, opts: { transitionSec?: number } = {}): void {
    if (!partial || typeof partial !== 'object') throw new TypeError('WeatherSystem.setState: 需要 Partial<WeatherState>');
    const name: WeatherPresetName = isWeatherPresetName(partial.preset) ? partial.preset : this._target.preset;
    const merged = sanitizeWeatherState({ ...WEATHER_PRESETS[name], ...partial, preset: name });
    this._retarget(merged, opts ? opts.transitionSec : undefined);
  }

  /**
   * W1-R1-R4：当前端点雾场的只读副本（≤3 个，权重之和 1；`{ sigma, heightM, floorAltM, weight }`）。
   * 逐像素局部消光 = `blendFogFields(weather.fogFieldBlend, hPixel, hCamera)`（WeatherMath，与着色器同式）。
   */
  get fogFieldBlend(): WeightedFogField[] {
    return this._fogPieces.map((p) => ({ ...p }));
  }

  /**
   * 每帧推进（页面在 `viewer.preRender` 里调用）：`dt`（秒）钳到 [0, 0.1]；先按时间推进插值，再把当前态
   * 推给灯光 / 天空 / 云 / 雨雪 / 雾 / 闪电 / 曝光。幂等可重入；已销毁则忽略。
   */
  update(dt: number): void {
    if (this._destroyed) return;
    const step = typeof dt === 'number' && Number.isFinite(dt) ? Math.min(WEATHER_MAX_DT_SEC, Math.max(0, dt)) : 0;
    this._time += step;
    if (this._dur > 0) {
      this._t += step;
      // 浮点容差：80 步 × 0.1 s 之类的累加会停在 7.999999999999989（比 dur 小 ~1e-14），按已到达终点收敛。
      if (this._t + 1e-9 >= this._dur) {
        this._state = cloneWeatherState(this._target);
        this._t = 0;
        this._dur = 0;
        this._vcMix = null;                              // W2-R5：过渡结束 → 稳态，不再传云型混合
        this._fogCur = cloneFogDerived(this._fogTo);
        // 过渡结束：端点雾场坍缩回单端点（目标场，权重 1；floor 沿用该端点过渡期间使用的值，自动估算随相机变化也不跳）。
        const lastPiece = this._fogPieces[this._fogPieces.length - 1];
        this._fogPieces = [{ sigma: this._fogTo.sigma, heightM: this._fogTo.heightScaleM, floorAltM: lastPiece ? lastPiece.floorAltM : this._resolveFogFloor(), weight: 1 }];
        this._fogPieceW0 = [1];
        this._fogPieceW1 = [1];
      } else {
        const p = this._t / this._dur;
        this._state = lerpWeatherState(this._from, this._target, p);
        // W2-R8：云量走「感知配速」（其余字段仍线性）—— 稀疏积云段加快、云盖成形带（云量 0.64 → 0.90）放慢，
        // 把过渡中的画面变化速率摊平；lerpWeatherState 返回新对象，可直接覆写。见 WeatherMath.coverAtProgress。
        this._state.cloudCover = coverAtProgress(this._from.cloudCover, this._target.cloudCover, p);
        this._fogCur = lerpFogDerived(this._fogFrom, this._fogTo, p);
        // 端点雾场权重随进度线性推进（每个像素的 σ_local 对 p 线性）。
        for (let i = 0; i < this._fogPieces.length; i++) {
          this._fogPieces[i].weight = this._fogPieceW0[i] + (this._fogPieceW1[i] - this._fogPieceW0[i]) * p;
        }
      }
    } else {
      this._state = cloneWeatherState(this._target);
    }
    // 地表湿 / 积雪：限速逼近目标态（不随 8 s 线性插值）；state() 读数反映限速后的值。
    this._wetness = approachRate(this._wetness, this._target.wetness, step, WEATHER_WET_RISE_PER_SEC, WEATHER_WET_FALL_PER_SEC);
    this._snowCover = approachRate(this._snowCover, this._target.snowCover, step, WEATHER_SNOW_RISE_PER_SEC, WEATHER_SNOW_FALL_PER_SEC);
    this._state.wetness = this._wetness;
    this._state.snowCover = this._snowCover;
    this._apply();
  }
}

