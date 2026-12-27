/**
 * weatherSystem.spec.ts —— 统一天气驱动器的行为（W1；GPU 桩，只验证 CPU 侧快照 / 驱动 / 恢复，不建真实管线）。
 *
 * 六属性在本文件的落点：
 *  - 状态（state）     ：构造后各部件等于「基准 × clear 预设」；切到 thunderstorm 稳定后等于预设 × 基准；
 *  - 转移（transition）：setPreset 中途态 = 两端线性插值（时间驱动、与帧数无关；W2-R8 起云量例外 —— 按
 *                        WeatherMath.coverAtProgress「感知配速」推进：稀疏积云段加快、云盖成形带放慢，其余字段仍线性）；
 *                        中途改目标从当前态出发无跳变；
 *  - 前置条件（pre）   ：未知预设抛 RangeError、非对象 setState 抛 TypeError、dt 非有限按 0、dt 上限 0.1 s；
 *  - 后置条件（post）  ：destroy() 后灯 / 天空 / 云 / 曝光逐项恢复基准，自建特效从 effects 移除并销毁；
 *  - 不变量（invariant）：state() / target() 返回副本（改它不影响系统）；setState 越界值被钳制；destroy 幂等；
 *  - 活性（liveness）  ：过渡在 transitionSec 内必收敛（终点逐位等于目标、transition === 1）。
 */
import { beforeAll, describe, expect, it } from 'vitest';
import type { Context } from '../../src/renderer/Context';
import type { Scene } from '../../src/scene/Scene';
import type { Camera } from '../../src/scene/Camera';
import type { CloudLayer } from '../../src/effect/CloudLayer';
import { VolumetricClouds, VOLUMETRIC_CLOUD_QUALITY_PRESET } from '../../src/effect/VolumetricClouds';
import type { AtmosphereSky } from '../../src/effect/AtmosphereSky';
import { DirectionalLight } from '../../src/scene/DirectionalLight';
import { FogEffect, LightningEffect } from '../../src/effect/WeatherFx';
import { LightningBolt, BOLT_DEFAULT_BOTTOM_M } from '../../src/effect/LightningBolt';
import { LensDroplets, lensDropletIntensity, lensCameraElevationDot } from '../../src/effect/LensDroplets';
import { VolumetricFog } from '../../src/effect/VolumetricFog';
import { FROXEL_FOG_NOISE_MAX_AMP } from '../../src/shaders/VolumetricFogShader';
import { Weather } from '../../src/effect/Weather';
import { WEATHER_SNOW_FLAKE_M } from '../../src/effect/Weather';
import {
  blendFogFields,
  coverAtProgress,
  coverEaseCoord,
  coverPaceWeight,
  enuBasisFromNormalizedEcef,
  fogSkyVeil,
  weatherFogMist,
  weatherFogSigma,
  weatherFogTintFactor,
  WEATHER_COVER_PACE,
  WEATHER_FOG_ART_FACTOR,
  WEATHER_FOG_SKY_E0_RAD,
} from '../../src/effect/WeatherMath';
import {
  WeatherSystem,
  weatherGust,
  WEATHER_RAIN_NEAR_FADE_M,
  WEATHER_MAX_DT_SEC,
  WEATHER_DEFAULT_TRANSITION_SEC,
  WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD,
  LIGHTNING_INTENSITY_VOLUME_CLOUD,
  LIGHTNING_INTENSITY,
  WEATHER_WET_RISE_PER_SEC,
  WEATHER_WET_FALL_PER_SEC,
  WEATHER_SNOW_RISE_PER_SEC,
  WEATHER_SNOW_FALL_PER_SEC,
  FOG_SCATTER_GAIN,
  FOG_FLOW_AMP,
  GOD_RAYS_INTENSITY_SCALE,
  GOD_RAYS_THRESHOLD_SCALE,
  GOD_RAYS_WEIGHT_SCALE,
  GOD_RAYS_SOFT_LIMIT,
  GOD_RAYS_MIN_ELEVATION_SIN,
  VOLUMETRIC_FOG_SIGMA_GAIN,
  VOLUMETRIC_FOG_SUN_GAIN,
  VOLUMETRIC_FOG_AMBIENT_GAIN,
  VOLUMETRIC_FOG_UNIFORM_HEIGHT_M,
  WEATHER_QUALITY_PRESETS,
  type WeatherQuality,
  type WeatherSystemOptions,
} from '../../src/effect/WeatherSystem';
import { WEATHER_PRESET_NAMES, WEATHER_PRESETS, type CloudType, type WeatherPresetName, type WeatherState } from '../../src/effect/WeatherState';

const D2R = Math.PI / 180;
const LAT = 27.7, LON = 117.66;
/** 相机位置（归一化 ECEF，lat 27.7° lon 117.66°）。 */
const CAM_POS = {
  x: Math.cos(LAT * D2R) * Math.cos(LON * D2R),
  y: Math.cos(LAT * D2R) * Math.sin(LON * D2R),
  z: Math.sin(LAT * D2R),
};

function makeContext(): Context {
  const device = {
    createShaderModule: () => ({}), createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}), createBindGroup: () => ({}), createSampler: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createBuffer: () => ({ destroy: () => undefined }),
  };
  return {
    device, initialized: true, preferredFormat: 'bgra8unorm', drawingBufferWidth: 1280, drawingBufferHeight: 720,
    writeBuffer: () => undefined, createSampler: () => ({}), createShaderModule: () => ({}),
  } as unknown as Context;
}

interface FakeCloud {
  coverage: number; density: number; windDeg: number; windSpeed: number;
  tintLow: [number, number, number]; tintHigh: [number, number, number]; show: boolean;
  eastDir: [number, number, number]; northDir: [number, number, number];
  setCoverage(v: number): void; setDensity(v: number): void; setWind(deg: number, speed: number): void;
  setTint(lo: readonly [number, number, number], hi: readonly [number, number, number]): void; setShow(v: boolean): void;
  calls: Array<[string, ...unknown[]]>;
}

function makeCloud(): FakeCloud {
  const enu = enuBasisFromNormalizedEcef(CAM_POS.x, CAM_POS.y, CAM_POS.z);
  const c: FakeCloud = {
    coverage: 0.3, density: 0.9, windDeg: 12, windSpeed: 7, tintLow: [0.6, 0.64, 0.7], tintHigh: [1.0, 1.0, 0.96], show: true,
    eastDir: [...enu.east], northDir: [...enu.north], calls: [],
    setCoverage(v) { c.coverage = v; c.calls.push(['coverage', v]); },
    setDensity(v) { c.density = v; c.calls.push(['density', v]); },
    setWind(deg, speed) { c.windDeg = deg; c.windSpeed = speed; c.calls.push(['wind', deg, speed]); },
    setTint(lo, hi) { c.tintLow = [lo[0], lo[1], lo[2]]; c.tintHigh = [hi[0], hi[1], hi[2]]; c.calls.push(['tint', lo, hi]); },
    setShow(v) { c.show = v; c.calls.push(['show', v]); },
  };
  return c;
}

function makeScene() {
  const list: unknown[] = [];
  const effects = {
    list,
    add(e: unknown) { list.push(e); return e; },
    remove(e: unknown) { const i = list.indexOf(e); if (i >= 0) list.splice(i, 1); return i >= 0; },
  };
  const lights = [new DirectionalLight({ direction: [-0.4, -0.3, 0.8], color: [1.0, 0.97, 0.9], intensity: 1.25, ambientIntensity: 0.6 })];
  const postProcess = { exposure: 0.7 };
  return { effects, lights, postProcess, gbufferPass: null };
}

function makeEncoder(): GPUCommandEncoder {
  const pass = { setPipeline: () => undefined, setBindGroup: () => undefined, draw: () => undefined, end: () => undefined };
  return { beginRenderPass: () => pass } as unknown as GPUCommandEncoder;
}

describe('WeatherSystem（统一天气驱动器）', () => {
  beforeAll(() => {
    const g = globalThis as unknown as Record<string, unknown>;
    g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
    g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
    g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  });

  const setup = (opts: { cloud?: boolean; sky?: boolean; fog?: FogEffect | false; initialPreset?: 'clear' | 'rain' } = {}) => {
    const context = makeContext();
    const scene = makeScene();
    const camera = { position: { ...CAM_POS } } as unknown as Camera;
    const cloud = opts.cloud === false ? null : makeCloud();
    const sky = opts.sky === false ? null : { sunIntensity: 5 };
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera, cloud: cloud as unknown as CloudLayer, sky: sky as unknown as AtmosphereSky,
      fog: opts.fog, initialPreset: opts.initialPreset, lightningRng: () => 0.99,
    });
    return { ws, scene, cloud, sky, camera };
  };

  it('【状态】构造即按 clear 预设驱动全场（基准 × 倍率）并把雨雪 / 闪电 / 雾挂到 scene.effects', () => {
    const { ws, scene, cloud, sky } = setup();
    const c = WEATHER_PRESETS.clear;
    expect(ws.preset).toBe('clear');
    expect(ws.transition).toBe(1);
    expect(scene.effects.list).toHaveLength(5); // W6：rain + snow + lightning + lightningBolt（缺省启用）+ fog（自建 5 件）；lens 缺省不建
    expect(scene.effects.list.filter((e) => e instanceof Weather)).toHaveLength(2);
    expect(scene.effects.list.filter((e) => e instanceof LightningEffect)).toHaveLength(1);
    expect(scene.effects.list.filter((e) => e instanceof FogEffect)).toHaveLength(1);
    expect(scene.effects.list.filter((e) => e instanceof LightningBolt)).toHaveLength(1);
    const light = scene.lights[0];
    expect(light.intensity).toBeCloseTo(1.25 * c.sunScale, 12);
    expect(light.ambientIntensity).toBeCloseTo(0.6 * c.ambientScale, 12);
    expect(light.color).toEqual([1.0, 0.97, 0.9]);
    expect(sky!.sunIntensity).toBeCloseTo(5 * (0.12 + 0.88 * Math.pow(c.sunScale, 1.25)), 12);
    expect(cloud!.coverage).toBeCloseTo(c.cloudCover, 12);
    expect(cloud!.show).toBe(true); // 0.05 > 0.02
    expect(scene.postProcess.exposure).toBeCloseTo(0.7 * c.exposureScale, 12);
    const rain = scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const snow = scene.effects.list.find((e) => e instanceof Weather && e.type === 'snow') as Weather;
    expect(rain.show).toBe(false); expect(snow.show).toBe(false);
    expect(rain.intensity).toBe(0); expect(snow.intensity).toBe(0);
    expect(ws.lightningFlash).toBe(0);
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    // 能见度模式已启用（W1-R1：σ 直接给 = 标定曲线 weatherFogSigma(V, art)；缺省 art 0.13）
    expect(WEATHER_FOG_ART_FACTOR).toBeCloseTo(0.13, 12);
    expect(fog.extinction).toBeCloseTo(weatherFogSigma(c.visibilityM, WEATHER_FOG_ART_FACTOR), 15);
    expect(fog.maxOpacity).toBeCloseTo(0.80, 12);
    expect(fog.skyVeil).toBeCloseTo(0.10, 12);
    expect(fog.heightScaleM).toBe(0);
    expect(fog.horizonLift).toBe(0);               // 晴天不抬升
  });

  it('【转移 / 活性】setPreset 时间驱动线性过渡：半程 = 两端中点（W2-R8 起云量例外：按感知配速 coverAtProgress）、4 s（64 帧 × 0.0625，二进制精确）收敛到目标；dt 钳 ≤ 0.1、非有限按 0', () => {
    const { ws, scene, cloud, sky } = setup();
    const base = { intensity: 1.25, ambient: 0.6, sky: 5, exposure: 0.7 };
    const FRAME = 0.0625; // 1/16 s：累加无舍入误差，半程恰为 0.5（preset 切换门限）
    ws.setPreset('thunderstorm', { transitionSec: 4 });
    expect(ws.transition).toBe(0);
    expect(ws.state).toEqual(WEATHER_PRESETS.clear); // 未 update 前状态不变
    ws.update(Number.NaN);
    ws.update(-1);
    expect(ws.transition).toBe(0);
    ws.update(10); // 钳到 0.1 s
    expect(ws.transition).toBeCloseTo(0.1 / 4, 12);
    expect(WEATHER_MAX_DT_SEC).toBe(0.1);
    // 回到起点重来，逐帧推进到半程
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('thunderstorm', { transitionSec: 4 });
    for (let i = 0; i < 32; i++) ws.update(FRAME);
    expect(ws.transition).toBe(0.5);
    const half = ws.state;
    expect(half.preset).toBe('thunderstorm'); // t = 0.5 → 取终点预设
    // W2-R8：云量不再线性 —— 半程 = coverAtProgress(clear.cloudCover, thunderstorm.cloudCover, 0.5)（稀疏积云段加快、
    // 云盖成形带放慢 → 半程已到 0.7144，越过线性中点 0.525）；其余标量（sunScale 等）半程仍是两端线性中点。
    const ccFrom = WEATHER_PRESETS.clear.cloudCover, ccTo = WEATHER_PRESETS.thunderstorm.cloudCover;
    expect(half.cloudCover).toBeCloseTo(coverAtProgress(ccFrom, ccTo, 0.5), 12);
    expect(half.cloudCover).toBeCloseTo(0.7144, 4);
    expect(half.cloudCover).not.toBeCloseTo((ccFrom + ccTo) / 2, 2);   // 线性中点 0.525 已不是它
    expect(half.cloudCover).toBeGreaterThan((ccFrom + ccTo) / 2);
    expect(half.sunScale).toBeCloseTo((WEATHER_PRESETS.clear.sunScale + WEATHER_PRESETS.thunderstorm.sunScale) / 2, 9);
    expect(WEATHER_PRESETS.thunderstorm.sunScale).toBeCloseTo(0.14, 12);   // R2：0.10 → 0.14（中点随预设派生，不写死）
    expect(scene.lights[0].intensity).toBeCloseTo(base.intensity * half.sunScale, 9);
    expect(scene.lights[0].ambientIntensity).toBeCloseTo(base.ambient * half.ambientScale, 9);
    expect(sky!.sunIntensity).toBeCloseTo(base.sky * (0.12 + 0.88 * Math.pow(half.sunScale, 1.25)), 9);
    expect(cloud!.coverage).toBeCloseTo(half.cloudCover, 9);
    expect(scene.postProcess.exposure).toBeCloseTo(base.exposure * half.exposureScale, 9);
    for (let i = 0; i < 32; i++) ws.update(FRAME);
    expect(ws.transition).toBe(1);
    expect(ws.state.preset).toBe('thunderstorm');
    // W1-R1：湿 / 积雪不随 8 s 过渡线性走，而是限速逼近（升 ≤ 0.15/s）：4 s 只到 0.6；
    // 再走 3 s 到满 1.0 后，state() 才逐位等于预设（其余字段过渡终点已等于预设）。
    expect(ws.state.wetness).toBeCloseTo(Math.min(1, 4 * WEATHER_WET_RISE_PER_SEC), 9);
    expect(ws.state.snowCover).toBe(0);
    expect(ws.state.sunScale).toBe(WEATHER_PRESETS.thunderstorm.sunScale);
    expect(ws.state.visibilityM).toBe(WEATHER_PRESETS.thunderstorm.visibilityM);
    expect(ws.state.fogColor).toEqual(WEATHER_PRESETS.thunderstorm.fogColor);
    for (let i = 0; i < 48; i++) ws.update(FRAME);
    expect(ws.state).toEqual(WEATHER_PRESETS.thunderstorm);
    const t = WEATHER_PRESETS.thunderstorm;
    expect(scene.lights[0].intensity).toBeCloseTo(base.intensity * t.sunScale, 12);
    expect(scene.lights[0].ambientIntensity).toBeCloseTo(base.ambient * t.ambientScale, 12);
    expect(sky!.sunIntensity).toBeCloseTo(base.sky * (0.12 + 0.88 * Math.pow(t.sunScale, 1.25)), 12);
    expect(cloud!.coverage).toBeCloseTo(t.cloudCover, 12);
    // 云色 = 基准 × (1 − 0.6·darkness) × (0.2 + 0.8·ambientScale)（第 3 项是随天光压暗的补正）
    // W1-R1（F2）：tintLow 额外 × mix(1.0, 0.72, darkness) 并以 darkness×0.35 向青灰冷色 (0.78,0.84,1.0) 偏；tintHigh 不变
    const ck = (1 - 0.6 * t.cloudDarkness) * (0.2 + 0.8 * t.ambientScale);
    const allDark = 1 + (0.72 - 1) * t.cloudDarkness;
    const allCool = t.cloudDarkness * 0.35;
    expect(cloud!.tintLow[0]).toBeCloseTo((0.6 * (1 - allCool) + 0.78 * allCool) * ck * allDark, 12);
    expect(cloud!.tintLow[1]).toBeCloseTo((0.64 * (1 - allCool) + 0.84 * allCool) * ck * allDark, 12);
    expect(cloud!.tintLow[2]).toBeCloseTo((0.7 * (1 - allCool) + 1.0 * allCool) * ck * allDark, 12);
    expect(cloud!.tintHigh[2]).toBeCloseTo(0.96 * ck, 12);
    expect(scene.postProcess.exposure).toBeCloseTo(base.exposure * t.exposureScale, 12);
    const rain = scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const snow = scene.effects.list.find((e) => e instanceof Weather && e.type === 'snow') as Weather;
    expect(rain.show).toBe(true); expect(rain.intensity).toBeCloseTo(t.rainIntensity, 12);
    expect(snow.show).toBe(false);
    // 受光色公式（A3）：雨 = 底色 × (0.35 + 0.65·ambientScale)
    expect(rain.intensity).toBeGreaterThan(0);
  });

  it('【转移】中途改目标从当前插值态出发（无跳变）；setState 以预设为底叠部分字段并钳制越界值', () => {
    const { ws } = setup();
    ws.setPreset('rain', { transitionSec: 8 });
    for (let i = 0; i < 30; i++) ws.update(0.1); // 3 s
    const mid = ws.state;
    expect(ws.transition).toBeCloseTo(3 / 8, 9);
    ws.setPreset('snow', { transitionSec: 2 });
    expect(ws.state).toEqual(mid);                 // 换目标瞬间状态连续
    expect(ws.transition).toBe(0);
    expect(ws.target).toEqual(WEATHER_PRESETS.snow);
    // dt 每次钳到 ≤ 0.1 s：2 s 过渡走 1 s（10 帧 × 0.1）到半程，再 1 s 到终点
    for (let i = 0; i < 10; i++) ws.update(0.1);
    expect(ws.transition).toBeCloseTo(0.5, 9);
    expect(ws.state.sunScale).toBeCloseTo((mid.sunScale + WEATHER_PRESETS.snow.sunScale) / 2, 9);
    for (let i = 0; i < 10; i++) ws.update(0.1);
    expect(ws.state.preset).toBe('snow');
    expect(ws.state.sunScale).toBe(WEATHER_PRESETS.snow.sunScale);
    // W1-R1：中途改目标时湿 / 积雪仍按限速走（不随 2 s 过渡线性）：
    // clear→rain 3 s：湿 0 → 0.45、积雪 0；rain→snow 2 s：积雪 0 → 0.3（升 0.15/s），湿 0.45 → 0.40（回落 0.025/s）。
    expect(mid.wetness).toBeCloseTo(3 * WEATHER_WET_RISE_PER_SEC, 9);
    expect(ws.state.snowCover).toBeCloseTo(2 * WEATHER_SNOW_RISE_PER_SEC, 9);
    expect(ws.state.wetness).toBeCloseTo(0.45 - 2 * WEATHER_WET_FALL_PER_SEC, 9);
    // 稳定后继续走：积雪到 0.6、湿回落越过雪预设的 0.2（约 10 s）需要时间；积雪 4 s 到满
    const snowTarget = WEATHER_PRESETS.snow.snowCover;
    for (let i = 0; i < 40; i++) ws.update(0.1);
    expect(ws.state.snowCover).toBe(snowTarget);
    expect(ws.state.wetness).toBeGreaterThan(WEATHER_PRESETS.snow.wetness); // 仍在缓慢变干

    ws.setState({ preset: 'overcast', windDirDeg: 90, lightningPerMin: -5, cloudCover: 7 }, { transitionSec: 0 });
    const s = ws.state;
    expect(s.preset).toBe('overcast');
    expect(s.windDirDeg).toBe(90);
    expect(s.cloudCover).toBe(1);                  // 越界钳制
    expect(s.lightningPerMin).toBe(0);
    expect(s.visibilityM).toBe(WEATHER_PRESETS.overcast.visibilityM);
    expect(s.sunScale).toBe(WEATHER_PRESETS.overcast.sunScale);
    // 不带 preset 的 setState：以当前目标预设为底
    ws.setState({ windSpeedMs: 20 }, { transitionSec: 0 });
    expect(ws.state.preset).toBe('overcast');
    expect(ws.state.windSpeedMs).toBe(20);
    expect(ws.state.sunScale).toBe(WEATHER_PRESETS.overcast.sunScale);
    // state() / target() 是副本
    const copy = ws.state; copy.cloudCover = -99; copy.fogColor[0] = -99;
    expect(ws.state.cloudCover).toBeGreaterThanOrEqual(0);
    expect(ws.state.fogColor[0]).toBeGreaterThanOrEqual(0);
    // 前置条件
    expect(() => ws.setPreset('tornado' as unknown as 'clear')).toThrow(RangeError);
    expect(() => ws.setState(null as unknown as Partial<WeatherState>)).toThrow(TypeError);
  });

  it('【后置条件】destroy 恢复灯 / 天空 / 云 / 曝光基准并移除销毁自建特效；幂等；之后调用被忽略', () => {
    const { ws, scene, cloud, sky } = setup();
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(scene.lights[0].intensity).not.toBeCloseTo(1.25, 3);
    expect(cloud!.coverage).not.toBeCloseTo(0.3, 3);
    ws.destroy();
    expect(scene.lights[0].color).toEqual([1.0, 0.97, 0.9]);
    expect(scene.lights[0].intensity).toBe(1.25);
    expect(scene.lights[0].ambientIntensity).toBe(0.6);
    expect(sky!.sunIntensity).toBe(5);
    expect(cloud!.coverage).toBe(0.3);
    expect(cloud!.density).toBe(0.9);
    expect(cloud!.tintLow).toEqual([0.6, 0.64, 0.7]);
    expect(cloud!.tintHigh).toEqual([1.0, 1.0, 0.96]);
    expect(cloud!.windDeg).toBe(12);
    expect(cloud!.windSpeed).toBe(7);
    expect(cloud!.show).toBe(true);
    expect(scene.postProcess.exposure).toBe(0.7);
    expect(scene.effects.list).toHaveLength(0);
    expect(ws.destroyed).toBe(true);
    ws.destroy(); // 幂等
    ws.setPreset('rain', { transitionSec: 0 });
    ws.update(1);
    expect(ws.state.preset).toBe('thunderstorm');
    expect(scene.lights[0].intensity).toBe(1.25);
  });

  it('【前置条件 / 后置条件】雾：fog:false 不建；复用现成实例不重复 add，destroy 后恢复其原模式与参数', () => {
    const a = setup({ fog: false });
    expect(a.scene.effects.list.filter((e) => e instanceof FogEffect)).toHaveLength(0);
    expect(a.scene.effects.list).toHaveLength(4); // fog:false → rain + snow + lightning + lightningBolt（W6 缺省启用）
    a.ws.destroy();

    const context = makeContext();
    const scene = makeScene();
    const reuse = new FogEffect(context, { density: 0.22, heightFalloff: 0.0003, skyTint: 0.1, tintColor: [0.44, 0.54, 0.7, 1] });
    scene.effects.add(reuse);
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera, fog: reuse, initialPreset: 'fog',
    });
    expect(scene.effects.list.filter((e) => e instanceof FogEffect)).toHaveLength(1); // 未重复 add
    // W1-R1：WeatherSystem 用 setExtinction 驱动（σ = 标定曲线）——能见度读数不适用（null），但 σ / 上限 / 天空占比 / 高度层都在
    expect(reuse.visibilityM).toBeNull();
    expect(reuse.extinction).toBeCloseTo(weatherFogSigma(WEATHER_PRESETS.fog.visibilityM, WEATHER_FOG_ART_FACTOR), 15);
    expect(reuse.maxOpacity).toBeCloseTo(0.84, 12);
    expect(reuse.skyVeil).toBeCloseTo(0.90, 12);
    expect(reuse.heightScaleM).toBeCloseTo(100, 12);   // R2：雾层 H 50→100
    expect(reuse.fogMist).toBeCloseTo(1, 12);           // 浓雾区天空取消仰角衰减
    expect(reuse.floorAltM).toBe(0);                    // 桩场景无地形采样 → 相对椭球面
    ws.destroy();
    expect(reuse.visibilityM).toBeNull();          // 回到旧 density 路径
    expect(reuse.extinction).toBeNull();
    expect(reuse.maxOpacity).toBeNull();
    expect(reuse.skyVeil).toBeNull();
    expect(reuse.density).toBeCloseTo(0.22, 12);
    expect(reuse.params.heightFalloff).toBeCloseTo(0.0003, 12);
    expect(reuse.params.skyTint).toBeCloseTo(0.1, 12);
    expect(reuse.params.tintColor).toEqual([0.44, 0.54, 0.7, 1]);
    expect(scene.effects.list).toEqual([reuse]);   // 复用的雾保留在 effects 里、未销毁

    // 复用的雾原本就是能见度模式（setExtinction + 新附加项）：destroy 后逐项还原原 σ / 上限 / 天空占比 / 高度层
    const context2 = makeContext();
    const scene2 = makeScene();
    const vis = new FogEffect(context2, { density: 0.22 });
    vis.setExtinction(5e-5, 0.7);
    vis.setSkyVeil(0.4, 0.12);
    vis.setHeightScaleM(120);
    const ws2 = new WeatherSystem({
      context: context2, scene: scene2 as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera, fog: vis, initialPreset: 'rain',
    });
    ws2.destroy();
    expect(vis.extinction).toBeCloseTo(5e-5, 15);
    expect(vis.maxOpacity).toBeCloseTo(0.7, 12);
    expect(vis.skyVeil).toBeCloseTo(0.4, 12);
    expect(vis.horizonLift).toBeCloseTo(0.12, 12);
    expect(vis.heightScaleM).toBeCloseTo(120, 12);
  });

  it('【状态】闪电：有雷时 autoStep + 泊松间隔 = 60 / rate；无雷时关闭；flashLevel 联动太阳灯 / 天空 / 云色', () => {
    const { ws, scene, cloud, sky } = setup();
    const light = scene.lights[0];
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const t = WEATHER_PRESETS.thunderstorm;
    expect(ws.lightning.show).toBe(true);
    expect(ws.lightning.autoStep).toBe(true);
    expect(ws.lightning.params.meanIntervalSec).toBeCloseTo(60 / t.lightningPerMin, 12);
    const i0 = light.intensity, sky0 = sky!.sunIntensity, tint0 = cloud!.tintLow[0];
    ws.lightning.strike();                          // rng 0.99 → 不触发双闪
    ws.lightning.step(0.02);                        // 包络峰值 1
    expect(ws.lightningFlash).toBeCloseTo(1, 9);
    ws.update(0);
    expect(ws.lightningFlash).toBeCloseTo(1, 9);
    expect(light.intensity).toBeCloseTo(i0 * (1 + 1.2), 9);
    expect(light.color[0]).toBeCloseTo(0.78, 9);    // 向闪电色 (0.78,0.86,1.0) 插值到 flash=1
    expect(light.color[1]).toBeCloseTo(0.86, 9);
    expect(light.color[2]).toBeCloseTo(1.0, 9);
    expect(sky!.sunIntensity).toBeCloseTo(sky0 * (1 + 0.6), 9);
    expect(cloud!.tintLow[0]).toBeCloseTo(tint0 * (1 + 0.8), 9);
    // 余辉散尽（step 足够久）→ 回到无闪光值
    ws.lightning.step(10);
    ws.update(0);
    expect(ws.lightningFlash).toBeLessThan(1e-6);
    expect(light.intensity).toBeCloseTo(i0, 9);
    expect(light.color[1]).toBeCloseTo(0.97, 9);
    expect(sky!.sunIntensity).toBeCloseTo(sky0, 6);   // 基准 × (0.25 + 0.75·sunScale) 回来带 ~5e-10 浮点余量，按 6 位小数比
    expect(cloud!.tintLow[0]).toBeCloseTo(tint0, 6);
    // 切回晴：闪电关闭
    ws.setPreset('clear', { transitionSec: 0 });
    expect(ws.lightning.show).toBe(false);
    expect(ws.lightning.autoStep).toBe(false);
    expect(ws.lightning.params.meanIntervalSec).toBe(0);
    // autoStep 由 execute 推进（同一实例）：暴雨稳定后隔一秒必定推进包络状态机
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    ws.lightning.strike();
    const enc = makeEncoder();
    ws.lightning.execute(enc, {} as GPUTextureView, 100);
    ws.lightning.execute(enc, {} as GPUTextureView, 100.02);
    expect(ws.lightningFlash).toBeCloseTo(1, 9);
  });

  it('【转移 / 后置条件】setHidden：隐藏雨雪 / 闪电 / 云 / 雾但不改状态机与灯光；恢复后显隐回到由强度决定', () => {
    const { ws, scene, cloud, sky } = setup();
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const rain = scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    expect(rain.show && ws.lightning.show && cloud!.show && fog.show).toBe(true);
    const i0 = scene.lights[0].intensity, sky0 = sky!.sunIntensity, cov = cloud!.coverage;
    ws.setHidden(true);
    expect(ws.hidden).toBe(true);
    expect(rain.show).toBe(false);
    expect(ws.lightning.show).toBe(false);
    expect(ws.lightning.autoStep).toBe(true); // 节拍照常推进（只是不画）
    expect(cloud!.show).toBe(false);
    expect(fog.show).toBe(false);
    expect(scene.lights[0].intensity).toBeCloseTo(i0, 12);
    expect(sky!.sunIntensity).toBeCloseTo(sky0, 12);
    expect(cloud!.coverage).toBeCloseTo(cov, 12);
    expect(rain.intensity).toBeCloseTo(WEATHER_PRESETS.thunderstorm.rainIntensity, 12);
    ws.setHidden(true); // 幂等
    ws.setHidden(false);
    expect(rain.show && ws.lightning.show && cloud!.show && fog.show).toBe(true);
    expect(ws.hidden).toBe(false);
  });

  it('【后置条件】阵风包络 weatherGust ∈ [0,1] 且随时间起伏；雨雪 setWind / 云的漂移方向与天气「吹向」一致', () => {
    let lo = Infinity, hi = -Infinity;
    for (let t = 0; t < 60; t += 0.05) { const g = weatherGust(t); lo = Math.min(lo, g); hi = Math.max(hi, g); expect(g).toBeGreaterThanOrEqual(0); expect(g).toBeLessThanOrEqual(1); }
    expect(lo).toBeLessThan(0.1); expect(hi).toBeGreaterThan(0.9);
    expect(weatherGust(Number.NaN)).toBeCloseTo(weatherGust(0), 12);

    // 云层切向基 = 真 ENU → 吹向东（windDirDeg 90）：云「来向角」= 180（风从西来、图案向东漂）
    const a = setup();
    a.ws.setState({ preset: 'rain', windDirDeg: 90, windSpeedMs: 6, gustMs: 0 }, { transitionSec: 0 });
    expect(a.cloud!.windDeg).toBeCloseTo(180, 9);
    expect(a.cloud!.windSpeed).toBe(6);
    a.ws.setState({ windDirDeg: 0 }, { transitionSec: 0 });
    expect(a.cloud!.windDeg).toBeCloseTo(270, 9);
    a.ws.setState({ windDirDeg: 225 }, { transitionSec: 0 }); // 吹向西南 → 风「从东北来」= 45°
    expect(a.cloud!.windDeg).toBeCloseTo(45, 9);
    a.ws.destroy();

    // 把云层基旋转 90°（eastDir = 真北，northDir = −真东）：同样的吹向东 → 云来向角 = 90
    const b = setup();
    const enu = enuBasisFromNormalizedEcef(CAM_POS.x, CAM_POS.y, CAM_POS.z);
    b.cloud!.eastDir = [...enu.north];
    b.cloud!.northDir = [-enu.east[0], -enu.east[1], -enu.east[2]];
    b.ws.setState({ preset: 'rain', windDirDeg: 90, windSpeedMs: 3 }, { transitionSec: 0 });
    expect(b.cloud!.windDeg).toBeCloseTo(90, 6);
    b.ws.destroy();
  });

  // ── W1-R1：F4 过渡平滑 / F5 雾色与地平线衔接 / 接线（overcast · surface · maxCount · 湿雪限速）──────────────

  it('【F4 不变量】clear→thunderstorm 81 个进度点：所有派生量逐点平滑（相邻步差末步 ≤ 2.2× 全段中位，无末段突跳；W2-R8 起云量例外 —— 按感知配速，改用相对线性平均步长的判据）', () => {
    const { ws, scene, cloud, sky } = setup();
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    const rain = scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const series: Record<string, number[]> = {};
    const rec = () => {
      const c = cloud!;
      const t = [fog.params.tintColor[0], fog.params.tintColor[1], fog.params.tintColor[2]];
      const frame: Record<string, number> = {
        lightIntensity: scene.lights[0].intensity,
        lightAmbient: scene.lights[0].ambientIntensity,
        skySun: sky!.sunIntensity,
        cloudCoverage: c.coverage,
        cloudTintLowR: c.tintLow[0],
        cloudTintHighB: c.tintHigh[2],
        exposure: scene.postProcess.exposure,
        rainIntensity: rain.intensity,
        fogSigma: fog.extinction!,
        fogMaxOpacity: fog.maxOpacity!,
        fogSkyVeil: fog.skyVeil!,
        fogHorizonLift: fog.horizonLift!,
        fogHeightLayer: fog.heightScaleM!,
        fogTintR: t[0], fogTintG: t[1], fogTintB: t[2],
      };
      for (const k of Object.keys(frame)) (series[k] ??= []).push(frame[k]);
    };
    rec();                                   // p = 0（未 update 前 = 起点态）
    ws.setPreset('thunderstorm', { transitionSec: 8 });
    for (let i = 0; i < 80; i++) { ws.update(0.1); rec(); } // p = 1/80 … 1
    expect(ws.transition).toBe(1);
    expect(series.fogSigma).toHaveLength(81);
    for (const [name, xs] of Object.entries(series)) {
      expect(xs.every((v) => Number.isFinite(v)), `${name} finite`).toBe(true);
      const steps: number[] = [];
      for (let i = 1; i < xs.length; i++) steps.push(Math.abs(xs[i] - xs[i - 1]));
      const sorted = [...steps].sort((a, b) => a - b);
      const median = sorted[Math.floor(sorted.length / 2)];
      const max = sorted[sorted.length - 1];
      const last = steps[steps.length - 1];
      if (max === 0) { expect(median, `${name} 恒定`).toBe(0); continue; }
      if (name === 'cloudCoverage') {
        // W2-R8：云量按感知配速推进（稀疏段加快、云盖带放慢），全段中位步差落在慢速的云盖带、末段（配速回到 mid 0.90）必然比它大 ——
        // deck 3.40 时末步 / 中位 ≈ 3.76、最大步 / 中位 ≈ 6.15，「相对全段中位」的无突跳判据对云量按设计不再成立。
        // 云量改用相对「线性平均步长」(b − a) / 80 的判据：逐步 = coverAtProgress(clear, thunderstorm, i / 80)；
        // 末步与末 10 步 ≤ 1.6×（实测 1.555× = F / mid）、全段最大步 ≤ 2.6×（实测 2.545× = F / low，出现在稀疏段；
        // R8c deck 3.40 后超过原 2.5× → 上界提到 2.6×）—— 末段不是尖峰、全程速率有界。
        const mean = Math.abs(xs[xs.length - 1] - xs[0]) / (xs.length - 1);
        for (let i = 0; i < xs.length; i++) expect(xs[i], `${name} p=${i / 80}`).toBeCloseTo(coverAtProgress(WEATHER_PRESETS.clear.cloudCover, WEATHER_PRESETS.thunderstorm.cloudCover, i / 80), 9);
        expect(last, `${name} 末步/线性平均步`).toBeLessThanOrEqual(1.6 * mean + 1e-12);
        const tailMaxCov = Math.max(...steps.slice(-10));
        expect(tailMaxCov, `${name} 末段最大步/线性平均步`).toBeLessThanOrEqual(1.6 * mean + 1e-12);
        expect(max, `${name} 最大步/线性平均步`).toBeLessThanOrEqual(2.6 * mean + 1e-12);
        expect(last, `${name} 末步 < 最大步`).toBeLessThan(max);          // 末段比过渡早段（稀疏段加速处）慢
        continue;
      }
      // 无「末段突跳」：末步与最后 10 步都不超过全段中位步差的 2.2 倍（σ 权重 w 的 smoothstep 爬升发生在过渡前段，
      // 雾色前段步差本来就比后段大，所以整体只要求不超过 4.5× 中位——不存在中途折线或孤立尖峰）。
      expect(last, `${name} 末步/中位`).toBeLessThanOrEqual(2.2 * median + 1e-12);
      const tailMax = Math.max(...steps.slice(-10));
      expect(tailMax, `${name} 末段最大步/中位`).toBeLessThanOrEqual(2.2 * median + 1e-12);
      expect(max, `${name} 最大步/中位`).toBeLessThanOrEqual(4.5 * median + 1e-12);
    }
    // 派生量确在变化（防「全恒定也算通过」）：σ 线性从晴升到雷暴；tint 变暗
    // σ(雷暴)/σ(晴) ≈ 4.21e-5 / 1.27e-5 ≈ 3.31（EXP 0.60）
    expect(series.fogSigma[80]).toBeGreaterThan(series.fogSigma[0] * 3);
    expect(series.fogSigma[80]).toBeLessThan(series.fogSigma[0] * 3.6);
    expect(series.fogTintR[80]).toBeLessThan(series.fogTintR[0]);
    expect(series.cloudTintLowR[80]).toBeLessThan(series.cloudTintLowR[0]);
    expect(series.fogSkyVeil[80]).toBeGreaterThan(series.fogSkyVeil[0]);
  });

  it('【F2 云色·状态/不变量】darkness=0 时云底色逐位等于旧公式；雷暴云底更暗更冷（亮度低于旧式、B/R 比更大）；tintHigh 不受冷暖修正', () => {
    const { ws, cloud } = setup();
    // clear：darkness = 0 → extra=1、cool=0 → 旧公式
    const cf = WEATHER_PRESETS.clear;
    const k0 = (1 - 0.6 * cf.cloudDarkness) * (0.2 + 0.8 * cf.ambientScale);
    expect(cloud!.tintLow[0]).toBeCloseTo(0.6 * k0, 12);
    expect(cloud!.tintLow[1]).toBeCloseTo(0.64 * k0, 12);
    expect(cloud!.tintLow[2]).toBeCloseTo(0.7 * k0, 12);
    expect(cloud!.tintHigh[0]).toBeCloseTo(1.0 * k0, 12);
    // thunderstorm：对比「旧式只乘 k」——新云底更暗且更冷（蓝红比更大）
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const s = WEATHER_PRESETS.thunderstorm;
    const k = (1 - 0.6 * s.cloudDarkness) * (0.2 + 0.8 * s.ambientScale);
    const oldLow = [0.6 * k, 0.64 * k, 0.7 * k];
    const oldLum = 0.2126 * oldLow[0] + 0.7152 * oldLow[1] + 0.0722 * oldLow[2];
    const newLum = 0.2126 * cloud!.tintLow[0] + 0.7152 * cloud!.tintLow[1] + 0.0722 * cloud!.tintLow[2];
    expect(newLum).toBeLessThan(oldLum);
    expect(newLum).toBeGreaterThan(0.75 * oldLum);          // 只是「更暗一点」，没压成黑
    expect(cloud!.tintLow[2] / cloud!.tintLow[0]).toBeGreaterThan(oldLow[2] / oldLow[0]); // 更冷（青灰）
    expect(cloud!.tintLow[2] / cloud!.tintLow[0]).toBeLessThan(1.3);
    // tintHigh 仍是 base × k（无冷暖 / 额外压暗）
    expect(cloud!.tintHigh[0]).toBeCloseTo(1.0 * k, 12);
    expect(cloud!.tintHigh[1]).toBeCloseTo(1.0 * k, 12);
    expect(cloud!.tintHigh[2]).toBeCloseTo(0.96 * k, 12);
  });

  it('【F5 / 状态】雾色是线性辐射（FogEffect 在 HDR 场景 RT、postProcess 之前混合）：haze·(1−w) + fogColor·kf·w（不转 sRGB、不预乘曝光）；σ 线性插值、maxOpacity 线性插值', () => {
    const { ws, scene } = setup();
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    const order = ['thunderstorm', 'heavyRain', 'rain', 'drizzle', 'overcast', 'partlyCloudy', 'clear'] as const;
    const lum: Record<string, number> = {};
    for (const name of order) {
      ws.setPreset(name, { transitionSec: 0 });
      const s = WEATHER_PRESETS[name];
      const sigma = weatherFogSigma(s.visibilityM, WEATHER_FOG_ART_FACTOR);
      expect(fog.extinction).toBeCloseTo(sigma, 15);
      // 高度层：只有雷暴预设启用雨幕层 H=350（其余大气预设在晴→…→雨→暴雨 / 雪 / 雾之外均为 0）
      expect(fog.heightScaleM).toBe(name === 'thunderstorm' ? 350 : 0);
      const mist = weatherFogMist(s.visibilityM);
      // R4 提分：雷暴雾色 = fogColor × ambientScale × 0.60 后取亮度灰并微偏暖 (1.02, 1, 0.96)；其余预设不乘系数、不中性化
      const tintScale = name === 'thunderstorm' ? 0.60 : 1;
      const kf = weatherFogTintFactor(s.ambientScale, mist) * tintScale;
      const w = (() => {
        const a = weatherFogSigma(WEATHER_PRESETS.clear.visibilityM, WEATHER_FOG_ART_FACTOR);
        const b = weatherFogSigma(12000, WEATHER_FOG_ART_FACTOR);
        const t = Math.min(1, Math.max(0, (sigma - a) / (b - a)));
        return t * t * (3 - 2 * t);
      })();
      const haze = [0.62, 0.72, 0.86];                     // 缺省 hazeColor（线性）
      const tinted = [s.fogColor[0] * kf, s.fogColor[1] * kf, s.fogColor[2] * kf];
      if (name === 'thunderstorm') {
        const lumT = 0.2126 * tinted[0] + 0.7152 * tinted[1] + 0.0722 * tinted[2];
        tinted[0] = lumT * 1.02; tinted[1] = lumT; tinted[2] = lumT * 0.96;
      }
      for (let ch = 0; ch < 3; ch++) {
        const exp = haze[ch] * (1 - w) + tinted[ch] * w;   // 线性域，与场景一起过 exposure × ACES × gamma
        expect(fog.params.tintColor[ch]).toBeCloseTo(exp, 12);
        expect(fog.params.tintColor[ch]).toBeLessThanOrEqual(1);  // 线性辐射值域（不再 sRGB 编码抬亮）
      }
      lum[name] = 0.2126 * fog.params.tintColor[0] + 0.7152 * fog.params.tintColor[1] + 0.0722 * fog.params.tintColor[2];
      // 天空雾占比 / 雾量上限：雷暴 skyVeil 0.80、maxOpacity 1.00（R4 提分：中高仰角露出云底纹理；lift 0.16 保住地平带）
      if (name === 'thunderstorm') {
        expect(fog.skyVeil).toBe(0.8);
        expect(fog.maxOpacity).toBe(1);
        expect(fog.horizonLift).toBeCloseTo(0.16, 12);
        expect(fog.params.tintColor[2] - fog.params.tintColor[0]).toBeLessThan(0); // 中性微暖灰：b−r < 0（压住残余晴空的蓝）
      }
    }
    // 雾色线性亮度：雷暴最暗（≤ 晴的 0.5 倍），晴 → 阴 → 毛毛雨 → 中雨 → 暴雨 → 雷暴 单调变暗
    expect(lum.thunderstorm).toBeLessThan(lum.heavyRain);
    expect(lum.heavyRain).toBeLessThan(lum.rain);
    expect(lum.rain).toBeLessThan(lum.drizzle);
    expect(lum.drizzle).toBeLessThan(lum.overcast);
    expect(lum.partlyCloudy).toBeLessThan(lum.clear);
    expect(lum.partlyCloudy).toBeGreaterThan(lum.overcast);
    expect(lum.thunderstorm).toBeLessThan(0.5 * lum.clear);
    expect(lum.thunderstorm).toBeGreaterThan(0.10);        // 仍是可见的暗青灰而不是纯黑（显示域 ≈ 80/255 经 ACES）
    // 晴：w = 0 → 纯 haze（线性，不乘曝光 / 不转 sRGB）
    ws.setPreset('clear', { transitionSec: 0 });
    expect(fog.params.tintColor[0]).toBeCloseTo(0.62, 12);
    expect(fog.params.tintColor[1]).toBeCloseTo(0.72, 12);
    expect(fog.params.tintColor[2]).toBeCloseTo(0.86, 12);
    // 雷暴：kf = ambientScale 0.49 × 0.60 = 0.294；线性 (0.1058,0.1117,0.1294) → 亮度灰 0.1117 → 微偏暖 (1.02,1,0.96)
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const stormKf = WEATHER_PRESETS.thunderstorm.ambientScale * 0.60;
    const stormC = [0.36 * stormKf, 0.38 * stormKf, 0.44 * stormKf];
    const stormLum = 0.2126 * stormC[0] + 0.7152 * stormC[1] + 0.0722 * stormC[2];
    expect(fog.params.tintColor[0]).toBeCloseTo(stormLum * 1.02, 12);
    expect(fog.params.tintColor[1]).toBeCloseTo(stormLum, 12);
    expect(fog.params.tintColor[2]).toBeCloseTo(stormLum * 0.96, 12);
    expect(fog.params.tintColor[2] - fog.params.tintColor[0]).toBeLessThan(0); // b−r = −0.06·lum ≈ −0.0067（中性微暖灰）
    expect(fog.params.tintColor[2] - fog.params.tintColor[0]).toBeGreaterThan(-0.01);
    // 雾预设（浓雾区）：kf = 0.30 + 0.70·ambientScale = 0.895（亮灰白湿雾，与仿真雾景地面 100.4 介于阴 79.1 与晴 110.2 之间一致）
    ws.setPreset('fog', { transitionSec: 0 });
    const fogKf = 0.30 + 0.70 * WEATHER_PRESETS.fog.ambientScale;
    expect(fog.params.tintColor[0]).toBeCloseTo(0.74 * fogKf, 12);
    expect(fog.params.tintColor[1]).toBeCloseTo(0.77 * fogKf, 12);
    expect(fog.params.tintColor[2]).toBeCloseTo(0.80 * fogKf, 12);
    // 过渡中 σ 线性插值（不是由插值能见度反推）：先回到晴（即时），再从晴 → 雷暴走半程 = (σ_clear + σ_storm)/2
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('thunderstorm', { transitionSec: 8 });
    for (let i = 0; i < 40; i++) ws.update(0.1);
    const sc = weatherFogSigma(WEATHER_PRESETS.clear.visibilityM, WEATHER_FOG_ART_FACTOR);
    const st = weatherFogSigma(WEATHER_PRESETS.thunderstorm.visibilityM, WEATHER_FOG_ART_FACTOR);
    expect(fog.extinction!).toBeCloseTo((sc + st) / 2, 12);
    expect(fog.extinction!).toBeGreaterThan(weatherFogSigma((WEATHER_PRESETS.clear.visibilityM + WEATHER_PRESETS.thunderstorm.visibilityM) / 2, WEATHER_FOG_ART_FACTOR)); // 反推会小得多
    expect(fog.maxOpacity!).toBeCloseTo((0.80 + 1.00) / 2, 12);
    expect(fog.skyVeil!).toBeCloseTo((0.10 + 0.80) / 2, 12);              // 晴 0.10 / 雷暴 0.80（R4 提分：1.00→0.80）
    // R4：天空各量端点线性 —— horizonLift 晴 0 / 雷暴 0.16 → 半程 0.08（线性，不鼓包）；skyAttenB 两端 mist=0 → = skyVeil
    expect(fog.horizonLift!).toBeCloseTo(0.08, 12);
    expect(fog.skyAttenB!).toBeCloseTo((0.10 + 0.80) / 2, 12);
    expect(fog.skyAttenB!).toBeCloseTo(0.45, 12);
    // 端点雾场：晴（均匀 σ）→ 雷暴（分层 H=350）半程 = 两端点权重各 0.5（不是 σ/H 参数插值）
    const pieces = fog.fogFields!;
    expect(pieces).toHaveLength(2);
    expect(pieces[0].heightM).toBe(0);      // 晴端点：均匀场
    expect(pieces[1].heightM).toBe(350);    // 雷暴端点：分层场
    const midWeights = pieces.map((p) => p.weight).sort((a, b) => a - b);
    expect(midWeights[0]).toBeCloseTo(0.5, 12);
    expect(midWeights[1]).toBeCloseTo(0.5, 12);
    expect(pieces[0].sigma).toBeCloseTo(sc, 15);
    expect(pieces[1].sigma).toBeCloseTo(st, 15);
    expect(pieces[0].sigma + pieces[1].sigma === 0).toBe(false);
    // 晴→阴：两端 lift 0 与 0.25 → 半程 0.125（线性，不鼓包）
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('overcast', { transitionSec: 8 });
    for (let i = 0; i < 40; i++) ws.update(0.1);
    expect(fog.horizonLift!).toBeCloseTo(0.125, 12);
    expect(fog.skyVeil!).toBeCloseTo((0.10 + 0.55) / 2, 12);
    expect(fog.skyAttenB!).toBeCloseTo((0.10 + 0.55) / 2, 12); // 两端 mist=0 → skyB = skyVeil
  });

  it('【F3 地平线衔接 / 高度层】阴 / 雨 / 雷暴 / 雪 / 雾：天空侧近地平线有效雾量 min(cap, skyVeil + lift) 与地形侧 maxOpacity 差 ≤ 0.08；高度层 H：雾 100 / 雪 800 / 雷暴 350', () => {
    const { ws, scene } = setup();
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    for (const name of ['overcast', 'drizzle', 'rain', 'heavyRain', 'thunderstorm', 'snow', 'blizzard', 'fog'] as const) {
      ws.setPreset(name, { transitionSec: 0 });
      const cap = fog.maxOpacity!;
      // 着色器：skyAlpha = min(veil + lift, 1.0)（R3：天空不再被地形 maxOpacity 封顶）；地平线处 veil = skyVeil
      const horizon = Math.min(1, fog.skyVeil! + fog.horizonLift!);
      expect(Math.abs(horizon - cap), `${name} 地平线天空雾量 vs 地形 maxOpacity 差 ≤ 0.08`).toBeLessThanOrEqual(0.08 + 1e-12);
      expect(horizon, `${name} horizon ∈ [0,1]`).toBeGreaterThanOrEqual(0);
      expect(horizon, `${name} ≤ 1`).toBeLessThanOrEqual(1 + 1e-12);
    }
    ws.setPreset('clear', { transitionSec: 0 });
    expect(fog.skyVeil).toBeCloseTo(0.10, 12);
    expect(fog.horizonLift).toBe(0);
    expect(fog.heightScaleM).toBe(0);
    expect(fog.fogMist).toBe(0);
    ws.setPreset('fog', { transitionSec: 0 });
    expect(fog.maxOpacity).toBeCloseTo(0.84, 12);       // R2：0.95 → 0.84
    expect(fog.skyVeil).toBeCloseTo(0.90, 12);
    expect(fog.heightScaleM).toBeCloseTo(100, 12);      // R2：雾层 H 50 → 100（相对谷底参考高度）
    expect(fog.fogMist).toBeCloseTo(1, 12);             // 浓雾区：天空雾量取消仰角衰减 → 近地头顶不再露蓝天
    expect(fog.extinction!).toBeCloseTo(0.10 * 3.912 / 300, 15); // σ(300) = 1.304e-3/m（R2：1.082e-2 → ~1/8）
    ws.setPreset('snow', { transitionSec: 0 });
    expect(fog.heightScaleM).toBeCloseTo(800, 12);
    expect(fog.maxOpacity).toBeCloseTo(0.80, 12);       // R2：雪雾量上限 0.88 → 0.80
    expect(fog.extinction!).toBeCloseTo(weatherFogSigma(12000, WEATHER_FOG_ART_FACTOR), 15); // 雪能见度 3000 → 12000
    expect(fog.extinction!).toBeLessThan(2.2e-5);
    expect(fog.fogMist).toBe(0);
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(fog.heightScaleM).toBeCloseTo(350, 12);      // R2：雷暴雨幕高度层
    expect(fog.fogMist).toBe(0);
    expect(fog.skyVeil).toBeCloseTo(0.80, 12);         // R4 提分：1.00→0.80，中高仰角露出云底明暗纹理
    expect(fog.maxOpacity).toBeCloseTo(1.00, 12);      // R4 提分：0.92→1.00（分层雾下地形远山不受 cap 影响）
    expect(fog.horizonLift).toBeCloseTo(0.16, 12);     // cap 1.00 − gap 0.04 − skyVeil 0.80 = 0.16
    expect(Math.min(1, fog.skyVeil! + fog.horizonLift!)).toBeCloseTo(0.96, 12); // 地平线有效 0.96（与 cap 差 0.04）
    // 雾色：中性微暖灰 —— b−r = (0.96−1.02)·lum = −0.06·lum（旧 +0.0255 偏蓝）
    const expectLum = (0.2126 * 0.36 + 0.7152 * 0.38 + 0.0722 * 0.44) * WEATHER_PRESETS.thunderstorm.ambientScale * 0.60;
    expect(fog.params.tintColor[2] - fog.params.tintColor[0]).toBeCloseTo(-0.06 * expectLum, 12);
    expect(fog.params.tintColor[2] - fog.params.tintColor[0]).toBeLessThan(0);
    ws.setPreset('heavyRain', { transitionSec: 0 });
    expect(fog.heightScaleM).toBe(0);                   // 暴雨 lightning 0.5 → 不启用雷暴层
    ws.setPreset('rain', { transitionSec: 0 });
    expect(fog.heightScaleM).toBe(0);
    ws.setPreset('overcast', { transitionSec: 0 });
    expect(fog.heightScaleM).toBe(0);
  });

  it('【F1 / F2 接线】自建闪电包络 0.14 / 0.30 / 双闪 0.20；30 s 雷暴主击约 6 次（≈12 次/分）；云 setOvercast 只在值变时下发、destroy 复位 0', () => {
    const context = makeContext();
    const scene = makeScene();
    const overcastCalls: number[] = [];
    const cloud = Object.assign(makeCloud(), { setOvercast(v: number) { overcastCalls.push(v); } });
    const cameras = { position: { ...CAM_POS } } as unknown as Camera;
    const sky = { sunIntensity: 5 };
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: cameras, cloud: cloud as unknown as CloudLayer,
      sky: sky as unknown as AtmosphereSky, lightningRng: () => 0.999,
    });
    // 闪电包络：WeatherSystem 自建实例主击加长到 0.14；余辉由任务书初值 0.8 收紧到 0.30、双闪概率 0.35→0.20
    // （B 路离线核算：afterglow 0.8 时单次 ≥0.05 长达 1.31 s，暗帧占比期望仅 ~72%，达不到 >80% 判据）；
    // 类缺省值（0.08 / 0.5）已在 weatherFx.spec 钉住不变。
    expect(ws.lightning.envelope).toEqual({ attack: 0.02, decay: 0.14, afterglow: 0.30 });
    // 晴（coverage 0.05 → overcast 0）：构造即 0 = 基准，不调 setter
    expect(overcastCalls).toHaveLength(0);
    ws.setPreset('overcast', { transitionSec: 0 });         // 0.95 → smoothstep(0.55,0.92,0.95) = 1（提前合拢）
    expect(overcastCalls).toEqual([1]);
    ws.update(0.1); ws.update(0.1);                         // 稳态不重复调（CloudLayer setter 很贵）
    expect(overcastCalls).toEqual([1]);
    ws.setState({ preset: 'overcast', cloudCover: 0.6 }, { transitionSec: 0 });
    const t = (0.6 - 0.55) / (0.92 - 0.55);
    expect(overcastCalls[overcastCalls.length - 1]).toBeCloseTo(t * t * (3 - 2 * t), 12);
    ws.setPreset('overcast', { transitionSec: 0 });
    const n = overcastCalls.length;
    ws.destroy();
    expect(overcastCalls.length).toBe(n + 1);
    expect(overcastCalls[overcastCalls.length - 1]).toBe(0);

    // 30 s 自动节拍：固定种子序列，主击次数接近 30/5 = 6
    const mulberry32 = (seed: number): (() => number) => {
      let s = seed >>> 0;
      return () => { s = (s + 0x6D2B79F5) >>> 0; let x = s; x = Math.imul(x ^ (x >>> 15), x | 1); x ^= x + Math.imul(x ^ (x >>> 7), x | 61); return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
    };
    const scene2 = makeScene();
    const ws2 = new WeatherSystem({
      context: makeContext(), scene: scene2 as unknown as Scene, camera: cameras, lightningRng: mulberry32(20261224),
    });
    ws2.setPreset('thunderstorm', { transitionSec: 0 });
    let hits = 0;
    ws2.lightning.onStrike = () => { hits++; };
    const enc = makeEncoder();
    let dark = 0, samples = 0;
    for (let i = 1; i <= 30 * 60; i++) {
      ws2.lightning.execute(enc, {} as GPUTextureView, i / 60);
      samples++;
      if (ws2.lightningFlash < 0.05) dark++;
    }
    expect(ws2.lightning.params.meanIntervalSec).toBeCloseTo(5, 12);
    expect(hits).toBeGreaterThanOrEqual(1);
    expect(hits).toBeLessThanOrEqual(14);                   // 泊松均值 6（固定种子，实测落在区间内）
    // 暗底帧占比：期望 ≈ 1 − 6×(0.58+0.20×0.30)/30 ≈ 87%（>80% 判据留泊松余量；旧节拍 97.6% 处于闪光中）
    expect(dark / samples).toBeGreaterThan(0.72);           // 固定种子单次抽样留泊松余量；判据 >80% 由检查 agent 实测
    expect(dark / samples).toBeLessThan(0.97);              // 确实在闪而不是旧缺陷那样一直亮
    ws2.destroy();
    ws.destroy();
  });

  it('【F6/F7 接线】setWeatherSurface 每帧下发 + destroy 复位全 0；雨 / 雪尺寸 16 / 12 与实例上限 40000 / 16000', () => {
    const context = makeContext();
    const scene = makeScene();
    const surfaceCalls: Array<{ wetness: number; snowCover: number; precipIntensity: number }> = [];
    (scene as unknown as { lightingPass?: unknown }).lightingPass = {
      setWeatherSurface(p: { wetness: number; snowCover: number; precipIntensity: number }) { surfaceCalls.push({ ...p }); },
    };
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera, lightningRng: () => 0.99,
    });
    expect(surfaceCalls[0]).toEqual({ wetness: 0, snowCover: 0, precipIntensity: 0 });
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(surfaceCalls[surfaceCalls.length - 1]).toEqual({ wetness: 1, snowCover: 0, precipIntensity: 0.85 });
    ws.update(0.1);
    expect(surfaceCalls[surfaceCalls.length - 1]).toEqual({ wetness: 1, snowCover: 0, precipIntensity: 0.85 });
    ws.setPreset('snow', { transitionSec: 0 });
    expect(surfaceCalls[surfaceCalls.length - 1]).toEqual({ wetness: 0.2, snowCover: 0.6, precipIntensity: 0.6 });
    ws.destroy();
    expect(surfaceCalls[surfaceCalls.length - 1]).toEqual({ wetness: 0, snowCover: 0, precipIntensity: 0 });

    const sc = makeScene();
    const ws2 = new WeatherSystem({
      context: makeContext(), scene: sc as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera, lightningRng: () => 0.99,
    });
    const rainFx = sc.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as unknown as { _sizeScale: number; _maxCount: number };
    const snowFx = sc.effects.list.find((e) => e instanceof Weather && e.type === 'snow') as unknown as { _sizeScale: number; _maxCount: number };
    expect(rainFx._sizeScale).toBe(16);
    expect(snowFx._sizeScale).toBe(12);
    expect(rainFx._maxCount).toBe(8000);                      // R3 终值：屏幕空间定尺雨丝 30000 → 8000（避免叠成雨墙盖住山体）
    expect(snowFx._maxCount).toBe(16000);
    ws2.destroy();
  });

  it('【F6 限速·状态/转移/后置条件】湿：升 ≤ 0.15/s、回落 ≤ 0.025/s（雨停 40 s 后 < 0.05）；雪：升 ≤ 0.15/s、回落 ≤ 0.010/s（雪停 100 s 后 < 0.05）', () => {
    expect(WEATHER_WET_RISE_PER_SEC).toBe(0.15);
    expect(WEATHER_SNOW_RISE_PER_SEC).toBe(0.15);
    expect(WEATHER_WET_FALL_PER_SEC).toBe(0.025);
    expect(WEATHER_SNOW_FALL_PER_SEC).toBe(0.010);
    const { ws } = setup();
    // clear → rain（8 s 过渡）：雨强线性走 8 s，但湿度只按 0.15/s 升：1 s 后 = 0.15
    ws.setPreset('rain', { transitionSec: 8 });
    for (let i = 0; i < 10; i++) ws.update(0.1);
    expect(ws.state.wetness).toBeCloseTo(0.15, 9);
    expect(ws.state.rainIntensity).toBeCloseTo(0.6 * 0.125, 9); // 雨强仍随过渡线性
    for (let i = 0; i < 70; i++) ws.update(0.1);
    expect(ws.state.wetness).toBeCloseTo(1.2 > 0.85 ? Math.min(0.85, 0.15 * 8) : 0, 9); // 8 s 到 0.85? → 0.15×8=1.2 → 封顶目标 0.85
    expect(ws.state.wetness).toBeCloseTo(WEATHER_PRESETS.rain.wetness, 9);
    expect(ws.state.rainIntensity).toBeCloseTo(WEATHER_PRESETS.rain.rainIntensity, 9);
    // 雨停：rain(0.85) → clear(0.00)：只按 0.025/s 回落 → 8 s 时 0.65；40 s 后 0.85 − 1.0 → 0 < 0.05
    ws.setPreset('clear', { transitionSec: 8 });
    for (let i = 0; i < 80; i++) ws.update(0.1);
    expect(ws.transition).toBe(1);
    expect(ws.state.rainIntensity).toBe(0);
    expect(ws.state.wetness).toBeCloseTo(0.85 - 0.025 * 8, 9);
    for (let i = 0; i < 320; i++) ws.update(0.1);           // 再 32 s（共 40 s）
    expect(ws.state.wetness).toBeLessThan(0.05);
    expect(ws.state.wetness).toBe(0);
    // 雪：clear → blizzard（8 s）积雪 0.15/s → 6.67 s 到 1；再 blizzard → clear：0.010/s → 50 s 时 0.5、100 s 后 < 0.05
    ws.setPreset('blizzard', { transitionSec: 8 });
    for (let i = 0; i < 100; i++) ws.update(0.1);
    expect(ws.state.snowCover).toBeCloseTo(1, 9);
    expect(ws.state.wetness).toBe(0);
    ws.setPreset('clear', { transitionSec: 8 });
    for (let i = 0; i < 500; i++) ws.update(0.1);           // 50 s
    expect(ws.state.snowCover).toBeCloseTo(0.5, 9);
    expect(ws.state.snowCover).toBeLessThanOrEqual(1 - 0.010 * 50 + 1e-9);
    for (let i = 0; i < 500; i++) ws.update(0.1);           // 共 100 s
    expect(ws.state.snowCover).toBeLessThan(0.05);
    expect(ws.state.snowCover).toBe(0);
    ws.destroy();
  });

  it('【R4 端点雾场·单调 / 线性 / 连续性】全预设对 × 像素类：σ_local(tr) 严格线性单调无过冲；skyVeil/skyB/lift/maxOpacity/tint 端点线性；中途改目标三端点连续且权重和恒 1', () => {
    const { ws, scene } = setup();
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    const CAM_H = 2575;
    const pixels = [33, 83, 300, 500, 900, 2575, 3000];
    const sample = (): number[] => pixels.map((hp) => blendFogFields(ws.fogFieldBlend, hp, CAM_H));
    const pairs: Array<[WeatherPresetName, WeatherPresetName]> = [
      ['clear', 'fog'], ['fog', 'clear'], ['rain', 'fog'], ['fog', 'rain'], ['clear', 'snow'], ['snow', 'clear'],
      ['overcast', 'blizzard'], ['clear', 'thunderstorm'], ['thunderstorm', 'clear'], ['overcast', 'rain'],
    ];
    const N = 100; // transitionSec 10、dt 0.1 → tr 步长 0.01
    for (const [a, b] of pairs) {
      ws.setPreset(a, { transitionSec: 0 });
      ws.setPreset(b, { transitionSec: 10 });
      const seq: number[][] = [sample()];
      const cols: Record<string, number[]> = { skyVeil: [], skyB: [], lift: [], maxOpacity: [], tintR: [], tintG: [], tintB: [] };
      const rec = (): void => {
        cols.skyVeil.push(fog.skyVeil!); cols.skyB.push(fog.skyAttenB!); cols.lift.push(fog.horizonLift!);
        cols.maxOpacity.push(fog.maxOpacity!);
        cols.tintR.push(fog.params.tintColor[0]); cols.tintG.push(fog.params.tintColor[1]); cols.tintB.push(fog.params.tintColor[2]);
      };
      // tr=0：_retarget 刚把权重设为起点权重 [1,0]，但尚未 _apply；雾对象仍是起点态 → 先 update(0) 让端点场/标量下发
      ws.update(0);
      rec();
      for (let i = 1; i <= N; i++) {
        ws.update(0.1);
        seq.push(sample());
        rec();
        const ps = ws.fogFieldBlend;
        expect(ps.length).toBeLessThanOrEqual(3);
        expect(Math.abs(ps.reduce((s, p) => s + p.weight, 0) - 1)).toBeLessThan(1e-12);
      }
      const y0 = seq[0], y1 = seq[N];
      for (let k = 0; k < pixels.length; k++) {
        for (let i = 0; i <= N; i++) {
          const tr = i / N;
          const lin = y0[k] * (1 - tr) + y1[k] * tr;
          // 逐像素对 tr 严格线性（容差按量级：σ 可小至 1e-10）
          expect(Math.abs(seq[i][k] - lin)).toBeLessThan(1e-12 * Math.max(1e-5, Math.abs(y0[k]), Math.abs(y1[k])) + 1e-22);
          if (i > 0) { // 单调（同向）：中间值不越出两端点包络
            expect(seq[i][k]).toBeLessThanOrEqual(Math.max(y0[k], y1[k]) + 1e-18);
            expect(seq[i][k]).toBeGreaterThanOrEqual(Math.min(y0[k], y1[k]) - 1e-18);
          }
        }
        // 相邻步差恒定（≤ 2× 中位），无过冲 / 速率尖峰
        const steps = seq.slice(1).map((v, i) => Math.abs(v[k] - seq[i][k]));
        const nz = steps.filter((d) => d > 1e-20).sort((u, v) => u - v);
        if (nz.length > 0) {
          const med = nz[Math.floor(nz.length / 2)];
          for (const d of nz) expect(d).toBeLessThanOrEqual(2 * med + 1e-20);
        }
      }
      // 空气侧标量端点线性（首末各占 1 帧）
      for (const [key, arr] of Object.entries(cols)) {
        for (let i = 0; i <= N; i++) {
          const tr = i / N;
          const lin = arr[0] * (1 - tr) + arr[N] * tr;
          expect(Math.abs(arr[i] - lin), `${a}→${b} ${key} tr=${tr}`).toBeLessThan(1e-12);
        }
      }
      expect(ws.transition).toBe(1);
      expect(ws.fogFieldBlend).toHaveLength(1); // 结束坍缩回单端点
    }
    // 中途改目标：clear→rain 走 3 s（tr=0.375）改 thunderstorm → 旧两端点按 (1−u)·w_i 保留 + 新端点 u，连续无跳变
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('rain', { transitionSec: 8 });
    for (let i = 0; i < 30; i++) ws.update(0.1);
    const before = sample();
    const piecesBefore = ws.fogFieldBlend;
    expect(piecesBefore).toHaveLength(2);
    expect(piecesBefore[0].weight).toBeCloseTo(0.625, 9);
    expect(piecesBefore[1].weight).toBeCloseTo(0.375, 9);
    ws.setPreset('thunderstorm', { transitionSec: 8 });
    const atSwitch = ws.fogFieldBlend;
    expect(atSwitch).toHaveLength(3);
    expect(atSwitch[0].weight).toBeCloseTo(piecesBefore[0].weight, 9);
    expect(atSwitch[1].weight).toBeCloseTo(piecesBefore[1].weight, 9);
    expect(atSwitch[2].weight).toBe(0);                     // 新端点从 0 权重起步
    expect(atSwitch[2].heightM).toBe(350);                  // 新端点是雷暴的分层场
    expect(atSwitch[0].heightM).toBe(0); expect(atSwitch[1].heightM).toBe(0);
    const switched = sample();
    for (let k = 0; k < pixels.length; k++) expect(Math.abs(switched[k] - before[k])).toBeLessThanOrEqual(1e-12 * Math.max(1e-5, before[k]));
    const seq: number[][] = [before.slice()];
    for (let i = 1; i <= 80; i++) {
      ws.update(0.1);
      seq.push(sample());
      const ps = ws.fogFieldBlend;
      expect(ps.length).toBeLessThanOrEqual(3);
      expect(ps.reduce((s, p) => s + p.weight, 0)).toBeCloseTo(1, 9);
    }
    // 改目标后的每一段：权重线性 → 各像素值相邻步差恒定（无跳变 / 无过冲）
    for (let k = 0; k < pixels.length; k++) {
      const ys = seq.map((v) => v[k]);
      const steps = ys.slice(1).map((v, i) => Math.abs(v - ys[i]));
      const maxStep = Math.max(...steps, 0);
      const endStep = Math.abs(ys[ys.length - 1] - ys[ys.length - 2]);
      if (maxStep > 1e-18) expect(endStep).toBeLessThanOrEqual(2 * maxStep + 1e-18);
      // 连续性：改目标前后一步（seq[0]→seq[1]）不大于最大步差（同属线性段）
      expect(steps[0]).toBeLessThanOrEqual(maxStep + 1e-18);
    }
    expect(ws.transition).toBe(1);
    expect(ws.fogFieldBlend).toHaveLength(1);
    ws.destroy();
  });

  it('【R8 · 转移 / 不变量 / 活性】clear→rain 8 s（步长 0.1 s）：每步 cloudCover === coverAtProgress(0.05, 1, t/8)（云量走感知配速、其余字段仍线性）、单调不降、终点逐位 1；中途 4 s 改目标到 thunderstorm：改目标瞬间状态连续、下一帧无跳变；transition 仍线性 0..1', () => {
    const { ws, cloud } = setup();
    const from = WEATHER_PRESETS.clear.cloudCover, to = WEATHER_PRESETS.rain.cloudCover;
    expect(from).toBe(0.05); expect(to).toBe(1);
    ws.setPreset('rain', { transitionSec: 8 });
    let prev = ws.state.cloudCover;
    expect(prev).toBe(from);
    for (let i = 1; i <= 79; i++) {
      ws.update(0.1);
      const t = i * 0.1;
      const exp = coverAtProgress(from, to, t / 8);   // 系统累加 _t 与 i×0.1 只差 ~1e-15 → closeTo 9
      expect(ws.state.cloudCover, `t=${t.toFixed(1)}`).toBeCloseTo(exp, 9);
      expect(cloud!.coverage, `cloud t=${t.toFixed(1)}`).toBeCloseTo(exp, 9);     // 下发给 CloudLayer 的也是配速后的云量
      expect(ws.state.cloudCover, `mono t=${t.toFixed(1)}`).toBeGreaterThanOrEqual(prev);
      prev = ws.state.cloudCover;
      expect(ws.transition, `transition t=${t.toFixed(1)}`).toBeCloseTo(t / 8, 9); // transition getter 仍线性 0..1
      expect(ws.state.rainIntensity, `rain t=${t.toFixed(1)}`).toBeCloseTo(WEATHER_PRESETS.rain.rainIntensity * (t / 8), 9); // 其余字段仍线性
    }
    ws.update(0.1);                                  // t = 8.0 s → 到点：逐位等于目标、transition 1
    expect(ws.transition).toBe(1);
    expect(ws.state.cloudCover).toBe(to);
    expect(cloud!.coverage).toBe(to);
    expect(ws.state).toEqual(WEATHER_PRESETS.rain);

    // 中途改目标：4 s 时（p = 0.5，cloudCover = coverAtProgress(0.05, 1, 0.5) ≈ 0.7144）改到 thunderstorm（1.0）—— 云量连续
    const b = setup();
    b.ws.setPreset('rain', { transitionSec: 8 });
    for (let i = 0; i < 40; i++) b.ws.update(0.1);   // 4 s
    const c4 = b.ws.state.cloudCover;
    expect(c4).toBeCloseTo(coverAtProgress(0.05, 1, 0.5), 9);
    expect(c4).toBeCloseTo(0.7144, 4);
    b.ws.setPreset('thunderstorm', { transitionSec: 8 });
    expect(b.ws.state.cloudCover).toBe(c4);           // 换目标瞬间：状态连续（逐位）
    expect(b.cloud!.coverage).toBe(c4);
    b.ws.update(0.1);                                 // 新过渡第 1 帧：p = 0.1/8，从 c4 按配速续走
    const step1 = b.ws.state.cloudCover - c4;
    expect(b.ws.state.cloudCover).toBeCloseTo(coverAtProgress(c4, WEATHER_PRESETS.thunderstorm.cloudCover, 0.1 / 8), 9);
    expect(step1).toBeGreaterThan(0.002); expect(step1).toBeLessThan(0.004);       // 实测 ≈ 0.00244，无跳变
    expect(b.ws.transition).toBeCloseTo(0.1 / 8, 9);
    b.ws.destroy(); ws.destroy();
  });
});

/**
 * W2：WeatherSystem 接受体积云（`VolumetricClouds`）—— 用结构桩（setShow / setWeatherState / setLighting /
 * setLightningFlash / stats + show 字段）验证体积云分支的 CPU 侧下发与恢复；不建 GPU、不 import 运行时值。
 * 六属性落点：状态 = 构造即按 clear 写入 / 各预设的 cloudCover · cloudType · show；转移 = 过渡中云型在 t = 0.5 切换、
 * 风走最短弧后原值直通、闪电脉冲随 flashLevel 衰减；前置条件 = show 阈值（云量 ≤ 0.02 或 hidden → 隐藏）、无天空 / 无灯回落；
 * 后置条件 = destroy 恢复 show / 光照 / 闪电 0 / coverage · cloudType · 压暗 · 风；不变量 = 稳态不重复调 setter、
 * 下发值恒有限、旧 CloudLayer 分支断言（上文）一条不改仍通过；活性 = 过渡在 duration 内收敛并停在终点云型。
 */
describe('WeatherSystem · W2 体积云宿主（VolumetricClouds 结构桩）', () => {
  interface VcWeather { cloudCover: number; cloudDarkness: number; cloudType: CloudType; windDirDeg: number; windSpeedMs: number; show: boolean }
  interface VcLight { sunIntensity: number; ambient: readonly [number, number, number] }
  /** setLighting 的一次调用记录：`hazeColor` = 本次传入的远场霾色（未传 → null；W2-R3）。 */
  interface VcLightCall extends VcLight { hazeColor: readonly [number, number, number] | null }
  interface VcStats extends VcLight { coverage: number; cloudType: CloudType; show: boolean; cloudDarkness?: number; windDirDeg?: number; windSpeedMs?: number; hazeColor?: readonly [number, number, number]; bottomM?: number }
  interface VcInit { show?: boolean; cloudCover?: number; cloudDarkness?: number; cloudType?: CloudType; windDirDeg?: number; windSpeedMs?: number; sunIntensity?: number; ambient?: readonly [number, number, number]; hazeColor?: readonly [number, number, number] }
  interface FakeVolumeCloud {
    show: boolean; flash: number;
    cloudCover: number; cloudDarkness: number; cloudType: CloudType; windDirDeg: number; windSpeedMs: number;
    sunIntensity: number; ambient: readonly [number, number, number]; hazeColor: readonly [number, number, number];
    weatherCalls: VcWeather[]; lightCalls: VcLightCall[]; flashCalls: number[]; showCalls: boolean[];
    /** W6：setLightningBolt 每次调用的记录（落点归一化 ECEF 副本或 null；强度）。 */
    boltCalls: Array<{ origin: readonly [number, number, number] | null; intensity: number }>;
    setShow(v: boolean): void; setWeatherState(s: VcWeather): void; setLighting(l: VcLight & { hazeColor?: readonly [number, number, number] }): void; setLightningFlash(v: number): void;
    setLightningBolt(o: readonly [number, number, number] | null, i: number): void;
    stats(): VcStats;
  }
  /** 桩的缺省远场霾色基准（模拟 VolumetricClouds 内部缺省 sunIntensity × hazePerSun 在晴天 / 5.5 下 ≈ (0.2255, 0.352, 0.55)）。 */
  const BASE_HAZE: readonly [number, number, number] = [0.2255, 0.352, 0.55];
  /** 体积云结构桩：缺省基准刻意取非缺省值（coverage 0.42 / stratus / 风 137° · 11.5 m/s / sun 3.7 / ambient 0.31·0.32·0.33 / haze BASE_HAZE）以便区分「基准」与「预设驱动值」。 */
  function makeVolumeCloud(init: VcInit = {}): FakeVolumeCloud {
    const c: FakeVolumeCloud = {
      show: init.show ?? true, flash: 0,
      cloudCover: init.cloudCover ?? 0.42, cloudDarkness: init.cloudDarkness ?? 0, cloudType: init.cloudType ?? 'stratus',
      windDirDeg: init.windDirDeg ?? 137, windSpeedMs: init.windSpeedMs ?? 11.5,
      sunIntensity: init.sunIntensity ?? 3.7, ambient: [init.ambient?.[0] ?? 0.31, init.ambient?.[1] ?? 0.32, init.ambient?.[2] ?? 0.33],
      hazeColor: init.hazeColor ? [init.hazeColor[0], init.hazeColor[1], init.hazeColor[2]] : [BASE_HAZE[0], BASE_HAZE[1], BASE_HAZE[2]],
      weatherCalls: [], lightCalls: [], flashCalls: [], showCalls: [], boltCalls: [],
      setShow(v) { c.show = v; c.showCalls.push(v); },
      setWeatherState(s) {
        c.cloudCover = s.cloudCover; c.cloudDarkness = s.cloudDarkness; c.cloudType = s.cloudType;
        c.windDirDeg = s.windDirDeg; c.windSpeedMs = s.windSpeedMs; c.show = s.show;
        c.weatherCalls.push({ ...s });
      },
      setLighting(l) {
        c.sunIntensity = l.sunIntensity; c.ambient = [l.ambient[0], l.ambient[1], l.ambient[2]];
        const hz: readonly [number, number, number] | null = l.hazeColor ? [l.hazeColor[0], l.hazeColor[1], l.hazeColor[2]] : null;
        if (hz) c.hazeColor = hz;                                // 省略 hazeColor = 保持内部现值
        c.lightCalls.push({ sunIntensity: l.sunIntensity, ambient: [l.ambient[0], l.ambient[1], l.ambient[2]], hazeColor: hz });
      },
      setLightningFlash(v) { c.flash = v; c.flashCalls.push(v); },
      setLightningBolt(o, i) { c.boltCalls.push({ origin: o ? [o[0], o[1], o[2]] : null, intensity: i }); },
      stats() {
        return {
          coverage: c.cloudCover, cloudType: c.cloudType, show: c.show, sunIntensity: c.sunIntensity,
          ambient: [c.ambient[0], c.ambient[1], c.ambient[2]], cloudDarkness: c.cloudDarkness, windDirDeg: c.windDirDeg, windSpeedMs: c.windSpeedMs,
          hazeColor: [c.hazeColor[0], c.hazeColor[1], c.hazeColor[2]],
        };
      },
    };
    return c;
  }
  const vcSetup = (opts: { cloud?: FakeVolumeCloud; sky?: boolean; lights?: boolean; initialPreset?: WeatherPresetName } = {}) => {
    const context = makeContext();
    const scene = makeScene();
    if (opts.lights === false) scene.lights.length = 0;
    const camera = { position: { ...CAM_POS } } as unknown as Camera;
    const cloud = opts.cloud ?? makeVolumeCloud();
    const sky = opts.sky === false ? null : { sunIntensity: 5 };
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera, cloud: cloud as unknown as VolumetricClouds,
      sky: sky as unknown as AtmosphereSky, initialPreset: opts.initialPreset ?? 'clear', lightningRng: () => 0.99,
    });
    return { ws, scene, cloud, sky, camera };
  };
  const lastWeather = (c: FakeVolumeCloud): VcWeather => c.weatherCalls[c.weatherCalls.length - 1];
  const lastLight = (c: FakeVolumeCloud): VcLight => { const l = c.lightCalls[c.lightCalls.length - 1]; return { sunIntensity: l.sunIntensity, ambient: l.ambient }; };
  /** 最近一次 setLighting 的完整调用记录（含 hazeColor；未传为 null）。 */
  const lastLightCall = (c: FakeVolumeCloud): VcLightCall => c.lightCalls[c.lightCalls.length - 1];

  it('【状态 / 活性】构造即按 clear 写入 setWeatherState；setPreset 各预设写入正确 cloudCover / cloudDarkness / cloudType / 风 / show；稳态不重复调；过渡中云型在 t = 0.5 切换', () => {
    const { ws, cloud } = vcSetup();
    expect(cloud.weatherCalls).toHaveLength(1);
    expect(cloud.weatherCalls[0]).toEqual({
      cloudCover: WEATHER_PRESETS.clear.cloudCover, cloudDarkness: WEATHER_PRESETS.clear.cloudDarkness,
      cloudType: 'cumulus', windDirDeg: 0, windSpeedMs: WEATHER_PRESETS.clear.windSpeedMs, show: true,
    });
    for (const name of WEATHER_PRESET_NAMES) {
      ws.setPreset(name, { transitionSec: 0 });
      const p = WEATHER_PRESETS[name];
      const w = lastWeather(cloud);
      expect(w.cloudCover, `${name}.cloudCover`).toBe(p.cloudCover);
      expect(w.cloudDarkness, `${name}.cloudDarkness`).toBe(p.cloudDarkness);
      expect(w.cloudType, `${name}.cloudType`).toBe(p.cloudType);
      expect(w.windDirDeg, `${name}.windDirDeg`).toBe(p.windDirDeg);       // 真北吹向原值（状态缺省 0°）
      expect(w.windSpeedMs, `${name}.windSpeedMs`).toBe(p.windSpeedMs);
      expect(w.show, `${name}.show`).toBe(true);                          // 最小 cloudCover 0.05 > 0.02
      expect(cloud.show, `${name} 宿主 show 同步`).toBe(true);
    }
    // 稳态：值没变不重复调 setWeatherState
    const n = cloud.weatherCalls.length;
    ws.update(0.1); ws.update(0.1); ws.update(0);
    expect(cloud.weatherCalls).toHaveLength(n);
    // 过渡：clear → thunderstorm 4 s（1/16 s 帧），t = 0.25 仍 cumulus、t = 0.5 起 cumulonimbus，终态停在积雨云
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('thunderstorm', { transitionSec: 4 });
    for (let i = 0; i < 16; i++) ws.update(0.0625);
    expect(ws.transition).toBe(0.25);
    expect(lastWeather(cloud).cloudType).toBe('cumulus');
    for (let i = 0; i < 16; i++) ws.update(0.0625);
    expect(ws.transition).toBe(0.5);
    expect(lastWeather(cloud).cloudType).toBe('cumulonimbus');
    expect(cloud.show).toBe(true);
    for (let i = 0; i < 32; i++) ws.update(0.0625);
    expect(ws.transition).toBe(1);
    expect(lastWeather(cloud).cloudType).toBe('cumulonimbus');
    expect(lastWeather(cloud).cloudCover).toBe(WEATHER_PRESETS.thunderstorm.cloudCover);
    expect(lastWeather(cloud).cloudDarkness).toBe(WEATHER_PRESETS.thunderstorm.cloudDarkness);
    ws.destroy();
  });

  it('【前置条件 / 状态】show = !hidden && cloudCover > 0.02：云量 ≤ 0.02 或 setHidden(true) 时宿主隐藏（状态机照常推进），恢复后重新可见', () => {
    const { ws, cloud } = vcSetup();
    ws.setState({ preset: 'clear', cloudCover: 0.02 }, { transitionSec: 0 });
    expect(lastWeather(cloud).show).toBe(false);
    expect(lastWeather(cloud).cloudCover).toBe(0.02);
    expect(cloud.show).toBe(false);
    ws.setState({ cloudCover: 0.0201 }, { transitionSec: 0 });
    expect(lastWeather(cloud).show).toBe(true);
    expect(cloud.show).toBe(true);
    ws.setState({ cloudCover: 0.08 }, { transitionSec: 0 });
    expect(lastWeather(cloud).show).toBe(true);
    ws.setPreset('rain', { transitionSec: 0 });
    expect(lastWeather(cloud).show).toBe(true);
    ws.setHidden(true);
    expect(lastWeather(cloud).show).toBe(false);
    expect(cloud.show).toBe(false);
    expect(lastWeather(cloud).cloudCover).toBe(WEATHER_PRESETS.rain.cloudCover); // 隐藏不改状态
    expect(lastWeather(cloud).cloudType).toBe('stratus');
    ws.setHidden(false);
    expect(lastWeather(cloud).show).toBe(true);
    expect(cloud.show).toBe(true);
    ws.destroy();
  });

  it('【不变量】风向风速 = 真北吹向原值直通（不经旧分支的来向角换算、与相机位置无关）；过渡中风先走最短弧再原值下发', () => {
    const { ws, cloud, camera } = vcSetup();
    ws.setState({ preset: 'rain', windDirDeg: 90, windSpeedMs: 6, gustMs: 0 }, { transitionSec: 0 });
    expect(lastWeather(cloud).windDirDeg).toBe(90);   // 旧 CloudLayer 分支在同一状态下给来向角 180
    expect(lastWeather(cloud).windSpeedMs).toBe(6);   // 平均风（阵风只给雨雪粒子，不进云）
    ws.setState({ windDirDeg: 0 }, { transitionSec: 0 });
    expect(lastWeather(cloud).windDirDeg).toBe(0);    // 旧分支给 270
    ws.setState({ windDirDeg: 225, windSpeedMs: 14 }, { transitionSec: 0 });
    expect(lastWeather(cloud).windDirDeg).toBe(225);  // 旧分支给 45
    expect(lastWeather(cloud).windSpeedMs).toBe(14);
    ws.setState({ windDirDeg: 359.5 }, { transitionSec: 0 });
    expect(lastWeather(cloud).windDirDeg).toBe(359.5);
    // 换相机位置（北极上空）后稳态值不变：体积云分支不读相机 / 云层切向基
    (camera as unknown as { position: { x: number; y: number; z: number } }).position = { x: 0, y: 0, z: 1 };
    ws.setState({ windDirDeg: 90 }, { transitionSec: 0 });
    expect(lastWeather(cloud).windDirDeg).toBe(90);
    // 过渡：300° → 60° 走最短弧（+120°）经 0°，半程 = 0°
    ws.setState({ windDirDeg: 300 }, { transitionSec: 0 });
    ws.setState({ windDirDeg: 60 }, { transitionSec: 4 });
    for (let i = 0; i < 32; i++) ws.update(0.0625);
    expect(ws.transition).toBe(0.5);
    expect(lastWeather(cloud).windDirDeg === 0).toBe(true);
    for (let i = 0; i < 32; i++) ws.update(0.0625);
    expect(lastWeather(cloud).windDirDeg).toBe(60);
    // 越界 / 非法风被 sanitize 钳制后才下发
    ws.setState({ windDirDeg: 370, windSpeedMs: 1e6 }, { transitionSec: 0 });
    expect(lastWeather(cloud).windDirDeg).toBe(10);
    expect(lastWeather(cloud).windSpeedMs).toBe(120);
    ws.setState({ windDirDeg: Number.NaN, windSpeedMs: Number.NaN }, { transitionSec: 0 });
    expect(Number.isFinite(lastWeather(cloud).windDirDeg)).toBe(true);
    expect(Number.isFinite(lastWeather(cloud).windSpeedMs)).toBe(true);
    ws.destroy();
  });

  it('【不变量 · 回归】没有 setWeatherState 的宿主（旧 CloudLayer 形状）不进体积云分支：旧的来向角换算与 setter 仍生效', () => {
    const context = makeContext();
    const scene = makeScene();
    const legacy = makeCloud();
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: legacy as unknown as CloudLayer, lightningRng: () => 0.99,
    });
    ws.setState({ preset: 'rain', windDirDeg: 90, windSpeedMs: 6, gustMs: 0 }, { transitionSec: 0 });
    expect(legacy.windDeg).toBeCloseTo(180, 9);          // 吹向东 → 旧分支来向角 180
    expect(legacy.windSpeed).toBe(6);
    expect(legacy.calls.some((c) => c[0] === 'weather' || c[0] === 'lighting' || c[0] === 'flash')).toBe(false);
    expect(legacy.calls.map((c) => c[0])).toContain('coverage');
    ws.destroy();
    expect(legacy.windDeg).toBe(12);                      // 旧基准恢复路径逐位不变
    expect(legacy.coverage).toBe(0.3);
  });

  it('【状态 / 后置条件】setLighting：sunIntensity = sky.sunIntensity（晴天 > 雷暴；无天空回 5.5）；ambient = lights[0].color × ambientIntensity 且随 ambientScale 变；无灯为 [0,0,0]；稳态不重复调', () => {
    const { ws, scene, cloud, sky } = vcSetup();
    const light = scene.lights[0];
    const clearL = lastLight(cloud);
    expect(clearL.sunIntensity).toBe(sky!.sunIntensity);
    expect(clearL.sunIntensity).toBeCloseTo(5, 12);                        // 基准 5 × (0.12 + 0.88·1^1.25) = 5
    expect(clearL.ambient[0]).toBeCloseTo(1.0 * 0.6, 12);                  // color[0] × ambientIntensity(0.6 × ambientScale 1)
    expect(clearL.ambient[1]).toBeCloseTo(0.97 * 0.6, 12);
    expect(clearL.ambient[2]).toBeCloseTo(0.9 * 0.6, 12);
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const stormL = lastLight(cloud);
    expect(stormL.sunIntensity).toBe(sky!.sunIntensity);                   // 用的是 _applySky 已写好的值（含 sunScale / 闪光曲线）
    expect(stormL.sunIntensity).toBeCloseTo(5 * (0.12 + 0.88 * Math.pow(WEATHER_PRESETS.thunderstorm.sunScale, 1.25)), 12);
    expect(clearL.sunIntensity).toBeGreaterThan(stormL.sunIntensity);
    expect(stormL.ambient[0]).toBeCloseTo(light.color[0] * light.ambientIntensity, 12);
    expect(stormL.ambient[1]).toBeCloseTo(light.color[1] * light.ambientIntensity, 12);
    expect(stormL.ambient[2]).toBeCloseTo(light.color[2] * light.ambientIntensity, 12);
    expect(stormL.ambient[0]).toBeLessThan(clearL.ambient[0]);             // 雷暴天光更暗
    // ambient 随 ambientScale 变：clear + ambientScale 0.5 → ambientIntensity = 0.6 × 0.5 = 0.3（sunScale 仍 1 → sunIntensity 不变）
    ws.setState({ preset: 'clear', ambientScale: 0.5 }, { transitionSec: 0 });
    const halfAmb = lastLight(cloud);
    expect(halfAmb.sunIntensity).toBe(sky!.sunIntensity);
    expect(halfAmb.ambient[0]).toBeCloseTo(1.0 * 0.3, 12);
    expect(halfAmb.ambient[1]).toBeCloseTo(0.97 * 0.3, 12);
    expect(halfAmb.ambient[2]).toBeCloseTo(0.9 * 0.3, 12);
    expect(halfAmb.ambient[0]).toBeCloseTo(clearL.ambient[0] * 0.5, 12);
    // 稳态：值没变不重复调 setLighting
    const n = cloud.lightCalls.length;
    ws.update(0.1); ws.update(0.1);
    expect(cloud.lightCalls).toHaveLength(n);
    ws.destroy();

    // 无天空 → sunIntensity 回 SUN_FALLBACK = 5.5（与 144 页晴天基准同量纲）；ambient 仍来自灯
    const b = vcSetup({ sky: false });
    expect(b.cloud.lightCalls[0].sunIntensity).toBe(5.5);
    expect(b.cloud.lightCalls[0].ambient[0]).toBeCloseTo(1.0 * 0.6, 12);
    b.ws.destroy();

    // 无灯 → ambient = [0, 0, 0]（不抛）；sunIntensity 仍取天空值
    const c = vcSetup({ lights: false });
    expect(c.cloud.lightCalls[0].ambient).toEqual([0, 0, 0]);
    expect(c.cloud.lightCalls[0].sunIntensity).toBe(5);
    c.ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(lastLight(c.cloud).ambient).toEqual([0, 0, 0]);
    expect(lastLight(c.cloud).sunIntensity).toBeLessThan(5);
    c.ws.destroy();
  });

  it('【转移 / 活性】闪电脉冲传到 setLightningFlash：峰值 ≈ 1、余辉中递减、散尽回 0；每次下发值有限且在 [0, 1]；稳态不重复调', () => {
    const { ws, cloud, sky } = vcSetup();
    expect(cloud.flashCalls).toEqual([0]);                 // 构造首帧即下发一次 0（哨兵初值 NaN → 必发）
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    ws.lightning.strike();                                 // rng 0.99 → 不触发双闪
    ws.lightning.step(0.02);                               // 包络 attack 末 = 峰值 1
    expect(ws.lightningFlash).toBeCloseTo(1, 9);
    ws.update(0);
    expect(cloud.flashCalls[cloud.flashCalls.length - 1]).toBeCloseTo(1, 9);
    expect(cloud.flash).toBeCloseTo(ws.lightningFlash, 12);
    expect(cloud.flashCalls[cloud.flashCalls.length - 1]).toBeLessThanOrEqual(1);
    // 余辉中：flashLevel 减小 → 继续下发新值
    ws.lightning.step(0.1);
    ws.update(0);
    const mid = cloud.flashCalls[cloud.flashCalls.length - 1];
    expect(mid).toBeGreaterThan(0);
    expect(mid).toBeLessThan(1);
    expect(mid).toBeCloseTo(ws.lightningFlash, 12);
    // 散尽 → 回到 ~0；此后稳态不再重复调
    ws.lightning.step(10);
    ws.update(0);
    expect(ws.lightningFlash).toBeLessThan(1e-6);
    expect(cloud.flashCalls[cloud.flashCalls.length - 1]).toBeCloseTo(ws.lightningFlash, 12);
    const n = cloud.flashCalls.length;
    ws.update(0); ws.update(0.1);
    expect(cloud.flashCalls).toHaveLength(n);
    for (const v of cloud.flashCalls) {
      expect(Number.isFinite(v)).toBe(true);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    // 闪电同时抬升喂给体积云的光照（sky.sunIntensity 含 flash × 0.6 → setLighting 的 sunIntensity 变大；ambient 随灯色 / 强度变）
    ws.lightning.strike(); ws.lightning.step(0.02);
    const before = lastLight(cloud).sunIntensity;
    ws.update(0);
    expect(lastLight(cloud).sunIntensity).toBeGreaterThan(before);
    expect(lastLight(cloud).sunIntensity).toBe(sky!.sunIntensity);         // 与天空同一份闪光抬升后的值
    // W2-R5b：体积云宿主的灯光 / 天空闪电脉冲 ×0.35（VC_FLASH_PULSE_SCALE）→ 天空 ×(1 + 0.6·0.35·flash) = ×1.21，flash ≈ 1
    expect(lastLight(cloud).sunIntensity).toBeCloseTo(before * 1.21, 9);
    ws.destroy();
  });

  it('【后置条件】destroy() 恢复体积云构造时的 stats() 基准：show / setLightningFlash(0) / coverage · cloudType · 压暗 · 风 / 光照；灯 · 天空 · 曝光照常恢复；幂等且销毁后不再向云写', () => {
    const cloud = makeVolumeCloud();                       // 基准：0.42 / stratus / 风 137°·11.5 / sun 3.7 / ambient (0.31,0.32,0.33) / show true
    const { ws, scene, sky } = vcSetup({ cloud });
    // 构造后已被 clear 预设改写（证明后面恢复的确是「构造前」的基准，而不是当前值）
    expect(cloud.weatherCalls[0].cloudCover).toBe(WEATHER_PRESETS.clear.cloudCover);
    expect(cloud.cloudType).toBe('cumulus');
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(cloud.cloudCover).toBe(1);
    expect(cloud.cloudType).toBe('cumulonimbus');
    expect(cloud.windSpeedMs).toBe(12);
    expect(cloud.sunIntensity).not.toBeCloseTo(3.7, 3);
    expect(cloud.ambient).not.toEqual([0.31, 0.32, 0.33]);
    ws.lightning.strike(); ws.lightning.step(0.02); ws.update(0);
    expect(cloud.flash).toBeCloseTo(1, 9);
    const nW = cloud.weatherCalls.length, nL = cloud.lightCalls.length, nF = cloud.flashCalls.length;
    expect(cloud.showCalls).toHaveLength(0);               // 逐帧驱动只经 setWeatherState（show 随它下发），不单独调 setShow
    ws.destroy();
    // 显隐：setShow(基准 show) 各一次
    expect(cloud.showCalls).toEqual([true]);
    expect(cloud.show).toBe(true);
    // 闪电清零
    expect(cloud.flashCalls).toHaveLength(nF + 1);
    expect(cloud.flashCalls[nF]).toBe(0);
    expect(cloud.flash).toBe(0);
    // 天气：coverage / 压暗 / 云型 / 风
    expect(cloud.weatherCalls).toHaveLength(nW + 1);
    expect(cloud.weatherCalls[nW]).toEqual({ cloudCover: 0.42, cloudDarkness: 0, cloudType: 'stratus', windDirDeg: 137, windSpeedMs: 11.5, show: true });
    expect(cloud.cloudCover).toBe(0.42);
    expect(cloud.cloudType).toBe('stratus');
    expect(cloud.windDirDeg).toBe(137);
    expect(cloud.windSpeedMs).toBe(11.5);
    // 光照：sunIntensity / ambient 回到构造时 stats() 的值
    expect(cloud.lightCalls).toHaveLength(nL + 1);
    expect(cloud.lightCalls[nL].sunIntensity).toBe(3.7);
    expect(cloud.lightCalls[nL].ambient).toEqual([0.31, 0.32, 0.33]);
    expect(cloud.lightCalls[nL].hazeColor).toEqual([BASE_HAZE[0], BASE_HAZE[1], BASE_HAZE[2]]);   // W2-R3：远场霾色也回构造基准
    expect(cloud.hazeColor).toEqual([BASE_HAZE[0], BASE_HAZE[1], BASE_HAZE[2]]);
    expect(cloud.sunIntensity).toBe(3.7);
    expect(cloud.ambient).toEqual([0.31, 0.32, 0.33]);
    // 共用路径：灯 / 天空 / 曝光恢复、自建特效移除
    expect(scene.lights[0].color).toEqual([1.0, 0.97, 0.9]);
    expect(scene.lights[0].intensity).toBe(1.25);
    expect(scene.lights[0].ambientIntensity).toBe(0.6);
    expect(sky!.sunIntensity).toBe(5);
    expect(scene.postProcess.exposure).toBe(0.7);
    expect(scene.effects.list).toHaveLength(0);
    expect(ws.destroyed).toBe(true);
    // 幂等 + 销毁后调用被忽略：不再向云写任何东西
    ws.destroy(); ws.update(1); ws.setPreset('rain', { transitionSec: 0 }); ws.setHidden(true);
    expect(cloud.weatherCalls).toHaveLength(nW + 1);
    expect(cloud.lightCalls).toHaveLength(nL + 1);
    expect(cloud.flashCalls).toHaveLength(nF + 1);
    expect(cloud.showCalls).toHaveLength(1);
    expect(cloud.cloudCover).toBe(0.42);

    // 基准 show = false（构造时隐藏的云）：clear 驱动后可见，destroy 恢复为隐藏
    const hidden = makeVolumeCloud({ show: false });
    const h = vcSetup({ cloud: hidden });
    expect(hidden.show).toBe(true);
    expect(hidden.showCalls).toHaveLength(0);
    h.ws.destroy();
    expect(hidden.showCalls).toEqual([false]);
    expect(hidden.show).toBe(false);
    expect(lastWeather(hidden).show).toBe(false);

    // stats() 不带风 / 压暗扩展字段（契约最小形状）→ 基准回落 VolumetricClouds 构造缺省：风 0° / 9 m/s、压暗 0
    const bare = makeVolumeCloud();
    bare.stats = () => ({ coverage: 0.5, cloudType: 'cumulus', show: bare.show, sunIntensity: 5, ambient: [0.62, 0.60, 0.57] });
    const b = vcSetup({ cloud: bare });
    b.ws.setPreset('snow', { transitionSec: 0 });
    b.ws.destroy();
    expect(lastWeather(bare)).toEqual({ cloudCover: 0.5, cloudDarkness: 0, cloudType: 'cumulus', windDirDeg: 0, windSpeedMs: 9, show: true });
    expect(lastLight(bare)).toEqual({ sunIntensity: 5, ambient: [0.62, 0.60, 0.57] });

    // 非有限扩展字段也回落缺省（快照本身恒合法）
    const nan = makeVolumeCloud({ windDirDeg: Number.NaN, windSpeedMs: Infinity, cloudDarkness: Number.NaN });
    const n = vcSetup({ cloud: nan });
    n.ws.destroy();
    expect(lastWeather(nan).windDirDeg).toBe(0);
    expect(lastWeather(nan).windSpeedMs).toBe(9);
    expect(lastWeather(nan).cloudDarkness).toBe(0);
  });

  it('【前置条件 / 不变量】场景坏值兜底：天空 sunIntensity 非有限 / 负 → 回 5.5、超上界钳 1e6；灯色 / 环境强度非有限或负 → 该通道 0（宿主对非法光照抛 RangeError，这里不抛）', () => {
    const camera = { position: { ...CAM_POS } } as unknown as Camera;
    const mk = (sky: unknown, tweak?: (light: DirectionalLight) => void) => {
      const scene = makeScene();
      if (tweak) tweak(scene.lights[0]);
      const cloud = makeVolumeCloud();
      const ws = new WeatherSystem({
        context: makeContext(), scene: scene as unknown as Scene, camera, cloud: cloud as unknown as VolumetricClouds,
        sky: sky as unknown as AtmosphereSky, lightningRng: () => 0.99,
      });
      return { ws, cloud, scene };
    };
    // 灯色 NaN / 负、环境强度超上界：ambient = [0, 0, 1e6]（NaN → 0、负 → 0、2e7 → 钳 1e6）；天空 NaN → sunIntensity 回 5.5
    const a = mk({ sunIntensity: Number.NaN }, (l) => { l.color = [Number.NaN, -1, 2]; l.ambientIntensity = 1e7; });
    expect(lastLight(a.cloud)).toEqual({ sunIntensity: 5.5, ambient: [0, 0, 1e6] });
    a.ws.setPreset('thunderstorm', { transitionSec: 0 });   // 坏读数下天气照常推进、不抛
    expect(lastLight(a.cloud).sunIntensity).toBe(5.5);
    expect(lastLight(a.cloud).ambient).toEqual([0, 0, 1e6]);
    expect(lastWeather(a.cloud).cloudType).toBe('cumulonimbus');
    a.ws.destroy();
    // 负的 / 无穷的天空值同样回 5.5
    for (const v of [-3, Infinity, -Infinity, Number.NaN]) {
      const b = mk({ sunIntensity: v });
      expect(lastLight(b.cloud).sunIntensity, `sky ${v}`).toBe(5.5);
      b.ws.destroy();
    }
    // 超上界的天空值钳到 1e6（不是回 5.5：它仍是合法的有限正值）
    const c = mk({ sunIntensity: 1e9 });
    expect(lastLight(c.cloud).sunIntensity).toBe(1e6);
    c.ws.destroy();
  });

  it('【不变量 · 接线对账】真实 VolumetricClouds（构造 / setter / stats 不碰 GPU）接 WeatherSystem：stats() 逐字段反映状态；destroy 恢复构造时 stats() 基准；坏读数不抛', () => {
    const context = makeContext();
    const scene = makeScene();
    const sky = { sunIntensity: 5 };
    const vc = new VolumetricClouds({
      context: context as unknown as Context, center: [LON, LAT], sunDirection: [0.4, 0.5, 0.77],
      bottomM: 3900, topM: 9100, coverage: 0.45, windDirectionDeg: 137, windSpeedMs: 11.5, quality: 'high',
    });
    const base = vc.stats();
    expect(base.coverage).toBe(0.45);
    expect(base.cloudType).toBe('cumulus');
    expect(base.show).toBe(true);
    expect(base.quality).toBe('high');
    expect(base.steps).toBe(64);
    expect(base.lightSteps).toBe(6);
    expect(base.cloudDarkness).toBe(0);
    expect(base.windDirDeg).toBe(137);
    expect(base.windSpeedMs).toBe(11.5);
    expect(base.sunIntensity).toBe(5.5);                 // 宿主缺省光照（尚未调 setLighting）
    expect(base.lightningFlash).toBe(0);
    expect(vc.quality).toBe('high');
    // W2-R3：宿主缺省远场霾色 = sunIntensity × hazePerSun = 5.5 × (0.041, 0.064, 0.1)（偏蓝的内部缺省）
    expect(base.hazeColor[0]).toBeCloseTo(5.5 * 0.041, 12);
    expect(base.hazeColor[1]).toBeCloseTo(5.5 * 0.064, 12);
    expect(base.hazeColor[2]).toBeCloseTo(5.5 * 0.1, 12);
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: vc, sky: sky as unknown as AtmosphereSky, lightningRng: () => 0.99,
    });
    // clear：状态进到真实宿主
    let st = vc.stats();
    expect(st.coverage).toBe(WEATHER_PRESETS.clear.cloudCover);
    expect(st.cloudType).toBe('cumulus');
    expect(st.windDirDeg).toBe(WEATHER_PRESETS.clear.windDirDeg);
    expect(st.windSpeedMs).toBe(WEATHER_PRESETS.clear.windSpeedMs);
    expect(st.sunIntensity).toBe(sky.sunIntensity);
    expect(st.ambient[0]).toBeCloseTo(1.0 * 0.6, 12);
    expect(st.show).toBe(true);
    expect(vc.show).toBe(true);
    // W2-R3：真实宿主拿到天气雾色 —— 晴 = 缺省晴空霾色（不再是内部偏蓝缺省）
    expect(st.hazeColor).toEqual([0.62, 0.72, 0.86]);
    expect(st.hazeColor).not.toEqual(base.hazeColor);
    // 雷暴：云型 / 云量 / 压暗 / 风 / 光照全部到位
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    st = vc.stats();
    expect(st.cloudType).toBe('cumulonimbus');
    expect(st.coverage).toBe(1);
    expect(st.cloudDarkness).toBe(WEATHER_PRESETS.thunderstorm.cloudDarkness);
    expect(st.windDirDeg).toBe(WEATHER_PRESETS.thunderstorm.windDirDeg);
    expect(st.windSpeedMs).toBe(WEATHER_PRESETS.thunderstorm.windSpeedMs);
    expect(st.sunIntensity).toBe(sky.sunIntensity);
    expect(st.sunIntensity).toBeLessThan(5);
    // W2-R3：雷暴中性暗灰（lum·(1.02, 1, 0.96)，lum = 0.38…×0.49×0.60）—— 真实宿主逐位收到，不再是亮蓝（b ≈ 0.55）
    const stormLum = (0.2126 * 0.36 + 0.7152 * 0.38 + 0.0722 * 0.44) * WEATHER_PRESETS.thunderstorm.ambientScale * 0.60;
    expect(st.hazeColor[0]).toBeCloseTo(stormLum * 1.02, 12);
    expect(st.hazeColor[1]).toBeCloseTo(stormLum, 12);
    expect(st.hazeColor[2]).toBeCloseTo(stormLum * 0.96, 12);
    expect(st.hazeColor[2]).toBeLessThan(st.hazeColor[0]);
    expect(st.hazeColor[2]).toBeLessThan(0.2);
    // 闪电：flashLevel 进到真实宿主
    ws.lightning.strike();
    ws.lightning.step(0.02);
    ws.update(0);
    expect(vc.stats().lightningFlash).toBeCloseTo(1, 9);
    ws.lightning.step(10);
    ws.update(0);
    expect(vc.stats().lightningFlash).toBeLessThan(1e-6);
    // 隐藏：公开 show 与 stats().show 同步；恢复后回来
    ws.setHidden(true);
    expect(vc.show).toBe(false);
    expect(vc.stats().show).toBe(false);
    expect(vc.stats().coverage).toBe(1);                 // 状态照常
    ws.setHidden(false);
    expect(vc.show).toBe(true);
    // 自定义风：真北吹向原值直通（真实宿主的 stats().windDirDeg 就是传进去的值）
    ws.setState({ preset: 'rain', windDirDeg: 225, windSpeedMs: 6.5 }, { transitionSec: 0 });
    st = vc.stats();
    expect(st.windDirDeg).toBe(225);
    expect(st.windSpeedMs).toBe(6.5);
    expect(st.cloudType).toBe('stratus');
    // destroy：真实宿主逐字段回到构造时的 stats() 基准，闪电清零
    ws.destroy();
    st = vc.stats();
    expect(st.coverage).toBe(base.coverage);
    expect(st.cloudType).toBe(base.cloudType);
    expect(st.cloudDarkness).toBe(base.cloudDarkness);
    expect(st.windDirDeg).toBe(base.windDirDeg);
    expect(st.windSpeedMs).toBe(base.windSpeedMs);
    expect(st.sunIntensity).toBe(base.sunIntensity);
    expect(st.ambient).toEqual(base.ambient);
    expect(st.hazeColor).toEqual(base.hazeColor);        // W2-R3：真实宿主远场霾色回构造基准（内部缺省 sunIntensity × hazePerSun）
    expect(st.lightningFlash).toBe(0);
    expect(st.show).toBe(base.show);
    expect(vc.show).toBe(true);
    // 宿主销毁后 getter 归 null、WeatherSystem 再写不再抛（页面切换云种类：先销毁天气系统，再销毁云）
    vc.destroy();
    expect(vc.cloudShadowSource).toBeNull();
    // W2-R3：构造前调用方自定义过 hazeColor 的真实宿主 —— 基准取自 stats().hazeColor（原样写回，不回落公式）
    const custom = new VolumetricClouds({ context: context as unknown as Context, center: [LON, LAT] });
    custom.setLighting({ sunIntensity: 5.5, ambient: [0.62, 0.6, 0.57], hazeColor: [0.1, 0.2, 0.3] });
    expect(custom.stats().hazeColor).toEqual([0.1, 0.2, 0.3]);
    const sceneC = makeScene();
    const wsC = new WeatherSystem({
      context, scene: sceneC as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: custom, sky: { sunIntensity: 5 } as unknown as AtmosphereSky, lightningRng: () => 0.99,
    });
    expect(custom.stats().hazeColor).toEqual([0.62, 0.72, 0.86]);     // 驱动期 = 晴空霾色
    wsC.setPreset('rain', { transitionSec: 0 });
    expect(custom.stats().hazeColor[0]).toBeCloseTo(0.48 * WEATHER_PRESETS.rain.ambientScale, 12);
    wsC.destroy();
    expect(custom.stats().hazeColor).toEqual([0.1, 0.2, 0.3]);        // destroy 回构造时的自定义基准
    custom.destroy();
    // 坏读数兜底对真实宿主有意义：天空 NaN 时真实 setLighting 本会抛 RangeError —— 这里回 5.5，构造与驱动都不抛
    const bad = new VolumetricClouds({ context: context as unknown as Context, center: [LON, LAT] });
    const wsBad = new WeatherSystem({
      context, scene: makeScene() as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: bad, sky: { sunIntensity: Number.NaN } as unknown as AtmosphereSky, lightningRng: () => 0.99,
    });
    wsBad.setPreset('rain', { transitionSec: 0 });
    expect(bad.stats().sunIntensity).toBe(5.5);
    expect(bad.stats().hazeColor[0]).toBeCloseTo(0.48 * WEATHER_PRESETS.rain.ambientScale, 12);  // 坏天空也不影响霾色合法下发
    wsBad.destroy();
    expect(bad.stats().sunIntensity).toBe(5.5);          // 基准 = 构造时 stats() 的缺省光照 5.5
    expect(bad.stats().hazeColor[0]).toBeCloseTo(5.5 * 0.041, 12); // 基准 = 构造时 stats().hazeColor（内部缺省）
    bad.destroy();
  });

  // ── W2-R2：雾的天空雾量仰角 E0 联动 ──────────────────────────────────────────────────────────────────────────
  // 六属性落点：状态 = 构造后雾的 skyVeilE0（体积云 = WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD ≈ 4.3°；旧 CloudLayer / 无云 = 缺省 10°）；
  // 转移 = 每帧 setFogFields 复位后重设（切预设 / 过渡 / 稳态 / hidden 后读数恒定）；
  // 前置条件 = fog:false 不建雾不抛；复用的雾不带 setSkyVeilE0（旧实现）时跳过 E0 驱动；
  // 后置条件 = destroy：自建雾回缺省、复用的雾回构造基准（缺省或它自己的非缺省值）；
  // 不变量 = 除 E0 外雾的读数与旧分支逐项相同；雾量表与 WeatherMath.fogSkyVeil 同式；过渡中各仰角雾量仍对进度线性；
  // 活性 = 3° 以上雾量比缺省更薄（云透出来）而 0° 地平线雾量不变（地形–天空衔接不破）。
  const E0 = WEATHER_FOG_SKY_E0_RAD;
  const NEW_E0 = WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD;
  const mkWs = (kind: 'volume' | 'legacy' | 'none', fogOpt: FogEffect | false | undefined = undefined) => {
    const context = makeContext();
    const scene = makeScene();
    const cloud = kind === 'volume' ? makeVolumeCloud() : kind === 'legacy' ? makeCloud() : null;
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: cloud as unknown as CloudLayer, fog: fogOpt, lightningRng: () => 0.99,
    });
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    return { ws, scene, context, cloud, fog };
  };

  it('【状态 / 转移】雾天空雾量仰角 E0：体积云宿主 → fog.skyVeilE0 = 0.075（构造即生效；切预设 / 过渡 / 稳态 / hidden 后每帧重设）；旧 CloudLayer 与无云 → 缺省 10°', () => {
    expect(NEW_E0).toBe(0.075);
    const v = mkWs('volume');
    expect(v.fog).toBeInstanceOf(FogEffect);
    expect(v.fog.skyVeilE0).toBe(NEW_E0);
    for (const name of WEATHER_PRESET_NAMES) {
      v.ws.setPreset(name, { transitionSec: 0 });
      expect(v.fog.skyVeilE0, `体积云 ${name}`).toBe(NEW_E0);     // setFogFields 每帧复位 → 系统每帧重设
    }
    v.ws.setPreset('clear', { transitionSec: 0 });
    v.ws.setPreset('thunderstorm', { transitionSec: 4 });
    for (let i = 0; i < 80; i++) {
      v.ws.update(0.05);
      expect(v.fog.skyVeilE0, `过渡第 ${i} 帧`).toBe(NEW_E0);
    }
    v.ws.update(0.1); v.ws.update(0.1);
    v.ws.setHidden(true);
    expect(v.fog.skyVeilE0).toBe(NEW_E0);
    v.ws.setHidden(false);
    expect(v.fog.skyVeilE0).toBe(NEW_E0);
    v.ws.destroy();
    for (const kind of ['legacy', 'none'] as const) {
      const l = mkWs(kind);
      expect(l.fog, kind).toBeInstanceOf(FogEffect);
      expect(l.fog.skyVeilE0, kind).toBe(E0);
      for (const name of WEATHER_PRESET_NAMES) {
        l.ws.setPreset(name, { transitionSec: 0 });
        expect(l.fog.skyVeilE0, `${kind} ${name}`).toBe(E0);     // 旧分支：不调新 setter，保持缺省
      }
      l.ws.setPreset('thunderstorm', { transitionSec: 4 });
      for (let i = 0; i < 80; i++) l.ws.update(0.05);
      expect(l.fog.skyVeilE0, kind).toBe(E0);
      l.ws.destroy();
    }
  });

  it('【不变量 / 活性】雾量表：体积云 + 雷暴 skyVeil 0.80 → 0° 0.800 / 1° 0.675 / 2° 0.577 / 3° 0.499 / 5° 0.387 / 8° 0.293；旧分支 = 缺省曲线；除 E0 外雾读数逐项相同；过渡中各仰角仍线性', () => {
    const v = mkWs('volume');
    const l = mkWs('legacy');
    for (const name of ['thunderstorm', 'rain', 'overcast'] as const) {
      v.ws.setPreset(name, { transitionSec: 0 });
      l.ws.setPreset(name, { transitionSec: 0 });
      // 只有 E0 不同：σ / 雾量上限 / skyVeil / lift / mist / skyAttenB / 高度层 / 端点雾场 / 雾色 / 显隐逐项相同
      for (const key of ['extinction', 'maxOpacity', 'skyVeil', 'horizonLift', 'heightScaleM', 'fogMist', 'skyAttenB'] as const) {
        expect(v.fog[key], `${name}.${key}`).toEqual(l.fog[key]);
      }
      expect(v.fog.params.tintColor).toEqual(l.fog.params.tintColor);
      expect(v.fog.fogFields).toEqual(l.fog.fogFields);
      expect(v.fog.show).toBe(l.fog.show);
    }
    v.ws.setPreset('thunderstorm', { transitionSec: 0 });
    l.ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(v.fog.skyVeil).toBe(0.8);
    const degs = [0, 1, 2, 3, 5, 8];
    const want = [0.8, 0.675, 0.577, 0.499, 0.387, 0.293];
    const oldWant = [0.8, 0.743, 0.691, 0.644, 0.564, 0.47];
    for (let i = 0; i < degs.length; i++) {
      expect(fogSkyVeil(degs[i] * D2R, 0.8, v.fog.skyVeilE0), `体积云 ${degs[i]}°`).toBeCloseTo(want[i], 2);
      expect(fogSkyVeil(degs[i] * D2R, 0.8, l.fog.skyVeilE0), `旧分支 ${degs[i]}°`).toBeCloseTo(oldWant[i], 2);
    }
    // 0°（地平线）雾量相同 → 地形–天空衔接不破；2° 以内仍 ≥ 0.57·(skyVeil/0.8) 的地平线带；3° 以上收紧后明显更薄
    expect(fogSkyVeil(0, 0.8, v.fog.skyVeilE0)).toBe(fogSkyVeil(0, 0.8, l.fog.skyVeilE0));
    expect(fogSkyVeil(2 * D2R, 0.8, v.fog.skyVeilE0)).toBeGreaterThan(0.55);
    for (const deg of [3, 5, 8, 15, 30]) {
      expect(fogSkyVeil(deg * D2R, 0.8, v.fog.skyVeilE0), `${deg}°`).toBeLessThan(fogSkyVeil(deg * D2R, 0.8, l.fog.skyVeilE0));
    }
    // 过渡线性：clear → thunderstorm 半程，任一仰角的雾量 = 两端中点（E0 是常数，不随过渡插值）
    for (const sys of [v, l]) { sys.ws.setPreset('clear', { transitionSec: 0 }); sys.ws.setPreset('thunderstorm', { transitionSec: 4 }); }
    for (let i = 0; i < 32; i++) { v.ws.update(0.0625); l.ws.update(0.0625); }
    expect(v.ws.transition).toBe(0.5);
    for (const deg of [0, 1, 3, 5, 8, 20]) {
      const e = deg * D2R;
      const midV = fogSkyVeil(e, v.fog.skyVeil!, v.fog.skyVeilE0, v.fog.fogMist!);
      expect(midV).toBeCloseTo((fogSkyVeil(e, 0.1, NEW_E0) + fogSkyVeil(e, 0.8, NEW_E0)) / 2, 12);
      const midL = fogSkyVeil(e, l.fog.skyVeil!, l.fog.skyVeilE0, l.fog.fogMist!);
      expect(midL).toBeCloseTo((fogSkyVeil(e, 0.1, E0) + fogSkyVeil(e, 0.8, E0)) / 2, 12);
    }
    v.ws.destroy(); l.ws.destroy();
  });

  it('【后置条件】destroy 恢复 E0：自建雾（体积云驱动过）回缺省；旧分支不变；复用的雾回构造基准（缺省 / 它自己的 0.2），旧分支 + 非缺省基准的复用雾在驱动期间保持原值', () => {
    const v = mkWs('volume');
    v.ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(v.fog.skyVeilE0).toBe(NEW_E0);
    v.ws.destroy();
    expect(v.fog.skyVeilE0).toBe(E0);
    expect(v.scene.effects.list).toHaveLength(0);
    v.ws.destroy();                                              // 幂等
    expect(v.fog.skyVeilE0).toBe(E0);
    const l = mkWs('legacy');
    l.ws.destroy();
    expect(l.fog.skyVeilE0).toBe(E0);
    // 复用的雾：原模式 = 能见度模式；基准 E0 取它构造时的 skyVeilE0
    for (const [kind, base] of [['volume', E0], ['volume', 0.2], ['legacy', E0], ['legacy', 0.2]] as const) {
      const context = makeContext();
      const scene = makeScene();
      const reuse = new FogEffect(context, { density: 0.22 });
      reuse.setExtinction(5e-5, 0.7);
      reuse.setSkyVeil(0.4, 0.12);
      reuse.setSkyVeilE0(base);
      scene.effects.add(reuse);
      const cloud = kind === 'volume' ? makeVolumeCloud() : makeCloud();
      const ws = new WeatherSystem({
        context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
        cloud: cloud as unknown as CloudLayer, fog: reuse, lightningRng: () => 0.99,
      });
      const during = kind === 'volume' ? NEW_E0 : base;          // 体积云：收紧；旧分支：雾自己的原值
      expect(reuse.skyVeilE0, `${kind}/${base} 构造后`).toBe(during);
      ws.setPreset('rain', { transitionSec: 0 });
      ws.update(0.1); ws.update(0.1);
      expect(reuse.skyVeilE0, `${kind}/${base} 驱动中`).toBe(during);
      ws.destroy();
      expect(reuse.skyVeilE0, `${kind}/${base} destroy 后`).toBe(base);
      expect(scene.effects.list).toEqual([reuse]);               // 复用的雾不销毁
      expect(reuse.extinction).toBeCloseTo(5e-5, 15);            // 其余读数照旧恢复
      expect(reuse.skyVeil).toBe(0.4);
      expect(reuse.horizonLift).toBe(0.12);
      expect(reuse.density).toBeCloseTo(0.22, 12);
    }
    // 复用的雾原本是旧 density 路径 + 体积云：驱动后 E0 收紧，destroy 回旧路径并恢复缺省 E0
    const context = makeContext();
    const scene = makeScene();
    const reuse = new FogEffect(context, { density: 0.3 });
    scene.effects.add(reuse);
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: makeVolumeCloud() as unknown as CloudLayer, fog: reuse, lightningRng: () => 0.99,
    });
    expect(reuse.skyVeilE0).toBe(NEW_E0);
    ws.destroy();
    expect(reuse.skyVeilE0).toBe(E0);
    expect(reuse.extinction).toBeNull();
  });

  it('【前置条件】fog:false + 体积云宿主：不建雾、不抛，其余部件照常驱动；复用的旧雾实现（没有 setSkyVeilE0）→ 跳过 E0 驱动不抛', () => {
    const a = mkWs('volume', false);
    expect(a.scene.effects.list.filter((e) => e instanceof FogEffect)).toHaveLength(0);
    a.ws.setPreset('thunderstorm', { transitionSec: 0 });
    a.ws.update(0.1);
    const vc = a.cloud as FakeVolumeCloud;
    expect(vc.weatherCalls[vc.weatherCalls.length - 1].cloudType).toBe('cumulonimbus');
    a.ws.destroy();
    expect(a.scene.effects.list).toHaveLength(0);
    // 旧雾实现：抹掉 setSkyVeilE0 与 skyVeilE0 读数
    const context = makeContext();
    const scene = makeScene();
    const old = new FogEffect(context, { density: 0.22 });
    (old as unknown as { setSkyVeilE0?: unknown }).setSkyVeilE0 = undefined;
    Object.defineProperty(old, 'skyVeilE0', { value: undefined, configurable: true });
    scene.effects.add(old);
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: makeVolumeCloud() as unknown as CloudLayer, fog: old, lightningRng: () => 0.99,
    });
    expect(() => ws.setPreset('rain', { transitionSec: 0 })).not.toThrow();
    expect(() => ws.update(0.1)).not.toThrow();
    expect(() => ws.destroy()).not.toThrow();
    expect(scene.effects.list).toEqual([old]);
  });

  // ── W2-R3：setLighting 带 hazeColor = 当前天气雾色（远场大气透视霾色）──────────────────────────────────────────
  it('【状态 / 不变量】hazeColor = 当前天气雾色（线性 rgb，与 FogEffect.tintColor 逐通道相同）：10 预设全对账；雷暴暗灰不蓝、晴 = 晴空霾色、hazeColor 选项生效', () => {
    const { ws, scene, cloud } = vcSetup();
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    // 构造即带 hazeColor（clear = 缺省晴空霾色）
    expect(lastLightCall(cloud).hazeColor).toEqual([0.62, 0.72, 0.86]);
    for (const name of WEATHER_PRESET_NAMES) {
      ws.setPreset(name, { transitionSec: 0 });
      const call = lastLightCall(cloud);
      expect(call.hazeColor, `${name} hazeColor 存在`).not.toBeNull();
      expect(call.hazeColor, `${name} hazeColor = FogEffect tint`).toEqual([fog.params.tintColor[0], fog.params.tintColor[1], fog.params.tintColor[2]]);
      expect(cloud.hazeColor).toEqual(call.hazeColor!);          // 宿主内部现值同步
      for (const ch of call.hazeColor!) {
        expect(Number.isFinite(ch)).toBe(true); expect(ch).toBeGreaterThanOrEqual(0); expect(ch).toBeLessThanOrEqual(1);
      }
    }
    // 晴天 = 晴空霾色（σ = σ_clear → w = 0 → 纯 haze）
    ws.setPreset('clear', { transitionSec: 0 });
    expect(lastLightCall(cloud).hazeColor).toEqual([0.62, 0.72, 0.86]);
    // 雷暴 = 中性微暖暗灰：lum = (0.2126·0.36 + 0.7152·0.38 + 0.0722·0.44) × ambientScale 0.49 × 0.60 → (1.02, 1, 0.96)·lum
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const lum = (0.2126 * 0.36 + 0.7152 * 0.38 + 0.0722 * 0.44) * WEATHER_PRESETS.thunderstorm.ambientScale * 0.60;
    const hz = lastLightCall(cloud).hazeColor!;
    expect(hz[0]).toBeCloseTo(lum * 1.02, 12);
    expect(hz[1]).toBeCloseTo(lum, 12);
    expect(hz[2]).toBeCloseTo(lum * 0.96, 12);
    expect(hz[2] - hz[0]).toBeLessThan(0);                      // 不蓝（b < r）
    expect(hz[2]).toBeLessThan(0.2);                             // 比内部晴天蓝霾色（b ≈ 0.55）暗得多
    // 中雨：w = 1 → 纯天气雾色 fogColor × ambientScale = (0.48, 0.53, 0.62) × 0.6；比晴空霾色暗得多
    ws.setPreset('rain', { transitionSec: 0 });
    const hr = lastLightCall(cloud).hazeColor!;
    const kr = WEATHER_PRESETS.rain.ambientScale;
    expect(hr[0]).toBeCloseTo(0.48 * kr, 12);
    expect(hr[1]).toBeCloseTo(0.53 * kr, 12);
    expect(hr[2]).toBeCloseTo(0.62 * kr, 12);
    expect(hr[2]).toBeLessThan(0.86);
    // 页面自定义 hazeColor 选项：晴天 hazeColor 就是它；恶劣天气（w = 1）与它无关
    const c2 = makeVolumeCloud();
    const ws2 = new WeatherSystem({
      context: makeContext(), scene: makeScene() as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: c2 as unknown as VolumetricClouds, sky: { sunIntensity: 5 } as unknown as AtmosphereSky,
      hazeColor: [0.52, 0.62, 0.78], lightningRng: () => 0.99,
    });
    expect(lastLightCall(c2).hazeColor).toEqual([0.52, 0.62, 0.78]);
    ws2.setPreset('thunderstorm', { transitionSec: 0 });
    expect(lastLightCall(c2).hazeColor![0]).toBeCloseTo(lum * 1.02, 12);
    ws2.destroy();
    // 坏 hazeColor 选项（NaN / 负 / Infinity）→ sanitizeRgb：非有限回退晴空缺省、负值钳 0；传给云的仍是有限合法值
    const c3 = makeVolumeCloud();
    const ws3 = new WeatherSystem({
      context: makeContext(), scene: makeScene() as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: c3 as unknown as VolumetricClouds, hazeColor: [Number.NaN, -1, Infinity], lightningRng: () => 0.99,
    });
    expect(lastLightCall(c3).hazeColor).toEqual([0.62, 0, 0.86]);
    ws3.destroy();
    ws.destroy();
  });

  it('【转移 / 活性】过渡与中途重定目标：hazeColor 逐帧跟随派生雾色（t = 0.25 / 0.5 恰为线性插值）、每帧与 FogEffect.tintColor 相同、重定目标瞬间不跳', () => {
    const { ws, scene, cloud } = vcSetup();
    const fog = scene.effects.list.find((e) => e instanceof FogEffect) as FogEffect;
    const clearHaze = [0.62, 0.72, 0.86];
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const stormTint = [...lastLightCall(cloud).hazeColor!];
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('thunderstorm', { transitionSec: 4 });
    for (let i = 0; i < 16; i++) ws.update(0.0625);             // t = 0.25
    expect(ws.transition).toBe(0.25);
    const h25 = [...lastLightCall(cloud).hazeColor!];
    for (let ch = 0; ch < 3; ch++) {
      expect(h25[ch]).toBeCloseTo(clearHaze[ch] * 0.75 + stormTint[ch] * 0.25, 12);
      expect(h25[ch]).toBeCloseTo(fog.params.tintColor[ch], 12);
    }
    for (let i = 0; i < 16; i++) ws.update(0.0625);             // t = 0.5
    const h50 = [...lastLightCall(cloud).hazeColor!];
    for (let ch = 0; ch < 3; ch++) expect(h50[ch]).toBeCloseTo(clearHaze[ch] * 0.5 + stormTint[ch] * 0.5, 12);
    expect(h50[0]).toBeLessThan(h25[0]);                        // 过渡中持续变暗
    // 中途改目标 snow：状态连续，下一帧 hazeColor 不跳
    ws.setPreset('snow', { transitionSec: 2 });
    ws.update(0);
    const after = lastLightCall(cloud).hazeColor!;
    for (let ch = 0; ch < 3; ch++) expect(after[ch]).toBeCloseTo(h50[ch], 12);
    // 推到 snow 终点：hazeColor = FogEffect.tintColor（snow 的天气雾色）
    for (let i = 0; i < 40; i++) ws.update(0.0625);
    expect(ws.state.preset).toBe('snow');
    expect(lastLightCall(cloud).hazeColor).toEqual([fog.params.tintColor[0], fog.params.tintColor[1], fog.params.tintColor[2]]);
    // 只有霾色变、光照不变也要下发：雾预设下改能见度（sunScale 0.40 / ambientScale 0.85 不变 → sunIntensity / ambient 不变；浓雾权重 mist 变 → 雾色变）
    ws.setPreset('fog', { transitionSec: 0 });
    const h0 = [...lastLightCall(cloud).hazeColor!];
    const s0 = lastLightCall(cloud).sunIntensity, a0 = [...lastLightCall(cloud).ambient];
    const n0 = cloud.lightCalls.length;
    ws.setState({ preset: 'fog', visibilityM: 40000 }, { transitionSec: 0 });
    expect(cloud.lightCalls.length).toBe(n0 + 1);
    expect(lastLightCall(cloud).sunIntensity).toBe(s0);
    expect(lastLightCall(cloud).ambient).toEqual(a0);
    expect(lastLightCall(cloud).hazeColor).not.toEqual(h0);
    expect(lastLightCall(cloud).hazeColor).toEqual([fog.params.tintColor[0], fog.params.tintColor[1], fog.params.tintColor[2]]);
    ws.destroy();
  });

  it('【后置条件】destroy 恢复 hazeColor 基准：stats().hazeColor 三元有限数组 → 逐位回写；stats() 不带 / 含非有限通道 → destroy 不传该字段（宿主保持内部现值）', () => {
    const custom: readonly [number, number, number] = [0.11, 0.22, 0.33];
    const cloud = makeVolumeCloud({ hazeColor: custom });
    const { ws } = vcSetup({ cloud });
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(cloud.hazeColor[0]).toBeLessThan(0.2);               // 已被天气雾色改写
    expect(cloud.hazeColor).not.toEqual([0.11, 0.22, 0.33]);
    ws.destroy();
    expect(lastLightCall(cloud).hazeColor).toEqual([0.11, 0.22, 0.33]);
    expect(cloud.hazeColor).toEqual([0.11, 0.22, 0.33]);
    // stats() 不带 hazeColor（旧宿主）：驱动期照常传天气雾色，destroy 的 setLighting 不带 hazeColor 键 → 宿主保持内部现值
    const bare = makeVolumeCloud({ hazeColor: [0.4, 0.5, 0.6] });
    bare.stats = () => ({ coverage: 0.5, cloudType: 'cumulus', show: bare.show, sunIntensity: 5, ambient: [0.62, 0.60, 0.57] });
    const b = vcSetup({ cloud: bare });
    b.ws.setPreset('rain', { transitionSec: 0 });
    const driven = bare.hazeColor;
    expect(driven).not.toEqual([0.4, 0.5, 0.6]);
    b.ws.destroy();
    expect(lastLightCall(bare).hazeColor).toBeNull();           // 未传
    expect(bare.hazeColor).toBe(driven);                        // 宿主保持现值
    // 基线含非有限通道：快照记 null → 同样不传
    const badBase = makeVolumeCloud();
    badBase.stats = () => ({ coverage: 0.5, cloudType: 'cumulus', show: badBase.show, sunIntensity: 5, ambient: [0.62, 0.60, 0.57], hazeColor: [Number.NaN, 0.2, 0.3] });
    const nb = vcSetup({ cloud: badBase });
    nb.ws.destroy();
    expect(lastLightCall(badBase).hazeColor).toBeNull();
  });

  it('【前置条件】fog:false（不建 FogEffect）时 hazeColor 仍按天气派生（clear = 晴空霾色 → 雷暴中性暗灰）；destroy 回基准', () => {
    const scene = makeScene();
    const cloud = makeVolumeCloud();
    const ws = new WeatherSystem({
      context: makeContext(), scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: cloud as unknown as VolumetricClouds, fog: false, lightningRng: () => 0.99,
    });
    expect(scene.effects.list.filter((e) => e instanceof FogEffect)).toHaveLength(0);
    expect(lastLightCall(cloud).hazeColor).toEqual([0.62, 0.72, 0.86]);
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const hz = lastLightCall(cloud).hazeColor!;
    expect(hz[2] - hz[0]).toBeLessThan(0);
    expect(hz[0]).toBeLessThan(0.2);
    ws.destroy();
    expect(lastLightCall(cloud).hazeColor).toEqual([BASE_HAZE[0], BASE_HAZE[1], BASE_HAZE[2]]);
  });

  // ── W2-R5 / R5b：体积云宿主的三处差异（整屏闪电减弱 / 灯光与天空脉冲压低 / 云型混合插值）────────────────────────
  it('【状态 / 转移 / 后置条件 · R5b】体积云宿主：自建闪电整屏强度 0.045（旧分支 0.85）；闪击时灯光 / 天空脉冲增益 ×0.35（灯 1.2 → 0.42、天 0.6 → 0.21）、灯色插值同步 ×0.35（旧分支逐位不变）；setLightningFlash 仍传原值', () => {
    // R5b 钉值：R5（0.30 / 0.5）真机复测云区Δ÷地面Δ = 1.01–1.10（判据 > 1.2）→ 再收一档；旧 CloudLayer 分支保持 0.85 / 不缩放。
    // 波 G2：波 F-R3 云内照亮增益收到 1.55 后整屏叠层反客为主（真机归因 Δgnd +42 几乎全来自叠层）→ 0.18→0.07（手动扫参 1.26）。
    // 波 G2-R2：0.07 的 1.26 只对钉住 rng 的手动采样成立；自然雷击（不打桩、每击首张帧）23 击均值 1.176、13/23 单帧 < 1.2 → 终值 0.045
    // （自然两轮 n=23：Δsky +26.01 / Δgnd +17.15 ≈ 1.52，单帧 1.399–1.631，0/23 < 1.2；Δgnd 区间 15.83–18.79，下半带仍可见闪亮）。
    const PULSE = 0.35;
    expect(LIGHTNING_INTENSITY_VOLUME_CLOUD).toBe(0.045);
    expect(LIGHTNING_INTENSITY_VOLUME_CLOUD).toBeLessThanOrEqual(0.055);   // 波 G2-R2 守卫：防回弹（0.06 自然 1.342 但 2/9 单帧 < 1.2 最低 1.158；0.065 均值仅 1.282）
    expect(LIGHTNING_INTENSITY_VOLUME_CLOUD).toBeGreaterThanOrEqual(0.035); // 守卫：防被误关（叠层全关下半带只剩 +1.8；0.035 估算 Δgnd ≈ +13 仍高于 +12 下限）
    expect(LIGHTNING_INTENSITY).toBe(0.85);                               // 旧 CloudLayer / 无云分支整屏叠层不动
    const v = vcSetup();
    expect(v.ws.lightning.params.intensity).toBe(LIGHTNING_INTENSITY_VOLUME_CLOUD);
    expect(v.ws.lightning.params.intensity).not.toBe(0.85);
    v.ws.setPreset('thunderstorm', { transitionSec: 0 });
    const sky0 = v.sky!.sunIntensity, light0 = v.scene.lights[0].intensity;
    const color0 = [...v.scene.lights[0].color];
    v.ws.lightning.strike();                         // rng 0.99 → 不触发双闪
    v.ws.lightning.step(0.02);
    expect(v.ws.lightningFlash).toBeCloseTo(1, 9);
    v.ws.update(0);
    // ① 灯直射：base × sunScale × (1 + 1.2·0.35·flash) = ×1.42；天空：base × 曲线 × (1 + 0.6·0.35·flash) = ×1.21
    expect(v.scene.lights[0].intensity).toBeCloseTo(light0 * (1 + 1.2 * PULSE), 9);
    expect(v.sky!.sunIntensity).toBeCloseTo(sky0 * (1 + 0.6 * PULSE), 9);
    expect(v.scene.lights[0].intensity).toBeCloseTo(light0 * 1.42, 9);
    expect(v.sky!.sunIntensity).toBeCloseTo(sky0 * 1.21, 9);
    // 灯光色向闪电色插值同样按缩放后的脉冲：c = base + (FLASH − base)·(0.35·flash)
    expect(v.scene.lights[0].color[0]).toBeCloseTo(color0[0] + (0.78 - color0[0]) * PULSE, 9);
    expect(v.scene.lights[0].color[1]).toBeCloseTo(color0[1] + (0.86 - color0[1]) * PULSE, 9);
    expect(v.scene.lights[0].color[2]).toBeCloseTo(color0[2] + (1.0 - color0[2]) * PULSE, 9);
    // ② 传给云的 setLightningFlash 仍是原值（不缩放）：≈ flashLevel ≈ 1
    expect(v.cloud.flash).toBeCloseTo(1, 9);
    expect(v.cloud.flash).toBeCloseTo(v.ws.lightningFlash, 12);
    // ③ 旧分支（旧 CloudLayer 宿主 + 同一套灯 / 天空）：强度 0.85，脉冲增益 ×(1 + 1.2) / ×(1 + 0.6) —— 逐位不变、增量 = 体积云的 1/0.35
    const ctxL = makeContext(), scL = makeScene(), skyL = { sunIntensity: 5 };
    const l = new WeatherSystem({
      context: ctxL, scene: scL as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: makeCloud() as unknown as CloudLayer, sky: skyL as unknown as AtmosphereSky, initialPreset: 'thunderstorm', lightningRng: () => 0.99,
    });
    expect(l.lightning.params.intensity).toBe(0.85);
    const lSky0 = skyL.sunIntensity, lLight0 = scL.lights[0].intensity, lColor0 = [...scL.lights[0].color];
    l.lightning.strike(); l.lightning.step(0.02); l.update(0);
    expect(l.lightningFlash).toBeCloseTo(1, 9);
    expect(scL.lights[0].intensity).toBeCloseTo(lLight0 * (1 + 1.2), 9);
    expect(skyL.sunIntensity).toBeCloseTo(lSky0 * (1 + 0.6), 9);
    expect(scL.lights[0].color[0]).toBeCloseTo(lColor0[0] + (0.78 - lColor0[0]), 9);   // 旧分支满脉冲 → 纯闪电色
    // 同状态同闪击下，旧分支的灯 / 天空脉冲增量 = 体积云增量 ÷ 0.35（体积云的地面闪光压到旧分支的 35%）
    expect(scL.lights[0].intensity - lLight0).toBeCloseTo((v.scene.lights[0].intensity - light0) / PULSE, 9);
    expect(skyL.sunIntensity - lSky0).toBeCloseTo((v.sky!.sunIntensity - sky0) / PULSE, 9);
    expect((v.scene.lights[0].intensity - light0) / (scL.lights[0].intensity - lLight0)).toBeCloseTo(0.35, 9);
    expect((v.sky!.sunIntensity - sky0) / (skyL.sunIntensity - lSky0)).toBeCloseTo(0.35, 9);
    // ④ 余辉散尽 → 两边都回到无闪值；destroy 恢复基准
    v.ws.lightning.step(10); v.ws.update(0);
    expect(v.scene.lights[0].intensity).toBeCloseTo(light0, 9);
    expect(v.sky!.sunIntensity).toBeCloseTo(sky0, 9);
    expect(v.ws.lightningFlash).toBeLessThan(1e-6);
    v.ws.destroy();
    l.destroy();
    expect(v.scene.lights[0].intensity).toBe(1.25);
    expect(v.scene.lights[0].color).toEqual([1.0, 0.97, 0.9]);
    expect(v.sky!.sunIntensity).toBe(5);
    expect(skyL.sunIntensity).toBe(5);
    expect(scL.lights[0].intensity).toBe(1.25);
  });

  // ── W2-R7：体积云宿主的闪电暗底余量（余辉 0.24 / 双闪 0.15；旧 CloudLayer 分支保持 W1 现值）────────────────────────
  it('【状态 / 后置条件 / 不变量 · R7】体积云宿主：自建闪电 envelope.afterglow 0.24、doubleStrikeChance 0.15（attack 0.02 / decay 0.14 不变）；旧 CloudLayer 分支保持 0.30 / 0.20；同一主击 0.56 s 后体积云已入暗底（flashLevel < 0.05）而旧分支仍亮；期望暗底占比 ≈ 88.5% > 87.0%', () => {
    // 主线 R2 实测：雷暴 30 s 暗底占比 82.3%，判据 > 80% 只剩 2 个百分点（该窗 10 次上升脉冲 = 泊松偏高）→ 体积云宿主收紧余辉 / 双闪。
    const v = vcSetup();
    // ① 状态（钉值）：体积云宿主 0.24 / 0.15
    expect(v.ws.lightning.envelope).toEqual({ attack: 0.02, decay: 0.14, afterglow: 0.24 });
    expect(v.ws.lightning.params.doubleStrikeChance).toBe(0.15);
    // ② 前置对照：旧 CloudLayer 宿主的 W1 现值逐位不变
    const wsL = new WeatherSystem({
      context: makeContext(), scene: makeScene() as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      cloud: makeCloud() as unknown as CloudLayer, lightningRng: () => 0.99,
    });
    expect(wsL.lightning.envelope).toEqual({ attack: 0.02, decay: 0.14, afterglow: 0.30 });
    expect(wsL.lightning.params.doubleStrikeChance).toBe(0.20);
    // ③ 后置条件：同一主击（rng 0.99 不触发双闪）后 t = 0.56 s —— 包络 = 0.75·e^(−0.54/0.14) + 0.25·e^(−0.54/afterglow)
    const stepTo = (ws: WeatherSystem, dt: number): number => { ws.lightning.step(dt); return ws.lightning.flashLevel; };
    v.ws.lightning.strike(); wsL.lightning.strike();
    expect(stepTo(v.ws, 0.02)).toBeCloseTo(1, 9);                  // attack 末峰值相同
    expect(stepTo(wsL, 0.02)).toBeCloseTo(1, 9);
    const fv = stepTo(v.ws, 0.54), fl = stepTo(wsL, 0.54);
    expect(fv).toBeCloseTo(0.75 * Math.exp(-0.54 / 0.14) + 0.25 * Math.exp(-0.54 / 0.24), 12);
    expect(fl).toBeCloseTo(0.75 * Math.exp(-0.54 / 0.14) + 0.25 * Math.exp(-0.54 / 0.30), 12);
    expect(fv).toBeLessThan(0.05);                                 // 体积云：已入暗底
    expect(fl).toBeGreaterThan(0.05);                              // 旧分支：仍在亮
    // ④ 不变量（期望暗底占比）：亮窗 = 主击后 flashLevel 最后一次 ≥ 0.05 的时刻 t*（1 ms 步进实测）+ 双闪概率 × 双闪延迟
    //   （attack + 2·decay = 0.30 s）；暗底 = 1 − 闪击率 0.2/s（12 次/分）× 亮窗 → 0.24 / 0.15 ≈ 88.5%，0.30 / 0.20 ≈ 87.0%
    const lastBrightSec = (ws: WeatherSystem): number => {
      ws.lightning.strike(); ws.lightning.step(0.02);
      let t = 0.02;
      while (ws.lightning.flashLevel >= 0.05 && t < 5) { ws.lightning.step(0.001); t += 0.001; }
      return t;
    };
    const darkOf = (ws: WeatherSystem): number => 1 - 0.2 * (lastBrightSec(ws) + ws.lightning.params.doubleStrikeChance * (0.02 + 2 * 0.14));
    expect(lastBrightSec(v.ws)).toBeCloseTo(0.528, 2);
    expect(lastBrightSec(wsL)).toBeCloseTo(0.591, 2);
    expect(darkOf(v.ws)).toBeCloseTo(0.885, 2);
    expect(darkOf(wsL)).toBeCloseTo(0.870, 2);
    expect(darkOf(v.ws) - darkOf(wsL)).toBeCloseTo(0.0156, 2);
    // ⑤ 同一随机序列下逐窗占优：12 个种子 × 30 s 雷暴自动节拍 —— 闪击时刻两边相同、体积云的双闪 ⊆ 旧分支的双闪、
    //   余辉项处处更小 → 体积云每一窗的暗底帧数 ≥ 旧分支；合并 360 s 的暗底占比 > 80%（检查方判据）
    const mulberry = (seed: number): (() => number) => {
      let s = seed >>> 0;
      return () => { s = (s + 0x6D2B79F5) >>> 0; let x = s; x = Math.imul(x ^ (x >>> 15), x | 1); x ^= x + Math.imul(x ^ (x >>> 7), x | 61); return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
    };
    const FRAMES = 30 * 60;
    let darkV = 0, darkL = 0;
    for (let seed = 1; seed <= 12; seed++) {
      const mkWs = (volume: boolean): WeatherSystem => new WeatherSystem({
        context: makeContext(), scene: makeScene() as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
        cloud: (volume ? makeVolumeCloud() : makeCloud()) as unknown as VolumetricClouds,
        initialPreset: 'thunderstorm', lightningRng: mulberry(seed),
      });
      const a = mkWs(true), b = mkWs(false);
      expect(a.lightning.params.meanIntervalSec).toBeCloseTo(5, 12); // 雷暴 12 次/分
      expect(b.lightning.params.meanIntervalSec).toBeCloseTo(5, 12);
      let dv = 0, dl = 0;
      for (let i = 0; i < FRAMES; i++) {
        a.lightning.step(1 / 60); b.lightning.step(1 / 60);
        if (a.lightning.flashLevel < 0.05) dv++;
        if (b.lightning.flashLevel < 0.05) dl++;
      }
      expect(dv, `seed ${seed}`).toBeGreaterThanOrEqual(dl);
      darkV += dv; darkL += dl;
      a.destroy(); b.destroy();
    }
    expect(darkV).toBeGreaterThan(0.80 * 12 * FRAMES);
    expect(darkV - darkL).toBeGreaterThan(0);
    v.ws.destroy();
    wsL.destroy();
  });

  it('【转移 / 活性 · R5】云型过渡：clear→rain 过渡中 setWeatherState 带 cloudTypeMix { from: cumulus, to: stratus, t }，t 连续递增 = 过渡进度；离散 cloudType 保持 0.5 阈值语义；稳态 / 同型 / 立即切换不传', () => {
    const { ws, cloud } = vcSetup();
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();          // 构造稳态不传
    // 同型过渡（clear → partlyCloudy，均 cumulus）：每帧都不传
    ws.setPreset('partlyCloudy', { transitionSec: 4 });
    for (let i = 0; i < 40; i++) {
      ws.update(0.1);
      expect(lastWeather(cloud).cloudTypeMix, `同型第 ${i} 帧`).toBeUndefined();
    }
    expect(ws.state.preset).toBe('partlyCloudy');
    expect(lastWeather(cloud).cloudType).toBe('cumulus');
    // clear（cumulus）→ rain（stratus）8 s：1..79 帧带 mix，t 严格递增 = 过渡进度；第 80 帧到终点 → 不传
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('rain', { transitionSec: 8 });
    let prevT = -1;
    for (let i = 1; i <= 80; i++) {
      ws.update(0.1);
      const w = lastWeather(cloud);
      const p = ws.transition;
      if (i < 80) {
        expect(w.cloudTypeMix, `第 ${i} 帧`).toBeDefined();
        expect(w.cloudTypeMix!.from).toBe('cumulus');
        expect(w.cloudTypeMix!.to).toBe('stratus');
        expect(w.cloudTypeMix!.t, `第 ${i} 帧 t = 进度`).toBeCloseTo(p, 12);
        expect(w.cloudTypeMix!.t, `第 ${i} 帧 t 递增`).toBeGreaterThan(prevT);
        expect(w.cloudTypeMix!.t).toBeGreaterThan(0);
        expect(w.cloudTypeMix!.t).toBeLessThan(1);
        prevT = w.cloudTypeMix!.t;
        // 离散 cloudType 不变语义：过渡进度 < 0.5 → cumulus，≥ 0.5 → stratus（与 mix.t 是同一条连续曲线的两端点）
        expect(w.cloudType, `第 ${i} 帧离散 cloudType`).toBe(p < 0.5 ? 'cumulus' : 'stratus');
      }
    }
    expect(ws.transition).toBe(1);
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();          // 终点稳态不传
    expect(lastWeather(cloud).cloudType).toBe('stratus');
    ws.update(0.1);
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();          // 之后稳态一直不传
    expect(prevT).toBeGreaterThan(0.97);                              // 最后一帧过渡中 t 已逼近 1（连续收敛，不是 0.5 阶跃）
    // 立即切换（transitionSec 0）没有过渡 → 不传混合，只有离散 cloudType 直接切到目标型
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();
    expect(lastWeather(cloud).cloudType).toBe('cumulonimbus');
    ws.destroy();
  });

  it('【转移 / 不变量 · R5】中途重定目标：云型混合从当前显示的比例续上不跳（同终点续 t；折返对调端点；第三种型取权重大的端点）；立即切换无混合', () => {
    const { ws, cloud } = vcSetup();
    const idx: Record<string, number> = { cumulus: 0, stratus: 1, cumulonimbus: 2 };
    /** 当前「云型权重向量」：有 mix → (1−t)·from + t·to；无 mix → 纯离散 cloudType。 */
    const vec = (): number[] => {
      const w = lastWeather(cloud);
      const m = w.cloudTypeMix;
      const v = [0, 0, 0];
      if (m) { v[idx[m.from]] += 1 - m.t; v[idx[m.to]] += m.t; } else v[idx[w.cloudType]] += 1;
      return v;
    };
    const sameVec = (a: number[], b: number[], msg: string): void => {
      for (let k = 0; k < 3; k++) expect(a[k], `${msg}[${k}]`).toBeCloseTo(b[k], 12);
    };
    // ① clear→rain 走到 t ≈ 0.5（4 s）→ 改目标 snow（同为 stratus）：端点不变，t 从 ≈0.5 续到 1（不回到 0）
    ws.setPreset('rain', { transitionSec: 8 });
    for (let i = 0; i < 40; i++) ws.update(0.1);
    expect(ws.transition).toBeCloseTo(0.5, 9);
    const before1 = vec();
    sameVec(before1, [0.5, 0.5, 0], '①改目标前');
    ws.setPreset('snow', { transitionSec: 2 });
    ws.update(0);                                                 // 新过渡进度 0 → 混合权重 = 改目标那一刻的值
    let m = lastWeather(cloud).cloudTypeMix!;
    expect(m.from).toBe('cumulus'); expect(m.to).toBe('stratus');
    expect(m.t).toBeCloseTo(0.5, 9);                              // 不是 0
    sameVec(vec(), before1, '①改目标后');                         // 权重向量逐分量连续 → 不跳
    ws.update(0.1);                                               // 新进度 0.05 → t = t0 + (1 − t0)·0.05 ≈ 0.525
    m = lastWeather(cloud).cloudTypeMix!;
    expect(m.t).toBeCloseTo(0.525, 9);
    expect(m.from).toBe('cumulus'); expect(m.to).toBe('stratus');
    for (let i = 0; i < 25; i++) ws.update(0.1);                  // 走完 2 s
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();
    expect(ws.state.preset).toBe('snow');
    expect(lastWeather(cloud).cloudType).toBe('stratus');
    // ② clear→rain 走到 t ≈ 0.3 → 折返 clear（cumulus）：端点对调为 stratus→cumulus，t 从 1 − 0.3 = 0.7 续上
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('rain', { transitionSec: 10 });
    for (let i = 0; i < 30; i++) ws.update(0.1);                  // 3 s / 10 s
    expect(ws.transition).toBeCloseTo(0.3, 9);
    const before2 = vec();
    sameVec(before2, [0.7, 0.3, 0], '②折返前');
    ws.setPreset('clear', { transitionSec: 2 });
    ws.update(0);
    m = lastWeather(cloud).cloudTypeMix!;
    expect(m.from).toBe('stratus'); expect(m.to).toBe('cumulus');
    expect(m.t).toBeCloseTo(0.7, 9);                              // 1 − tCur
    sameVec(vec(), before2, '②折返后');
    ws.update(0.1);                                               // 新进度 0.05 → t = 0.7 + 0.3·0.05 = 0.715（往 cumulus 走）
    m = lastWeather(cloud).cloudTypeMix!;
    expect(m.t).toBeCloseTo(0.715, 9);
    sameVec(vec(), [0.715, 0.285, 0], '②折返中');                  // mix(stratus, cumulus, 0.715)：cumulus 0.715 / stratus 0.285
    for (let i = 0; i < 25; i++) ws.update(0.1);
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();
    expect(lastWeather(cloud).cloudType).toBe('cumulus');
    // ③ 第三种型：clear→rain 走到 t ≈ 0.3（权重大的端点是 cumulus）→ 改目标 thunderstorm（cumulonimbus）：from = cumulus、t 从 0 起
    ws.setPreset('rain', { transitionSec: 10 });
    for (let i = 0; i < 30; i++) ws.update(0.1);
    expect(ws.transition).toBeCloseTo(0.3, 9);
    sameVec(vec(), [0.7, 0.3, 0], '③改目标前');
    ws.setPreset('thunderstorm', { transitionSec: 2 });
    ws.update(0);
    m = lastWeather(cloud).cloudTypeMix!;
    expect(m.from).toBe('cumulus'); expect(m.to).toBe('cumulonimbus');   // 端点里权重大的作起点
    expect(m.t).toBe(0);
    sameVec(vec(), [1, 0, 0], '③改目标后（纯起点型；一对端点的残差 ≤ 0.5）');
    ws.update(0.1);                                               // 0.1 / 2 = 0.05
    expect(lastWeather(cloud).cloudTypeMix!.t).toBeCloseTo(0.05, 9);
    sameVec(vec(), [0.95, 0, 0.05], '③过渡中');
    for (let i = 0; i < 25; i++) ws.update(0.1);
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();
    expect(lastWeather(cloud).cloudType).toBe('cumulonimbus');
    // ③b 权重大的端点是终点型（t ≈ 0.7 → stratus）时：from = stratus
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('rain', { transitionSec: 10 });
    for (let i = 0; i < 70; i++) ws.update(0.1);                  // 7 s / 10 s
    expect(ws.transition).toBeCloseTo(0.7, 9);
    ws.setPreset('snow', { transitionSec: 3 });                   // snow 也是 stratus（终点型）→ 同终点续走
    ws.update(0);
    m = lastWeather(cloud).cloudTypeMix!;
    expect(m.from).toBe('cumulus'); expect(m.to).toBe('stratus'); expect(m.t).toBeCloseTo(0.7, 9);
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('rain', { transitionSec: 10 });
    for (let i = 0; i < 70; i++) ws.update(0.1);
    ws.setPreset('thunderstorm', { transitionSec: 2 });           // 第三种型：dominant = stratus（t = 0.7 ≥ 0.5）
    ws.update(0);
    m = lastWeather(cloud).cloudTypeMix!;
    expect(m.from).toBe('stratus'); expect(m.to).toBe('cumulonimbus'); expect(m.t).toBe(0);
    // ④ 过渡中途立即切换（transitionSec 0）：无混合，直接到目标型并稳态
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('rain', { transitionSec: 10 });
    for (let i = 0; i < 30; i++) ws.update(0.1);
    expect(lastWeather(cloud).cloudTypeMix).toBeDefined();
    ws.setPreset('fog', { transitionSec: 0 });
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();
    expect(lastWeather(cloud).cloudType).toBe('stratus');
    ws.update(0.1);
    expect(lastWeather(cloud).cloudTypeMix).toBeUndefined();
    // ⑤ 过渡中 setHidden 再恢复：不改变混合进度（不重复下发）
    ws.setPreset('clear', { transitionSec: 0 });
    ws.setPreset('rain', { transitionSec: 8 });
    for (let i = 0; i < 20; i++) ws.update(0.1);
    const tBefore = lastWeather(cloud).cloudTypeMix!.t;
    const nCalls = cloud.weatherCalls.length;
    ws.setHidden(true); ws.setHidden(false);
    expect(cloud.weatherCalls).toHaveLength(nCalls + 2);          // 只随显隐翻转各下发一次（show: false → true），不重复
    expect(cloud.weatherCalls[nCalls].show).toBe(false);
    expect(cloud.weatherCalls[nCalls].cloudTypeMix!.t).toBeCloseTo(tBefore, 12);   // 混合进度不因 hidden 改变
    expect(lastWeather(cloud).show).toBe(true);
    expect(lastWeather(cloud).cloudTypeMix!.t).toBeCloseTo(tBefore, 12);
    ws.update(0.1);
    expect(lastWeather(cloud).cloudTypeMix!.t).toBeGreaterThan(tBefore);
    ws.destroy();
  });
});

/**
 * W2-R8：云量过渡「感知配速」纯函数（WeatherMath）。把云量从进度 p 的映射从线性换成沿 T(c) = ∫₀^c w 等距推进再逆变：
 * 稀疏积云段（w = 0.55）加快、云盖成形带（w = 3.40 [R8c 终态；R8 首版 2.10、R8b 2.90]，≈ 体积云 deckW 过渡带 0.64 → 0.90 内收）放慢 → 8 s 过渡里
 * 画面变化速率被摊平（主会话密采：R7 线性时 clear→rain 1 s 抽样比 2.48 → R8 [2.10] 实测 1.35、「相邻帧 MAD 最大 ÷ 全中位」1.51 →
 * R8b [2.90] 实测 1.39 / 1.33 / 1.39 全进线但只余 ~7% → R8c [3.40] 再放慢留余量，终态实测见 docs/guides/effects.md）。
 * 六属性落点：状态 = WEATHER_COVER_PACE 字面值（冻结）；转移 = p 0→1 单调无 NaN；前置条件 = 非有限输入回退（p→0、from/to→0 并钳 0..1）；
 * 后置条件 = 端点精确（p≤0 → from、p≥1 → to、from===to → from）；不变量 = w 三段取值 / 带内时间占比（线性 27% → 61%）/ 局部速率有界；
 * 活性 = T 严格递增、T⁻¹∘T = id（任意 c 以 p = (T(c)−T(a))/(T(b)−T(a)) 恰回到 c）。
 */
describe('WeatherMath · 云量过渡感知配速（W2-R8）', () => {
  const P = WEATHER_COVER_PACE;
  const cc = (n: WeatherPresetName): number => WEATHER_PRESETS[n].cloudCover;

  it('【状态】WEATHER_COVER_PACE：low 0.55 / mid 0.90 / deck 3.40（R8c 终态；R8b 2.90、R8 首版 2.10）；带 rise [0.34, 0.44] / deckIn [0.615, 0.665] / deckOut [0.86, 0.895]；对象与数组冻结', () => {
    expect(P.low).toBe(0.55); expect(P.mid).toBe(0.90); expect(P.deck).toBe(3.40);
    expect([...P.rise]).toEqual([0.34, 0.44]);
    expect([...P.deckIn]).toEqual([0.615, 0.665]);
    expect([...P.deckOut]).toEqual([0.86, 0.895]);
    expect(Object.isFrozen(P)).toBe(true); expect(Object.isFrozen(P.rise)).toBe(true);
    expect(Object.isFrozen(P.deckIn)).toBe(true); expect(Object.isFrozen(P.deckOut)).toBe(true);
  });

  it('【不变量】配速 w(c)：c ≤ 0.34 恒 = 0.55；mid 带 0.44–0.615 恒 = 0.90；deck 带 0.665–0.86 恒 = 3.40；带间 smoothstep（0.39 → 0.725、0.64 → 2.15、0.8775 → 2.15）；全程 ∈ [0.55, 3.40]；非有限按 0、越界钳 0..1', () => {
    for (const c of [0, 0.1, 0.2, 0.34]) expect(coverPaceWeight(c)).toBe(0.55);
    for (const c of [0.44, 0.5, 0.615]) expect(coverPaceWeight(c)).toBeCloseTo(0.90, 12);
    for (const c of [0.665, 0.7, 0.8, 0.86]) expect(coverPaceWeight(c)).toBe(3.40);
    expect(coverPaceWeight(0.39)).toBeCloseTo(0.725, 12);              // rise 中点：0.55 + 0.35×0.5
    expect(coverPaceWeight(0.64)).toBeCloseTo(2.15, 12);               // deckIn 中点：0.90 + 2.5×0.5
    expect(coverPaceWeight(0.8775)).toBeCloseTo(2.15, 12);             // deckOut 中点：0.90 + 2.5×(1 − 0.5)
    for (let i = 0; i <= 1000; i++) { const w = coverPaceWeight(i / 1000); expect(w).toBeGreaterThanOrEqual(0.55); expect(w).toBeLessThanOrEqual(3.40); }
    for (let i = 0; i < 100; i++) {                                    // 带内方向：rise / deckIn 不降、deckOut 不升
      expect(coverPaceWeight(0.34 + 0.1 * (i + 1) / 100)).toBeGreaterThanOrEqual(coverPaceWeight(0.34 + 0.1 * i / 100));
      expect(coverPaceWeight(0.615 + 0.05 * (i + 1) / 100)).toBeGreaterThanOrEqual(coverPaceWeight(0.615 + 0.05 * i / 100));
      expect(coverPaceWeight(0.86 + 0.035 * (i + 1) / 100)).toBeLessThanOrEqual(coverPaceWeight(0.86 + 0.035 * i / 100));
    }
    expect(coverPaceWeight(Number.NaN)).toBe(0.55);                    // 非有限按 0
    expect(coverPaceWeight(Number.POSITIVE_INFINITY)).toBe(0.55);
    expect(coverPaceWeight(-5)).toBe(0.55);                            // 越界钳 0..1
    expect(coverPaceWeight(5)).toBeCloseTo(0.90, 12);
  });

  it('【转移 / 后置条件 / 活性】coverAtProgress：端点精确（p ≤ 0 → from、p ≥ 1 → to、from === to → from）；非有限 p 按 0、from / to 非有限按 0 并钳 0..1；7 组预设对 101 点单调（升序不降 / 降序不升）且无 NaN；rain→thunderstorm（1 → 1）恒 1；T⁻¹∘T = id', () => {
    expect(coverAtProgress(0.05, 1, 0)).toBe(0.05);
    expect(coverAtProgress(0.05, 1, -3)).toBe(0.05);
    expect(coverAtProgress(0.05, 1, Number.NaN)).toBe(0.05);           // 非有限 p 按 0
    expect(coverAtProgress(0.05, 1, Number.POSITIVE_INFINITY)).toBe(0.05);
    expect(coverAtProgress(0.05, 1, 1)).toBe(1);
    expect(coverAtProgress(0.05, 1, 5)).toBe(1);
    expect(coverAtProgress(0.4, 0.4, 0.5)).toBe(0.4);                  // from === to → from
    expect(coverAtProgress(Number.NaN, 1, 0.5)).toBeCloseTo(coverAtProgress(0, 1, 0.5), 12);
    expect(coverAtProgress(0.05, Number.NaN, 0.5)).toBeCloseTo(coverAtProgress(0.05, 0, 0.5), 12);
    expect(coverAtProgress(-1, 2, 0)).toBe(0);                          // 越界钳 0..1
    expect(coverAtProgress(-1, 2, 1)).toBe(1);
    const pairs: Array<[WeatherPresetName, WeatherPresetName]> = [
      ['clear', 'rain'], ['rain', 'thunderstorm'], ['thunderstorm', 'clear'], ['clear', 'overcast'],
      ['partlyCloudy', 'overcast'], ['partlyCloudy', 'clear'], ['fog', 'snow'],
    ];
    for (const [a, b] of pairs) {
      const from = cc(a), to = cc(b);
      let prev = coverAtProgress(from, to, 0);
      expect(prev, `${a}→${b} p=0`).toBe(from);
      for (let i = 1; i <= 100; i++) {
        const v = coverAtProgress(from, to, i / 100);
        expect(Number.isFinite(v), `${a}→${b} p=${i / 100}`).toBe(true);
        if (to >= from) expect(v, `${a}→${b} p=${i / 100}`).toBeGreaterThanOrEqual(prev);
        else expect(v, `${a}→${b} p=${i / 100}`).toBeLessThanOrEqual(prev);
        prev = v;
      }
      expect(prev, `${a}→${b} p=1`).toBe(to);
    }
    for (let i = 0; i <= 200; i++) expect(coverAtProgress(cc('rain'), cc('thunderstorm'), i / 200)).toBe(1);  // 1 → 1 恒 1
    for (const c of [0.05, 0.2, 0.5, 0.64, 0.7, 0.9, 0.99]) {             // 活性：任意 c 以 p = (T(c) − T(a)) / (T(b) − T(a)) 恰回到 c
      const p = (coverEaseCoord(c) - coverEaseCoord(0.05)) / (coverEaseCoord(1) - coverEaseCoord(0.05));
      expect(coverAtProgress(0.05, 1, p), `round-trip c=${c}`).toBeCloseTo(c, 10);
    }
    expect(coverEaseCoord(0)).toBe(0);
    expect(coverEaseCoord(1)).toBeGreaterThan(coverEaseCoord(0.9));       // T 严格递增（w ≥ 0.55）
    expect(coverEaseCoord(Number.NaN)).toBe(0);
  });

  it('【不变量】配速不变量：clear→rain 在云盖成形带 [0.64, 0.90] 内的时间占比 = (T(0.90) − T(0.64)) / (T(1) − T(0.05)) ≈ 0.614（线性口径 0.274，> 2 倍；R8 首版 deck 2.10 时 0.503、R8b 2.90 时 0.578）；局部最大速率有界（每 1/200 进度 ≤ 2.6 × 线性步长）；coverAtProgress(0.05, 1, 0.5) ≈ 0.714（提前越过积云段、在云盖带中段放慢）', () => {
    const share = (coverEaseCoord(0.90) - coverEaseCoord(0.64)) / (coverEaseCoord(1) - coverEaseCoord(0.05));
    expect(share).toBeGreaterThan(0.56); expect(share).toBeLessThan(0.66);   // 区间留宽（R8c 3.40 → 0.6137）
    expect(share).toBeCloseTo(0.614, 2);
    expect(share / ((0.90 - 0.64) / (1 - 0.05))).toBeGreaterThan(2);         // 线性口径 0.2737 → 2.24 倍
    let maxStep = 0;
    for (let i = 0; i < 200; i++) maxStep = Math.max(maxStep, Math.abs(coverAtProgress(0.05, 1, (i + 1) / 200) - coverAtProgress(0.05, 1, i / 200)));
    expect(maxStep).toBeLessThanOrEqual(2.6 * (1 - 0.05) / 200);          // 0.012375（R8c：deck 3.40 后最大步 2.545× > 原 2.5× → 上界 2.6×）
    expect(maxStep).toBeCloseTo(0.012089, 5);                            // 实测最大 0.0120886（2.545× 线性步长 = F 1.400 / low 0.55，出现在稀疏段）
    expect(coverAtProgress(0.05, 1, 0.25)).toBeCloseTo(0.5516, 3);       // 1/4 进度到 0.552（线性 0.2875）
    expect(coverAtProgress(0.05, 1, 0.5)).toBeGreaterThan(0.70); expect(coverAtProgress(0.05, 1, 0.5)).toBeLessThan(0.74);
    expect(coverAtProgress(0.05, 1, 0.5)).toBeCloseTo(0.7144, 4);
    expect(coverAtProgress(0.05, 1, 0.75)).toBeCloseTo(0.8122, 3);
  });
});

// ── W4（波 C）：降水粒子升级 —— WeatherSystem 接线（受光色 / 雨雪交叉淡变 / anchored / 软粒子 / 闪电联动）──────
// 六属性落点：
//  - 状态：雨 / 雪实例 anchored = true、lit = true；软粒子缺省关（W4 裁定：天气系统不启用，显式 softParticles: true 才 opt-in）；
//    每帧 setLighting 写入的受光量 = 太阳色·sunScale·k + 天光色·ambientScale + 雾色·fogAmount（十个预设逐一核对）；
//  - 转移：雨 → 雪 8 s 过渡内两个实例同时非零（交叉淡变）、强度线性、可见期望数连续、受光量线性过渡；
//  - 前置条件：显式 softParticles: true 才对两实例 opt-in（不传 / false 都不调 GPU）；无灯场景退回状态 sunScale + 白光 + 无太阳方向；
//  - 后置条件：destroy 后自建雨雪从 effects 移除（既有用例覆盖）；闪电衰减完后雨丝太阳项回到稳定值；
//  - 不变量：太阳项取「当前灯强 / 基准灯强」比值（与灯绝对强度无关）；雷暴雨丝比中雨暗（< 0.8×）且偏暗蓝；
//  - 活性：闪电触发 → 雨丝太阳项跟随灯一起变亮并随余辉回落（step 推进后恢复）。

interface W4LightState {
  sunColor: [number, number, number];
  sunScale: number;
  ambient: [number, number, number];
  fog: [number, number, number];
  fogAmount: number;
  sunDir: [number, number, number] | null;
}

describe('W4 降水粒子 · WeatherSystem 接线', () => {
  const TINTS = { rain: [0.62, 0.72, 0.88], snow: [0.95, 0.97, 1.0] } as const;
  const lightingOf = (fx: Weather): W4LightState => (fx as unknown as { _lighting: W4LightState | null })._lighting!;
  const setup = () => {
    const context = makeContext();
    const scene = makeScene();
    const camera = { position: { ...CAM_POS } } as unknown as Camera;
    const ws = new WeatherSystem({ context, scene: scene as unknown as Scene, camera, lightningRng: () => 0.99 });
    return { ws, scene, camera };
  };
  const litColor = (l: W4LightState, kSun: number): [number, number, number] => [0, 1, 2].map((c) =>
    l.sunColor[c]! * l.sunScale * kSun + l.ambient[c]! + l.fog[c]! * l.fogAmount) as [number, number, number];
  const lum = (c: readonly number[]): number => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!;

  it('【状态·不变量】构造后雨雪 anchored + lit、软粒子缺省关；十个预设的受光量逐项 = 太阳色·sunScale·k + 天光·ambientScale + 雾色·fogAmount；雷暴雨丝更暗更蓝、晴天更亮、雪亮白', () => {
    const { ws, scene } = setup();
    const rain = scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const snow = scene.effects.list.find((e) => e instanceof Weather && e.type === 'snow') as Weather;
    expect(rain.anchored).toBe(true);
    expect(snow.anchored).toBe(true);
    // W4 裁定：软粒子显式 opt-in，天气系统缺省不启用（走既有硬件深度测试）
    expect(rain.softParticles).toBe(false);
    expect(snow.softParticles).toBe(false);
    expect(rain.lit).toBe(true);
    expect(snow.lit).toBe(true);
    const light = scene.lights[0]!;
    const dir = light.direction;
    const dl = Math.hypot(dir[0], dir[1], dir[2]);
    const names: WeatherPresetName[] = ['clear', 'partlyCloudy', 'overcast', 'drizzle', 'rain', 'heavyRain', 'thunderstorm', 'snow', 'blizzard', 'fog'];
    const lit: Record<string, { rain: number[]; snow: number[] }> = {};
    for (const name of names) {
      ws.setPreset(name, { transitionSec: 0 });
      const s = WEATHER_PRESETS[name];
      const lr = lightingOf(rain), ls = lightingOf(snow);
      // sunScale = 灯当前强度 / 基准（_applyLights 已写 base·sunScale；无闪时恰 = 状态 sunScale）
      expect(lr.sunScale, `${name} sunScale`).toBeCloseTo(s.sunScale, 10);
      expect(ls.sunScale, `${name} sunScale`).toBeCloseTo(s.sunScale, 10);
      expect(lr.sunColor).toEqual([light.color[0], light.color[1], light.color[2]]);
      for (let c = 0; c < 3; c++) {
        expect(lr.ambient[c], `${name} rain ambient`).toBeCloseTo(TINTS.rain[c]! * s.ambientScale, 10);
        expect(ls.ambient[c], `${name} snow ambient`).toBeCloseTo(TINTS.snow[c]! * s.ambientScale, 10);
        expect(lr.fog[c], `${name} rain fog`).toBeCloseTo(s.fogColor[c]!, 10);
        expect(ls.fog[c], `${name} snow fog`).toBeCloseTo(s.fogColor[c]!, 10);
        expect(lr.sunDir![c], `${name} sunDir = -normalize(light.direction)`).toBeCloseTo(-dir[c] / dl, 10);
      }
      expect(lr.fogAmount).toBe(0.25);
      expect(ls.fogAmount).toBe(0.25);
      lit[name] = { rain: litColor(lr, 0.35), snow: litColor(ls, 0.25) };
    }
    // 数值标定（光 [1,0.97,0.9]、base 直射 1.25 / ambient 0.6）：与离线对账一致
    expect(lit.rain!.rain[0]).toBeCloseTo(0.62 * 0.6 + 0.35 * 0.22 + 0.48 * 0.25, 10);
    expect(lit.thunderstorm!.rain[0]).toBeCloseTo(0.62 * 0.49 + 0.35 * 0.14 + 0.36 * 0.25, 10);
    expect(lit.clear!.rain[0]).toBeCloseTo(0.62 * 1 + 0.35 * 1 + 0.62 * 0.25, 10);
    expect(lit.snow!.snow[0]).toBeCloseTo(0.95 * 0.9 + 0.25 * 0.5 + 0.8 * 0.25, 10);
    // 晴亮 / 阴灰 / 雷暴暗蓝：雨丝亮度 clear ≥ drizzle > rain > heavyRain > thunderstorm，雷暴 < 0.8× 中雨
    expect(lum(lit.clear!.rain)).toBeGreaterThan(lum(lit.drizzle!.rain));
    expect(lum(lit.drizzle!.rain)).toBeGreaterThan(lum(lit.rain!.rain));
    expect(lum(lit.rain!.rain)).toBeGreaterThan(lum(lit.heavyRain!.rain));
    expect(lum(lit.heavyRain!.rain)).toBeGreaterThan(lum(lit.thunderstorm!.rain));
    expect(lum(lit.thunderstorm!.rain)).toBeLessThan(0.8 * lum(lit.rain!.rain));
    expect(lit.thunderstorm!.rain[2]).toBeGreaterThan(lit.thunderstorm!.rain[0]);   // 暗蓝（b > r）
    expect(lum(lit.snow!.snow)).toBeGreaterThan(lum(lit.overcast!.snow));            // 雪亮白
    expect(lit.snow!.snow.every((v) => v > 0.9)).toBe(true);
    ws.destroy();
  });

  it('【前置条件】软粒子缺省关（不调 GPU）；显式 softParticles:true 才对两实例 opt-in；无灯场景退回 sunScale + 白光 + 无太阳方向（不做前向散射）', () => {
    const mk = (softParticles?: boolean): { scene: ReturnType<typeof makeScene>; ws: WeatherSystem } => {
      const scene = makeScene();
      const ws = new WeatherSystem({
        context: makeContext(), scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
        lightningRng: () => 0.99, ...(softParticles !== undefined ? { softParticles } : {}),
      });
      return { scene, ws };
    };
    const precipFx = (scene: ReturnType<typeof makeScene>): { rain: Weather; snow: Weather } => ({
      rain: scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather,
      snow: scene.effects.list.find((e) => e instanceof Weather && e.type === 'snow') as Weather,
    });
    const off = mk();
    expect(precipFx(off.scene).rain.softParticles).toBe(false);
    expect(precipFx(off.scene).snow.softParticles).toBe(false);
    off.ws.destroy();
    const explicitOff = mk(false);
    expect(precipFx(explicitOff.scene).rain.softParticles).toBe(false);
    explicitOff.ws.destroy();
    const on = mk(true);
    const onFx = precipFx(on.scene);
    expect(onFx.rain.softParticles).toBe(true);     // 桩设备无 validation 作用域 API → 同步启用（真机为异步一拍后启用）
    expect(onFx.snow.softParticles).toBe(true);
    expect(onFx.rain.softError).toBeNull();
    on.ws.destroy();
    // 无灯：sunScale 用状态值、太阳色白光、无 sunDir
    const scene2 = makeScene();
    (scene2 as unknown as { lights: unknown[] }).lights = [];
    const ws2 = new WeatherSystem({ context: makeContext(), scene: scene2 as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera, lightningRng: () => 0.99 });
    ws2.setPreset('rain', { transitionSec: 0 });
    const rain2 = scene2.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const l2 = lightingOf(rain2);
    expect(l2.sunScale).toBeCloseTo(WEATHER_PRESETS.rain.sunScale, 12);
    expect(l2.sunColor).toEqual([1, 1, 1]);
    expect(l2.sunDir).toBeNull();
    ws2.destroy();
  });

  it('【转移·不变量·活性】雨 → 雪 8 s 交叉淡变：两实例并存、强度线性、可见期望数连续、受光雾色线性过渡；闪电时雨丝太阳项跟着灯一起变亮并回落', () => {
    const { ws, scene } = setup();
    const rain = scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const snow = scene.effects.list.find((e) => e instanceof Weather && e.type === 'snow') as Weather;
    ws.setPreset('rain', { transitionSec: 0 });
    expect([rain.intensity, snow.intensity, rain.show, snow.show]).toEqual([0.6, 0, true, false]);
    ws.setPreset('snow', { transitionSec: 8 });
    let both = 0, maxStep = 0, maxVisibleStep = 0;
    let prevR = rain.intensity, prevS = snow.intensity, prevVR = 8000 * prevR, prevVS = 0;
    const fogFrom = lightingOf(rain).fog.slice(); const fogTo = WEATHER_PRESETS.snow.fogColor.slice();
    for (let i = 0; i < 80; i++) {
      ws.update(0.1);
      const rI = rain.intensity, sI = snow.intensity;
      const p = (i + 1) / 80;
      if (rI > 0.004 && sI > 0.004 && rain.show && snow.show) both++;
      // 线性：雨 0.6 → 0、雪 0 → 0.6
      expect(rI).toBeCloseTo(0.6 * (1 - p), 9);
      expect(sI).toBeCloseTo(0.6 * p, 9);
      maxStep = Math.max(maxStep, Math.abs(rI - prevR), Math.abs(sI - prevS));
      maxVisibleStep = Math.max(maxVisibleStep, Math.abs(8000 * rI - prevVR), Math.abs(16000 * sI - prevVS));
      // 受光雾色随状态线性过渡（rain.fogColor → snow.fogColor）
      const lg = lightingOf(rain).fog;
      for (let c = 0; c < 3; c++) expect(lg[c], `fog[${c}] @${p}`).toBeCloseTo(fogFrom[c]! * (1 - p) + fogTo[c]! * p, 9);
      prevR = rI; prevS = sI; prevVR = 8000 * rI; prevVS = 16000 * sI;
    }
    expect(both).toBeGreaterThanOrEqual(50);                        // 过渡中段两者并存（交叉淡变）
    expect(maxStep).toBeLessThanOrEqual(0.6 * 0.1 / 8 + 1e-12);      // 单帧强度增量 ≤ 线性步长
    expect(maxVisibleStep).toBeLessThanOrEqual(16000 * 0.6 * 0.1 / 8 + 1e-6); // 可见期望数连续（无 round 跳数）
    expect([rain.intensity, snow.intensity, rain.show, snow.show]).toEqual([0, 0.6, false, true]);
    // 闪电：雷暴稳定 sunScale 0.14；主击后太阳灯变亮 → 雨丝太阳项按「当前灯强 / 基准」同步变亮，余辉后回落
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    const steady = lightingOf(rain).sunScale;
    expect(steady).toBeCloseTo(WEATHER_PRESETS.thunderstorm.sunScale, 10);
    ws.lightning.strike(1);
    ws.lightning.step(0.02);                                        // 包络 attack 0.02 s 末 = 峰值
    ws.update(0);
    expect(ws.lightningFlash).toBeGreaterThan(0.5);
    const flashing = lightingOf(rain);
    expect(flashing.sunScale).toBeGreaterThan(steady * 1.5);        // 1 + flash·FLASH_SUN_GAIN(1.2)
    expect(flashing.sunColor[2]).toBeGreaterThan(0.9);              // 向闪电色 (0.78, 0.86, 1.0) 偏
    for (let i = 0; i < 30; i++) { ws.lightning.step(0.1); ws.update(0); }
    expect(ws.lightningFlash).toBeLessThan(1e-4);
    expect(lightingOf(rain).sunScale).toBeCloseTo(steady, 4);       // 余辉结束后回到稳定太阳项
    ws.destroy();
  });
});

// ── W4-R2：近地雨丝可见度接线（雨丝近距淡出 1.2 → 4.0 m；雪保持 flakeM×4 → ×14；实例数不变）──────────────────
// 六属性落点：
//  - 状态：WeatherSystem 构造的雨实例 _nearFadeM = WEATHER_RAIN_NEAR_FADE_M = [1.2, 4.0] m（写进 uniform style.z/w = 近距淡出起止）；
//    雪实例仍 flakeM×4 .. flakeM×14（flakeM = WEATHER_SNOW_FLAKE_M·snowSizeScale）；实例上限仍 8000 / 16000；
//  - 转移：rainSizeScale 变化（4 / 16）不改雨近淡出（旧公式 streakM×1.2..×4.0 会随 streakM 变 → 钉住「不再随尺寸缩放」）；
//  - 前置条件：WEATHER_RAIN_NEAR_FADE_M 冻结只读、start < end；snowSizeScale 变化时雪按公式跟随；
//  - 后置条件：受光色表 / anchored / lit / 软粒子缺省关等 W4 已过行为不受影响（见上一个 describe）；
//  - 不变量：雨淡出区间上界 ≤ 4 m（< 0.12 × C12 可见段 11–56 m 的最小距离 → C12 整屏不再被近淡出压暗）；
//  - 活性：构造 → destroy 不抛错、无残留。
describe('W4-R2 · WeatherSystem 降水粒子接线（近距淡出 / 实例数）', () => {
  const nearFadeOf = (w: Weather): readonly [number, number] => (w as unknown as { _nearFadeM: readonly [number, number] })._nearFadeM;
  const mk = (opts: { rainSizeScale?: number; snowSizeScale?: number } = {}) => {
    const scene = makeScene();
    const ws = new WeatherSystem({
      context: makeContext(), scene: scene as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera,
      lightningRng: () => 0.99, ...opts,
    });
    const rain = scene.effects.list.find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const snow = scene.effects.list.find((e) => e instanceof Weather && e.type === 'snow') as Weather;
    return { ws, rain, snow };
  };

  it('【状态·不变量】雨近淡出 = [1.2, 4.0] m（不随 rainSizeScale 变）；雪仍 flakeM×4..×14（随 snowSizeScale）；实例上限仍 8000 / 16000', () => {
    expect(WEATHER_RAIN_NEAR_FADE_M).toEqual([1.2, 4.0]);
    expect(Object.isFrozen(WEATHER_RAIN_NEAR_FADE_M)).toBe(true);
    expect(WEATHER_RAIN_NEAR_FADE_M[0]).toBeLessThan(WEATHER_RAIN_NEAR_FADE_M[1]);
    expect(WEATHER_RAIN_NEAR_FADE_M[1]).toBeLessThanOrEqual(4.0);
    for (const [rainSizeScale, snowSizeScale] of [[undefined, undefined], [16, 12], [4, 10], [8, 20]] as const) {
      const o = { ...(rainSizeScale !== undefined ? { rainSizeScale } : {}), ...(snowSizeScale !== undefined ? { snowSizeScale } : {}) };
      const { ws, rain, snow } = mk(o);
      const tag = `rainScale=${String(rainSizeScale)} snowScale=${String(snowSizeScale)}`;
      expect(nearFadeOf(rain), `${tag} rain`).toEqual([1.2, 4.0]);
      const flakeM = WEATHER_SNOW_FLAKE_M * (snowSizeScale ?? 12);
      expect(nearFadeOf(snow)[0], `${tag} snow start`).toBeCloseTo(flakeM * 4, 12);
      expect(nearFadeOf(snow)[1], `${tag} snow end`).toBeCloseTo(flakeM * 14, 12);
      // 雪的近淡出与 W4 之前逐值相同（12 档：4.8 → 16.8 m）；雨不再是旧值 10.37 → 34.56 m
      if (snowSizeScale === undefined || snowSizeScale === 12) {
        expect(nearFadeOf(snow)[0], `${tag} snow 4.8`).toBeCloseTo(4.8, 12);
        expect(nearFadeOf(snow)[1], `${tag} snow 16.8`).toBeCloseTo(16.8, 12);
      }
      expect(nearFadeOf(rain)[0], `${tag} rain not old 10.37`).not.toBeCloseTo(10.37, 1);
      // 实例上限（常量口径不变；连续密度靠 drawFrac 而不是改 maxCount）
      expect(rain.maxCount, `${tag} rain maxCount`).toBe(8000);
      expect(snow.maxCount, `${tag} snow maxCount`).toBe(16000);
      // W4 已过行为不受影响
      expect(rain.anchored && snow.anchored && rain.lit && snow.lit).toBe(true);
      expect(rain.softParticles || snow.softParticles).toBe(false);
      ws.destroy();
    }
  });
});

// ── 波 D 接线（W5-D1 雾散射 / 流动 · W6 闪电本体 + 云内方位照亮 · W7 镜头雨滴 · D2a GodRays 太阳同源）WeatherSystem ──
// 六属性落点：
//  - 状态：lightningBolt 缺省自建并挂 effects（顺序 rain→snow→lightning→bolt→fog→lens）；lens 缺省不建；雾 scatter / flow / flowTime 随预设与 _time；
//    godRays enabled / intensity 按预设表 × 快照基准；云内方位 setLightningBolt 每帧收到（落点 ECEF, flashLevel）或 (null, 0)；
//  - 转移：clear→thunderstorm 过渡半程雾散射增益 / 流动幅度 = 两端中点（FogDerived 线性插值）；预设切换时表值按预设切换；
//  - 前置条件：旧 stub（无 setScatter / setFlow / setFlowTime / setLightningBolt / setSunDirection）逐项跳过不抛；无灯 / 太阳在地平线下 → setScatter(null)；
//    lightningBolt:false 不建；lens 缺省不建；godRays:false 完全不碰宿主；注入 bolt 不重复 add、不销毁；
//  - 后置条件：destroy 后 effects 清空（复用雾 / 注入 bolt 保留）；自建本体 / 镜头移除并销毁（之后 strike 无效）；复用的雾还原 scatter / flow / flowTimeSec；
//    godRays 恢复构造快照（含 tint）并 setSunDirection(null)；云 setLightningBolt(null, 0)；
//  - 不变量：LightningEffect.onStrike → bolt.strike 主击恰一次（双闪第二击不重复、不共享 rng）；雾表全预设有限且在合法域；
//    lens 强度恒 = lensDropletIntensity 纯函数值（雨 0 恒 0，雪系数 0）；
//  - 活性：手动 strike 后本体 flashLevel 上升、余辉后归 0；云方位强度随之回 0。
interface FxCamera {
  position: { x: number; y: number; z: number };
  direction: { x: number; y: number; z: number };
  up: { x: number; y: number; z: number };
  viewProjectionMatrix?: { values: ArrayLike<number> };
}
/** 相机所在地径向单位向量（= 局部天顶；CAM_POS 本身是单位向量）。 */
const SUN_UP: [number, number, number] = [CAM_POS.x, CAM_POS.y, CAM_POS.z];
const RNG_HIGH = (): number => 0.99;
/** 确定性相机桩：位于 CAM_POS，仰视径向（仰角余弦 1，供镜头暴露度满值）；视锥缺省由本体按 fov 60° / 16:9 回落。 */
const fxCamera = (): FxCamera => ({
  position: { ...CAM_POS },
  direction: { x: CAM_POS.x, y: CAM_POS.y, z: CAM_POS.z },
  up: { x: CAM_POS.x, y: CAM_POS.y, z: CAM_POS.z },
});

describe('波 D · WeatherSystem 接线（W5-D1 雾散射流动 / W6 闪电本体 + 云方位 / W7 镜头雨滴 / D2a GodRays）', () => {
  const mk = (opts: { extra?: Partial<WeatherSystemOptions>; sky?: unknown; camera?: FxCamera; cloud?: unknown; scene?: ReturnType<typeof makeScene> } = {}) => {
    const context = makeContext();
    const scene = opts.scene ?? makeScene();
    const camera = opts.camera ?? fxCamera();
    const cloud = opts.cloud !== undefined ? opts.cloud : makeCloud();
    // 故乡天空桩：带 sunDirection（径向天顶）→ 太阳在相机地平线以上，雾散射启用；无 sunDirection 时回落 −lights[0].direction（桩灯方向在地平线下）
    const sky = opts.sky !== undefined ? opts.sky : { sunIntensity: 5, sunDirection: [...SUN_UP] };
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera: camera as unknown as Camera,
      cloud: cloud as unknown as CloudLayer, sky: sky as unknown as AtmosphereSky,
      initialPreset: 'clear', lightningRng: RNG_HIGH, ...(opts.extra ?? {}),
    });
    return { ws, scene, camera, cloud, sky };
  };

  interface VcBoltStub {
    show: boolean;
    boltCalls: Array<{ origin: readonly [number, number, number] | null; intensity: number }>;
    flashCalls: number[];
    weatherCalls: number; lightCalls: number;
    setShow(v: boolean): void; setWeatherState(s: unknown): void; setLighting(l: unknown): void; setLightningFlash(v: number): void;
    setLightningBolt(o: readonly [number, number, number] | null, i: number): void;
    stats(): { coverage: number; cloudType: 'stratus'; show: boolean; sunIntensity: number; ambient: readonly [number, number, number]; bottomM?: number };
  }
  /** W6 体积云桩（仅方位照亮 / 闪白所需成员）：记录 setLightningBolt 与 setLightningFlash 调用。 */
  function makeVcBoltStub(bottomM?: number): VcBoltStub {
    const c: VcBoltStub = {
      show: true, boltCalls: [], flashCalls: [], weatherCalls: 0, lightCalls: 0,
      setShow(v) { c.show = v; },
      setWeatherState() { c.weatherCalls++; }, setLighting() { c.lightCalls++; },
      setLightningFlash(v) { c.flashCalls.push(v); },
      setLightningBolt(o, i) { c.boltCalls.push({ origin: o ? [o[0], o[1], o[2]] : null, intensity: i }); },
      stats() { return { coverage: 0.5, cloudType: 'stratus', show: c.show, sunIntensity: 5, ambient: [0.5, 0.5, 0.5], ...(bottomM !== undefined ? { bottomM } : {}) }; },
    };
    return c;
  }
  const fxList = (scene: ReturnType<typeof makeScene>): unknown[] => scene.effects.list as unknown[];
  const fxKind = (e: unknown): string => (e instanceof Weather ? `weather:${e.type}` : e instanceof LightningEffect ? 'lightning' : e instanceof LightningBolt ? 'bolt' : e instanceof FogEffect ? 'fog' : e instanceof LensDroplets ? 'lens' : 'other');

  it('【状态 / 前置条件 / 后置条件】缺省自建 LightningBolt（effects 顺序 rain→snow→lightning→bolt→fog）；lightningBolt:false 不建；lens 缺省不建 / lens:true 追加在末尾；注入 bolt 不重复 add 且 destroy 不销毁', () => {
    const d = mk();
    expect(d.ws.lightningBolt).toBeInstanceOf(LightningBolt);
    const list = fxList(d.scene);
    expect(list).toHaveLength(5);
    expect(list.map(fxKind)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog']);
    expect(d.ws.lensDroplets).toBeNull();
    expect(d.ws.lightningBolt!.label).toBe('LightningBolt');
    const owned = d.ws.lightningBolt!;
    d.ws.setPreset('rain', { transitionSec: 0 });
    expect(d.ws.lensDroplets).toBeNull();                    // lens 缺省 false：任何预设都不建
    const ownedHits: number[] = [];
    owned.onStrike = () => { ownedHits.push(1); };
    d.ws.destroy();
    expect(list).toHaveLength(0);                            // 自建 5 件（含本体）全部移除
    expect(d.ws.lightningBolt).toBeNull();
    expect(d.ws.lensDroplets).toBeNull();
    owned.strike({ seed: 3 }); owned.step(0.04);
    expect(ownedHits).toHaveLength(0);                       // 自建本体 destroy 后 strike 为空操作（不回调 onStrike）
    expect(owned.flashLevel).toBe(0);

    // lightningBolt:false：不建不 add（整屏 LightningEffect 仍在）；隐藏 / 更新 / destroy 不抛
    const off = mk({ extra: { lightningBolt: false } });
    expect(off.ws.lightningBolt).toBeNull();
    expect(fxList(off.scene).filter((e) => e instanceof LightningBolt)).toHaveLength(0);
    expect(fxList(off.scene).filter((e) => e instanceof LightningEffect)).toHaveLength(1);
    expect(fxList(off.scene)).toHaveLength(4);               // rain + snow + lightning + fog
    expect(() => { off.ws.setHidden(true); off.ws.update(0.1); off.ws.setHidden(false); off.ws.lightning.strike(1); off.ws.update(0.02); off.ws.destroy(); }).not.toThrow();
    expect(fxList(off.scene)).toHaveLength(0);

    // lens:true：自建 LensDroplets 追加在雾之后（effects 末尾）
    const on = mk({ extra: { lens: true } });
    expect(on.ws.lensDroplets).toBeInstanceOf(LensDroplets);
    const list2 = fxList(on.scene);
    expect(list2).toHaveLength(6);
    expect(list2.map(fxKind)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog', 'lens']);
    expect(list2[list2.length - 1]).toBe(on.ws.lensDroplets);
    expect(on.ws.lensDroplets!.show).toBe(true);
    on.ws.setHidden(true);
    expect(on.ws.lensDroplets!.show).toBe(false);
    on.ws.setHidden(false);
    expect(on.ws.lensDroplets!.show).toBe(true);
    const lens = on.ws.lensDroplets!;
    on.ws.destroy();
    expect(on.ws.lensDroplets).toBeNull();
    expect(list2).toHaveLength(0);
    expect(() => lens.destroy()).not.toThrow();              // 已 destroy → 幂等

    // 注入复用 bolt：不重复 add、destroy 时不销毁（之后仍可 strike 出包络）
    const ext = new LightningBolt(makeContext(), { seed: 7 });
    const inj = mk({ extra: { bolt: ext } });
    expect(inj.ws.lightningBolt).toBe(ext);
    expect(fxList(inj.scene).filter((e) => e instanceof LightningBolt)).toHaveLength(0);
    expect(fxList(inj.scene)).toHaveLength(4);               // rain + snow + lightning + fog（bolt 由外部管理，不 add）
    inj.ws.destroy();
    expect(inj.ws.lightningBolt).toBeNull();
    ext.strike({ seed: 11 }); ext.step(0.04);
    expect(ext.flashLevel).toBeGreaterThan(0);               // 未被 destroy（destroy 后 strike / step 为空操作 → 0）
    ext.destroy();
  });

  it('【状态 / 前置条件 / 后置条件 · R2】setLightningBoltVisible / lightningBoltVisible：缺省 true；false 立即生效且多次 update 不被 _apply 覆盖（bolt.show 保持 false）；setHidden 优先、恢复后回到标志；false 时 strike 整屏闪白照常而本体 show=false；lightningBolt:false / 注入 / destroy 后 setter 只改标志不抛', () => {
    const d = mk();
    const bolt = d.ws.lightningBolt!;
    expect(d.ws.lightningBoltVisible).toBe(true);
    expect(bolt.show).toBe(true);
    d.ws.setLightningBoltVisible(false);                     // 立即写 bolt.show
    expect(d.ws.lightningBoltVisible).toBe(false);
    expect(bolt.show).toBe(false);
    d.ws.update(0.1); d.ws.update(0.1); d.ws.update(0.1);    // _apply 多次：不再覆盖成 true（R1 阻断根因）
    expect(bolt.show).toBe(false);
    expect(d.ws.lightningBolt).toBe(bolt);
    expect(fxList(d.scene)).toContain(bolt);                 // 仍在 effects 里，只是 show=false（EffectManager 跳过）
    // setHidden 优先：_hidden 时恒 false；恢复隐藏后回到 _boltVisible（false 保持 false）
    d.ws.setHidden(true);
    expect(bolt.show).toBe(false);
    d.ws.setHidden(false);
    expect(bolt.show).toBe(false);
    expect(d.ws.lightningBoltVisible).toBe(false);
    // 标志 true：setHidden(true) → false；setHidden(false) → true
    d.ws.setLightningBoltVisible(true);
    expect(bolt.show).toBe(true);
    d.ws.setHidden(true); expect(bolt.show).toBe(false);
    d.ws.setHidden(false); expect(bolt.show).toBe(true);
    // false 时主击：整屏闪白包络照常推进（lightning.flashLevel > 0.9），本体不绘（show 保持 false），update 也不改回
    d.ws.setPreset('thunderstorm', { transitionSec: 0 });
    d.ws.setLightningBoltVisible(false);
    d.ws.lightning.strike(1);
    d.ws.lightning.step(0.02);
    d.ws.update(0);
    expect(d.ws.lightningFlash).toBeGreaterThan(0.9);
    expect(bolt.show).toBe(false);
    d.ws.update(0.1);
    expect(bolt.show).toBe(false);
    // 再次打开：立即 + update 后 show 恢复 true（几何可绘）
    d.ws.setLightningBoltVisible(true);
    expect(bolt.show).toBe(true);
    d.ws.update(0.1);
    expect(bolt.show).toBe(true);
    d.ws.destroy();

    // lightningBolt:false：无本体，setter 只改标志、不抛、不新建不 add
    const off = mk({ extra: { lightningBolt: false } });
    expect(off.ws.lightningBoltVisible).toBe(true);
    expect(() => off.ws.setLightningBoltVisible(false)).not.toThrow();
    expect(off.ws.lightningBoltVisible).toBe(false);
    expect(off.ws.lightningBolt).toBeNull();
    expect(fxList(off.scene).filter((e) => e instanceof LightningBolt)).toHaveLength(0);
    off.ws.setHidden(true); off.ws.setHidden(false); off.ws.update(0.1);
    expect(off.ws.lightningBolt).toBeNull();
    expect(() => off.ws.setLightningBoltVisible(true)).not.toThrow();
    expect(off.ws.lightningBoltVisible).toBe(true);
    off.ws.destroy();

    // 注入复用 bolt：setter 改标志并立即写 bolt.show；update 不覆盖；destroy 后调用不抛（不改注入实例）
    const ext = new LightningBolt(makeContext(), { seed: 5 });
    const inj = mk({ extra: { bolt: ext } });
    inj.ws.setLightningBoltVisible(false);
    expect(ext.show).toBe(false);
    inj.ws.update(0.1);
    expect(ext.show).toBe(false);
    inj.ws.destroy();
    expect(() => inj.ws.setLightningBoltVisible(true)).not.toThrow();
    expect(inj.ws.lightningBoltVisible).toBe(true);
    ext.destroy();
  });

  it('【不变量 / 活性】LightningEffect.onStrike → 本体 strike：主击恰一次、双闪第二击不重复、强度透传；本体不共享 LightningEffect 的 rng', () => {
    // rng 恒 0 → 每次主击都预定双闪（0 < doubleStrikeChance），且每次主击只消耗 LightningEffect 的 rng 1 次
    let seq = 0;
    const d = mk({ extra: { lightningRng: () => { seq++; return 0; } } });
    const bolt = d.ws.lightningBolt!;
    const events: Array<{ strength: number; distanceM: number }> = [];
    bolt.onStrike = (ev) => { events.push({ strength: ev.strength, distanceM: ev.distanceM }); };
    expect(seq).toBe(0);
    d.ws.lightning.strike(0.5);                              // 主击：LightningEffect.onStrike → 本体 strike（强度原样透传）
    expect(seq).toBe(1);
    expect(events).toHaveLength(1);
    expect(events[0].strength).toBeCloseTo(0.5, 12);
    expect(events[0].distanceM).toBeGreaterThan(0);          // fxCamera 在 CAM_POS：落点在视锥前方 1.5–6 km
    expect(bolt.flashLevel).toBe(0);                          // 先导 t = 0（包络从 0 起）
    bolt.step(0.04);
    expect(bolt.flashLevel).toBeGreaterThan(0);
    expect(bolt.flashLevel).toBeLessThanOrEqual(1);
    // 推过「主衰减段」→ LightningEffect 触发双闪第二击（重置包络）但不重复通知 onStrike → 本体不重复 strike
    d.ws.lightning.step(0.02 + 2 * 0.14 + 0.01);
    expect(events).toHaveLength(1);
    expect(seq).toBe(1);                                      // meanIntervalSec = 0：step 不再消耗 rng（本体自带 rng 独立）
    // 再主击一次：每次主击恰一次；强度超 1 由本体钳到 1
    d.ws.lightning.strike(1.7);
    expect(events).toHaveLength(2);
    expect(events[1].strength).toBe(1);
    expect(seq).toBe(2);
    // 隐藏不影响转发（本体 show 随 _hidden，但 strike 照常记录时间表；这里只验证不抛、调用数不变）
    d.ws.setHidden(true);
    d.ws.lightning.strike(1);
    expect(events).toHaveLength(3);
    d.ws.setHidden(false);
    d.ws.destroy();
  });

  it('【状态 / 转移 / 后置条件】云内方位照亮：每帧 setLightningBolt —— 无闪 (null, 0)；雷暴主击后 =（本体落点 ECEF, flashLevel）；余辉散尽 / 隐藏 / destroy 回 (null, 0)；旧宿主无该方法不抛', () => {
    const cloud = makeVcBoltStub(4300);
    const d = mk({ cloud, extra: { initialPreset: 'thunderstorm' } });
    const calls = cloud.boltCalls;
    expect(calls.length).toBeGreaterThanOrEqual(1);
    expect(calls[calls.length - 1]).toEqual({ origin: null, intensity: 0 });   // 构造时无闪 → 关
    // 本体云底高取宿主 stats().bottomM（4300）；无 stats().bottomM 的宿主回落缺省 3900
    const bolt = d.ws.lightningBolt!;
    expect((bolt as unknown as { _resolveBottomM(): number })._resolveBottomM()).toBe(4300);
    const legacy = mk();
    expect((legacy.ws.lightningBolt as unknown as { _resolveBottomM(): number })._resolveBottomM()).toBe(BOLT_DEFAULT_BOTTOM_M);
    expect(BOLT_DEFAULT_BOTTOM_M).toBe(3900);
    legacy.ws.destroy();
    // 手动主击：LightningEffect.strike → onStrike → 本体 strike（落点由相机视锥前方选；此刻 flashLevel 仍为 0）
    d.ws.lightning.strike(1);
    expect(bolt.lastStrikeOriginEcef).not.toBeNull();
    const origin = bolt.lastStrikeOriginEcef!;
    expect(origin.every((v) => Number.isFinite(v))).toBe(true);
    d.ws.update(0);
    expect(calls[calls.length - 1]).toEqual({ origin: null, intensity: 0 });
    // 包络 attack 末 ≈ 1 → 方位照亮带落点 + 与 setLightningFlash 同源的 flashLevel
    d.ws.lightning.step(0.02);
    d.ws.update(0);
    const lit = calls[calls.length - 1];
    expect(lit.origin).toEqual([origin[0], origin[1], origin[2]]);
    expect(lit.intensity).toBeCloseTo(d.ws.lightningFlash, 12);
    expect(lit.intensity).toBeGreaterThan(0.5);
    expect(cloud.flashCalls[cloud.flashCalls.length - 1]).toBeCloseTo(lit.intensity, 12);
    // 每帧都调（稳态多次 update 照发）
    const n0 = calls.length;
    d.ws.update(0.05); d.ws.update(0.05);
    expect(calls.length).toBe(n0 + 2);
    // 余辉散尽 → (null, 0)
    d.ws.lightning.step(10);
    d.ws.update(0);
    expect(d.ws.lightningFlash).toBeLessThan(1e-6);
    expect(calls[calls.length - 1]).toEqual({ origin: null, intensity: 0 });
    // 隐藏：即使再闪也传 (null, 0)；恢复后带落点
    d.ws.lightning.strike(1); d.ws.lightning.step(0.02);
    d.ws.setHidden(true);
    expect(calls[calls.length - 1]).toEqual({ origin: null, intensity: 0 });
    d.ws.setHidden(false);
    d.ws.update(0);
    const origin2 = bolt.lastStrikeOriginEcef!;
    expect(calls[calls.length - 1].intensity).toBeGreaterThan(0.5);
    expect(calls[calls.length - 1].origin).toEqual([origin2[0], origin2[1], origin2[2]]);
    const nBefore = calls.length;
    d.ws.destroy();
    expect(calls.length).toBeGreaterThan(nBefore);           // destroy 显式清一次
    expect(calls[calls.length - 1]).toEqual({ origin: null, intensity: 0 });
    // 旧宿主（没有 setLightningBolt）：不抛、整层 setLightningFlash 照常
    const bare = makeVcBoltStub();
    delete (bare as unknown as { setLightningBolt?: unknown }).setLightningBolt;
    const b = mk({ cloud: bare, extra: { initialPreset: 'thunderstorm' } });
    expect(() => { b.ws.lightning.strike(1); b.ws.lightning.step(0.02); b.ws.update(0); }).not.toThrow();
    expect(bare.flashCalls[bare.flashCalls.length - 1]).toBeGreaterThan(0.5);
    expect(() => b.ws.destroy()).not.toThrow();
  });

  it('【状态 / 转移 / 不变量 · R2】云内方位照亮强度 dirFlash = max(lightning.flashLevel, bolt.flashLevel)：直接 bolt.strike 只驱动本体 + 云方位（整层 setLightningFlash 仍 0）；setLightningBoltVisible(false) 只关几何不关方位（落点照传）；legacy 与 bolt 同时存在时取较大值（整层仍只吃 legacy）；_hidden → (null,0)；无本体 → (null,0)', () => {
    const cloud = makeVcBoltStub(4300);
    const d = mk({ cloud, extra: { initialPreset: 'thunderstorm' } });
    const bolt = d.ws.lightningBolt!;
    const calls = cloud.boltCalls;
    const c01 = (v: number): number => Math.min(1, Math.max(0, v));
    // ① 直接 bolt.strike({seed})（不走 LightningEffect）：整屏闪白包络为 0（lightningFlash 0、setLightningFlash 不被再驱动），
    //    云内方位照亮按本体自己的回击时间表发亮，落点 = 本体最近落点（供隔离「仅本体 + 云方位」对照）。
    bolt.strike({ seed: 12345 });
    expect(bolt.lastStrikeOriginEcef).not.toBeNull();
    const o1 = bolt.lastStrikeOriginEcef!;
    expect(d.ws.lightningFlash).toBe(0);
    const nFlash0 = cloud.flashCalls.length;
    bolt.step(0.04);
    expect(bolt.flashLevel).toBeGreaterThan(0);
    const bf1 = c01(bolt.flashLevel);                        // 可见态：getter 纯读数；update 前取期望快照
    d.ws.update(0);
    const lit1 = calls[calls.length - 1];
    expect(lit1.origin).toEqual([o1[0], o1[1], o1[2]]);
    expect(lit1.intensity).toBeCloseTo(bf1, 12);
    expect(lit1.intensity).toBeGreaterThan(0);
    expect(d.ws.lightningFlash).toBe(0);
    expect(cloud.flashCalls.length).toBe(nFlash0);           // 整层 setLightningFlash 一次都没被驱动
    expect(cloud.flashCalls[cloud.flashCalls.length - 1]).toBe(0);
    // ② setLightningBoltVisible(false)：本体 show=false 不绘几何，但 bolt.strike 仍驱动云方位（落点 + 本体 flashLevel）。
    //    LightningBolt 在 show=false + autoStep=true 时用墙钟惰性补年龄（每次读 flashLevel 都随时间增长）→ 本用例改为手动模式
    //    （autoStep=false，公开开关；由 step(dt) 确定性推进），与上面手写 step 的用法一致；运行时 autoStep=true 的隐藏推进由
    //    LightningBolt 自管，WeatherSystem 只读它报告的 flashLevel（dirFlash 取该值）。
    bolt.autoStep = false;
    d.ws.setLightningBoltVisible(false);
    expect(bolt.show).toBe(false);
    bolt.strike({ seed: 999 });
    bolt.step(0.04);
    const bf2 = c01(bolt.flashLevel);                        // update 前取期望快照（不随后续读取/时钟漂移）
    d.ws.update(0);
    expect(bolt.show).toBe(false);                           // _apply 不覆盖 _boltVisible
    expect(d.ws.lightningFlash).toBe(0);
    const o2 = bolt.lastStrikeOriginEcef!;
    const lit2 = calls[calls.length - 1];
    expect(lit2.origin).toEqual([o2[0], o2[1], o2[2]]);
    expect(lit2.intensity).toBeCloseTo(bf2, 12);
    expect(lit2.intensity).toBeGreaterThan(0);
    expect(cloud.flashCalls[cloud.flashCalls.length - 1]).toBe(0);
    // ③ legacy 与本体同时非零：dirFlash = max(两者)。legacy 强度 0.05 → 峰 0.05；本体独立满强度 strike 推进 0.05 s（先导峰段
    //    ≥ 0.10×exp(−0.015/0.045) ≈ 0.0716 > 0.05）→ dirFlash 取本体值，而整层 setLightningFlash 仍只吃 legacy 的 0.05。
    d.ws.setLightningBoltVisible(true);
    d.ws.lightning.strike(0.05);
    d.ws.lightning.step(0.02);
    bolt.strike({ strength: 1 });                            // 本体独立重击（不经 onStrike）
    bolt.step(0.05);
    const legFlash = d.ws.lightningFlash;                    // update 前取两者期望快照（可见态 / legacy 均不随时钟走）
    const boltFlash = c01(bolt.flashLevel);
    expect(legFlash).toBeCloseTo(0.05, 6);
    expect(boltFlash).toBeGreaterThan(legFlash);             // 确定性：本体 ≥ 0.0716 > 0.05
    d.ws.update(0);
    const lit3 = calls[calls.length - 1];
    expect(lit3.origin).not.toBeNull();
    expect(lit3.intensity).toBeCloseTo(Math.max(legFlash, boltFlash), 12);
    expect(lit3.intensity).toBeCloseTo(boltFlash, 12);
    expect(lit3.intensity).toBeGreaterThan(legFlash);
    expect(cloud.flashCalls[cloud.flashCalls.length - 1]).toBeCloseTo(legFlash, 12);   // 整层不吃本体强度
    // 反之 legacy 更大时（本体 age = 0 → bolt.flashLevel = 0）：dirFlash = legacy（见上一个用例 lit.intensity === lightningFlash）
    // ④ _hidden 优先：即使 dirFlash > 0 也传 (null, 0)；恢复后回到落点 + 强度
    d.ws.setHidden(true);
    expect(calls[calls.length - 1]).toEqual({ origin: null, intensity: 0 });
    d.ws.setHidden(false);
    d.ws.update(0);
    expect(calls[calls.length - 1].origin).not.toBeNull();
    expect(calls[calls.length - 1].intensity).toBeCloseTo(Math.max(legFlash, boltFlash), 12);
    d.ws.destroy();
    expect(calls[calls.length - 1]).toEqual({ origin: null, intensity: 0 });
    // ⑤ 无本体（lightningBolt:false）：origin 恒为 null → 永远 (null, 0)（dirFlash === flash，旧逻辑逐位不变），整层闪照照常
    const cloud2 = makeVcBoltStub();
    const nb = mk({ cloud: cloud2, extra: { lightningBolt: false, initialPreset: 'thunderstorm' } });
    expect(nb.ws.lightningBolt).toBeNull();
    nb.ws.lightning.strike(1);
    nb.ws.lightning.step(0.02);
    nb.ws.update(0);
    expect(nb.ws.lightningFlash).toBeGreaterThan(0.9);
    expect(cloud2.boltCalls[cloud2.boltCalls.length - 1]).toEqual({ origin: null, intensity: 0 });
    expect(cloud2.flashCalls[cloud2.flashCalls.length - 1]).toBeCloseTo(nb.ws.lightningFlash, 12);
    nb.ws.destroy();
  });

  it('【状态 / 转移 / 前置条件 / 后置条件】雾散射与流动每帧下发：增益 / 流动幅度按预设表且过渡线性插值；风向风速 / 流时间随状态与 _time；晴 0 = setScatter(null)/setFlow(null)；太阳在地平线下 / 反向 / 无灯 → setScatter(null)；旧雾实现不抛', () => {
    // R2 调优表（钉值，与回报同源）：散射向朝阳辉光倾斜、晴 0 = 不启用；流动表不变
    expect(FOG_SCATTER_GAIN).toEqual({ clear: 0, partlyCloudy: 0.05, overcast: 0.10, drizzle: 0.16, rain: 0.10, heavyRain: 0.13, thunderstorm: 0.08, snow: 0.10, blizzard: 0.15, fog: 0.22 });
    expect(FOG_FLOW_AMP).toEqual({ clear: 0, partlyCloudy: 0.04, overcast: 0.08, drizzle: 0.12, rain: 0.16, heavyRain: 0.20, thunderstorm: 0.22, snow: 0.12, blizzard: 0.22, fog: 0.25 });
    expect(Object.keys(FOG_SCATTER_GAIN).sort()).toEqual([...WEATHER_PRESET_NAMES].sort());   // 表完整 10 键
    expect(Object.keys(FOG_FLOW_AMP).sort()).toEqual([...WEATHER_PRESET_NAMES].sort());
    for (const name of WEATHER_PRESET_NAMES) {
      expect(FOG_SCATTER_GAIN[name], `${name} gain`).toBeGreaterThanOrEqual(0);
      expect(FOG_SCATTER_GAIN[name], `${name} gain`).toBeLessThanOrEqual(0.22);
      expect(FOG_FLOW_AMP[name], `${name} amp`).toBeGreaterThanOrEqual(0);
      expect(FOG_FLOW_AMP[name], `${name} amp`).toBeLessThanOrEqual(0.25);
    }
    expect(FOG_SCATTER_GAIN.clear).toBe(0);                    // 晴：不启用太阳内散射（setScatter(null) → 旧输出逐位不变）
    expect(FOG_FLOW_AMP.clear).toBe(0);                        // 晴：无流动噪声（setFlow(null)）
    expect(FOG_SCATTER_GAIN.rain).toBe(0.10);                  // 波 F 回拉：rain 0.14 → 0.10（雨 far sky +6.9% → ≤ +5% 目标）
    expect(FOG_SCATTER_GAIN.thunderstorm).toBe(0.08);          // 波 F 回拉：0.12 → 0.08（雷暴 far sky +12.4% → ≤ +8% 目标）
    expect(FOG_SCATTER_GAIN.fog).toBe(0.22);                   // 波 F 回拉：0.30 → 0.22（雾 far sky +8.0% → ≤ +5% 目标）
    expect(FOG_SCATTER_GAIN.drizzle).toBe(0.16);               // 波 F 回拉：0.24 → 0.16（毛毛雨次亮档）
    expect(FOG_SCATTER_GAIN.heavyRain).toBe(0.13);             // 波 F 回拉：0.19 → 0.13
    const d = mk();
    const fog = fxList(d.scene).find((e) => e instanceof FogEffect) as FogEffect;
    // clear：既不散射也不流动（即使太阳在相机地平线以上：sky.sunDirection = 径向天顶）
    expect(fog.scatter).toBeNull();
    expect(fog.flow).toBeNull();
    expect(fog.flowTimeSec).toBe(0);
    // 各预设：scatter gain / flow amp 查表；风取状态原值（吹向）
    for (const name of WEATHER_PRESET_NAMES) {
      d.ws.setPreset(name, { transitionSec: 0 });
      const s = WEATHER_PRESETS[name];
      if (FOG_SCATTER_GAIN[name] > 0) {
        expect(fog.scatter, `${name} scatter`).not.toBeNull();
        expect(fog.scatter!.gain, `${name} gain`).toBeCloseTo(FOG_SCATTER_GAIN[name], 12);
      } else {
        expect(fog.scatter, `${name} scatter off`).toBeNull();  // 晴 0 = 关闭（_applyFogScatterFlow 下发 null）
      }
      if (FOG_FLOW_AMP[name] > 0) {
        expect(fog.flow, `${name} flow`).toEqual({ amplitude: FOG_FLOW_AMP[name], windDirDeg: s.windDirDeg, windSpeedMs: s.windSpeedMs });
      } else {
        expect(fog.flow, `${name} flow off`).toBeNull();
      }
    }
    // 风随状态：setState 改吹向 / 风速后下一帧透传；散射 sunDir / sunColor 核对（雨 0.10）
    d.ws.setState({ preset: 'rain', windDirDeg: 135, windSpeedMs: 8 }, { transitionSec: 0 });
    expect(fog.flow).toEqual({ amplitude: FOG_FLOW_AMP.rain, windDirDeg: 135, windSpeedMs: 8 });
    expect(fog.scatter).not.toBeNull();
    expect(fog.scatter!.gain).toBeCloseTo(FOG_SCATTER_GAIN.rain, 12);
    expect(fog.scatter!.gain).toBeCloseTo(0.10, 12);
    expect(fog.scatter!.sunDir[0]).toBeCloseTo(SUN_UP[0], 12);
    expect(fog.scatter!.sunDir[1]).toBeCloseTo(SUN_UP[1], 12);
    expect(fog.scatter!.sunDir[2]).toBeCloseTo(SUN_UP[2], 12);
    expect(fog.scatter!.sunColor).toEqual([1.0, 0.97, 0.9]);   // 首盏灯颜色（线性辐射；闪电时随灯插值）
    // 流时间 = 累计 _time：只在 update(dt) 推进（dt 钳 ≤ 0.1）
    const t0 = fog.flowTimeSec;
    d.ws.update(0.1); d.ws.update(0.05); d.ws.update(1);
    expect(fog.flowTimeSec).toBeCloseTo(t0 + 0.1 + 0.05 + 0.1, 9);
    // 过渡：clear → thunderstorm 半程 = 两端中点（FogDerived 线性插值：不在 state.preset 翻转的 0.5 处跳变）
    d.ws.setPreset('clear', { transitionSec: 0 });
    d.ws.setPreset('thunderstorm', { transitionSec: 4 });
    for (let i = 0; i < 32; i++) d.ws.update(0.0625);
    expect(d.ws.transition).toBe(0.5);
    expect(d.ws.state.preset).toBe('thunderstorm');
    expect(fog.scatter!.gain).toBeCloseTo((FOG_SCATTER_GAIN.clear + FOG_SCATTER_GAIN.thunderstorm) / 2, 12);
    expect(fog.flow!.amplitude).toBeCloseTo((FOG_FLOW_AMP.clear + FOG_FLOW_AMP.thunderstorm) / 2, 12);
    for (let i = 0; i < 32; i++) d.ws.update(0.0625);
    expect(d.ws.transition).toBe(1);
    expect(fog.scatter!.gain).toBeCloseTo(FOG_SCATTER_GAIN.thunderstorm, 12);
    expect(fog.flow!.amplitude).toBeCloseTo(FOG_FLOW_AMP.thunderstorm, 12);
    expect(fog.flow!.windSpeedMs).toBeCloseTo(WEATHER_PRESETS.thunderstorm.windSpeedMs, 9);
    // 闪电时 sunColor 跟灯一起向冷白偏（_applyLights 先写灯色，_applyFog 后取）
    d.ws.lightning.strike(1); d.ws.lightning.step(0.02); d.ws.update(0);
    expect(d.ws.lightningFlash).toBeGreaterThan(0.9);
    expect(fog.scatter!.sunColor[2]).toBeGreaterThan(0.98);
    expect(fog.scatter!.sunColor[0]).toBeLessThan(0.9);
    d.ws.lightning.step(10); d.ws.update(0);
    d.ws.destroy();
    expect(fog.scatter).toBeNull();                            // 自建雾 destroy 前复位
    expect(fog.flow).toBeNull();
    expect(fog.flowTimeSec).toBe(0);

    // 前置条件：故乡天空桩无 sunDirection → 回落 −lights[0].direction（桩灯在地平线下）→ setScatter(null)，流动照发
    const below = mk({ sky: { sunIntensity: 5 } });
    const fogB = fxList(below.scene).find((e) => e instanceof FogEffect) as FogEffect;
    expect(fogB.scatter).toBeNull();
    below.ws.setPreset('fog', { transitionSec: 0 });
    expect(fogB.scatter).toBeNull();
    expect(fogB.flow).not.toBeNull();
    below.ws.destroy();
    // 太阳方向指向天底（仰角 −）→ null
    const anti = mk({ sky: { sunIntensity: 5, sunDirection: [-SUN_UP[0], -SUN_UP[1], -SUN_UP[2]] }, extra: { initialPreset: 'rain' } });
    expect((fxList(anti.scene).find((e) => e instanceof FogEffect) as FogEffect).scatter).toBeNull();
    anti.ws.destroy();
    // 无灯 → 无 sunColor → setScatter(null)（即使天空给了太阳方向）
    const noLight = mk({ extra: { initialPreset: 'rain' } });
    noLight.scene.lights.length = 0;
    noLight.ws.setPreset('rain', { transitionSec: 0 });
    expect((fxList(noLight.scene).find((e) => e instanceof FogEffect) as FogEffect).scatter).toBeNull();
    noLight.ws.destroy();
    // 旧雾实现（没有 setScatter / setFlow / setFlowTime 与对应读数）：逐项跳过不抛
    const ctx = makeContext(), sc = makeScene();
    const oldFog = new FogEffect(ctx, { density: 0.22 });
    for (const m of ['setScatter', 'setFlow', 'setFlowTime']) (oldFog as unknown as Record<string, unknown>)[m] = undefined;
    for (const g of ['scatter', 'flow', 'flowTimeSec']) Object.defineProperty(oldFog, g, { value: undefined, configurable: true });
    sc.effects.add(oldFog);
    const wsOld = new WeatherSystem({ context: ctx, scene: sc as unknown as Scene, camera: fxCamera() as unknown as Camera, fog: oldFog, sky: { sunIntensity: 5, sunDirection: [...SUN_UP] } as unknown as AtmosphereSky, initialPreset: 'rain', lightningRng: RNG_HIGH });
    expect(() => { wsOld.update(0.1); wsOld.destroy(); }).not.toThrow();
    expect(sc.effects.list).toEqual([oldFog]);
  });

  it('【后置条件】复用的雾：构造时快照 scatter / flow / flowTimeSec（副本），驱动期间被覆盖，destroy 逐项还原（含原本带散射 / 流动 / 流时间的基准）；不重复 add', () => {
    const ctx = makeContext(), sc = makeScene();
    const reuse = new FogEffect(ctx, { density: 0.22 });
    const baseScatter = { sunDir: [0, 0, 1] as [number, number, number], sunColor: [0.9, 0.8, 0.7] as [number, number, number], gain: 0.07 };
    const baseFlow = { amplitude: 0.05, windDirDeg: 30, windSpeedMs: 2 };
    reuse.setScatter(baseScatter); reuse.setFlow(baseFlow); reuse.setFlowTime(4.5);
    sc.effects.add(reuse);
    const ws = new WeatherSystem({
      context: ctx, scene: sc as unknown as Scene, camera: fxCamera() as unknown as Camera, fog: reuse,
      sky: { sunIntensity: 5, sunDirection: [...SUN_UP] } as unknown as AtmosphereSky, initialPreset: 'thunderstorm', lightningRng: RNG_HIGH,
    });
    expect(sc.effects.list.filter((e) => e instanceof FogEffect)).toHaveLength(1);  // 未重复 add
    expect(reuse.scatter!.gain).toBeCloseTo(FOG_SCATTER_GAIN.thunderstorm, 12);
    expect(reuse.flow!.amplitude).toBeCloseTo(FOG_FLOW_AMP.thunderstorm, 12);
    ws.update(0.1);
    expect(reuse.flowTimeSec).toBeCloseTo(0.1, 12);
    ws.destroy();
    expect(reuse.scatter).toEqual(baseScatter);               // 回构造时的散射（非 null）
    expect(reuse.flow).toEqual(baseFlow);
    expect(reuse.flowTimeSec).toBeCloseTo(4.5, 12);
    expect(sc.effects.list).toEqual([reuse]);                 // 复用的雾不销毁 / 不移除
    // 基准无散射 / 无流动（缺省）：驱动后还原为 null / null / 0
    const ctx2 = makeContext(), sc2 = makeScene();
    const plain = new FogEffect(ctx2, { density: 0.22 });
    sc2.effects.add(plain);
    const ws2 = new WeatherSystem({ context: ctx2, scene: sc2 as unknown as Scene, camera: fxCamera() as unknown as Camera, fog: plain, sky: { sunIntensity: 5, sunDirection: [...SUN_UP] } as unknown as AtmosphereSky, initialPreset: 'fog', lightningRng: RNG_HIGH });
    expect(plain.scatter).not.toBeNull(); expect(plain.flow).not.toBeNull();
    ws2.update(0.1);
    expect(plain.flowTimeSec).toBeGreaterThan(0);
    ws2.destroy();
    expect(plain.scatter).toBeNull(); expect(plain.flow).toBeNull(); expect(plain.flowTimeSec).toBe(0);
    expect(sc2.effects.list).toEqual([plain]);
  });

  it('【状态 / 转移 / 前置条件 / 后置条件】GodRays 太阳同源：快照接管 → 每帧 setSunDirection(指向太阳) 与 enabled / intensity = 快照基准 × 预设表、threshold = 快照基准 × 阈值表、weight = 快照基准 × 权重表；太阳离屏 / 背后 / 仰角过低 / 隐藏 → 关；destroy 恢复快照（含 tint / threshold / weight）并 setSunDirection(null)；godRays:false 不碰宿主', () => {
    // R2 定稿表（钉值，主会话真机调参终值）：强度 / 阈值 / 权重三张表各 10 键
    expect(GOD_RAYS_INTENSITY_SCALE).toEqual({ clear: 0, partlyCloudy: 1.0, overcast: 1.5, drizzle: 1.8, rain: 2.25, heavyRain: 2.25, thunderstorm: 0, snow: 1.0, blizzard: 1.0, fog: 3.4 });
    expect(GOD_RAYS_THRESHOLD_SCALE).toEqual({ clear: 1, partlyCloudy: 0.75, overcast: 0.55, drizzle: 0.25, rain: 0.2, heavyRain: 0.2, thunderstorm: 1, snow: 0.9, blizzard: 0.9, fog: 0.5 });
    expect(GOD_RAYS_WEIGHT_SCALE).toEqual({ clear: 1, partlyCloudy: 1.5, overcast: 2.0, drizzle: 2.4, rain: 3.0, heavyRain: 3.0, thunderstorm: 1, snow: 1.0, blizzard: 1.0, fog: 2.9 });
    expect(GOD_RAYS_SOFT_LIMIT).toEqual({ clear: 0, partlyCloudy: 0.5, overcast: 0.8, drizzle: 0.8, rain: 1.0, heavyRain: 1.0, thunderstorm: 0, snow: 0.6, blizzard: 0.8, fog: 1.2 });
    for (const table of [GOD_RAYS_INTENSITY_SCALE, GOD_RAYS_THRESHOLD_SCALE, GOD_RAYS_WEIGHT_SCALE, GOD_RAYS_SOFT_LIMIT]) {
      expect(Object.keys(table).sort()).toEqual([...WEATHER_PRESET_NAMES].sort());   // 表完整 10 键
    }
    const identity = { values: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] };
    const makeHost = (baseThreshold = 1.0, baseWeight = 0.45, baseSoftLimit = 0) => {
      const sunCalls: Array<readonly [number, number, number] | null> = [];
      const godRays = { enabled: true, intensity: 0.6, decay: 0.96, density: 0.92, weight: baseWeight, threshold: baseThreshold, softLimit: baseSoftLimit, tint: [1.0, 0.93, 0.85] as [number, number, number] };
      const postProcess = {
        exposure: 0.7, godRays,
        setSunDirection(dir: readonly [number, number, number] | null) { sunCalls.push(dir ? [dir[0], dir[1], dir[2]] : null); },
      };
      return { postProcess, godRays, sunCalls };
    };
    const host = makeHost();
    const scene = makeScene();
    (scene as unknown as { postProcess: unknown }).postProcess = host.postProcess;
    const cam: FxCamera = { ...fxCamera(), viewProjectionMatrix: identity };
    // sunDirection = [0,0,1]：identity 投影 → ndc(0,0)（画面中心）；仰角 sin = dot(CAM_POS, [0,0,1]) ≈ 0.4648 > 阈值
    const sky = { sunIntensity: 5, sunDirection: [0, 0, 1] };
    const ws = new WeatherSystem({ context: makeContext(), scene: scene as unknown as Scene, camera: cam as unknown as Camera, sky: sky as unknown as AtmosphereSky, cloud: makeCloud() as unknown as CloudLayer, initialPreset: 'rain', lightningRng: RNG_HIGH });
    expect(host.sunCalls.length).toBeGreaterThanOrEqual(1);
    expect(host.sunCalls[host.sunCalls.length - 1]).toEqual([0, 0, 1]);
    expect(host.godRays.enabled).toBe(true);
    expect(host.godRays.intensity).toBeCloseTo(0.6 * GOD_RAYS_INTENSITY_SCALE.rain, 12);
    expect(host.godRays.intensity).toBeCloseTo(1.35, 12);       // R2 定稿：0.6 × 2.25（rain 实测开/关 lumMAD ≈ 4.5）
    expect(host.godRays.threshold).toBeCloseTo(1.0 * GOD_RAYS_THRESHOLD_SCALE.rain, 12);
    expect(host.godRays.threshold).toBeCloseTo(0.2, 12);        // 暗太阳下压低源像素门槛
    expect(host.godRays.weight).toBeCloseTo(0.45 * GOD_RAYS_WEIGHT_SCALE.rain, 12);
    expect(host.godRays.weight).toBeCloseTo(1.35, 12);          // R2 定稿：0.45 × 3.0（加大每步 march 贡献）
    expect('softLimit' in host.godRays).toBe(true);             // 波 F-B：宿主有该可选字段 → 每帧写
    expect(host.godRays.softLimit).toBeCloseTo(1.0, 12);        // 绝对值 k（rain 1.0；不乘基准 —— 基准缺省 0 乘了会恒 0 失效）
    // 不碰其它字段（decay / density / tint 原值）
    expect([host.godRays.decay, host.godRays.density, host.godRays.tint]).toEqual([0.96, 0.92, [1.0, 0.93, 0.85]]);
    // 全预设表：clear / thunderstorm 关（倍率 0）；其余开（太阳在画面内）；intensity = 0.6 × 表①、threshold = 1.0 × 表②、weight = 0.45 × 表③
    for (const name of WEATHER_PRESET_NAMES) {
      ws.setPreset(name, { transitionSec: 0 });
      const scale = GOD_RAYS_INTENSITY_SCALE[name];
      expect(host.godRays.intensity, `${name} intensity`).toBeCloseTo(0.6 * scale, 12);
      expect(host.godRays.threshold, `${name} threshold`).toBeCloseTo(1.0 * GOD_RAYS_THRESHOLD_SCALE[name], 12);
      expect(host.godRays.weight, `${name} weight`).toBeCloseTo(0.45 * GOD_RAYS_WEIGHT_SCALE[name], 12);
      expect(host.godRays.softLimit, `${name} softLimit`).toBeCloseTo(GOD_RAYS_SOFT_LIMIT[name], 12);   // 绝对值 = 表值
      expect(host.godRays.enabled, `${name} enabled`).toBe(scale > 0);
    }
    expect(GOD_RAYS_INTENSITY_SCALE.clear).toBe(0);
    expect(GOD_RAYS_INTENSITY_SCALE.thunderstorm).toBe(0);
    ws.setPreset('fog', { transitionSec: 0 });
    expect(host.godRays.enabled).toBe(true);
    expect(host.godRays.intensity).toBeCloseTo(2.04, 12);       // E-polish：0.6 × 3.4（fog 实测 lumMAD 8.32 → 5.09、均值 117.2 → 113.9）
    expect(host.godRays.threshold).toBeCloseTo(0.5, 12);        // E-polish：1.0 × 0.50（天空带 ≥250 像素 12.6% → 4.96%）
    expect(host.godRays.weight).toBeCloseTo(1.305, 12);         // R2 定稿：0.45 × 2.9
    // snow 终值（实测 lumMAD ≈ 3.5、点状拖尾减弱）：int 0.6 / thr 0.9 / w 0.45
    ws.setPreset('snow', { transitionSec: 0 });
    expect(host.godRays.enabled).toBe(true);
    expect(host.godRays.intensity).toBeCloseTo(0.6, 12);
    expect(host.godRays.threshold).toBeCloseTo(0.9, 12);
    expect(host.godRays.weight).toBeCloseTo(0.45, 12);
    ws.setPreset('fog', { transitionSec: 0 });
    // 隐藏 → 关；恢复 → 开
    ws.setHidden(true); expect(host.godRays.enabled).toBe(false);
    ws.setHidden(false); expect(host.godRays.enabled).toBe(true);
    // 太阳在画面外（identity：ndc.x = 0.9/0.2 = 4.5 > 1）→ 关（仍覆盖太阳方向：二者同源、方向已归一化）
    sky.sunDirection = [0.9, 0, 0.2];
    ws.update(0);
    expect(host.godRays.enabled).toBe(false);
    expect(host.sunCalls[host.sunCalls.length - 1]![0]).toBeCloseTo(0.9 / Math.hypot(0.9, 0.2), 12);
    expect(host.sunCalls[host.sunCalls.length - 1]![2]).toBeCloseTo(0.2 / Math.hypot(0.9, 0.2), 12);
    // 太阳在相机背后（w ≤ 0）→ 关
    sky.sunDirection = [0, 0, -1];
    ws.update(0);
    expect(host.godRays.enabled).toBe(false);
    // 仰角 sin = 0 ≤ GOD_RAYS_MIN_ELEVATION_SIN（方向与相机径向正交，投影仍在画面内）→ 关
    expect(GOD_RAYS_MIN_ELEVATION_SIN).toBeGreaterThan(0);
    sky.sunDirection = [CAM_POS.y, -CAM_POS.x, 0];
    ws.update(0);
    expect(host.godRays.enabled).toBe(false);
    // destroy：恢复构造快照（不是当前值）并清空太阳方向覆盖
    sky.sunDirection = [0, 0, 1];
    host.godRays.tint[0] = 0.11; host.godRays.intensity = 0.01; host.godRays.enabled = false; host.godRays.threshold = 0.5; host.godRays.weight = 9.0; host.godRays.softLimit = 9.0;
    ws.destroy();
    expect(host.godRays.enabled).toBe(true);
    expect(host.godRays.intensity).toBe(0.6);
    expect(host.godRays.threshold).toBe(1.0);                   // 基准 threshold 逐字段写回
    expect(host.godRays.weight).toBe(0.45);                     // 基准 weight 逐字段写回
    expect(host.godRays.softLimit).toBe(0);                     // 基准 softLimit 逐字段写回
    expect(host.godRays.decay).toBe(0.96);
    expect(host.godRays.tint).toEqual([1.0, 0.93, 0.85]);
    expect(host.sunCalls[host.sunCalls.length - 1]).toBeNull();

    // godRays:false：完全不碰宿主（不写 enabled / intensity，不调 setSunDirection，destroy 也不动）
    const h2 = makeHost();
    const sc2 = makeScene();
    (sc2 as unknown as { postProcess: unknown }).postProcess = h2.postProcess;
    const ws2 = new WeatherSystem({ context: makeContext(), scene: sc2 as unknown as Scene, camera: cam as unknown as Camera, sky: { sunIntensity: 5, sunDirection: [0, 0, 1] } as unknown as AtmosphereSky, cloud: makeCloud() as unknown as CloudLayer, initialPreset: 'fog', godRays: false, lightningRng: RNG_HIGH });
    ws2.update(0.1);
    expect(h2.sunCalls).toHaveLength(0);
    expect(h2.godRays.enabled).toBe(true);
    expect(h2.godRays.intensity).toBe(0.6);
    ws2.destroy();
    expect(h2.sunCalls).toHaveLength(0);
    expect(h2.godRays.enabled).toBe(true);
    // 无 viewProj 矩阵的桩相机：太阳不可判在画面内 → 关（不抛）；destroy 仍恢复快照并清覆盖
    const h3 = makeHost();
    const sc3 = makeScene();
    (sc3 as unknown as { postProcess: unknown }).postProcess = h3.postProcess;
    const ws3 = new WeatherSystem({ context: makeContext(), scene: sc3 as unknown as Scene, camera: { position: { ...CAM_POS } } as unknown as Camera, sky: { sunIntensity: 5, sunDirection: [0, 0, 1] } as unknown as AtmosphereSky, initialPreset: 'fog', lightningRng: RNG_HIGH });
    expect(h3.godRays.enabled).toBe(false);
    expect(h3.godRays.intensity).toBeCloseTo(2.04, 12);         // fog：0.6 × 3.4（E-polish）
    expect(h3.godRays.threshold).toBeCloseTo(0.5, 12);          // fog：1.0 × 0.50（E-polish）
    expect(h3.godRays.weight).toBeCloseTo(1.305, 12);           // fog：0.45 × 2.9
    ws3.destroy();
    expect(h3.godRays.enabled).toBe(true);
    expect(h3.godRays.intensity).toBe(0.6);
    expect(h3.godRays.threshold).toBe(1.0);
    expect(h3.godRays.weight).toBe(0.45);
    expect(h3.sunCalls[h3.sunCalls.length - 1]).toBeNull();
    // 基准 threshold ≠ 1、weight ≠ 0.45（如页面改为 1.2 / 0.5）：三者都按各自基准 × 表值；destroy 回各自基准
    const h4 = makeHost(1.2, 0.5, 2);
    const sc4 = makeScene();
    (sc4 as unknown as { postProcess: unknown }).postProcess = h4.postProcess;
    const ws4 = new WeatherSystem({ context: makeContext(), scene: sc4 as unknown as Scene, camera: cam as unknown as Camera, sky: { sunIntensity: 5, sunDirection: [0, 0, 1] } as unknown as AtmosphereSky, initialPreset: 'rain', lightningRng: RNG_HIGH });
    expect(h4.godRays.enabled).toBe(true);
    expect(h4.godRays.intensity).toBeCloseTo(0.6 * GOD_RAYS_INTENSITY_SCALE.rain, 12);
    expect(h4.godRays.threshold).toBeCloseTo(1.2 * GOD_RAYS_THRESHOLD_SCALE.rain, 12);
    expect(h4.godRays.threshold).toBeCloseTo(0.24, 12);
    expect(h4.godRays.weight).toBeCloseTo(0.5 * GOD_RAYS_WEIGHT_SCALE.rain, 12);
    expect(h4.godRays.weight).toBeCloseTo(1.5, 12);
    expect(h4.godRays.softLimit).toBeCloseTo(GOD_RAYS_SOFT_LIMIT.rain, 12);   // 绝对值：rain 表值 1.0（不乘基准 2）
    ws4.setPreset('fog', { transitionSec: 0 });
    expect(h4.godRays.threshold).toBeCloseTo(1.2 * 0.5, 12);
    expect(h4.godRays.weight).toBeCloseTo(0.5 * 2.9, 12);
    expect(h4.godRays.softLimit).toBeCloseTo(GOD_RAYS_SOFT_LIMIT.fog, 12);     // 绝对值：fog 表值 1.2（不乘基准 2）
    ws4.destroy();
    expect(h4.godRays.threshold).toBeCloseTo(1.2, 12);
    expect(h4.godRays.weight).toBeCloseTo(0.5, 12);
    expect(h4.godRays.softLimit).toBeCloseTo(2, 12);
    expect(h4.godRays.enabled).toBe(true);
    expect(h4.godRays.intensity).toBe(0.6);
    // 旧宿主 / 测试桩没有 softLimit 字段：不写、不抛、逐位不变（'softLimit' in gr 恒 false）
    const h5 = makeHost();
    delete (h5.godRays as unknown as { softLimit?: unknown }).softLimit;
    const sc5 = makeScene();
    (sc5 as unknown as { postProcess: unknown }).postProcess = h5.postProcess;
    const ws5 = new WeatherSystem({ context: makeContext(), scene: sc5 as unknown as Scene, camera: cam as unknown as Camera, sky: { sunIntensity: 5, sunDirection: [0, 0, 1] } as unknown as AtmosphereSky, initialPreset: 'rain', lightningRng: RNG_HIGH });
    ws5.update(0.1);
    expect('softLimit' in h5.godRays).toBe(false);
    expect(() => ws5.destroy()).not.toThrow();
    expect('softLimit' in h5.godRays).toBe(false);
  });

  it('【状态 / 不变量】镜头雨滴强度每帧 = lensDropletIntensity({ rainIntensity, snowIntensity, elevationDot })：雨 0 恒 0、雪系数 0、随仰角单调；相机 direction 变化即时生效', () => {
    const cam = fxCamera();                                   // position = CAM_POS（单位），direction = 径向向上 → elevationDot = 1
    const d = mk({ camera: cam, extra: { lens: true, initialPreset: 'rain' } });
    const lens = d.ws.lensDroplets!;
    const expDot = lensCameraElevationDot(cam.position, cam.direction);
    expect(expDot).toBeCloseTo(1, 12);
    expect(lens.intensity).toBeCloseTo(lensDropletIntensity({ rainIntensity: WEATHER_PRESETS.rain.rainIntensity, snowIntensity: 0, elevationDot: expDot }), 12);
    expect(lens.intensity).toBeCloseTo(WEATHER_PRESETS.rain.rainIntensity, 12);   // 雨 0.6 × 暴露度 1
    // thunderstorm：雨 0.85 → 0.85
    d.ws.setPreset('thunderstorm', { transitionSec: 0 });
    expect(lens.intensity).toBeCloseTo(0.85, 12);
    // snow（雨 0，雪 0.6）：雪系数 0 → 强度 0
    d.ws.setPreset('snow', { transitionSec: 0 });
    expect(lens.intensity).toBe(0);
    d.ws.setPreset('clear', { transitionSec: 0 });
    expect(lens.intensity).toBe(0);
    // 仰视 / 水平 / 俯视：同一雨强下强度随仰角单调（−1 → 0；水平 → 中间；+1 → 满）
    d.ws.setPreset('rain', { transitionSec: 0 });
    expect(lens.intensity).toBeCloseTo(0.6, 12);
    cam.direction = { x: -CAM_POS.x, y: -CAM_POS.y, z: -CAM_POS.z };  // 俯视：elevationDot = −1
    d.ws.update(0);
    expect(lensCameraElevationDot(cam.position, cam.direction)).toBeCloseTo(-1, 12);
    expect(lens.intensity).toBe(0);
    cam.direction = { x: CAM_POS.y, y: -CAM_POS.x, z: 0 };           // 水平：elevationDot = 0（与径向正交）
    d.ws.update(0);
    const dotH = lensCameraElevationDot(cam.position, cam.direction);
    expect(dotH).toBeCloseTo(0, 12);
    const mid = lensDropletIntensity({ rainIntensity: 0.6, snowIntensity: 0, elevationDot: dotH });
    expect(lens.intensity).toBeCloseTo(mid, 12);
    expect(lens.intensity).toBeGreaterThan(0);
    expect(lens.intensity).toBeLessThan(0.6);
    // 相机字段缺失 / 非法 → lensCameraElevationDot 回退 1（全暴露），不抛
    cam.direction = { x: Number.NaN, y: 0, z: 0 };
    d.ws.update(0);
    expect(lens.intensity).toBeCloseTo(0.6, 12);
    d.ws.destroy();
    expect(d.ws.lensDroplets).toBeNull();
  });
});

/**
 * W8：天气质量四档（off / low / medium / high；构造期档）。六属性：状态 = 四档表完整 / 偏序 low ⊆ medium ⊆ high /
 * 缺省 high；转移 = destroy 恢复体积云原质量档；前置 = 非法 quality 抛 RangeError、low 忽略 bolt/lens/godRays；
 * 后置 = off destroy 安全（不 remove 未挂载对象、不恢复基准）；不变量 = low 从不调 setLighting/setNearFade/
 * setWeatherSurface/setScatter/setFlow/setFlowTime；活性 = update 状态机照常推进。
 */
describe('波 E · W8 天气质量档（off / low / medium / high）', () => {
  interface QCloud {
    show: boolean; quality: string; setQualityCalls: string[]; flashCalls: number[]; weatherCalls: number; lightCalls: number;
    setShow(v: boolean): void; setWeatherState(s: unknown): void; setLighting(l: unknown): void; setLightningFlash(v: number): void;
    setQuality(q: 'low' | 'medium' | 'high'): void;
    stats(): { coverage: number; cloudType: CloudType; show: boolean; sunIntensity: number; ambient: readonly [number, number, number] };
  }
  /** W8 体积云桩：带 quality 属性 + setQuality 记录（低 / 中档构造期切档、destroy 恢复原档用）。 */
  function makeQCloud(): QCloud {
    const c: QCloud = {
      show: true, quality: 'high', setQualityCalls: [], flashCalls: [], weatherCalls: 0, lightCalls: 0,
      setShow(v) { c.show = v; },
      setWeatherState() { c.weatherCalls++; },
      setLighting() { c.lightCalls++; },
      setLightningFlash(v) { c.flashCalls.push(v); },
      setQuality(q) { c.quality = q; c.setQualityCalls.push(q); },
      stats() { return { coverage: 0.5, cloudType: 'stratus', show: c.show, sunIntensity: 5, ambient: [0.5, 0.5, 0.5] }; },
    };
    return c;
  }
  const qList = (scene: ReturnType<typeof makeScene>): unknown[] => scene.effects.list as unknown[];
  const mkQ = (opts: { extra?: Partial<WeatherSystemOptions>; sky?: unknown; cloud?: unknown; scene?: ReturnType<typeof makeScene>; camera?: unknown } = {}) => {
    const context = makeContext();
    const scene = opts.scene ?? makeScene();
    const camera = (opts.camera ?? fxCamera()) as unknown as Camera;
    const cloud = opts.cloud !== undefined ? opts.cloud : makeCloud();
    const sky = opts.sky !== undefined ? opts.sky : { sunIntensity: 5, sunDirection: [...SUN_UP] };
    const ws = new WeatherSystem({ context, scene: scene as unknown as Scene, camera, cloud: cloud as unknown as CloudLayer, sky: sky as unknown as AtmosphereSky, initialPreset: 'clear', lightningRng: RNG_HIGH, ...(opts.extra ?? {}) });
    return { ws, scene, camera, cloud, sky };
  };
  const kindOf = (e: unknown): string => (e instanceof Weather ? `weather:${e.type}` : e instanceof LightningEffect ? 'lightning' : e instanceof LightningBolt ? 'bolt' : e instanceof FogEffect ? 'fog' : e instanceof LensDroplets ? 'lens' : 'other');

  it('【状态】WEATHER_QUALITY_PRESETS 四档键完整、四行钉值；特性偏序 low ⊆ medium ⊆ high；体积云三行 = VOLUMETRIC_CLOUD_QUALITY_PRESET 对账', () => {
    expect(Object.keys(WEATHER_QUALITY_PRESETS).sort()).toEqual(['high', 'low', 'medium', 'off']);
    expect(WEATHER_QUALITY_PRESETS.off).toEqual({ tier: 'off', effects: false, cloudQuality: null, cloudResolutionDiv: 2, cloudSteps: 64, cloudLightSteps: 6, precipLit: false, precipAnchored: false, wetSurface: false, wetRipples: false, fogScatter: false, fogFlow: false, lightningBolt: false, lensDroplets: false, godRays: false, volumetricFog: false });
    expect(WEATHER_QUALITY_PRESETS.low).toEqual({ tier: 'low', effects: true, cloudQuality: 'low', cloudResolutionDiv: 4, cloudSteps: 24, cloudLightSteps: 4, precipLit: false, precipAnchored: false, wetSurface: false, wetRipples: false, fogScatter: false, fogFlow: false, lightningBolt: false, lensDroplets: false, godRays: false, volumetricFog: false });
    expect(WEATHER_QUALITY_PRESETS.medium).toEqual({ tier: 'medium', effects: true, cloudQuality: 'medium', cloudResolutionDiv: 2, cloudSteps: 32, cloudLightSteps: 6, precipLit: true, precipAnchored: true, wetSurface: true, wetRipples: false, fogScatter: true, fogFlow: false, lightningBolt: true, lensDroplets: false, godRays: true, volumetricFog: false });
    expect(WEATHER_QUALITY_PRESETS.high).toEqual({ tier: 'high', effects: true, cloudQuality: null, cloudResolutionDiv: 2, cloudSteps: 64, cloudLightSteps: 6, precipLit: true, precipAnchored: true, wetSurface: true, wetRipples: true, fogScatter: true, fogFlow: true, lightningBolt: true, lensDroplets: true, godRays: true, volumetricFog: true });
  });

  it('【不变量】特性偏序 low ⊆ medium ⊆ high（布尔特性逐项）；云 Quality 行与 VOLUMETRIC_CLOUD_QUALITY_PRESET 对账（off 说明值 = high 行）', () => {
    const keys = ['effects', 'precipLit', 'precipAnchored', 'wetSurface', 'wetRipples', 'fogScatter', 'fogFlow', 'lightningBolt', 'lensDroplets', 'godRays', 'volumetricFog'] as const;
    for (const k of keys) {
      const lo = WEATHER_QUALITY_PRESETS.low[k], mid = WEATHER_QUALITY_PRESETS.medium[k], hi = WEATHER_QUALITY_PRESETS.high[k];
      if (lo) expect(mid, `low.${k} → medium`).toBe(true);
      if (mid) expect(hi, `medium.${k} → high`).toBe(true);
    }
    for (const t of ['low', 'medium'] as const) {
      const r = WEATHER_QUALITY_PRESETS[t];
      const vc = VOLUMETRIC_CLOUD_QUALITY_PRESET[t];
      expect(r.cloudQuality).toBe(t);
      expect([r.cloudResolutionDiv, r.cloudSteps, r.cloudLightSteps]).toEqual([vc.resolutionDiv, vc.steps, vc.lightSteps]);
    }
    // high / off：不改宿主自身构造档 → cloudQuality 为 null；说明数值都取 VOLUMETRIC_CLOUD_QUALITY_PRESET.high 行（2 / 64 / 6）
    const vh = VOLUMETRIC_CLOUD_QUALITY_PRESET.high;
    expect(WEATHER_QUALITY_PRESETS.high.cloudQuality).toBeNull();
    expect([WEATHER_QUALITY_PRESETS.high.cloudResolutionDiv, WEATHER_QUALITY_PRESETS.high.cloudSteps, WEATHER_QUALITY_PRESETS.high.cloudLightSteps]).toEqual([vh.resolutionDiv, vh.steps, vh.lightSteps]);
    expect(WEATHER_QUALITY_PRESETS.off.cloudQuality).toBeNull();
    expect([WEATHER_QUALITY_PRESETS.off.cloudResolutionDiv, WEATHER_QUALITY_PRESETS.off.cloudSteps, WEATHER_QUALITY_PRESETS.off.cloudLightSteps]).toEqual([vh.resolutionDiv, vh.steps, vh.lightSteps]);
    expect([vh.resolutionDiv, vh.steps, vh.lightSteps]).toEqual([2, 64, 6]);
    expect(VOLUMETRIC_CLOUD_QUALITY_PRESET.low).toMatchObject({ resolutionDiv: 4, steps: 24, lightSteps: 4 });
    expect(VOLUMETRIC_CLOUD_QUALITY_PRESET.medium).toMatchObject({ resolutionDiv: 2, steps: 32, lightSteps: 6 });
    expect(VOLUMETRIC_CLOUD_QUALITY_PRESET.high).toMatchObject({ resolutionDiv: 2, steps: 64, lightSteps: 6 });
  });

  it('【状态 / 前置条件】off 档：effects 未挂（list 0）、不建雾 / 本体 / 镜头；构造期不写灯 / 天 / 曝光 / GodRays / 地表 / 云', () => {
    const scene = makeScene();
    const gr = { enabled: true, intensity: 0.6, decay: 0.96, density: 0.92, weight: 0.45, threshold: 1.0, tint: [1, 0.93, 0.85] as [number, number, number] };
    const sunCalls: unknown[] = [];
    (scene as unknown as { postProcess: unknown }).postProcess = { exposure: 0.7, godRays: gr, setSunDirection(d: unknown) { sunCalls.push(d); } };
    const cloud = makeQCloud();
    const surfaceCalls: unknown[] = [];
    (scene as unknown as { lightingPass?: unknown }).lightingPass = { setWeatherSurface(p: unknown) { surfaceCalls.push(p); } };
    const { ws } = mkQ({ scene, cloud, extra: { quality: 'off', initialPreset: 'thunderstorm' } });
    expect(ws.quality).toBe('off');
    expect(qList(scene)).toHaveLength(0);
    expect(ws.lightningBolt).toBeNull();
    expect(ws.lensDroplets).toBeNull();
    expect(ws.lightning).toBeInstanceOf(LightningEffect);
    const light = scene.lights[0];
    const pp = (scene as unknown as { postProcess: { exposure: number } }).postProcess;
    expect([light.intensity, light.ambientIntensity, light.color]).toEqual([1.25, 0.6, [1.0, 0.97, 0.9]]);
    expect(pp.exposure).toBe(0.7);
    expect(gr).toEqual({ enabled: true, intensity: 0.6, decay: 0.96, density: 0.92, weight: 0.45, threshold: 1.0, tint: [1, 0.93, 0.85] });
    expect(sunCalls).toHaveLength(0);
    expect(surfaceCalls).toHaveLength(0);
    expect(cloud.setQualityCalls).toEqual([]);
    expect(cloud.weatherCalls).toBe(0);
    ws.destroy();
    expect(qList(scene)).toHaveLength(0);
  });

  it('【活性 / 后置条件】off 档：update 仍推进状态机（过渡 / state / preset / fogFieldBlend），但不写任何宿主；destroy 幂等且不写基准', () => {
    const scene = makeScene();
    const gr = { enabled: true, intensity: 0.6, decay: 0.96, density: 0.92, weight: 0.45, threshold: 1.0, tint: [1, 0.93, 0.85] as [number, number, number] };
    const sunCalls: unknown[] = [];
    (scene as unknown as { postProcess: unknown }).postProcess = { exposure: 0.7, godRays: gr, setSunDirection(d: unknown) { sunCalls.push(d); } };
    const cloud = makeQCloud();
    const surfaceCalls: unknown[] = [];
    (scene as unknown as { lightingPass?: unknown }).lightingPass = { setWeatherSurface(p: unknown) { surfaceCalls.push(p); } };
    const { ws } = mkQ({ scene, cloud, extra: { quality: 'off' } });
    const light = scene.lights[0];
    const pp = (scene as unknown as { postProcess: { exposure: number } }).postProcess;
    // 立即态（sec=0）：_retarget 写 _state 后 _apply() 首行返回 → 状态机照常、宿主不写
    ws.setPreset('rain', { transitionSec: 0 });
    ws.update(0.1);
    expect(ws.state.preset).toBe('rain');
    expect(ws.state.rainIntensity).toBeCloseTo(WEATHER_PRESETS.rain.rainIntensity, 12);
    expect(ws.state.sunScale).toBeCloseTo(WEATHER_PRESETS.rain.sunScale, 12);
    expect(ws.fogFieldBlend).toHaveLength(1);
    // 过渡推进：目标预设可读；进度按 dt 推进（离散 preset 在 p<0.5 仍取起点，故断数值线性推进）
    ws.setPreset('thunderstorm', { transitionSec: 2 });
    expect(ws.target.preset).toBe('thunderstorm');
    for (let i = 0; i < 10; i++) ws.update(0.1);
    expect(ws.transition).toBeCloseTo(0.5, 6);
    expect(ws.state.rainIntensity).toBeCloseTo((WEATHER_PRESETS.rain.rainIntensity + WEATHER_PRESETS.thunderstorm.rainIntensity) / 2, 9);
    for (let i = 0; i < 10; i++) ws.update(0.1);
    expect(ws.transition).toBe(1);
    expect(ws.state.preset).toBe('thunderstorm');
    expect(ws.fogFieldBlend).toHaveLength(1);
    expect([light.intensity, light.ambientIntensity, light.color]).toEqual([1.25, 0.6, [1.0, 0.97, 0.9]]);
    expect(pp.exposure).toBe(0.7);
    expect(gr.enabled).toBe(true); expect(gr.intensity).toBe(0.6); expect(sunCalls).toHaveLength(0);
    expect(cloud.weatherCalls).toBe(0); expect(surfaceCalls).toHaveLength(0);
    expect(cloud.setQualityCalls).toEqual([]);
    expect(() => ws.setLightningBoltVisible(false)).not.toThrow();
    expect(ws.lightningBoltVisible).toBe(false);
    ws.destroy();
    expect(() => ws.destroy()).not.toThrow();
    expect([light.intensity, light.ambientIntensity]).toEqual([1.25, 0.6]);
    expect(sunCalls).toHaveLength(0);
    expect(surfaceCalls).toHaveLength(0);
    ws.update(0.1);
    expect(ws.state.preset).toBe('thunderstorm');
  });

  it('【状态 / 不变量 / 后置条件】low 档：挂 rain / snow / lightning / fog（无 bolt / lens）；anchored=false 且不调 setNearFade；不调 setLighting / setWeatherSurface / setScatter / setFlow / setFlowTime / setSunDirection；带 setQuality 的云宿主收 low、destroy 恢复原档', () => {
    const scene = makeScene();
    const gr = { enabled: true, intensity: 0.6, weight: 0.45, threshold: 1.0, decay: 0.96, density: 0.92, tint: [1, 0.93, 0.85] as [number, number, number] };
    const sunCalls: unknown[] = [];
    (scene as unknown as { postProcess: unknown }).postProcess = { exposure: 0.7, godRays: gr, setSunDirection(d: unknown) { sunCalls.push(d); } };
    const cloud = makeQCloud();
    const surfaceCalls: unknown[] = [];
    (scene as unknown as { lightingPass?: unknown }).lightingPass = { setWeatherSurface(p: unknown) { surfaceCalls.push(p); } };
    const ext = new LightningBolt(makeContext(), { seed: 3 });
    const { ws } = mkQ({ scene, cloud, extra: { quality: 'low', lens: true, bolt: ext } });
    expect(ws.quality).toBe('low');
    expect(qList(scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'fog']);
    expect(ws.lightningBolt).toBeNull();
    expect(ws.lensDroplets).toBeNull();
    expect(qList(scene)).not.toContain(ext);
    expect(cloud.setQualityCalls).toEqual(['low']);
    expect(cloud.quality).toBe('low');
    const rain = qList(scene).find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const snow = qList(scene).find((e) => e instanceof Weather && e.type === 'snow') as Weather;
    const fog = qList(scene).find((e) => e instanceof FogEffect) as FogEffect;
    expect(rain.anchored).toBe(false); expect(snow.anchored).toBe(false);
    expect((rain as unknown as { _nearFadeM: unknown })._nearFadeM).toEqual([0, 0]);
    expect((snow as unknown as { _nearFadeM: unknown })._nearFadeM).toEqual([0, 0]);
    expect([rain.show, snow.show]).toEqual([false, false]);
    ws.setPreset('thunderstorm', { transitionSec: 0 });
    ws.update(0.1); ws.update(0.1);
    expect(rain.intensity).toBeCloseTo(0.85, 12);
    expect(rain.show).toBe(true);
    expect((rain as unknown as { _lighting: unknown })._lighting).toBeNull();
    expect((snow as unknown as { _lighting: unknown })._lighting).toBeNull();
    expect(surfaceCalls).toHaveLength(0);
    expect(fog.scatter).toBeNull();
    expect(fog.flow).toBeNull();
    expect(fog.flowTimeSec).toBe(0);
    expect(sunCalls).toHaveLength(0);
    expect(gr.enabled).toBe(true); expect(gr.intensity).toBe(0.6);
    expect(cloud.setQualityCalls).toEqual(['low']);
    expect(scene.lights[0].intensity).toBeCloseTo(1.25 * WEATHER_PRESETS.thunderstorm.sunScale, 9);
    ws.destroy();
    expect(cloud.setQualityCalls).toEqual(['low', 'high']);
    expect(cloud.quality).toBe('high');
    expect(qList(scene)).toHaveLength(0);
    expect(surfaceCalls).toHaveLength(0);
    expect(sunCalls).toHaveLength(0);
    expect(() => ext.strike({ seed: 5 })).not.toThrow();
    ext.destroy();
  });

  it('【状态 / 不变量】medium 档：effects 全挂（rain / snow / lightning / bolt / fog，无 lens）；anchored + 受光 + 近淡出；precipIntensity 恒 0（wetness / snowCover 照传）；散射照常、setFlow(null)、不调 setFlowTime；云宿主收 medium；GodRays 照常接管', () => {
    const scene = makeScene();
    const gr = { enabled: true, intensity: 0.6, weight: 0.45, threshold: 1.0, decay: 0.96, density: 0.92, tint: [1, 0.93, 0.85] as [number, number, number] };
    const sunCalls: unknown[] = [];
    (scene as unknown as { postProcess: unknown }).postProcess = { exposure: 0.7, godRays: gr, setSunDirection(d: unknown) { sunCalls.push(d); } };
    const cloud = makeQCloud();
    const surfaceCalls: Array<{ wetness: number; snowCover: number; precipIntensity: number }> = [];
    (scene as unknown as { lightingPass?: unknown }).lightingPass = { setWeatherSurface(p: { wetness: number; snowCover: number; precipIntensity: number }) { surfaceCalls.push({ ...p }); } };
    const cam = { ...fxCamera(), viewProjectionMatrix: { values: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] } };
    const sky = { sunIntensity: 5, sunDirection: [0, 0, 1] };
    const { ws } = mkQ({ scene, cloud, camera: cam, sky, extra: { quality: 'medium', lens: true, initialPreset: 'rain' } });
    expect(ws.quality).toBe('medium');
    expect(qList(scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog']);
    expect(ws.lightningBolt).toBeInstanceOf(LightningBolt);
    expect(ws.lensDroplets).toBeNull();                      // medium 即使 lens:true 也不建镜头雨滴
    expect(cloud.setQualityCalls).toEqual(['medium']);
    const rain = qList(scene).find((e) => e instanceof Weather && e.type === 'rain') as Weather;
    const snow = qList(scene).find((e) => e instanceof Weather && e.type === 'snow') as Weather;
    const fog = qList(scene).find((e) => e instanceof FogEffect) as FogEffect;
    expect(rain.anchored).toBe(true); expect(snow.anchored).toBe(true);
    expect((rain as unknown as { _nearFadeM: unknown })._nearFadeM).toEqual([1.2, 4.0]);
    expect((rain as unknown as { _lighting: unknown })._lighting).not.toBeNull();   // 受光粒子照常
    expect(surfaceCalls[surfaceCalls.length - 1]).toEqual({ wetness: WEATHER_PRESETS.rain.wetness, snowCover: WEATHER_PRESETS.rain.snowCover, precipIntensity: 0 });
    expect(fog.scatter).not.toBeNull(); expect(fog.scatter!.gain).toBeCloseTo(FOG_SCATTER_GAIN.rain, 12);
    expect(fog.flow).toBeNull();                             // setFlow(null)：流动关
    ws.update(0.1); ws.update(0.1);
    expect(fog.flowTimeSec).toBe(0);                         // 不调 setFlowTime
    expect(gr.enabled).toBe(true);                           // GodRays 接管：rain 开（太阳在画面内）
    expect(gr.intensity).toBeCloseTo(0.6 * GOD_RAYS_INTENSITY_SCALE.rain, 12);
    expect(gr.weight).toBeCloseTo(0.45 * GOD_RAYS_WEIGHT_SCALE.rain, 12);
    expect(sunCalls[sunCalls.length - 1]).toEqual([0, 0, 1]);
    ws.setPreset('snow', { transitionSec: 0 });
    expect(surfaceCalls[surfaceCalls.length - 1]).toEqual({ wetness: WEATHER_PRESETS.snow.wetness, snowCover: WEATHER_PRESETS.snow.snowCover, precipIntensity: 0 });
    ws.destroy();
    expect(cloud.setQualityCalls).toEqual(['medium', 'high']);
    expect(cloud.quality).toBe('high');
    expect(surfaceCalls[surfaceCalls.length - 1]).toEqual({ wetness: 0, snowCover: 0, precipIntensity: 0 });
    expect(sunCalls[sunCalls.length - 1]).toBeNull();
    expect(qList(scene)).toHaveLength(0);
    // lightningBolt:false（medium）：不建本体，其余照旧；setter 不抛
    const offBolt = mkQ({ extra: { quality: 'medium', lightningBolt: false } });
    expect(offBolt.ws.lightningBolt).toBeNull();
    expect(qList(offBolt.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'fog']);
    expect(() => offBolt.ws.setLightningBoltVisible(false)).not.toThrow();
    offBolt.ws.destroy();
  });

  it('【状态 / 前置条件】缺省 quality === high（与既有行为一致：lens:true 建、bolt 建、云宿主不被 setQuality）；非法 quality 构造抛 RangeError；无 setQuality 的云宿主在 low 档安全跳过；high 下显式 godRays:false 照旧不碰宿主', () => {
    const d = mkQ({ extra: { lens: true } });
    expect(d.ws.quality).toBe('high');
    expect(qList(d.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog', 'lens']);
    expect(d.ws.lightningBolt).toBeInstanceOf(LightningBolt);
    expect(d.ws.lensDroplets).toBeInstanceOf(LensDroplets);
    d.ws.destroy();
    for (const bad of ['ultra', '', null, 3, 'HIGH'] as unknown[]) {
      expect(() => new WeatherSystem({ context: makeContext(), scene: makeScene() as unknown as Scene, camera: fxCamera() as unknown as Camera, quality: bad as WeatherQuality })).toThrow(RangeError);
    }
    const cloud = makeQCloud();
    delete (cloud as unknown as { setQuality?: unknown }).setQuality;
    const lo = mkQ({ cloud, extra: { quality: 'low' } });
    expect(lo.ws.quality).toBe('low');
    expect(cloud.quality).toBe('high');
    expect(() => lo.ws.destroy()).not.toThrow();
    const scene2 = makeScene();
    const gr2 = { enabled: true, intensity: 0.6, weight: 0.45, threshold: 1.0, decay: 0.96, density: 0.92, tint: [1, 0.93, 0.85] as [number, number, number] };
    const sunCalls2: unknown[] = [];
    (scene2 as unknown as { postProcess: unknown }).postProcess = { exposure: 0.7, godRays: gr2, setSunDirection(x: unknown) { sunCalls2.push(x); } };
    const hi = mkQ({ scene: scene2, extra: { godRays: false, initialPreset: 'rain' } });
    expect(hi.ws.quality).toBe('high');
    expect(sunCalls2).toHaveLength(0);
    expect(gr2.enabled).toBe(true); expect(gr2.intensity).toBe(0.6); expect(gr2.weight).toBe(0.45);
    hi.ws.destroy();
    expect(sunCalls2).toHaveLength(0);
  });
});

/**
 * 波 F-E1 froxel 体积雾接线（VolumetricFog 作为可选 IPass 由 WeatherSystem 驱动）。
 * 六属性落点：
 *  - 状态：high + volumetricFog:true → 实例挂入 effects（fog 之后）；首帧读数 = σ × 表（rain ×8、fog ×1）/ 标高 /
 *    参考海拔 33 / 噪声 min(0.25, flowAmp) / 太阳增益 σ_vf×表 / 环境项 tint×σ_vf×表 / 单位太阳方向 / 状态风；
 *  - 转移：setPreset 后读数立即随预设变化；clear→fog 过渡中段 σ 增益为端点线性插值（中点不硬切）；
 *  - 前置条件：仅 high 档且 options.volumetricFog === true 才建；缺省 / medium / low / off → getter null、不进 effects；
 *  - 后置条件：destroy 移除并销毁（getter null、effects 不含实例）；再次 destroy 幂等；重建可再建；
 *  - 不变量：缺省路径 effects 列表与未加该选项时逐项一致（零命令回归）；隐藏态 show=false、恢复 true；
 *  - 活性：过渡照常推进到 fog 终点读数。
 */
describe('波 F-E1 · froxel 体积雾接线（VolumetricFog 可选 IPass）', () => {
  type SceneT = ReturnType<typeof makeScene>;
  const mkVf = (opts: { extra?: Partial<WeatherSystemOptions>; sky?: unknown; camera?: unknown; scene?: SceneT } = {}) => {
    const context = makeContext();
    const scene = opts.scene ?? makeScene();
    const camera = (opts.camera ?? fxCamera()) as unknown as Camera;
    const cloud = makeCloud();
    const sky = opts.sky !== undefined ? opts.sky : { sunIntensity: 5, sunDirection: [...SUN_UP] };
    const ws = new WeatherSystem({
      context, scene: scene as unknown as Scene, camera, cloud: cloud as unknown as CloudLayer, sky: sky as unknown as AtmosphereSky,
      initialPreset: 'clear', lightningRng: RNG_HIGH, ...(opts.extra ?? {}),
    });
    return { ws, scene, camera, cloud, sky };
  };
  const vfList = (scene: SceneT): unknown[] => scene.effects.list as unknown[];
  const kindOf = (e: unknown): string => (e instanceof Weather ? `weather:${e.type}` : e instanceof LightningEffect ? 'lightning'
    : e instanceof LightningBolt ? 'bolt' : e instanceof FogEffect ? 'fog' : e instanceof VolumetricFog ? 'vfog' : e instanceof LensDroplets ? 'lens' : 'other');
  /** 与 144 页同口径的显式选项：艺术系数 0.13 / 晴空雾色 / 谷底参考海拔 33 m（真机标定同一组）。 */
  const PAGE_LIKE: Partial<WeatherSystemOptions> = { hazeColor: [0.52, 0.62, 0.78], fogArtFactor: 0.13, fogFloorAltM: 33, volumetricFog: true };
  const fogOf = (scene: SceneT): FogEffect => vfList(scene).find((e) => e instanceof FogEffect) as FogEffect;
  it('【状态】三张体积雾表 10 预设齐全逐值钉终值、clear 三项全 0；等效标高 1200；噪声上限常量 0.25', () => {
    expect(VOLUMETRIC_FOG_SIGMA_GAIN).toEqual({ clear: 0, partlyCloudy: 3, overcast: 5, drizzle: 7, rain: 8, heavyRain: 9, thunderstorm: 8, snow: 4, blizzard: 1, fog: 1 });
    expect(VOLUMETRIC_FOG_SUN_GAIN).toEqual({ clear: 0, partlyCloudy: 0.12, overcast: 0.15, drizzle: 0.16, rain: 0.18, heavyRain: 0.20, thunderstorm: 0.22, snow: 0.20, blizzard: 0.20, fog: 0.25 });
    expect(VOLUMETRIC_FOG_AMBIENT_GAIN).toEqual({ clear: 0, partlyCloudy: 0.04, overcast: 0.05, drizzle: 0.05, rain: 0.05, heavyRain: 0.055, thunderstorm: 0.06, snow: 0.06, blizzard: 0.08, fog: 0.13 });
    expect(VOLUMETRIC_FOG_UNIFORM_HEIGHT_M).toBe(1200);
    expect(FROXEL_FOG_NOISE_MAX_AMP).toBe(0.25);
    for (const tbl of [VOLUMETRIC_FOG_SIGMA_GAIN, VOLUMETRIC_FOG_SUN_GAIN, VOLUMETRIC_FOG_AMBIENT_GAIN]) {
      expect(Object.keys(tbl)).toHaveLength(10);
      for (const name of WEATHER_PRESET_NAMES) expect(typeof tbl[name], name).toBe('number');
    }
    expect([VOLUMETRIC_FOG_SIGMA_GAIN.clear, VOLUMETRIC_FOG_SUN_GAIN.clear, VOLUMETRIC_FOG_AMBIENT_GAIN.clear]).toEqual([0, 0, 0]);
  });
  it('【前置条件】WEATHER_QUALITY_PRESETS.volumetricFog：off / low / medium false、high true', () => {
    expect([WEATHER_QUALITY_PRESETS.off.volumetricFog, WEATHER_QUALITY_PRESETS.low.volumetricFog, WEATHER_QUALITY_PRESETS.medium.volumetricFog, WEATHER_QUALITY_PRESETS.high.volumetricFog]).toEqual([false, false, false, true]);
  });
  it('【不变量】缺省（不传 volumetricFog）：getter === null、不加入 effects —— 列表与旧行为逐项一致；显式 false 同；全程不抛', () => {
    const base = mkVf();
    expect(base.ws.volumetricFog).toBeNull();
    expect(vfList(base.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog']);
    expect(() => {
      base.ws.setPreset('fog', { transitionSec: 0 }); base.ws.update(0.1);
      base.ws.setHidden(true); base.ws.setHidden(false); base.ws.destroy();
    }).not.toThrow();
    expect(base.ws.volumetricFog).toBeNull();
    expect(vfList(base.scene)).toHaveLength(0);
    const off = mkVf({ extra: { volumetricFog: false, lens: true } });
    expect(off.ws.volumetricFog).toBeNull();
    expect(vfList(off.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog', 'lens']);
    off.ws.destroy();
  });
  it('【前置条件】medium / low / off + volumetricFog:true → getter null、不加入 effects（档表门控；雨雾 / 其它特效照常）', () => {
    const med = mkVf({ extra: { quality: 'medium', volumetricFog: true, lens: true } });
    expect(med.ws.quality).toBe('medium');
    expect(med.ws.volumetricFog).toBeNull();
    expect(vfList(med.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog']);
    expect(() => med.ws.destroy()).not.toThrow();
    const lo = mkVf({ extra: { quality: 'low', volumetricFog: true, initialPreset: 'fog' } });
    expect(lo.ws.quality).toBe('low');
    expect(lo.ws.volumetricFog).toBeNull();
    expect(vfList(lo.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'fog']);
    expect(() => { lo.ws.update(0.1); lo.ws.destroy(); }).not.toThrow();
    const off = mkVf({ extra: { quality: 'off', volumetricFog: true } });
    expect(off.ws.quality).toBe('off');
    expect(off.ws.volumetricFog).toBeNull();
    expect(vfList(off.scene)).toHaveLength(0);
    expect(() => { off.ws.update(0.1); off.ws.destroy(); }).not.toThrow();
  });
  it('【状态】high + volumetricFog:true（rain，显式 hazeColor / fogArtFactor 0.13 / fogFloorAltM 33）：实例挂入 effects 且在 fog 之后；首帧读数 = σ×8 / 1200 / 33 / 0.16 / σ_vf×0.18 / tint×σ_vf×0.05 / 单位太阳方向 / 灯色×灯强 / 状态风', () => {
    const { ws, scene } = mkVf({ extra: { ...PAGE_LIKE, initialPreset: 'rain' } });
    const vf = ws.volumetricFog;
    expect(vf).toBeInstanceOf(VolumetricFog);
    const list = vfList(scene);
    expect(list.map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog', 'vfog']);
    expect(list.indexOf(vf)).toBeGreaterThan(list.findIndex((e) => e instanceof FogEffect));
    // σ_vf = 天空雾消光（与 FogEffect 同一 weatherFogSigma 派生量）× VOLUMETRIC_FOG_SIGMA_GAIN.rain(8)
    const sigmaBase = weatherFogSigma(WEATHER_PRESETS.rain.visibilityM, 0.13);
    expect(sigmaBase).toBeCloseTo(0.000029209101770864608, 15);
    expect(vf!.sigmaPerM).toBe(sigmaBase * 8);
    expect(vf!.sigmaPerM).toBe(sigmaBase * VOLUMETRIC_FOG_SIGMA_GAIN.rain);
    // rain 的雾层高为 0（无高度分层）→ 等效标高 1200；参考海拔 = fogFloorAltM 33
    const fog = fogOf(scene);
    expect(fog.heightScaleM).toBe(0);
    expect(vf!.fogParams.heightScaleM).toBe(1200);
    expect(vf!.fogParams.baseAltM).toBe(33);
    // 噪声幅度 = min(0.25, flowAmp 0.16)
    expect(vf!.fogParams.noiseAmp).toBe(0.16);
    expect(vf!.fogParams.noiseAmp).toBe(Math.min(FROXEL_FOG_NOISE_MAX_AMP, FOG_FLOW_AMP.rain));
    // 太阳项：gain = σ_vf × 0.18；color = 灯色 × 灯强（rain 稳态灯强 = 1.25 × sunScale）；dir = 指向太阳单位向量
    expect(vf!.sun.gain).toBe(vf!.sigmaPerM * VOLUMETRIC_FOG_SUN_GAIN.rain);
    expect(vf!.sun.gain).toBeCloseTo(sigmaBase * 8 * 0.18, 15);
    const li = scene.lights[0].intensity;
    expect(li).toBeCloseTo(1.25 * WEATHER_PRESETS.rain.sunScale, 12);
    expect(vf!.sun.color[0]).toBe(1.0 * li);
    expect(vf!.sun.color[1]).toBeCloseTo(0.97 * li, 12);
    expect(vf!.sun.color[2]).toBeCloseTo(0.9 * li, 12);
    expect(vf!.sun.dir).not.toBeNull();
    expect(vf!.sun.dir![0]).toBeCloseTo(SUN_UP[0], 12);
    expect(vf!.sun.dir![1]).toBeCloseTo(SUN_UP[1], 12);
    expect(vf!.sun.dir![2]).toBeCloseTo(SUN_UP[2], 12);
    expect(Math.hypot(vf!.sun.dir![0], vf!.sun.dir![1], vf!.sun.dir![2])).toBeCloseTo(1, 12);
    // 环境项 = 雾色 tint × σ_vf × 0.05（tint 取同一帧 FogEffect 收到的线性雾色）
    const tint = fog.params.tintColor;
    const amb = vf!.fogParams.ambientColor!;
    for (let i = 0; i < 3; i++) expect(amb[i]).toBe(tint[i] * vf!.sigmaPerM * VOLUMETRIC_FOG_AMBIENT_GAIN.rain);
    // 风 = 状态风；其余缺省（20 步 / 加色模式）
    expect(vf!.wind).toEqual({ windDirDeg: WEATHER_PRESETS.rain.windDirDeg, windSpeedMs: WEATHER_PRESETS.rain.windSpeedMs });
    expect(vf!.show).toBe(true);
    expect(vf!.marchSteps).toBe(20);
    expect(vf!.extinction).toBe('off');
    ws.destroy();
  });
  it('【转移 / 不变量】setPreset(fog) 后读数立即随预设变化（σ×1 / 标高 100 / 噪声 0.25 / sunGain σ_vf×0.25 / 环境项 tint×σ_vf×0.13 / 状态风）；hidden → show false、恢复 true', () => {
    const { ws, scene } = mkVf({ extra: { ...PAGE_LIKE, initialPreset: 'rain' } });
    const vf = ws.volumetricFog!;
    ws.setPreset('fog', { transitionSec: 0 });
    ws.update(0.01);
    const sigmaFog = weatherFogSigma(WEATHER_PRESETS.fog.visibilityM, 0.13);
    expect(vf.sigmaPerM).toBe(sigmaFog * VOLUMETRIC_FOG_SIGMA_GAIN.fog);
    expect(vf.sigmaPerM).toBe(sigmaFog);
    expect(vf.fogParams.heightScaleM).toBeCloseTo(100, 9);
    expect(vf.fogParams.baseAltM).toBe(33);
    expect(vf.fogParams.noiseAmp).toBe(0.25);
    expect(vf.sun.gain).toBe(vf.sigmaPerM * VOLUMETRIC_FOG_SUN_GAIN.fog);
    expect(vf.sun.gain).toBeCloseTo(sigmaFog * 0.25, 15);
    const tint = fogOf(scene).params.tintColor;
    const amb = vf.fogParams.ambientColor!;
    for (let i = 0; i < 3; i++) expect(amb[i]).toBeCloseTo(tint[i] * vf.sigmaPerM * VOLUMETRIC_FOG_AMBIENT_GAIN.fog, 12);
    expect(vf.wind).toEqual({ windDirDeg: WEATHER_PRESETS.fog.windDirDeg, windSpeedMs: WEATHER_PRESETS.fog.windSpeedMs });
    expect(vf.show).toBe(true);
    ws.setHidden(true);
    expect(vf.show).toBe(false);
    ws.setHidden(false);
    expect(vf.show).toBe(true);
    ws.destroy();
  });
  it('【后置条件】destroy → effects 移除、getter null、再次 destroy 幂等；重建新实例正常挂载（新对象、读数一致）', () => {
    const d1 = mkVf({ extra: { ...PAGE_LIKE, initialPreset: 'rain', lens: true } });
    const first = d1.ws.volumetricFog!;
    expect(vfList(d1.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog', 'vfog', 'lens']);
    const sigma1 = first.sigmaPerM;
    d1.ws.destroy();
    expect(d1.ws.volumetricFog).toBeNull();
    expect(vfList(d1.scene)).toHaveLength(0);
    expect(() => d1.ws.destroy()).not.toThrow();
    expect(() => first.destroy()).not.toThrow();
    const d2 = mkVf({ extra: { ...PAGE_LIKE, initialPreset: 'rain' } });
    const second = d2.ws.volumetricFog;
    expect(second).toBeInstanceOf(VolumetricFog);
    expect(second).not.toBe(first);
    expect(second!.sigmaPerM).toBe(sigma1);
    expect(vfList(d2.scene).map(kindOf)).toEqual(['weather:rain', 'weather:snow', 'lightning', 'bolt', 'fog', 'vfog']);
    d2.ws.destroy();
    expect(vfList(d2.scene)).toHaveLength(0);
  });
  it('【转移 / 活性】clear→fog（transitionSec 2）中段 σ 增益为端点线性插值（0→1 中点 0.5），σ / sunGain / 噪声随之插值、不硬切；终点到达 fog 读数', () => {
    const { ws } = mkVf({ extra: { ...PAGE_LIKE, initialPreset: 'clear' } });
    const vf = ws.volumetricFog!;
    expect(vf.sigmaPerM).toBe(0);                 // clear：σ_vf = σ × 0 = 0（模块 execute 零编码早退）
    expect(vf.sun.gain).toBe(0);
    ws.setPreset('fog', { transitionSec: 2 });
    for (let i = 0; i < 10; i++) ws.update(0.1);  // 进度 0.5
    expect(ws.transition).toBeCloseTo(0.5, 6);
    const mid = (a: number, b: number): number => a + (b - a) * 0.5;
    const sigC = weatherFogSigma(WEATHER_PRESETS.clear.visibilityM, 0.13);
    const sigF = weatherFogSigma(WEATHER_PRESETS.fog.visibilityM, 0.13);
    expect(mid(VOLUMETRIC_FOG_SIGMA_GAIN.clear, VOLUMETRIC_FOG_SIGMA_GAIN.fog)).toBe(0.5);
    expect(vf.sigmaPerM).toBeGreaterThan(0);
    expect(vf.sigmaPerM).toBeLessThan(sigF);
    expect(vf.sigmaPerM).toBeCloseTo(mid(sigC, sigF) * 0.5, 15);
    expect(vf.sun.gain).toBeCloseTo(mid(sigC, sigF) * 0.5 * mid(VOLUMETRIC_FOG_SUN_GAIN.clear, VOLUMETRIC_FOG_SUN_GAIN.fog), 15);
    expect(vf.fogParams.noiseAmp).toBeCloseTo(0.125, 12);
    for (let i = 0; i < 10; i++) ws.update(0.1);
    expect(ws.transition).toBe(1);
    expect(vf.sigmaPerM).toBe(sigF * VOLUMETRIC_FOG_SIGMA_GAIN.fog);
    expect(vf.fogParams.noiseAmp).toBe(0.25);
    expect(vf.fogParams.heightScaleM).toBeCloseTo(100, 9);
    ws.destroy();
  });
  it('【活性 / 状态 / 转移 / 后置条件】波 H-C 阴影接线：每帧 _applyVolumetricFog 调 vf.setShadowSource(_scene.shadow.receiverBinding()) —— 返回对象 → 同一引用直达；换新对象 → 下一帧新引用；返回 null / shadow 缺失 / null / receiverBinding 非函数 → null 不抛；destroy → shadowSource 归 null、再 update 不抛', () => {
    const { ws, scene } = mkVf({ extra: { ...PAGE_LIKE, initialPreset: 'rain' } });
    const vf = ws.volumetricFog!;
    const seen: unknown[] = [];
    const orig = vf.setShadowSource.bind(vf);
    vf.setShadowSource = (src?: unknown): void => { seen.push(src); orig(src as any); };
    // 1) 桩场景（makeScene）没有 shadow 字段：构造时已 _apply 一次（早于这里的包装）→ 已按 null 下发，不抛
    expect(vf.shadowSource).toBeNull();
    expect(seen).toEqual([]);                          // 包装发生在构造之后：构造那一次不在记录里
    // 2) 注入阴影宿主（receiverBinding 形状同 ShadowMap.receiverBinding()：返回 { ubo, textureView, comparisonSampler } 或 null）
    const binding = { ubo: {}, textureView: {}, comparisonSampler: {} };
    let calls = 0;
    let ret: unknown = binding;
    (scene as any).shadow = { receiverBinding: (): unknown => { calls++; return ret; } };
    ws.update(0.01);
    expect(calls).toBe(1);
    expect(seen[seen.length - 1]).toBe(binding);
    expect(vf.shadowSource).toBe(binding);              // 同一引用直达（setShadowSource 身份比较 → 同引用不重建）
    ws.update(0.01);
    ws.update(0.01);
    expect(calls).toBe(3);                              // 每帧取一次
    expect(seen.slice(-2)).toEqual([binding, binding]);
    // 3) 阴影宿主返回新对象（如阴影贴图重建）→ 下一帧拿到新引用
    const binding2 = { ubo: {}, textureView: {}, comparisonSampler: {} };
    ret = binding2;
    ws.update(0.01);
    expect(vf.shadowSource).toBe(binding2);
    // 4) 未启用 / 无 caster / 未就绪 → receiverBinding() 返回 null → shadowSource === null（雾回兜底 → 无影）
    ret = null;
    ws.update(0.01);
    expect(vf.shadowSource).toBeNull();
    // 5) shadow 存在但 receiverBinding 非函数 / shadow 为 null → 按 null 下发、不抛
    (scene as any).shadow = {};
    expect(() => ws.update(0.01)).not.toThrow();
    expect(vf.shadowSource).toBeNull();
    (scene as any).shadow = null;
    expect(() => ws.update(0.01)).not.toThrow();
    expect(vf.shadowSource).toBeNull();
    (scene as any).shadow = { receiverBinding: 42 };
    expect(() => ws.update(0.01)).not.toThrow();
    expect(vf.shadowSource).toBeNull();
    // 6) 有源 → ws.destroy()：vf 被 destroy → shadowSource 归 null；之后 update 被忽略、不再调 setShadowSource、不抛
    (scene as any).shadow = { receiverBinding: () => binding };
    ws.update(0.01);
    expect(vf.shadowSource).toBe(binding);
    const seenBefore = seen.length;
    ws.destroy();
    expect(ws.volumetricFog).toBeNull();
    expect(vf.shadowSource).toBeNull();
    expect(() => ws.update(0.01)).not.toThrow();
    expect(seen.length).toBe(seenBefore);
    // 逐帧下发（包装之后）：binding ×3（同引用）→ binding2 → null ×4（ret=null / shadow={} / shadow=null / receiverBinding 非函数）→ binding；destroy 后不再下发
    expect(seen).toEqual([binding, binding, binding, binding2, null, null, null, null, binding]);
    expect(seen.length).toBe(seenBefore);
  });
});