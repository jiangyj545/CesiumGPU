import { beforeAll, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { CLOUD_SHAPE_NOISE_SIZE, createCloudNoise } from '../../src/effect/CloudNoise';
import {
  VOLUMETRIC_CLOUD_QUALITY_PRESET,
  VC_CALIBRATION,
  VC_COVERAGE_THRESHOLD_KEYS,
  VolumetricClouds,
  VC_SHADOW_STRENGTH,
  cloudShadowStrength,
  cloudTypeProfile,
  coverageThreshold,
  deckWeight,
  lerpCloudTypeProfile,
} from '../../src/effect/VolumetricClouds';
import type { CloudType, VolumetricCloudQuality, VolumetricCloudWeather } from '../../src/effect/VolumetricClouds';
import {
  VC_BOLT_BASE,
  VC_BOLT_GAIN,
  VC_BOLT_RADIUS_M,
  VC_DISCHARGE_AMP_M,
  VC_DISCHARGE_BRANCHES,
  VC_DISCHARGE_CAP,
  VC_DISCHARGE_CORE_GAIN,
  VC_DISCHARGE_CORE_RADIUS_M,
  VC_DISCHARGE_END_H,
  VC_DISCHARGE_HALO_GAIN,
  VC_DISCHARGE_HALO_RADIUS_M,
  VC_DISCHARGE_ION_GAIN,
  VC_DISCHARGE_PIERCE,
  VC_DISCHARGE_SEGMENTS,
  VC_DISCHARGE_START_H,
  VC_COMPOSITE_WGSL,
  VC_PARAMS_OFFSETS,
  VC_PARAMS_UBO_BYTES,
  VC_RAY_WGSL,
  VC_SHADOW_WGSL,
} from '../../src/shaders/VolumetricCloudShader';
import { CLOUD_SHADOW_PARAMS_UBO_BYTES } from '../../src/shaders/CloudShader';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';
import type { Context } from '../../src/renderer/Context';
import { blankWgslComments, collectWgslDefs, layoutStruct, reconcileOffsets, structDef } from '../shaders/wgslUniformLayout';

/**
 * VolumetricClouds（W2 体积云核心）纯 CPU / 源码守卫（记录型桩 device，不建 GPU）：
 *  1. 纯函数：质量档表、云型剖面、云量 → 阈值映射；
 *  2. 构造校验（前置条件）与「先校验后改状态」（抛错后对象状态不变）；
 *  3. UBO 偏移常量 ↔ WGSL struct 两种对齐规则逐成员对账 + 源码守卫（数组字面量长度、
 *     setTargetFormat 协议、destroy 覆盖每个 GPU 资源字段、只采样 textureSampleLevel）；
 *  4. 记录型桩 device 上的运行时行为：三段 pass 录制、时域 α 演进 / 旋转与 resize 作废、
 *     setTargetFormat 只重建合成管线、云影 UBO 布局、destroy 释放全部资源。
 * 六属性：状态（天气 / 光照 / 闪电）、转移（帧推进的 α 与历史、resize、setTargetFormat）、
 * 前置条件（构造与 setter 校验）、后置条件（UBO 载荷 / 管线与纹理描述 / 释放后 getter 为 null）、
 * 不变量（偏移常量 = 计算器两种规则；云影源身份稳定）、活性（prepare 幂等、execute 每次录制三条 pass）。
 */

const STAGE = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

interface BufferRec { label: string; size: number; destroyed: boolean }
interface TextureRec { label: string; desc: GPUTextureDescriptor; destroyed: boolean }
interface WriteRec { label: string; f32: Float32Array }

interface Harness {
  ctx: Context;
  buffers: BufferRec[];
  textures: TextureRec[];
  samplers: GPUSamplerDescriptor[];
  modules: { label: string; code: string }[];
  renderPipelines: GPURenderPipelineDescriptor[];
  computePipelines: GPUComputePipelineDescriptor[];
  bindGroups: GPUBindGroupDescriptor[];
  writes: WriteRec[];
  writeTextures: { label: string; layout: GPUImageDataLayout; size: GPUExtent3DStrict }[];
}

/** 记录型桩 device + Context（照 tests/effect/cloudLayer.spec.ts 的记录手法）。 */
function makeHarness(): Harness {
  const h: Harness = {
    ctx: null as unknown as Context, buffers: [], textures: [], samplers: [], modules: [],
    renderPipelines: [], computePipelines: [], bindGroups: [], writes: [], writeTextures: [],
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor): BufferRec => {
      const b: BufferRec = { label: d.label ?? '', size: d.size, destroyed: false };
      h.buffers.push(b);
      return Object.assign(b, { destroy: () => { b.destroyed = true; } });
    },
    createTexture: (d: GPUTextureDescriptor): TextureRec => {
      const t: TextureRec = { label: d.label ?? '', desc: d, destroyed: false };
      h.textures.push(t);
      return Object.assign(t, { createView: () => ({ label: `${t.label}.view` }), destroy: () => { t.destroyed = true; } });
    },
    createSampler: (d: GPUSamplerDescriptor) => { h.samplers.push(d); return { label: d.label }; },
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => ({ label: d.label, entries: d.entries }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => ({ label: 'pl', bindGroupLayouts: d.bindGroupLayouts }),
    createShaderModule: (d: GPUShaderModuleDescriptor) => { h.modules.push({ label: d.label ?? '', code: d.code as string }); return { label: d.label }; },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => { h.renderPipelines.push(d); return { label: d.label, index: h.renderPipelines.length - 1 }; },
    createComputePipeline: (d: GPUComputePipelineDescriptor) => { h.computePipelines.push(d); return { label: d.label }; },
    createBindGroup: (d: GPUBindGroupDescriptor) => { h.bindGroups.push(d); return { label: d.label }; },
    queue: {
      writeBuffer: () => undefined,
      writeTexture: (dst: { texture: TextureRec }, _data: BufferSource, layout: GPUImageDataLayout, size: GPUExtent3DStrict) => {
        h.writeTextures.push({ label: dst.texture.label, layout, size });
      },
    },
  };
  h.ctx = {
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 1280,
    drawingBufferHeight: 720,
    writeBuffer: (buffer: { label?: string }, _offset: number, data: BufferSource) => {
      const src = data as Float32Array;
      h.writes.push({ label: buffer.label ?? '', f32: new Float32Array(src.slice(0, src.length)) });
    },
    createShaderModule: (code: string, label?: string) => { h.modules.push({ label: label ?? '', code }); return { label }; },
  } as unknown as Context;
  return h;
}

interface EncoderRec { computePasses: Record<string, unknown>[]; renderPasses: Record<string, unknown>[] }

function makeEncoder(): { encoder: GPUCommandEncoder } & EncoderRec {
  const computePasses: Record<string, unknown>[] = [];
  const renderPasses: Record<string, unknown>[] = [];
  const encoder = {
    beginComputePass: (desc: GPUComputePassDescriptor) => {
      const p: Record<string, unknown> = { desc };
      p.setPipeline = (x: unknown) => { p.pipeline = x; };
      p.setBindGroup = (i: number, g: unknown) => { p.bindGroup = [i, g]; };
      p.dispatchWorkgroups = (x: number, y: number) => { p.dispatch = [x, y]; };
      p.end = () => { p.ended = true; };
      computePasses.push(p);
      return p;
    },
    beginRenderPass: (desc: GPURenderPassDescriptor) => {
      const p: Record<string, unknown> = { desc };
      p.setPipeline = (x: unknown) => { p.pipeline = x; };
      p.setBindGroup = (i: number, g: unknown) => { p.bindGroup = [i, g]; };
      p.draw = (n: number) => { p.draw = n; };
      p.end = () => { p.ended = true; };
      renderPasses.push(p);
      return p;
    },
  } as unknown as GPUCommandEncoder;
  return { encoder, computePasses, renderPasses };
}

function makeCamera(headingRad = 0.1): Camera {
  const cam = new Camera();
  cam.setView({
    destination: Cartesian3.fromDegrees(117.66, 27.7, 4000),
    orientation: { heading: headingRad, pitch: -0.05, roll: 0 },
  });
  cam.setNearOverrideM(8);
  return cam;
}

function makeClouds(h: Harness, extra: Record<string, unknown> = {}): VolumetricClouds {
  return new VolumetricClouds({
    context: h.ctx, center: [117.66, 27.7], sunDirection: [0.4, 0.5, 0.77],
    bottomM: 3900, topM: 9100, coverage: 0.45, quality: 'high', ...extra,
  });
}

type Profile = ReturnType<typeof cloudTypeProfile>;

/**
 * 真实噪声上的形状镜像（与 WGSL vcWeatherMask / vcTopGrad / vcBottomRamp / vcShapeSdf 同式；锚点局部 ENU 米）。
 * WGSL 的数学无法在 node 里直接执行，这里用同一张噪声 + 同一组常数复算「云顶高度 / 天气调制落点」这类
 * 只有真实三维分布才能回答的不变量。
 */
function makeShapeMirror(): {
  weatherBase: (xM: number, yM: number) => number;
  weather: (xM: number, yM: number) => number;
  sdf: (xM: number, yM: number, h: number, p: Profile, thr: number, coverage: number, noWeather?: boolean) => number;
  /** 柱内 sdf 首次（自顶向下）≥ vis 的高度；达不到返回 −1（= 该柱在 vis 判据下不成云）。 */
  topHeight: (xM: number, yM: number, p: Profile, thr: number, coverage: number, vis?: number) => number;
  /** 云盖结构场 S（vcDeckStruct 同式）与形状 base / 第二倍频场 base2（vcShapeSdf 同式）—— R9 的 R7 参照式要用。 */
  structS: (xM: number, yM: number) => number;
  shapeBaseAt: (xM: number, yM: number, h: number) => { base: number; o2: number };
} {
  const C = VC_CALIBRATION;
  const data = createCloudNoise().shape.data;
  const n = CLOUD_SHAPE_NOISE_SIZE;
  const f = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) f[i] = data[i] / 255;
  const wrap = (i: number): number => ((i % n) + n) % n;
  const texel = (x: number, y: number, z: number, c: number): number => f[((z * n + y) * n + x) * 4 + c];
  const tri = (u: number, v: number, w: number): number[] => {
    const sx = u * n - 0.5, sy = v * n - 0.5, sz = w * n - 0.5;
    const x0 = wrap(Math.floor(sx)), y0 = wrap(Math.floor(sy)), z0 = wrap(Math.floor(sz));
    const x1 = (x0 + 1) % n, y1 = (y0 + 1) % n, z1 = (z0 + 1) % n;
    const fx = sx - Math.floor(sx), fy = sy - Math.floor(sy), fz = sz - Math.floor(sz);
    const out = [0, 0, 0, 0];
    for (let c = 0; c < 4; c++) {
      const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
      const plane = (z: number): number => lerp(
        lerp(texel(x0, y0, z, c), texel(x1, y0, z, c), fx), lerp(texel(x0, y1, z, c), texel(x1, y1, z, c), fx), fy,
      );
      out[c] = lerp(plane(z0), plane(z1), fz); // 三线性：x → y → z
    }
    return out;
  };
  const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
  const remap = (v: number, a: number, b: number, c: number, d: number): number => c + (v - a) / Math.max(b - a, 1e-4) * (d - c);
  const smooth = (a: number, b: number, x: number): number => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
  const baseOf = (s: number[]): number => {
    const low = s[1] * 0.625 + s[2] * 0.25 + s[3] * 0.125;
    return clamp01(remap(s[0], low - 1, 1, 0, 1));
  };
  const k1 = 1 / C.shapePeriodM;
  const kf = C.weatherFreq;
  // R5：天气底场（未过 smoothstep）= 天气切片上的 base 场（vcWeatherBase 同式）；W = smoothstep(lo, hi, baseW)
  const weatherBase = (xM: number, yM: number): number =>
    baseOf(tri(xM * k1 * kf + C.weatherOffU, yM * k1 * kf + C.weatherOffV, C.weatherSliceZ * kf));
  const weather = (xM: number, yM: number): number => smooth(C.weatherLo, C.weatherHi, weatherBase(xM, yM));
  // 云盖结构场 S（R6-B；vcDeckStruct 同式）：形状纹理 × deckStructFreq、竖向切片 0.71、错位偏移 (0.23, 0.61)，base 过 smoothstep(lo, hi)
  const ks = C.deckStructFreq;
  const structS = (xM: number, yM: number): number => smooth(C.deckStructLo, C.deckStructHi,
    baseOf(tri(xM * k1 * ks + 0.23, yM * k1 * ks + 0.61, 0.71 * ks)));
  // R5/R6/R9 高度剖面 P(h)（乘式；vcHeightProfile 同式）：
  //  非积雨云（tw = anvil / 0.35 = 0）：bottom = mix(ramp, mix(deckBase, 1, ramp), deckW)；顶 deckP = mix(1 − smoothstep(startEff, endEff, h), 1, topWeight)，
  //  topEndEff = topEnd − towerDrop·(anvil / 0.35)·(1 − W)（积雨云非对流柱区域顶部压低）。
  //  积雨云（tw → 1）：bottom = mix(bottomDeck, rampCb, tw)，rampCb = smoothstep(liftCb, liftCb + cbBaseGrad, h)，liftCb = cbBaseLift·(1 − towerM)；
  //  塔顶 towerFall = 1 − smoothstep(topHi − cbTopSoft, topHi, h)，topHi = mix(cbTopLo, cbTopHi, dome)，dome = smoothstep(cbDomeLo, cbDomeHi, base2)；
  //  云砧 anvM·anvBand；cbP = max(mix(deckCb, towerFall, towerM), anvM·anvBand)；P = bottom·mix(deckP, cbP, tw)。
  const heightProfile = (h: number, w: number, sS: number, o2: number, p: Profile, deck: boolean): number => {
    const h0 = Math.min(0.9, Math.max(0, p.bottomLift)) * (1 - w);
    const ramp = smooth(h0, h0 + Math.max(p.bottomGrad, 1e-3), h);
    const bottomDeck = deck ? C.deckBase + (1 - C.deckBase) * ramp : ramp;
    const tw = Math.min(1, Math.max(0, p.anvil)) / 0.35;
    const startEff = p.topStart * (1 - 0.55 * tw * (1 - w));
    const drop = C.towerDrop * tw * (1 - w);
    const endEff = Math.max(p.topEnd - drop, startEff + 0.10);
    const fall = 1 - smooth(startEff, endEff, h);
    const deckP = fall + (1 - fall) * clamp01(p.topWeight);
    const towerM = smooth(C.towerLo, C.towerHi, sS);
    const liftCb = C.cbBaseLift * (1 - towerM);
    const rampCb = smooth(liftCb, liftCb + C.cbBaseGrad, h);
    const bottom = bottomDeck + (rampCb - bottomDeck) * tw;
    const dome = smooth(C.cbDomeLo, C.cbDomeHi, o2);
    const topHi = C.cbTopLo + (C.cbTopHi - C.cbTopLo) * dome;
    const towerFall = 1 - smooth(topHi - C.cbTopSoft, topHi, h);
    const anvM = smooth(C.anvilLo, C.anvilHi, sS);
    const anvBand = smooth(C.anvilBot, C.anvilTop, h) * (1 - smooth(topHi - C.anvilTopDrop, topHi - C.anvilTopDrop + C.cbAnvilTopSoft, h));
    const lidEnd = endEff + (Math.max(endEff, C.anvilBot) - endEff) * tw * anvM;
    const deckCb = deckP + ((1 - smooth(startEff, lidEnd, h)) - deckP) * anvM;
    const cbP = Math.max(deckCb + (towerFall - deckCb) * towerM, anvM * anvBand);
    return bottom * (deckP + (cbP - deckP) * tw);
  };
  // R5 形状 base：大倍频 base1 + 第二倍频 amp·(base2 − mid)（vcShapeSdf 同式；错位切片 (0.37, 0.71, 0.19)）；同时给出第二倍频场 base2（R9 dome）
  const f2 = C.shapeOct2Freq;
  const shapeBase = (u: number, v: number, w: number): { base: number; o2: number } => {
    const o2 = baseOf(tri(u * f2 + 0.37, v * f2 + 0.71, w * f2 + 0.19));
    return { base: clamp01(baseOf(tri(u, v, w)) + C.shapeOct2Amp * (o2 - C.shapeOct2Mid)), o2 };
  };
  const sdf = (xM: number, yM: number, h: number, p: Profile, thr: number, coverage: number, noWeather = false): number => {
    const anvil = Math.min(0.9, Math.max(0, p.anvil));
    // 各向同性采样（不再按海拔缩放水平坐标；竖向坐标 z / shapeVerticalStretch）
    const { base, o2 } = shapeBase(xM * k1, yM * k1, (3900 + h * 5200) * k1 / C.shapeVerticalStretch);
    const gap = noWeather ? 0 : C.weatherGap * (1 - clamp01(coverage));
    const lift = Math.min(0.9, Math.max(0, p.bottomLift));
    const deck = deckWeight(coverage) >= 0.999; // R7-A：云盖权重 deckW = smoothstep(deckWLo, deckWHi, coverage)，满权重才走云盖式
    // 第二返回值：云盖 = 结构场 S；零散云 = 天气底场 W（按需）
    const sS = deck ? structS(xM, yM) : 0;
    const bw = deck ? sS : ((!noWeather && (gap > 1e-4 || lift > 1e-4)) ? weatherBase(xM, yM) : 0);
    const w = smooth(C.weatherLo, C.weatherHi, bw);
    // 云砧：顶部阈值放宽 anvil·0.12·smoothstep(0.6, 1, h)；晴区抬阈值 gap·(1 − W)
    let t = thr - anvil * 0.12 * smooth(0.6, 1, h);
    if (gap > 1e-4) t += gap * (1 - w);
    t = Math.min(0.999, Math.max(0, t));
    // R9：云底抬升区下方的加性薄纱 cbVeil·tw·(1 − rampVeil)（与形状噪声无关；tw = 0 时恒为 0）
    const tw = Math.min(1, Math.max(0, p.anvil)) / 0.35;
    const lv = C.cbBaseLift * (1 - smooth(C.towerLo, C.towerHi, sS));
    const veilAdd = deck ? C.cbVeil * tw * (1 - smooth(lv, lv + C.cbBaseGrad, h)) : 0;
    return clamp01((base - t) / Math.max(1 - t, 1e-3)) * heightProfile(h, w, sS, o2, p, deck) + veilAdd;
  };
  const topHeight = (xM: number, yM: number, p: Profile, thr: number, coverage: number, vis = 0.2): number => {
    for (let i = 100; i >= 1; i--) {
      const h = i / 100;
      if (sdf(xM, yM, h, p, thr, coverage) >= vis) return h;
    }
    return -1;
  };
  return { weatherBase, weather, sdf, topHeight, structS, shapeBaseAt: (xM: number, yM: number, h: number): { base: number; o2: number } =>
    shapeBase(xM * k1, yM * k1, (3900 + h * 5200) * k1 / C.shapeVerticalStretch) };
}

function lastWrite(h: Harness, label: string): Float32Array {
  const list = h.writes.filter((w) => w.label === label);
  return list[list.length - 1].f32;
}

/** 取 UBO 里偏移 off 的 vec4 槽位。 */
function slot(f: Float32Array, off: number): number[] {
  const i = off >> 2;
  return [f[i], f[i + 1], f[i + 2], f[i + 3]];
}

const SRC = join(__dirname, '../..');
const effectSrc = readFileSync(join(SRC, 'src/effect/VolumetricClouds.ts'), 'utf8');
const noiseSrc = readFileSync(join(SRC, 'src/effect/CloudNoise.ts'), 'utf8');
const MODULES: ReadonlyArray<readonly [string, string]> = [
  ['VC_RAY_WGSL', VC_RAY_WGSL], ['VC_COMPOSITE_WGSL', VC_COMPOSITE_WGSL], ['VC_SHADOW_WGSL', VC_SHADOW_WGSL],
];

beforeAll(() => {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage ??= STAGE;
  g.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128 };
});

describe('VolumetricClouds — 纯函数：质量档表 / 云型剖面 / 云量映射', () => {
  it('质量档表（任务书 §3 B7）：low 1/4·24·4·0.35 / medium 1/2·32·6·0.15 / high 1/2·64·6·0.08', () => {
    expect(VOLUMETRIC_CLOUD_QUALITY_PRESET).toEqual({
      low: { resolutionDiv: 4, steps: 24, lightSteps: 4, alphaMin: 0.35 },
      medium: { resolutionDiv: 2, steps: 32, lightSteps: 6, alphaMin: 0.15 },
      high: { resolutionDiv: 2, steps: 64, lightSteps: 6, alphaMin: 0.08 },
    });
  });

  it('不变量：档位越高分辨率不降、步数不减、α_min 不升；除数 ∈ {1, 2, 4}', () => {
    const order: readonly ('low' | 'medium' | 'high')[] = ['low', 'medium', 'high'];
    for (let i = 1; i < order.length; i++) {
      const a = VOLUMETRIC_CLOUD_QUALITY_PRESET[order[i - 1]];
      const b = VOLUMETRIC_CLOUD_QUALITY_PRESET[order[i]];
      expect(b.resolutionDiv).toBeLessThanOrEqual(a.resolutionDiv);
      expect(b.steps).toBeGreaterThanOrEqual(a.steps);
      expect(b.lightSteps).toBeGreaterThanOrEqual(a.lightSteps);
      expect(b.alphaMin).toBeLessThanOrEqual(a.alphaMin);
    }
    for (const row of Object.values(VOLUMETRIC_CLOUD_QUALITY_PRESET)) {
      expect([1, 2, 4]).toContain(row.resolutionDiv);
      expect(row.alphaMin).toBeGreaterThan(0);
      expect(row.alphaMin).toBeLessThan(1);
    }
  });

  it('云型剖面（R6 乘式模型 + 云盖不透明）：三种云型互不相同；只有积雨云有云砧；云盖 bottomGrad ≈ 0.02 / bottomLift 0 / cellVeil 1；积云顶在 topEnd 收圆；F7 逐字段线性插值（端点精确）', () => {
    const types: CloudType[] = ['cumulus', 'stratus', 'cumulonimbus'];
    const profiles = types.map(cloudTypeProfile);
    for (let i = 0; i < types.length; i++) {
      for (let j = i + 1; j < types.length; j++) expect(profiles[i], `${types[i]} vs ${types[j]}`).not.toEqual(profiles[j]);
    }
    expect(cloudTypeProfile('cumulonimbus').anvil).toBeGreaterThan(0);
    expect(cloudTypeProfile('cumulus').anvil).toBe(0);
    expect(cloudTypeProfile('stratus').anvil).toBe(0);
    // 层云只占下部薄带（topEnd ≤ 0.5）；积雨云顶到层顶（topEnd = 1）且不留顶部地板（topWeight = 0，R9：塔顶由 tw 门控的 towerFall 圆拱收到 0，
    // 旧的 0.10 地板会把密度余量铺到 9.1 km 壳顶 → 俯视一块平顶）
    expect(cloudTypeProfile('stratus').topEnd).toBeLessThanOrEqual(0.5);
    expect(cloudTypeProfile('cumulonimbus').topEnd).toBe(1);
    expect(cloudTypeProfile('cumulonimbus').topWeight).toBe(0);
    // 积云 / 层云：顶部因子在 topEnd 收到 0（topWeight 0）→ 云顶由三维噪声与剖面共同收成圆拱
    expect(cloudTypeProfile('cumulus').topWeight).toBe(0);
    expect(cloudTypeProfile('stratus').topWeight).toBe(0);
    // 云底坡（乘式底部密度渐起长度）：积云最厚（下垂团块 0.09）；云盖（层云 / 积雨云）≈ 0.02（~100 m 内满密度，R6-A：
    // 掠射视线不能整段落在密度坡里）——云盖另有层底密度地板（VC_DECK_BASE）与侵蚀后密度下限（VC_DECK_FLOOR）
    expect(cloudTypeProfile('cumulus').bottomGrad).toBeGreaterThan(cloudTypeProfile('cumulonimbus').bottomGrad);
    expect(cloudTypeProfile('cumulus').bottomGrad).toBeGreaterThan(cloudTypeProfile('stratus').bottomGrad);
    for (const t of ['stratus', 'cumulonimbus'] as const) expect(cloudTypeProfile(t).bottomGrad).toBeLessThanOrEqual(0.025);
    for (const p of profiles) expect(p.thresholdBias).toBe(0);
    for (const p of profiles) {
      expect(p.bottomGrad).toBeGreaterThan(0);
      expect(p.bottomGrad).toBeLessThan(0.5);
      expect(p.topStart).toBeLessThan(p.topEnd);
      expect(p.topEnd).toBeLessThanOrEqual(1);
      expect(p.erode).toBeGreaterThan(0);
      expect(p.erode).toBeLessThan(0.6);
      expect(p.anvil).toBeLessThanOrEqual(0.9);
      expect(p.bottomLift).toBeGreaterThanOrEqual(0);
      expect(p.bottomLift).toBeLessThan(0.5);
    }
    // 逐值钉住（R6/R7 标定；改这些数 = 改三种天气的云型观感，需同步改真机截图基准）；R7 起 CloudTypeProfile 不再有 cellVeil（profile3.w 改存 deckW）
    expect({ ...cloudTypeProfile('cumulus') }).toEqual({ bottomGrad: 0.09, bottomLift: 0, topStart: 0.10, topEnd: 0.52, topWeight: 0, anvil: 0, erode: 0.42, thresholdBias: 0 });
    expect({ ...cloudTypeProfile('stratus') }).toEqual({ bottomGrad: 0.02, bottomLift: 0, topStart: 0.12, topEnd: 0.42, topWeight: 0, anvil: 0, erode: 0.26, thresholdBias: 0 });
    expect({ ...cloudTypeProfile('cumulonimbus') }).toEqual({ bottomGrad: 0.02, bottomLift: 0, topStart: 0.55, topEnd: 1.0, topWeight: 0, anvil: 0.35, erode: 0.36, thresholdBias: 0 });
    // R6-A：云盖任何视线方向都不透明 —— 云底不抬（bottomLift = 0）；「暗云柱 / 亮槽」只由光照（结构场调制）实现，不靠透明度
    for (const p of profiles) expect(p.bottomLift).toBe(0);
    for (const p of profiles) expect('cellVeil' in p).toBe(false);
    // 积云顶收在云层中部（topEnd ≤ 0.65）→ 中高仰角视线能从云顶上方穿出去看到蓝天；积云侵蚀最强（菜花状）
    expect(cloudTypeProfile('cumulus').topEnd).toBeLessThanOrEqual(0.65);
    expect(cloudTypeProfile('cumulus').topEnd).toBeGreaterThan(cloudTypeProfile('stratus').topEnd);
    expect(cloudTypeProfile('cumulus').erode).toBeGreaterThan(cloudTypeProfile('stratus').erode);
    expect(cloudTypeProfile('cumulus').topStart).toBeLessThan(cloudTypeProfile('cumulonimbus').topStart);
    // 纯函数：返回值稳定且冻结（外部改不了剖面表）
    expect(cloudTypeProfile('cumulus')).toBe(cloudTypeProfile('cumulus'));
    // R5 / F7：两套剖面逐字段线性插值（t 钳 0..1）
    const cu = cloudTypeProfile('cumulus');
    const cb = cloudTypeProfile('cumulonimbus');
    expect({ ...lerpCloudTypeProfile(cu, cb, 0) }).toEqual({ ...cu });
    expect({ ...lerpCloudTypeProfile(cu, cb, 1) }).toEqual({ ...cb });
    const mid = lerpCloudTypeProfile(cu, cb, 0.5) as unknown as Record<string, number>;
    for (const k of Object.keys(cu)) {
      expect(mid[k], k).toBeCloseTo(((cu as unknown as Record<string, number>)[k] + (cb as unknown as Record<string, number>)[k]) / 2, 12);
    }
    expect({ ...lerpCloudTypeProfile(cu, cb, 1.7) }).toEqual({ ...cb });
    expect({ ...lerpCloudTypeProfile(cu, cb, -3) }).toEqual({ ...cu });
    // 端点必须**逐字段精确**（Object.is）等于 to / from 的拷贝：不能靠 a + (b − a)·1（浮点下 0.09 + (0.02 − 0.09) ≠ 0.02）
    for (const [t, ref] of [[1, cb], [1.7, cb], [0, cu], [-3, cu]] as const) {
      const out = lerpCloudTypeProfile(cu, cb, t) as unknown as Record<string, number>;
      for (const k of Object.keys(cu)) expect(Object.is(out[k], (ref as unknown as Record<string, number>)[k]), `${k} @ t=${t}`).toBe(true);
    }
  });

  it('前置条件：cloudTypeProfile 未知云型 / 缺失 → TypeError', () => {
    expect(() => cloudTypeProfile('cirrus' as CloudType)).toThrow(TypeError);
    expect(() => cloudTypeProfile(undefined as unknown as CloudType)).toThrow(TypeError);
  });

  it('不变量：云量 → 阈值 严格单调不增；控制点逐值相等；越界云量钳到端点', () => {
    const keys = VC_COVERAGE_THRESHOLD_KEYS;
    expect(keys.length).toBeGreaterThanOrEqual(4);
    for (const [c, thr] of keys) expect(coverageThreshold(c)).toBeCloseTo(thr, 12);
    let prev = Infinity;
    for (let c = 0; c <= 1.0001; c += 0.01) {
      const t = coverageThreshold(c);
      expect(t, `coverage ${c.toFixed(2)}`).toBeLessThanOrEqual(prev + 1e-12);
      expect(t).toBeGreaterThan(0);
      prev = t;
    }
    expect(coverageThreshold(-5)).toBe(keys[0][1]);
    expect(coverageThreshold(5)).toBe(keys[keys.length - 1][1]);
    // 控制点逐值钉住（W2-R5：0.45/0.6/0.8 沿用 R2/R3 的分位标定；≥ 0.86 一档整体压低到 base 场下界附近——
    // 云盖（阴 0.95 / 雪 0.9 / 雨·雷暴 1.0）必须在三维里连续成片：旧值 0.71 / 0.66 在三维各向同性采样下会留下
    // 弱柱被侵蚀掏空 → 仰视露蓝天洞；0.66 / 0.58 / 0.55 / 0.54 对应 base 场体素占比 96.1 / 99.77 / 99.95 / 99.98%）
    expect(keys).toEqual([
      [0, 1.0], [0.05, 0.985], [0.2, 0.915], [0.45, 0.85], [0.6, 0.82], [0.8, 0.76], [0.86, 0.66], [0.9, 0.58], [0.95, 0.55], [1, 0.54],
    ]);
    expect(coverageThreshold(0.45)).toBeCloseTo(0.85, 12);
    // 晴（0.05）的阈值高于多云（0.45）高于阴（0.95）：云量越大阈值越低 = 越容易成云
    expect(coverageThreshold(0.05)).toBeGreaterThan(coverageThreshold(0.45));
    expect(coverageThreshold(0.45)).toBeGreaterThan(coverageThreshold(0.95));
    // 端点语义：cover = 0 → 阈值 1（base 场最大值恰为 1，只有峰值体素成云 = 无云）；cover = 1 → 仍 < 1（成云体素 ≈ 99.98%）
    expect(coverageThreshold(0)).toBe(1);
    expect(coverageThreshold(1)).toBeLessThan(1);
    expect(coverageThreshold(1)).toBeGreaterThan(0.5);
  });

  it('不变量：阈值 = base 场 3D 分位——base 超过阈值的体素占比落在该云量的标定带内（真实噪声，非近似）', () => {
    // base = clamp(remap(r, lowFbm − 1, 1, 0, 1))（与 WGSL vcShapeSdf 同式），缺省种子噪声 64³ 全体素
    const n = createCloudNoise();
    const d = n.shape.data;
    const voxels = d.length / 4;
    expect(voxels).toBe(Math.pow(CLOUD_SHAPE_NOISE_SIZE, 3));
    const above = (thr: number): number => {
      let k = 0;
      for (let i = 0; i < voxels; i++) {
        const low = d[i * 4 + 1] / 255 * 0.625 + d[i * 4 + 2] / 255 * 0.25 + d[i * 4 + 3] / 255 * 0.125;
        const base = Math.min(1, Math.max(0, (d[i * 4] / 255 - (low - 1)) / Math.max(2 - low, 1e-4)));
        if (base > thr) k++;
      }
      return k / voxels;
    };
    // 标定带（下界, 上界；对应 VC_COVERAGE_THRESHOLD_KEYS 注释里括号内的占比）：
    // 另有 2.66% 的体素 base 饱和到 1，所以低云量端的占比下界不会低于 ~2.7%（cover 0.05 → 3.9%）
    // R5：云盖档（≥ 0.9）压到 base 场下界附近：0.9 → 99.77%、0.95 → 99.95%、1 → 99.98% —— 三维里几乎没有「弱柱」可被侵蚀掏空
    const band: ReadonlyArray<readonly [number, number, number]> = [
      [0.05, 0.03, 0.05], [0.2, 0.15, 0.21], [0.45, 0.37, 0.44], [0.6, 0.48, 0.57],
      [0.8, 0.70, 0.80], [0.9, 0.985, 0.999], [0.95, 0.998, 0.9999], [1, 0.997, 0.99999],
    ];
    let prev = 0;
    for (const [cover, lo, hi] of band) {
      const f = above(coverageThreshold(cover));
      expect(f, `coverage ${cover}: 成云柱占比 ${f.toFixed(3)}`).toBeGreaterThanOrEqual(lo);
      expect(f, `coverage ${cover}: 成云柱占比 ${f.toFixed(3)}`).toBeLessThanOrEqual(hi);
      expect(f).toBeGreaterThan(prev); // 云量越大成云柱占比越高（单调）
      prev = f;
    }
    expect(above(1)).toBe(0);
  });

  it('不变量：云顶高度（真实噪声 + WGSL 同式复算，R5 乘式模型）——积云顶由噪声与剖面共同收圆在 h ≈ 0.25–0.40、层云盖只占下部、积雨云贯穿到 h ≥ 0.5 且最高处到 0.9', () => {
    const m = makeShapeMirror();
    const C = VC_CALIBRATION;
    const M = 40, step = C.shapePeriodM / M, thrOf = (cover: number, p: Profile): number => Math.min(1, Math.max(0, coverageThreshold(cover) + p.thresholdBias));
    const scan = (p: Profile, thr: number, cover: number): number[] => {
      const tops: number[] = [];
      for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
        const top = m.topHeight(i * step, j * step, p, thr, cover); // 可见判据 sdf ≥ 0.2（密度 ≥ 20% 峰值）
        if (top > 0) tops.push(top);
      }
      tops.sort((a, b) => a - b);
      return tops;
    };
    const q = (arr: number[], f: number): number => arr[Math.min(arr.length - 1, Math.floor(f * arr.length))];
    const fracAtLeast = (arr: number[], t: number): number => arr.filter((v) => v >= t).length / Math.max(1, arr.length);
    // 积云（多云 0.45：含天气调制 gap = 0.22·0.55）：三维各向同性团块，可见柱只占一小部分（晴区被天气调制抬高阈值）
    const cu = cloudTypeProfile('cumulus');
    const cuTops = scan(cu, thrOf(0.45, cu), 0.45);
    expect(cuTops.length / (M * M)).toBeGreaterThan(0.08);
    expect(cuTops.length / (M * M)).toBeLessThan(0.30);
    expect(q(cuTops, 0.5)).toBeGreaterThan(0.25);
    expect(q(cuTops, 0.5)).toBeLessThan(0.33);
    expect(fracAtLeast(cuTops, 0.39)).toBeGreaterThan(0.05); // 有云顶冲到 h ≈ 0.39（云顶起伏 0.1–0.4 = 0.5–2 km，不再是同一高度的平顶）
    expect(Math.max(...cuTops)).toBeLessThanOrEqual(cu.topEnd); // 不超过 topEnd（顶部因子在此收到 0）
    expect(fracAtLeast(cuTops, 0.5)).toBe(0); // 不贯穿到云层中上部 → 中高仰角能看到蓝天
    expect(q(cuTops, 0.9) - q(cuTops, 0.1)).toBeGreaterThan(0.1); // 云顶高度分布有宽度（圆拱群，不是平顶）
    // 晴（0.05）：阈值 0.985 + 天气调制 → 只剩少量小云团，云顶高度带不变
    const cuClear = scan(cu, thrOf(0.05, cu), 0.05);
    expect(cuClear.length / (M * M)).toBeGreaterThan(0.02);
    expect(cuClear.length / (M * M)).toBeLessThan(0.15);
    expect(Math.max(...cuClear)).toBeLessThanOrEqual(cu.topEnd);
    // 层云盖（阴 0.95 / 雨 1.0 / 雪 0.9）：三维里几乎满铺（可见柱 > 90% → 仰视不露蓝天洞），盖只占下部，云顶 ≤ topEnd
    const st = cloudTypeProfile('stratus');
    for (const cov of [0.9, 0.95, 1.0]) {
      const stTops = scan(st, thrOf(cov, st), cov);
      expect(stTops.length / (M * M), `stratus cov ${cov}`).toBeGreaterThan(0.9);
      expect(Math.max(...stTops)).toBeLessThanOrEqual(st.topEnd);
      expect(q(stTops, 0.5)).toBeGreaterThan(0.25);
      expect(q(stTops, 0.5)).toBeLessThan(0.34);
    }
    // 积雨云（雷暴 1.0，R9 真三维单体；tw = anvil / 0.35 = 1）：三种顶高 —— 柱间低云盖（deckP 压到 endEff ≈ 0.40 → 顶 ≈ 0.32）、
    // 云砧（anvBand：顶面随 dome 起伏但比塔顶低 ≈ 0.25 层厚）、对流柱（towerFall 到 topHi − cbTopSoft → 顶 0.9–0.96）。
    const cb = cloudTypeProfile('cumulonimbus');
    const cbTops = scan(cb, thrOf(1.0, cb), 1.0);
    expect(cbTops.length / (M * M)).toBeGreaterThan(0.95); // 满铺：每根竖直柱都有可见云（仰视不露蓝天洞）
    expect(fracAtLeast(cbTops, 0.5)).toBeGreaterThan(0.55); // 砧 + 塔占多数（雷暴是整片风暴复合体，不是零星几根柱）
    expect(fracAtLeast(cbTops, 0.5)).toBeLessThan(0.8);
    expect(fracAtLeast(cbTops, 0.8)).toBeGreaterThan(0.4); // 对流柱（顶 ≥ 0.8）占四到七成
    expect(fracAtLeast(cbTops, 0.8)).toBeLessThan(0.7);
    expect(q(cbTops, 0.1)).toBeGreaterThan(0.28); // 最低的一成是柱间低云盖（顶 ≈ 0.32 层厚 = 5.56 km）
    expect(q(cbTops, 0.1)).toBeLessThan(0.40);
    expect(Math.max(...cbTops)).toBeGreaterThanOrEqual(0.9); // 最高的塔顶冲到 h ≥ 0.9（≈ 8.6 km）
    expect(Math.max(...cbTops)).toBeLessThan(0.99); // 但在壳顶之下收到 0（topHi ≤ 1.0：塔顶不被 9.1 km 的壳顶切平）
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
      expect(m.sdf(i * step, j * step, 1.0, cb, thrOf(1.0, cb), 1.0)).toBeLessThan(0.05); // 壳顶处任何柱都不剩可见密度
    }
    expect(q(cbTops, 0.9) - q(cbTops, 0.1)).toBeGreaterThan(0.5); // 塔顶与柱间高差 > 0.5 层厚（~2.6 km）→ 柱体远高于柱间云盖
    // 云砧（h = 0.70 的砧带里）铺到塔足迹之外：该高度有可见云的柱比「塔柱」还多
    const towers = cbTops.filter((v) => v >= 0.8).length;
    let atAnvil = 0;
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) { if (m.sdf(i * step, j * step, 0.70, cb, thrOf(1.0, cb), 1.0) >= 0.2) atAnvil++; }
    expect(atAnvil / (M * M)).toBeGreaterThan(towers / (M * M) + 0.03);
    // 云底：塔基从 3.9 km 起（h = 0.02 已有可见密度），柱间低云盖抬到 h ≈ 0.075（h = 0.02 只剩薄纱）→ 仰视是向下垂落的塔基；
    // 薄纱与形状噪声无关、处处 ≥ cbVeil·0.99（掠射视线穿数 km 仍不透明：σ·d·9 km > 9）
    const towerBase: number[] = [], lidBase: number[] = [];
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
      const b = m.sdf(i * step, j * step, 0.02, cb, thrOf(1.0, cb), 1.0);
      expect(b).toBeGreaterThanOrEqual(C.cbVeil * 0.99);
      (m.topHeight(i * step, j * step, cb, thrOf(1.0, cb), 1.0) >= 0.8 ? towerBase : lidBase).push(b);
    }
    towerBase.sort((a, b) => a - b); lidBase.sort((a, b) => a - b);
    expect(towerBase[towerBase.length >> 1]).toBeGreaterThan(0.05); // 塔柱在 h = 0.02 已成云
    expect(lidBase[lidBase.length >> 1]).toBeLessThan(0.02); // 柱间在 h = 0.02 只有薄纱（云底抬到 h ≈ 0.075）
    expect(lidBase[lidBase.length >> 1]).toBeGreaterThan(C.cbVeil * 0.99); // …但薄纱在（不透）
  });

  it('不变量：天气调制的落点（144 页机位）——锚点在云带里（仰视有云）、远眺扇区云 / 晴交替；调制只减不增、coverage = 1 不生效', () => {
    const m = makeShapeMirror();
    const C = VC_CALIBRATION;
    const DEG = Math.PI / 180;
    const camX = -500, camY = -1500; // 远眺机位 local ENU（米）；仰视机位在锚点附近
    // ① 锚点落在云带：W ≈ 1（该处阈值不被抬高）
    expect(m.weather(camX, camY)).toBeGreaterThan(0.9);
    // ② 仰视（朝西南 225°±30°，2–15 km）：多数方向 W > 0.6 → 云围着机位（有一半天穹被云占）
    const wedge = (headingDeg: number, spreadDeg: number, r0Km: number, r1Km: number): number[] => {
      const ws: number[] = [];
      for (let a = -spreadDeg; a <= spreadDeg; a += 4) {
        for (let r = r0Km; r <= r1Km; r += 1) {
          const h = (headingDeg + a) * DEG;
          ws.push(m.weather(camX + r * 1000 * Math.sin(h), camY + r * 1000 * Math.cos(h)));
        }
      }
      return ws;
    };
    const frac = (ws: number[], pred: (w: number) => boolean): number => ws.filter(pred).length / ws.length;
    const up = wedge(225, 30, 2, 15);
    expect(frac(up, (w) => w > 0.6)).toBeGreaterThan(0.65);
    // ③ 远眺（朝北 8°±20°，9–36 km）：既不是整条透明、也不是整条不透明——云带方向 W 高、晴区方向 W 低
    const far = wedge(8, 20, 9, 36);
    expect(frac(far, (w) => w > 0.6)).toBeGreaterThan(0.25);
    expect(frac(far, (w) => w > 0.6)).toBeLessThan(0.6);
    expect(frac(far, (w) => w < 0.28)).toBeGreaterThan(0.3);
    expect(frac(far, (w) => w < 0.28)).toBeLessThan(0.65);
    // ④ 调制只减不增：同一位置 sdf(带天气) ≤ sdf(无天气，coverage 传 1 → gap = 0)；W ≈ 1 处二者相等
    const cu = cloudTypeProfile('cumulus');
    const thr = coverageThreshold(0.45) + cu.thresholdBias;
    let sawReduced = false;
    for (let r = 10; r <= 30; r += 2) {
      for (let a = -20; a <= 20; a += 5) {
        const h = (8 + a) * DEG;
        const x = camX + r * 1000 * Math.sin(h), y = camY + r * 1000 * Math.cos(h);
        const w = m.weather(x, y);
        for (const hh of [0.08, 0.12, 0.16, 0.2, 0.24]) {
          // 无天气参照：noWeather → gap = 0 且 W = 0（coverage 参数仍 0.45，不进入云盖分支）
          const sw = m.sdf(x, y, hh, cu, thr, 0.45), s0 = m.sdf(x, y, hh, cu, thr, 0.45, true);
          expect(sw).toBeLessThanOrEqual(s0 + 1e-6);
          if (w >= 0.999) expect(sw).toBeCloseTo(s0, 6);
          if (sw < s0 - 1e-3) sawReduced = true;
        }
      }
    }
    expect(sawReduced).toBe(true); // 确实有一些采样点被晴区阈值削掉了
    // ⑤ 满铺天气（雨 / 雷暴 coverage = 1 → gap = 0）与阴天（0.95 → gap = weatherGap × 0.05）几乎不受调制：
    //    阴天在晴区方向（W < 0.28）的成云柱占比仍 ≥ 85%（远眺里不会出现大洞）
    const st = cloudTypeProfile('stratus');
    const thrSt = coverageThreshold(0.95) + st.thresholdBias;
    let nCol = 0, nCloud = 0;
    for (let r = 10; r <= 30; r += 2) {
      for (let a = -20; a <= 20; a += 5) {
        const hd = (8 + a) * DEG;
        const x = camX + r * 1000 * Math.sin(hd), y = camY + r * 1000 * Math.cos(hd);
        if (m.weather(x, y) >= 0.28) continue; // 只看晴区方向
        nCol++;
        for (let hh = 0.03; hh <= 0.3; hh += 0.01) if (m.sdf(x, y, hh, st, thrSt, 0.95) > 0) { nCloud++; break; }
      }
    }
    expect(nCol).toBeGreaterThan(10);
    expect(nCloud / nCol).toBeGreaterThan(0.85);
  });
});

describe('VolumetricClouds — 前置条件：构造校验（非法输入抛错；先校验再建状态）', () => {
  const h = makeHarness();
  const throws = (extra: Record<string, unknown>, ctor: ErrorConstructor = Error): void => {
    expect(() => makeClouds(h, extra)).toThrow(ctor);
  };

  it('前置条件：topM ≤ bottomM + 200 → RangeError；刚好超过 200 合法', () => {
    throws({ topM: 4100 }, RangeError);
    throws({ topM: 3900 }, RangeError);
    throws({ topM: Number.NaN }, RangeError);
    throws({ bottomM: -1 }, RangeError);
    expect(() => makeClouds(h, { topM: 4100.5 })).not.toThrow();
  });

  it('前置条件：coverage 越界 / 非有限 → RangeError（不静默钳制）', () => {
    throws({ coverage: 1.2 }, RangeError);
    throws({ coverage: -0.01 }, RangeError);
    throws({ coverage: Number.NaN }, RangeError);
    throws({ coverage: 'half' }, RangeError);
  });

  it('前置条件：quality 非法 → RangeError；cloudType 非法 → TypeError', () => {
    throws({ quality: 'ultra' }, RangeError);
    throws({ quality: 2 }, RangeError);
    throws({ cloudType: 'cirrus' }, TypeError);
    for (const q of ['low', 'medium', 'high']) expect(() => makeClouds(h, { quality: q })).not.toThrow();
    for (const t of ['cumulus', 'stratus', 'cumulonimbus']) expect(() => makeClouds(h, { cloudType: t })).not.toThrow();
  });

  it('前置条件：center / sunDirection / 数值域 / show / context 逐项校验', () => {
    expect(() => new VolumetricClouds({ context: h.ctx, center: [117, 95] })).toThrow(RangeError);
    expect(() => new VolumetricClouds({ context: h.ctx, center: [Number.NaN, 0] })).toThrow(RangeError);
    expect(() => new VolumetricClouds({ context: h.ctx, center: [117] as unknown as [number, number] })).toThrow(RangeError);
    throws({ sunDirection: [0, 0, 0] }, RangeError);
    throws({ sunDirection: [1, Number.NaN, 0] }, RangeError);
    throws({ sunDirection: [1, 2] as unknown as [number, number, number] }, TypeError);
    throws({ windSpeedMs: -1 }, RangeError);
    throws({ windSpeedMs: Number.NaN }, RangeError);
    throws({ windDirectionDeg: Number.POSITIVE_INFINITY }, RangeError);
    throws({ shadowExtentM: 128 }, RangeError);
    throws({ shadowResolution: 100 }, RangeError);
    throws({ shadowResolution: 509 }, RangeError);
    throws({ shadowResolution: 0 }, RangeError);
    throws({ shadowIntensity: 1.5 }, RangeError);
    throws({ sunGain: -1 }, RangeError);
    throws({ ambientGain: -1 }, RangeError);
    throws({ show: 1 }, TypeError);
    expect(() => new VolumetricClouds({ context: undefined as unknown as Context, center: [0, 0] })).toThrow(TypeError);
    expect(() => new VolumetricClouds(null as unknown as ConstructorParameters<typeof VolumetricClouds>[0])).toThrow(TypeError);
    expect(() => makeClouds(h, { shadowResolution: 256, shadowExtentM: 4096, show: false })).not.toThrow();
  });

  it('后置条件：构造不碰 device（GPU 资源全部惰性到 prepare）；非法构造抛错后没有任何 GPU 对象', () => {
    const h2 = makeHarness();
    expect(() => makeClouds(h2, { topM: 3000 })).toThrow(RangeError);
    makeClouds(h2);
    expect(h2.buffers).toHaveLength(0);
    expect(h2.textures).toHaveLength(0);
    expect(h2.modules).toHaveLength(0);
    expect(h2.bindGroups).toHaveLength(0);
  });
});

describe('VolumetricClouds — 状态 / 转移：setter 校验与「先校验后改状态」', () => {
  it('前置条件 + 不变量：setWeatherState 任一字段非法 → 抛错，且对象状态逐字段不变', () => {
    const vc = makeClouds(makeHarness());
    const before = JSON.stringify(vc.stats());
    const bad = (patch: Record<string, unknown>, ctor: ErrorConstructor): void => {
      const w = { cloudCover: 0.6, cloudDarkness: 0.2, cloudType: 'stratus', windDirDeg: 45, windSpeedMs: 3, show: true, ...patch };
      expect(() => vc.setWeatherState(w as unknown as VolumetricCloudWeather)).toThrow(ctor);
      expect(JSON.stringify(vc.stats())).toBe(before);
      expect(vc.show).toBe(true);
    };
    bad({ cloudCover: 1.5 }, RangeError);
    bad({ cloudCover: Number.NaN }, RangeError);
    bad({ cloudDarkness: -0.1 }, RangeError);
    bad({ cloudType: 'cirrus' }, TypeError);
    bad({ windDirDeg: Number.POSITIVE_INFINITY }, RangeError);
    bad({ windSpeedMs: -3 }, RangeError);
    bad({ show: 'yes' }, TypeError);
    expect(() => vc.setWeatherState(null as unknown as VolumetricCloudWeather)).toThrow(TypeError);
    expect(JSON.stringify(vc.stats())).toBe(before);
  });

  it('转移：setWeatherState 合法值落状态并同步 show；只存值（不创建 GPU 对象）；换云型丢弃历史', () => {
    const h = makeHarness();
    const vc = makeClouds(h);
    vc.setWeatherState({ cloudCover: 0.95, cloudDarkness: 0.4, cloudType: 'stratus', windDirDeg: 90, windSpeedMs: 12, show: false });
    const s = vc.stats();
    expect([s.coverage, s.cloudDarkness, s.cloudType, s.windDirDeg, s.windSpeedMs, s.show])
      .toEqual([0.95, 0.4, 'stratus', 90, 12, false]);
    expect(vc.show).toBe(false);
    expect(s.historyValid).toBe(false);
    expect(h.buffers).toHaveLength(0);
    vc.setShow(true);
    expect(vc.show).toBe(true);
    expect(vc.stats().show).toBe(true);
  });

  it('前置条件（R5 / F7）：cloudTypeMix 非法（from / to 未知云型 → TypeError；t 非有限 → RangeError；非对象 → TypeError）抛错且不改状态；合法值不抛', () => {
    const vc = makeClouds(makeHarness());
    const base: VolumetricCloudWeather = { cloudCover: 0.6, cloudDarkness: 0.3, cloudType: 'cumulus', windDirDeg: 10, windSpeedMs: 5, show: true };
    vc.setWeatherState(base);
    const snap = JSON.stringify(vc.stats());
    const bad: unknown[] = [
      { ...base, cloudType: 'stratus', cloudTypeMix: { from: 'cirrus', to: 'stratus', t: 0.5 } },
      { ...base, cloudType: 'stratus', cloudTypeMix: { from: 'cumulus', to: 'altocumulus', t: 0.5 } },
      { ...base, cloudType: 'stratus', cloudTypeMix: { from: 'cumulus', to: undefined, t: 0.5 } },
      { ...base, cloudType: 'stratus', cloudTypeMix: { from: 'cumulus', to: 'stratus', t: NaN } },
      { ...base, cloudType: 'stratus', cloudTypeMix: { from: 'cumulus', to: 'stratus', t: Infinity } },
      { ...base, cloudType: 'stratus', cloudTypeMix: { from: 'cumulus', to: 'stratus', t: '0.5' } },
      { ...base, cloudType: 'stratus', cloudTypeMix: 'cumulus→stratus' },
    ];
    for (const s of bad) expect(() => vc.setWeatherState(s as VolumetricCloudWeather)).toThrow();
    expect(() => vc.setWeatherState({ ...base, cloudType: 'stratus', cloudTypeMix: { from: 'cirrus', to: 'stratus', t: 0.5 } } as unknown as VolumetricCloudWeather)).toThrow(TypeError);
    expect(() => vc.setWeatherState({ ...base, cloudType: 'stratus', cloudTypeMix: 'x' } as unknown as VolumetricCloudWeather)).toThrow(TypeError);
    expect(JSON.stringify(vc.stats())).toBe(snap); // 任一非法输入都不改状态（含 cloudType / coverage）
    // 合法：mix 省略 / null / 对象 都接受（t 越界钳制而不是抛错）
    vc.setWeatherState({ ...base, cloudTypeMix: null });
    vc.setWeatherState({ ...base, cloudTypeMix: { from: 'cumulus', to: 'stratus', t: 3 } });
    expect(vc.stats().cloudType).toBe('cumulus');
    expect(vc.stats().coverage).toBe(0.6);
  });

  it('前置条件 + 状态：setLighting 非法值抛错且不改状态；合法值落状态', () => {
    const vc = makeClouds(makeHarness());
    const before = JSON.stringify(vc.stats());
    expect(() => vc.setLighting({ sunIntensity: Number.NaN, ambient: [1, 1, 1] })).toThrow(RangeError);
    expect(() => vc.setLighting({ sunIntensity: -1, ambient: [1, 1, 1] })).toThrow(RangeError);
    expect(() => vc.setLighting({ sunIntensity: 5, ambient: [1, Number.NaN, 1] })).toThrow(RangeError);
    expect(() => vc.setLighting({ sunIntensity: 5, ambient: [1, -0.5, 1] })).toThrow(RangeError);
    expect(() => vc.setLighting({ sunIntensity: 5, ambient: [1, 1] as unknown as [number, number, number] })).toThrow(TypeError);
    expect(() => vc.setLighting(null as unknown as { sunIntensity: number; ambient: readonly [number, number, number] })).toThrow(TypeError);
    // hazeColor（R4 / F5 可选第三字段 = 远场大气透视目标色，接线路传天气雾色）：非法 → 抛错且不改状态
    expect(() => vc.setLighting({ sunIntensity: 5, ambient: [1, 1, 1], hazeColor: [1, Number.NaN, 1] })).toThrow(RangeError);
    expect(() => vc.setLighting({ sunIntensity: 5, ambient: [1, 1, 1], hazeColor: [1, -0.1, 1] })).toThrow(RangeError);
    expect(() => vc.setLighting({ sunIntensity: 5, ambient: [1, 1, 1], hazeColor: [1, 1] as unknown as [number, number, number] })).toThrow(TypeError);
    expect(() => vc.setLighting({ sunIntensity: 5, ambient: [1, 1, 1], hazeColor: [1, Infinity, 1] })).toThrow(RangeError);
    expect(JSON.stringify(vc.stats())).toBe(before);
    vc.setLighting({ sunIntensity: 1.925, ambient: [0.465, 0.451, 0.428] });
    expect(vc.stats().sunIntensity).toBe(1.925);
    expect(Array.from(vc.stats().ambient)).toEqual([0.465, 0.451, 0.428]);
    // 不传 hazeColor → 缺省 = sunIntensity × hazePerSun；传了 → 落状态并读回；
    // 之后省略 / 传 null → 保持当前覆盖值不变（不清、不回落公式；宿主 destroy 时用 stats().hazeColor 基准显式写回）
    VC_CALIBRATION.hazePerSun.forEach((v, i) => expect(vc.stats().hazeColor[i]).toBeCloseTo(v * 1.925, 6));
    vc.setLighting({ sunIntensity: 1.925, ambient: [0.465, 0.451, 0.428], hazeColor: [0.114, 0.112, 0.107] });
    expect(Array.from(vc.stats().hazeColor)).toEqual([0.114, 0.112, 0.107]);
    expect(vc.stats().sunIntensity).toBe(1.925); // 其它字段不受影响
    vc.setLighting({ sunIntensity: 5.5, ambient: [0.62, 0.6014, 0.5704] });
    [0.114, 0.112, 0.107].forEach((v, i) => expect(vc.stats().hazeColor[i]).toBeCloseTo(v, 6)); // 省略 = 保持现值
    expect(vc.stats().sunIntensity).toBe(5.5);
    expect(() => vc.setLighting({ sunIntensity: 5.5, ambient: [0.62, 0.6014, 0.5704], hazeColor: null })).not.toThrow();
    [0.114, 0.112, 0.107].forEach((v, i) => expect(vc.stats().hazeColor[i]).toBeCloseTo(v, 6)); // null = 保持现值、不抛
    // 非法 hazeColor 抛错时连 sunIntensity / ambient 也不改（先校验后改状态）
    expect(() => vc.setLighting({ sunIntensity: 1.0, ambient: [0.1, 0.1, 0.1], hazeColor: [1, Infinity, 1] })).toThrow(RangeError);
    expect(vc.stats().sunIntensity).toBe(5.5);
    [0.114, 0.112, 0.107].forEach((v, i) => expect(vc.stats().hazeColor[i]).toBeCloseTo(v, 6));
  });

  it('状态：setLightningFlash 非有限值回 0；越界钳到 0..1', () => {
    const vc = makeClouds(makeHarness());
    vc.setLightningFlash(Number.NaN);
    expect(vc.stats().lightningFlash).toBe(0);
    vc.setLightningFlash(Number.POSITIVE_INFINITY);
    expect(vc.stats().lightningFlash).toBe(0);
    vc.setLightningFlash(2);
    expect(vc.stats().lightningFlash).toBe(1);
    vc.setLightningFlash(-1);
    expect(vc.stats().lightningFlash).toBe(0);
    vc.setLightningFlash(0.37);
    expect(vc.stats().lightningFlash).toBe(0.37);
    vc.setLightningFlash('x' as unknown as number);
    expect(vc.stats().lightningFlash).toBe(0);
  });

  it('前置条件：setShow / setSunDirection 非法输入抛错且不改状态', () => {
    const vc = makeClouds(makeHarness());
    const before = JSON.stringify(vc.stats());
    expect(() => vc.setShow(1 as unknown as boolean)).toThrow(TypeError);
    expect(() => vc.setSunDirection([0, 0, 0])).toThrow(RangeError);
    expect(() => vc.setSunDirection([1, Number.NaN, 1])).toThrow(RangeError);
    expect(() => vc.setSunDirection([1, 2] as unknown as [number, number, number])).toThrow(TypeError);
    expect(JSON.stringify(vc.stats())).toBe(before);
    vc.setShow(false);
    expect(vc.show).toBe(false);
    expect(() => vc.setSunDirection([3, 4, 5])).not.toThrow(); // 任意长度合法（内部归一化）
  });
});

describe('VolumetricClouds — 不变量：VcParams UBO 偏移常量 ↔ WGSL struct（两种对齐规则）', () => {
  it('不变量：三个模块里的 VcParams 都是 400 B；current / legacy 两种规则下逐成员偏移 = CPU 常量', () => {
    expect(VC_PARAMS_UBO_BYTES).toBe(400); // W6：384 → 400（末尾追加 bolt @384）
    for (const [name, src] of MODULES) {
      const defs = collectWgslDefs(blankWgslComments(src));
      const def = structDef(defs, 'VcParams');
      expect(reconcileOffsets(def, defs, VC_PARAMS_OFFSETS, VC_PARAMS_UBO_BYTES), name).toEqual([]);
      for (const rule of ['current', 'legacy'] as const) {
        const layout = layoutStruct(def, defs, rule);
        expect(layout.size, `${name} ${rule}`).toBe(VC_PARAMS_UBO_BYTES);
        for (const [member, off] of Object.entries(VC_PARAMS_OFFSETS)) {
          expect(layout.offsets[member], `${name}.${member} ${rule}`).toBe(off);
        }
      }
    }
  });

  it('不变量：25 个成员全是 vec4<f32>、16 B 步进（无 vec2 / 标量 → 没有规则敏感成员）', () => {
    const offs = Object.values(VC_PARAMS_OFFSETS);
    expect(offs).toHaveLength(25);
    [...offs].sort((a, b) => a - b).forEach((o, i) => expect(o).toBe(i * 16));
    const body = /struct\s+VcParams\s*\{([\s\S]*?)\}/.exec(blankWgslComments(VC_RAY_WGSL))![1];
    const members = body.split(',').map((s) => s.trim()).filter((s) => s.length > 0);
    expect(members).toHaveLength(25);
    for (const m of members) expect(m).toMatch(/^\w+\s*:\s*vec4<f32>$/);
    // 新增成员追加在末尾（不改既有成员偏移）：hazeColor 352、profile3 368；W6 追加 bolt @384
    expect(VC_PARAMS_OFFSETS.hazeColor).toBe(352);
    expect(VC_PARAMS_OFFSETS.profile3).toBe(368);
    expect(VC_PARAMS_OFFSETS.bolt).toBe(384);
    expect(VC_PARAMS_UBO_BYTES - 16).toBe(VC_PARAMS_OFFSETS.bolt);
  });

  it('不变量：着色器读取的每个 VcParams 成员都有 CPU 偏移常量，每个常量也被着色器读取（三模块并集）', () => {
    const read = new Set<string>();
    for (const [, src] of MODULES) for (const m of blankWgslComments(src).matchAll(/\bvc\.(\w+)/g)) read.add(m[1]);
    const documented = Object.keys(VC_PARAMS_OFFSETS);
    for (const name of read) expect(documented, `VcParams.${name} 被读取但无偏移常量`).toContain(name);
    for (const name of documented) expect(read.has(name), `VcParams.${name} 有常量但没被读取`).toBe(true);
  });
});

describe('VolumetricClouds — 源码守卫（WGSL 硬规矩 / 协议 / 释放覆盖 / 确定性）', () => {
  it('源码守卫：WGSL 数组长度全部是整数字面量；仅全屏三角形用 array<vec2<f32>, 3>', () => {
    for (const [name, src] of MODULES) {
      expect(() => collectWgslDefs(blankWgslComments(src)), name).not.toThrow();
      const total = [...src.matchAll(/array</g)].length;
      const literal = [...src.matchAll(/array<\s*\w+(?:<[^>]+>)?\s*,\s*\d+\s*>/g)].length;
      expect(literal, `${name}: 存在长度不是整数字面量的数组`).toBe(total);
    }
    expect([...VC_RAY_WGSL.matchAll(/array<\s*vec2<f32>\s*,\s*3\s*>/g)]).toHaveLength(1);
    expect([...VC_COMPOSITE_WGSL.matchAll(/array<\s*vec2<f32>\s*,\s*3\s*>/g)]).toHaveLength(1);
    expect(VC_SHADOW_WGSL).not.toContain('array<');
  });

  it('源码守卫：入口点与 IO 属性（vs_main / fs_ray / fs_composite / vcShadowMain；ray 双附件 @location 0/1；3D 纹理 viewDimension）', () => {
    for (const [, src] of [MODULES[0], MODULES[1]]) {
      expect(src).toContain('@vertex');
      expect(src).toContain('fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut');
      expect(src).toContain('@builtin(position) pos : vec4<f32>');
      expect(src).toContain('@location(0) ndc : vec2<f32>');
    }
    expect(VC_RAY_WGSL).toContain('@location(0) ray : vec4<f32>');
    expect(VC_RAY_WGSL).toContain('@location(1) dist : f32');
    expect(VC_COMPOSITE_WGSL).toContain('fn fs_composite(in: VSOut) -> @location(0) vec4<f32>');
    expect(VC_SHADOW_WGSL).toContain('@compute @workgroup_size(8, 8)');
    expect(VC_SHADOW_WGSL).toContain('fn vcShadowMain(@builtin(global_invocation_id) gid: vec3<u32>)');
    expect(VC_SHADOW_WGSL).toContain('texture_storage_2d<rgba8unorm, write>');
    for (const src of [VC_RAY_WGSL, VC_SHADOW_WGSL]) {
      expect(src).toContain('var vcShape : texture_3d<f32>');
      expect(src).toContain('var vcDetail : texture_3d<f32>');
    }
    expect(effectSrc).toContain("texture: { sampleType: 'float', viewDimension: '3d' }");
    expect(effectSrc).toContain("texture: { sampleType: 'depth', viewDimension: '2d' }");
  });

  it('源码守卫：只用 textureSampleLevel / textureLoad，无裸 textureSample、屏幕导数与 discard', () => {
    for (const [name, src] of MODULES) {
      expect(src, name).not.toMatch(/(?<![\w.])textureSample\s*\(/);
      expect(src, name).not.toMatch(/\b(dpdx|dpdy|fwidth)\s*\(/);
      expect(src, name).not.toMatch(/\bdiscard\b/);
    }
    // R5：形状 / 天气纹理按 VC_CALIBRATION.shapeLod（读 vc.ambientCol.w）采盒式 mip；细节纹理仍采 0 级
    expect(VC_RAY_WGSL).toContain('textureSampleLevel(vcShape, vcNoiseSamp, uv, vc.ambientCol.w)');
    expect(VC_RAY_WGSL).toContain('textureSampleLevel(vcShape, vcNoiseSamp, uvw, vc.ambientCol.w)');
    expect(VC_RAY_WGSL).toContain('textureSampleLevel(vcDetail, vcNoiseSamp, uv, 0.0)');
    expect(VC_COMPOSITE_WGSL).toContain('textureLoad(vcSceneDepth, px, 0)');
  });

  it('源码守卫：云影与渲染共用同一段密度 WGSL（vcShapeSdf / vcDensity 文本逐字相同，不写两份）', () => {
    const fnBody = (src: string, fn: string): string => {
      const at = src.indexOf(`\nfn ${fn}(`);
      expect(at, `${fn} 不存在`).toBeGreaterThanOrEqual(0);
      const end = src.indexOf('\n}', at);
      return src.slice(at, end + 2);
    };
    for (const fn of ['vcRemap', 'vcHeightAt', 'vcWeatherBase', 'vcDeckStruct', 'vcHeightProfile', 'vcShapeSdf', 'vcDensity']) {
      const a = fnBody(VC_RAY_WGSL, fn);
      expect(a.length, fn).toBeGreaterThan(60);
      expect(a, `${fn} 在云影模块里被改写`).toBe(fnBody(VC_SHADOW_WGSL, fn));
    }
    // light march 四参（p, jit, lod, deckS）；云影 compute 的密度按 lod = 1、deckS = 0.5（只读低频形状，避免 0.8 km 步长采不稳 600 m 侵蚀 → 噪点）
    expect(VC_RAY_WGSL).toContain('vcLightOpticalDepth(p, lJit, lLod, strS)');
    expect(VC_SHADOW_WGSL).toContain('vcDensity(q, hq, sdf, 1.0, 0.5)');
    expect(VC_SHADOW_WGSL).toContain('f32(VC_SHADOW_STEPS)');
  });

  it('源码守卫（W2-R1 真机反馈的三个根因）：select(false, true, cond) 参数顺序；相机基按 Matrix4 行主序读；等距步进 + 整步抖动', () => {
    // ① select(f, t, cond) = cond ? t : f：无散射权重 → meanDist 0；有 → 加权平均距离。真机回读证实曾写反 → 云算出来不合成。
    expect(VC_RAY_WGSL).toContain('res.meanDist = select(0.0, distW / scatterW, scatterW > 1e-4);');
    // 反例检查针对去掉注释后的源码（注释里记着曾经的错误写法，不能算数）
    expect(blankWgslComments(VC_RAY_WGSL)).not.toMatch(/select\(\s*distW\s*\/\s*scatterW\s*,\s*0\.0/);
    // 合成权重同理：meanDist > 0 → w = 1 − smoothstep(...)，否则 0
    expect(VC_COMPOSITE_WGSL).toContain('let w = select(0.0, 1.0 - smoothstep(sceneDist * 0.97, sceneDist * 1.03, meanDist), meanDist > 0.0);');
    // ② 等距步进：t = t0 + (k + jitter)·ds（不再是平方分布 u²）
    expect(VC_RAY_WGSL).toContain('let ds = len * invN;');
    expect(VC_RAY_WGSL).toContain('let t = t0 + (f32(k) + jitter) * ds;');
    expect(VC_RAY_WGSL).not.toMatch(/\*\s*u\s*\*\s*u/);
    // 整步起点抖动 + light march 起点半步抖动（各自独立的低差异相位）
    expect(VC_RAY_WGSL).toContain('let jitter = fract(vcIgn(px) + vc.misc.y * 0.61803398875);');
    expect(VC_RAY_WGSL).toContain('let lJit = fract(vcIgn(px + vec2<f32>(41.7, 13.3)) + vc.misc.y * 0.7548776662);');
    expect(VC_RAY_WGSL).toContain('let tauL = select(0.0, vcLightOpticalDepth(p, lJit, lLod, strS), sunOn);');
    expect(VC_RAY_WGSL).toContain('let litRaw = select(0.0, vcSunLight(cosT, tauL * leak), sunOn);');
    expect(VC_RAY_WGSL).toContain('var dist = -stepLen * 0.5 * jit;');
    // ③ 相机基：Matrix4.lookAt 是行主序（v[0]=right.x, v[1]=up.x, v[2]=−fwd.x …）→ 列才是基向量
    expect(effectSrc).toContain('const rightL = toLocalDir([view[0], view[4], view[8]], e, n, u);');
    expect(effectSrc).toContain('const upL = toLocalDir([view[1], view[5], view[9]], e, n, u);');
    expect(effectSrc).toContain('const fwdL = toLocalDir([-view[2], -view[6], -view[10]], e, n, u);');
  });

  it('源码守卫（W2-R2 光照 / 密度公式）：透射能量单调连续（无 Beer-Powder）、云底坡抬阈值、密度增益、hazeColor 大气透视', () => {
    // Beer-Powder 在 τL ≈ 0.55 处翻转（相邻采样一亮一暗）→ 不许再出现
    expect(VC_RAY_WGSL).not.toMatch(/BeerPowder/i);
    expect(VC_RAY_WGSL).not.toContain('VC_BEER_POWDER_PEAK');
    // E(τL) = 软上限(双叶 HG·e^(−τL)) + (1/4π)·(b·e^(−τL/2) + b²·e^(−τL/4) + b³·e^(−τL/8)) + 漫射泄漏 C/(1 + τL/T)^P：
    // 三重各向同性 octave 与漫射项与 VC_CALIBRATION.msB / sunSoftCap / msDiffC·T·P / octaves 对账
    expect(VC_RAY_WGSL).toContain('let s0 = vcDualPhase(cosT) * exp(-tauL);');
    expect(VC_RAY_WGSL).toContain('let oct0 = s0 / (1.0 + s0 / VC_SUN_SOFT_CAP);');
    expect(VC_RAY_WGSL).toContain('let e3 = exp(-tauL * 0.125);');
    expect(VC_RAY_WGSL).toContain('let e2 = e3 * e3;');
    expect(VC_RAY_WGSL).toContain('let e1 = e2 * e2;');
    expect(VC_RAY_WGSL).toContain('let diffuse = VC_MS_DIFF_C / pow(1.0 + tauL / VC_MS_DIFF_T, VC_MS_DIFF_P);');
    expect(VC_RAY_WGSL).toContain('let octN = VC_INV_4PI * (VC_MS_B * e1 + VC_MS_B2 * e2 + VC_MS_B3 * e3) + diffuse;');
    expect(VC_RAY_WGSL).toContain('return oct0 + octN;');
    expect(VC_RAY_WGSL).not.toMatch(/BeerPowder/i);
    expect(VC_RAY_WGSL).not.toContain('VC_BEER_POWDER_PEAK');
    expect(VC_CALIBRATION.octaves).toBe(4);
    // 乘式高度剖面（R5–R7）：P(h) = bottom × mix(1 − smoothstep(startEff, endEff, h), 1, topWeight)
    // bottom = mix(ramp, mix(VC_DECK_BASE, 1, ramp), deckW)：零散云是 smoothstep 底坡，云盖有层底密度地板（R6-A），按 deckW 连续混入（R7-A）
    expect(VC_RAY_WGSL).toContain('let h0 = clamp(vc.profile3.x, 0.0, 0.9) * (1.0 - w);');
    expect(VC_RAY_WGSL).toContain('let ramp = smoothstep(h0, h0 + max(vc.profile.x, 1e-3), h);');
    expect(VC_RAY_WGSL).toContain('let bottomDeck = mix(ramp, mix(VC_DECK_BASE, 1.0, ramp), deckW);');
    // 积雨云塔（R7-B）：tw = anvil / 0.35；柱间（w → 0）顶部起点 × (1 − 0.55·tw)、终点压低 VC_TOWER_DROP·tw（留 0.10 软收顶带）
    expect(VC_RAY_WGSL).toContain('let tw = clamp(vc.profile.w / 0.35, 0.0, 1.0);');
    expect(VC_RAY_WGSL).toContain('let startEff = vc.profile.y * (1.0 - 0.55 * tw * (1.0 - w));');
    expect(VC_RAY_WGSL).toContain('let drop = VC_TOWER_DROP * tw * (1.0 - w);');
    expect(VC_RAY_WGSL).toContain('let endEff = max(vc.profile2.x - drop, startEff + 0.10);');
    expect(VC_RAY_WGSL).toContain('let fall = 1.0 - smoothstep(startEff, endEff, h);');
    expect(VC_RAY_WGSL).toContain('let deckP = mix(fall, 1.0, clamp(vc.profile.z, 0.0, 1.0));');
    expect(VC_RAY_WGSL).toContain('return bottom * mix(deckP, cbP, tw);');
    // 形状（R5）：各向同性采样（z / shapeVerticalStretch，不缩放水平坐标）+ 中频第二倍频 + 云砧只放宽顶部阈值
    expect(VC_RAY_WGSL).toContain('p.z * vc.shapeCfg.x / max(vc.profile2.z, 0.25)');
    expect(VC_RAY_WGSL).not.toContain('let k = 1.0 - anvil * smoothstep(0.55, 1.0, h);'); // 旧云砧的径向坐标缩放（剪切条纹）已删
    expect(VC_RAY_WGSL).toContain('let s2 = textureSampleLevel(vcShape, vcNoiseSamp, uv * VC_SHAPE_OCT2_FREQ + VC_SHAPE_OCT2_OFF, vc.ambientCol.w);');
    expect(VC_RAY_WGSL).toContain('let base = clamp(vcRemap(s.r, lowFbm - 1.0, 1.0, 0.0, 1.0) + VC_SHAPE_OCT2_AMP * (base2 - VC_SHAPE_OCT2_MID), 0.0, 1.0);');
    expect(VC_RAY_WGSL).toContain('var thrEff = vc.cover.z - anvil * 0.12 * smoothstep(0.6, 1.0, h);');
    expect(VC_RAY_WGSL).toContain('let gap = VC_WEATHER_GAP * (1.0 - clamp(vc.cover.x, 0.0, 1.0));');
    expect(VC_RAY_WGSL).toContain('if (gap > 1e-4) { thrEff = thrEff + gap * (1.0 - w); }');
    expect(VC_RAY_WGSL).toContain('let shape = clamp((base - thrEff) / max(1.0 - thrEff, 1e-3), 0.0, 1.0);');
    expect(VC_RAY_WGSL).toContain('return vec4<f32>(shape * vcHeightProfile(h, w, sS, base2) + veilAdd, w, sS, base2);');
    // 密度（R5–R7）：距离 LOD 削侵蚀量（云盖再 × 结构场的侵蚀深度调制，按 deckW 混入）→ (sdf − erosion)/(1 − erosion) × 密度增益 → smoothstep 软过渡；
    // 云盖 sdf > 0 处密度下限 floorD（R6-A：侵蚀只塑造明暗，不把云盖打到透光；按 deckW 连续混入）
    expect(VC_RAY_WGSL).toContain('fn vcDensity(p: vec3<f32>, h: f32, sdf: f32, lod: f32, deckS: f32) -> f32 {');
    expect(VC_RAY_WGSL).toContain('let erodeScale = mix(1.0, mix(VC_STRUCT_ERODE_GAP, VC_STRUCT_ERODE_CORE, deckS), deckW) * towerErode;');
    expect(VC_RAY_WGSL).toContain('let erodeAmt = vc.cover.w * (1.0 - VC_LOD_ERODE * clamp(lod, 0.0, 1.0)) * erodeScale;');
    expect(VC_RAY_WGSL).toContain('let body = clamp((sdf - erosion) / max(1.0 - erosion, 1e-3), 0.0, 1.0);');
    expect(VC_RAY_WGSL).toContain('let d = smoothstep(0.0, 1.0, clamp(body * vc.shapeCfg.w, 0.0, 1.0));');
    expect(VC_RAY_WGSL).toContain('let floorD = VC_DECK_FLOOR * clamp(sdf / 0.4, 0.0, 1.0);');
    expect(VC_RAY_WGSL).toContain('return mix(d, max(d, floorD), deckW * floorW);');
    // 侵蚀随高度增益读 profile2.y；billow 增益是 WGSL 常量
    expect(VC_RAY_WGSL).toContain('let billow = mix(wfbm, 1.0 - wfbm, clamp(h * VC_BILLOW_GAIN, 0.0, 1.0));');
    expect(VC_RAY_WGSL).toContain('erosion = billow * erodeAmt * (1.0 + h * vc.profile2.y);');
    // 环境项（R6-B / R7）：高度混合 × 视线深度压暗 × 侵蚀后密度的云芯 / 薄缝混合 × 结构场（按 deckW 混入；层云 st = S^γ，积雨云换成陡的柱掩码）
    expect(VC_RAY_WGSL).toContain('let ambShape = mix(VC_AMBIENT_CORE, 1.0, clamp(1.0 - dRaw, 0.0, 1.0));');
    expect(VC_RAY_WGSL).toContain('let stBase = pow(clamp(strS, 0.0, 1.0), VC_STRUCT_GAMMA);');
    expect(VC_RAY_WGSL).toContain('let towerM = smoothstep(VC_TOWER_LO, VC_TOWER_HI, strS);');
    expect(VC_RAY_WGSL).toContain('let st = mix(stBase, towerM, tower);');
    expect(VC_RAY_WGSL).toContain('let tower = clamp(vc.profile.w / 0.35, 0.0, 1.0);');
    expect(VC_RAY_WGSL).toContain('let cell = mix(1.0, mix(deckCell, cbCell, tower), deckW);');
    expect(VC_RAY_WGSL).toContain('let ambient = vc.ambientCol.rgb * mix(VC_AMBIENT_BOTTOM, VC_AMBIENT_TOP, h) * exp(-VC_AMBIENT_DEPTH * tau) * ambShape * cell;');
    // 大气透视：向 hazeColor（setLighting 给的天气雾色 / 缺省 sunIntensity × hazePerSun）靠拢，云盖的雾色权重 × mix(1, VC_DECK_AERIAL_SCALE, deckW)
    expect(VC_RAY_WGSL).toContain('let aerial = (1.0 - exp(-t / VC_AERIAL_DIST)) * VC_AERIAL_GAIN * mix(1.0, VC_DECK_AERIAL_SCALE, deckW);');
    expect(VC_RAY_WGSL).not.toContain('vc.ambientCol.rgb * VC_AERIAL_GAIN');
  });

  it('源码守卫（R2/R4 主会话回读反馈）：fade 只收敛颜色不淡消光、远云 LOD + 截断、云盖的光 march 读密度且铺到地平线', () => {
    const ray = blankWgslComments(VC_RAY_WGSL);
    // F5：消光 σ 不乘 fade（旧写法 σ·fade 让远场云盖变透明 → 漏出蓝天碎点）；fade 与 aerial 合成 hazeW，只作用于散射颜色
    expect(ray).toContain('let sigma = vc.shell.w * d;');
    expect(ray).not.toMatch(/vc\.shell\.w\s*\*\s*d\s*\*\s*fade/);
    expect(ray).toContain('let hazeW = 1.0 - (1.0 - aerial) * fade;');
    expect(ray).toContain('let Sc = mix(S, vc.hazeColor.rgb, hazeW);');
    // F6：距离 LOD（远处关细节侵蚀）；零散云按 renderMaxM 截断、云盖（coverage ≥ deckCover）不截断
    expect(ray).toContain('let lod = smoothstep(VC_LOD_START_M, VC_LOD_FULL_M, t);');
    expect(ray).toContain('let dRaw = vcDensity(p, h, sdf, lod, strS);');
    // R7-A：没有「单体薄纱」变量，也没有任何 `coverage > 0.8` 开关 —— d = dRaw，云盖相关项全部按 deckW（profile3.w）连续混合
    expect(ray).not.toContain('let veil =');
    expect(ray).not.toContain('VC_DECK_COVER');
    expect(ray).toContain('let d = dRaw;');
    expect(ray).toContain('let deckW = clamp(vc.profile3.w, 0.0, 1.0);');
    expect(ray).toContain('let renderMax = VC_RENDER_MAX_M * pow(1.0e9 / VC_RENDER_MAX_M, deckW * deckW);');
    expect(ray).toContain('if (t >= endT || t > renderMax) { break; }');
    expect(ray).toContain('if (erodeAmt > 1e-3) {'); // lod 满（侵蚀量为 0）时不再采细节纹理
    // R5/R6：所有云型的 light march 都读侵蚀后的密度；云盖另把 lod 抬到 deckLightLod、τL 按结构场缩放（leak）、太阳项过软上限 deckLitCap
    expect(ray).toContain('let sq = vcShapeSdf(q, hq).x;');
    expect(ray).toContain('if (sq > 0.0) { dq = vcDensity(q, hq, sq, lod, deckS); }');
    expect(ray).toContain('tau = tau + vc.shell.w * dq * stepLen;');
    expect(ray).toContain('let leakDeck = mix(VC_STRUCT_EXT_GAP, VC_STRUCT_EXT_CORE, st);');
    expect(ray).toContain('let leakCb = mix(VC_STRUCT_EXT_GAP, VC_TOWER_LEAK, towerM);');
    expect(ray).toContain('let leak = mix(1.0, mix(leakDeck, leakCb, tower), deckW);');
    expect(ray).toContain('let lLod = mix(lod, max(lod, VC_DECK_LIGHT_LOD), deckW);');
    expect(ray).toContain('let lit = litRaw / (1.0 + litRaw * deckW / capEff);');
    // R9：末段渐隐的消光段只对积雨云 + 云层之上相机（tower·above）打开；below 相机 endFade ≡ 1 → 掠射云盖仍不透明
    expect(ray).toContain('let endFade = mix(1.0, smoothstep(0.0, VC_CB_END_FADE_LO, fade), tower * above);');
    expect(ray).toContain('let scat = (1.0 - exp(-sigma * ds)) * endFade;');
    expect(ray).toContain('tau = tau + sigma * ds * endFade;');
  });

  it('源码守卫（R5 / F5 闪电 · F6 云影中心）：闪电局部发光（天气单体 × 云芯压暗 × 密度）；云影 compute 方区中心带太阳上投偏移', () => {
    const ray = blankWgslComments(VC_RAY_WGSL);
    // F5：闪电项 = flash × gain × (0.25 + 0.75·W²) × (1 − flashCore·smoothstep(0.5, 1, sdf)) × (0.5 + 0.5h) × d
    expect(ray).toContain('let flashMask = (0.25 + 0.75 * w * w) * (1.0 - VC_FLASH_CORE * smoothstep(0.5, 1.0, sdf)) * (0.5 + 0.5 * h);');
    // R7-C：闪电项过软上限 VC_FLASH_CAP（亮隙不饱和成纯白、保留暗团层次与蓝白渐变）
    // R9b：积雨云的发射密度先过骨架下限 dFlash = mix(d, max(d, cbFlashSkel·clamp(sdf / cbFlashSdf, 0, 1)), tower)（薄纱 / 软坡照样发光），
    // 再乘 mix(1.0, cbFlashMul, tower) 补偿 R9 软云底 / 去密度地板带来的发射密度下降；tower = 0 → 两个 mix 都 ≡ 恒等 → 与 R7 逐位相同
    expect(ray).toContain('let dFlash = mix(d, max(d, VC_CB_FLASH_SKEL * clamp(sdf / VC_CB_FLASH_SDF, 0.0, 1.0)), tower);');
    // W6（波 D 轨 B）+ R2 根因二：旧式 flash0 的乘积链保留，但驱动源为 boltDrive = max(vc.misc.x, directional) ——
    // directional == 0（未调用 / null / 强度 0）→ max(vc.misc.x, 0) ≡ vc.misc.x（misc.x ∈ [0,1]）→ 与引入前逐位同式；
    // 直接 bolt.strike()（legacy 整层闪 = 0）→ drive = directional → 云仍按方位项独立发光（不再 0 × flashAtten = 0）。
    // gain 18 / cbFlashMul 2.1 / flashMask / dFlash 一个不改；flash0 = flashBase × flashAtten（方位权重）。
    expect(ray).toContain('let boltDrive = max(vc.misc.x, directional);');
    expect(ray).toContain('let flashBase = boltDrive * VC_FLASH_GAIN * flashMask * dFlash * mix(1.0, VC_CB_FLASH_MUL, tower);');
    expect(ray).toContain('let flash0 = flashBase * flashAtten;');
    expect(ray).toContain('let flash = flash0 / (1.0 + flash0 / VC_FLASH_CAP);');
    // 依赖顺序：directional → boltDrive → flashBase → flash0（都在同一步循环内，紧邻）
    expect(ray.indexOf('let directional = clamp(vc.bolt.w, 0.0, 1.0);')).toBeLessThan(ray.indexOf('let boltDrive = max(vc.misc.x, directional);'));
    expect(ray.indexOf('let boltDrive = max(vc.misc.x, directional);')).toBeLessThan(ray.indexOf('let flashBase = boltDrive * VC_FLASH_GAIN'));
    expect(ray.indexOf('let flashBase = boltDrive * VC_FLASH_GAIN')).toBeLessThan(ray.indexOf('let flash0 = flashBase * flashAtten;'));
    expect(ray).not.toContain('let flashBase = vc.misc.x * VC_FLASH_GAIN'); // 不得回到只吃 legacy 整层（bolt-only 时恒 0 → 方位项无光）
    expect(ray).not.toContain('let flashBase = vc.misc.x * VC_FLASH_GAIN * flashMask * d;'); // 旧式（无 R9b 补偿）不得回退
    expect(ray).not.toContain('let flash0 = vc.misc.x * VC_FLASH_GAIN * flashMask * dFlash * mix(1.0, VC_CB_FLASH_MUL, tower);'); // flash0 不得绕过方位权重
    // 全段只有一处写给 flashBase / flash0（无绕过 boltDrive 的旁路）
    expect(ray.match(/let flashBase = /g)).toHaveLength(1);
    expect(ray.match(/let flash0 = /g)).toHaveLength(1);
    expect(ray.match(/let boltDrive = /g)).toHaveLength(1);
    // vc.misc.x 只在两处被读：形状采样门控（零散云天气底场的按需采样 `vc.misc.x > 1e-3`）+ 这里的 boltDrive；
    // 不再作为发光乘数直接出现（旧 `vc.misc.x * VC_FLASH_GAIN` 已被 boltDrive 取代）
    expect(ray.match(/vc\.misc\.x/g)).toHaveLength(2);
    expect(ray).toContain('vc.misc.x > 1e-3');
    expect(ray).not.toMatch(/vc\.misc\.x\s*\*\s*VC_FLASH_GAIN/);
    expect(ray).toContain('let tone = mix(vec3<f32>(1.0, 1.0, 1.0), VC_DECK_TONE, deckW);');
    // E2-R2：放电通道（解析求交版）发光不再加进散射源 S（旧 `+ discharge` 已删，避免与循环内 wStep 叠加）；S 回到纯云散射式
    expect(ray).toContain('let discharge0 = (vec3<f32>(0.78, 0.86, 1.0) * chanA * VC_DISCHARGE_CORE_GAIN + vec3<f32>(0.45, 0.60, 1.0) * haloA * VC_DISCHARGE_HALO_GAIN) * boltDrive;');
    expect(ray).toContain('let dischargeE = discharge0 / (1.0 + discharge0 / VC_DISCHARGE_CAP);');
    expect(ray).toContain('let S = (vc.sunColor.rgb * (lit + rim) + ambient) * tone + vec3<f32>(0.8, 0.85, 1.0) * flash;');
    expect(ray).not.toContain('* flash + discharge;'); // 不得回到 R1 的「加进 S」路径（与循环内 emissive 双计、且被 scat 权重抹淡）
    expect(ray).not.toContain('chanSum'); // R1 逐步进高斯求和已被解析版取代
    expect(ray).not.toContain('haloSum');
    // W6（波 D 轨 B）云内方位照亮（R2：水平距离 = 云塔到雷击通道轴的东 / 北距离；三维距离恒 ≥ ~3.6 km 的实测坑见注释）：
    // 采样点 p 与落点 vc.bolt.xyz 同为锚点局部 ENU 米 → dH = |p.xy − bolt.xy|（不含 z，垂直方向不拉远）
    expect(ray).toContain('let boltDhM = length(p.xy - vc.bolt.xyz.xy);');
    expect(ray).toContain('let boltRel = boltDhM / VC_BOLT_RADIUS_M;');
    expect(ray).toContain('let boltAtten = VC_BOLT_BASE + VC_BOLT_GAIN * exp(-(boltRel * boltRel));');
    expect(ray).not.toContain('distance(p, vc.bolt.xyz)'); // 不得回到三维距离（落点地面 / 云底 3900 m → 恒 ≥ 3.6 km → 权重近均匀且偏暗）
    expect(ray).toContain('let directional = clamp(vc.bolt.w, 0.0, 1.0);');
    expect(ray).toContain('let flashAtten = select(1.0, mix(1.0, boltAtten, directional) + haloA * VC_DISCHARGE_ION_GAIN * directional, directional > 0.0);'); // E2-R2 电离晕加成（解析 haloA，每像素常量）
    // 方位项只乘在 flash0 上（不改 flashMask / dFlash / flash 软上限 / 色调 / 合成式）；旧常数原值不动
    expect(ray).not.toContain('flashMask * dFlash * flashAtten');
    expect(ray).toContain('const VC_FLASH_GAIN: f32 = 18.0;');
    expect(ray).toContain('const VC_CB_FLASH_MUL: f32 = 2.1;');
    expect(ray).toContain('const VC_FLASH_CAP: f32 = 1.8;');
    expect(ray).not.toContain('?'); // 无三元（select 代替）
    // F6：compute 的方区中心 = (uv − 0.5)·extent + vc.profile3.yz（CPU 算好的太阳上投偏移）；与消费方 96 B UBO 的 planeCenter 同中心
    const sh = blankWgslComments(VC_SHADOW_WGSL);
    expect(sh).toContain('let planeM = (uv01 - vec2<f32>(0.5)) * vc.blend.z + vc.profile3.yz;');
    expect(effectSrc).toContain('set4(O.profile3, profile.bottomLift, shadow.offE, shadow.offN, deckWeight(this._coverage));');
    expect(effectSrc).toContain('const offE = dx * s * midAlt;');
    expect(effectSrc).toContain('const offN = dy * s * midAlt;');
    expect(effectSrc).toContain('const extent = Math.max(this._shadowExtentM, 2 * (C.shadowGroundHalfM + s * C.shadowTerrainMaxM));');
  });

  it('源码守卫（R6-A 云盖不透明 · R6-B 结构场）：层底密度地板 + 侵蚀后密度下限（不靠透明度做层次）；结构场 vcDeckStruct 三路调制 + 云盖色调 / 雾色权重', () => {
    const ray = blankWgslComments(VC_RAY_WGSL);
    const C = VC_CALIBRATION;
    // R6-A：云盖（coverage > VC_DECK_COVER）走单独的底坡（密度地板 VC_DECK_BASE）与密度下限（VC_DECK_FLOOR）→ 掠射视线不穿坡、侵蚀不掏空
    expect(ray).toContain('let bottomDeck = mix(ramp, mix(VC_DECK_BASE, 1.0, ramp), deckW);');
    expect(ray).toContain('let floorD = VC_DECK_FLOOR * clamp(sdf / 0.4, 0.0, 1.0);');
    expect(ray).toContain('return mix(d, max(d, floorD), deckW * floorW);');
    expect(C.deckBase).toBe(0.55);
    expect(C.deckFloor).toBe(0.5);
    // 云盖 profile 不用透明度做层次：bottomLift 0（不抬云底）、bottomGrad ≤ 0.025（≈100 m 内满密度）
    for (const t of ['stratus', 'cumulonimbus'] as const) {
      expect(cloudTypeProfile(t).bottomLift).toBe(0);
      expect(cloudTypeProfile(t).bottomGrad).toBeLessThanOrEqual(0.025);
    }
    // R7-A：deckW = smoothstep(deckWLo, deckWHi, coverage) 由 CPU 算（纯函数 deckWeight），满云量的雨 / 雷暴 deckW = 1 → R6-A 的不透明保证逐位保持；
    // 过渡带内单调连续；多云 0.45 → 0
    expect(deckWeight(1)).toBe(1);
    expect(deckWeight(0.9)).toBe(1);
    expect(deckWeight(0.45)).toBe(0);
    expect(deckWeight(0.6)).toBe(0);
    let prevW = 0;
    for (let c = 0.6; c <= 1.0001; c += 0.01) {
      const w = deckWeight(c);
      expect(w).toBeGreaterThanOrEqual(prevW - 1e-12);
      expect(w).toBeGreaterThanOrEqual(0);
      expect(w).toBeLessThanOrEqual(1);
      expect(w).toBeCloseTo(deckWeight(c - 1e-4) + (deckWeight(c + 1e-4) - deckWeight(c - 1e-4)) * 0.5, 4); // 无台阶（中点 = 邻域均值）
      prevW = w;
    }
    // WGSL 里不再有任何以云量为条件的分支（旧 `vc.cover.x > VC_DECK_COVER` 开关已删）
    expect(ray).not.toMatch(/vc\.cover\.x\s*[<>]=?\s*VC_/);
    expect(ray).not.toContain('isDeck');
    // R6-B：结构场 vcDeckStruct（形状纹理 × deckStructFreq、竖向切片 0.71、错位偏移）—— 与云量无关，云盖形状返回它而不是天气底场
    const ds = /\nfn vcDeckStruct\([\s\S]*?\n\}/.exec(ray);
    expect(ds, 'vcDeckStruct 不存在').not.toBeNull();
    expect(ds![0]).toContain('* VC_STRUCT_FREQ + vec3<f32>(');
    expect(ds![0]).toContain('return smoothstep(VC_STRUCT_LO, VC_STRUCT_HI, b);');
    expect(ray).toContain('if (deckW > 1e-3) { sS = vcDeckStruct(p.x, p.y); }');
    expect(ray).toContain('let w = mix(smoothstep(VC_WEATHER_LO, VC_WEATHER_HI, bw), smoothstep(VC_WEATHER_LO, VC_WEATHER_HI, sS), deckW);');
    expect(ray).not.toContain('vcCellShade');
    // 三路调制：环境 × mix(BRIGHT, DARK, st)；侵蚀量 × mix(ERODE_GAP, ERODE_CORE, deckS)；光 march τL × mix(EXT_GAP, EXT_CORE, st)
    expect(ray).toContain('let erodeScale = mix(1.0, mix(VC_STRUCT_ERODE_GAP, VC_STRUCT_ERODE_CORE, deckS), deckW) * towerErode;');
    expect(ray).toContain('let stBase = pow(clamp(strS, 0.0, 1.0), VC_STRUCT_GAMMA);');
    expect(ray).toContain('let leakDeck = mix(VC_STRUCT_EXT_GAP, VC_STRUCT_EXT_CORE, st);');
    expect(ray).toContain('let deckCell = mix(VC_STRUCT_BRIGHT, VC_STRUCT_DARK, st);');
    expect(C.deckStructBright).toBeGreaterThan(C.deckStructDark * 5); // 亮槽 / 暗团块的线性亮度比 > 5
    expect(C.deckStructExtGap).toBeLessThan(C.deckStructExtCore * 0.1); // 槽里 τL 被压到 ~1/14 → 漫射光透得进来
    expect(C.deckStructGamma).toBeGreaterThan(0);
    expect(C.deckStructGamma).toBeLessThan(1);
    // 积雨云塔（R7-B）：柱间（w → 0）顶部起点 × (1 − 0.55·tw)、终点压低 VC_TOWER_DROP·tw；tw = clamp(anvil / 0.35)（层云 / 积云 → 0 逐位不变）
    expect(ray).toContain('let tw = clamp(vc.profile.w / 0.35, 0.0, 1.0);');
    expect(ray).toContain('let startEff = vc.profile.y * (1.0 - 0.55 * tw * (1.0 - w));');
    expect(ray).toContain('let drop = VC_TOWER_DROP * tw * (1.0 - w);');
    expect(ray).toContain('let endEff = max(vc.profile2.x - drop, startEff + 0.10);');
    expect(C.towerDrop).toBe(0.60);
    // 对流柱 / 云砧亮度（R9）：柱掩码 towerM = smoothstep(towerLo, towerHi, S) 直接作积雨云的 st（旧的 topBright 柱顶撤压暗已删，环境项改由 cbCell 按高度给）
    expect(ray).toContain('let towerM = smoothstep(VC_TOWER_LO, VC_TOWER_HI, strS);');
    expect(ray).toContain('let st = mix(stBase, towerM, tower);');
    expect(ray).not.toContain('VC_TOP_BRIGHT');
    expect((C as unknown as Record<string, unknown>).topBright).toBeUndefined();
    expect(C.towerLo).toBe(0.42);
    expect(C.towerHi).toBe(0.80);
    expect(C.towerHi).toBeGreaterThan(C.towerLo);
    expect(C.deckStructBright).toBeGreaterThan(C.deckStructDark * 5); // 柱间亮盖 / 暗柱体的线性亮度比 > 5
    // 色调：中性偏冷灰（R ≤ G ≤ B 且 R < 1）；远场雾色权重对云盖 × deckAerialScale（< 1 → 不被雾色洗平）
    expect(C.deckTone[0]).toBeLessThan(1);
    expect(C.deckTone[0]).toBeLessThan(C.deckTone[1]);
    expect(C.deckTone[1]).toBeLessThan(C.deckTone[2]);
    expect(ray).toContain('const VC_DECK_TONE = vec3<f32>(0.93, 0.98, 1.07);');
    expect(C.deckAerialScale).toBeGreaterThan(0);
    expect(C.deckAerialScale).toBeLessThan(0.6);
  });

  it('源码守卫（R5 形状 / 密度模型）：各向同性三维团块 + 中频第二倍频 + 乘式高度剖面 + 盒式 mip；旧的阈值抬升 / 竖向拉伸 2.5 不再出现', () => {
    const ray = blankWgslComments(VC_RAY_WGSL);
    expect(ray).not.toContain('vcTopGrad');
    expect(ray).not.toContain('vcBottomRamp');
    expect(VC_CALIBRATION.shapeVerticalStretch).toBeLessThanOrEqual(1.5);
    expect(VC_CALIBRATION.shapeVerticalStretch).toBeGreaterThanOrEqual(1.0);
    // 纹理 mip：_createNoise3D 建 VC_NOISE_MIP_LEVELS 级并逐级盒式降采样；采样器 mipmapFilter linear
    expect(effectSrc).toContain('mipLevelCount: levels');
    expect(effectSrc).toContain("mipmapFilter: 'linear'");
    expect(effectSrc).toContain('out[o + c] = (sum + 4) >> 3;');
    expect(effectSrc).toContain('set4(O.ambientCol, this._ambient[0] * ambK, this._ambient[1] * ambK, this._ambient[2] * ambK, C.shapeLod);');
  });

  it('源码守卫（R2 主会话回读反馈）：大尺度天气调制——形状纹理低频再采一次抬阈值，只随水平位置变、随风漂移、coverage = 1 不生效', () => {
    const ray = blankWgslComments(VC_RAY_WGSL);
    // 频率 = weatherFreq（特征放大 7 倍）、固定竖向切片 0.37、切片偏移 = VC_CALIBRATION.weatherOffU/V（R5：底场函数改名 vcWeatherBase）
    const mask = /\nfn vcWeatherBase\([\s\S]*?\n\}/.exec(ray);
    expect(mask, 'vcWeatherBase 不存在').not.toBeNull();
    const body = mask![0];
    expect(body).toContain('let uvw = vec3<f32>((px - vc.windOff.x) * vc.shapeCfg.x, (py - vc.windOff.y) * vc.shapeCfg.x, 0.37)');
    expect(body).toContain('* VC_WEATHER_FREQ + vec3<f32>(');
    const off = /\* VC_WEATHER_FREQ \+ vec3<f32>\(([^)]*)\)/.exec(body);
    expect(off, '切片偏移写法变了').not.toBeNull();
    const [ou, ov, oz] = off![1].split(',').map((s) => Number(s.trim()));
    expect(ou).toBeCloseTo(VC_CALIBRATION.weatherOffU, 6);
    expect(ov).toBeCloseTo(VC_CALIBRATION.weatherOffV, 6);
    expect(oz).toBe(0); // 竖向切片偏移恒 0（切片 = weatherSliceZ × weatherFreq）
    expect(body).toContain('textureSampleLevel(vcShape, vcNoiseSamp, uvw, vc.ambientCol.w)');
    expect(body).toContain('let lowFbmW = sw.g * 0.625 + sw.b * 0.25 + sw.a * 0.125;');
    expect(body).toContain('return clamp(vcRemap(sw.r, lowFbmW - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);');
    expect(body).not.toContain('vcDetail'); // 天气强度只读形状纹理
    // W（云带 / 晴区）由天气底场派生；云盖把同一槽位（第二返回值）连续换成结构场（R7-A：mix 按 deckW）
    expect(ray).toContain('let w = mix(smoothstep(VC_WEATHER_LO, VC_WEATHER_HI, bw), smoothstep(VC_WEATHER_LO, VC_WEATHER_HI, sS), deckW);');
    // 1/7 频率 → 水平特征周期 = shapePeriodM / weatherFreq ≈ 84 km（15–40 km 量级的云带 / 晴区）
    const periodKm = VC_CALIBRATION.shapePeriodM / VC_CALIBRATION.weatherFreq / 1000;
    expect(periodKm).toBeGreaterThan(60);
    expect(periodKm).toBeLessThan(110);
  });

  it('不变量：WGSL 常量 ↔ VC_CALIBRATION 同名项逐值相等（两处各写一份，改一处必须同步）', () => {
    const code = blankWgslComments(VC_RAY_WGSL);
    const wgslConst = (name: string): number => {
      const m = new RegExp(`const\\s+${name}\\s*:\\s*f32\\s*=\\s*([0-9.eE+-]+)\\s*;`).exec(code);
      expect(m, `WGSL 常量 ${name} 不存在`).not.toBeNull();
      return Number(m![1]);
    };
    const pairs: ReadonlyArray<readonly [string, string]> = [
      ['VC_BILLOW_GAIN', 'billowGain'], ['VC_MS_A', 'msA'], ['VC_MS_B', 'msB'],
      ['VC_AMBIENT_BOTTOM', 'ambientBottom'], ['VC_AMBIENT_TOP', 'ambientTop'], ['VC_AMBIENT_DEPTH', 'ambientDepthK'],
      ['VC_AMBIENT_CORE', 'ambientCore'], ['VC_FLASH_GAIN', 'flashGain'], ['VC_TAU_EXIT', 'tauExit'],
      ['VC_FADE_START', 'fadeStart'], ['VC_AERIAL_DIST', 'aerialDistM'], ['VC_AERIAL_GAIN', 'aerialGain'],
      ['VC_LOD_START_M', 'lodStartM'], ['VC_LOD_FULL_M', 'lodFullM'], ['VC_LOD_ERODE', 'lodErode'],
      ['VC_RENDER_MAX_M', 'renderMaxM'],
      // R7 新增（塔 / 闪电软上限 / 云盖权重过渡带由 TS 端 deckWeight 使用，无 WGSL 同名常量）
      ['VC_TOWER_LO', 'towerLo'], ['VC_TOWER_HI', 'towerHi'], ['VC_FLASH_CAP', 'flashCap'],
      // R9 积雨云真三维单体（几何 / 光照 / 银边 / 渐隐）
      ['VC_TOWER_LEAK', 'towerLeak'], ['VC_CB_TOWER_ERODE', 'cbTowerErode'], ['VC_CB_FLOOR_TOP_LO', 'cbFloorTopLo'], ['VC_CB_FLOOR_TOP_HI', 'cbFloorTopHi'],
      ['VC_CB_BASE_LIFT', 'cbBaseLift'], ['VC_CB_BASE_GRAD', 'cbBaseGrad'], ['VC_CB_VEIL', 'cbVeil'], ['VC_CB_TOP_SOFT', 'cbTopSoft'],
      ['VC_CB_TOP_LO', 'cbTopLo'], ['VC_CB_TOP_HI', 'cbTopHi'], ['VC_CB_DOME_LO', 'cbDomeLo'], ['VC_CB_DOME_HI', 'cbDomeHi'],
      ['VC_ANVIL_LO', 'anvilLo'], ['VC_ANVIL_HI', 'anvilHi'], ['VC_ANVIL_BOT', 'anvilBot'], ['VC_ANVIL_TOP', 'anvilTop'],
      ['VC_ANVIL_TOP_DROP', 'anvilTopDrop'], ['VC_CB_ANVIL_TOP_SOFT', 'cbAnvilTopSoft'], ['VC_CB_FADE_TOP', 'cbFadeTop'], ['VC_CB_END_FADE_LO', 'cbEndFadeLo'],
      ['VC_CB_TOP_CAP', 'cbTopCap'],
      ['VC_CB_LID_AMB', 'cbLidAmb'], ['VC_CB_LID_TOP', 'cbLidTop'], ['VC_CB_LID_H', 'cbLidH'], ['VC_CB_TOWER_AMB', 'cbTowerAmb'], ['VC_CB_TOP_AMB', 'cbTopAmb'],
      ['VC_CB_TOP_LIT_LO', 'cbTopLitLo'], ['VC_CB_TOP_LIT_HI', 'cbTopLitHi'], ['VC_CB_RIM_GAIN', 'cbRimGain'], ['VC_CB_RIM_POW', 'cbRimPow'], ['VC_CB_RIM_K', 'cbRimK'],
      ['VC_CB_RIM_PROBE_M', 'cbRimProbeM'], ['VC_CB_RIM_SIDE', 'cbRimSide'],
      // R9b 闪电内照亮补偿（发射密度骨架下限 + 倍率）
      ['VC_CB_FLASH_MUL', 'cbFlashMul'], ['VC_CB_FLASH_SKEL', 'cbFlashSkel'], ['VC_CB_FLASH_SDF', 'cbFlashSdf'],
      ['VC_WEATHER_FREQ', 'weatherFreq'], ['VC_WEATHER_LO', 'weatherLo'], ['VC_WEATHER_HI', 'weatherHi'], ['VC_WEATHER_GAP', 'weatherGap'],
      // R6 新增（结构场 / 云盖不透明 / 塔 / 色调）
      ['VC_STRUCT_FREQ', 'deckStructFreq'], ['VC_STRUCT_LO', 'deckStructLo'], ['VC_STRUCT_HI', 'deckStructHi'],
      ['VC_STRUCT_BRIGHT', 'deckStructBright'], ['VC_STRUCT_DARK', 'deckStructDark'],
      ['VC_STRUCT_ERODE_GAP', 'deckStructErodeGap'], ['VC_STRUCT_ERODE_CORE', 'deckStructErodeCore'],
      ['VC_STRUCT_EXT_GAP', 'deckStructExtGap'], ['VC_STRUCT_EXT_CORE', 'deckStructExtCore'], ['VC_STRUCT_GAMMA', 'deckStructGamma'],
      ['VC_DECK_BASE', 'deckBase'], ['VC_DECK_FLOOR', 'deckFloor'], ['VC_TOWER_DROP', 'towerDrop'], ['VC_DECK_AERIAL_SCALE', 'deckAerialScale'],
      ['VC_SUN_SOFT_CAP', 'sunSoftCap'],
      ['VC_MS_DIFF_C', 'msDiffC'], ['VC_MS_DIFF_T', 'msDiffT'], ['VC_MS_DIFF_P', 'msDiffP'],
      ['VC_FLASH_CORE', 'flashCore'], ['VC_DECK_LIGHT_LOD', 'deckLightLod'], ['VC_DECK_LIT_CAP', 'deckLitCap'],
      ['VC_SHAPE_OCT2_FREQ', 'shapeOct2Freq'], ['VC_SHAPE_OCT2_AMP', 'shapeOct2Amp'], ['VC_SHAPE_OCT2_MID', 'shapeOct2Mid'],
    ];
    const cal = VC_CALIBRATION as unknown as Record<string, number>;
    for (const [w, c] of pairs) {
      expect(typeof cal[c], `VC_CALIBRATION.${c} 应为数值`).toBe('number');
      expect(wgslConst(w), `${w} ↔ VC_CALIBRATION.${c}`).toBeCloseTo(cal[c], 9);
    }
    expect(wgslConst('VC_MS_B2')).toBeCloseTo(Math.pow(VC_CALIBRATION.msB, 2), 9);
    expect(wgslConst('VC_MS_B3')).toBeCloseTo(Math.pow(VC_CALIBRATION.msB, 3), 9);
    expect(wgslConst('VC_INV_4PI')).toBeCloseTo(1 / (4 * Math.PI), 9);
  });

  it('不变量（R5 标定钉值）：LOD / 淡出 / 云盖判据 / 形状 / 光照 / 闪电 / 云影常数；相互量级自洽', () => {
    const C = VC_CALIBRATION;
    expect(C.lodStartM).toBe(18000);
    expect(C.lodFullM).toBe(45000);
    expect(C.lodErode).toBe(0.9);
    expect(C.renderMaxM).toBe(55000);
    // R7：deckCover(0.8) 硬阈值已删 → 连续权重过渡带 deckWLo → deckWHi（CPU 的 deckWeight）；塔 / 闪电软上限
    expect((C as unknown as Record<string, unknown>).deckCover).toBeUndefined();
    expect(C.deckWLo).toBe(0.64);
    expect(C.deckWHi).toBe(0.90);
    expect(C.deckWLo).toBeLessThan(C.deckWHi);
    expect(C.deckWLo).toBeGreaterThan(0.6); // 多云（0.6 → 阈值表控制点）仍是纯零散云
    expect(C.deckWHi).toBeLessThanOrEqual(0.9); // 雪 0.9 已是纯云盖
    expect(C.flashGain).toBe(18.0);
    expect(C.flashCap).toBe(1.8);
    // R6 重标定（结构场 / 云盖不透明 / 塔 / 色调）；R6 起 cellDark / cellLo / cellHi（旧二值单体明暗）已删除，换成结构场三路调制
    expect(C.deckStructFreq).toBe(1.1);
    expect(C.deckStructLo).toBe(0.70);
    expect(C.deckStructHi).toBe(0.95);
    expect(C.deckStructBright).toBe(2.2);
    expect(C.deckStructDark).toBe(0.03);
    expect(C.deckStructErodeGap).toBe(1.6);
    expect(C.deckStructErodeCore).toBe(0.55);
    expect(C.deckStructExtGap).toBe(0.07);
    expect(C.deckStructExtCore).toBe(1.3);
    expect(C.deckStructGamma).toBe(0.45);
    expect(C.deckBase).toBe(0.55);
    expect(C.deckFloor).toBe(0.5);
    expect(C.towerDrop).toBe(0.60);
    expect(C.towerLo).toBe(0.42);
    expect(C.towerHi).toBe(0.80);
    expect((C as unknown as Record<string, unknown>).topBright).toBeUndefined();
    // R9 积雨云真三维单体（标定钉值：改数 = 改观感，需同步真机截图）
    expect(C.towerLeak).toBe(0.6);
    expect(C.cbTowerErode).toBe(0.7);
    expect(C.cbFloorTopLo).toBe(0.36);
    expect(C.cbFloorTopHi).toBe(0.50);
    expect(C.cbBaseLift).toBe(0.075);
    expect(C.cbBaseGrad).toBe(0.06);
    expect(C.cbVeil).toBe(0.012);
    expect(C.cbTopSoft).toBe(0.12);
    expect(C.cbTopLo).toBe(0.84);
    expect(C.cbTopHi).toBe(1.0);
    expect(C.cbDomeLo).toBe(0.30);
    expect(C.cbDomeHi).toBe(0.70);
    expect(C.anvilLo).toBe(0.25);
    expect(C.anvilHi).toBe(0.55);
    expect(C.anvilBot).toBe(0.58);
    expect(C.anvilTop).toBe(0.68);
    expect(C.anvilTopDrop).toBe(0.32);
    expect(C.cbAnvilTopSoft).toBe(0.18);
    expect(C.cbFadeTop).toBe(0.55);
    expect(C.cbEndFadeLo).toBe(0.35);
    expect(C.cbTopCap).toBe(0.6);
    // R9 调参时柱底 / 柱顶两个上限都收敛到 0.6 → 已合并成常数（不再有按高度的 smoothstep 插值与 cbBaseCap / cbCapLo / cbCapHi）
    for (const gone of ['cbBaseCap', 'cbCapLo', 'cbCapHi', 'topBright']) {
      expect((C as unknown as Record<string, unknown>)[gone], gone).toBeUndefined();
    }
    expect(C.cbLidAmb).toBe(2.4);
    expect(C.cbLidTop).toBe(0.5);
    expect(C.cbLidH).toBe(0.30);
    expect(C.cbTowerAmb).toBe(0.03);
    expect(C.cbTopAmb).toBe(1.0);
    expect(C.cbTopLitLo).toBe(0.60);
    expect(C.cbTopLitHi).toBe(0.95);
    expect(C.cbRimGain).toBe(1.6);
    expect(C.cbRimPow).toBe(3.0);
    expect(C.cbRimK).toBe(0.012);
    expect(C.cbRimProbeM).toBe(600.0);
    expect(C.cbRimSide).toBe(0.25);
    // R9b 闪电内照亮补偿
    expect(C.cbFlashMul).toBe(2.1);
    expect(C.cbFlashSkel).toBe(0.3);
    expect(C.cbFlashSdf).toBe(0.012);
    expect(C.deckTone).toEqual([0.93, 0.98, 1.07]);
    expect(C.deckAerialScale).toBe(0.45);
    expect((C as unknown as Record<string, unknown>).cellDark).toBeUndefined();
    // R5 重标定（标定钉值：改数 = 改观感，需同步真机截图）
    expect(C.ambientCore).toBe(0.5);
    expect(C.ambientBottom).toBe(0.7);
    expect(C.ambientDepthK).toBe(0.15);
    expect(C.fadeStart).toBe(0.86);
    expect(C.aerialDistM).toBe(48000);
    expect(C.aerialGain).toBe(0.5);
    expect(C.sunCal).toBe(0.45);
    expect(C.ambientCal).toBe(0.53);
    expect(C.detailPeriodM).toBe(600);
    expect(C.shapePeriodM).toBe(12000);
    expect(C.shapeVerticalStretch).toBe(1.25);
    expect(C.shapeLod).toBe(0.75);
    expect(C.shapeOct2Freq).toBe(3.0);
    expect(C.shapeOct2Amp).toBe(0.5);
    expect(C.shapeOct2Mid).toBe(0.84);
    expect(C.densityScale).toBe(0.06);
    expect(C.densityGain).toBe(1.15);
    expect(C.phaseG1).toBe(0.6);
    expect(C.msB).toBe(0.9);
    expect(C.octaves).toBe(4);
    expect(C.sunSoftCap).toBe(0.06);
    expect(C.msDiffC).toBe(0.35);
    expect(C.msDiffT).toBe(6.0);
    expect(C.msDiffP).toBe(1.6);
    expect(C.deckLightLod).toBe(0.6);
    expect(C.deckLitCap).toBe(0.12);
    expect(C.flashGain).toBe(18.0);
    expect(C.flashCore).toBe(0.6);
    expect(C.shadowExtinctionK).toBe(0.015);
    expect(C.shadowGroundHalfM).toBe(6500);
    expect(C.shadowTerrainMaxM).toBe(4800);
    expect(C.shadowMaxSlope).toBe(3.0);
    // 形状平滑：mip 0.75（两级之间）；第二倍频 ≥ 2（中频团块）；竖向拉伸 ≤ 1.5（各向同性）
    expect(C.shapeLod).toBeGreaterThan(0.2);
    expect(C.shapeLod).toBeLessThan(1.2);
    expect(C.shapeOct2Freq).toBeGreaterThanOrEqual(2);
    // 软上限 < 多重散射基座（单次散射不再是亮度主角）；漫射泄漏在 τL = 10 处 ≥ 三重 MS 项（0.078 vs 0.022 → 厚云内仍有随厚度渐暗的太阳光）
    expect(C.sunSoftCap).toBeLessThan(C.msDiffC / Math.pow(1 + 10 / C.msDiffT, C.msDiffP));
    const b = C.msB, a = C.msA;
    const ms10 = (1 / (4 * Math.PI)) * (b * Math.exp(-a * 10) + b * b * Math.exp(-a * a * 10) + b * b * b * Math.exp(-a * a * a * 10));
    expect(C.msDiffC / Math.pow(1 + 10 / C.msDiffT, C.msDiffP)).toBeGreaterThan(ms10 * 2);
    // 云影：144 页太阳（仰角 32°，cot = 1.6）下需覆盖的半边长 = groundHalf + cot·terrainMax ≈ 14.2 km → 生效边长 ≈ 28.4 km（> 缺省 24576，自动放大）
    expect(C.shadowGroundHalfM + 1.6 * C.shadowTerrainMaxM).toBeGreaterThan(24576 / 2);
    expect(2 * (C.shadowGroundHalfM + 1.6 * C.shadowTerrainMaxM)).toBeLessThan(30000);
    expect(C.shadowExtinctionK).toBeLessThan(0.04); // R5：更软的 R–τ 映射（云盖阴影不再全饱和 → 有厚薄起伏）
    // 量级自洽：LOD 起点 < 满 LOD；renderMax 处零散云已混入足够多的霾色（aerial 上限 × 增益 ≥ 0.3），但不到 0.5（不被雾色洗平）
    expect(C.lodStartM).toBeLessThan(C.lodFullM);
    expect(C.renderMaxM).toBeGreaterThanOrEqual(C.lodFullM);
    const maxAerial = (1 - Math.exp(-C.renderMaxM / C.aerialDistM)) * C.aerialGain;
    expect(maxAerial).toBeGreaterThan(0.3);
    expect(maxAerial).toBeLessThan(0.5);
    // 云盖判据落在「满铺预设（雪 0.9 / 阴 0.95 / 雨 1.0）」与「零散云（多云 0.45 / 晴 0.05）」之间
    // 云盖权重过渡带落在「满铺预设（雪 0.9 / 阴 0.95 / 雨 1.0）」之外（它们 deckW = 1）、「零散云（多云 0.45 / 晴 0.05）」之外（deckW = 0）
    expect(C.deckWHi).toBeLessThanOrEqual(0.9);
    expect(C.deckWLo).toBeGreaterThan(0.45);
    // 渐隐区只占窗口末尾一小段（1 − fadeStart ≤ 0.2）：10–25 km 的云主要保留自身颜色，不被雾色整片洗白
    expect(1 - C.fadeStart).toBeLessThanOrEqual(0.2);
    // 细节纹理的 texel（detailPeriodM / 32）在 0.05°/px（1080p 全分辨率）下于 ~21 km 处缩到 1 px → LOD 起点 18 km 与之一致
    const texelM = C.detailPeriodM / 32;
    const onePxDistKm = texelM / Math.tan(0.05 * Math.PI / 180) / 1000;
    expect(onePxDistKm).toBeGreaterThan(15);
    expect(onePxDistKm).toBeLessThan(25);
    expect(Math.abs(C.lodStartM / 1000 - onePxDistKm)).toBeLessThan(4);
  });

  it('不变量：E(τL)（按 WGSL 同式复算，R5：软上限单次散射 + 三重多次散射 + 漫射泄漏）对 τL 单调递减、处处为正；纵深梯度在标定带内', () => {
    const C = VC_CALIBRATION;
    const hg = (cosT: number, g: number): number => (1 - g * g) / (4 * Math.PI * Math.pow(Math.max(1 + g * g - 2 * g * cosT, 1e-4), 1.5));
    const phase = (cosT: number): number => (1 - C.phaseMix) * hg(cosT, C.phaseG1) + C.phaseMix * hg(cosT, C.phaseG2); // mix(HG(g1), HG(g2), phaseMix)
    const a = C.msA;
    const b = C.msB;
    const iso = (tauL: number): number => (1 / (4 * Math.PI)) * (b * Math.exp(-a * tauL) + b * b * Math.exp(-a * a * tauL) + b * b * b * Math.exp(-a * a * a * tauL));
    const diffuse = (tauL: number): number => C.msDiffC / Math.pow(1 + tauL / C.msDiffT, C.msDiffP);
    // 单次散射前向项软上限：s0 → s0 / (1 + s0 / cap)
    const E = (cosT: number, tauL: number): number => { const s0 = phase(cosT) * Math.exp(-tauL); return s0 / (1 + s0 / C.sunSoftCap) + iso(tauL) + diffuse(tauL); };
    // 单调 + 连续：步长 0.01 扫 τL，不允许任何回升
    for (const cosT of [-0.64, 0, 0.6, 0.95]) {
      let prev = Infinity;
      for (let t = 0; t <= 60; t += 0.01) {
        const e = E(cosT, t);
        expect(e).toBeGreaterThan(0);
        expect(e).toBeLessThanOrEqual(prev + 1e-12);
        prev = e;
      }
    }
    // 背光视角（cosT = −0.64）：E(0.5) ≈ 0.49（受光面），往云内是跨数百米的宽渐变：
    // τL 3 → 55%、6 → 33%、12 → 15.5%、20 → 8%、40 → 2.8%（旧 R4 的 b=0.62 两重 MS 在 τL 6 时只剩 4% → 云内死黑、只有边亮）
    const lit = E(-0.64, 0.5);
    expect(lit).toBeGreaterThan(0.45);
    expect(lit).toBeLessThan(0.55);
    const band = (t: number, lo: number, hi: number): void => { const r = E(-0.64, t) / lit; expect(r, `E(${t})/E(0.5)`).toBeGreaterThan(lo); expect(r, `E(${t})/E(0.5)`).toBeLessThan(hi); };
    band(3, 0.5, 0.6);
    band(6, 0.28, 0.36);
    band(12, 0.12, 0.18);
    band(20, 0.06, 0.10);
    band(40, 0.015, 0.04);
    // 软上限：朝太阳（cosT = 0.98）的前向尖峰被压住 —— 不比背光受光面高 1.5 倍以上（旧硬边是 2.69 相函数单位 × e^(−τL) 的无限尖峰）
    expect(E(0.98, 0.0) / lit).toBeGreaterThan(1.05);
    expect(E(0.98, 0.0) / lit).toBeLessThan(1.5);
    // 有上限的单次散射项对总能量占比很小（多次散射 + 漫射主导）：背光 τL 0.5 时 cap 项 ≤ 0.02
    const s0 = phase(-0.64) * Math.exp(-0.5);
    expect(s0 / (1 + s0 / C.sunSoftCap)).toBeLessThan(0.02);
  });

  it('源码守卫：createRenderPipeline ↔ setTargetFormat(format: GPUTextureFormat)（TargetFormatAware 协议）', () => {
    expect(/createRenderPipeline\s*\(/.test(effectSrc)).toBe(true);
    expect(/setTargetFormat\s*\(\s*\w+\s*:\s*GPUTextureFormat\s*\)/.test(effectSrc)).toBe(true);
    expect(effectSrc).toContain("readonly taaLayer = 'scene' as const");
    // 自持 RT 的 ray 管线格式写死（rgba16float + r16float）；写场景 target 的合成管线才读 _targetFormat
    expect(effectSrc).toContain("targets: [{ format: 'rgba16float' }, { format: 'r16float' }]");
    expect(effectSrc).toContain('format: this._targetFormat ?? this._context.preferredFormat,');
    expect(effectSrc).toContain("dstFactor: 'one-minus-src-alpha'");
  });

  it('源码守卫：destroy() 对每个 GPUBuffer / GPUTexture / GPUSampler / Pipeline 字段都 destroy() 或置 null', () => {
    const fields = [...effectSrc.matchAll(
      /private (?:readonly )?(_\w+)\s*:\s*(GPUBuffer|GPUTexture|GPUSampler|GPURenderPipeline|GPUComputePipeline)\s*\|\s*null/g,
    )].map((m) => ({ name: m[1], type: m[2] }));
    expect(fields.length).toBeGreaterThanOrEqual(15);
    const types = new Set(fields.map((f) => f.type));
    for (const t of ['GPUBuffer', 'GPUTexture', 'GPUSampler', 'GPURenderPipeline', 'GPUComputePipeline']) {
      expect(types.has(t), `字段登记漏了 ${t}`).toBe(true);
    }
    const body = /destroy\(\): void \{([\s\S]*?)\n  \}\n/.exec(effectSrc);
    expect(body, 'destroy 方法体').not.toBeNull();
    const text = body![1];
    for (const f of fields) {
      if (f.type === 'GPUBuffer' || f.type === 'GPUTexture') {
        expect(text, `${f.name} 未 destroy()`).toContain(`this.${f.name}?.destroy();`);
      } else {
        expect(text, `${f.name} 未置 null`).toContain(`this.${f.name} = null;`);
      }
    }
  });

  it('源码守卫：噪声与渲染路径无随机源（去掉注释后的 CloudNoise / VolumetricClouds 不出现 Math.random）', () => {
    const code = (s: string): string => s.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
    expect(code(effectSrc)).not.toContain('Math.random');
    expect(code(noiseSrc)).not.toContain('Math.random');
    expect(code(effectSrc)).not.toMatch(/\bDate\.now\b/); // 时间只来自 execute 的 time 参数（由 Scene 统一给）
  });

  it('不变量（R9）：tw = anvil / 0.35 = 0（层云 / 积云）时形状密度与 R7 原式逐位相同——R9 的每个新项都必须被 tw 门控', () => {
    const m = makeShapeMirror();
    const C = VC_CALIBRATION;
    const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
    const smooth = (a: number, b: number, x: number): number => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
    // R7 原式（R9 之前 spec 镜像的写法，逐运算照抄）：bottom = mix(ramp, mix(deckBase, 1, ramp), deck)；P = bottom·(fall + (1 − fall)·topWeight)
    const r7sdf = (xM: number, yM: number, h: number, p: Profile, thr: number, coverage: number): number => {
      const anvil = Math.min(0.9, Math.max(0, p.anvil));
      const { base } = m.shapeBaseAt(xM, yM, h);
      const gap = C.weatherGap * (1 - clamp01(coverage));
      const lift = Math.min(0.9, Math.max(0, p.bottomLift));
      const deck = deckWeight(coverage) >= 0.999;
      const bw = deck ? m.structS(xM, yM) : ((gap > 1e-4 || lift > 1e-4) ? m.weatherBase(xM, yM) : 0);
      const w = smooth(C.weatherLo, C.weatherHi, bw);
      let t = thr - anvil * 0.12 * smooth(0.6, 1, h);
      if (gap > 1e-4) t += gap * (1 - w);
      t = Math.min(0.999, Math.max(0, t));
      const h0 = lift * (1 - w);
      const ramp = smooth(h0, h0 + Math.max(p.bottomGrad, 1e-3), h);
      const bottom = deck ? C.deckBase + (1 - C.deckBase) * ramp : ramp;
      const tw = anvil / 0.35;
      const startEff = p.topStart * (1 - 0.55 * tw * (1 - w));
      const endEff = Math.max(p.topEnd - C.towerDrop * tw * (1 - w), startEff + 0.10);
      const fall = 1 - smooth(startEff, endEff, h);
      return clamp01((base - t) / Math.max(1 - t, 1e-3)) * bottom * (fall + (1 - fall) * clamp01(p.topWeight));
    };
    const cases: ReadonlyArray<readonly [Profile, number]> = [
      [cloudTypeProfile('stratus'), 1.0], [cloudTypeProfile('stratus'), 0.95], [cloudTypeProfile('stratus'), 0.86],
      [cloudTypeProfile('cumulus'), 0.45], [cloudTypeProfile('cumulus'), 0.05], [cloudTypeProfile('cumulus'), 0.8],
    ];
    let compared = 0;
    for (const [p, coverage] of cases) {
      const thr = Math.min(1, Math.max(0, coverageThreshold(coverage) + p.thresholdBias));
      for (let j = 0; j < 24; j++) for (let i = 0; i < 24; i++) {
        const x = (i - 12) * 517, y = (j - 12) * 731;
        for (let k = 0; k <= 12; k++) {
          const h = k / 12;
          const got = m.sdf(x, y, h, p, thr, coverage);
          expect(Object.is(got, r7sdf(x, y, h, p, thr, coverage)), `${p.anvil}/${coverage} @(${x},${y},h=${h.toFixed(3)}): ${got} vs R7`).toBe(true);
          compared++;
        }
      }
    }
    expect(compared).toBe(6 * 24 * 24 * 13);
  });

  it('状态 / 转移（R9）：积雨云强度 tw = anvil / 0.35 连续——anvil 0 → 0.35 时形状密度逐点无台阶，端点分别落在层云式与积雨云式', () => {
    const m = makeShapeMirror();
    const cb = cloudTypeProfile('cumulonimbus');
    const st = cloudTypeProfile('stratus');
    const thr = Math.min(1, Math.max(0, coverageThreshold(1) + cb.thresholdBias));
    const N = 36;
    let worst = 0;
    for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) {
      const x = (i - 8) * 701, y = (j - 8) * 533;
      for (let k = 0; k <= 10; k++) {
        const h = k / 10;
        let prev = Number.NaN;
        for (let a = 0; a <= N; a++) {
          const p = { ...cb, anvil: 0.35 * a / N };
          const v = m.sdf(x, y, h, p, thr, 1);
          expect(Number.isFinite(v)).toBe(true);
          if (a > 0) worst = Math.max(worst, Math.abs(v - prev));
          prev = v;
        }
      }
    }
    // 没有台阶：tw 每步 1/36 时最大变化 < 0.15（|dP/dtw| 最大 ~4：柱间盖顶 endEff = 1 − towerDrop·tw 扫过固定高度 h 时 smoothstep 的坡度），
    // 且步长减半（N = 72）时最大变化随之减半 → 连续、无跳变
    expect(worst).toBeLessThan(0.15);
    expect(worst).toBeGreaterThan(0.05); // 确实在变（不是常数）
    let worst72 = 0;
    for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
      const x = (i - 4) * 1403, y = (j - 4) * 1067;
      for (const h of [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]) {
        let prev = Number.NaN;
        for (let a = 0; a <= 72; a++) { const v = m.sdf(x, y, h, { ...cb, anvil: 0.35 * a / 72 }, thr, 1); if (a > 0) worst72 = Math.max(worst72, Math.abs(v - prev)); prev = v; }
      }
    }
    expect(worst72).toBeLessThan(worst * 0.62);
    expect(worst72).toBeGreaterThan(worst * 0.35);
    // 端点：anvil = 0 时（tw = 0）积雨云的数值剖面与「同数值的层云剖面」逐位相同（新几何全部被 tw 门控、不残留任何无条件项）
    const p0 = { ...cb, anvil: 0 };
    const st0 = { ...st, bottomGrad: cb.bottomGrad, bottomLift: cb.bottomLift, topStart: cb.topStart, topEnd: cb.topEnd, topWeight: cb.topWeight };
    let same = 0;
    for (let j = 0; j < 12; j++) for (let i = 0; i < 12; i++) for (let k = 0; k <= 10; k++) {
      const a = m.sdf(i * 613, j * 457, k / 10, p0, thr, 1);
      const b = m.sdf(i * 613, j * 457, k / 10, st0, thr, 1);
      expect(Object.is(a, b)).toBe(true);
      same++;
    }
    expect(same).toBe(12 * 12 * 11);
    // 而 anvil = 0.35 的端点与 anvil = 0 明显不同（塔 / 砧 / 抬升的云底都在）
    let diff = 0;
    for (let k = 0; k <= 20; k++) diff = Math.max(diff, Math.abs(m.sdf(300, -450, k / 20, cb, thr, 1) - m.sdf(300, -450, k / 20, p0, thr, 1)));
    expect(diff).toBeGreaterThan(0.1);
    expect(st.anvil).toBe(0);
  });

  it('不变量（R9 积雨云常数自洽）：塔顶在壳顶下收圆、砧面低于塔顶且高于柱间盖、砧足迹比塔宽；薄纱掠射不透明 / 陡视线近透明；柱芯挡光 / 柱缘透光', () => {
    const C = VC_CALIBRATION;
    const SHELL_M = 9100 - 3900; // 144 页云层 [3900, 9100]
    const sigma = C.densityScale * (1 + C.darknessDensityGain); // cloudDarkness = 1 时的最大消光系数（1/m）
    // 几何：topHi = mix(cbTopLo, cbTopHi, dome) ≤ 1 → towerFall 在壳顶之前收到 0（否则密度余量被 9.1 km 壳顶切平 → 俯视平顶）；
    // dome 的高度幅度要大于收顶软坡，塔顶才有明显的高低错落
    expect(C.cbTopHi).toBeLessThanOrEqual(1);
    expect(C.cbTopLo).toBeLessThan(C.cbTopHi);
    expect(C.cbTopSoft).toBeGreaterThan(0);
    expect(C.cbTopHi - C.cbTopLo).toBeGreaterThan(C.cbTopSoft);
    // 砧面：从 topHi − anvilTopDrop 起收顶、软坡 cbAnvilTopSoft → 可见砧面比同 dome 的塔顶低 (anvilTopDrop − ~0.6·soft) ≥ 0.1 层厚
    expect(C.anvilTopDrop).toBeGreaterThan(C.cbTopSoft);
    expect(C.anvilTopDrop - C.cbAnvilTopSoft).toBeGreaterThan(0.1);
    const lidTop = Math.max(1 - C.towerDrop, 0.55 * (1 - 0.55) + 0.10); // 柱间低云盖的 endEff（雷暴 topStart 0.55 / topEnd 1）
    expect(C.anvilBot).toBeGreaterThan(lidTop); // 砧带在柱间盖之上（w → 0 处由 lidEnd 把盖抬到砧底，不留空隙）
    expect(C.anvilBot).toBeLessThan(C.cbTopLo - C.cbTopSoft); // …且在最低的塔顶之下
    expect(C.anvilLo).toBeLessThan(C.towerLo); // 砧足迹（smoothstep(anvilLo, anvilHi, S)）比塔（smoothstep(towerLo, towerHi, S)）宽
    expect(C.anvilHi).toBeLessThanOrEqual(C.towerHi);
    // 云底：柱间抬升量小于「密度地板保留带」的上界（地板只在低云盖 / 云底）；薄纱密度 = deckFloor·cbVeil/0.4（sdf = cbVeil 时 floorD）
    expect(C.cbBaseLift).toBeLessThan(C.cbFloorTopLo);
    expect(C.cbFloorTopLo).toBeLessThan(C.cbFloorTopHi);
    expect(C.cbFloorTopHi).toBeLessThan(C.anvilBot);
    const veilD = (C.deckFloor / 0.4) * C.cbVeil;
    expect(sigma * veilD * C.maxDistM).toBeGreaterThan(9); // 掠射视线在抬升区下方穿满 9 km 光程：τ > 9（T < 1e-4，不漏背景色）
    expect(sigma * veilD * C.cbBaseLift * SHELL_M).toBeLessThan(1); // 陡视线只穿过抬升区（~390 m）：τ < 1（薄纱近透明，云底圆拱轮廓不受影响）
    expect(C.cbBaseLift).toBeGreaterThan(0.05); // 抬升 ≥ 260 m：塔基明显低于柱间（仰视「向下垂落」）
    // 柱内透光量 leak：光 march 共 lightSteps 步、步长 ×lightStepGrowth——云芯（整程在致密云里）τL > 20（暗），柱缘 40 m 内出云 τL < 1.5（亮）
    const marchM = C.lightStepBaseM * (2 ** VOLUMETRIC_CLOUD_QUALITY_PRESET.high.lightSteps - 1);
    expect(C.towerLeak * sigma * 0.6 * marchM).toBeGreaterThan(20);
    expect(C.towerLeak * sigma * 0.6 * 40).toBeLessThan(1.5);
    expect(C.towerLeak).toBeLessThan(C.deckStructExtCore); // 比层云云芯的 1.3 透（柱缘到云芯是宽渐变）
    // 太阳项软上限：柱里抬到 ≥ 4× 云盖底（受光面实打实地亮）；环境项：柱底远暗于柱间盖、柱顶不亮过柱间盖（云顶明暗交给太阳项）
    // 太阳项软上限：对流柱不分高度抬到 ≥ 4× 云盖底（受光面实打实地亮）；上界 1
    expect(C.cbTopCap).toBeGreaterThan(C.deckLitCap * 4);
    expect(C.cbTopCap).toBeLessThanOrEqual(1);
    expect(C.cbTowerAmb).toBeLessThan(C.cbLidAmb / 10);
    expect(C.cbTopAmb).toBeLessThan(C.cbLidAmb);
    expect(C.cbTopLitLo).toBeLessThan(C.cbTopLitHi);
    // 银边：增益够看得到；探针距离落在塔缘过渡带尺度（数百米到 1.5 km）
    expect(C.cbRimGain).toBeGreaterThan(0.5);
    expect(C.cbRimProbeM).toBeGreaterThan(300);
    expect(C.cbRimProbeM).toBeLessThan(1500);
    expect(C.cbRimSide).toBeGreaterThan(0.05);
    expect(C.cbRimSide).toBeLessThan(0.6);
    expect(C.cbRimK).toBeGreaterThan(0);
    // 渐隐：云层之上的起点比常规更早；消光只在 fade 很小时才淡出
    expect(C.cbFadeTop).toBeLessThan(C.fadeStart);
    expect(C.cbEndFadeLo).toBeGreaterThan(0);
    expect(C.cbEndFadeLo).toBeLessThan(0.5);
  });

  it('源码守卫（R9 积雨云真三维单体）：几何 / 银边 / 渐隐公式逐行钉住；塔缘带外不多采纹理；tw = 0 的门控写法', () => {
    const ray = blankWgslComments(VC_RAY_WGSL);
    for (const line of [
      'fn vcHeightProfile(h: f32, w: f32, sS: f32, o2: f32) -> f32 {',
      'let towerM = smoothstep(VC_TOWER_LO, VC_TOWER_HI, sS);',
      'let liftCb = VC_CB_BASE_LIFT * (1.0 - towerM);',
      'let rampCb = smoothstep(liftCb, liftCb + VC_CB_BASE_GRAD, h);',
      'let bottom = mix(bottomDeck, rampCb, tw);',
      'let dome = smoothstep(VC_CB_DOME_LO, VC_CB_DOME_HI, o2);',
      'let topHi = mix(VC_CB_TOP_LO, VC_CB_TOP_HI, dome);',
      'let towerFall = 1.0 - smoothstep(topHi - VC_CB_TOP_SOFT, topHi, h);',
      'let anvM = smoothstep(VC_ANVIL_LO, VC_ANVIL_HI, sS);',
      'let anvBand = smoothstep(VC_ANVIL_BOT, VC_ANVIL_TOP, h) * (1.0 - smoothstep(topHi - VC_ANVIL_TOP_DROP, topHi - VC_ANVIL_TOP_DROP + VC_CB_ANVIL_TOP_SOFT, h));',
      'let lidEnd = mix(endEff, max(endEff, VC_ANVIL_BOT), tw * anvM);',
      'let cbP = max(mix(deckCb, towerFall, towerM), anvM * anvBand);',
      'return bottom * mix(deckP, cbP, tw);',
      'let veilAdd = VC_CB_VEIL * clamp(vc.profile.w / 0.35, 0.0, 1.0) * (1.0 - rampVeil);',
      'let towerHit = smoothstep(VC_TOWER_LO, VC_TOWER_HI, deckS) * clamp(vc.profile.w / 0.35, 0.0, 1.0);',
      'let towerErode = mix(1.0, VC_CB_TOWER_ERODE, towerHit);',
      'let floorW = mix(1.0, 1.0 - smoothstep(VC_CB_FLOOR_TOP_LO, VC_CB_FLOOR_TOP_HI, h), clamp(vc.profile.w / 0.35, 0.0, 1.0));',
      'let capEff = mix(VC_DECK_LIT_CAP, VC_CB_TOP_CAP, tower * towerM);',
      'let leakCb = mix(VC_STRUCT_EXT_GAP, VC_TOWER_LEAK, towerM);',
      'let above = smoothstep(vc.shell.y - 300.0, vc.shell.y + 100.0, camZ);',
      'let fade = 1.0 - smoothstep(mix(VC_FADE_START, VC_CB_FADE_TOP, tower * above), 1.0, (t - t0) / vc.shell.z);',
      'if (sunOn && tower > 0.0 && deckW > 0.0 && towerM > 0.01 && towerM < 0.99) {',
      'let sAhead = vcDeckStruct(p.x + vc.sunDirL.x * VC_CB_RIM_PROBE_M, p.y + vc.sunDirL.y * VC_CB_RIM_PROBE_M);',
      'let sunSide = clamp((strS - sAhead) / VC_CB_RIM_SIDE, 0.0, 1.0);',
      'rim = tower * deckW * VC_CB_RIM_GAIN * pow(max(cosT, 0.0), VC_CB_RIM_POW) * exp(-tauL * VC_CB_RIM_K) * (4.0 * towerM * (1.0 - towerM)) * sunSide;',
    ]) expect(ray, line).toContain(line);
    // 高度剖面里不采纹理（R9 的塔顶起伏复用 vcShapeSdf 已采的第二倍频场 base2，零新增采样）
    const hp = /\nfn vcHeightProfile\([\s\S]*?\n\}/.exec(ray);
    expect(hp, 'vcHeightProfile 不存在').not.toBeNull();
    expect(hp![0]).not.toContain('textureSampleLevel');
    // 整段 ray WGSL 里的纹理采样点：R9 只在银边分支里多了 1 次 vcDeckStruct 调用（原有 2 处：形状 / 结构场各 1）
    expect(ray.match(/vcDeckStruct\(/g)!.length).toBe(3);
    expect(ray).not.toContain('VC_TOP_BRIGHT');
    expect(effectSrc).toContain('cumulonimbus: Object.freeze({ bottomGrad: 0.02, bottomLift: 0, topStart: 0.55, topEnd: 1.0, topWeight: 0, anvil: 0.35, erode: 0.36, thresholdBias: 0 }),');
  });

  it('不变量（R9b 闪电内照亮）：云底薄纱 / 软坡吃掉的透射由骨架密度发射补回——竖直视线（自云下向上）闪电发射 R9 ≥ R7（柱间低云盖与对流柱两类柱）', () => {
    const m = makeShapeMirror();
    const C = VC_CALIBRATION;
    const cb = cloudTypeProfile('cumulonimbus');
    const thr = Math.min(1, Math.max(0, coverageThreshold(1) + cb.thresholdBias));
    const c01 = (x: number): number => Math.min(1, Math.max(0, x));
    const sm = (a: number, b: number, x: number): number => { const t = c01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
    // R7 原式（同 tw=0 用例）
    const r7sdf = (xM: number, yM: number, h: number, p: Profile, t0: number, coverage: number): number => {
      const anvil = Math.min(0.9, Math.max(0, p.anvil));
      const { base } = m.shapeBaseAt(xM, yM, h);
      const gap = C.weatherGap * (1 - c01(coverage));
      const lift = Math.min(0.9, Math.max(0, p.bottomLift));
      const deck = deckWeight(coverage) >= 0.999;
      const bw = deck ? m.structS(xM, yM) : ((gap > 1e-4 || lift > 1e-4) ? m.weatherBase(xM, yM) : 0);
      const w = sm(C.weatherLo, C.weatherHi, bw);
      let t = t0 - anvil * 0.12 * sm(0.6, 1, h);
      t = Math.min(0.999, Math.max(0, t));
      const h0 = lift * (1 - w);
      const ramp = sm(h0, h0 + Math.max(p.bottomGrad, 1e-3), h);
      const bottom = deck ? C.deckBase + (1 - C.deckBase) * ramp : ramp;
      const tw = anvil / 0.35;
      const startEff = p.topStart * (1 - 0.55 * tw * (1 - w));
      const endEff = Math.max(p.topEnd - C.towerDrop * tw * (1 - w), startEff + 0.10);
      const fall = 1 - sm(startEff, endEff, h);
      return c01((base - t) / Math.max(1 - t, 1e-3)) * bottom * (fall + (1 - fall) * c01(p.topWeight));
    };
    const sigma = C.densityScale * (1 + C.darknessDensityGain); // 雷暴 darkness 0.83 取上限 1 保守
    const FLASH = 0.9;
    const dh = 0.004, dsM = dh * 5200;
    // 竖直向上（从云底往云里）积分：只取密度地板给出的密度（两侧同样的保守下限，比较的是发射权重本身）；
    // 发射 = T·(1 − e^(−σ d ds))·flash(dFlash)，flash = f0 / (1 + f0 / cap)，f0 = FLASH·flashGain·mask·dFlash（R9 再 × cbFlashMul）
    const emit = (x: number, y: number, r9: boolean): number => {
      let T = 1, E = 0;
      for (let k = 0; k < 150; k++) {
        const h = (k + 0.5) * dh;
        const sdf = r9 ? m.sdf(x, y, h, cb, thr, 1) : r7sdf(x, y, h, cb, thr, 1);
        const d = 0.5 * c01(sdf / 0.4);
        if (d <= 1e-4) continue;
        const dF = r9 ? Math.max(d, C.cbFlashSkel * c01(sdf / C.cbFlashSdf)) : d;
        const mask = 0.25 * (1 - C.flashCore * sm(0.5, 1, sdf)) * (0.5 + 0.5 * h); // 柱间盖 w = 0（最保守：塔区 (0.25 + 0.75w²) 只更大）
        const f0 = FLASH * C.flashGain * mask * dF * (r9 ? C.cbFlashMul : 1);
        const fl = f0 / (1 + f0 / C.flashCap);
        const scat = 1 - Math.exp(-sigma * d * dsM);
        E += T * scat * fl; T *= Math.exp(-sigma * d * dsM);
        if (T < 0.01) break;
      }
      return E;
    };
    const lid: number[] = [], tow: number[] = [];
    for (let j = 0; j < 32; j++) for (let i = 0; i < 32; i++) {
      const x = i * 371 % 12000, y = j * 383 % 12000;
      const top = m.topHeight(x, y, cb, thr, 1);
      if (top <= 0) continue;
      const e7 = emit(x, y, false), e9 = emit(x, y, true);
      (top >= 0.8 ? tow : lid).push(e9 / Math.max(e7, 1e-9));
    }
    const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
    const p10 = (a: number[]): number => a.slice().sort((u, v) => u - v)[Math.floor(a.length * 0.1)];
    expect(lid.length).toBeGreaterThan(50);
    expect(tow.length).toBeGreaterThan(50);
    expect(mean(lid)).toBeGreaterThanOrEqual(1.0); // 柱间低云盖：R9 的薄纱 + 软坡发射 ≥ R7 的平底
    expect(p10(lid)).toBeGreaterThanOrEqual(0.85);
    expect(mean(tow)).toBeGreaterThanOrEqual(0.95); // 对流柱（软坡塔基）：不低于 R7
    expect(p10(tow)).toBeGreaterThanOrEqual(0.8);
    // 不加补偿时确实会弱（旧 R9 行为）：把骨架 / 倍率都关掉后柱间发射只有 R7 的 < 0.7 —— 证明这项补偿不是摆设
    const emitOld = (x: number, y: number): number => emitWith(x, y, 0, 1);
    function emitWith(x: number, y: number, skel: number, mul: number): number {
      let T = 1, E = 0;
      for (let k = 0; k < 150; k++) {
        const h = (k + 0.5) * dh;
        const sdf = m.sdf(x, y, h, cb, thr, 1);
        const d = 0.5 * c01(sdf / 0.4);
        if (d <= 1e-4) continue;
        const dF = Math.max(d, skel * c01(sdf / C.cbFlashSdf));
        const mask = 0.25 * (1 - C.flashCore * sm(0.5, 1, sdf)) * (0.5 + 0.5 * h);
        const f0 = FLASH * C.flashGain * mask * dF * mul;
        const fl = f0 / (1 + f0 / C.flashCap);
        const scat = 1 - Math.exp(-sigma * d * dsM);
        E += T * scat * fl; T *= Math.exp(-sigma * d * dsM);
        if (T < 0.01) break;
      }
      return E;
    }
    let oldSum = 0, r7Sum = 0, n = 0;
    for (let j = 0; j < 32; j++) for (let i = 0; i < 32; i++) {
      const x = i * 371 % 12000, y = j * 383 % 12000;
      const top = m.topHeight(x, y, cb, thr, 1);
      if (top <= 0 || top >= 0.8) continue;
      oldSum += emitOld(x, y); r7Sum += emit(x, y, false); n++;
    }
    expect(oldSum / Math.max(1, r7Sum)).toBeLessThan(0.75); // 旧 R9：柱间盖闪电发射 < R7 的 75%（实测约 0.55 → 真机 dSky 只剩一半）
    // 物理量级：骨架密度 ≥ 薄纱密度 5 倍、≥ R7 云底密度与倍率之积覆盖发射损失；上限由 flashCap 决定不随倍率无限涨
    expect(C.cbFlashSkel).toBeGreaterThan(5 * (C.deckFloor / 0.4) * C.cbVeil);
    expect(C.cbFlashSdf).toBeCloseTo(C.cbVeil, 9);
    expect(C.cbFlashSkel * C.cbFlashMul).toBeGreaterThanOrEqual(0.35);
    expect(C.cbFlashMul).toBeGreaterThan(1);
    expect(C.cbFlashMul).toBeLessThan(3);
  });
});

/**
 * 运行时用例共用一个已 prepare 的实例（prepare 里的噪声生成 ~0.3 s，不逐用例重复），
 * 用例按声明顺序串行推进同一个时间线（100.0 s 起、16 ms 一帧）。
 */
describe('VolumetricClouds — 运行时（记录型桩 device）：生命周期 / 三段 pass / 时域 / 云影', () => {
  const target = { label: 'sceneRT' } as unknown as GPUTextureView;
  const depthView = { label: 'gbufferDepth' } as unknown as GPUTextureView;
  let h: Harness;
  let vc: VolumetricClouds;

  beforeAll(() => {
    h = makeHarness();
    vc = makeClouds(h);
    vc.setDepthView(() => depthView);
    vc.updateCamera(makeCamera(0.1));
  });

  it('前置条件 → 后置条件：prepare 前 getter 均 null；prepare 幂等只建一套资源；云影源身份稳定', () => {
    expect(vc.cloudShadow).toBeNull();
    expect(vc.cloudShadowSource).toBeNull();
    vc.prepare();
    const counts = [h.buffers.length, h.textures.length, h.renderPipelines.length, h.computePipelines.length, h.bindGroups.length];
    vc.prepare();
    expect([h.buffers.length, h.textures.length, h.renderPipelines.length, h.computePipelines.length, h.bindGroups.length]).toEqual(counts);
    // UBO：VcParams 384 B + 云影消费 96 B
    expect(h.buffers.map((b) => [b.label, b.size])).toEqual([
      ['VolumetricClouds.ParamsUBO', VC_PARAMS_UBO_BYTES], ['VolumetricClouds.ShadowUBO', CLOUD_SHADOW_PARAMS_UBO_BYTES],
    ]);
    // 3D 噪声：64³ + 32³ rgba8unorm，各带 3 级盒式 mip（R5 / F1 形状平滑）；上传 bytesPerRow 256 对齐、rowsPerImage = 当前级边长
    const vol3d = h.textures.filter((t) => t.desc.dimension === '3d');
    expect(vol3d.map((t) => [t.label, t.desc.size, t.desc.format, t.desc.mipLevelCount])).toEqual([
      ['VolumetricClouds.Shape3D', [64, 64, 64], 'rgba8unorm', 3], ['VolumetricClouds.Detail3D', [32, 32, 32], 'rgba8unorm', 3],
    ]);
    expect(h.writeTextures.map((w) => [w.label, w.layout.bytesPerRow, w.layout.rowsPerImage])).toEqual([
      ['VolumetricClouds.Shape3D', 256, 64], ['VolumetricClouds.Shape3D', 256, 32], ['VolumetricClouds.Shape3D', 256, 16],
      ['VolumetricClouds.Detail3D', 256, 32], ['VolumetricClouds.Detail3D', 256, 16], ['VolumetricClouds.Detail3D', 256, 8],
    ]);
    // 噪声采样器：三轴 repeat + linear + mipmapFilter linear（rgba8unorm 线性过滤是核心能力；mip 用 shapeLod 在两级之间采）
    const noise = h.samplers.find((s) => s.label === 'VolumetricClouds.NoiseSampler')!;
    expect([noise.magFilter, noise.minFilter, noise.mipmapFilter, noise.addressModeU, noise.addressModeV, noise.addressModeW])
      .toEqual(['linear', 'linear', 'linear', 'repeat', 'repeat', 'repeat']);
    // 管线：ray（自持 RT，固定格式、无混合）+ composite（预乘 alpha，preferredFormat）；shadow compute
    expect(h.renderPipelines.map((p) => p.label)).toEqual(['VolumetricClouds.Ray', 'VolumetricClouds.Composite']);
    const targets = (i: number) => Array.from(
      h.renderPipelines[i].fragment!.targets, (t) => t as GPUColorTargetState | null | undefined,
    );
    expect(targets(0).map((t) => t?.format)).toEqual(['rgba16float', 'r16float']);
    expect(targets(0)[0]?.blend).toBeUndefined();
    expect(targets(1).map((t) => t?.format)).toEqual(['bgra8unorm']);
    expect(targets(1)[0]?.blend).toEqual({
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    });
    expect(h.computePipelines.map((p) => p.label)).toEqual(['VolumetricClouds.Shadow']);
    // 云影贴图：rgba8unorm，同时可采样（消费方）与可写（compute）
    const shadowTex = h.textures.find((t) => t.label === 'VolumetricClouds.ShadowTex')!;
    expect(shadowTex.desc.format).toBe('rgba8unorm');
    expect((shadowTex.desc.usage! & GPUTextureUsage.STORAGE_BINDING) !== 0).toBe(true);
    expect((shadowTex.desc.usage! & GPUTextureUsage.TEXTURE_BINDING) !== 0).toBe(true);
    // 云影接线：身份稳定；中心 = 锚点沿太阳方向上投到云层中部的球面点（R5 / F6）；太阳方向已归一化
    const source = vc.cloudShadowSource!;
    expect(vc.cloudShadowSource).toBe(source);
    const info = vc.cloudShadow!;
    expect(info.view).toBe(source.view);
    // 缺省方区边长 24576；生效边长 = max(24576, 2·(groundHalf + s·terrainMax))（按当前太阳自动放大）
    const ro = vc as unknown as { _shadowExtentM: number; _shadowRes: number };
    expect(ro._shadowExtentM).toBe(24576); // R5 / F6 缺省（旧 8192）
    expect(ro._shadowRes).toBe(1024); // R5 / F6 缺省（旧 512 → 24576 m / 1024 ≈ 24 m 纹素）
    expect(info.extentM).toBeGreaterThanOrEqual(24576);
    expect(info.extentM).toBeLessThanOrEqual(2 * (VC_CALIBRATION.shadowGroundHalfM + VC_CALIBRATION.shadowMaxSlope * VC_CALIBRATION.shadowTerrainMaxM));
    expect(Math.hypot(...info.sunDirection)).toBeCloseTo(1, 6);
    expect(Math.hypot(...info.centerEcef)).toBeCloseTo(info.cloudRadiusNorm, 6);
    expect(info.cloudRadiusNorm).toBeGreaterThan(0.99);
    expect(info.cloudRadiusNorm).toBeLessThan(1.01);
    expect(Array.from(h.bindGroups.find((b) => b.label === 'VolumetricClouds.Shadow.BG')!.entries, (e) => e.binding)).toEqual([0, 1, 2, 3, 4]);
  });
  it('活性 + 后置条件：首帧 execute 录制 云影 compute(128×128) → Pass1 ray（clear 双附件）→ Pass2 合成（loadOp load → target）；α=1 且历史无效', () => {
    const { encoder, computePasses, renderPasses } = makeEncoder();
    vc.execute(encoder, target, 100.0);
    expect(computePasses).toHaveLength(1);
    expect(computePasses[0].dispatch).toEqual([128, 128]); // 缺省影贴图 1024 / 8
    expect(renderPasses).toHaveLength(2);
    const p1 = renderPasses[0].desc as GPURenderPassDescriptor;
    expect(p1.label).toBe('VolumetricClouds.Ray');
    expect(Array.from(p1.colorAttachments!, (a) => [a?.loadOp, a?.storeOp])).toEqual([['clear', 'store'], ['clear', 'store']]);
    expect(p1.depthStencilAttachment).toBeUndefined();
    expect(renderPasses[0].draw).toBe(3);
    const p2 = renderPasses[1].desc as GPURenderPassDescriptor;
    expect(p2.label).toBe('VolumetricClouds');
    const p2Att = Array.from(p2.colorAttachments!);
    expect(p2Att).toHaveLength(1);
    expect(p2Att[0]?.view).toBe(target);
    expect(p2Att[0]?.loadOp).toBe('load');
    expect(renderPasses[1].draw).toBe(3);
    // VcParams 载荷（首帧）
    const p = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    expect(p.length).toBe(VC_PARAMS_UBO_BYTES / 4);
    expect(vc.stats().rayWidth).toBe(640); // ceil(1280 / 2)
    expect(vc.stats().rayHeight).toBe(360);
    expect(vc.stats().frameCount).toBe(1);
    expect(vc.stats().historyValid).toBe(true);
    const O = VC_PARAMS_OFFSETS;
    expect(slot(p, O.blend).slice(0, 2)).toEqual([1, 0]); // α = 1；historyValid = 0（不采样历史）
    expect(slot(p, O.misc).slice(2)).toEqual([64, 6]); // high：steps / lightSteps
    expect(slot(p, O.sizes)).toEqual([640, 360, 1280, 720]);
    // 相机在锚点局部 ENU（米）：z = 椭球高 ≈ 4000（云底 3900 之下 600 m 内的远眺带），水平为公里级小量
    const camL = slot(p, O.camPosL);
    expect(camL[2]).toBeGreaterThan(3950);
    expect(camL[2]).toBeLessThan(4050);
    expect(Math.abs(camL[0])).toBeLessThan(200);
    expect(Math.abs(camL[1])).toBeLessThan(200);
    for (const k of ['camRight', 'camUp', 'camFwd'] as const) {
      const v = slot(p, O[k]);
      expect(Math.hypot(v[0], v[1], v[2]), k).toBeCloseTo(1, 4);
    }
    // 视线前基朝下（pitch −0.05）→ 局部 z 分量略负
    expect(slot(p, O.camFwd)[2]).toBeLessThan(0);
    // 投影参数：tanHalfX = tanHalfY = 1 / proj[0]（Camera 投影矩阵透传）
    const proj = makeCamera(0.1).projectionMatrix.values;
    expect(slot(p, O.camProj)[0]).toBeCloseTo(1 / proj[0], 5);
    expect(slot(p, O.camProj)[2]).toBeCloseTo(proj[10], 5);
    expect(slot(p, O.camProj)[3]).toBeCloseTo(proj[14], 6);
  });

  it('转移（时域）：静止帧推进 → α = 1/(n+1)（≥ α_min）、historyValid = 1；风漂移按吹向 0° = 正北推进（9 m/s）', () => {
    let e = makeEncoder();
    vc.execute(e.encoder, target, 100.016);
    let p = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    expect(slot(p, VC_PARAMS_OFFSETS.blend).slice(0, 2)).toEqual([0.5, 1]); // n = 1 → 1/2
    e = makeEncoder();
    vc.execute(e.encoder, target, 100.032);
    p = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    expect(slot(p, VC_PARAMS_OFFSETS.blend)[0]).toBeCloseTo(1 / 3, 6);
    expect(vc.stats().frameCount).toBe(3);
    // 累计 dt = 0.032 s：东向 0（吹向 0° = 正北）、北向 = 9 × 0.032 = 0.288 m
    const wind = vc.stats().windOffsetM;
    expect(wind[0]).toBe(0);
    expect(wind[1]).toBeCloseTo(9 * 0.032, 6);
    const wOff = slot(p, VC_PARAMS_OFFSETS.windOff);
    expect(wOff[0]).toBe(0);
    expect(wOff[1]).toBeCloseTo(9 * 0.032, 3);
    expect(wOff[3]).toBeCloseTo(9 * 0.032 * 1.6, 3); // 细节 = 1.6 × 风
    expect(slot(p, VC_PARAMS_OFFSETS.shapeCfg)[2]).toBeCloseTo(3 * 0.032, 4); // 细节向上漂移 3 m/s
    // ping-pong：连续两帧 Pass1 绑定 / 合成绑定的对象交替（两套各被用过）
    const e2 = makeEncoder();
    vc.execute(e2.encoder, target, 100.048);
    const rayBG1 = e.renderPasses[0].bindGroup as [number, unknown][];
    const rayBG2 = e2.renderPasses[0].bindGroup as [number, unknown][];
    expect(rayBG1[1]).not.toBe(rayBG2[1]);
    expect(rayBG1[0]).toBe(0);
    // 第 4 帧：α = 1/4 = 0.25
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), VC_PARAMS_OFFSETS.blend)[0]).toBeCloseTo(0.25, 6);
  });

  it('转移（相机）：转向（基向量点积 < 0.9）→ 历史作废 α=1；静止后恢复；resetHistory / 帧间隔 > 0.5 s 同样作废', () => {
    const O = VC_PARAMS_OFFSETS;
    vc.updateCamera(makeCamera(1.4));
    let e = makeEncoder();
    vc.execute(e.encoder, target, 100.064);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend).slice(0, 2)).toEqual([1, 0]);
    expect(vc.stats().frameCount).toBe(1);
    e = makeEncoder();
    vc.execute(e.encoder, target, 100.08);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend).slice(0, 2)).toEqual([0.5, 1]);
    vc.resetHistory();
    expect(vc.stats().historyValid).toBe(false);
    e = makeEncoder();
    vc.execute(e.encoder, target, 100.096);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend).slice(0, 2)).toEqual([1, 0]);
    e = makeEncoder();
    vc.execute(e.encoder, target, 100.112);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend).slice(0, 2)).toEqual([0.5, 1]);
    // 瞬移（不转向、不调 resetHistory）：单帧位移 > 50 m → 历史作废（切机位忘记调 resetHistory 也能自愈）
    const far = new Camera();
    far.setView({
      destination: Cartesian3.fromDegrees(117.8, 27.7, 4000),
      orientation: { heading: 1.4, pitch: -0.05, roll: 0 },
    });
    far.setNearOverrideM(8);
    vc.updateCamera(far);
    e = makeEncoder();
    vc.execute(e.encoder, target, 100.128);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend).slice(0, 2)).toEqual([1, 0]);
    // 停在新位置：下一帧历史恢复（n = 1 → α = 0.5）
    e = makeEncoder();
    vc.execute(e.encoder, target, 100.144);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend).slice(0, 2)).toEqual([0.5, 1]);
    // 帧间隔 0.6 s > 0.5 s：历史过期
    e = makeEncoder();
    vc.execute(e.encoder, target, 100.744);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend).slice(0, 2)).toEqual([1, 0]);
  });
  it('状态 → 后置条件：天气 / 光照 / 闪电写进 VcParams（阈值标定 + 云型偏移、校准常数、压暗系数、剖面四元组）', () => {
    const O = VC_PARAMS_OFFSETS;
    const cb = cloudTypeProfile('cumulonimbus');
    vc.setWeatherState({ cloudCover: 1, cloudDarkness: 0.8, cloudType: 'cumulonimbus', windDirDeg: 90, windSpeedMs: 12, show: true });
    vc.setLighting({ sunIntensity: 5.5, ambient: [0.62, 0.6014, 0.5704] });
    vc.setLightningFlash(0.5);
    expect(vc.stats().historyValid).toBe(false); // 换云型 → 丢弃历史
    vc.execute(makeEncoder().encoder, target, 100.76);
    const p = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    expect(slot(p, O.cover)).toEqual([1, 0.8, coverageThreshold(1) + cb.thresholdBias, cb.erode].map((v) => Math.fround(v)));
    expect(slot(p, O.profile)).toEqual([cb.bottomGrad, cb.topStart, cb.topWeight, cb.anvil].map((v) => Math.fround(v)));
    expect(slot(p, O.profile2)).toEqual(
      [cb.topEnd, VC_CALIBRATION.erodeHeightGain, VC_CALIBRATION.shapeVerticalStretch, VC_CALIBRATION.lightStepBaseM].map((v) => Math.fround(v)),
    );
    // profile3 = [bottomLift, 云影方区中心的东 / 北偏移（米，太阳上投）, deckW = deckWeight(coverage)]（R5 / F5 · F6 · R7-A）；
    // 此用例 coverage = 1 → deckW = 1（纯云盖：R6-A 的不透明保证逐位保持）
    const reg = (vc as unknown as { _shadowRegion(): { offE: number; offN: number; extent: number; rc: number } })._shadowRegion();
    expect(slot(p, O.profile3)).toEqual([Math.fround(cb.bottomLift), Math.fround(reg.offE), Math.fround(reg.offN), 1]);
    expect(reg.offE).toBeLessThan(0); // 上投方向与太阳水平方向一致（此处缺省太阳 → 东偏移为负）
    expect(Math.hypot(reg.offE, reg.offN)).toBeGreaterThan(5000); // 量级 = midAlt / tan(仰角) ≈ 10 km
    expect(Math.hypot(reg.offE, reg.offN)).toBeLessThan(15000);
    expect(reg.extent).toBeCloseTo(Math.max(24576, 2 * (VC_CALIBRATION.shadowGroundHalfM + (Math.hypot(reg.offE, reg.offN) / 6500) * VC_CALIBRATION.shadowTerrainMaxM)), 3);
    // shapeCfg = [1/形状周期, 1/细节周期, 细节竖向漂移, 密度增益]
    expect(slot(p, O.shapeCfg).slice(0, 2)).toEqual([1 / VC_CALIBRATION.shapePeriodM, 1 / VC_CALIBRATION.detailPeriodM].map((v) => Math.fround(v)));
    expect(slot(p, O.shapeCfg)[3]).toBeCloseTo(VC_CALIBRATION.densityGain, 6);
    const shell = slot(p, O.shell);
    expect(shell.slice(0, 3)).toEqual([3900, 9100, VC_CALIBRATION.maxDistM]);
    expect(shell[3]).toBeCloseTo(VC_CALIBRATION.densityScale * (1 + VC_CALIBRATION.darknessDensityGain * 0.8), 6);
    const sun = slot(p, O.sunColor);
    // 晴天参考（sunIntensity = referenceSunIntensity）：响应因子 = 1 → sunK = 5.5 × sunCal
    const sunK = 5.5 * VC_CALIBRATION.sunCal;
    expect(sun[0]).toBeCloseTo(sunK, 3);
    expect(sun[1] / sun[0]).toBeCloseTo(0.97, 5);
    expect(sun[2] / sun[0]).toBeCloseTo(0.92, 5);
    const amb = slot(p, O.ambientCol);
    // ambientEff = (1 − darknessAmbientLoss·dark) × lum(ambient)/lum(DEFAULT) = 1 − 0.35×0.8；ambK = ambientCal × ambientEff^ambientResponse
    const ambEff0 = 1 - VC_CALIBRATION.darknessAmbientLoss * 0.8;
    const ambK = VC_CALIBRATION.ambientCal * Math.pow(ambEff0, VC_CALIBRATION.ambientResponse);
    expect(amb[0] / 0.62).toBeCloseTo(ambK, 5);
    expect(amb[1] / 0.6014).toBeCloseTo(ambK, 5);
    expect(amb[2] / 0.5704).toBeCloseTo(ambK, 5);
    expect(amb[3]).toBe(Math.fround(VC_CALIBRATION.shapeLod)); // w = 形状纹理采样 mip 层级（R5）
    // hazeColor = sunIntensity × hazePerSun（太阳 5.5，不随 dark 压缩）
    const haze = slot(p, O.hazeColor);
    VC_CALIBRATION.hazePerSun.forEach((v, i) => expect(haze[i]).toBeCloseTo(v * 5.5, 5));
    expect(slot(p, O.misc)[0]).toBe(0.5); // lightningFlash
    expect(slot(p, O.phaseCfg)).toEqual(
      [VC_CALIBRATION.phaseG1, VC_CALIBRATION.phaseG2, VC_CALIBRATION.phaseMix, VC_CALIBRATION.lightStepGrowth].map((v) => Math.fround(v)),
    );
    expect(slot(p, O.blend)[2]).toBeCloseTo(reg.extent, 1); // 生效方区边长（按太阳自动放大，与 compute / 消费方同值）
    expect(slot(p, O.blend)[3]).toBeCloseTo(VC_CALIBRATION.shadowExtinctionK, 6);
    // 吹向 90° = 正东：之后每帧东向偏移 +12 m/s × dt、北向不变
    const before = Array.from(vc.stats().windOffsetM);
    vc.execute(makeEncoder().encoder, target, 100.776);
    const after = vc.stats().windOffsetM;
    expect(after[0] - before[0]).toBeCloseTo(12 * 0.016, 5);
    expect(after[1]).toBeCloseTo(before[1], 9);
    // ── 天气变暗响应（sunResponse / ambientResponse）：压到阴天量级（sunIntensity 1.925、ambient ×0.63）──
    // 同时传 hazeColor（雷暴雾色，中性灰）验证覆盖生效
    vc.setLighting({ sunIntensity: 1.925, ambient: [0.62 * 0.63, 0.6014 * 0.63, 0.5704 * 0.63], hazeColor: [0.114, 0.112, 0.107] });
    vc.execute(makeEncoder().encoder, target, 100.792);
    const p2 = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    const sun2 = slot(p2, O.sunColor);
    const sunK2 = 1.925 * VC_CALIBRATION.sunCal * Math.pow(1.925 / VC_CALIBRATION.referenceSunIntensity, VC_CALIBRATION.sunResponse - 1);
    expect(sun2[0]).toBeCloseTo(sunK2, 3);
    expect(sunK2).toBeGreaterThan(1.925 * VC_CALIBRATION.sunCal); // 次线性：比线性压得慢
    expect(sunK2).toBeLessThan(5.5 * VC_CALIBRATION.sunCal);
    const amb2 = slot(p2, O.ambientCol);
    const ambEff2 = (1 - VC_CALIBRATION.darknessAmbientLoss * 0.8) * 0.63;
    const ambK2 = VC_CALIBRATION.ambientCal * Math.pow(ambEff2, VC_CALIBRATION.ambientResponse);
    expect(amb2[0] / (0.62 * 0.63)).toBeCloseTo(ambK2, 5);
    expect(ambK2).toBeGreaterThan(VC_CALIBRATION.ambientCal * ambEff2); // 次线性抬升（0.5 次方）
    // hazeColor 覆盖：给了天气雾色就原样进 UBO（不随 sunIntensity 缩放；f32 精度）
    const haze2 = slot(p2, O.hazeColor);
    [0.114, 0.112, 0.107].forEach((v, i) => expect(haze2[i]).toBeCloseTo(v, 6));
    [0.114, 0.112, 0.107].forEach((v, i) => expect(vc.stats().hazeColor[i]).toBeCloseTo(v, 6));
    // 还原光照（不带 hazeColor → 覆盖值保持不变；缺少该字段不抛）。后续用例沿用晴天参考态（hazeColor 覆盖仍在，
    // 不影响其它断言；destroy 后 getter 不再可读）。
    vc.setLighting({ sunIntensity: 5.5, ambient: [0.62, 0.6014, 0.5704] });
    vc.execute(makeEncoder().encoder, target, 100.808);
    const p3 = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    [0.114, 0.112, 0.107].forEach((v, i) => expect(slot(p3, O.hazeColor)[i]).toBeCloseTo(v, 6));
    expect(slot(p3, O.sunColor)[0]).toBeCloseTo(5.5 * VC_CALIBRATION.sunCal, 3); // 太阳项回到晴天参考
  });

  it('转移（R5 / F7）：cloudTypeMix 按 t 逐字段插值云型剖面（写进 VcParams）且不作废时域历史；省略 mix 后回到整型剖面、换型照旧作废', () => {
    const O = VC_PARAMS_OFFSETS;
    const cu = cloudTypeProfile('cumulus');
    const st = cloudTypeProfile('stratus');
    const h3 = makeHarness();
    const vc3 = makeClouds(h3);
    vc3.setDepthView(() => depthView);
    vc3.updateCamera(makeCamera());
    vc3.prepare();
    const run = (t: number): Float32Array => { vc3.execute(makeEncoder().encoder, target, t); return lastWrite(h3, 'VolumetricClouds.ParamsUBO'); };
    run(200.0);
    run(200.016);
    expect(vc3.stats().historyValid).toBe(true);
    // 换云型 + 给 mix（cumulus → stratus，t = 0.25）：历史保留，剖面 = 两套标量的线性插值（逐个进 VcParams）
    vc3.setWeatherState({ cloudCover: 0.7, cloudDarkness: 0.2, cloudType: 'stratus', windDirDeg: 0, windSpeedMs: 0, show: true, cloudTypeMix: { from: 'cumulus', to: 'stratus', t: 0.25 } });
    let p = run(200.032);
    expect(vc3.stats().historyValid).toBe(true);
    expect(vc3.stats().cloudType).toBe('stratus');
    // 历史确实被沿用（未被作废重来）：blend.y（历史有效）仍为 1，α 走时域累积（< 0.5）而不是重置后的 1
    expect(slot(p, O.blend)[1]).toBe(1);
    expect(slot(p, O.blend)[0]).toBeLessThan(0.5);
    const L = (a: number, b: number, t: number): number => Math.fround(a + (b - a) * t);
    expect(slot(p, O.profile)).toEqual([L(cu.bottomGrad, st.bottomGrad, 0.25), L(cu.topStart, st.topStart, 0.25), L(cu.topWeight, st.topWeight, 0.25), L(cu.anvil, st.anvil, 0.25)]);
    expect(slot(p, O.profile2)[0]).toBe(L(cu.topEnd, st.topEnd, 0.25));
    expect(slot(p, O.cover)[3]).toBe(L(cu.erode, st.erode, 0.25));
    expect(slot(p, O.profile3)[0]).toBe(L(cu.bottomLift, st.bottomLift, 0.25));
    expect(slot(p, O.profile3)[3]).toBe(Math.fround(deckWeight(0.7))); // deckW 只随云量（0.7 落在过渡带里），不随云型插值
    // t 越界钳到 [0, 1]（t = 5 → 与 to 的整型剖面逐值相等）
    vc3.setWeatherState({ cloudCover: 0.7, cloudDarkness: 0.2, cloudType: 'stratus', windDirDeg: 0, windSpeedMs: 0, show: true, cloudTypeMix: { from: 'cumulus', to: 'stratus', t: 5 } });
    p = run(200.048);
    expect(slot(p, O.profile)).toEqual([st.bottomGrad, st.topStart, st.topWeight, st.anvil].map((v) => Math.fround(v)));
    expect(slot(p, O.profile3)[3]).toBe(Math.fround(deckWeight(0.7)));
    // 省略 mix、云型不变 → 整型剖面，历史保留
    vc3.setWeatherState({ cloudCover: 0.7, cloudDarkness: 0.2, cloudType: 'stratus', windDirDeg: 0, windSpeedMs: 0, show: true });
    p = run(200.064);
    expect(vc3.stats().historyValid).toBe(true);
    expect(slot(p, O.profile)).toEqual([st.bottomGrad, st.topStart, st.topWeight, st.anvil].map((v) => Math.fround(v)));
    // 省略 mix、换云型 → setWeatherState 当场作废历史（execute 前就读到 false）；该帧按整型剖面 + α = 1 重新起算
    vc3.setWeatherState({ cloudCover: 0.7, cloudDarkness: 0.2, cloudType: 'cumulus', windDirDeg: 0, windSpeedMs: 0, show: true });
    expect(vc3.stats().historyValid).toBe(false);
    p = run(200.080);
    expect(slot(lastWrite(h3, 'VolumetricClouds.ParamsUBO'), O.blend)[0]).toBe(1); // α = 1
    expect(slot(p, O.profile)).toEqual([cu.bottomGrad, cu.topStart, cu.topWeight, cu.anvil].map((v) => Math.fround(v)));
    vc3.destroy();
  });

  it('回归（W2-R1 真机根因）：真实 Matrix4.lookAt 非对称旋转（heading 225° / pitch +30°）→ camFwd / camRight / camUp = 局部 ENU 期望方向（行主序误读即失败）', () => {
    const O = VC_PARAMS_OFFSETS;
    const DEG = Math.PI / 180;
    const h2 = makeHarness();
    const vc2 = makeClouds(h2);
    vc2.setDepthView(() => depthView);
    const cam = new Camera();
    cam.setView({ destination: Cartesian3.fromDegrees(117.66, 27.7, 2500), orientation: { heading: 225 * DEG, pitch: 30 * DEG, roll: 0 } });
    cam.setNearOverrideM(8);
    vc2.updateCamera(cam);
    vc2.prepare();
    vc2.execute(makeEncoder().encoder, target, 100.0);
    const p = lastWrite(h2, 'VolumetricClouds.ParamsUBO');
    // 锚点真东 / 北 / 天（与模块同源：ecefFromLonLatHeight → 归一化）
    const g: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(117.66, 27.7, 0, g);
    const gm = Math.hypot(g[0], g[1], g[2]);
    const up: number[] = [g[0] / gm, g[1] / gm, g[2] / gm];
    const el0 = Math.hypot(up[0], up[1]);
    const east: number[] = [-up[1] / el0, up[0] / el0, 0];
    const north: number[] = [
      up[1] * east[2] - up[2] * east[1], up[2] * east[0] - up[0] * east[2], up[0] * east[1] - up[1] * east[0],
    ];
    const loc = (v: { x: number; y: number; z: number }): number[] => [
      v.x * east[0] + v.y * east[1] + v.z * east[2],
      v.x * north[0] + v.y * north[1] + v.z * north[2],
      v.x * up[0] + v.y * up[1] + v.z * up[2],
    ];
    // 独立期望：Camera 自己的 direction / up（ECEF，由 heading / pitch 算出，与 view 矩阵排布无关）投到锚点 ENU；right = direction × up
    const expFwd = loc(cam.direction);
    const expUp = loc(cam.up);
    const expRight = loc(Cartesian3.cross(cam.direction, cam.up, new Cartesian3()));
    const fwd = slot(p, O.camFwd).slice(0, 3);
    const right = slot(p, O.camRight).slice(0, 3);
    const upV = slot(p, O.camUp).slice(0, 3);
    fwd.forEach((v, i) => expect(v, `camFwd[${i}]`).toBeCloseTo(expFwd[i], 3));
    right.forEach((v, i) => expect(v, `camRight[${i}]`).toBeCloseTo(expRight[i], 3));
    upV.forEach((v, i) => expect(v, `camUp[${i}]`).toBeCloseTo(expUp[i], 3));
    // 数值钉住（真机探针 2026-12-25 同款机位：前向朝西南偏上 30°、right 朝东南、up 朝上偏西北）
    expect(fwd[0]).toBeCloseTo(-0.6124, 2);
    expect(fwd[1]).toBeCloseTo(-0.6124, 2);
    expect(fwd[2]).toBeCloseTo(0.5, 2);
    expect(right[0]).toBeCloseTo(-0.7071, 2);
    expect(right[1]).toBeCloseTo(0.7071, 2);
    expect(right[2]).toBeCloseTo(0, 2);
    expect(upV[0]).toBeCloseTo(0.3536, 2);
    expect(upV[1]).toBeCloseTo(0.3545, 2);
    expect(upV[2]).toBeCloseTo(0.866, 2);
    // 正交归一 + 右手系（AXES 映射若转置：right 会混进 (up.x, −fwd.x …)，点积不为 0、|up| ≠ 1）
    const dot = (a: number[], b: number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    for (const [n, v] of [['fwd', fwd], ['right', right], ['up', upV]] as ReadonlyArray<readonly [string, number[]]>) {
      expect(Math.hypot(v[0], v[1], v[2]), `|${n}|`).toBeCloseTo(1, 4);
    }
    expect(dot(fwd, right)).toBeCloseTo(0, 4);
    expect(dot(fwd, upV)).toBeCloseTo(0, 4);
    expect(dot(right, upV)).toBeCloseTo(0, 4);
    const cr = [fwd[1] * upV[2] - fwd[2] * upV[1], fwd[2] * upV[0] - fwd[0] * upV[2], fwd[0] * upV[1] - fwd[1] * upV[0]];
    cr.forEach((v, i) => expect(v, `fwd × up [${i}] = right`).toBeCloseTo(right[i], 3));
    expect(fwd[2]).toBeGreaterThan(0); // 仰视：局部 z 分量为正（主会话修复前整屏射线朝下）
  });

  it('状态 → 后置条件：setSunDirection（ECEF，任意长度）→ 局部 ENU 分量 = 东 / 北 / 天（仰角 32°、方位西南 = 144 页基准）；云影信息同步', () => {
    const O = VC_PARAMS_OFFSETS;
    const DEG = Math.PI / 180;
    // 锚点局部基：up = 锚点椭球面点方向（ecefFromLonLatHeight → 归一化，与模块同源）；真东 = ẑ × up；北 = up × 东
    const g: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(117.66, 27.7, 0, g);
    const gm = Math.hypot(g[0], g[1], g[2]);
    const up: number[] = [g[0] / gm, g[1] / gm, g[2] / gm];
    const el0 = Math.hypot(up[0], up[1]);
    const east: number[] = [-up[1] / el0, up[0] / el0, 0];
    const north: number[] = [
      up[1] * east[2] - up[2] * east[1], up[2] * east[0] - up[0] * east[2], up[0] * east[1] - up[1] * east[0],
    ];
    const lat = 27.7 * DEG;
    const lon = 117.66 * DEG;
    const az = 225 * DEG;
    const el = 32 * DEG;
    const dE = Math.cos(el) * Math.sin(az);
    const dN = Math.cos(el) * Math.cos(az);
    const dU = Math.sin(el);
    // 144 页的太阳 ECEF（球面 ENU 合成）× 3：任意长度合法，内部归一化
    const sphUp = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
    const sphEast = [-Math.sin(lon), Math.cos(lon), 0];
    const sphNorth = [-Math.sin(lat) * Math.cos(lon), -Math.sin(lat) * Math.sin(lon), Math.cos(lat)];
    const sunEcef = [0, 1, 2].map((k) => (sphEast[k] * dE + sphNorth[k] * dN + sphUp[k] * dU) * 3) as [number, number, number];
    vc.setSunDirection(sunEcef);
    vc.execute(makeEncoder().encoder, target, 100.792);
    const p = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    const sd = slot(p, O.sunDirL);
    // 局部 ENU 分量 = 太阳方向与 (真东, 真北, 天) 的点积（椭球径向 up 与球面 up 差 ~0.1° → 用 4 位小数）
    const dot3 = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    expect(sd[0]).toBeCloseTo(dot3(sunEcef, east) / Math.hypot(...sunEcef), 4); // 东（西南方位 → 负）
    expect(sd[1]).toBeCloseTo(dot3(sunEcef, north) / Math.hypot(...sunEcef), 4); // 北（西南方位 → 负）
    expect(sd[2]).toBeCloseTo(dot3(sunEcef, up) / Math.hypot(...sunEcef), 4); // 天
    expect(Math.hypot(sd[0], sd[1], sd[2])).toBeCloseTo(1, 5);
    expect(sd[0]).toBeLessThan(0); // 西
    expect(sd[1]).toBeLessThan(0); // 南 → 方位西南
    expect(Math.asin(sd[2]) * 180 / Math.PI).toBeCloseTo(32, 0); // 仰角 32°（±0.5° 容差：椭球径向 vs 球面）
    expect(sd[2]).toBeGreaterThan(0); // 太阳在地平线上 → 直射项生效
    const info = vc.cloudShadow!;
    expect(info.sunDirection[0]).toBeCloseTo(sunEcef[0] / Math.hypot(...sunEcef), 6);
    expect(info.sunDirection[2]).toBeCloseTo(sunEcef[2] / Math.hypot(...sunEcef), 6);
    // 云影 compute 与渲染共用同一份 VcParams：sunDirL 写进 UBO 后 compute 绑定组 0 就是它
    const shBG = h.bindGroups.find((b) => b.label === 'VolumetricClouds.Shadow.BG')!;
    expect(Array.from(shBG.entries)[0]?.resource).toEqual({ buffer: h.buffers.find((b) => b.label === 'VolumetricClouds.ParamsUBO') });
  });

  it('后置条件：云影消费 UBO（96 B）= CloudLayer 的 CloudShadowParams 布局（中心 / 中椭球高球半径 / 基 / extentScale / intensity / coverage / ECEF 太阳）', () => {
    const s = lastWrite(h, 'VolumetricClouds.ShadowUBO');
    expect(s.length).toBe(24);
    const info = vc.cloudShadow!;
    const rcExpected = info.cloudRadiusNorm;
    expect(rcExpected).toBeGreaterThan(0.99);
    expect(s[3]).toBeCloseTo(rcExpected, 6);
    for (let k = 0; k < 3; k++) {
      expect(s[k]).toBeCloseTo(info.centerEcef[k], 6);
      expect(s[4 + k]).toBeCloseTo(info.eastDir[k], 5);
      expect(s[8 + k]).toBeCloseTo(info.northDir[k], 5);
      expect(s[16 + k]).toBeCloseTo(info.sunDirection[k], 6);
    }
    // 中心 = 锚点中椭球点 + 东 / 北偏移（R5 / F6：上投到云层中部的点），|中心| = 球半径（> 中椭球半径 rcNorm）
    const origin: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(117.66, 27.7, 0, origin);
    const oLen = Math.hypot(origin[0], origin[1], origin[2]);
    const up: [number, number, number] = [origin[0] / oLen, origin[1] / oLen, origin[2] / oLen];
    const midAlt = (3900 + 9100) / 2;
    const rcNorm0 = oLen + midAlt / Camera.EARTH_SCALE;
    const dot3 = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const sunEcef = info.sunDirection;
    const se = dot3(sunEcef, info.eastDir);
    const sn = dot3(sunEcef, info.northDir);
    const su = dot3(sunEcef, up);
    const c = VC_CALIBRATION;
    const slope = Math.min(Math.hypot(se, sn) / su, c.shadowMaxSlope);
    const sh = Math.hypot(se, sn);
    const offE = (se / sh) * slope * midAlt;
    const offN = (sn / sh) * slope * midAlt;
    const extentExp = Math.max(24576, 2 * (c.shadowGroundHalfM + slope * c.shadowTerrainMaxM));
    expect(info.extentM).toBeCloseTo(extentExp, 3);
    expect(info.cloudRadiusNorm).toBeCloseTo(Math.hypot(rcNorm0, offE / Camera.EARTH_SCALE, offN / Camera.EARTH_SCALE), 9);
    for (let k = 0; k < 3; k++) {
      const exp = up[k] * rcNorm0 + (info.eastDir[k] * offE + info.northDir[k] * offN) / Camera.EARTH_SCALE;
      expect(info.centerEcef[k]).toBeCloseTo(exp, 9); // 上投偏移 = sunDirL.xy · midAlt / sunDirL.z（局部 ENU）
    }
    expect(offE).toBeLessThan(0);
    expect(offN).toBeLessThan(0); // 太阳方位 225°（西南）→ 中心在锚点西南
    expect(Math.abs(offE - offN)).toBeLessThan(60); // 东西 / 北两个分量近似相等（225°）
    // 96 B UBO 的 planeCenter（xyz）与 cloudShadow.centerEcef 同一中心、params.x = EARTH_SCALE / 生效边长
    expect(s[3]).toBeCloseTo(rcExpected, 6);
    expect(s[12]).toBeCloseTo(Camera.EARTH_SCALE / extentExp, 2); // extentScale = EARTH_SCALE / extentM
    expect(s[13]).toBeCloseTo(0.65, 6); // shadowIntensity 缺省
    expect(s[14]).toBeCloseTo(1, 6); // coverage（setWeatherState 刚设为 1）
    // 真 ENU：东向量的 x / y 分量 = −sin(lon) / cos(lon)（不是 CloudLayer 的 ŷ×up 基）
    expect(info.eastDir[0]).toBeCloseTo(-Math.sin(117.66 * Math.PI / 180), 5);
    expect(info.eastDir[1]).toBeCloseTo(Math.cos(117.66 * Math.PI / 180), 5);
    expect(info.eastDir[2]).toBe(0);
    expect(Math.hypot(...info.northDir)).toBeCloseTo(1, 6);
  });

  it('转移：同尺寸 resize 幂等；改尺寸 → 低分辨率 RT 重建（ceil(w/div)）、旧 RT destroy、历史作废', () => {
    const O = VC_PARAMS_OFFSETS;
    vc.resize(1280, 720); // 与当前生效尺寸相同：不作废历史
    vc.execute(makeEncoder().encoder, target, 100.808);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.blend)[1]).toBe(1);
    const oldRays = h.textures.filter((t) => t.label === 'VolumetricClouds.RayA');
    vc.resize(640, 360);
    expect(vc.stats().historyValid).toBe(false);
    vc.execute(makeEncoder().encoder, target, 100.824);
    const p = lastWrite(h, 'VolumetricClouds.ParamsUBO');
    expect(slot(p, O.sizes)).toEqual([320, 180, 640, 360]);
    expect(slot(p, O.blend).slice(0, 2)).toEqual([1, 0]);
    const rays = h.textures.filter((t) => t.label === 'VolumetricClouds.RayA');
    expect(rays.length).toBe(oldRays.length + 1);
    expect(oldRays.every((t) => t.destroyed)).toBe(true);
    const cur = rays[rays.length - 1];
    expect(cur.desc.format).toBe('rgba16float');
    expect(cur.desc.size).toEqual([320, 180, 1]);
    expect(cur.desc.usage! & GPUTextureUsage.RENDER_ATTACHMENT).toBeTruthy();
    expect(cur.desc.usage! & GPUTextureUsage.TEXTURE_BINDING).toBeTruthy();
    // r16float 距离 RT 同步重建
    expect(h.textures.filter((t) => t.label === 'VolumetricClouds.DistA').map((t) => [t.desc.format, t.destroyed])).toEqual([['r16float', true], ['r16float', false]]);
    // 非法尺寸（0 / 负 / 非有限）忽略
    vc.resize(0, 0);
    vc.resize(Number.NaN, 10);
    expect(slot(lastWrite(h, 'VolumetricClouds.ParamsUBO'), O.sizes).slice(2)).toEqual([640, 360]);
  });

  it('转移：setTargetFormat 只重建合成管线（自持 RT 的 ray / 云影 compute 不重建），同格式幂等', () => {
    const before = [h.renderPipelines.length, h.computePipelines.length, h.textures.length, h.bindGroups.length];
    vc.setTargetFormat('rgba16float');
    expect(h.renderPipelines.length).toBe(before[0]); // 惰性：prepare 才重建
    vc.prepare();
    expect(h.renderPipelines.length).toBe(before[0] + 1);
    const last = h.renderPipelines[h.renderPipelines.length - 1];
    expect(last.label).toBe('VolumetricClouds.Composite');
    expect((Array.from(last.fragment!.targets)[0] as GPUColorTargetState).format).toBe('rgba16float');
    expect(h.computePipelines.length).toBe(before[1]);
    expect(h.textures.length).toBe(before[2]);
    expect(h.bindGroups.length).toBe(before[3]);
    vc.setTargetFormat('rgba16float');
    vc.prepare();
    expect(h.renderPipelines.length).toBe(before[0] + 1);
    // 新格式下照常录制三条 pass
    const e = makeEncoder();
    vc.execute(e.encoder, target, 100.84);
    expect(e.computePasses).toHaveLength(1);
    expect(e.renderPasses).toHaveLength(2);
    expect(e.renderPasses[1].pipeline).toEqual({ label: 'VolumetricClouds.Composite', index: h.renderPipelines.length - 1 }); // 新格式那条
    // 换回交换链格式再建一次（HDR 链开关）
    vc.setTargetFormat('bgra8unorm');
    vc.prepare();
    expect(h.renderPipelines.length).toBe(before[0] + 2);
  });

  it('后置条件：destroy() 释放全部缓冲 / 纹理，getter 置 null；之后所有入口均为安全空操作（不抛、不改状态、不写 GPU）', () => {
    const alive = h.textures.filter((t) => !t.destroyed);
    expect(alive.length).toBeGreaterThanOrEqual(4);
    expect(h.buffers.some((b) => !b.destroyed)).toBe(true);
    vc.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(h.textures.every((t) => t.destroyed)).toBe(true);
    expect(vc.cloudShadow).toBeNull();
    expect(vc.cloudShadowSource).toBeNull();
    const writes = h.writes.length;
    const e = makeEncoder();
    vc.execute(e.encoder, target, 200.0);
    vc.prepare();
    vc.destroy();
    expect(e.computePasses).toHaveLength(0);
    expect(e.renderPasses).toHaveLength(0);
    expect(h.writes.length).toBe(writes);
    expect(h.buffers.length).toBe(2);
    expect(vc.stats().historyValid).toBe(false);
    // destroy 之后：写入入口是安全空操作——连非法参数也不抛（页面切换云种类时 WeatherSystem.destroy()
    // 可能晚于云实例销毁，它还会回写基准天气 / 光照 / 闪电），状态快照逐字段不变
    const snap = JSON.stringify(vc.stats());
    expect(vc.show).toBe(true);
    expect(() => vc.setWeatherState({
      cloudCover: 9, cloudDarkness: -1, cloudType: 'cirrus' as CloudType,
      windDirDeg: Number.NaN, windSpeedMs: -5, show: 'yes' as unknown as boolean,
    })).not.toThrow();
    expect(() => vc.setWeatherState(null as unknown as VolumetricCloudWeather)).not.toThrow();
    expect(() => vc.setLighting({ sunIntensity: Number.NaN, ambient: [-1, Number.NaN, 1] })).not.toThrow();
    expect(() => vc.setLighting(null as unknown as { sunIntensity: number; ambient: readonly [number, number, number] })).not.toThrow();
    expect(() => vc.setSunDirection([0, 0, 0])).not.toThrow();
    expect(() => vc.setSunDirection([1, 2] as unknown as [number, number, number])).not.toThrow();
    expect(() => vc.setLightningFlash(Number.NaN)).not.toThrow(); // 若未短路会把 0.5 的清零 → 快照比对会抓到
    // W6（波 D 轨 B）：方位照亮入口在 destroy 后同样是安全空操作（不抛错、不改状态），且状态已复位
    vc.setLightningBolt([0.5, 0.2, 0.8], 0.8);
    expect(vc.stats().lightningBoltIntensity).toBe(0);
    expect(() => vc.setShow(1 as unknown as boolean)).not.toThrow();
    expect(() => vc.setShow(false)).not.toThrow();
    expect(() => vc.setDepthView(null as unknown as GPUTextureView)).not.toThrow();
    expect(() => vc.updateCamera(makeCamera())).not.toThrow();
    expect(() => vc.resize(10, 10)).not.toThrow();
    expect(() => vc.resetHistory()).not.toThrow();
    expect(() => vc.setTargetFormat('rgba16float')).not.toThrow();
    expect(vc.show).toBe(true);
    expect(JSON.stringify(vc.stats())).toBe(snap);
    expect(vc.cloudShadow).toBeNull();
    expect(vc.cloudShadowSource).toBeNull();
    expect(h.writes.length).toBe(writes);
  });
});

describe('VolumetricClouds — 安全闸（深度 / 显隐 / 初始化失败）', () => {
  const target = { label: 'sceneRT' } as unknown as GPUTextureView;

  it('前置条件：未 setDepthView（或 getter 返回 null）→ 警告一次并整个跳过；show=false 同样跳过；恢复后照常录制（low 档：1/4 分辨率、24 / 4 步）', () => {
    const h = makeHarness();
    const vc = makeClouds(h, { quality: 'low' });
    vc.updateCamera(makeCamera());
    const e = makeEncoder();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      vc.execute(e.encoder, target, 1.0);
      vc.execute(e.encoder, target, 1.016);
      expect(e.computePasses).toHaveLength(0);
      expect(e.renderPasses).toHaveLength(0);
      expect(h.writes).toHaveLength(0);
      const depthWarns = warn.mock.calls.filter((c) => String(c[0]).includes('setDepthView'));
      expect(depthWarns).toHaveLength(1); // 只警告一次
      vc.setDepthView(() => null);
      vc.execute(e.encoder, target, 1.032);
      expect(e.renderPasses).toHaveLength(0);
      vc.setDepthView({ label: 'depth' } as unknown as GPUTextureView);
      vc.setShow(false);
      vc.execute(e.encoder, target, 1.048);
      expect(e.renderPasses).toHaveLength(0); // show=false：EffectManager 不会调，直接调也尊重
      vc.setShow(true);
      vc.execute(e.encoder, target, 1.064);
      expect(e.renderPasses).toHaveLength(2);
      const p = lastWrite(h, 'VolumetricClouds.ParamsUBO');
      expect(slot(p, VC_PARAMS_OFFSETS.sizes)).toEqual([320, 180, 1280, 720]); // ceil(1280/4) × ceil(720/4)
      expect(slot(p, VC_PARAMS_OFFSETS.misc).slice(2)).toEqual([24, 4]);
      expect(e.computePasses[0].dispatch).toEqual([128, 128]);
    } finally {
      warn.mockRestore();
    }
  });

  it('前置条件 → 后置条件：prepare 时 device 抛错 → console.error 报错并置闸禁用（不静默吞错），getter 保持 null、不重试', () => {
    const h = makeHarness();
    const device = { ...(h.ctx.device as unknown as Record<string, unknown>), createBuffer: () => { throw new Error('boom'); } };
    const badCtx = { ...(h.ctx as unknown as Record<string, unknown>), device } as unknown as Context;
    const vc = new VolumetricClouds({ context: badCtx, center: [117.66, 27.7] });
    const err = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      vc.prepare();
      expect(err).toHaveBeenCalledTimes(1);
      expect(String(err.mock.calls[0][0])).toContain('初始化失败');
      expect((err.mock.calls[0][1] as Error).message).toContain('boom');
      expect(vc.cloudShadowSource).toBeNull();
      expect(vc.cloudShadow).toBeNull();
      vc.prepare(); // 已置闸：不再重试、不再报错
      expect(err).toHaveBeenCalledTimes(1);
      vc.setTargetFormat('rgba16float'); // 失败闸置位后格式切换也早退
      vc.prepare();
      expect(err).toHaveBeenCalledTimes(1);
    } finally {
      err.mockRestore();
    }
  });
});

describe('VolumetricClouds — 云影强度随云底压暗缩放（R6 主会话调参：雪 / 多云柔影，雨 / 雷暴实影）', () => {
  it('不变量：系数 ∈ [base, 1]、随 cloudDarkness 单调不减；ref 处 = base；≥ base+gain 处封顶 1', () => {
    const { base, ref, gain } = VC_SHADOW_STRENGTH;
    expect(cloudShadowStrength(ref)).toBeCloseTo(base, 12);
    expect(cloudShadowStrength(1)).toBe(1);
    expect(cloudShadowStrength(0)).toBe(base); // 越过 ref 往下钳到 base
    let prev = -Infinity;
    for (let d = 0; d <= 1.0001; d += 0.05) {
      const s = cloudShadowStrength(d);
      expect(s).toBeGreaterThanOrEqual(base - 1e-12);
      expect(s).toBeLessThanOrEqual(1);
      expect(s).toBeGreaterThanOrEqual(prev - 1e-12); // 单调不减
      prev = s;
    }
    // 三个代表天气：雪（0.35）= base；雨（0.6）= base + gain·0.25；雷暴（0.83）封顶 1
    expect(cloudShadowStrength(0.35)).toBeCloseTo(base, 12);
    expect(cloudShadowStrength(0.6)).toBeCloseTo(base + gain * 0.25, 12);
    expect(cloudShadowStrength(0.83)).toBe(1);
  });

  it('前置条件：非有限 cloudDarkness 按 ref 处理（= base），不产生 NaN', () => {
    expect(cloudShadowStrength(Number.NaN)).toBe(VC_SHADOW_STRENGTH.base);
    expect(cloudShadowStrength(Number.POSITIVE_INFINITY)).toBe(VC_SHADOW_STRENGTH.base);
  });

  it('后置条件：云影消费 UBO 的 intensity 槽（s[13]）= shadowIntensity × cloudShadowStrength(cloudDarkness)', () => {
    const h = makeHarness();
    const vc = makeClouds(h, { shadowIntensity: 0.8 });
    vc.prepare();
    const write = (darkness: number): number => {
      vc.setWeatherState({ cloudCover: 0.9, cloudDarkness: darkness, cloudType: 'stratus', windDirDeg: 0, windSpeedMs: 5, show: true });
      (vc as unknown as { _writeShadowParams(): void })._writeShadowParams();
      const last = h.writes.filter((w) => w.label.includes('ShadowUBO')).pop();
      return last ? last.f32[13] : Number.NaN;
    };
    expect(write(0.35)).toBeCloseTo(0.8 * VC_SHADOW_STRENGTH.base, 6); // 雪：柔影（0.40×）
    expect(write(0.6)).toBeCloseTo(0.8 * (VC_SHADOW_STRENGTH.base + VC_SHADOW_STRENGTH.gain * 0.25), 6); // 雨
    expect(write(0.83)).toBeCloseTo(0.8, 6); // 雷暴：实影（封顶 1）
  });
});

/**
 * W6（波 D 轨 B）云内闪电方位照亮（VcParams.bolt @384）。六属性：
 *  - 状态：setLightningBolt 的落点 / 方位强度（与 setLightningFlash 的标量整层闪亮各自独立叠加）；
 *  - 转移：落点 / 强度 / null / 0 / 非有限各态切换 → 下一帧 UBO 槽同步；destroy 后复位且空操作；
 *  - 前置条件：越界强度钳到 0..1、非有限强度或非法落点视为关闭（不抛错，宿主每帧可无条件下发）；
 *  - 后置条件：bolt 槽 = 锚点局部 ENU 米（手算对照）+ 方位强度；整份 VcParams 100 floats / 400 B；
 *  - 不变量：bolt.w == 0 时着色权重恒 1.0（与旧式逐位相等）；VC_BOLT_* 导出常量 = WGSL 同名 const；
 *  - 活性：每帧 execute 都写出带 bolt 槽的 VcParams（多个时间点重复采样）。
 */
describe('VolumetricClouds — W6 云内闪电方位照亮（VcParams.bolt @384）', () => {
  const target = { label: 'sceneRT' } as unknown as GPUTextureView;
  const depthView = { label: 'gbufferDepth' } as unknown as GPUTextureView;
  let h: Harness;
  let vc: VolumetricClouds;
  let clock = 300.0;
  const run = (): Float32Array => {
    clock += 0.016;
    vc.execute(makeEncoder().encoder, target, clock);
    return lastWrite(h, 'VolumetricClouds.ParamsUBO');
  };
  // 手算锚点局部 ENU（与 VolumetricClouds 构造同式）：center = [117.66, 27.7] 椭球面点 → up = normalize(ground)、
  // east = normalize(ẑ × up)、north = up × east；局部米 = (p − anchor) 投影到基 × EARTH_SCALE。
  const E = Camera.EARTH_SCALE;
  const ground: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(117.66, 27.7, 0, ground);
  const gm = Math.hypot(ground[0], ground[1], ground[2]);
  const upL: number[] = [ground[0] / gm, ground[1] / gm, ground[2] / gm];
  const em = Math.hypot(upL[0], upL[1]);
  const eastL: number[] = [-upL[1] / em, upL[0] / em, 0];
  const northL: number[] = [
    upL[1] * eastL[2] - upL[2] * eastL[1],
    upL[2] * eastL[0] - upL[0] * eastL[2],
    upL[0] * eastL[1] - upL[1] * eastL[0],
  ];
  const toLocal = (p: readonly [number, number, number]): [number, number, number] => {
    const rx = p[0] - ground[0], ry = p[1] - ground[1], rz = p[2] - ground[2];
    return [
      (rx * eastL[0] + ry * eastL[1] + rz * eastL[2]) * E,
      (rx * northL[0] + ry * northL[1] + rz * northL[2]) * E,
      (rx * upL[0] + ry * upL[1] + rz * upL[2]) * E,
    ];
  };
  /** 相对容差 1e-3（f32 存储 km 级局部坐标）。 */
  const closeRel = (got: number, exp: number): void => {
    expect(Math.abs(got - exp)).toBeLessThanOrEqual(1e-3 * Math.max(1, Math.abs(exp)));
  };
  // 典型落点：锚点以东 2.4 km、以北 −1.1 km、地面以上 120 m（归一化 ECEF）
  const origin: [number, number, number] = [
    ground[0] + (eastL[0] * 2400 + northL[0] * -1100 + upL[0] * 120) / E,
    ground[1] + (eastL[1] * 2400 + northL[1] * -1100 + upL[1] * 120) / E,
    ground[2] + (eastL[2] * 2400 + northL[2] * -1100 + upL[2] * 120) / E,
  ];

  beforeAll(() => {
    h = makeHarness();
    vc = makeClouds(h);
    vc.setDepthView(() => depthView);
    vc.updateCamera(makeCamera(0.1));
    vc.prepare();
  });

  it('不变量：VC_BOLT_* 导出常量 = WGSL 同名 const；方位项按水平距离近强远弱、远侧只留微弱底光（E2-R2 定值 1600 / 0.10 / 1.55）', () => {
    const code = blankWgslComments(VC_RAY_WGSL);
    const wgslConst = (name: string): number => {
      const m = new RegExp(`const\\s+${name}\\s*:\\s*f32\\s*=\\s*([0-9.eE+-]+)\\s*;`).exec(code);
      expect(m, `WGSL 常量 ${name} 不存在`).not.toBeNull();
      return Number(m![1]);
    };
    expect(wgslConst('VC_BOLT_RADIUS_M')).toBe(VC_BOLT_RADIUS_M);
    expect(wgslConst('VC_BOLT_BASE')).toBe(VC_BOLT_BASE);
    expect(wgslConst('VC_BOLT_GAIN')).toBe(VC_BOLT_GAIN);
    // 常量钉值（R2 定值：水平距离 + boltDrive 后按真机隔离复测调参 —— BASE 0.30 时远侧底光在 ACES 下也亮到 ~116 灰阶、近 / 远只差 +3；
    // 降到 BASE 0.10、GAIN 2.40（E2-R2 再降到 1.55 留对比度余量）→ 远侧只留微弱底光、近 / 远比 ≈16.5×；
    // 半径最后定值 2600 → 1600：抬头机位下 2600 m 的亮区铺满几乎整个云盖，1600 m 让亮区局部化（衰减点 R=1600 / 2R=3200 / ≥3R=4800）
    expect(VC_BOLT_RADIUS_M).toBe(1600);
    expect(VC_BOLT_BASE).toBe(0.1);
    expect(VC_BOLT_GAIN).toBe(1.55); // E2-R2：2.40 → 1.55（真机 p99≈217 成片近白、细丝无对比度；RADIUS / BASE 不动）
    expect(VC_BOLT_BASE + VC_BOLT_GAIN).toBeCloseTo(1.65, 12); // 通道正上方 atten = 0.10 + 1.55 = 1.65
    expect(VC_BOLT_BASE).toBeGreaterThanOrEqual(0.06); // 底光设计区间 0.06–0.12（过大抹平对比、过小远侧无底光）
    expect(VC_BOLT_BASE).toBeLessThanOrEqual(0.12);
    // 镜像 WGSL 方位项：atten(dH) = base + gain·exp(−(dH/r)²)，dH = 水平（东 / 北）距离，米
    const atten = (dH: number): number => VC_BOLT_BASE + VC_BOLT_GAIN * Math.exp(-((dH / VC_BOLT_RADIUS_M) ** 2));
    expect(atten(0)).toBeCloseTo(VC_BOLT_BASE + VC_BOLT_GAIN, 12);
    expect(atten(0)).toBeCloseTo(1.65, 12); // 通道正上方 atten 1.65（< flash 软上限 1.8：不再压进 ACES 肩部成片近白）
    expect(atten(0)).toBeGreaterThan(1.5);
    expect(atten(VC_BOLT_RADIUS_M)).toBeCloseTo(VC_BOLT_BASE + VC_BOLT_GAIN * Math.exp(-1), 12); // ≈ 0.670
    expect(atten(VC_BOLT_RADIUS_M)).toBeCloseTo(0.670, 3);
    expect(atten(2 * VC_BOLT_RADIUS_M)).toBeCloseTo(VC_BOLT_BASE + VC_BOLT_GAIN * Math.exp(-4), 12); // ≈ 0.128
    expect(atten(2 * VC_BOLT_RADIUS_M)).toBeCloseTo(0.128, 3);
    expect(atten(3 * VC_BOLT_RADIUS_M)).toBeLessThan(VC_BOLT_BASE + 0.01); // ≥3R 回落到接近底光（≈0.1002）
    expect(atten(3 * VC_BOLT_RADIUS_M)).toBeCloseTo(0.1002, 3);
    // 近 / 远比 ≈ 16.5×（1.65 / 0.1002）—— 软上限压缩后近落点 column 仍显著亮于远侧
    expect(atten(0) / atten(3 * VC_BOLT_RADIUS_M)).toBeGreaterThan(15);
    expect(atten(0) / atten(3 * VC_BOLT_RADIUS_M)).toBeLessThan(18);
    let prev = Number.POSITIVE_INFINITY;
    for (let d = 0; d <= 12000; d += 250) {
      const a = atten(d);
      expect(a).toBeLessThanOrEqual(prev);
      expect(a).toBeGreaterThanOrEqual(VC_BOLT_BASE);
      prev = a;
    }
  });

  it('不变量：bolt.w == 0 → 权重恒 1.0、boltDrive ≡ vc.misc.x（+0 / 正值逐位）→ 整层旧式逐位不变；directional 驱动独立发光（legacy=0 仍亮）且随强度连续增大', () => {
    const C = VC_CALIBRATION;
    // 镜像 WGSL：directional = clamp(bolt.w, 0, 1)；boltDrive = max(vc.misc.x, directional)；
    // boltAtten = base + gain·exp(−(dH / r)²)（dH = 水平距离 |p.xy − bolt.xy|）；
    // flashAtten = select(1.0, mix(1.0, boltAtten, directional), directional > 0.0)；
    // flash0 = (boltDrive·18·mask·dFlash·mix(1, 2.1, tower)) × flashAtten；flash = flash0 / (1 + flash0 / 1.8)。
    const wgslAtten = (boltW: number, dHM: number): number => {
      const directional = Math.min(1, Math.max(0, boltW));
      const rel = dHM / VC_BOLT_RADIUS_M;
      const boltAtten = VC_BOLT_BASE + VC_BOLT_GAIN * Math.exp(-(rel * rel));
      return directional > 0 ? (1 - directional) + boltAtten * directional : 1.0;
    };
    const flashOf = (flashBase: number, atten: number): number => {
      const f0 = Math.fround(flashBase * atten);
      return f0 / (1 + f0 / C.flashCap);
    };
    // ① 关闭态（directional = 0）：boltDrive = max(vc.misc.x, 0) ≡ vc.misc.x（实际域 [+0,1]：setLightningFlash 非负钳制）→
    //    权重恰 1.0 → 单精度乘法结果与旧式逐位相同（Object.is 覆盖 +0 / 次正规 / 极大）
    for (const mx of [0, 1e-30, 1e-8, 0.1, 0.5, 0.8, 1]) {
      expect(Object.is(Math.max(mx, 0), mx), `boltDrive(misc.x=${mx}, 0) === misc.x`).toBe(true);
    }
    const samples = [0, 1e-45, 1e-30, 0.1, 0.5, 1, 1.8, 9.9, 100, 1e30, 3.4028234e38];
    for (const fb of samples) {
      const fb32 = Math.fround(fb); // flashBase（= drive · 18 · mask · dFlash · mix）在 UBO / 着色器里按 f32 存的值
      const oldWay = fb32; // 旧式：无方位乘数（directional = 0 → flashAtten 恒 1.0）
      const newWay = Math.fround(fb32 * wgslAtten(0, 0)); // 新式：× 恒等权重 1.0
      expect(Object.is(newWay, oldWay), `flashBase=${fb}`).toBe(true);
      expect(Object.is(flashOf(fb32, wgslAtten(0, 2500)), oldWay / (1 + oldWay / C.flashCap)), `flash ${fb}`).toBe(true);
    }
    // ② 权重（directional）：通道轴正上方 dH = 0 时 0.25 / 0.5 / 0.8 / 1.0 严格递增；水平离开落点列 3R 的远侧更暗但 ≥ base
    const near = [0.25, 0.5, 0.8, 1.0].map((w) => wgslAtten(w, 0));
    for (let i = 1; i < near.length; i++) expect(near[i]).toBeGreaterThan(near[i - 1]);
    expect(near[0]).toBeCloseTo(0.25 * (VC_BOLT_BASE + VC_BOLT_GAIN) + 0.75, 12);
    expect(near[3]).toBeCloseTo(VC_BOLT_BASE + VC_BOLT_GAIN, 12);
    expect(near[3]).toBeCloseTo(1.65, 12);
    const farAtten = wgslAtten(1, VC_BOLT_RADIUS_M * 3);
    expect(farAtten).toBeGreaterThanOrEqual(VC_BOLT_BASE);
    expect(farAtten).toBeLessThan(0.12); // ≈ 0.1002（微弱底光；R2 定值前 0.30 在 ACES 下过亮）
    expect(farAtten).toBeCloseTo(0.1002, 3);
    expect(near[3] / farAtten).toBeGreaterThan(15); // 权重近 / 远比 ≈ 16.5×（directional = 0.8 时 mix 后 ≈ 5.2×）
    expect(near[3] / farAtten).toBeLessThan(18);
    expect(flashOf(9, near[3])).toBeGreaterThan(flashOf(9, farAtten)); // 通道正上方云塔发光 > 水平远侧
    expect(flashOf(9, farAtten)).toBeGreaterThan(0.55); // 远侧仍有微弱底光（≈ 0.601，不掉到 0）
    expect(flashOf(9, farAtten)).toBeGreaterThan(flashOf(9, VC_BOLT_BASE)); // 3R 处略高于纯底光
    expect(flashOf(9, farAtten)).toBeLessThan(flashOf(9, near[3]) * 0.5); // 且明显暗于近落点列（< 一半）
    // ③ 与高度无关（水平距离口径）：同一水平位置的云底 / 云顶权重相同，三维距离口径下曾被垂直差拉平
    const sameColumn = wgslAtten(1, 0);
    expect(sameColumn).toBeCloseTo(VC_BOLT_BASE + VC_BOLT_GAIN, 12);
    // ④ R2 根因二（真机 UBO / 像素实证）：legacy 整层闪 vc.misc.x = 0 时，直接 bolt.strike() 仍按 directional 独立点亮云体
    //    lit(miscX, boltW, dH)：驱动 = max(miscX, directional)，亮度经过同样软上限 cap；MAG 代表 18·mask·dFlash·mix
    const lit = (miscX: number, boltW: number, dHM: number): number => {
      const directional = Math.min(1, Math.max(0, boltW));
      const drive = Math.max(miscX, directional);
      const MAG = 18 * 0.3;
      const fb = Math.fround(Math.fround(drive * MAG));
      const atten = wgslAtten(boltW, dHM);
      const f0 = Math.fround(fb * atten);
      return f0 / (1 + f0 / C.flashCap);
    };
    // directional = 0 时权重恒 1.0：只由 legacy misc.x 驱动且与位置无关（旧式整层同亮）
    for (const mx of [0, 1e-30, 0.1, 0.5, 0.8, 1]) {
      expect(lit(mx, 0, 0)).toBe(lit(mx, 0, VC_BOLT_RADIUS_M * 3));
    }
    // 直接 bolt.strike()（misc.x = 0）：directional = 1 → 通道正上方显著亮（≈1.498）、水平远侧只剩微弱底光（≈0.416）；directional = 0 → 不发光（旧行为）
    const boltOnlyNear = lit(0, 1, 0);
    const boltOnlyFar = lit(0, 1, VC_BOLT_RADIUS_M * 3);
    expect(boltOnlyNear).toBeGreaterThan(1.45); // GAIN 1.55 后 ≈ 1.4975（旧 GAIN 2.40 时 ≈ 1.588）
    expect(boltOnlyFar).toBeGreaterThan(0.3); // 微弱底光仍 > 0（远侧不黑）
    expect(boltOnlyFar).toBeLessThan(0.5); // R2 定值：底光不再被 ACES 推到高亮
    expect(boltOnlyNear / boltOnlyFar).toBeGreaterThan(3); // 软上限后近 / 远亮度比 ≈ 3.8×（atten 比 25× 被 cap 压缩）
    expect(boltOnlyNear / boltOnlyFar).toBeLessThan(5);
    expect(lit(0, 0, 0)).toBe(0);
    expect(lit(0, 0, VC_BOLT_RADIUS_M * 3)).toBe(0);
    expect(lit(0, 0.5, 0)).toBeGreaterThan(0.5); // 半强度 directional 也独立发光
    expect(lit(0, 0.5, 0)).toBeLessThan(boltOnlyNear);
    // 自然雷击（legacy 与 directional 同源同量级，如 0.9 / 0.8）：max 取 legacy ≈ 旧值 → 近列被方位项放大、远列回落微弱底光
    expect(lit(0.9, 0.8, 0)).toBeGreaterThan(lit(0.9, 0, 0));
    expect(lit(0.9, 0.8, VC_BOLT_RADIUS_M * 3)).toBeLessThan(lit(0.9, 0, 0));
    expect(lit(0.9, 0.8, VC_BOLT_RADIUS_M * 3)).toBeGreaterThan(0.3); // 远侧仍有一层底光（≈ 0.775）
    expect(lit(0.9, 0.8, VC_BOLT_RADIUS_M * 3)).toBeLessThan(lit(0.9, 0.8, 0) * 0.6); // 远列明显暗于近列
  });

  /** 直接调 _fillFrame（不经 GPU）：新实例 + 同一相机 / 时间 / 天气 → 取整份 VcParams 载荷（100 floats）做逐位对照。 */
  const fillUbo = (bolt: ((v: VolumetricClouds) => void) | null): Float32Array => {
    const h2 = makeHarness();
    const v2 = makeClouds(h2);
    const cam = makeCamera(0.1);
    v2.updateCamera(cam);
    v2.setWeatherState({ cloudCover: 1, cloudDarkness: 0.8, cloudType: 'cumulonimbus', windDirDeg: 90, windSpeedMs: 12, show: true });
    v2.setLightningFlash(0.5);
    if (bolt) bolt(v2);
    (v2 as unknown as { _fillFrame(c: Camera, t: number, w: number, h: number): unknown })._fillFrame(cam, 100, 1280, 720);
    return (v2 as unknown as { _params: Float32Array })._params;
  };

  it('不变量（逐位）：从未调用 / setLightningBolt(null,1) / 强度 0 / 强度 NaN → 整份 100 槽 VcParams 逐位相同（Object.is），bolt 槽全 0', () => {
    const O = VC_PARAMS_OFFSETS;
    const base = fillUbo(null);
    expect(base.length).toBe(100);
    const offs = [
      fillUbo((v) => v.setLightningBolt(null, 1)),
      fillUbo((v) => v.setLightningBolt(origin, 0)),
      fillUbo((v) => v.setLightningBolt(origin, Number.NaN)),
      fillUbo((v) => v.setLightningBolt([Number.NaN, 0, 0], 1)),
    ];
    for (const other of offs) {
      expect(other.length).toBe(100);
      expect(slot(other, O.bolt)).toEqual([0, 0, 0, 0]);
      for (let i = 0; i < base.length; i++) expect(Object.is(other[i], base[i]), `slot ${i}`).toBe(true);
    }
    // 开启方位照亮：bolt 槽 = 局部 ENU 米 + 强度；其余槽位（含 misc 的闪电标量）逐位不变
    const on = fillUbo((v) => v.setLightningBolt(origin, 0.8));
    const b = slot(on, O.bolt);
    const exp = toLocal(origin);
    closeRel(b[0], exp[0]); closeRel(b[1], exp[1]); closeRel(b[2], exp[2]);
    expect(b[3]).toBe(Math.fround(0.8));
    for (let i = 0; i < 96; i++) expect(Object.is(on[i], base[i]), `slot ${i} 不受方位照亮影响`).toBe(true);
    expect(slot(on, O.misc)[0]).toBe(0.5); // setLightningFlash(0.5) 原语义 / 槽位不变
  });

  it('状态 → 后置条件：setLightningBolt(origin, 0.8) 经 execute 写进 UBO（局部 ENU 米 = 手算：东 2400 / 北 −1100 / 天 120）；与 setLightningFlash 叠加；VcParams = 400 B / 100 floats', () => {
    const O = VC_PARAMS_OFFSETS;
    vc.setWeatherState({ cloudCover: 1, cloudDarkness: 0.8, cloudType: 'cumulonimbus', windDirDeg: 90, windSpeedMs: 12, show: true });
    vc.setLightningFlash(0.5);
    vc.setLightningBolt(origin, 0.8);
    const p = run();
    expect(p.length).toBe(VC_PARAMS_UBO_BYTES / 4);
    expect(p.length).toBe(100);
    const exp = toLocal(origin);
    expect(exp[0]).toBeCloseTo(2400, 6); // 手算口径自检
    expect(exp[1]).toBeCloseTo(-1100, 6);
    expect(exp[2]).toBeCloseTo(120, 6);
    const b = slot(p, O.bolt);
    closeRel(b[0], exp[0]); closeRel(b[1], exp[1]); closeRel(b[2], exp[2]);
    expect(b[3]).toBe(Math.fround(0.8));
    expect(slot(p, O.misc)[0]).toBe(0.5); // 整层闪亮标量仍照常写入（与方位照亮可同时生效）
    expect(vc.stats().lightningFlash).toBe(0.5);
    // 既有槽位不受影响：camPosL 仍是相机局部 ENU（z ≈ 4000 m 椭球高）
    const camL = slot(p, O.camPosL);
    expect(camL[2]).toBeGreaterThan(3950);
    expect(camL[2]).toBeLessThan(4050);
  });

  it('前置条件：越界强度钳到 0..1；非有限强度 / 非法落点视为关闭（不抛错）；关闭后合法写入照常生效', () => {
    const O = VC_PARAMS_OFFSETS;
    const exp = toLocal(origin);
    expect(() => vc.setLightningBolt(origin, 1.5)).not.toThrow();
    let b = slot(fillUbo((v) => v.setLightningBolt(origin, 1.5)), O.bolt);
    expect(b[3]).toBe(1);
    closeRel(b[0], exp[0]);
    b = slot(fillUbo((v) => v.setLightningBolt(origin, 1e9)), O.bolt);
    expect(b[3]).toBe(1);
    b = slot(fillUbo((v) => v.setLightningBolt(origin, 0.25)), O.bolt);
    expect(b[3]).toBe(0.25);
    const offCases: Array<(v: VolumetricClouds) => void> = [
      (v) => v.setLightningBolt(origin, -0.5),
      (v) => v.setLightningBolt(origin, Number.POSITIVE_INFINITY),
      (v) => v.setLightningBolt(origin, Number.NEGATIVE_INFINITY),
      (v) => v.setLightningBolt(origin, 'x' as unknown as number),
      (v) => v.setLightningBolt([1, Number.POSITIVE_INFINITY, 0], 0.8),
      (v) => v.setLightningBolt([1, 2] as unknown as [number, number, number], 0.8),
      (v) => v.setLightningBolt(undefined as unknown as [number, number, number], 0.8),
    ];
    for (const call of offCases) {
      let b2: number[] = [];
      expect(() => { b2 = slot(fillUbo(call), O.bolt); }).not.toThrow();
      expect(b2).toEqual([0, 0, 0, 0]);
    }
    // 关闭后合法写入照常生效（状态机无粘滞）
    vc.setLightningBolt(null, 1); run();
    vc.setLightningBolt(origin, 0.6);
    b = slot(run(), O.bolt);
    expect(b[3]).toBe(Math.fround(0.6));
    closeRel(b[1], exp[1]);
  });
});

/**
 * W8（波 E）运行时质量档。六属性：
 *  - 状态：quality / _preset（VOLUMETRIC_CLOUD_QUALITY_PRESET 单一来源）；
 *  - 转移：setQuality 换档 → stats 读数立即变 + resetHistory + _dirty；分辨率除数变化 → 下一帧 _ensureTargets 重建 RT；
 *  - 前置条件：非法值 RangeError（先校验后改状态）、destroy 后安全空操作、同档幂等；
 *  - 后置条件：下一帧 misc.zw = 新档 steps/lightSteps、low 档 ray 320×180、αmin 0.35 生效、high↔medium 同除数复用纹理；
 *  - 不变量：非法输入不改任何状态；同档不重置历史；
 *  - 活性：换档后下一帧即按新档渲染（misc 槽 / RT 尺寸 / α 序列均可从桩观测）。
 */
describe('VolumetricClouds — W8 运行时质量档 setQuality', () => {
  const target = { label: 'sceneRT' } as unknown as GPUTextureView;
  const depthView = { label: 'gbufferDepth' } as unknown as GPUTextureView;

  it('状态 + 前置条件：换档更新 stats().quality/steps/lightSteps；非法值 RangeError 且状态逐位不变；同档幂等不重置历史；destroy 后安全空操作', () => {
    const h = makeHarness();
    const vc2 = makeClouds(h, { quality: 'high' });
    vc2.setDepthView(() => depthView);
    vc2.updateCamera(makeCamera(0.1));
    vc2.prepare();
    expect(vc2.quality).toBe('high');
    expect(vc2.stats().quality).toBe('high');
    expect(vc2.stats().steps).toBe(VOLUMETRIC_CLOUD_QUALITY_PRESET.high.steps);
    expect(vc2.stats().lightSteps).toBe(VOLUMETRIC_CLOUD_QUALITY_PRESET.high.lightSteps);
    expect(vc2.stats().steps).toBe(64);
    expect(vc2.stats().lightSteps).toBe(6);
    vc2.execute(makeEncoder().encoder, target, 100.0);
    expect(vc2.stats().frameCount).toBe(1);
    expect(vc2.stats().historyValid).toBe(true);
    // 同档幂等：不重置历史、不置脏
    vc2.setQuality('high');
    expect(vc2.stats().frameCount).toBe(1);
    expect(vc2.stats().historyValid).toBe(true);
    // 非法值：RangeError（消息与构造处同风格）且状态逐位不变（先校验后改状态）
    const snap = JSON.stringify(vc2.stats());
    for (const bad of ['ultra', 'HIGH', '', null, undefined, 0, 1, {}, ['low']] as unknown[]) {
      expect(() => vc2.setQuality(bad as VolumetricCloudQuality), String(bad)).toThrow(RangeError);
    }
    expect(() => vc2.setQuality('nope' as VolumetricCloudQuality)).toThrow("VolumetricClouds.setQuality: quality 须为 'low' | 'medium' | 'high'，收到 nope");
    expect(JSON.stringify(vc2.stats())).toBe(snap);
    expect(vc2.quality).toBe('high');
    // 换档读数立即变：high → medium 32 / 6；medium → low 24 / 4；low → high 64 / 6
    vc2.setQuality('medium');
    expect(vc2.quality).toBe('medium');
    expect(vc2.stats().quality).toBe('medium');
    expect(vc2.stats().steps).toBe(32);
    expect(vc2.stats().lightSteps).toBe(6);
    vc2.setQuality('low');
    expect(vc2.quality).toBe('low');
    expect(vc2.stats().quality).toBe('low');
    expect(vc2.stats().steps).toBe(24);
    expect(vc2.stats().lightSteps).toBe(4);
    vc2.setQuality('high');
    expect(vc2.stats().steps).toBe(64);
    expect(vc2.stats().lightSteps).toBe(6);
    // destroy 后：安全空操作（连非法值也不抛、不改状态）
    vc2.destroy();
    expect(vc2.quality).toBe('high');
    expect(() => vc2.setQuality('low')).not.toThrow();
    expect(() => vc2.setQuality('bogus' as VolumetricCloudQuality)).not.toThrow();
    expect(vc2.quality).toBe('high'); // destroy 后不生效
  });

  it('转移：high→medium 同 ÷2 复用 RT 只换步数；medium→low ÷4 下一帧重建 ray/dist RT（320×180）、misc 按新档写入、resetHistory 后 α=1 且 low αmin 0.35 生效；low→high 再重建', () => {
    const h = makeHarness();
    const vc2 = makeClouds(h, { quality: 'high' });
    vc2.setDepthView(() => depthView);
    vc2.updateCamera(makeCamera(0.0));
    vc2.prepare();
    const O = VC_PARAMS_OFFSETS;
    const run = (t: number): Float32Array => {
      vc2.execute(makeEncoder().encoder, target, t);
      return lastWrite(h, 'VolumetricClouds.ParamsUBO')!;
    };
    /** 当前存活的 ray / dist RT（4 张：RayA/B、DistA/B；换除数时旧 4 张销毁、新 4 张创建）。 */
    const liveRay = (): typeof h.textures => h.textures.filter((x) => /\.(RayA|RayB|DistA|DistB)$/.test(x.label) && !x.destroyed);
    const raySize = (x: { desc: GPUTextureDescriptor }): number[] => (x.desc.size as number[]).slice(0, 2);
    // high 首帧：÷2 → 640×360、64 / 6
    let p = run(200.0);
    expect(slot(p, O.sizes)).toEqual([640, 360, 1280, 720]);
    expect(slot(p, O.misc).slice(2)).toEqual([64, 6]);
    expect(liveRay().length).toBe(4);
    expect(liveRay().map(raySize).every((s) => s[0] === 640 && s[1] === 360)).toBe(true);
    expect(vc2.stats().rayWidth).toBe(640);
    expect(vc2.stats().rayHeight).toBe(360);
    // 高档历史累积 1 帧 → α = 1/(1+1) = 0.5
    p = run(200.016);
    expect(vc2.stats().frameCount).toBe(2);
    expect(slot(p, O.blend).slice(0, 2)).toEqual([0.5, 1]);
    // high → medium：同 ÷2 → 纹理复用（存活 RT 仍 4 张同尺寸）；resetHistory 生效（frameCount 0 / historyValid false）
    vc2.setQuality('medium');
    expect(vc2.stats().frameCount).toBe(0);
    expect(vc2.stats().historyValid).toBe(false);
    p = run(200.032);
    expect(slot(p, O.misc).slice(2)).toEqual([32, 6]); // 新档步数下一帧生效
    expect(slot(p, O.blend).slice(0, 2)).toEqual([1, 0]); // resetHistory → α=1、不采样历史
    expect(slot(p, O.sizes)).toEqual([640, 360, 1280, 720]); // 同除数 → ray 尺寸不变
    expect(liveRay().length).toBe(4); // 纹理全部复用（没有新建 ray/dist RT）
    expect(vc2.stats().rayWidth).toBe(640);
    expect(vc2.stats().frameCount).toBe(1);
    expect(vc2.stats().historyValid).toBe(true);
    // medium 第 2 帧：历史重新累积 → α = 1/2（αmin 0.15 未触发）
    p = run(200.048);
    expect(slot(p, O.blend).slice(0, 2)).toEqual([0.5, 1]);
    // medium → low：除数 2 → 4 → 下一帧重建 4 张 RT（320×180），旧 4 张销毁；misc → 24 / 4；α 从 1 重新积累
    const rayRecordsBefore = h.textures.filter((x) => /\.(RayA|RayB|DistA|DistB)$/.test(x.label)).length;
    vc2.setQuality('low');
    expect(vc2.stats().historyValid).toBe(false);
    expect(vc2.stats().frameCount).toBe(0);
    p = run(200.064);
    expect(slot(p, O.sizes)).toEqual([320, 180, 1280, 720]); // ceil(1280/4)=320、ceil(720/4)=180
    expect(slot(p, O.misc).slice(2)).toEqual([24, 4]);
    expect(slot(p, O.blend).slice(0, 2)).toEqual([1, 0]);
    expect(vc2.stats().rayWidth).toBe(320);
    expect(vc2.stats().rayHeight).toBe(180);
    expect(liveRay().length).toBe(4);
    expect(liveRay().map(raySize).every((s) => s[0] === 320 && s[1] === 180)).toBe(true);
    expect(h.textures.filter((x) => /\.(RayA|RayB|DistA|DistB)$/.test(x.label)).length).toBe(rayRecordsBefore + 4); // 新建 4 张
    // low 档历史重新累积：第 2 帧 α=0.5；第 3 帧 α=max(1/3, αmin 0.35)=0.35（已换用 low 档 αmin，medium 的 0.15 不会钳到 0.35）
    p = run(200.080);
    expect(slot(p, O.blend).slice(0, 2)).toEqual([0.5, 1]);
    p = run(200.096);
    expect(slot(p, O.blend)[0]).toBeCloseTo(0.35, 6);
    expect(slot(p, O.blend)[1]).toBe(1);
    expect(slot(p, O.misc).slice(2)).toEqual([24, 4]);
    expect(vc2.stats().frameCount).toBe(3);
    // low → high：÷4 → ÷2 再重建 RT（640×360），misc 回 64 / 6，历史再次清零后 α = 1
    vc2.setQuality('high');
    p = run(200.112);
    expect(slot(p, O.sizes)).toEqual([640, 360, 1280, 720]);
    expect(slot(p, O.misc).slice(2)).toEqual([64, 6]);
    expect(slot(p, O.blend).slice(0, 2)).toEqual([1, 0]);
    expect(liveRay().length).toBe(4);
    expect(liveRay().map(raySize).every((s) => s[0] === 640 && s[1] === 360)).toBe(true);
    expect(vc2.stats().rayWidth).toBe(640);
    expect(vc2.stats().frameCount).toBe(1);
    // 全程只换档、不重建管线 / 模块（云影 compute 与渲染管线与档位无关）
    const pipelinesBefore = h.renderPipelines.length + h.computePipelines.length;
    vc2.setQuality('low');
    run(200.128);
    expect(h.renderPipelines.length + h.computePipelines.length).toBe(pipelinesBefore);
  });
});

/**
 * E2（波 F）云内放电通道（filamentary intra-cloud discharge）· R2 解析求交版。六属性：
 *  - 状态：bolt 落点 xy / 云底云顶（bandLo/bandHi）/ directional / boltDrive / 每像素解析量（chanA、haloA、tHit、hasHit）；
 *  - 转移：directional == 0 → 不进通道块 → chanA/haloA/tHit ≡ 0、hasHit = false、dischargeE ≡ 0、flashAtten ≡ 1.0（逐位同旧）；
 *    directional > 0 → 6 分支 × 18 段折线最近点（108 段 / 像素 ≤ 120）→ chan/halo/tHit → flashAtten 电离晕加成 + 跨步发光（wStep·Tdis·E'）；
 *  - 前置条件：通道仅存在于高度带 [START_H, END_H] 内（折线顶点 z = bandLo + u·spanZ，u ∈ {1/SEGMENTS … 1}）；
 *  - 后置条件：底端钉在落点列（u=0 偏移 0）、顶端收敛（u=1 偏移 ≤ 0.15·AMP·amp）；E 经 CAP 软限幅 ≤ CAP；tHit ∈ [tLo, tHi]；
 *    跨步权重 Σ wStep ≡ 1（连续步区间上恰含 tHit 的一步覆盖，无抖动量调制）；未跨过时由循环后余量补 1 次（不重复）；
 *  - 不变量：确定性（同光线同落点同值）、解析最近距离 = 暴力采样最小距离（误差 ≤ 0.05 m）、exp 衰减律自洽、>3·HALO ≈ 0；
 *  - 活性：directional ∈ (0,1] 任一正强度都产生非零通道发光（随 boltDrive 线性驱动、过载封顶）。
 * 镜像（JS）与 WGSL 逐式同写（见 VolumetricCloudShader.ts vcRaySegDist 与 vcRaymarch 顶部 E2-R2 块 / 循环内 wStep 块），数值对照用。
 */
describe('VolumetricClouds — E2 云内放电通道（VC_DISCHARGE_*）', () => {
  const fract = (x: number): number => x - Math.floor(x);
  const smooth = (a: number, b: number, x: number): number => {
    const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const SHELL_LO = 3900;
  const SHELL_HI = 9100;
  const BAND_LO = SHELL_LO + (SHELL_HI - SHELL_LO) * VC_DISCHARGE_START_H;
  const BAND_HI = SHELL_LO + (SHELL_HI - SHELL_LO) * VC_DISCHARGE_END_H;
  const SPAN_Z = BAND_HI - BAND_LO;
  /** 分支参数镜像（主通道 + 3 分叉；方位 / 相位 / 频率由落点 xy 哈希微扰）。 */
  const branchParams = (bx: number, by: number, k: number): { az: number; amp: number; wgt: number; f1: number; f2: number; ph1: number; ph2: number; seedH: number } => {
    const seedH = fract(Math.sin(bx * 12.9898 + by * 78.233) * 43758.5453);
    let az = 0.6, amp = 0.25, wgt = 1.0;
    if (k === 1) { az = 2.5; amp = 0.8; wgt = 0.75; } else if (k === 2) { az = 4.1; amp = 0.9; wgt = 0.65; } else if (k === 3) { az = 5.4; amp = 1.0; wgt = 0.55; } else if (k === 4) { az = 3.3; amp = 0.6; wgt = 0.50; } else if (k === 5) { az = 6.05; amp = 0.95; wgt = 0.45; }
    az += (fract(seedH + k * 0.618) - 0.5) * 0.5;
    return {
      az, amp, wgt, seedH,
      ph1: fract(seedH * 7.31 + k * 1.37) * 6.2831853,
      ph2: fract(seedH * 3.71 + k * 2.53) * 6.2831853,
      f1: 8.4 + fract(seedH + k * 0.317) * 1.9,
      f2: 18.3 + fract(seedH * 1.91 + k * 0.419) * 4.1,
    };
  };
  /** 高度分数 u 处分支 k 的中心点（局部 ENU 米）。 */
  const centerAt = (bx: number, by: number, k: number, u: number): [number, number, number] => {
    const pr = branchParams(bx, by, k);
    const zigS = smooth(0, 0.18, u) * (1 - 0.85 * smooth(0.8, 1, u));
    const z = zigS * (Math.sin(u * pr.f1 + pr.ph1) * 0.65 + Math.sin(u * pr.f2 + pr.ph2) * 0.35);
    return [bx + Math.cos(pr.az) * VC_DISCHARGE_AMP_M * pr.amp * z, by + Math.sin(pr.az) * VC_DISCHARGE_AMP_M * pr.amp * z, BAND_LO + u * SPAN_Z];
  };
  /** dot3 / clamp01（镜像 WGSL 的点积 / 钳制用）。 */
  const dot3 = (u: readonly number[], v: readonly number[]): number => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
  /**
   * 光线–线段最近距离（与 WGSL vcRaySegDist 逐式同写）：解无约束最近点 → 钳 s → 按钳后 s 重投影 t（钳 [tLo, tHi]）→ 再投影回 s。
   * 返回 [tHit, distM]。近平行分支与 WGSL 同（s 投影 + t 重投影）。
   */
  const raySegDist = (ro: readonly number[], rd: readonly number[], pa: readonly number[], pb: readonly number[], tLo: number, tHi: number): [number, number] => {
    const D = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    const w0 = [ro[0] - pa[0], ro[1] - pa[1], ro[2] - pa[2]];
    const a = dot3(rd, rd);
    const b = dot3(rd, D);
    const cS = Math.max(dot3(D, D), 1e-8);
    const e = dot3(w0, rd);
    const g = dot3(w0, D);
    const denom = a * cS - b * b;
    let t = 0, s = 0;
    if (denom > 1e-8) {
      t = (b * g - e * cS) / denom;
      s = (g - b * e) / denom;
    } else {
      s = clamp01(g / cS);
      t = (s * b - e) / a;
    }
    s = clamp01(s);
    t = Math.min(tHi, Math.max(tLo, (s * b - e) / a));
    s = clamp01(dot3([w0[0] + t * rd[0], w0[1] + t * rd[1], w0[2] + t * rd[2]], D) / cS);
    const diff = [w0[0] + t * rd[0] - s * D[0], w0[1] + t * rd[1] - s * D[1], w0[2] + t * rd[2] - s * D[2]];
    return [t, Math.hypot(diff[0], diff[1], diff[2])];
  };
  /**
   * 解析求交整点镜像（E2-R2；与 WGSL vcRaymarch 顶部 E2-R2 块逐式同写）：光线 (ro, rd)、窗口 [tLo, tHi]、落点 (bx, by)、
   * directional / drive → { chan, halo, tHit, hasHit, discharge0, dischargeE }。仅 directional > 0 计算；全局取最近段。
   */
  const mirror = (ro: readonly number[], rd: readonly number[], tLo: number, tHi: number, bx: number, by: number, directional: number, drive: number) => {
    let chan = 0, halo = 0, tHit = 0, hasHit = false;
    if (directional > 0) {
      let bestD = 1e9, bestW = 0, bestT = 0;
      for (let k = 0; k < VC_DISCHARGE_BRANCHES; k++) {
        const pr = branchParams(bx, by, k);
        let pPrev: number[] = [bx, by, BAND_LO];
        for (let j = 0; j < VC_DISCHARGE_SEGMENTS; j++) {
          const u1 = (j + 1) / VC_DISCHARGE_SEGMENTS;
          const p1 = centerAt(bx, by, k, u1);
          const [th, d] = raySegDist(ro, rd, pPrev, p1, tLo, tHi);
          if (d < bestD) { bestD = d; bestW = pr.wgt; bestT = th; }
          pPrev = p1;
        }
      }
      const crA = bestD / VC_DISCHARGE_CORE_RADIUS_M;
      chan = bestW * Math.exp(-(crA * crA));
      const hrA = bestD / VC_DISCHARGE_HALO_RADIUS_M;
      halo = bestW * Math.exp(-(hrA * hrA));
      tHit = bestT;
      hasHit = true;
    }
    const d0 = [
      0.78 * chan * VC_DISCHARGE_CORE_GAIN + 0.45 * halo * VC_DISCHARGE_HALO_GAIN,
      0.86 * chan * VC_DISCHARGE_CORE_GAIN + 0.60 * halo * VC_DISCHARGE_HALO_GAIN,
      1.0 * chan * VC_DISCHARGE_CORE_GAIN + 1.0 * halo * VC_DISCHARGE_HALO_GAIN,
    ].map((x) => x * drive);
    const dis = d0.map((x) => x / (1 + x / VC_DISCHARGE_CAP));
    return { chan, halo, tHit, hasHit, discharge0: d0, dischargeE: dis };
  };  const BX = 539.478, BY = 5247.672; // 主会话 p8 机位实测落点局部 ENU（米）
  /** 测试光线：RO = C0 − 3000·x̂，RD = x̂ → 恰好穿过主通道 u=0.5 顶点 C0（t = 3000 处 d = 0）。 */
  const C0 = centerAt (BX, BY, 0, 0.5);
  const RO: readonly number[] = [C0[0] - 3000, C0[1], C0[2]];
  const RD: readonly number[] = [1, 0, 0];
  const TLO = 0, THI = 6000;

  it('不变量：VC_DISCHARGE_* 导出常量 = WGSL 同名 const；设计终值（分支 6、段数 18、高度带、core<halo、CAP 4.8、ION 0.30、PIERCE 0.08）；骨架端点固定且确定性', () => {
    const code = blankWgslComments(VC_RAY_WGSL);
    const wgslConst = (name: string): number => {
      const re = new RegExp('const\\s+' + name + '\\s*:\\s*f32\\s*=\\s*([0-9.eE+-]+)\\s*;');
      const m = re.exec(code);
      expect(m, `WGSL 常量 ${name} 不存在`).not.toBeNull();
      return Number(m![1]);
    };
    const pairs: ReadonlyArray<readonly [string, number]> = [
      ['VC_DISCHARGE_BRANCHES', VC_DISCHARGE_BRANCHES], ['VC_DISCHARGE_START_H', VC_DISCHARGE_START_H],
      ['VC_DISCHARGE_END_H', VC_DISCHARGE_END_H], ['VC_DISCHARGE_AMP_M', VC_DISCHARGE_AMP_M],
      ['VC_DISCHARGE_CORE_RADIUS_M', VC_DISCHARGE_CORE_RADIUS_M], ['VC_DISCHARGE_HALO_RADIUS_M', VC_DISCHARGE_HALO_RADIUS_M],
      ['VC_DISCHARGE_CORE_GAIN', VC_DISCHARGE_CORE_GAIN], ['VC_DISCHARGE_HALO_GAIN', VC_DISCHARGE_HALO_GAIN],
      ['VC_DISCHARGE_ION_GAIN', VC_DISCHARGE_ION_GAIN], ['VC_DISCHARGE_CAP', VC_DISCHARGE_CAP],
      ['VC_DISCHARGE_SEGMENTS', VC_DISCHARGE_SEGMENTS], ['VC_DISCHARGE_PIERCE', VC_DISCHARGE_PIERCE],
    ];
    for (const [name, v] of pairs) expect(wgslConst(name), name).toBe(v);
    expect([VC_DISCHARGE_BRANCHES, VC_DISCHARGE_START_H, VC_DISCHARGE_END_H, VC_DISCHARGE_AMP_M]).toEqual([6, 0.04, 0.85, 1300]);
    expect([VC_DISCHARGE_CORE_RADIUS_M, VC_DISCHARGE_HALO_RADIUS_M, VC_DISCHARGE_CORE_GAIN, VC_DISCHARGE_HALO_GAIN]).toEqual([42, 280, 10.5, 0.28]);
    expect([VC_DISCHARGE_ION_GAIN, VC_DISCHARGE_CAP]).toEqual([0.30, 4.8]);
    expect([VC_DISCHARGE_SEGMENTS, VC_DISCHARGE_PIERCE]).toEqual([18, 0.08]);
    expect(VC_DISCHARGE_CAP).toBeGreaterThanOrEqual(4.6);
    expect(VC_DISCHARGE_CAP).toBeLessThanOrEqual(5.6);
    expect(VC_DISCHARGE_SEGMENTS).toBeGreaterThanOrEqual(16);
    expect(VC_DISCHARGE_SEGMENTS).toBeLessThanOrEqual(22);
    expect(VC_DISCHARGE_PIERCE).toBeGreaterThanOrEqual(0.07);
    expect(VC_DISCHARGE_PIERCE).toBeLessThanOrEqual(0.10);
    // G1 锐化设计区间：细丝变细（core 36–48）、亮晕砍掉（halo 240–300 / HALO_GAIN 0.22–0.32 / ION 0.25–0.40）、每像素段数 ≤ 120
    expect(VC_DISCHARGE_CORE_RADIUS_M).toBeGreaterThanOrEqual(36);
    expect(VC_DISCHARGE_CORE_RADIUS_M).toBeLessThanOrEqual(48);
    expect(VC_DISCHARGE_HALO_RADIUS_M).toBeGreaterThanOrEqual(240);
    expect(VC_DISCHARGE_HALO_RADIUS_M).toBeLessThanOrEqual(300);
    expect(VC_DISCHARGE_HALO_GAIN).toBeGreaterThanOrEqual(0.22);
    expect(VC_DISCHARGE_HALO_GAIN).toBeLessThanOrEqual(0.32);
    expect(VC_DISCHARGE_ION_GAIN).toBeGreaterThanOrEqual(0.25);
    expect(VC_DISCHARGE_ION_GAIN).toBeLessThanOrEqual(0.40);
    expect(VC_DISCHARGE_BRANCHES * VC_DISCHARGE_SEGMENTS).toBeLessThanOrEqual(120);
    // R3 终值含义：PIERCE 0.08 → τ=10 时 Tdis = e^−0.8 ≈ 0.449、τ=20 时 e^−1.6 ≈ 0.202（深部通道仍可辨、向上自然渐弱）
    expect(Math.exp(-10 * VC_DISCHARGE_PIERCE)).toBeCloseTo(0.449, 3);
    expect(Math.exp(-20 * VC_DISCHARGE_PIERCE)).toBeCloseTo(0.202, 3);
    // G1：软上限峰值 E'（drive = 1、chan = halo = 1）≈ (3.04, 3.15, 3.32) radiance（R3 为 2.08/2.18/2.33 → 抬峰 ~45%）
    const peakE = [0.78 * VC_DISCHARGE_CORE_GAIN + 0.45 * VC_DISCHARGE_HALO_GAIN, 0.86 * VC_DISCHARGE_CORE_GAIN + 0.60 * VC_DISCHARGE_HALO_GAIN, 1.0 * VC_DISCHARGE_CORE_GAIN + 1.0 * VC_DISCHARGE_HALO_GAIN].map((x) => x / (1 + x / VC_DISCHARGE_CAP));
    expect(peakE[0]).toBeCloseTo(3.043, 3);
    expect(peakE[1]).toBeCloseTo(3.154, 3);
    expect(peakE[2]).toBeCloseTo(3.321, 3);
    expect(peakE[2]).toBeLessThan(VC_DISCHARGE_CAP);
    expect(VC_DISCHARGE_START_H).toBeGreaterThan(0);
    expect(VC_DISCHARGE_START_H).toBeLessThan(VC_DISCHARGE_END_H);
    expect(VC_DISCHARGE_END_H).toBeLessThan(1);
    expect(VC_DISCHARGE_CORE_RADIUS_M).toBeLessThan(VC_DISCHARGE_HALO_RADIUS_M);
    for (let k = 0; k < VC_DISCHARGE_BRANCHES; k++) {
      const pr = branchParams(BX, BY, k);
      const c0 = centerAt(BX, BY, k, 0);
      expect(c0[0]).toBe(BX); expect(c0[1]).toBe(BY); expect(c0[2]).toBeCloseTo(BAND_LO, 9);
      const c1 = centerAt(BX, BY, k, 1);
      expect(c1[2]).toBeCloseTo(BAND_HI, 9);
      const off1 = Math.hypot(c1[0] - BX, c1[1] - BY);
      expect(off1).toBeLessThanOrEqual(0.15 * VC_DISCHARGE_AMP_M * pr.amp + 1e-9);
      expect(pr.amp).toBeGreaterThanOrEqual(0.25);
      expect(pr.wgt).toBeLessThanOrEqual(1); expect(pr.wgt).toBeGreaterThanOrEqual(0.45);
    }
    const a = mirror(RO, RD, TLO, THI, BX, BY, 1, 1);
    const b = mirror(RO, RD, TLO, THI, BX, BY, 1, 1);
    expect(a).toEqual(b);
    expect(branchParams(BX, BY, 0).seedH).not.toBe(branchParams(BX + 137, BY - 91, 0).seedH);
    expect(BAND_LO).toBeCloseTo(3900 + 5200 * 0.04, 9);
    expect(BAND_HI).toBeCloseTo(3900 + 5200 * 0.85, 9);
  });

  it('转移 + 不变量：directional = 0 → 不进通道块（chan/halo/tHit ≡ 0、hasHit=false、dischargeE ≡ 0）且 flashAtten ≡ 1.0（逐位同旧）；directional > 0 → 解析最近点 + 电离晕 + drive 线性 + CAP 软限幅；raySegDist vs 暴力采样；ΣwStep ≡ 1', () => {
    // ① directional = 0：不进通道块 → chan/halo/tHit 恒 0、hasHit = false → dischargeE ≡ 0（flashAtten 经 select 恰 1.0）
    const off = mirror(RO, RD, TLO, THI, BX, BY, 0, 0.7);
    expect(off.chan).toBe(0);
    expect(off.halo).toBe(0);
    expect(off.tHit).toBe(0);
    expect(off.hasHit).toBe(false);
    expect(off.discharge0).toEqual([0, 0, 0]);
    expect(off.dischargeE).toEqual([0, 0, 0]);
    // flashAtten select 门：directional = 0 → 恒 1.0；×1.0 对 f32 逐位不变（覆盖 +0 / 次正规 / 大值）
    const atten = (directional: number, boltAtten: number, halo: number): number =>
      directional > 0 ? (1 - directional) + boltAtten * directional + halo * VC_DISCHARGE_ION_GAIN * directional : 1.0;
    expect(atten(0, 0.1, 0)).toBe(1.0);
    for (const fb of [0, 1e-30, 0.3, 1.7, 9.9]) {
      const f32 = Math.fround(fb);
      expect(Object.is(Math.fround(f32 * atten(0, 1.65, 0)), f32)).toBe(true);
    }
    // ② directional > 0：光线穿过主通道 u=0.5 顶点 C0 → 解析最近距离 0 → chan = 主支权重 1.0、halo = 1.0、tHit = 3000
    const on = mirror(RO, RD, TLO, THI, BX, BY, 1, 1);
    expect(on.hasHit).toBe(true);
    expect(on.tHit).toBeCloseTo(3000, 0);
    expect(on.chan).toBeGreaterThan(0.999);
    expect(on.chan).toBeLessThanOrEqual(1 + 1e-12);
    expect(on.halo).toBeGreaterThan(0.999);
    // 电离晕加成：flashAtten = R2 权重 + halo·ION·directional > 纯 R2 权重；ION 0.6 → 增量 ≤ 0.6
    const dHp = Math.hypot(C0[0] - BX, C0[1] - BY);
    const ba = VC_BOLT_BASE + VC_BOLT_GAIN * Math.exp(-((dHp / VC_BOLT_RADIUS_M) ** 2)); // R2 水平距离权重（E2-R2：GAIN 1.55）
    expect(atten(1, ba, on.halo)).toBeGreaterThan(ba);
    expect(atten(1, ba, on.halo) - ba).toBeLessThanOrEqual(VC_DISCHARGE_ION_GAIN + 1e-12);
    // ③ 发光随 drive 单调驱动、过 CAP 软限幅 ≤ CAP 且增幅饱和（drive 翻倍 → 增幅 < 翻倍）；蓝通道经软限幅仍 > 1（亮而不纯白）
    const d1 = mirror(RO, RD, TLO, THI, BX, BY, 1, 1).dischargeE;
    const d2 = mirror(RO, RD, TLO, THI, BX, BY, 1, 0.5).dischargeE;
    const d4 = mirror(RO, RD, TLO, THI, BX, BY, 1, 2).dischargeE;
    for (let c = 0; c < 3; c++) {
      expect(d2[c]).toBeGreaterThan(0);
      expect(d2[c]).toBeLessThan(d1[c]);
      expect(d1[c]).toBeLessThanOrEqual(VC_DISCHARGE_CAP + 1e-12);
      expect(d4[c]).toBeGreaterThan(d1[c]);
      expect(d4[c]).toBeLessThan(VC_DISCHARGE_CAP);
      expect(d4[c]).toBeLessThan(d1[c] * 2 - 1e-9);
      expect(d1[c]).toBeLessThan(d2[c] * 2 - 1e-9);
    }
    expect(on.dischargeE[2]).toBeGreaterThan(1);
    // ④ 解析 vs 暴力采样核对：t 网格 0.05 m 步进 × 每点对线段的解析最近距离（点-段最近点解析钳 s）
    const brute = (ro: readonly number[], rd: readonly number[], pa: readonly number[], pb: readonly number[], tLo: number, tHi: number): [number, number] => {
      let bestD = Infinity, bestT = tLo;
      for (let t = tLo; t <= tHi; t += 0.05) {
        const qx = ro[0] + t * rd[0] - pa[0];
        const qy = ro[1] + t * rd[1] - pa[1];
        const qz = ro[2] + t * rd[2] - pa[2];
        const px = pb[0] - pa[0], py = pb[1] - pa[1], pz = pb[2] - pa[2];
        const s = clamp01((qx * px + qy * py + qz * pz) / (px * px + py * py + pz * pz));
        const d = Math.hypot(qx - s * px, qy - s * py, qz - s * pz);
        if (d < bestD) { bestD = d; bestT = t; }
      }
      return [bestT, bestD];
    };
    for (let k = 0; k < VC_DISCHARGE_BRANCHES; k++) {
      for (const j of [0, 8, 17]) {
        const pa = centerAt(BX, BY, k, j / VC_DISCHARGE_SEGMENTS);
        const pb = centerAt(BX, BY, k, (j + 1) / VC_DISCHARGE_SEGMENTS);
        const mid = [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2];
        const ro = [mid[0] + 210, mid[1] - 140, mid[2] + 60];
        const L = Math.hypot(-0.75, 0.5, 0.25);
        const rd = [-0.75 / L, 0.5 / L, 0.25 / L]; // 单位方向 → t 即米
        const [th, d] = raySegDist(ro, rd, pa, pb, 0, 1200);
        const [bt, bd] = brute(ro, rd, pa, pb, 0, 1200);
        expect(Math.abs(d - bd), `d k=${k} j=${j}`).toBeLessThan(0.05);
        expect(Math.abs(th - bt), `tHit k=${k} j=${j}`).toBeLessThan(0.2);
      }
    }
    // ⑤ 跨步权重不变量（镜像循环内 wStep 块）：步区间 [t, t+ds]（t = t0 + (k+jitter)·ds，连续划片）上恰一步含 tHit，
    // wStep = clamp((t+ds−tHit)/ds,0,1) + clamp((tHit−t)/ds,0,1) ≡ 1（不被 jitter 调制成；边界两步合计亦为 1）；
    // tHit 落在首片起点之前（< t0 + jitter·ds）→ 循环内 0 次、由循环后余量补 1 → 总权重恒 ≡ 1（且不重复）。
    for (const jitter of [0, 0.23, 0.5, 0.999]) {
      const t0 = 100, ds = 37.5, steps = 64;
      for (const tHit of [t0 + 1, t0 + jitter * ds + 1e-3, t0 + jitter * ds + 500.3, t0 + 1500.77, t0 + steps * ds - 1e-3]) {
        let sum = 0, hits = 0;
        for (let k = 0; k < steps; k++) {
          const t = t0 + (k + jitter) * ds;
          if (t <= tHit && tHit < t + ds) {
            sum += clamp01((t + ds - tHit) / ds) + clamp01((tHit - t) / ds);
            hits++;
          }
        }
        const residual = hits === 0 ? 1 : 0; // 循环后余量（hasHit && !hitDone）
        const total = sum + residual;
        if (tHit < t0 + jitter * ds) { expect(hits).toBe(0); } else { expect(hits).toBe(1); expect(sum).toBeCloseTo(1, 12); }
        expect(total).toBeCloseTo(1, 12);
      }
    }
    // ⑥ 衰减律自洽：chan = wgt·exp(−(d/CORE)²)、halo = wgt·exp(−(d/HALO)²)（d = 解析最近距离，米）；>3·HALO 远场 ≈ 0
    const law = (bestD: number, wgt: number): [number, number] => [wgt * Math.exp(-((bestD / VC_DISCHARGE_CORE_RADIUS_M) ** 2)), wgt * Math.exp(-((bestD / VC_DISCHARGE_HALO_RADIUS_M) ** 2))];
    expect(law(0, 1)).toEqual([1, 1]);
    let prevC = Infinity;
    for (let dd = 0; dd <= 3 * VC_DISCHARGE_HALO_RADIUS_M; dd += 105) {
      const [cc, hh] = law(dd, 0.75);
      expect(cc).toBeLessThanOrEqual(prevC + 1e-15); // 随 d 单调不增
      expect(hh).toBeGreaterThanOrEqual(0);
      prevC = cc;
    }
    expect(law(3 * VC_DISCHARGE_HALO_RADIUS_M + 1, 1)[0]).toBeLessThan(0.01); // core: e^−36² ≈ 0
    expect(law(3 * VC_DISCHARGE_HALO_RADIUS_M + 1, 1)[1]).toBeLessThan(0.01); // halo: e^−3² ≈ 1.2e−4
    // 远场光线：侧向偏离通道 3000 m → chan、halo 均 < 0.01
    const far = mirror([C0[0] - 3000, C0[1] + 3000, C0[2] + 3000], RD, TLO, THI, BX, BY, 1, 1);
    expect(far.hasHit).toBe(true);
    expect(far.chan).toBeLessThan(0.01);
    expect(far.halo).toBeLessThan(0.01);
    // ⑦ WGSL 结构守卫（E2-R2 解析版）：线段最近点函数 + 折线段循环 + 每像素解析量 + 跨步发光 + 余量；R1 per-step 高斯求和已删
    const ray = blankWgslComments(VC_RAY_WGSL);
    expect(ray).toContain('fn vcRaySegDist(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, tLo: f32, tHi: f32) -> vec2<f32> {');
    expect(ray).toContain('let invNSeg = 1.0 / VC_DISCHARGE_SEGMENTS;');
    expect(ray).toContain('for (var j: i32 = 0; j < i32(VC_DISCHARGE_SEGMENTS); j = j + 1) {');
    expect(ray).toContain('let hit = vcRaySegDist(vc.camPosL.xyz, rd, pPrev, p1, t0, endT);');
    expect(ray).toContain('chanA = bestW * exp(-(crA * crA));');
    expect(ray).toContain('haloA = bestW * exp(-(hrA * hrA));');
    expect(ray).toContain('tHit = bestT;');
    expect(ray).toContain('var tHit = 0.0;');
    expect(ray).toContain('var hasHit = false;');
    expect(ray).toContain('if (hasHit && t <= tHit && tHit < t + ds) {');
    expect(ray).toContain('let wStep = clamp((t + ds - tHit) / ds, 0.0, 1.0) + clamp((tHit - t) / ds, 0.0, 1.0);');
    expect(ray).toContain('let Tdis = exp(-tau * VC_DISCHARGE_PIERCE);');
    expect(ray).toContain('res.radiance = res.radiance + Tdis * dischargeE * wStep;');
    expect(ray).toContain('if (hasHit && !hitDone) {');
    expect(ray).toContain('res.radiance = res.radiance + exp(-tau * VC_DISCHARGE_PIERCE) * dischargeE;');
    expect(ray).toContain('let dischargeE = discharge0 / (1.0 + discharge0 / VC_DISCHARGE_CAP);');
    expect(ray).toContain('let zigS = smoothstep(0.0, 0.18, u1) * (1.0 - 0.85 * smoothstep(0.8, 1.0, u1));');
    expect(ray).toContain('let seedH = fract(sin(dot(vc.bolt.xyz.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);');
    // G1 锐化：6 分支（新增 k=4 / k=5 方位·摆幅·权重）+ 更密锯齿频率（f1 8.4–10.3 / f2 18.3–22.4）→ 与 spec 镜像 branchParams 同式
    expect(ray).toContain('} else if (k == 4) { az = 3.3; amp = 0.6; wgt = 0.50; } else if (k == 5) { az = 6.05; amp = 0.95; wgt = 0.45; }');
    expect(ray).toContain('let f1 = 8.4 + fract(seedH + f32(k) * 0.317) * 1.9;');
    expect(ray).toContain('let f2 = 18.3 + fract(seedH * 1.91 + f32(k) * 0.419) * 4.1;');
    // R1 per-step 高斯求和彻底删除（解析版取代，不两套叠加）；S 不再含 discharge
    expect(ray).not.toContain('chanSum');
    expect(ray).not.toContain('haloSum');
    expect(ray).not.toContain('let chan = chanSum;');
    expect(ray).not.toContain('let halo = haloSum;');
    expect(ray).toContain('let S = (vc.sunColor.rgb * (lit + rim) + ambient) * tone + vec3<f32>(0.8, 0.85, 1.0) * flash;');
    expect(ray).not.toContain('* flash + discharge;');
    // 顺序：vcRaySegDist 定义 < 折线求交块（invNSeg / 分支循环）< 跨步发光；跨步发光在 break 之后、sdf 早退（continue）之前 → 云隙也发光
    expect(ray.indexOf('fn vcRaySegDist(')).toBeLessThan(ray.indexOf('let invNSeg = 1.0 / VC_DISCHARGE_SEGMENTS;'));
    expect(ray.indexOf('let invNSeg = 1.0 / VC_DISCHARGE_SEGMENTS;')).toBeLessThan(ray.indexOf('for (var k: i32 = 0; k < i32(VC_DISCHARGE_BRANCHES); k = k + 1) {'));
    expect(ray.indexOf('if (hasHit && t <= tHit && tHit < t + ds) {')).toBeLessThan(ray.indexOf('if (sdf <= 0.0) { continue; }'));
    expect(ray.indexOf('let Tdis = exp(-tau * VC_DISCHARGE_PIERCE);')).toBeLessThan(ray.indexOf('if (hasHit && !hitDone) {'));
    // R3 守卫：余量分支在循环之后（tau 累加语句 < 余量 if）→ 深部 tHit（tau 截断 / renderMax / endT 停步）仍以 tauExit 的 Tdis 计入
    expect(ray.indexOf('tau = tau + sigma * ds * endFade;')).toBeLessThan(ray.indexOf('if (hasHit && !hitDone) {'));
    expect(ray).toContain('res.radiance = res.radiance + exp(-tau * VC_DISCHARGE_PIERCE) * dischargeE;');
    expect(ray).not.toContain('?');
  });
});
