/**
 * VolumetricFog – froxel（视锥体素）体积雾 pass（波 F-E1，独立可选；缺省不被任何页面挂载 → 零命令、零回归）。
 *
 * 大白话：把相机视锥切成 160×90×32 的「雾格子」，compute pass（froxel_inject）逐格子算
 * 「这一小段雾里被太阳照亮的散射光有多少」（太阳单散射 × CSSM 太阳阴影可见度 + Chapman 太阳透过率 + 可选 2 倍频世界噪声调密度），
 * 写进一张 160×90×32 3D 纹理（rgba16float；rgb = 单位长度内散射，a = 段透射率 exp(−σ·ds)），
 * 全屏合成 pass（fs_composite）沿视线在 [2 m, min(地形距离, 最大距离)] 间按对数均匀分 8–32 段积分，
 * 把体积光柱加到 HDR 场景目标上（loadOp 'load'）。缺省不声明 taaLayer → EffectManager 归入 'post' 层
 * （TAA resolve 之后、色调映射之前，线性 HDR 域）。
 *
 * 与 FogEffect 关系：缺省 extinction 'off' = 纯加色体积光柱层（color blend one/one，输出 alpha=0 不碰目标 alpha），
 * 与屏幕空间高度雾 FogEffect 可叠加；setExtinction('on') → 预乘 (acc, 1−T) 消光合成（与 FogEffect 同开 = 双重雾）。
 *
 * 资源：compute 组 0 BGL = uniform(160 B) + storage 3D（rgba16float write-only）；compute 组 1 BGL（波 H-C 太阳阴影）=
 * uniform（CSSM 接收端 UBO 512 B）+ texture_depth_2d_array（3 层级联深度，sampleType 'depth'）+ sampler（comparison）。
 * 无阴影源时组 1 绑兜底三件（512 B 全零 UBO + 1×1 depth32float 的 2d-array 视图 + compare:'less' 比较采样器 → params.x =
 * enabled = 0 → 着色器可见度恒 1.0 → 太阳项 × 1.0 逐位不变）。阴影源由 WeatherSystem._applyVolumetricFog 喂
 * （scene.shadow.receiverBinding() → setShadowSource；同一对象引用每帧零开销；变化只丢组 1 绑定组、下一帧 prepare 重建；
 * 不持有 / 不销毁调用方资源）。composite BGL =
 * uniform + texture_3d（filtering）+ sampler（filtering）+ texture_2d（unfilterable-float，G-Buffer worldPos，
 * 视线终点/天空判定，与 FogEffect.setScenePosView 同契约）+ sampler（non-filtering）。同一 3D view 先 storage 写、
 * 后采样读，跨 pass 由 WebGPU 自动同步（仓库先例 VolumetricClouds 云影 compute storage → LightingPass 采样）。
 * 视图身份变化 → 丢 1 帧后重建 composite 资源（仿 FogEffect._refreshBindGroup）。API 净化输入（不抛错）；
 * GPU 资源惰性创建（构造不碰 device）。WGSL/网格/切片/相函数/噪声常量在 src/shaders/VolumetricFogShader.ts。
 */
import type { IPass } from '../scene/passes/IPass';
import type { Context } from '../renderer/Context';
import {
  FROXEL_FOG_D,
  FROXEL_FOG_DEFAULT_MARCH_STEPS,
  FROXEL_FOG_FAR_M,
  FROXEL_FOG_HEIGHT_SCALE_DEFAULT_M,
  FROXEL_FOG_H,
  FROXEL_FOG_INJECT_SHADER,
  FROXEL_FOG_MAX_DIST_DEFAULT_M,
  FROXEL_FOG_MAX_MARCH_STEPS,
  FROXEL_FOG_MIN_MARCH_STEPS,
  FROXEL_FOG_NEAR_M,
  FROXEL_FOG_NOISE_MAX_AMP,
  FROXEL_FOG_PARAMS_OFFSETS,
  FROXEL_FOG_PHASE_G1,
  FROXEL_FOG_PHASE_G2,
  FROXEL_FOG_PHASE_MIX,
  FROXEL_FOG_PHASE_NORM,
  FROXEL_FOG_SHADOW_UNIFORM_BYTES,
  FROXEL_FOG_SLICE_DS_K,
  FROXEL_FOG_SUN_GAIN_DEFAULT,
  FROXEL_FOG_TEX_FORMAT,
  FROXEL_FOG_UNIFORM_BYTES,
  FROXEL_FOG_UNIFORM_FLOATS,
  FROXEL_FOG_W,
  FROXEL_FOG_WORKGROUP,
  froxelCompositeShader,
} from '../shaders/VolumetricFogShader';
import { fogDualPhase, fogFlowOffsetM } from './WeatherMath';

/** 相机子集（与 FogEffect.FogCameraLike 同形状；缺字段的测试桩按 0 退化）。 */
export interface VolumetricFogCamera {
  position: { x: number; y: number; z: number };
  direction?: { x: number; y: number; z: number };
  up?: { x: number; y: number; z: number };
  frustum?: { fov?: number; aspectRatio?: number };
}

/** 雾参数（setFog 部分更新入参；未给字段保留当前值）。 */
export interface VolumetricFogFogParams {
  sigmaPerM: number;
  heightScaleM?: number;
  baseAltM?: number;
  noiseAmp?: number;
  ambientColor?: readonly [number, number, number];
}

/** 太阳参数（只读副本）：dir = 指向太阳的单位向量（世界 ECEF；null = 太阳项关闭）。 */
export interface VolumetricFogSun {
  dir: readonly [number, number, number] | null;
  color: readonly [number, number, number];
  gain: number;
}

/** 双叶 HG 相函数参数（g 钳 ±0.999，mix 钳 [0,1]）。 */
export interface VolumetricFogPhase { g1: number; g2: number; mix: number }

/** 风：吹向方位角（真北 0° 顺时针）；风速（米/秒，负/非有限 → 0）。 */
export interface VolumetricFogWind { windDirDeg: number; windSpeedMs: number }

/**
 * 太阳阴影源（波 H-C；compute 组 1 的三件资源）。与 shadow 层 `ShadowReceiverBinding` 结构兼容 —— 本模块
 * 不 import shadow 层类型，保持松耦合（喂入方：`WeatherSystem._applyVolumetricFog` ← `scene.shadow.receiverBinding()`）。
 * ubo = CSSM 接收端 UBO（512 B，布局 = ShadowShader 的接收端 `ShadowUniforms`；`params.x` = enabled，0 → 可见度恒 1.0）；
 * textureView = 3 层 depth32float 的 2d-array 视图；comparisonSampler = 比较采样器（compare:'less'、nearest）。
 * 本类只借用引用、不销毁；无源时绑兜底资源（全零 UBO + 1×1 depth + 比较采样器）。
 */
export interface VolumetricFogShadowSource {
  ubo: GPUBuffer;
  textureView: GPUTextureView;
  comparisonSampler: GPUSampler;
}

/** 阴影源净化：三件（ubo / textureView / comparisonSampler）缺一或非对象 → null（不抛错；不探测 GPU 对象内部状态）。 */
function sanitizeShadowSource(source: unknown): VolumetricFogShadowSource | null {
  if (!source || typeof source !== 'object') return null;
  const s = source as Partial<VolumetricFogShadowSource>;
  const isObj = (v: unknown): boolean => !!v && typeof v === 'object';
  if (!isObj(s.ubo) || !isObj(s.textureView) || !isObj(s.comparisonSampler)) return null;
  return s as VolumetricFogShadowSource;
}

/** 数值钳制：非有限 → fallback。 */
function clampNum(v: unknown, fallback: number, lo: number, hi: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < lo ? lo : v > hi ? hi : v;
}

/** 线性颜色通道：非有限/负 → 0，上限 64（防极端 HDR 溢出）。 */
function colorChan(v: unknown, cap = 64): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > cap ? cap : v;
}

/** 向量分量：非有限 → 0。 */
function comp(v: unknown): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : 0;
}

/** froxel 归一化切片坐标 s ∈ [0,1] → 距离（米）：t(s) = near·(far/near)^s。 */
export function froxDistM(s01: number, nearM: number = FROXEL_FOG_NEAR_M, farM: number = FROXEL_FOG_FAR_M): number {
  const s = clampNum(s01, 0, 0, 1);
  const n = clampNum(nearM, FROXEL_FOG_NEAR_M, 1e-3, FROXEL_FOG_FAR_M);
  const f = clampNum(farM, FROXEL_FOG_FAR_M, n, Number.POSITIVE_INFINITY);
  return n * Math.pow(f / n, s);
}

/** froxel 中心距离 tC（米）→ 切片长度 ds（米）：ds = tC·K（K = FROXEL_FOG_SLICE_DS_K）。 */
export function froxDsM(tCenterM: number): number {
  const t = typeof tCenterM === 'number' && Number.isFinite(tCenterM) ? Math.max(0, tCenterM) : 0;
  return t * FROXEL_FOG_SLICE_DS_K;
}

/** 4π 归一双叶 HG 相函数（各向同性 = 1，前向峰 ≈ 7.604；与 WGSL froxelDualPhase 同式同常数）。 */
export function volumetricFogPhase(cosTheta: number): number {
  return FROXEL_FOG_PHASE_NORM * fogDualPhase(cosTheta, FROXEL_FOG_PHASE_G1, FROXEL_FOG_PHASE_G2, FROXEL_FOG_PHASE_MIX);
}

/**
 * VolumetricFog 类主体：独立可选 IPass（label 'VolumetricFog'；缺省不声明 taaLayer → EffectManager 归 'post' 层）。
 * GPU 资源惰性创建（构造只存配置，不碰 device）；API 一律净化输入（不抛错）；destroy 幂等。
 */
export class VolumetricFog implements IPass {
  readonly label = 'VolumetricFog';
  show = true;

  private _context: Context;
  private _extinction: 'off' | 'on' = 'off';
  private _sigma = 0;
  private _heightScaleM = FROXEL_FOG_HEIGHT_SCALE_DEFAULT_M;
  private _baseAltM = 0;
  private _noiseAmp = 0;
  private _ambient: [number, number, number] = [0, 0, 0];
  private _sunDir: [number, number, number] | null = null;
  private _sunColor: [number, number, number] = [0, 0, 0];
  private _sunGain = 0;
  private _phase: VolumetricFogPhase = { g1: FROXEL_FOG_PHASE_G1, g2: FROXEL_FOG_PHASE_G2, mix: FROXEL_FOG_PHASE_MIX };
  private _windDirDeg = 0;
  private _windSpeedMs = 0;
  private _marchSteps = FROXEL_FOG_DEFAULT_MARCH_STEPS;
  private _dither = true;
  private _maxDistM = FROXEL_FOG_MAX_DIST_DEFAULT_M;
  private _scenePosGetter: (() => GPUTextureView | null) | null = null;
  private _cameraPos: { x: number; y: number; z: number } | null = null;
  private readonly _camRight = [0, 0, 0];
  private readonly _camUp = [0, 0, 0];
  private readonly _camFwd = [0, 0, 0];
  private _tanHalfFovX = 0;
  private _tanHalfFovY = 0;
  private _targetFormat: GPUTextureFormat | null = null;
  private _failed = false;
  private _destroyed = false;
  private _uniform = new Float32Array(FROXEL_FOG_UNIFORM_FLOATS);
  private _uniformBuffer: GPUBuffer | null = null;
  private _volumeTex: GPUTexture | null = null;
  private _volumeView: GPUTextureView | null = null;
  private _samplerVol: GPUSampler | null = null;
  private _samplerPos: GPUSampler | null = null;
  private _fallbackTex: GPUTexture | null = null;
  private _injectPipeline: GPUComputePipeline | null = null;
  private _injectBG: GPUBindGroup | null = null;
  /** 波 H-C：当前太阳阴影源（借用引用，不归本类销毁）；null = 无阴影 → 组 1 绑兜底。 */
  private _shadowSource: VolumetricFogShadowSource | null = null;
  /** 组 1 布局 + 阴影绑定组（源变化时置 null，下一帧 prepare 惰性重建）。 */
  private _injectShadowBGL: GPUBindGroupLayout | null = null;
  private _injectShadowBG: GPUBindGroup | null = null;
  /** 无阴影源时的兜底三件：全零 UBO（enabled = 0）+ 1×1 depth 纹理（2d-array 视图）+ 比较采样器。 */
  private _fallbackShadowUBO: GPUBuffer | null = null;
  private _fallbackShadowTex: GPUTexture | null = null;
  private _fallbackShadowView: GPUTextureView | null = null;
  private _fallbackShadowSampler: GPUSampler | null = null;
  private _renderPipeline: GPURenderPipeline | null = null;
  private _renderBG: GPUBindGroup | null = null;
  private _boundScenePos: GPUTextureView | null = null;

  /** 只存 context（不碰 device、不建任何 GPU 资源；全部惰性在 prepare / execute 首帧创建）。 */
  constructor(context: Context) {
    this._context = context;
  }

  /** 网格尺寸（固定常量网格；改动需改常量并重建，本类不提供运行时改网格）。 */
  get grid(): { width: 160; height: 90; depth: 32 } {
    return { width: FROXEL_FOG_W, height: FROXEL_FOG_H, depth: FROXEL_FOG_D };
  }

  /** 合成端消光模式（'off' = 纯加色，'on' = 预乘 (acc, 1−T)）。 */
  get extinction(): 'off' | 'on' {
    return this._extinction;
  }

  /** 合成端步数（钳制后值，8–32）。 */
  get marchSteps(): number {
    return this._marchSteps;
  }

  /** 合成端抖动开关（true = IG 抖动 + 黄金比时间相位；false = 0.5 固定 → 确定性）。 */
  get dither(): boolean {
    return this._dither;
  }

  /** 雾消光 σ（1/米；0 = 关，execute 零编码早退）。 */
  get sigmaPerM(): number {
    return this._sigma;
  }

  /** 雾参数只读副本。 */
  get fogParams(): VolumetricFogFogParams {
    const t: [number, number, number] = [this._ambient[0], this._ambient[1], this._ambient[2]];
    return { sigmaPerM: this._sigma, heightScaleM: this._heightScaleM, baseAltM: this._baseAltM, noiseAmp: this._noiseAmp, ambientColor: t };
  }

  /** 太阳参数只读副本（gain 槽在 sunDir null 时强制 0，读数是存储值）。 */
  get sun(): VolumetricFogSun {
    let dir: readonly [number, number, number] | null = null;
    if (this._sunDir !== null) {
      const t: [number, number, number] = [this._sunDir[0], this._sunDir[1], this._sunDir[2]];
      dir = t;
    }
    const c: [number, number, number] = [this._sunColor[0], this._sunColor[1], this._sunColor[2]];
    return { dir, color: c, gain: this._sunGain };
  }

  /** 相函数只读副本（缺省 0.6 / −0.3 / 0.25，与 W5 雾散射同值）。 */
  get phase(): VolumetricFogPhase {
    return { g1: this._phase.g1, g2: this._phase.g2, mix: this._phase.mix };
  }

  /** 风读数（存储值；位移 = 风速·时间，由 execute 用 execute 的 time 参数现算）。 */
  get wind(): VolumetricFogWind {
    return { windDirDeg: this._windDirDeg, windSpeedMs: this._windSpeedMs };
  }

  /** 波 H-C：当前太阳阴影源（只读引用；null = 无阴影 → 组 1 绑兜底全零 UBO，可见度恒 1.0）。 */
  get shadowSource(): VolumetricFogShadowSource | null {
    return this._shadowSource;
  }

  /** 最大行进距离（米；无场景位置纹理/天空像素时的积分终点）。 */
  get maxDistM(): number {
    return this._maxDistM;
  }

  /** 雾参数部分更新（未给字段保留）；sigma <= 0 或非有限 -> 0 关闭；noiseAmp 钳 [0, 0.25]。 */
  setFog(params: VolumetricFogFogParams): void {
    const p = params || ({} as VolumetricFogFogParams);
    this._sigma = clampNum(p.sigmaPerM, 0, 0, 64);
    if (p.heightScaleM !== undefined) this._heightScaleM = clampNum(p.heightScaleM, FROXEL_FOG_HEIGHT_SCALE_DEFAULT_M, 1, 100000);
    if (p.baseAltM !== undefined) this._baseAltM = clampNum(p.baseAltM, 0, -100000, 1000000);
    if (p.noiseAmp !== undefined) this._noiseAmp = clampNum(p.noiseAmp, 0, 0, FROXEL_FOG_NOISE_MAX_AMP);
    if (p.ambientColor !== undefined) {
      this._ambient = [colorChan(p.ambientColor[0]), colorChan(p.ambientColor[1]), colorChan(p.ambientColor[2])];
    }
  }

  /** 太阳：dir 指向太阳的单位向量（世界 ECEF）；null / 非有限 / 零向量 -> 关闭（uniform 增益槽强制 0）。 */
  setSun(dir: readonly [number, number, number] | null, color: readonly [number, number, number], gain: number = FROXEL_FOG_SUN_GAIN_DEFAULT): void {
    const ok = !!dir
      && typeof dir[0] === 'number' && Number.isFinite(dir[0])
      && typeof dir[1] === 'number' && Number.isFinite(dir[1])
      && typeof dir[2] === 'number' && Number.isFinite(dir[2]);
    if (!ok || !dir) {
      this._sunDir = null;
      return;
    }
    const dx = dir[0], dy = dir[1], dz = dir[2];
    const dm = Math.hypot(dx, dy, dz);
    if (!(dm > 1e-12)) {
      this._sunDir = null;
      return;
    }
    this._sunDir = [dx / dm, dy / dm, dz / dm];
    this._sunColor = [colorChan(color ? color[0] : 0), colorChan(color ? color[1] : 0), colorChan(color ? color[2] : 0)];
    this._sunGain = clampNum(gain, 0, 0, 64);
  }

  /** 双叶 HG 相函数参数（g 钳 +-0.999，mix 钳 [0,1]）。 */
  setPhase(p: VolumetricFogPhase): void {
    const q = p || ({} as VolumetricFogPhase);
    this._phase = {
      g1: clampNum(q.g1, FROXEL_FOG_PHASE_G1, -0.999, 0.999),
      g2: clampNum(q.g2, FROXEL_FOG_PHASE_G2, -0.999, 0.999),
      mix: clampNum(q.mix, FROXEL_FOG_PHASE_MIX, 0, 1),
    };
  }

  /** 风（吹向方位角真北顺时针，归一到 [0,360)；风速负/非有限 -> 0）。位移由 execute 的 time 现算。 */
  setWind(windDirDeg: number, windSpeedMs: number): void {
    const d0 = typeof windDirDeg === 'number' && Number.isFinite(windDirDeg) ? windDirDeg : 0;
    this._windDirDeg = ((d0 % 360) + 360) % 360;
    this._windSpeedMs = typeof windSpeedMs === 'number' && Number.isFinite(windSpeedMs) && windSpeedMs > 0 ? windSpeedMs : 0;
  }

  /**
   * 波 H-C：注入 / 清除 CSSM 太阳阴影源（`scene.shadow.receiverBinding()`；null / undefined / 残缺对象 → 无阴影）。
   * 净化输入不抛错；与当前源同一对象引用 → 直接返回（每帧调用零开销）；变化时只丢组 1 绑定组（下一帧 prepare 重建：
   * 有源绑源的三件，无源绑兜底三件）。不销毁调用方资源；destroy 后调用被忽略（保持 null）。
   */
  setShadowSource(source: VolumetricFogShadowSource | null | undefined): void {
    if (this._destroyed) return;
    const src = sanitizeShadowSource(source);
    if (src === this._shadowSource) return;
    this._shadowSource = src;
    this._injectShadowBG = null;
  }

  /** 合成端步数（钳 [8, 32]）。 */
  setMarchSteps(n: number): void {
    this._marchSteps = Math.round(clampNum(n, FROXEL_FOG_DEFAULT_MARCH_STEPS, FROXEL_FOG_MIN_MARCH_STEPS, FROXEL_FOG_MAX_MARCH_STEPS));
  }

  /** 合成端抖动（true = IG 抖动 + 时间相位；false = 0.5 固定）。 */
  setDither(on: boolean): void {
    this._dither = !!on;
  }

  /** 合成端消光模式：'off'（缺省）= 纯加色；'on' = 预乘 (acc, 1−T) 同时消光。变化时只重建 composite 资源。 */
  setExtinction(mode: 'off' | 'on'): void {
    const m: 'off' | 'on' = mode === 'on' ? 'on' : 'off';
    if (m === this._extinction) return;
    this._extinction = m;
    this._renderPipeline = null;
    this._renderBG = null;
  }

  /** 场景位置纹理源（G-Buffer worldPos rgba32float 归一化 ECEF，w=0 天空；与 FogEffect.setScenePosView 同契约）。 */
  setScenePosView(getter: (() => GPUTextureView | null) | null): void {
    this._scenePosGetter = getter;
  }

  /** 最大行进距离（米；钳 [4, 1000000]；缺省 FROXEL_FOG_MAX_DIST_DEFAULT_M = 16000）。 */
  setMaxDistM(m: number): void {
    this._maxDistM = clampNum(m, FROXEL_FOG_MAX_DIST_DEFAULT_M, FROXEL_FOG_NEAR_M * 2, 1000000);
  }

  /** 目标格式协议（TargetFormatAware）：同格式幂等；变化只重建 composite 资源（inject 资源复用）。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._failed || this._destroyed) return;
    if (format === (this._targetFormat ?? this._context.preferredFormat)) return;
    this._targetFormat = format;
    this._renderPipeline = null;
    this._renderBG = null;
  }

  /** 注入相机（IPass 每帧；位置/方向/上向/frustum -> UBO 相机基与 tanHalfFov；缺字段按 0 退化）。 */
  updateCamera(camera: VolumetricFogCamera): void {
    this._cameraPos = camera.position;
    const d = camera.direction, u = camera.up;
    let fx = 0, fy = 0, fz = 0, rx = 0, ry = 0, rz = 0, ux = 0, uy = 0, uz = 0;
    if (d && Number.isFinite(d.x) && Number.isFinite(d.y) && Number.isFinite(d.z)) {
      const fm = Math.hypot(d.x, d.y, d.z);
      if (fm > 1e-12) {
        fx = d.x / fm; fy = d.y / fm; fz = d.z / fm;
        if (u && Number.isFinite(u.x) && Number.isFinite(u.y) && Number.isFinite(u.z)) {
          rx = fy * u.z - fz * u.y;
          ry = fz * u.x - fx * u.z;
          rz = fx * u.y - fy * u.x;
          const rm = Math.hypot(rx, ry, rz);
          if (rm > 1e-12) {
            rx /= rm; ry /= rm; rz /= rm;
            ux = ry * fz - rz * fy;
            uy = rz * fx - rx * fz;
            uz = rx * fy - ry * fx;
          } else {
            rx = 0; ry = 0; rz = 0;
          }
        }
      }
    }
    this._camRight[0] = rx; this._camRight[1] = ry; this._camRight[2] = rz;
    this._camUp[0] = ux; this._camUp[1] = uy; this._camUp[2] = uz;
    this._camFwd[0] = fx; this._camFwd[1] = fy; this._camFwd[2] = fz;
    const fr = camera.frustum;
    const fov = fr && typeof fr.fov === 'number' && Number.isFinite(fr.fov) && fr.fov > 0 ? fr.fov : 0;
    const aspect = fr && typeof fr.aspectRatio === 'number' && Number.isFinite(fr.aspectRatio) && fr.aspectRatio > 0 ? fr.aspectRatio : 1;
    const tanHalf = fov > 0 ? Math.tan(fov * 0.5) : 0;
    this._tanHalfFovY = aspect >= 1 ? tanHalf / aspect : tanHalf;
    this._tanHalfFovX = this._tanHalfFovY * aspect;
  }

  /** 惰性建 compute 侧资源（组 0：雾 UBO / 3D 纹理；组 1：阴影布局 + 兜底三件）；幂等；失败置 _failed（log 后禁用）。 */
  private _ensureInject(): void {
    if (this._injectPipeline && this._injectBG && this._uniformBuffer && this._volumeTex && this._volumeView && this._samplerVol && this._samplerPos && this._fallbackTex
        && this._injectShadowBGL && this._fallbackShadowUBO && this._fallbackShadowTex && this._fallbackShadowView && this._fallbackShadowSampler) return;
    const device = this._context.device;
    this._uniformBuffer = device.createBuffer({
      label: 'VolumetricFog.UBO',
      size: FROXEL_FOG_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._volumeTex = device.createTexture({
      label: 'VolumetricFog.Volume',
      size: { width: FROXEL_FOG_W, height: FROXEL_FOG_H, depthOrArrayLayers: FROXEL_FOG_D },
      dimension: '3d',
      format: FROXEL_FOG_TEX_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this._volumeView = this._volumeTex.createView({ label: 'VolumetricFog.VolumeView', dimension: '3d' });
    this._samplerVol = this._context.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    this._samplerPos = this._context.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
    this._fallbackTex = device.createTexture({
      label: 'VolumetricFog.Fallback',
      size: { width: 1, height: 1 },
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    // 波 H-C 阴影兜底三件（无阴影源时组 1 绑它们）：全零 UBO → params.x = enabled = 0 → 可见度恒 1.0；
    // 1×1 depth32float（2d-array 视图）+ 比较采样器只为满足绑定类型（着色器在 enabled < 0.5 时不采样）。
    this._fallbackShadowUBO = device.createBuffer({
      label: 'VolumetricFog.ShadowFallbackUBO',
      size: FROXEL_FOG_SHADOW_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._context.writeBuffer(this._fallbackShadowUBO, 0, new Float32Array(FROXEL_FOG_SHADOW_UNIFORM_BYTES / 4));
    this._fallbackShadowTex = device.createTexture({
      label: 'VolumetricFog.ShadowFallback',
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      format: 'depth32float',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this._fallbackShadowView = this._fallbackShadowTex.createView({ label: 'VolumetricFog.ShadowFallbackView', dimension: '2d-array' });
    this._fallbackShadowSampler = this._context.createSampler({ compare: 'less' });
    const module = this._context.createShaderModule(FROXEL_FOG_INJECT_SHADER, 'VolumetricFog.Inject');
    const bgl = device.createBindGroupLayout({
      label: 'VolumetricFog.Inject.BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: FROXEL_FOG_TEX_FORMAT, viewDimension: '3d' } },
      ],
    });
    // 波 H-C：组 1 = CSSM 太阳阴影（接收端 UBO + 3 层 depth 2d-array + 比较采样器），与 FROXEL_FOG_SHADOW_WGSL 的
    // @group(1) @binding(0..2) 逐项对应。组 1 的 binding 0/1 与组 0 的类型不同（uniform / depth 纹理 vs storage 3d），
    // 不能复用组 0 的 BGL → 单独一个 shadowBgl，管线布局含 2 组 [组 0, 组 1]。
    const shadowBgl = device.createBindGroupLayout({
      label: 'VolumetricFog.Inject.ShadowBGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'comparison' } },
      ],
    });
    this._injectShadowBGL = shadowBgl;
    this._injectPipeline = device.createComputePipeline({
      label: 'VolumetricFog.Inject.Pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl, shadowBgl] }),
      compute: { module, entryPoint: 'froxel_inject' },
    });
    this._injectBG = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: this._volumeView },
      ],
    });
  }

  /**
   * 波 H-C：惰性建 / 重建 inject 组 1（太阳阴影）绑定组（幂等；在 prepare 的 try/catch 内调用 → 失败照旧置 _failed）。
   * 有源 → 绑源的三件（ubo / textureView / comparisonSampler，借用不销毁）；无源 → 绑兜底三项（全零 UBO + 1×1 depth + 比较采样器）。
   * 源变化时 setShadowSource 已把 _injectShadowBG 置 null → 下一帧 prepare 走到这里重建。兜底 / 布局 / 源不齐 → 保持 null（execute 跳过）。
   */
  private _ensureShadowBindGroup(): void {
    if (this._injectShadowBG) return;
    const bgl = this._injectShadowBGL;
    const src = this._shadowSource;
    const ubo = src ? src.ubo : this._fallbackShadowUBO;
    const view = src ? src.textureView : this._fallbackShadowView;
    const smp = src ? src.comparisonSampler : this._fallbackShadowSampler;
    if (!bgl || !ubo || !view || !smp) return;
    this._injectShadowBG = this._context.device.createBindGroup({
      label: src ? 'VolumetricFog.Inject.ShadowBG' : 'VolumetricFog.Inject.ShadowFallbackBG',
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: ubo } },
        { binding: 1, resource: view },
        { binding: 2, resource: smp },
      ],
    });
  }

  /** 惰性建 composite 资源（模块/BGL/管线/绑定组）；幂等。视图身份 / 格式 / 消光模式变化只重建这里。 */
  private _ensureComposite(): void {
    if (this._renderPipeline && this._renderBG) return;
    const volView = this._volumeView;
    const ubo = this._uniformBuffer;
    const smpVol = this._samplerVol;
    const smpPos = this._samplerPos;
    const fb = this._fallbackTex;
    if (!volView || !ubo || !smpVol || !smpPos || !fb) return;
    const device = this._context.device;
    const module = this._context.createShaderModule(froxelCompositeShader(this._extinction === 'on'), 'VolumetricFog.Composite');
    const bgl = device.createBindGroupLayout({
      label: 'VolumetricFog.Composite.BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
      ],
    });
    const one: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one', operation: 'add' };
    const premul: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
    const oneAlpha: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
    // 'off' = 纯加色（color one/one；alpha one/one-minus-src-alpha，输出 alpha=0 → 不改目标 alpha）；'on' = 预乘 (acc, 1−T)。
    const blend: GPUBlendState = this._extinction === 'on' ? { color: premul, alpha: oneAlpha } : { color: one, alpha: oneAlpha };
    this._renderPipeline = device.createRenderPipeline({
      label: 'VolumetricFog.Composite.Pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_composite', targets: [{ format: this._targetFormat ?? this._context.preferredFormat, blend }] },
      primitive: { topology: 'triangle-list' },
    });
    const rawPos = this.scenePosView();
    const posView = rawPos ?? fb.createView();
    this._renderBG = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: ubo } },
        { binding: 1, resource: volView },
        { binding: 2, resource: smpVol },
        { binding: 3, resource: posView },
        { binding: 4, resource: smpPos },
      ],
    });
    this._boundScenePos = rawPos;
  }

  /** IPass：幂等初始化（首帧 / 重建后惰性建 GPU 资源；失败置 _failed 并禁用，log 后不抛错）。 */
  prepare(): void {
    if (this._failed || this._destroyed) return;
    try {
      this._ensureInject();
      this._ensureShadowBindGroup();
      this._ensureComposite();
    } catch (e) {
      this._failed = true;
      console.error(`[${this.label}] 初始化失败，效果已禁用:`, e);
    }
  }

  protected scenePosView(): GPUTextureView | null {
    return this._scenePosGetter?.() ?? null;
  }

  /** scenePos 视图身份变化：只丢 composite 资源（下一帧 prepare 重建 → 丢 1 帧语义，仿 FogEffect._refreshBindGroup）。 */
  private _refreshBindGroup(): void {
    const view = this.scenePosView();
    if (view === this._boundScenePos) return;
    this._boundScenePos = view;
    this._renderPipeline = null;
    this._renderBG = null;
  }

  /**
   * 执行：门控早退 -> 写 UBO -> compute 注入（组 0 = 雾；组 1 = 太阳阴影，无源时兜底全零 UBO → 可见度恒 1.0）
   * -> 全屏合成（loadOp 'load'，不 clear HDR 场景目标）。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed || !this.show) return;
    if (!(this._sigma > 0)) return;
    const sunActive = this._sunDir !== null && this._sunGain > 0;
    const ambientAny = this._ambient[0] > 0 || this._ambient[1] > 0 || this._ambient[2] > 0;
    if (this._extinction === 'off' && !sunActive && !ambientAny) return;
    this.prepare();
    this._refreshBindGroup();
    const injectPipeline = this._injectPipeline;
    const injectBG = this._injectBG;
    const shadowBG = this._injectShadowBG;
    const renderPipeline = this._renderPipeline;
    const renderBG = this._renderBG;
    const ubo = this._uniformBuffer;
    if (!injectPipeline || !injectBG || !shadowBG || !renderPipeline || !renderBG || !ubo) return;

    const U = FROXEL_FOG_PARAMS_OFFSETS;
    const d = this._uniform;
    const cp = this._cameraPos;
    d[U.camPos] = cp ? comp(cp.x) : 0;
    d[U.camPos + 1] = cp ? comp(cp.y) : 0;
    d[U.camPos + 2] = cp ? comp(cp.z) : 0;
    d[U.camPos + 3] = 0;
    d[U.camRight] = this._camRight[0]; d[U.camRight + 1] = this._camRight[1]; d[U.camRight + 2] = this._camRight[2];
    d[U.camRight + 3] = this._tanHalfFovX;
    d[U.camUp] = this._camUp[0]; d[U.camUp + 1] = this._camUp[1]; d[U.camUp + 2] = this._camUp[2];
    d[U.camUp + 3] = this._tanHalfFovY;
    d[U.camFwd] = this._camFwd[0]; d[U.camFwd + 1] = this._camFwd[1]; d[U.camFwd + 2] = this._camFwd[2];
    d[U.camFwd + 3] = this._sigma;
    const sd = this._sunDir;
    d[U.sunDir] = sd ? sd[0] : 0; d[U.sunDir + 1] = sd ? sd[1] : 0; d[U.sunDir + 2] = sd ? sd[2] : 0;
    d[U.sunDir + 3] = this._phase.g1;
    d[U.sunColor] = this._sunColor[0]; d[U.sunColor + 1] = this._sunColor[1]; d[U.sunColor + 2] = this._sunColor[2];
    d[U.sunColor + 3] = this._phase.g2;
    d[U.fog] = this._baseAltM; d[U.fog + 1] = this._heightScaleM; d[U.fog + 2] = this._noiseAmp; d[U.fog + 3] = this._phase.mix;
    const tSec = typeof time === 'number' && Number.isFinite(time) && time > 0 ? time : 0;
    const off = fogFlowOffsetM(this._windDirDeg, this._windSpeedMs, tSec);
    d[U.flow] = off.eastM; d[U.flow + 1] = off.northM; d[U.flow + 2] = tSec; d[U.flow + 3] = 0;
    d[U.ambient] = this._ambient[0]; d[U.ambient + 1] = this._ambient[1]; d[U.ambient + 2] = this._ambient[2];
    d[U.ambient + 3] = sunActive ? this._sunGain : 0;
    d[U.range] = this._marchSteps; d[U.range + 1] = this._dither ? 1 : 0; d[U.range + 2] = this._maxDistM; d[U.range + 3] = 0;
    this._context.writeBuffer(ubo, 0, d);

    const wgX = Math.ceil(FROXEL_FOG_W / FROXEL_FOG_WORKGROUP);
    const wgY = Math.ceil(FROXEL_FOG_H / FROXEL_FOG_WORKGROUP);
    const wgZ = Math.ceil(FROXEL_FOG_D / FROXEL_FOG_WORKGROUP);
    const cpass = encoder.beginComputePass({ label: 'VolumetricFog.Inject' });
    cpass.setPipeline(injectPipeline);
    cpass.setBindGroup(0, injectBG);
    cpass.setBindGroup(1, shadowBG);
    cpass.dispatchWorkgroups(wgX, wgY, wgZ);
    cpass.end();

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(renderPipeline);
    pass.setBindGroup(0, renderBG);
    pass.draw(3);
    pass.end();
  }

  /** 释放 GPU 资源（幂等；destroy 后 execute 空操作，读数为纯 CPU 字段仍可读；阴影源引用置 null，不销毁调用方资源）。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._uniformBuffer?.destroy();
    this._volumeTex?.destroy();
    this._fallbackTex?.destroy();
    this._fallbackShadowUBO?.destroy();
    this._fallbackShadowTex?.destroy();
    this._uniformBuffer = null;
    this._volumeTex = null;
    this._volumeView = null;
    this._fallbackTex = null;
    this._fallbackShadowUBO = null;
    this._fallbackShadowTex = null;
    this._fallbackShadowView = null;
    this._fallbackShadowSampler = null;
    this._injectShadowBGL = null;
    this._injectShadowBG = null;
    this._shadowSource = null;
    this._samplerVol = null;
    this._samplerPos = null;
    this._injectPipeline = null;
    this._injectBG = null;
    this._renderPipeline = null;
    this._renderBG = null;
    this._boundScenePos = null;
  }
}
