import type { IPass } from '../scene/passes/IPass';
import type { Context } from '../renderer/Context';
import {
  FOG_NOISE_MAX_AMP,
  FOG_SCATTER_G1,
  FOG_SCATTER_G2,
  FOG_SCATTER_MIX,
  WEATHER_FX_FLOW_OFFSET,
  WEATHER_FX_FOG_FIELD_OFFSET,
  WEATHER_FX_FOG_FIELDS,
  WEATHER_FX_PHASE_OFFSET,
  WEATHER_FX_SCATTER_OFFSET,
  WEATHER_FX_SHADER,
  WEATHER_FX_SUNCOL_OFFSET,
  WEATHER_FX_UNIFORM_FLOATS,
} from '../shaders/WeatherFxShader';
import {
  FOG_VISIBILITY_ART_FACTOR,
  WEATHER_FOG_SKY_E0_RAD,
  fogExtinctionFromVisibility,
  fogFlowOffsetM,
  lightningEnvelope,
  sanitizeFogParams,
  sanitizeLightningParams,
  type FogParams,
  type LightningParams,
  type WeightedFogField,
} from './WeatherMath';

const UNIFORM_BYTES = WEATHER_FX_UNIFORM_FLOATS * 4;

/** [0,1] 钳制；非有限按 `fallback`。 */
function clamp01(v: number, fallback = 0): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** 相机 + 雾附加字段的 uniform 偏移（float 下标；与 WeatherFxShader.ts 的 Uniforms 逐项对应）。 */
const U_CAM_RIGHT = 16;
const U_CAM_UP = 20;
const U_CAM_FWD = 24;
const U_CAM_FOV = 28;

/** 更新相机时用到的结构化子集（真实 Camera 满足；测试桩只有 position 时其余按 0 退化）。 */
export interface FogCameraLike {
  position: { x: number; y: number; z: number };
  direction?: { x: number; y: number; z: number };
  up?: { x: number; y: number; z: number };
  frustum?: { fov?: number; aspectRatio?: number };
}

/**
 * W5-D1 雾的太阳内散射参数（`FogEffect.setScatter`）：
 * - `sunDir`：世界系（归一化 ECEF，与 fs_fog 天空分支的 dv / cameraPos 同系）**指向太阳**的单位向量（非单位会被归一化；
 *   零向量 / 非有限 → 关闭）；
 * - `sunColor`：线性辐射 RGB（不做 tone map；非有限通道 / 负值 → 0，上限 64）；
 * - `gain`：散射增益 k ≥ 0（线性辐射：朝太阳方向的附加雾色峰值 ≈ sunColor·k·7.604；≤ 0 / 非有限 → 关闭；上限 64）。
 */
export interface FogScatter {
  sunDir: readonly [number, number, number];
  sunColor: readonly [number, number, number];
  gain: number;
}

/**
 * W5-D1 雾的流动噪声参数（`FogEffect.setFlow`）：
 * - `amplitude`：噪声幅度，有效域 [0, FOG_NOISE_MAX_AMP = 0.25]（越界钳制；≤ 0 / 非有限 → 关闭）；
 * - `windDirDeg`：风吹向的方位角（真北 = 0°、顺时针：东 90°；归一到 [0, 360)）；
 * - `windSpeedMs`：风速（米/秒；负值 / 非有限 → 0 = 噪声只调制、不平流）。
 */
export interface FogFlow {
  amplitude: number;
  windDirDeg: number;
  windSpeedMs: number;
}

/** autoStep 模式下每帧推进的上限（秒）：切后台回来 / 卡顿一大跳时不让包络与泊松序列补算。 */
export const LIGHTNING_AUTO_STEP_MAX_DT = 0.1;

/** 线性颜色通道净化：非有限回退 `fallback`，负值钳 0，上限 64（防溢出的极端 HDR 值）。 */
function sanitizeColorChannel(v: number, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < 0 ? 0 : v > 64 ? 64 : v;
}

/** 场景位置纹理源（G-Buffer worldPos view 或返回它的 getter）。 */
type ScenePosGetter = () => GPUTextureView | null;

/**
 * 共享底座：全屏 WGSL pass（管线 / UBO / 采样器 / 天空兜底纹理）。
 * 子类只提供片元入口与 uniform 写入。
 */
abstract class WeatherFxPassBase implements IPass {
  abstract readonly label: string;
  abstract execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void;

  show = true;

  protected _context: Context;
  protected _pipeline: GPURenderPipeline | null = null;
  protected _bindGroup: GPUBindGroup | null = null;
  protected _uniformBuffer: GPUBuffer | null = null;
  protected _fallbackTex: GPUTexture | null = null;
  protected _sampler: GPUSampler | null = null;
  protected _boundScenePos: GPUTextureView | null = null;
  protected _targetFormat: GPUTextureFormat | null = null;
  protected _failed = false;
  protected _destroyed = false;
  protected _uniform = new Float32Array(WEATHER_FX_UNIFORM_FLOATS);

  constructor(context: Context) {
    this._context = context;
  }

  setTargetFormat(format: GPUTextureFormat): void {
    if (this._failed || this._destroyed || format === (this._targetFormat ?? this._context.preferredFormat)) return;
    this._targetFormat = format;
    this._pipeline = null;
    this._bindGroup = null;
  }

  prepare(): void {
    if (this._failed || this._destroyed || this._pipeline) return;
    try {
      this._prepare();
    } catch (e) {
      this._failed = true;
      console.error(`[${this.label}] 初始化失败，效果已禁用:`, e);
    }
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._uniformBuffer?.destroy();
    this._fallbackTex?.destroy();
    this._uniformBuffer = null;
    this._fallbackTex = null;
    this._pipeline = null;
    this._bindGroup = null;
  }

  /** 子类：片元入口名。 */
  protected abstract fragmentEntry: string;

  /** 场景位置纹理源；null = 全部按天空兜底。 */
  protected abstract scenePosView(): GPUTextureView | null;

  protected _prepare(): void {
    const device = this._context.device;
    this._uniformBuffer = device.createBuffer({
      label: `${this.label}.UBO`,
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // 1×1 零纹理 + 点采样（scenePos 未绑定时的 BGL 占位，w=0 → 天空路径）。
    this._fallbackTex = device.createTexture({
      label: `${this.label}.Fallback`,
      size: { width: 1, height: 1 },
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._sampler = this._context.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });

    const module = this._context.createShaderModule(WEATHER_FX_SHADER, `${this.label}.Module`);
    const bgl = device.createBindGroupLayout({
      label: `${this.label}.BGL`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
      ],
    });
    this._pipeline = device.createRenderPipeline({
      label: `${this.label}.Pipeline`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: this.fragmentEntry,
        targets: [{
          format: this._targetFormat ?? this._context.preferredFormat,
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
    this._bindGroup = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: this.scenePosView() ?? this._fallbackTex.createView() },
        { binding: 2, resource: this._sampler },
      ],
    });
    this._boundScenePos = this.scenePosView();
  }

  /** scenePos 视图变化时重建 bind group（身份比对，身份不变零开销）。 */
  protected _refreshBindGroup(): void {
    const view = this.scenePosView();
    if (view === this._boundScenePos) return;
    this._boundScenePos = view;
    // 重建整个管线成本过高；仅重建 bind group 需要保存 bgl —— 简化：置空
    // bindGroup 让 execute 跳过本帧，下一 prepare 重建（视觉：一帧跳过）。
    this._bindGroup = null;
    this._pipeline = null;
  }
}

/**
 * FogEffect – 距离 + 高度衰减雾 + 场景染色（P2-7，对齐 weather-fog.js 的
 * scene.fog 密度/高度语义 + PostProcessStage tint）。经 EffectManager 挂载
 * （scene.effects.add(fog)），全屏 premultiplied 叠加在最终目标上；像素
 * 距离 / 海拔来自 G-Buffer worldPos（未绑定 → 全屏按 skyTint 淡染）。
 */
export class FogEffect extends WeatherFxPassBase {
  readonly label = 'FogEffect';

  private _params: FogParams;
  private _cameraPos: { x: number; y: number; z: number } | null = null;
  private _scenePosGetter: ScenePosGetter | null = null;
  /** W1 能见度模式（true = 走 1 − exp(−σ·dist)，σ = art·3.912/visibility；false = 旧 density 路径）。 */
  private _visMode = false;
  /** 能见度模式的消光系数 σ（1/米）与能见度（米）。 */
  private _visSigma = 0;
  private _visM = 0;
  private _visArt = FOG_VISIBILITY_ART_FACTOR;
  /** W1-R1：能见度模式的附加状态（缺省 = 旧 setVisibilityM 行为：不封顶、无高度层、天空仍旧平铺）。 */
  private _visMaxOpacity = 1;
  private _visHeightScaleM = 0;
  /** W1-R1-R2：高度层的参考海拔 floorAltM（米；密度剖面 σ(h)=σ·exp(−max(h−floor,0)/H)）与浓雾区权重 mist（0..1）。 */
  private _visFloorAltM = 0;
  private _visMist = 0;
  private _visSkyVeil: number | null = null;
  /** W1-R1-R4：端点雾场（≤ WEATHER_FX_FOG_FIELDS 个，权重之和 1）；`_visSigma/_visHeightScaleM/_visFloorAltM` 是其权重平均（诊断读数）。 */
  private _visFields: WeightedFogField[] = [];
  /** 天空线性端点量 skyAttenB = skyVeil·(1 − mist)（着色器 veil = skyVeil − skyAttenB·0.75·(1 − e^{−elev/E0})）。 */
  private _visSkyB = 0;
  private _visLift = 0;
  /**
   * W2-R2：天空雾量仰角衰减的 e 折仰角 E0（弧度）。缺省 = `WEATHER_FOG_SKY_E0_RAD`（10°，与引入前逐位相同）；
   * `setSkyVeilE0` 按实例覆盖（体积云要让出 3° 以上的天空）。与 `_visSkyVeil / _visLift` 同生命周期：
   * `setExtinction / setFogFields`（天空公式复位）把它一并复位为缺省。
   */
  private _visSkyE0 = WEATHER_FOG_SKY_E0_RAD;
  /** 相机基（归一化 ECEF；无相机 / 缺字段时全 0 → 天空仰角按 0 退化）。 */
  private readonly _camRight = [0, 0, 0];
  private readonly _camUp = [0, 0, 0];
  private readonly _camFwd = [0, 0, 0];
  private _tanHalfFovX = 0;
  private _tanHalfFovY = 0;
  /** W5-D1：太阳内散射（null = 关）与流动噪声（null = 关）—— 实例配置侧：不被模式切换 / 天空公式复位清除。 */
  private _scatter: FogScatter | null = null;
  private _flow: FogFlow | null = null;
  /** W5-D1：流动噪声的流时间（秒；只由 setFlowTime 写入，两次 execute 之间不自行推进）。 */
  private _flowTimeSec = 0;

  protected readonly fragmentEntry = 'fs_fog';

  constructor(context: Context, params: Partial<FogParams> = {}) {
    super(context);
    this._params = sanitizeFogParams(params);
  }

  /** 参数（构造钳制后的运行时视图）。 */
  get params(): FogParams {
    return this._params;
  }

  /** 能见度模式下的能见度（米；仅经 setVisibilityM 设置时已知）；旧 density 路径 / 直接 setExtinction 为 null。 */
  get visibilityM(): number | null {
    return this._visMode && this._visM > 0 ? this._visM : null;
  }

  /** 能见度模式下生效的艺术系数；旧 density 路径为 null（`WeatherSystem.destroy()` 据此精确还原）。 */
  get visibilityArtFactor(): number | null {
    return this._visMode ? this._visArt : null;
  }

  /** 能见度模式下生效的消光系数 σ（1/米）；旧 density 路径为 null。 */
  get extinction(): number | null {
    return this._visMode ? this._visSigma : null;
  }

  /** 能见度模式的雾量上限（0..1）；旧 density 路径为 null。 */
  get maxOpacity(): number | null {
    return this._visMode ? this._visMaxOpacity : null;
  }

  /** 能见度模式的高度层标高 H（米；0 = 关）；旧 density 路径为 null。 */
  get heightScaleM(): number | null {
    return this._visMode ? this._visHeightScaleM : null;
  }

  /** 高度层的参考海拔 floorAltM（米；0 = 相对椭球面）；旧 density 路径为 null。 */
  get floorAltM(): number | null {
    return this._visMode ? this._visFloorAltM : null;
  }

  /** 浓雾区权重 mist（0..1；1 = 天空雾量取消仰角衰减）；旧 density 路径为 null。 */
  get fogMist(): number | null {
    return this._visMode ? this._visMist : null;
  }

  /** 能见度模式的天空雾占比基准 skyVeil（null = 未启用，天空仍按旧式 0.7·skyTint）；旧路径为 null。 */
  get skyVeil(): number | null {
    return this._visMode ? this._visSkyVeil : null;
  }

  /** 天空近地平线抬升量（0 = 无）；旧路径为 null。 */
  get horizonLift(): number | null {
    return this._visMode ? this._visLift : null;
  }

  /** 天空线性端点量 skyAttenB = skyVeil·(1 − mist)（0 = 无仰角衰减）；旧路径 / 未启用天空公式为 null。 */
  get skyAttenB(): number | null {
    return this._visMode && this._visSkyVeil !== null ? this._visSkyB : null;
  }

  /** 天空雾量仰角衰减的 e 折仰角 E0（弧度；任意模式下都返回当前实例值，缺省 {@link WEATHER_FOG_SKY_E0_RAD}）。 */
  get skyVeilE0(): number {
    return this._visSkyE0;
  }

  /** W1-R1-R4：当前端点雾场的只读副本（权重之和 1；单端点 = 1 个权重 1 的场）；旧 density 路径为 null。 */
  get fogFields(): WeightedFogField[] | null {
    if (!this._visMode) return null;
    return this._visFields.map((f) => ({ sigma: f.sigma, heightM: f.heightM, floorAltM: f.floorAltM, weight: f.weight }));
  }

  setParams(params: Partial<FogParams>): void {
    this._params = sanitizeFogParams({ ...this._params, ...params });
    this._visMode = false; // 以最后设置者为准：回到旧 density 路径
  }

  /** 雾密度（0 = 完全透明 → execute 零贡献）。 */
  get density(): number {
    return this._params.density;
  }

  setDensity(density: number): void {
    this._params.density = sanitizeFogParams({ density }).density;
    this._visMode = false; // 以最后设置者为准：回到旧 density 路径
  }

  /**
   * W1：按气象能见度驱动雾（米）。消光系数 `σ = artFactor × 3.912 / visibilityM`（缺省艺术系数
   * {@link FOG_VISIBILITY_ART_FACTOR}，见 WeatherMath.fogExtinctionFromVisibility），雾量
   * `1 − exp(−σ·dist)`；与 `density` 路径互斥（之后调用 setParams / setDensity 即回到旧路径，
   * 反之亦然，以最后设置者为准）。单位米（着色器已把 worldPos 距离乘回米）。
   * 前置条件：能见度须为有限正数，否则抛 RangeError（不改动任何状态）。
   */
  setVisibilityM(visibilityM: number, artFactor: number = FOG_VISIBILITY_ART_FACTOR): void {
    if (typeof visibilityM !== 'number' || !Number.isFinite(visibilityM) || visibilityM <= 0) {
      throw new RangeError(`FogEffect.setVisibilityM: 能见度须为有限正数（米），收到 ${visibilityM}`);
    }
    const sigma = fogExtinctionFromVisibility(visibilityM, artFactor);
    if (!(sigma > 0)) {
      throw new RangeError(`FogEffect.setVisibilityM: 消光系数非正（visibilityM=${visibilityM}, artFactor=${artFactor}）`);
    }
    const art = typeof artFactor === 'number' && Number.isFinite(artFactor) && artFactor > 0 ? artFactor : FOG_VISIBILITY_ART_FACTOR;
    this.setExtinction(sigma, 1);
    this._visM = visibilityM;
    this._visArt = art;
  }

  /**
   * W1-R1：能见度模式的新入口 —— 直接给消光系数 `sigmaPerM`（1/米，`1 − exp(−σ·dist)`）与雾量上限
   * `maxOpacity`（0..1，缺省 1 = 不封顶；越界钳制，非有限按 1）。与 `density` 路径互斥（之后调用
   * setParams / setDensity 即回到旧路径）；`setVisibilityM` 内部转调它。
   * 前置条件：σ 须为有限正数，否则抛 RangeError（不改动任何状态）。
   * 副作用：高度层标高 / 天空仰角公式复位为缺省（关 / 旧平铺 / E0 = WEATHER_FOG_SKY_E0_RAD），需要时随后调
   * setHeightScaleM / setSkyVeil / setSkyVeilE0。
   */
  setExtinction(sigmaPerM: number, maxOpacity: number = 1): void {
    if (typeof sigmaPerM !== 'number' || !Number.isFinite(sigmaPerM) || sigmaPerM <= 0) {
      throw new RangeError(`FogEffect.setExtinction: 消光系数须为有限正数（1/米），收到 ${sigmaPerM}`);
    }
    this._visSigma = sigmaPerM;
    this._visM = 0;
    this._visArt = FOG_VISIBILITY_ART_FACTOR;
    this._visMaxOpacity = clamp01(maxOpacity, 1);
    this._visHeightScaleM = 0;
    this._visFloorAltM = 0;
    this._visMist = 0;
    this._visFields = [{ sigma: sigmaPerM, heightM: 0, floorAltM: 0, weight: 1 }];
    this._visSkyVeil = null;
    this._visSkyB = 0;
    this._visLift = 0;
    this._visSkyE0 = WEATHER_FOG_SKY_E0_RAD; // W2-R2：天空公式复位 → E0 一并回缺省
    this._visMode = true;
  }

  /**
   * W1-R1-R4：端点雾场线性混合（能见度模式新入口）。每个端点场 `{ sigma, heightM, floorAltM, weight }`：
   * `heightM ≤ 0` = 均匀场（恒 σ），`> 0` = 相对 `floorAltM` 的指数高度层；着色器逐像素
   * `σ_local = Σ weight_i·σ_field_i / Σ weight_i`（权重随过渡进度线性 → 每像素 σ_local 对进度线性、单调、无过冲）。
   * 最多取 {@link WEATHER_FX_FOG_FIELDS} 个；非有限 / 非正权重项忽略。与 `density` 路径互斥；
   * 会复位天空公式（含 E0 回缺省；随后调 setSkyVeil / setSkyVeilE0）。无有效场时回退为单端点 `{ sigma: 第一个有限正 σ 或 1e-6, weight: 1 }`。
   */
  setFogFields(fields: readonly WeightedFogField[], maxOpacity: number = 1, mist: number = 0): void {
    if (!Array.isArray(fields)) throw new TypeError('FogEffect.setFogFields: 需要 WeightedFogField[]');
    const clean: WeightedFogField[] = [];
    for (let i = 0; i < Math.min(fields.length, WEATHER_FX_FOG_FIELDS); i++) {
      const f = fields[i];
      if (!f || typeof f !== 'object') continue;
      const w = typeof f.weight === 'number' && Number.isFinite(f.weight) && f.weight > 0 ? f.weight : 0;
      if (w <= 0) continue;
      clean.push({
        sigma: typeof f.sigma === 'number' && Number.isFinite(f.sigma) && f.sigma > 0 ? f.sigma : 0,
        heightM: typeof f.heightM === 'number' && Number.isFinite(f.heightM) && f.heightM > 0 ? f.heightM : 0,
        floorAltM: typeof f.floorAltM === 'number' && Number.isFinite(f.floorAltM) ? f.floorAltM : 0,
        weight: w,
      });
    }
    let wSum = 0, sSig = 0, sH = 0, sF = 0;
    for (const f of clean) { wSum += f.weight; sSig += f.weight * f.sigma; sH += f.weight * f.heightM; sF += f.weight * f.floorAltM; }
    if (wSum <= 0) {
      const first = Array.isArray(fields) ? fields.find((f) => f && typeof f.sigma === 'number' && f.sigma > 0) : undefined;
      const sig = first && Number.isFinite(first.sigma) ? first.sigma : 1e-6;
      this._visFields = [{ sigma: sig, heightM: 0, floorAltM: 0, weight: 1 }];
      this._visSigma = sig; this._visHeightScaleM = 0; this._visFloorAltM = 0;
    } else {
      this._visFields = clean;
      this._visSigma = sSig / wSum; this._visHeightScaleM = sH / wSum; this._visFloorAltM = sF / wSum;
    }
    this._visM = 0;
    this._visArt = FOG_VISIBILITY_ART_FACTOR;
    this._visMaxOpacity = clamp01(maxOpacity, 1);
    this._visMist = clamp01(mist);
    this._visSkyVeil = null;
    this._visSkyB = 0;
    this._visLift = 0;
    this._visSkyE0 = WEATHER_FOG_SKY_E0_RAD; // W2-R2：天空公式复位 → E0 一并回缺省
    this._visMode = true;
  }

  /** W1-R1：只改雾量上限（0..1；越界钳制，非有限按 1），不切换模式、不动 σ / 能见度读数。 */
  setMaxOpacity(maxOpacity: number): void {
    this._visMaxOpacity = typeof maxOpacity === 'number' && Number.isFinite(maxOpacity)
      ? (maxOpacity < 0 ? 0 : maxOpacity > 1 ? 1 : maxOpacity) : 1;
  }

  /**
   * W1-R1：高度层标高 H（米；0 = 关；非有限 / 负值按 0），只影响能见度模式。
   * W1-R1-R2：可选 `floorAltM`（参考海拔，米；密度 σ(h)=σ·exp(−max(h−floor,0)/H)，缺省 0 = 相对椭球面）与
   * `mist`（浓雾区权重 0..1，钳制；1 = 天空雾量取消仰角衰减）。不传时两者按 0。
   */
  setHeightScaleM(heightM: number, floorAltM: number = 0, mist: number = 0): void {
    this._visHeightScaleM = typeof heightM === 'number' && Number.isFinite(heightM) && heightM > 0 ? heightM : 0;
    this._visFloorAltM = typeof floorAltM === 'number' && Number.isFinite(floorAltM) ? floorAltM : 0;
    this._visMist = typeof mist === 'number' && Number.isFinite(mist) ? (mist < 0 ? 0 : mist > 1 ? 1 : mist) : 0;
    // 单端点入口：把当前（权重平均的）σ 与新的 H / floor 固化为 1 个端点场（权重 1）。
    this._visFields = [{ sigma: this._visSigma, heightM: this._visHeightScaleM, floorAltM: this._visFloorAltM, weight: 1 }];
    if (this._visSkyVeil !== null) this._visSkyB = this._visSkyVeil * (1 - this._visMist);
  }

  /**
   * W1-R1：天空雾占比（能见度模式）。`skyVeil` ∈ [0,1] 为地平线（仰角 0）处的雾量，向上按
   * `skyVeil·(0.25 + 0.75·exp(−elev/E0))` 衰减（见 WeatherMath.fogSkyVeil）；`null` = 关闭新公式，
   * 天空像素回到旧式平铺 `0.7·skyTint`。`horizonLift`（≥ 0）是近地平线 2° 内向 maxOpacity 靠拢的额外雾量。
   * W1-R1-R4：可选 `skyAttenB = skyVeil·(1 − mist)`（缺省按当前 mist 推算）—— 着色器按
   * `veil = skyVeil − skyAttenB·0.75·(1 − e^{−elev/E0})` 求值，过渡时 skyVeil / skyAttenB 各自按端点权重线性插值，
   * 使每个仰角的雾量对进度都是线性的。
   */
  setSkyVeil(skyVeil: number | null, horizonLift: number = 0, skyAttenB?: number): void {
    if (skyVeil === null || typeof skyVeil !== 'number' || !Number.isFinite(skyVeil)) {
      this._visSkyVeil = null;
      this._visSkyB = 0;
      this._visLift = 0;
      return;
    }
    this._visSkyVeil = skyVeil < 0 ? 0 : skyVeil > 1 ? 1 : skyVeil;
    this._visLift = typeof horizonLift === 'number' && Number.isFinite(horizonLift) && horizonLift > 0 ? horizonLift : 0;
    const b = typeof skyAttenB === 'number' && Number.isFinite(skyAttenB) ? skyAttenB : this._visSkyVeil * (1 - this._visMist);
    this._visSkyB = b < 0 ? 0 : b > 1 ? 1 : b;
  }

  /**
   * W2-R2：天空雾量仰角衰减的 e 折仰角 E0（弧度；须为有限正数）。着色器 `fs_fog` 按
   * `veil = skyVeil − skyAttenB·0.75·(1 − e^{−elev/E0})` 求值（写入 `camFov.z`，与 WeatherMath.fogSkyVeil 的
   * `e0Rad` 同义）：E0 越大衰减越慢（缺省 10° → 5° 仍有 ~70% 雾量），越小衰减越快（0.075 rad ≈ 4.3°：雷暴 0.80
   * 在 1° 0.675 / 2° 0.577 / 3° 0.499 / 5° 0.387 / 8° 0.293，3° 以上给云让出天空而地平线带仍被雾盖住）。
   * 只影响能见度模式的天空雾量；不切换模式、不重建管线（下一帧 execute 写入）。同值幂等。
   * 前置条件：非 number / 非有限 / ≤ 0 → 抛 RangeError 且不改状态（0 / 负 / NaN / ±Infinity 均非法）。
   * 生命周期：构造后缺省 = WEATHER_FOG_SKY_E0_RAD（uniform 与引入前逐位相同）；`setExtinction / setFogFields`
   * 复位天空公式时一并回缺省，需要时在它们之后重设；`setParams / setDensity` 只切回旧路径、不改本值。
   */
  setSkyVeilE0(rad: number): void {
    if (typeof rad !== 'number' || !Number.isFinite(rad) || rad <= 0) {
      throw new RangeError(`FogEffect.setSkyVeilE0: E0 须为有限正数（弧度），收到 ${String(rad)}`);
    }
    this._visSkyE0 = rad;
  }

  /** 雾色（线性 RGB；能见度模式下同样生效，不切换模式；非有限通道回退原值，负值钳 0）。 */
  setColor(rgb: readonly [number, number, number]): void {
    const cur = this._params.tintColor;
    this._params.tintColor = [
      sanitizeColorChannel(rgb[0], cur[0]),
      sanitizeColorChannel(rgb[1], cur[1]),
      sanitizeColorChannel(rgb[2], cur[2]),
      1,
    ];
  }

  /** 天空像素的雾占比 0..1（不切换模式；天气系统在能见度模式下也用它）。 */
  setSkyTint(skyTint: number): void {
    this._params.skyTint = sanitizeFogParams({ skyTint }).skyTint;
  }

  /**
   * W5-D1：太阳内散射（朝阳看雾发暖发亮、背阳偏冷灰；天空像素的朝阳辉光与地形像素同源同式）。
   * 与能见度模式 / 旧 density 路径正交：不切模式，不被 setExtinction / setFogFields / setParams / setDensity 复位。
   * `null`、`gain ≤ 0` 或非有限、`sunDir` 为零 / 非有限 → 关闭：追加的散射槽写 0 → 旧输出逐位不变。
   * 生效时写 fogScatter = [归一化 sunDir, gain]、fogSunCol = [sunColor, 0]、fogPhase = [g1, g2, mix, 0]
   * （g1 / g2 / mix = FOG_SCATTER_G1 / G2 / MIX，与体积云 vcDualPhase 同值）。同值幂等；下一次 execute 生效。
   */
  setScatter(s: FogScatter | null): void {
    if (s === null || s === undefined || typeof s !== 'object') {
      this._scatter = null;
      return;
    }
    const d = s.sunDir;
    // 方向必须是 3 个有限数（任一非有限 / 缺失 → 整条散射关闭，不把残缺方向归一成一个错方向的太阳）。
    const dOk = !!d && typeof d === 'object'
      && typeof d[0] === 'number' && Number.isFinite(d[0])
      && typeof d[1] === 'number' && Number.isFinite(d[1])
      && typeof d[2] === 'number' && Number.isFinite(d[2]);
    if (!dOk) {
      this._scatter = null;
      return;
    }
    const dx = d[0], dy = d[1], dz = d[2];
    const dm = Math.hypot(dx, dy, dz);
    const c = s.sunColor;
    const sr = sanitizeColorChannel(c ? c[0] : 0, 0);
    const sg = sanitizeColorChannel(c ? c[1] : 0, 0);
    const sb = sanitizeColorChannel(c ? c[2] : 0, 0);
    const g0 = typeof s.gain === 'number' && Number.isFinite(s.gain) ? s.gain : 0;
    const gain = g0 <= 0 ? 0 : g0 > 64 ? 64 : g0;
    if (!(dm > 1e-12) || !(gain > 0)) {
      this._scatter = null;
      return;
    }
    this._scatter = { sunDir: [dx / dm, dy / dm, dz / dm], sunColor: [sr, sg, sb], gain };
  }

  /** W5-D1：太阳内散射参数（缺省 / 关闭为 null；返回副本，改它不影响实例）。 */
  get scatter(): FogScatter | null {
    const s = this._scatter;
    if (!s) return null;
    return { sunDir: [s.sunDir[0], s.sunDir[1], s.sunDir[2]], sunColor: [s.sunColor[0], s.sunColor[1], s.sunColor[2]], gain: s.gain };
  }

  /**
   * W5-D1：流动噪声（地形像素的雾量按世界锚定的 3 倍频值噪声流动调制 ±amplitude；天空像素不受噪声影响）。
   * `null`、`amplitude ≤ 0` 或非有限 → 关闭：追加的 flow 槽写 0 → 旧输出逐位不变。
   * `amplitude` 钳到 [0, FOG_NOISE_MAX_AMP]；`windDirDeg` 归一 [0, 360)；`windSpeedMs` 负值 / 非有限 → 0。
   * 与能见度模式 / 旧 density 路径正交，不被 setExtinction / setFogFields / setParams / setDensity 复位。
   * 时间只由 {@link setFlowTime} 给（缺省 0）；同值幂等；下一次 execute 生效。
   */
  setFlow(f: FogFlow | null): void {
    if (f === null || f === undefined || typeof f !== 'object') {
      this._flow = null;
      return;
    }
    const a0 = typeof f.amplitude === 'number' && Number.isFinite(f.amplitude) ? f.amplitude : 0;
    const amp = a0 <= 0 ? 0 : a0 > FOG_NOISE_MAX_AMP ? FOG_NOISE_MAX_AMP : a0;
    if (!(amp > 0)) {
      this._flow = null;
      return;
    }
    const d0 = typeof f.windDirDeg === 'number' && Number.isFinite(f.windDirDeg) ? f.windDirDeg : 0;
    const windDirDeg = ((d0 % 360) + 360) % 360;
    const sp0 = typeof f.windSpeedMs === 'number' && Number.isFinite(f.windSpeedMs) ? f.windSpeedMs : 0;
    this._flow = { amplitude: amp, windDirDeg, windSpeedMs: sp0 > 0 ? sp0 : 0 };
  }

  /** W5-D1：流动噪声参数（缺省 / 关闭为 null；返回副本，改它不影响实例）。 */
  get flow(): FogFlow | null {
    const f = this._flow;
    return f ? { amplitude: f.amplitude, windDirDeg: f.windDirDeg, windSpeedMs: f.windSpeedMs } : null;
  }

  /**
   * W5-D1：流动噪声的流时间（秒；WeatherSystem 传累计 `_time`）。时间只从这里进（测试可确定性复现）：
   * 两次 execute 之间不自行推进，execute 的 `time` 参数不参与。非有限（NaN / ±Infinity / 非数）忽略并保留原值；
   * 负值按 0。同值幂等。
   */
  setFlowTime(timeSec: number): void {
    if (typeof timeSec !== 'number' || !Number.isFinite(timeSec)) return;
    this._flowTimeSec = timeSec < 0 ? 0 : timeSec;
  }

  /** W5-D1：当前流时间（秒；缺省 0）。 */
  get flowTimeSec(): number {
    return this._flowTimeSec;
  }

  /**
   * 注入相机（每帧；IPass updateCamera 协议）。位置用于距离 / 海拔；方向 / 上向 / 视场用于能见度模式的
   * 天空仰角公式（缺字段的测试桩：基向量按 0 退化，等效仰角 0）。
   */
  updateCamera(camera: FogCameraLike): void {
    this._cameraPos = camera.position;
    // 前向 = normalize(direction)；右向 = normalize(cross(forward, up))；正交上向 = cross(right, forward)。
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
    // 半视场角正切对：与 Camera.tanHalfFovXY 同式（fov 作用于较大边）。
    const fr = camera.frustum;
    const fov = fr && typeof fr.fov === 'number' && Number.isFinite(fr.fov) && fr.fov > 0 ? fr.fov : 0;
    const aspect = fr && typeof fr.aspectRatio === 'number' && Number.isFinite(fr.aspectRatio) && fr.aspectRatio > 0 ? fr.aspectRatio : 1;
    const tanHalf = fov > 0 ? Math.tan(fov * 0.5) : 0;
    this._tanHalfFovY = aspect >= 1 ? tanHalf / aspect : tanHalf;
    this._tanHalfFovX = this._tanHalfFovY * aspect;
  }

  /** 注入场景位置纹理源（G-Buffer worldPos view 或 getter）。 */
  setScenePosView(getter: ScenePosGetter | null): void {
    this._scenePosGetter = getter;
  }

  protected scenePosView(): GPUTextureView | null {
    return this._scenePosGetter?.() ?? null;
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || !this.show) return;
    const vis = this._visMode;
    if (vis ? !(this._visSigma > 0) : this._params.density <= 0) return;
    this.prepare();
    this._refreshBindGroup();
    if (!this._pipeline || !this._bindGroup || !this._uniformBuffer) return;

    const d = this._uniform;
    if (this._cameraPos) {
      d[0] = this._cameraPos.x;
      d[1] = this._cameraPos.y;
      d[2] = this._cameraPos.z;
    }
    d[4] = vis ? this._visSigma : this._params.density;
    d[5] = this._params.heightFalloff;
    d[6] = this._params.skyTint;
    d[7] = vis ? 1 : 0; // params.w：能见度模式开关（旧路径恒 0）
    d[8] = this._params.tintColor[0];
    d[9] = this._params.tintColor[1];
    d[10] = this._params.tintColor[2];
    d[11] = 1;
    if (vis) {
      // W1-R1 追加字段（只在能见度模式写入；旧 density 路径以下槽位保持 0 → 逐位不变）。
      d[3] = this._visMaxOpacity;              // cameraPos.w
      d[U_CAM_RIGHT] = this._camRight[0]; d[U_CAM_RIGHT + 1] = this._camRight[1]; d[U_CAM_RIGHT + 2] = this._camRight[2];
      d[U_CAM_RIGHT + 3] = this._visHeightScaleM;
      d[U_CAM_UP] = this._camUp[0]; d[U_CAM_UP + 1] = this._camUp[1]; d[U_CAM_UP + 2] = this._camUp[2];
      d[U_CAM_UP + 3] = this._visLift;
      d[U_CAM_FWD] = this._camFwd[0]; d[U_CAM_FWD + 1] = this._camFwd[1]; d[U_CAM_FWD + 2] = this._camFwd[2];
      d[U_CAM_FWD + 3] = this._visFloorAltM;   // camFwd.w = 权重平均参考海拔（诊断）
      d[14] = this._visMist;                   // viewport.z = 浓雾区权重 mist（诊断 / 旧单端点）
      d[15] = this._visSkyVeil === null ? 0 : this._visSkyB; // viewport.w = skyAttenB = skyVeil·(1 − mist)
      d[U_CAM_FOV] = this._tanHalfFovX; d[U_CAM_FOV + 1] = this._tanHalfFovY;
      d[U_CAM_FOV + 2] = this._visSkyE0;        // W2-R2：实例 E0（缺省 WEATHER_FOG_SKY_E0_RAD = 10°，逐位不变）
      d[U_CAM_FOV + 3] = this._visSkyVeil === null ? -1 : this._visSkyVeil;
      // W1-R1-R4：端点雾场（≤ 3 个 vec4，末尾追加 @128 B；未用槽位清零）。
      for (let i = 0; i < WEATHER_FX_FOG_FIELDS; i++) {
        const off = WEATHER_FX_FOG_FIELD_OFFSET + i * 4;
        const f = this._visFields[i];
        d[off] = f ? f.sigma : 0;
        d[off + 1] = f ? f.heightM : 0;
        d[off + 2] = f ? f.floorAltM : 0;
        d[off + 3] = f ? f.weight : 0;
      }
    } else {
      d[3] = 0;
      d[14] = 0;
      d[15] = 0;
      for (let i = U_CAM_RIGHT; i < WEATHER_FX_UNIFORM_FLOATS; i++) d[i] = 0;
      // W5-D1：旧 density 路径启用新 API（散射 / 流动）时也要有相机基（视线方向）与 tanHalfFov（足迹）——
      // 只写 16..26 与 28、29；E0 / skyVeil（30、31）保持 0（旧天空分支不读）。未调用新 API → 仍全 0，逐位不变。
      if (this._scatter !== null || this._flow !== null) {
        for (let k = 0; k < 3; k++) {
          d[U_CAM_RIGHT + k] = this._camRight[k];
          d[U_CAM_UP + k] = this._camUp[k];
          d[U_CAM_FWD + k] = this._camFwd[k];
        }
        d[U_CAM_FOV] = this._tanHalfFovX;
        d[U_CAM_FOV + 1] = this._tanHalfFovY;
      }
    }
    // W5-D1：追加的 16 槽（fogScatter@44 / fogSunCol@48 / fogPhase@52 / fogFlow@56）每帧先清零再按需写入 ——
    // 未调用 setScatter / setFlow（或已置 null / 关闭）→ 16 槽全 0；前 44 槽的写入逻辑与旧版逐位相同。
    for (let i = WEATHER_FX_SCATTER_OFFSET; i < WEATHER_FX_UNIFORM_FLOATS; i++) d[i] = 0;
    const sc = this._scatter;
    if (sc !== null) {
      d[WEATHER_FX_SCATTER_OFFSET] = sc.sunDir[0];
      d[WEATHER_FX_SCATTER_OFFSET + 1] = sc.sunDir[1];
      d[WEATHER_FX_SCATTER_OFFSET + 2] = sc.sunDir[2];
      d[WEATHER_FX_SCATTER_OFFSET + 3] = sc.gain;
      d[WEATHER_FX_SUNCOL_OFFSET] = sc.sunColor[0];
      d[WEATHER_FX_SUNCOL_OFFSET + 1] = sc.sunColor[1];
      d[WEATHER_FX_SUNCOL_OFFSET + 2] = sc.sunColor[2];
      d[WEATHER_FX_SUNCOL_OFFSET + 3] = 0;
      d[WEATHER_FX_PHASE_OFFSET] = FOG_SCATTER_G1;
      d[WEATHER_FX_PHASE_OFFSET + 1] = FOG_SCATTER_G2;
      d[WEATHER_FX_PHASE_OFFSET + 2] = FOG_SCATTER_MIX;
      d[WEATHER_FX_PHASE_OFFSET + 3] = 0;
    }
    const fl = this._flow;
    if (fl !== null) {
      const off = fogFlowOffsetM(fl.windDirDeg, fl.windSpeedMs, this._flowTimeSec);
      d[WEATHER_FX_FLOW_OFFSET] = off.eastM;
      d[WEATHER_FX_FLOW_OFFSET + 1] = off.northM;
      d[WEATHER_FX_FLOW_OFFSET + 2] = this._flowTimeSec;
      d[WEATHER_FX_FLOW_OFFSET + 3] = fl.amplitude;
    }
    this._context.writeBuffer(this._uniformBuffer, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3);
    pass.end();
  }
}

/**
 * LightningEffect – 全屏闪电闪白包络（P2-7，对齐 weather-lightning.js 的
 * 急升-衰减-余辉 + 随机序列 + 双闪）。`strike()` 手动触发（hexapod 显式
 * 调用路径）；`step(dt)` 推进随机自动序列（meanIntervalSec > 0 时）。
 */
export class LightningEffect extends WeatherFxPassBase {
  readonly label = 'LightningEffect';

  private _params: LightningParams;
  private _tSinceStrike = -1;
  private _autoTimer = 0;
  private _doublePending = false;
  private _rng: () => number;
  /** 最近一次 strike 的峰值倍率（缺省 1 = 旧行为）。 */
  private _strikeScale = 1;
  private _autoStep = false;
  /** autoStep 模式下上一次 execute 的 time（NaN = 尚未采样，首帧 dt = 0）。 */
  private _autoPrevTime = Number.NaN;
  /** 包络时间常数（峰值 / 衰减节奏，测试断言同款）。 */
  readonly envelope = { attack: 0.02, decay: 0.08, afterglow: 0.5 };
  /**
   * 闪击回调（W1）：每次**主击**起始时同步调用（手动 `strike()` / 自动序列；双闪第二击是主击的延续，
   * 不重复通知），`strength` = 本次的峰值倍率（`strike(scale)` 的 scale，自动序列为 1）。供雷声 / 音频等下游使用。
   */
  onStrike?: (strength: number) => void;

  protected readonly fragmentEntry = 'fs_lightning';

  constructor(context: Context, params: Partial<LightningParams> = {}, rng: () => number = Math.random) {
    super(context);
    this._params = sanitizeLightningParams(params);
    this._rng = rng;
  }

  get params(): LightningParams {
    return this._params;
  }

  /**
   * W1：true 时由 `execute(encoder, target, time)` 用相邻两帧 `time` 的差值自动推进（dt 钳到
   * ≤ {@link LIGHTNING_AUTO_STEP_MAX_DT} 秒）；false（缺省）= 现状，由页面自己调 `step(dt)`。
   * 切换时丢弃上一帧时间采样（重新开启后首帧 dt = 0，不会补跳）。
   */
  get autoStep(): boolean {
    return this._autoStep;
  }

  set autoStep(v: boolean) {
    this._autoStep = !!v;
    this._autoPrevTime = Number.NaN;
  }

  /** 当前包络值（0..1 × intensity；strike 前恒 0）。 */
  get currentEnvelope(): number {
    if (this._tSinceStrike < 0) return 0;
    return lightningEnvelope(this._tSinceStrike, this.envelope.attack, this.envelope.decay, this.envelope.afterglow);
  }

  /**
   * 闪光联动强度 0..1（W1）：包络峰值归一化 —— `clamp01(currentEnvelope × 最近一次 strike 的倍率)`。
   * 未触发过 / 衰减完为 0；满强度 strike 在 attack 末恰为 1。`WeatherSystem` 每帧读它驱动灯光与云。
   */
  get flashLevel(): number {
    const v = this.currentEnvelope * this._strikeScale;
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  /**
   * 手动触发一次闪击。`intensityScale`（缺省 1 = 旧行为）乘到本次闪击的峰值上：
   * 屏上闪白（execute 的 envelope × intensity × scale）与 {@link flashLevel} 都按它缩放；
   * 非有限值按 1 处理，负值钳 0。同时通知 {@link onStrike}。
   */
  strike(intensityScale = 1): void {
    const s = typeof intensityScale === 'number' && Number.isFinite(intensityScale) ? Math.max(0, intensityScale) : 1;
    this._strikeScale = s;
    this._tSinceStrike = 0;
    if (this._rng() < this._params.doubleStrikeChance) {
      this._doublePending = true;
    }
    this.onStrike?.(s);
  }

  /**
   * W1-R1：距上一次自动闪击的累计时间（秒；诊断量）。只按「本步 dt 钳 ≤ 0.1 s」累加；
   * 不参与触发概率（概率只取决于本步 dt，见 {@link step}）。
   */
  get sinceAutoStrikeSec(): number {
    return this._autoTimer;
  }

  /**
   * 推进时间（秒）。手动 / 自动序列的包络都由它推进；自动序列在 meanIntervalSec > 0 时按
   * 无记忆的指数间隔触发：本步概率 `1 − exp(−dt / meanIntervalSec)`（dt 先钳到 ≤ 0.1 s），
   * 与帧率无关（两步 0.05 s 与一步 0.1 s 的期望闪击次数相同）。
   */
  step(dt: number): void {
    if (dt < 0) return;
    if (this._tSinceStrike >= 0) {
      this._tSinceStrike += dt;
      // 双闪：主衰减段（t≈attack+2·decay）后再来一击。
      if (this._doublePending && this._tSinceStrike >= this.envelope.attack + 2 * this.envelope.decay) {
        this._doublePending = false;
        this._tSinceStrike = 0;
        // 双闪是主击的延续：不重复通知 onStrike（onStrike 只在主击触发）。
      }
    }
    if (this._params.meanIntervalSec > 0) {
      const autoDt = Math.min(dt, LIGHTNING_AUTO_STEP_MAX_DT);
      this._autoTimer += autoDt;
      const chance = 1 - Math.exp(-autoDt / this._params.meanIntervalSec);
      if (this._rng() < chance) {
        this._autoTimer = 0;
        this.strike();
      }
    }
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed || !this.show) return;
    if (this._autoStep) {
      // W1：autoStep 由相邻两帧的 time 差值推进（首帧 / 切回后的首帧 dt = 0；钳 ≤ 0.1 s 防切后台爆跳）。
      const dt = Number.isFinite(this._autoPrevTime) && Number.isFinite(time)
        ? Math.min(LIGHTNING_AUTO_STEP_MAX_DT, Math.max(0, time - this._autoPrevTime))
        : 0;
      this._autoPrevTime = time;
      if (dt > 0) this.step(dt);
    }
    const envelope = this.currentEnvelope * this._params.intensity * this._strikeScale;
    if (envelope <= 0.001) return;
    this.prepare();
    this._refreshBindGroup();
    if (!this._pipeline || !this._bindGroup || !this._uniformBuffer) return;

    const d = this._uniform;
    d[4] = envelope;
    d[8] = this._params.color[0];
    d[9] = this._params.color[1];
    d[10] = this._params.color[2];
    this._context.writeBuffer(this._uniformBuffer, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3);
    pass.end();
  }

  protected scenePosView(): GPUTextureView | null {
    return null; // 闪电不采样场景位置
  }
}
