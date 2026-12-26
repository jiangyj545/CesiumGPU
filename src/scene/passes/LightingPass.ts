import { Context } from '../../renderer/Context';
import { GBufferPass } from './GBufferPass';
import { DirectionalLight } from '../DirectionalLight';
import { Camera } from '../Camera';
import type { IPass } from './IPass';
import { CAMERA_UBO_SIZE, writeCameraUniforms } from '../../renderer/CameraUniforms';
import {
  LIGHTING_GROUP3_BINDINGS,
  PBR_PARAMS_UBO_BYTES,
  WEATHER_SURFACE_UBO_BYTES,
  packWeatherSurface,
  weatherTileAnchor,
  selectLightingShader,
} from '../../shaders/LightingShader';
// W3（波 C）：WeatherSurfaceParams 扩为 32 B（2 × vec4，布局 / 打包单一来源 LightingShader.ts）。
import { AERIAL_PARAMS_UBO_BYTES } from '../../shaders/AtmosphereSkyShader';
import type { ShadowReceiverBinding } from '../../shadow/ShadowMap';
import { LOCAL_LIGHT_UBO_BYTES } from '../LocalLight';

/** Maximum directional lights supported in the WGSL shader. */
const MAX_LIGHTS = 8;

/**
 * Track C 云影接线（生产方 CloudLayer.cloudShadowSource 的结构契约）。
 * 生产方持有资源并每帧写 ubo（CloudShadowParams 96B，布局单一来源
 * CloudShader.ts）；引用身份稳定 —— 本 pass 以同一性做重建判定
 * （仿 OceanAtmosphereBinding 契约）。
 */
export interface CloudShadowReceiverBinding {
  /** 影贴图视图（rgba8unorm，R 通道 = 云密度）。 */
  view: GPUTextureView;
  /** CloudShadowParams UBO（96B）。 */
  ubo: GPUBuffer;
  /** filtering 线性采样器。 */
  sampler: GPUSampler;
}

/**
 * Track A 大气透视天空资源（生产方 AtmosphereSky getter 的结构契约）。
 * view / atmosphereParamsBuffer getter 身份稳定（勿逐帧重建 bind group）；
 * sunDir 为归一化 ECEF（与 AtmosphereSky.setSunDirection 同源，每帧随工厂
 * 求值取最新）。工厂每帧可返回新包装对象 —— 本 pass 按资源身份做重建判定。
 */
export interface AerialReceiverBinding {
  /** skyView LUT 纹理视图（AtmosphereSky.skyViewTexture）。 */
  view: GPUTextureView;
  /** AtmosphereParams UBO（64B，AtmosphereSky 每帧维护）。 */
  atmosphereParamsBuffer: GPUBuffer;
  /** 归一化 ECEF 太阳方向（AerialParams.sunDir 写入源）。 */
  sunDir: number[];
}

/**
 * SSAO AO 纹理绑定（生产方 SsaoPass.binding 的结构契约）：view = AO 纹理
 * （rgba8unorm：R = AO，G = 预览标志），sampler = 线性 clamp 采样器。AO 纹理随
 * 画布尺寸重建 → view 身份变化；本 pass 按 view / sampler 资源身份做重建判定
 * （生产方每帧可返回新包装对象，资源未变时不重建管线）。
 */
export interface SsaoReceiverBinding {
  /** AO 纹理视图（SsaoPass.binding.view）。 */
  view: GPUTextureView;
  /** 线性过滤 clamp-to-edge 采样器。 */
  sampler: GPUSampler;
}

/**
 * LightingPass - Reads the G-Buffer and computes deferred Blinn-Phong lighting.
 * Renders a full-screen triangle, outputting the lit colour to the supplied
 * render target (or the swap-chain texture).
 *
 * Implements {@link IPass}: `resize` rebuilds the G-Buffer bind group (Scene
 * drives passes in order, so GBufferPass has already recreated its textures).
 */
export class LightingPass implements IPass {
  readonly label = 'LightingPass';

  private _context: Context;
  private _pipeline: GPURenderPipeline | null = null;
  private _cameraBindGroup: GPUBindGroup | null = null;
  private _gbufferBindGroup: GPUBindGroup | null = null;
  /** W3：resize 后组 0（binding 3 = G-Buffer 深度）待重建；在下次 execute 开头惰性重建。 */
  private _gbufferBg0Dirty = false;

  private _cameraUniformBuffer: GPUBuffer;
  private _lightingUniformBuffer: GPUBuffer;
  /**
   * Camera / Lighting UBO 打包复用缓冲 + 逐 32 位位快照（null = 尚未上传过 → 下一帧必写）。
   * 打包后与上次已上传载荷按 u32 逐位比对，完全相同才跳过 `writeBuffer`（静止相机 / 静止灯光
   * 下每帧省两次上传）；任何字段变化都上传，字节与每次新建数组的旧写法逐位一致。
   */
  private readonly _cameraUboData: Float32Array<ArrayBuffer> = new Float32Array(CAMERA_UBO_SIZE / 4);
  private readonly _cameraUboBits: Uint32Array<ArrayBuffer> = new Uint32Array(
    this._cameraUboData.buffer, this._cameraUboData.byteOffset, CAMERA_UBO_SIZE / 4);
  private _cameraUboUploaded: Uint32Array<ArrayBuffer> | null = null;
  private readonly _lightingUboData: Float32Array<ArrayBuffer> = new Float32Array(MAX_LIGHTS * 12 + 4);
  private readonly _lightingUboBits: Uint32Array<ArrayBuffer> = new Uint32Array(
    this._lightingUboData.buffer, this._lightingUboData.byteOffset, MAX_LIGHTS * 12 + 4);
  private readonly _lightingUboCountView: Uint32Array<ArrayBuffer> = new Uint32Array(
    this._lightingUboData.buffer, MAX_LIGHTS * 12 * 4, 4);
  private _lightingUboUploaded: Uint32Array<ArrayBuffer> | null = null;
  /**
   * 光照 pass 描述符复用：每帧只改 `view` 与 `clearValue`（HDR / LDR 两个常量对象），不再新建
   * 描述符 + 附件 + 清屏色对象。WebGPU 在 beginRenderPass 调用时同步读取字典，复用等价。
   */
  private readonly _clearLdr: GPUColor = { r: 0.0, g: 0.0, b: 0.05, a: 1.0 };
  private readonly _clearHdr: GPUColor = { r: 0.0, g: 0.0, b: 0.02, a: 1.0 };
  private readonly _colorAttachment: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    clearValue: this._clearLdr,
    loadOp:  'clear',
    storeOp: 'store',
  };
  private readonly _passDescriptor: GPURenderPassDescriptor = {
    label: 'Lighting Pass',
    colorAttachments: [this._colorAttachment],
  };

  private _gbufferPass: GBufferPass;
  /**
   * HDR 路径输出格式（T5 真 HDR：构造参 = Scene._sceneColorFormat 单一来源，
   * rgba16float 离屏 RT）。LDR 路径（交换链）格式见 prepare() 的目标选择。
   */
  private _outputFormat: GPUTextureFormat;

  /**
   * P2 后处理开关：true = 输出线性 HDR（跳过 Reinhard+gamma，交给
   * ToneMappingPass）。默认 false —— 旧 LDR 路径行为逐字节不变。
   */
  private _hdr = false;

  /**
   * W1 线性输出开关（`setHdrOutput(hdr, outputLinear)` 第 2 参）：HDR 且
   * `postProcess.toneMapping !== 'none'` 时为 true → 吐出线性值（legacy / 地表 / unlit
   * 像素输出前 gamma 2.2 解码，PBR 像素已在线性域）——修地表二次 gamma。缺省 false
   * 保持旧行为（`toneMapping:'none'` 调试直通 / LDR 页面零变化）。
   */
  private _hdrLinear = false;

  /**
   * W1 PBR 开关：场景里有 PBR 图元且 `scene.pbr.enabled`（Scene.render 每帧同步）。
   * true → 着色器变体选 GGX 分派 + IBL（`selectLightingShader` 第 6 参 pbr），组 3 加
   * binding 11 PbrParams。缺省 false = 原变体（逐字节零回归）。
   */
  private _pbrActive = false;
  /** PbrParams UBO（16 B：x = iblScale；本 pass 所有，`setPbrIblScale` 写）。 */
  private _pbrParamsUBO: GPUBuffer;
  /** 当前 IBL 标定系数（缺省 1；`scene.pbr.iblScale` 待真机标定）。 */
  private _pbrIblScale = 1;

  /**
   * W3 天气地表参数（波 A：wetness / snowCover / precipIntensity；波 C：动画时间 + 相机 16 m tile 锚点）。
   * 组 0 binding 2 的 32 B UBO；组 0 是全部 16 个变体共有的绑定点，故不加 shader 变体也能对所有变体生效。
   * 缺省全 0 → 着色器 weatherSurface 分支不进，旧画面逐位不变。时间由本 pass 自持（performance.now()/1000），
   * 激活期间每帧在 execute 里随相机锚点重传（动画：涟漪 / 溅水）；未激活时 0 次额外上传（零开销零回归）。
   */
  private _weatherSurfaceUBO: GPUBuffer;
  private _weatherWetness = 0;
  private _weatherSnowCover = 0;
  private _weatherPrecipIntensity = 0;
  /** 相机所在 16 m tile 的整数索引 + tile 内局部坐标（归一化 ECEF；updateCamera 用 f64 位置差值求得）。 */
  private _weatherAnchor: { tileX: number; tileZ: number; relX: number; relZ: number } = { tileX: 0, tileZ: 0, relX: 0, relZ: 0 };
  private _destroyed = false;

  /**
   * A1 CSSM 阴影源（ShadowMap.receiverBinding()）。null = 无阴影管线
   * 变体（LIGHTING_SHADER / _HDR 逐字节原样 —— 关闭时零回归）。
   */
  private _shadowSource: ShadowReceiverBinding | null = null;
  private _shadowActive = false;
  private _shadowBindGroup: GPUBindGroup | null = null;

  /**
   * Track C 云影源（CloudLayer.cloudShadowSource）。null = 无云影管线
   * 变体（原 4 变体逐字节原样 —— 关闭时零回归，90 页不接云不受影响）。
   */
  private _cloudShadowSource: CloudShadowReceiverBinding | null = null;
  private _cloudShadowActive = false;

  /**
   * Track A 大气透视源（工厂求值产物）。null = 无 AP 管线变体（原 8 变体
   * 逐字节原样 —— 关闭时零回归，90 页不接 AP 不受影响）。
   */
  private _aerialSource: AerialReceiverBinding | null = null;
  private _aerialActive = false;

  /**
   * 组 3 扩展组合体 bind group（云影 binding 0-2 与/或 AP binding 4-7）。
   * adapter maxBindGroups 普遍为 4（本机实测 adapter.limits.maxBindGroups=4，
   * requestDevice 无法提升），云影+AP 分列组 3/4 的 5 组布局在
   * CreatePipelineLayout 即炸（2026-09-29 真机）——二者共享组 3、
   * 按变体各自 ready 组合 entries，全开也只 4 组。
   */
  private _extBindGroup: GPUBindGroup | null = null;
  /** AerialParams UBO（32B，本 pass 所有，writeAerialParams 每帧写）。 */
  private _aerialUBO: GPUBuffer;
  /** skyView LUT 线性 clamp 采样器（本 pass 所有，T6 契约 b2）。 */
  private _aerialSampler: GPUSampler;

  /**
   * 局部光源 UBO（Scene.localLights 的 LocalLightManager.packUniformBuffer 上传产物，
   * 归一化 ECEF 单位）。null = 无局部光变体（原 16 变体逐字节不变，零回归）。
   */
  private _localLightBuffer: GPUBuffer | null = null;
  private _localLightActive = false;

  /** SSAO AO 纹理源（SsaoPass.binding）。null = 无 SSAO 变体（零回归）。 */
  private _ssaoSource: SsaoReceiverBinding | null = null;
  private _ssaoActive = false;

  /**
   * 组 2 占位：着色器声明了 `@group(3)`（云影 / AP 扩展段，或局部光 / SSAO 高级变体），
   * 而 CSSM 阴影未开时组 2 没有 BGL——显式管线布局里必须有一组占住索引 2，否则 group 3
   * 落到索引 2 → 管线创建验证失败（「uses bindings in group 3 but PipelineLayout
   * doesn't have a BindGroupLayout for this index」）、LightingPipeline 无效、每帧整帧作废。
   * 空 BGL + 空 bind group，着色器不声明组 2 的任何 binding。
   *
   * 2026-12-06（F 清单 C1）：此前只在局部光 / SSAO 激活时才插占位，云影 / AP 的无阴影
   * 路径保持「3 组布局 + @group(3)」的既有缺陷（14 页接 AtmosphereSky + aerialSource
   * 即黑屏）——现在只要「着色器用到组 3 而阴影未开」一律补位。
   */
  private _placeholderShadowBGL: GPUBindGroupLayout | null = null;
  private _placeholderShadowBindGroup: GPUBindGroup | null = null;
  /** 当前管线是否带占位组 2（execute 据此补 setBindGroup(2)）。 */
  private _placeholderShadowBound = false;

  constructor(context: Context, gbufferPass: GBufferPass, outputFormat: GPUTextureFormat) {
    this._context      = context;
    this._gbufferPass  = gbufferPass;
    this._outputFormat = outputFormat;

    const device = context.device;

    // Camera UBO: 3×mat4 (192) + vec4 (16) + vec2 + vec2 (uniform vec2 aligns
    // to 16 → nearFar @224) = 232 bytes → pad to struct align 64 = 256 bytes
    this._cameraUniformBuffer = device.createBuffer({
      label: 'LightingPass.CameraUBO',
      size:  CAMERA_UBO_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Lighting UBO: MAX_LIGHTS × 48 bytes + 16 bytes header = 400 bytes → pad to 416
    const LIGHT_STRIDE = 48; // 3×vec4 = 48 bytes (direction + color + ambient + pad)
    this._lightingUniformBuffer = device.createBuffer({
      label: 'LightingPass.LightingUBO',
      size:  Math.ceil((MAX_LIGHTS * LIGHT_STRIDE + 16) / 16) * 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // T6 AerialParams UBO（32B，布局单一来源 AERIAL_PARAMS_STRUCT_WGSL）
    this._aerialUBO = device.createBuffer({
      label: 'LightingPass.AerialUBO',
      size:  AERIAL_PARAMS_UBO_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._aerialSampler = device.createSampler({
      label: 'LightingPass.AerialSampler',
      magFilter:     'linear',
      minFilter:     'linear',
      addressModeU:  'clamp-to-edge',
      addressModeV:  'clamp-to-edge',
    });

    // W1 PbrParams UBO（16 B，布局 = PbrParams：x = iblScale）——恒建（16 B），PBR 激活才绑
    this._pbrParamsUBO = device.createBuffer({
      label: 'LightingPass.PbrParamsUBO',
      size:  PBR_PARAMS_UBO_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._writePbrParams();
    // W3 WeatherSurface UBO（32 B：params @0 [wet, snow, precip, tileIndexX] + anim @16 [timeSec, camRelX, camRelZ, tileIndexZ]）。
    // 新建缓冲内容零初始化 = 缺省全 0（零回归闸），无需构造期上传。
    this._weatherSurfaceUBO = device.createBuffer({
      label: 'LightingPass.WeatherSurfaceUBO',
      size:  WEATHER_SURFACE_UBO_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  /** W3 动画时间源（秒）：本 pass 自持，不改 WeatherSystem；性能计时不可用时退回 Date.now()。 */
  private _nowSec(): number {
    const perf = (globalThis as { performance?: { now?: () => number } }).performance;
    if (perf && typeof perf.now === 'function') return perf.now() / 1000;
    return Date.now() / 1000;
  }

  /**
   * W3：天气地表参数（湿 / 积雪 / 降水强度，均钳 0..1；非有限值按 0）。只写 UBO，不重建管线。
   * 缺省全 0 = 旧画面逐位不变；值未变直接返回（不重复上传）。激活期间 execute 每帧刷新时间 / 相机锚点。
   */
  setWeatherSurface(p: { wetness?: number; snowCover?: number; precipIntensity?: number }): void {
    if (this._destroyed) return;
    const clamp01 = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v)
      ? Math.min(Math.max(v, 0), 1) : 0);
    const w = clamp01(p?.wetness);
    const s = clamp01(p?.snowCover);
    const pr = clamp01(p?.precipIntensity);
    if (w === this._weatherWetness && s === this._weatherSnowCover && pr === this._weatherPrecipIntensity) return;
    this._weatherWetness = w;
    this._weatherSnowCover = s;
    this._weatherPrecipIntensity = pr;
    this._writeWeatherSurface(this._nowSec());
  }

  /** WeatherSurfaceParams UBO 写入（packWeatherSurface：8 floats / 32 B，单一来源 LightingShader.ts）。 */
  private _writeWeatherSurface(timeSec: number): void {
    const data = packWeatherSurface({
      wetness: this._weatherWetness,
      snowCover: this._weatherSnowCover,
      precipIntensity: this._weatherPrecipIntensity,
    }, timeSec, this._weatherAnchor);
    this._context.writeBuffer(this._weatherSurfaceUBO, 0, data);
  }

  /** 天气地表是否激活（任一参数非零）；未激活时 execute 不上传（缺省零开销 / 零写）。 */
  private _weatherSurfaceActive(): boolean {
    return this._weatherWetness > 0 || this._weatherSnowCover > 0 || this._weatherPrecipIntensity > 0;
  }

  /**
   * P2 后处理开关（Scene.render 每帧同步 postProcess.enabled）+ W1 线性输出开关
   * （`outputLinear` = postProcess.enabled && toneMapping !== 'none'；缺省 false 保持旧行为）。
   * 仅在状态变化时重建 pipeline（bindGroup 与 shader 布局无关，沿用）。
   */
  setHdrOutput(hdr: boolean, outputLinear: boolean = false): void {
    const linear = hdr && outputLinear;
    if (hdr === this._hdr && linear === this._hdrLinear) return;
    this._hdr = hdr;
    this._hdrLinear = linear;
    this._pipeline = null;
    this.prepare();
  }

  /**
   * W1 PBR 开关（Scene.render 每帧传 `primitives.hasPbr && scene.pbr.enabled`；同值零开销早退）。
   * true → 管线切到含 GGX 分派 + IBL 的变体并把 PbrParams（binding 11）并入组 3；
   * false → 回到原变体（零回归）。
   */
  setPbrActive(active: boolean): void {
    if (active === this._pbrActive) return;
    this._pbrActive = active;
    this._pipeline = null;
    this.prepare();
  }

  /**
   * W1 IBL 标定系数（`scene.pbr.iblScale`；0 = 关间接光）：只写 UBO，不重建管线。
   * 非有限值忽略（不写 NaN 进 UBO）。
   */
  setPbrIblScale(scale: number): void {
    if (!Number.isFinite(scale)) return;
    if (scale === this._pbrIblScale) return;
    this._pbrIblScale = scale;
    this._writePbrParams();
  }

  /** PbrParams UBO 写入（x = iblScale，y/z/w = 0）。 */
  private _writePbrParams(): void {
    const data = new Float32Array(PBR_PARAMS_UBO_BYTES / 4); // 4 floats
    data[0] = this._pbrIblScale;
    this._context.writeBuffer(this._pbrParamsUBO, 0, data);
  }

  /**
   * A1 CSSM：接入 / 切换 / 摘除阴影源（Scene.render 每帧传入
   * `shadow.receiverBinding()`；同一对象引用时零开销早退）。
   * 非空 → 管线切到带阴影变体并建组 2；null → 回到原双组管线。
   */
  setShadowSource(source: ShadowReceiverBinding | null): void {
    if (source === this._shadowSource) return;
    this._shadowSource = source;
    this._shadowActive = source !== null;
    this._pipeline = null;
    this.prepare();
  }

  /**
   * Track C：接入 / 摘除云影源（Scene.render 每帧传
   * `cloudLayer.cloudShadowSource`；同一对象引用零开销早退）。
   * 非空 → 管线切到带云影变体并建组 3（uniform + 影纹理 + filtering
   * 采样器）；null → 回到原管线（无云影 4 变体，零回归）。
   * FS 侧 intensity <= 0 时 cloudShadowFactor 短路恒 1，双重门控。
   */
  setCloudShadowSource(source: CloudShadowReceiverBinding | null): void {
    if (source === this._cloudShadowSource) return;
    this._cloudShadowSource = source;
    this._cloudShadowActive = source !== null;
    this._pipeline = null;
    this.prepare();
  }

  /**
   * Track A：接入 / 摘除大气透视源（Scene.render 每帧传 `aerialSource()`）。
   * 工厂每帧返回新包装对象 → 除引用同一性外再按 skyView/atmosphereParams
   * 资源身份判定（两者 getter 身份稳定 → 资源未变时仅换壳不重建管线）。
   * 资源就绪 → 管线切到对应 AP 变体并建组 3 扩展组（与云影合并，见 prepare()）；null 或
   * 未就绪 → 原 8 变体（零回归）。sunDir 由 writeAerialParams 每帧从最新包装对象读取。
   */
  setAerialSource(source: AerialReceiverBinding | null): void {
    const prev = this._aerialSource;
    if (source === prev) return;
    if (prev && source &&
        prev.view === source.view &&
        prev.atmosphereParamsBuffer === source.atmosphereParamsBuffer) {
      this._aerialSource = source; // 资源身份未变 → 仅换壳（sunDir 取新值）
      return;
    }
    this._aerialSource = source;
    this._aerialActive = source !== null &&
      !!source.view && !!source.atmosphereParamsBuffer;
    this._pipeline = null;
    this.prepare();
  }

  /**
   * 接入 / 摘除局部光源 UBO（Scene.render 每帧传 `scene.localLightingEnabled` 对应的
   * buffer；同一引用零开销早退）。非空 → 管线切到含 `@group(3) @binding(8)` 的高级
   * 变体并把它并入组 3；null → 回到原变体（零回归）。
   * @param buffer `LocalLightManager.packUniformBuffer()` 的上传目标，size ≥ LOCAL_LIGHT_UBO_BYTES
   */
  setLocalLights(buffer: GPUBuffer | null): void {
    if (buffer === this._localLightBuffer) return;
    this._localLightBuffer = buffer;
    this._localLightActive = buffer !== null;
    this._pipeline = null;
    this.prepare();
  }

  /**
   * 接入 / 摘除 SSAO AO 纹理（Scene.render 每帧传 `SsaoPass.binding`）。
   * 工厂每帧返回新包装对象 → 除引用同一性外再按 view / sampler 资源身份判定
   * （资源未变时仅换壳不重建管线）。资源就绪 → 管线切到含 binding 9/10 的高级变体；
   * null → 原 16 变体（零回归）。
   */
  setSsaoSource(source: SsaoReceiverBinding | null): void {
    const prev = this._ssaoSource;
    if (source === prev) return;
    if (prev && source && prev.view === source.view && prev.sampler === source.sampler) {
      this._ssaoSource = source; // 资源身份未变 → 仅换壳
      return;
    }
    this._ssaoSource = source;
    this._ssaoActive = source !== null && !!source.view && !!source.sampler;
    this._pipeline = null;
    this.prepare();
  }

  /**
   * Track A：AerialParams UBO 每帧写（strength/distM 由 Scene.aerialPerspective
   * 驱动，sunDir 取当前源的归一化 ECEF）。未接 AP 时 no-op（零开销）。
   */
  writeAerialParams(strength: number, distM: number): void {
    const src = this._aerialSource;
    if (!this._aerialActive || !src) return;
    const data = new Float32Array(AERIAL_PARAMS_UBO_BYTES / 4); // 8 floats
    data[0] = strength; // @0 strength（0 = 恒旧 limb haze，零回归闸）
    data[1] = distM;    // @4 distM（米，参考雾距）
    const sd = src.sunDir;
    data[4] = sd[0]; data[5] = sd[1]; data[6] = sd[2]; // @16 sunDir vec3f
    this._context.writeBuffer(this._aerialUBO, 0, data);
  }

  /** Build or rebuild the render pipeline and bind groups. */
  prepare(): void {
    const device = this._context.device;

    // A1 CSSM：阴影开关 × HDR 开关 → 4 个 shader 变体；Track C 再与
    // 云影开关正交组合 → 8 变体；Track A AP 开关再正交 → 16 变体
    // （任一未就绪恒走原变体，逐字节零回归；选择逻辑单一来源
    // selectLightingShader，LightingShader 单测穷举 16 组合）。
    const src = this._shadowSource;
    const shadowReady = this._shadowActive &&
      src !== null && !!src.ubo && !!src.textureView && !!src.comparisonSampler;
    const cloud = this._cloudShadowSource;
    const cloudReady = this._cloudShadowActive &&
      cloud !== null && !!cloud.view && !!cloud.ubo && !!cloud.sampler;
    const aerial = this._aerialSource;
    const aerialReady = this._aerialActive &&
      aerial !== null && !!aerial.view && !!aerial.atmosphereParamsBuffer;
    // 高级光照（局部光 / SSAO）：任一就绪 → selectLightingShader 第 5 参按激活集合
    // 选高级变体（惰性构建）；都未就绪 → 传 false 走原 16 变体（逐字节零回归）。
    const localBuffer = this._localLightBuffer;
    const localReady = this._localLightActive && localBuffer !== null;
    const ssao = this._ssaoSource;
    const ssaoReady = this._ssaoActive && ssao !== null && !!ssao.view && !!ssao.sampler;
    const advancedActive = localReady || ssaoReady;
    // W1（材质与色彩改造）：线性 HDR 输出（hdr 且 toneMapping !== 'none'）与 PBR 像素（GGX + IBL）
    // 两个惰性开关 → selectLightingShader 第 6 参；都关 → 不传（原 16 + 48 变体逐字节零回归）。
    const linearOutput = this._hdr && this._hdrLinear;
    const pbrReady = this._pbrActive;
    const shaderCode = selectLightingShader(
      this._hdr, shadowReady, cloudReady, aerialReady,
      advancedActive ? { localLights: localReady, ssao: ssaoReady } : false,
      (linearOutput || pbrReady) ? { linear: linearOutput, pbr: pbrReady } : undefined);

    const shader = device.createShaderModule({
      code: shaderCode,
      label: 'LightingShader',
    });

    const bindGroupLayout0 = device.createBindGroupLayout({
      label: 'Lighting.BGL0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        // W2-F6 / W3 天气地表（WeatherSurfaceParams 32 B）：全部变体共有的组 0，缺省全 0 零回归。
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: WEATHER_SURFACE_UBO_BYTES } },
        // W3：G-Buffer 深度（只在天气激活分支里 textureLoad 重建相机相对位置 relW，供亚米级涟漪 / 溅水）。
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      ],
    });

    const bindGroupLayout1 = device.createBindGroupLayout({
      label: 'Lighting.BGL1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
        // 阴影接收端重建位置用的 G-Buffer 深度（wave3-shadow S3）：带 CSSM 的变体在接收模块
        // （SHADOW_RECEIVER_MODULE）里声明 @group(1) @binding(4) var gDepthShadow :
        // texture_depth_2d，用深度 + 像素中心射线重建相机相对的接收点。无阴影变体不声明
        // 该绑定——布局里多出的绑定合法（着色器没用到即可），组 1 布局与 bind group
        // 因此不随阴影开关分叉。
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        // W1 PBR 材质 / 自发光通道（GBufferPass 的 material / emissive RT，rgba8unorm）：BGL1 恒声明、
        // bind group 恒绑（基础变体不声明它们 → 合法多绑定，先例 binding 4）；只有 PBR 变体
        //（injectPbrCore）在片元里 textureLoad。
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    // 组 2 仅在阴影激活时存在（无阴影且无扩展组的管线保持 2 组，零回归；无阴影但
    // 着色器用到组 3 时由下方占位 BGL 占住索引 2）。
    let bindGroupLayout2: GPUBindGroupLayout | null = null;
    if (shadowReady && src) {
      bindGroupLayout2 = device.createBindGroupLayout({
        label: 'Lighting.BGL2',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          {
            binding: 1,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: 'depth', viewDimension: '2d-array', multisampled: false },
          },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
        ],
      });
    }

    // 组 3 扩展组（云影 binding 0-2 与/或 AP binding 4-7，按变体各自 ready
    // 组合 entries）：adapter maxBindGroups 普遍 4（本机实测 4，requestDevice
    // 的 Math.min(8, 4) 无法提升），云影+AP 分列两组的 5 组布局在
    // CreatePipelineLayout 即炸（2026-09-29 真机）——二者共享组 3。
    let bindGroupLayout3: GPUBindGroupLayout | null = null;
    {
      const G3 = LIGHTING_GROUP3_BINDINGS;
      const entries: GPUBindGroupLayoutEntry[] = [];
      if (cloudReady && cloud) {
        entries.push(
          { binding: G3.cloudUbo, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: G3.cloudTex, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: G3.cloudSampler, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        );
      }
      if (aerialReady && aerial) {
        entries.push(
          { binding: G3.aerialUbo, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
          { binding: G3.aerialTex, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: G3.aerialSampler, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: G3.aerialAtmoUbo, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
        );
      }
      // 高级光照：局部光 UBO（binding 8）与 SSAO 纹理 / 采样器（binding 9/10）——与云影 /
      // AP 共用组 3，entries 按「激活并集」构建，着色器声明（injectLocalLightCore /
      // injectSsaoCore）与之一一对应。
      if (localReady && localBuffer) {
        entries.push({
          binding: G3.localLightsUbo,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: LOCAL_LIGHT_UBO_BYTES },
        });
      }
      if (ssaoReady && ssao) {
        entries.push(
          { binding: G3.ssaoTex, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: G3.ssaoSampler, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        );
      }
      // W1 PBR：PbrParams UBO（binding 11，本 pass 所有）——与云影 / AP / 局部光 / SSAO 共用组 3
      if (pbrReady) {
        entries.push({
          binding: G3.pbrParamsUbo,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: PBR_PARAMS_UBO_BYTES },
        });
      }
      if (entries.length > 0) {
        bindGroupLayout3 = device.createBindGroupLayout({
          label: 'Lighting.BGL3',
          entries,
        });
      }
    }

    const bindGroupLayouts = [bindGroupLayout0, bindGroupLayout1];
    if (bindGroupLayout2) bindGroupLayouts.push(bindGroupLayout2);
    if (bindGroupLayout3) bindGroupLayouts.push(bindGroupLayout3);

    // 组 2 占位：着色器用到 group 3（云影 / AP 扩展段，或局部光 / SSAO 高级变体）而 CSSM
    // 阴影未开 → 显式布局里插一组空 BGL 占住索引 2（否则 group 3 落到索引 2，管线创建即
    // 炸、整帧作废）。着色器既不用组 2 也不用组 3（全关的缺省路径）时不插，保持 2 组零回归。
    this._placeholderShadowBound = false;
    if (!bindGroupLayout2 && bindGroupLayout3) {
      if (!this._placeholderShadowBGL) {
        this._placeholderShadowBGL = device.createBindGroupLayout({
          label: 'Lighting.BGL2Placeholder',
          entries: [],
        });
      }
      if (!this._placeholderShadowBindGroup) {
        this._placeholderShadowBindGroup = device.createBindGroup({
          label:  'Lighting.BG2Placeholder',
          layout: this._placeholderShadowBGL,
          entries: [],
        });
      }
      bindGroupLayouts.splice(2, 0, this._placeholderShadowBGL);
      this._placeholderShadowBound = true;
    }

    this._pipeline = device.createRenderPipeline({
      label:  'LightingPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts }),
      vertex:   { module: shader, entryPoint: 'vs_main' },
      fragment: {
        module:  shader,
        entryPoint: 'fs_main',
        targets: [{
          // T5 真 HDR：HDR 路径写 rgba16float 离屏 RT（构造参 = Scene 单一
          // 来源），LDR 路径写交换链 preferredFormat —— 与 Scene.render 的
          // setHdrOutput 每帧同步严格对应（开关切换即重建本管线）。
          format: this._hdr ? this._outputFormat : this._context.preferredFormat,
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    // Group 0: camera + lighting uniforms + weather surface (+ W3 G-Buffer depth for relW reconstruction)
    this._cameraBindGroup = this._createCameraBindGroup(bindGroupLayout0);
    this._gbufferBg0Dirty = false;

    // Group 1: G-Buffer textures
    const gb = this._gbufferPass.textures;
    this._gbufferBindGroup = device.createBindGroup({
      label:  'Lighting.BG1',
      layout: bindGroupLayout1,
      entries: [
        { binding: 0, resource: gb.albedoView },
        { binding: 1, resource: gb.normalView },
        { binding: 2, resource: gb.worldPosView },
        { binding: 3, resource: this._gbufferPass.sampler },
        // binding 4：阴影接收端重建位置用的深度（BGL1 恒声明，无阴影变体不读——多绑定合法）
        { binding: 4, resource: gb.depthView },
        // binding 5 / 6：W1 材质 / 自发光通道（BGL1 恒声明，只有 PBR 变体 textureLoad）
        { binding: 5, resource: gb.materialView },
        { binding: 6, resource: gb.emissiveView },
      ],
    });

    // Group 2: CSSM 级联阴影（uniform + depth 数组纹理 + comparison 采样器）。
    this._shadowBindGroup = null;
    if (shadowReady && src && bindGroupLayout2) {
      this._shadowBindGroup = device.createBindGroup({
        label:  'Lighting.BG2',
        layout: bindGroupLayout2,
        entries: [
          { binding: 0, resource: { buffer: src.ubo } },
          { binding: 1, resource: src.textureView },
          { binding: 2, resource: src.comparisonSampler },
        ],
      });
    }

    // Group 3: 云影 + AP + 局部光 + SSAO 扩展组（binding 与 BGL3 的 ready 并集完全
    // 相同的顺序装配；本 pass 自有 UBO/采样器，云 / 天空 / 局部光 / AO 资源为外部身份）。
    this._extBindGroup = null;
    if (bindGroupLayout3) {
      const G3 = LIGHTING_GROUP3_BINDINGS;
      const bgEntries: GPUBindGroupEntry[] = [];
      if (cloudReady && cloud) {
        bgEntries.push(
          { binding: G3.cloudUbo, resource: { buffer: cloud.ubo } },
          { binding: G3.cloudTex, resource: cloud.view },
          { binding: G3.cloudSampler, resource: cloud.sampler },
        );
      }
      if (aerialReady && aerial) {
        bgEntries.push(
          { binding: G3.aerialUbo, resource: { buffer: this._aerialUBO } },
          { binding: G3.aerialTex, resource: aerial.view },
          { binding: G3.aerialSampler, resource: this._aerialSampler },
          { binding: G3.aerialAtmoUbo, resource: { buffer: aerial.atmosphereParamsBuffer } },
        );
      }
      if (localReady && localBuffer) {
        bgEntries.push({ binding: G3.localLightsUbo, resource: { buffer: localBuffer } });
      }
      if (ssaoReady && ssao) {
        bgEntries.push(
          { binding: G3.ssaoTex, resource: ssao.view },
          { binding: G3.ssaoSampler, resource: ssao.sampler },
        );
      }
      // W1 PBR：PbrParams UBO（binding 11）
      if (pbrReady) {
        bgEntries.push({ binding: G3.pbrParamsUbo, resource: { buffer: this._pbrParamsUBO } });
      }
      if (bgEntries.length > 0) {
        this._extBindGroup = device.createBindGroup({
          label:  'Lighting.BG3',
          layout: bindGroupLayout3,
          entries: bgEntries,
        });
      }
    }
  }

  /**
   * Update camera uniform buffer.
   */
  updateCamera(camera: Camera): void {
    // W3：相机 16 m tile 锚点（f64 位置减去 tile 原点后落 f32 → tile 内局部坐标亚微米精度；
    // 必须每帧在去重 early-return 之前更新：相机移动时即使其他载荷未变，锚点也要跟上）。
    this._weatherAnchor = weatherTileAnchor(camera.position.x, camera.position.z);
    // 复用缓冲：writeCameraUniforms 只写固定下标（未用槽保持 0），与每次 new 的全零数组逐位一致。
    const data = this._cameraUboData;
    // Layout lives in src/renderer/CameraUniforms.ts (single source of truth).
    writeCameraUniforms(data, {
      viewMatrix:           camera.viewMatrix.values,
      projectionMatrix:     camera.projectionMatrix.values,
      viewProjectionMatrix: camera.viewProjectionMatrix.values,
      position:             camera.position,
      viewportWidth:        this._context.drawingBufferWidth,
      viewportHeight:       this._context.drawingBufferHeight,
      near:                 camera.frustum.near,
      far:                  camera.frustum.far,
    });

    // 逐位去重：与上次已上传载荷的 32 位位完全相同 → 跳过上传
    const bits = this._cameraUboBits;
    const uploaded = this._cameraUboUploaded;
    let dirty = true;
    if (uploaded) {
      dirty = false;
      for (let i = 0; i < bits.length; i++) {
        if (bits[i] !== uploaded[i]) { dirty = true; break; }
      }
    }
    if (!dirty) return;
    this._context.writeBuffer(this._cameraUniformBuffer, 0, data);
    (this._cameraUboUploaded ??= new Uint32Array(bits.length)).set(bits);
  }

  /**
   * Update lighting uniform buffer.
   */
  updateLights(lights: DirectionalLight[]): void {
    const count = Math.min(lights.length, MAX_LIGHTS);
    const LIGHT_FLOATS = 12; // 48 bytes / 4
    // 复用缓冲先清零：旧写法每次新建全零数组，上一帧多出的灯光槽不能残留。
    const data = this._lightingUboData;
    data.fill(0);

    for (let i = 0; i < count; i++) {
      const ld = lights[i].toFloat32Array();
      data.set(ld, i * LIGHT_FLOATS);
    }

    // lightCount (u32) at offset MAX_LIGHTS * LIGHT_FLOATS
    this._lightingUboCountView[0] = count;

    // 逐位去重（同 updateCamera）：灯光数量 / 方向 / 颜色未变 → 跳过上传
    const bits = this._lightingUboBits;
    const uploaded = this._lightingUboUploaded;
    let dirty = true;
    if (uploaded) {
      dirty = false;
      for (let i = 0; i < bits.length; i++) {
        if (bits[i] !== uploaded[i]) { dirty = true; break; }
      }
    }
    if (!dirty) return;
    this._context.writeBuffer(this._lightingUniformBuffer, 0, data);
    (this._lightingUboUploaded ??= new Uint32Array(bits.length)).set(bits);
  }

  /**
   * IPass: canvas resize.  GBufferPass recreates its textures first (Scene
   * drives passes in array order), so only the G-Buffer bind group needs
   * rebuilding against the new views.
   */
  resize(_width: number, _height: number): void {
    this._rebuildGBufferBindGroup();
    // W3：组 0 binding 3 也引用 G-Buffer 深度（旧视图随 resize 作废）。这里只打脏标记，
    // 等下次 execute 开头重建：resize 本身仍只新建 BG1（不破坏「resize 只重建 G-Buffer 组」的既有契约），
    // 且 resize 后若未再渲染就不做无用创建。
    if (this._pipeline) this._gbufferBg0Dirty = true;
  }

  /**
   * 组 0（相机 + 灯光 + 天气地表 + W3 G-Buffer 深度）。深度视图随 GBufferPass resize 变化，
   * 变化后由 execute 惰性重建（见 resize）。缺 depthView（仅测试桩）时不发 binding 3。
   */
  private _createCameraBindGroup(layout: GPUBindGroupLayout): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this._cameraUniformBuffer } },
      { binding: 1, resource: { buffer: this._lightingUniformBuffer } },
      // W2-F6 / W3 天气地表参数（组 0 binding 2，见 BGL0）
      { binding: 2, resource: { buffer: this._weatherSurfaceUBO } },
    ];
    const depthGb0 = this._gbufferPass.textures.depthView;
    if (depthGb0) entries.push({ binding: 3, resource: depthGb0 });
    return this._context.device.createBindGroup({
      label:  'Lighting.BG0',
      layout,
      entries,
    });
  }

  /**
   * Rebuild G-Buffer bind group (call after GBuffer resize).
   */
  private _rebuildGBufferBindGroup(): void {
    if (!this._pipeline) return;
    const device = this._context.device;
    const gb = this._gbufferPass.textures;
    const layout = this._pipeline.getBindGroupLayout(1);
    this._gbufferBindGroup = device.createBindGroup({
      label:  'Lighting.BG1',
      layout,
      entries: [
        { binding: 0, resource: gb.albedoView },
        { binding: 1, resource: gb.normalView },
        { binding: 2, resource: gb.worldPosView },
        { binding: 3, resource: this._gbufferPass.sampler },
        // binding 4 与 prepare 同：深度视图随 G-Buffer 一起重建，必须换成新纹理的视图
        { binding: 4, resource: gb.depthView },
        // binding 5 / 6 与 prepare 同：W1 材质 / 自发光通道视图
        { binding: 5, resource: gb.materialView },
        { binding: 6, resource: gb.emissiveView },
      ],
    });
  }

  /**
   * Execute the lighting pass, drawing a full-screen triangle.
   * (`_time` is unused — deferred shading is stateless per frame; the optional
   * parameter keeps the {@link IPass} signature satisfied.)
   */
  execute(encoder: GPUCommandEncoder, outputView: GPUTextureView, _time?: number): void {
    if (!this._pipeline || !this._cameraBindGroup || !this._gbufferBindGroup) {
      console.warn('LightingPass.execute: not prepared yet');
      return;
    }
    // 扩展组（云影 / AP / 局部光 / SSAO / W1 PBR 任一就绪）的着色器变体声明了 group 3：组 3 bind
    // group 缺失 = prepare 的 ready 并集与着色器不一致（内部不变量），显式跳过本帧并报警，
    // 不让整帧被级联作废。就绪条件与 prepare() 逐项一致（云影源非 null 但资源未齐时
    // prepare 走的是无组 3 的原变体，这里不得误判）。
    const cloudSrc = this._cloudShadowSource;
    const extGroupReady =
      (this._cloudShadowActive && cloudSrc !== null && !!cloudSrc.view && !!cloudSrc.ubo && !!cloudSrc.sampler) ||
      this._aerialActive || this._localLightActive || this._ssaoActive || this._pbrActive;
    if (extGroupReady && !this._extBindGroup) {
      console.warn('LightingPass.execute: extended group 3 active without bind group — frame skipped');
      return;
    }

    // W3：resize 后的首次 execute 用新 G-Buffer 深度视图重建组 0（只此一帧创建，之后零开销）。
    if (this._gbufferBg0Dirty && this._pipeline) {
      this._gbufferBg0Dirty = false;
      this._cameraBindGroup = this._createCameraBindGroup(this._pipeline.getBindGroupLayout(0));
    }
    // W3：天气地表激活期间每帧刷新 UBO（动画时间 + 相机 tile 锚点）；未激活（全 0）时零上传 → 零回归。
    if (this._weatherSurfaceActive() && !this._destroyed) this._writeWeatherSurface(this._nowSec());
    // HDR 路径背景更暗（(0,0,0.02,1)）：后续 bloom 阈值提取不被背景抬亮
    this._colorAttachment.view = outputView;
    this._colorAttachment.clearValue = this._hdr ? this._clearHdr : this._clearLdr;
    const pass = encoder.beginRenderPass(this._passDescriptor);

    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._cameraBindGroup);
    pass.setBindGroup(1, this._gbufferBindGroup);
    // A1 CSSM：阴影激活时补组 2（管线布局已含 BGL2）。阴影未开而着色器用到组 3 时补空占位
    // 组 2（管线布局里它占住索引 2，group 3 才落在 3）；全关的缺省路径不绑（零回归）。
    if (this._shadowActive && this._shadowBindGroup) {
      pass.setBindGroup(2, this._shadowBindGroup);
    } else if (this._placeholderShadowBound && this._placeholderShadowBindGroup) {
      pass.setBindGroup(2, this._placeholderShadowBindGroup);
    }
    // 组 3 扩展组：云影（binding 0-2）与/或 AP（binding 4-7）与/或局部光（8）/ SSAO
    //（9-10）合体 bind group（变体按 prepare 的同一 ready 并集选择，含任一段即有本组）。
    if (this._extBindGroup) {
      pass.setBindGroup(3, this._extBindGroup);
    }
    pass.draw(3); // full-screen triangle
    pass.end();
  }

  destroy(): void {
    this._destroyed = true;
    this._cameraUniformBuffer.destroy();
    this._lightingUniformBuffer.destroy();
    this._aerialUBO.destroy();
    this._pbrParamsUBO.destroy();
    this._weatherSurfaceUBO.destroy();
  }
}

export default LightingPass;
