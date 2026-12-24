import { Context } from '../renderer/Context';
import { Camera } from './Camera';
import { Globe } from './Globe';
import { DirectionalLight } from './DirectionalLight';
import { GBufferPass } from './passes/GBufferPass';
import { LightingPass } from './passes/LightingPass';
import { TransparentPass } from './passes/TransparentPass';
import { BackgroundPass } from './passes/BackgroundPass';
import { SplatPass } from './passes/SplatPass';
import { SplatCollection } from '../splats/SplatCollection';
import { PointCloudPass } from './passes/PointCloudPass';
import { PointCloudCollection } from './PointCloudCollection';
import { VegetationPass } from './passes/VegetationPass';
import type { ForestScene } from '../effect/ForestScene';
import { Color } from '../math/Color';
import {
  Primitive,
  PrimitiveCollection,
  buildGlobePipeline,
  buildOpaquePipeline,
  buildTerrainPipelines,
  buildUnlitPipeline,
} from './Primitive';
import { PickPass } from '../picking/PickPass';
import type { PickPassDeps, PickResult } from '../picking/PickPass';
import { OverlayPass } from './passes/OverlayPass';
import type { IPass } from './passes/IPass';
import type { TerrainTileBounds } from '../terrain/TerrainLayer';
import { EntityVisualizer } from './EntityVisualizer';
import { EntityCollection } from '../dataSource/EntityCollection';
import { EffectManager } from '../effect/EffectManager';
import { PostProcessManager } from '../postprocessing/PostProcessManager';
import { RenderTexture } from '../renderer/RenderTexture';
import {
  CAMERA_UBO_SIZE,
  buildCameraRtcTail,
  createCameraRtcTailScratch,
  writeCameraUniforms,
  type CameraRtcTailScratch,
} from '../renderer/CameraUniforms';
import type { CameraJitter } from '../renderer/CameraUniforms';
import { ShadowMap } from '../shadow/ShadowMap';
import type { CloudShadowReceiverBinding, AerialReceiverBinding } from './passes/LightingPass';
import { LocalLightManager, LOCAL_LIGHT_UBO_BYTES, LOCAL_LIGHT_UBO_FLOATS } from './LocalLight';
import { SsaoPass, createDefaultSsaoSettings, type SsaoSettings } from './passes/SsaoPass';
import type { SseScaledSource } from './SseScaledSource';
import { AutoQualityRuntime } from './AutoQualityRuntime';
import { SceneReadiness } from '../core/SceneReadiness';
import type {
  SceneReadyOptions,
  SceneReadyResult,
  SceneReadinessSnapshot,
} from '../core/SceneReadiness';
import { SceneDiagnostics } from '../core/SceneDiagnostics';
import type { SceneDiagnosticsSnapshot } from '../core/SceneDiagnostics';
import { TaaController } from './TaaController';
import { TAAPass } from './passes/TAAPass';
import { GpuFrameTimer } from '../renderer/GpuFrameTimer';
import type { Clock } from '../core/Clock';

/**
 * GPU 帧计时（ViewerOptions.gpuTiming）常量：
 * - RING_SLOTS = 256：每槽同时最多一个在途 mapAsync（回读延迟通常几 ms）；基准无头 Chrome 加
 *   `--disable-frame-rate-limit --disable-gpu-vsync` 后帧间隔可低至 0.1–0.3 ms，槽位少时在途
 *   readback 会把环绕回（`_mapped[slot]` 长期在飞 → `endFrame` 跳过拷贝 → 样本被饿死：4 槽实测
 *   1033 帧只回来 4 个，64 槽仍被吞掉 ~80% 只剩 N≈46–55 < minValidSamples），故按最坏
 *   0.1 ms/帧 × 十数 ms 回读延迟取 256 槽（resolve 缓冲 256 B × 256 = 64 KB、querySet 512 个
 *   时间戳、256 × 16 B staging，均在 WebGPU 限制内、无害）。autoQuality 仍用 GpuFrameTimer
 *   默认 4 槽，不受影响。
 * - MAX_SAMPLES = 4096：公开样本上限（超出丢最旧）。
 * - MAX_PENDING = 1024：seq → cpuMs 配对表上限（正常 ≤ 环槽数 256；仅 readback 停用时兜底淘汰）。
 * - STRIDE（gpuTimingStride，Scene 构造选项）：每 stride 个渲染帧才编码一次括号、发起一次 mapAsync
 *   （主线程挤压降到 1/stride）；采样帧 seq 是 stride 的倍数，同一槽的复用间隔仍是 256 帧（壁钟余量
 *   不随 stride 变小）。缺省 1 = 逐渲染帧（第四波起基准页也全用 1：GPU 背压门控 + 保持帧下回读不再饿死；
 *   第三波 points-1m 曾用 4 对抗无门控时的回读饿死）。
 */
const GPU_TIMING_RING_SLOTS = 256;
const GPU_TIMING_MAX_SAMPLES = 4096;
const GPU_TIMING_MAX_PENDING = 1024;

/**
 * `gpuTimingStride` 的唯一校验规则（`ViewerOptions.gpuTimingStride` 与 `Scene` 构造选项共用）：
 * - `undefined` → `1`（缺省 = 逐帧采样，命令流与引入 stride 之前逐字节相同）；
 * - 正整数 → 原样返回；
 * - 其余（`0` / 负数 / 小数 / `NaN` / `±Infinity` / 非数字）→ 抛 `RangeError`（先校验后写入，
 *   调用方不得在抛错前改动任何状态）。
 */
export function resolveGpuTimingStride(stride: number | undefined): number {
  if (stride === undefined) return 1;
  if (!Number.isInteger(stride) || stride < 1) {
    throw new RangeError(`gpuTimingStride 须为正整数，收到 ${String(stride)}`);
  }
  return stride;
}

/**
 * PBR 渲染配置（{@link Scene.pbr}，设计 §4）。
 * - `enabled`：总开关（缺省 true）。false 时即使场景里有 `shadingModel:'pbr'` 的模型也不
 *   激活 PBR 着色变体（退回 legacy 着色）。
 * - `iblScale`：解析 IBL 环境光强度乘子（缺省 1；0 = 关闭间接光，便于 A/B 标定）。
 * - `derivativeTbn`：屏幕空间导数 TBN 兜底（W1 预留常量 false——接缝 / 镜像 UV 有伪影）。
 */
export interface PbrConfig {
  enabled: boolean;
  iblScale: number;
  derivativeTbn: boolean;
}

/**
 * `Scene.recover()` / `Viewer.recover()` 的恢复报告。
 *
 * - `recovered`：已自动恢复（CPU 真值保留、GPU 资源重建）的类别名，可能取值：
 *   `'camera'`、`'lights'`、`'globe'`、`'imagery'`（存在影像层）、`'terrain'`（挂有地形层）、
 *   `'entities'`（存在实体，EntityVisualizer 重建、glTF 重新异步加载）、`'localLights'`、
 *   `'shadow'`（丢失前已开启）、`'taa'`（丢失前已开启）、`'ssao'`（丢失前已开启）、
 *   `'autoQuality'`（丢失前已开启）、`'gpuTiming'`（ViewerOptions.gpuTiming）。
 * - `needsRemount`：**不自动恢复**、页面须在 `Viewer.onRecover` 里用自有 CPU 数据 / URL 重挂的
 *   类别名：`'primitives'`（页面加入 `scene.primitives` 的 opaque / transparent 图元，含
 *   `Tileset3D` 挂入的）、`'splats'`（`scene.splats` 里的模型）、`'pointClouds'`、`'effects'`、
 *   `'tilesets'`（登记进 `scene.registerLodSource` 的瓦片集 / OSGB）、`'shadowCasters'`
 *   （`scene.shadow.addCaster()` 注册的投射体——旧图元缓冲已失效，须对重建的图元重新注册）、
 *   `'postProcess'`（`scene.postProcess` 已开启的配置）、`'pickPass'`（`PickPass.register()` 手动注册项）。
 *
 * 另有两类页面级接线 **保留但不自动重指 / 重注册**（不计入 `needsRemount`）：`scene.cloudShadowSource` /
 * `scene.aerialSource` 是工厂回调，恢复后仍指向丢失前的生产者——页面须在 `Viewer.onRecover` 里把它们
 * 重新指向重建后的生产者（CloudLayer / AtmosphereSky 等特效实例随 `'effects'` 重挂）；常驻
 * `scene.frameHooks`（`addFrameHook` 注册）数组本身保留，但闭包里的旧设备资源已失效——页面须移除旧钩子
 * 并按重建后的资源重新注册。
 */
export interface RecoverReport {
  recovered: string[];
  needsRemount: string[];
}

/** {@link Viewer.recover} 的返回值：永不 reject；失败时带回原始错误对象。 */
export type RecoverResult = { ok: true; report: RecoverReport } | { ok: false; error: unknown };

/** `Scene.recover()` 释放前快照 + 待重试记录（见 `Scene._recoverPending`）。 */
interface SceneRecoverSnapshot {
  shadowWasEnabled: boolean;
  taaWasEnabled: boolean;
  ssaoWasEnabled: boolean;
  autoQualityWasEnabled: boolean;
  localLightsPresent: boolean;
  hadImagery: boolean;
  hadTerrain: boolean;
  hadEntities: boolean;
  needsRemount: string[];
}

/** `needsRemount` 的稳定输出顺序（报告可被测试逐项断言）。 */
const RECOVER_REMOUNT_ORDER = [
  'primitives', 'splats', 'pointClouds', 'effects', 'tilesets', 'shadowCasters', 'postProcess', 'pickPass',
] as const;

/**
 * 带「手动注册计数」的 PickPass（Scene 内部用）：`PickPass.register()` 的图元不在场景图里，
 * PickPass 随 GPU 释放一起销毁后不会自动回来——`Scene.recover` 据此把
 * `report.needsRemount` 里的 `'pickPass'` 报出来。
 */
class ScenePickPass extends PickPass {
  private readonly _manual = new Set<Primitive>();
  get manualRegistrationCount(): number { return this._manual.size; }
  register(primitive: Primitive): number {
    this._manual.add(primitive);
    return super.register(primitive);
  }
  unregister(primitive: Primitive): void {
    this._manual.delete(primitive);
    super.unregister(primitive);
  }
}

/**
 * Scene - Orchestrates all rendering passes.
 *
 * Rendering pipeline (render() walks the {@link IPass} array in order):
 *  1. GBufferPass     → writes albedo / normal / worldPos for all opaque prims
 *  2. LightingPass    → reads G-Buffer, outputs lit opaque scene
 *     BackgroundPass  → paints scene.backgroundColor on pixels with no geometry
 *                      (depth == clear value); skipped entirely when the color is black
 *     SplatPass       → 3D Gaussian splats (between Background and Overlay; empty
 *                      collection = zero commands)
 *     PointCloudPass  → 3D Tiles pnts point clouds (after Splat, before Overlay; depth
 *                      read-only against G-Buffer; empty collection = zero commands)
 *  3. OverlayPass     → entity billboards (before transparent so WBOIT blends
 *     over the billboards)
 *  4. TransparentPass → WBOIT accumulation + composite over the opaque result
 *  5. Effect passes   → EffectManager executes IPass effects (additive/emissive
 *     overlays, drawn last so they are not overwritten)
 */
export class Scene {
  readonly camera: Camera;
  readonly globe: Globe;
  readonly primitives: PrimitiveCollection;
  /** 3D 高斯泼溅模型集合（SplatPass 每帧读 visible()；模型经 SplatModel 构造时自动加入）。 */
  readonly splats: SplatCollection = new SplatCollection();
  /**
   * 点云批次集合（3D Tiles pnts；PointCloudPass 每帧按 show + 视锥剔除绘制，插在
   * SplatPass 之后、Overlay 之前）。空集合时 pass 零命令、零 GPU 资源分配。
   */
  readonly pointClouds: PointCloudCollection = new PointCloudCollection();

  /** 特效统一挂载点（T3.1）：Transparent composite 之后逐个 execute。 */
  readonly effects: EffectManager = new EffectManager();

  /**
   * P2 独立后处理管线（Bloom/LensFlare/HDR ToneMapping）。
   * 惰性创建（首次访问时 device 已就绪）。enabled=false（默认）时
   * render() 走旧 swapChain 直渲路径，本对象不被触碰。
   */
  get postProcess(): PostProcessManager {
    if (!this._postProcess) {
      this._postProcess = new PostProcessManager(
        this._context.device,
        this._context.preferredFormat,
        this._width,
        this._height,
      );
    }
    return this._postProcess;
  }

  /**
   * Entities in the scene.  Polygon/polyline visuals are rendered as
   * primitives (via `EntityVisualizer`); point/label billboards are
   * drawn in screen space by the overlay pass.
   */
  readonly entities: EntityCollection = new EntityCollection();

  /**
   * 帧前更新回调（W3 glTF 节点动画等逐帧推进）：`render()` 在 `updateDynamicEntities` 之后、任何 pass
   * 消费场景状态之前按注册顺序调用；重复注册去重；`destroy()` 清空。
   */
  readonly preFrameUpdaters: Array<(timeSec: number) => void> = [];
  addPreFrameUpdater(fn: (timeSec: number) => void): void {
    if (!this.preFrameUpdaters.includes(fn)) this.preFrameUpdaters.push(fn);
  }
  removePreFrameUpdater(fn: (timeSec: number) => void): void {
    const i = this.preFrameUpdaters.indexOf(fn);
    if (i >= 0) this.preFrameUpdaters.splice(i, 1);
  }

  /**
   * Optional simulation clock for time-dependent Entity content (W3).
   *
   * `null` (default) = not bound: `resolveProperty` receives `undefined`
   * everywhere and time-aware consumers (`CallbackProperty`, `OverlayPass`)
   * keep their pre-W3 contract (no time / numeric seconds) — existing scenes
   * are bit-for-bit unchanged. Assign `viewer.scene.clock = viewer.clock` to
   * evaluate `SampledProperty`s, `entity.availability` and time-aware
   * callbacks with a `JulianDate`.
   */
  clock: Clock | null = null;

  /** Directional lights in the scene (max 8). */
  readonly lights: DirectionalLight[] = [];

  /**
   * A1 CSSM 级联阴影管理器。默认 `enabled = false`（全链路零开销、零回归）。
   * 开启：`scene.shadow.enabled = true` 后用 `scene.shadow.addCaster(primitive)`
   * 注册投射体（Primitive 系）。深度 pass 在 Lighting 之前同 encoder 执行，
   * LightingPass 以组 2 采样级联阴影图。
   */
  readonly shadow: ShadowMap;

  /**
   * Track C 云影代理挂点（工厂模式，仿 OceanFFTWater.bindSceneHistory 的
   * 惰性求值理由——CloudLayer prepare 前 cloudShadowSource getter 为 null）。
   * 示例接线：`scene.cloudShadowSource = () => clouds.cloudShadowSource`。
   * render() 每帧求值后喂 LightingPass（同引用零开销早退内置）；null = 无云影
   * （原 4 变体管线，零回归）。
   */
  cloudShadowSource: (() => CloudShadowReceiverBinding | null) | null = null;

  /**
   * Track A 大气透视代理挂点（工厂模式，同 cloudShadowSource —— AtmosphereSky
   * prepare 前 skyViewTexture / atmosphereParamsBuffer getter 为 null）。
   * 示例接线（getter 身份稳定，工厂每帧返回新包装对象亦不触发管线重建）：
   * ```js
   * scene.aerialSource = () => {
   *   const v = sky.skyViewTexture, b = sky.atmosphereParamsBuffer;
   *   return v && b ? { view: v, atmosphereParamsBuffer: b, sunDir: sky.sunDirection } : null;
   * };
   * ```
   * render() 每帧求值后喂 LightingPass（组 4）；null = 无 AP（原 8 变体管线，
   * 零回归）。
   */
  aerialSource: (() => AerialReceiverBinding | null) | null = null;

  /**
   * Track A 大气透视场景参数（LightingPass 每帧写 AerialParams UBO：
   * strength = 雾强度权重，0 可作运行时零回归闸；distM = 参考雾距，米）。
   */
  aerialPerspective: { strength: number; distM: number } = { strength: 0.6, distM: 25000 };

  /**
   * 场景背景色（F 清单包 D，2026-12-06）：**没有任何几何的像素**（地平线以上的天空）
   * 填充的颜色，经 {@link BackgroundPass} 在光照之后、半透明合成之前画上去。
   *
   * 颜色域：sRGB **显示色**（与 `Color.fromCssColorString` / 实体材质颜色同口径）。
   * postProcess 关 → 原样写入交换链；postProcess 开 → pass 内转线性写入 rgba16float 场景
   * RT，再由后处理色调映射（缺省 ACES）+ gamma 压回显示域。alpha = 覆盖度（1 完全替换
   * 光照 pass 的清屏色，0 保留）。
   *
   * 缺省 `{0,0,0,1}` 黑 = **关闭**：RGB 全 0 时 pass 不编码任何命令，画面与引入前逐字节
   * 一致。可原地修改（`scene.backgroundColor.red = …`）或整体替换。
   */
  backgroundColor: Color = new Color(0, 0, 0, 1);

  /**
   * 局部光源管理器（点 / 聚光 / 矩形面 + 半球光；惰性创建，访问不碰 GPU）。
   * 配合 {@link localLightingEnabled} 使用：开启后 render 每帧 `packUniformBuffer`
   * 上传（脏时）并以组 3 binding 8 喂 LightingPass。
   *
   * 单位约定：光源 position / range / width / height 一律为**归一化 ECEF**
   * （米 ÷ `Camera.EARTH_SCALE` = 6378137，与引擎世界空间一致；
   * `Cartesian3.fromDegreesNormalized(lon, lat, heightM)` 即得）。
   */
  get localLights(): LocalLightManager {
    if (!this._localLights) this._localLights = new LocalLightManager();
    return this._localLights;
  }

  /**
   * 局部光照总开关（默认 false = 零回归：不建 buffer、不换管线变体、着色器逐字节不变）。
   * `true` 时惰性创建 `LOCAL_LIGHT_UBO_BYTES` 的 uniform buffer，打包结果与上次上传
   * 不同（脏）才 writeBuffer。
   */
  localLightingEnabled = false;

  /**
   * SSAO（屏幕空间环境光遮蔽）配置。`enabled` 默认 false（零回归：不建 pass、LightingPass
   * 走原变体）；`radius` / `bias` 为米，`intensity` 0–4，`preview` = 光照 pass 直接输出
   * AO 灰度。AO 只乘环境光项（方向光 ambient + 半球光），不衰减太阳直射。
   */
  readonly ssao: SsaoSettings = createDefaultSsaoSettings();

  /**
   * PBR 渲染配置（G-Buffer 材质通道 + GGX + 解析 IBL）。缺省 `enabled: true`，但只在场景
   * 里存在 PBR 图元（`primitives.hasPbr`，即 `Model.fromGltfAsync({ shadingModel: 'pbr' })`）
   * 时才激活着色器变体——无 PBR 图元的页面着色器文本与像素逐字节不变（零回归）。
   * `render()` 每帧把 `primitives.hasPbr && pbr.enabled` 与 `pbr.iblScale` 同步给 LightingPass。
   */
  readonly pbr: PbrConfig = { enabled: true, iblScale: 1, derivativeTbn: false };

  /**
   * TAA（时域抗锯齿）配置与状态机（第 ② 波；惰性创建 = 纯 CPU 对象，不碰 GPU）。
   * 缺省 `enabled = false`：不建任何 TAA 资源、不抖动相机、命令流与引入前逐条相同。
   * 开启后 `render()` 走 TAA 分支（Overlay 延后到 resolve 之后、特效按 scene/post 分层）。
   */
  get taa(): TaaController {
    if (!this._taa) this._taa = new TaaController();
    return this._taa;
  }

  /** TAA 控制器实例（{@link taa} 惰性创建；destroy() 后为 null）。 */
  private _taa: TaaController | null = null;
  /** TAA resolve pass（首次 `taa.enabled` 的时域帧惰性创建；destroy() 释放）。 */
  private _taaPassInstance: TAAPass | null = null;
  /** `TaaParams` UBO 的 CPU 打包复用缓冲（64 × f32 = 256 B）。 */
  private _taaParams: Float32Array<ArrayBuffer> | null = null;
  /**
   * 上次看到的 `globe.contentVersion`（-1 = 还没看过，首个 TAA 帧必通知一次）：变了就
   * `taa.notifyContentChange()`，见 render() 里 globe.update 之后。
   */
  private _taaContentVersion = -1;

  /**
   * Toggles per-primitive frustum culling (G-Buffer opaque loop, transparent
   * loop and the pick view). On by default; disable for debugging.
   */
  debugFrustumCulling: boolean = true;

  /**
   * Per-frame hooks invoked with the shared command encoder after all scene
   * render passes and before submit.  Effects (e.g. particle systems) use
   * these to append their own compute and render passes to the same command
   * buffer as the rest of the frame.
   */
  readonly frameHooks: Array<
    (encoder: GPUCommandEncoder, swapChainView: GPUTextureView) => void
  > = [];

  private _context: Context;
  // GPU resources are created lazily in initialize(), after context.initialize().
  private _postProcess: PostProcessManager | null = null;
  /**
   * T5 真 HDR：场景颜色 RT 格式单一来源。postProcess.enabled 时整条渲染链
   * （Lighting / Overlay / Transparent composite + 特效）都写 rgba16float
   * （FP16 可混合格式，WBOIT 累积加法混合合法；HDR 范围交由后处理
   * ToneMapping 压回交换链 LDR）。关闭后处理时各 pass 仍写交换链
   * （preferredFormat）——目标格式经各 pass 的 setTargetFormat /
   * setHdrOutput 逐帧同步，旧 LDR 路径零回归。
   */
  private readonly _sceneColorFormat: GPUTextureFormat = 'rgba16float';
  /**
   * 场景离屏颜色 RT（postProcess.enabled 时作为 pass 循环的输出目标）。
   * 格式 = {@link _sceneColorFormat}（rgba16float，真 HDR）；创建与
   * resize 重建（RenderTexture.ensure 内部）均走该单一来源。
   */
  private _sceneColorRT: RenderTexture | null = null;
  // ── 保持帧（Viewer GPU 背压门控；默认关闭 = 零纹理、零命令）──────────────────────
  /** 是否在每次 render() 末尾把交换链成品拷进保持帧纹理（Viewer 首次发现 GPU 在途跨 rAF 时开启）。 */
  private _retainPresentFrame = false;
  /** 保持帧纹理（与画布后备缓冲同尺寸、同交换链格式；COPY_DST | COPY_SRC）；null = 未建 / 已释放。 */
  private _heldPresentTexture: GPUTexture | null = null;
  private _heldPresentW = 0;
  private _heldPresentH = 0;
  /**
   * 保持帧路径出过错（纹理创建失败 / 拷贝被校验拒绝，例如页面自行 reconfigure 画布时没带
   * COPY_SRC）→ 停用并只告警一次；之后 retain / present 都是 no-op。
   */
  private _heldPresentBroken = false;
  /**
   * B1 折射用场景颜色历史：postProcess.enabled 时每帧把 _sceneColorRT
   * copyTexture 进来（effects.execute 之前入队 → 特效采样到的是无特效的
   * 底层场景色）。格式 = _sceneColorFormat（与 _sceneColorRT 一致
   * ——copyTextureToTexture 要求源/目标同格式）。postProcess 未开启时
   * 保持 null（折射安全降级）。
   * usage = RENDER_ATTACHMENT|TEXTURE_BINDING|COPY_DST（RenderTexture 固定
   * 前两项，extraUsage 传 COPY_DST）。
   */
  private _sceneColorHistory: RenderTexture | null = null;
  private _gbufferPass: GBufferPass | null = null;
  private _lightingPass: LightingPass | null = null;
  private _transparentPass: TransparentPass | null = null;
  /** 背景色 pass（{@link backgroundColor}；缺省黑时 execute 早退，不分配任何 GPU 资源）。 */
  private _backgroundPass: BackgroundPass | null = null;
  /** 3D 高斯泼溅 pass（Background 之后、Overlay 之前；空集合时 execute 零命令）。 */
  private _splatPass: SplatPass | null = null;
  /** 点云 pass（Splat 之后、Overlay 之前；空集合时 execute 零命令、不建资源）。 */
  private _pointCloudPass: PointCloudPass | null = null;
  /**
   * 植被 pass（森林替身图集步进；Background 之后、Splat 之前）。**懒创建**：只有页面调用
   * {@link setVegetation} 才建并插进 `_renderPasses`——不调用的页面仍是原 7 个 pass，命令流不变。
   */
  private _vegetationPass: VegetationPass | null = null;
  /** 待挂 / 已挂的森林数据源（`setVegetation` 存源；GPU 资源释放时置 null）。 */
  private _forest: ForestScene | null = null;

  /**
   * Frame pipeline: render()/resize()/destroy() walk this array in order
   * (gbuffer → lighting → [background] → [splat] → [pointCloud] → overlay → transparent).  Populated in initialize().
   */
  private _renderPasses: IPass[] = [];

  private _opaquePipeline: GPURenderPipeline | null = null;
  private _unlitPipeline: GPURenderPipeline | null = null;
  /** 地球表面专用 G-Buffer 管线（fs_globe 地表标记；enableLighting=true 时瓦片/底座走它）。 */
  private _globePipeline: GPURenderPipeline | null = null;
  private _cameraUniformBuffer: GPUBuffer | null = null;
  private _cameraBindGroup: GPUBindGroup | null = null;
  /**
   * 相机 UBO 每帧打包的复用缓冲（84 × f32）、它的 u32 位视图，以及上次**已上传**载荷的
   * 位快照（null = 缓冲新建 / 释放后尚未上传过 → 下一帧必写）。打包后逐 32 位比对，
   * 完全相同才跳过 `writeBuffer`（静止相机下每帧省一次 336 B 上传）；任何字段变化都上传。
   * 布局 / 打包顺序 / fround 时机与每次新建数组的旧写法完全相同，上传字节逐位一致。
   */
  private readonly _cameraUboData: Float32Array<ArrayBuffer> = new Float32Array(CAMERA_UBO_SIZE / 4);
  private readonly _cameraUboBits: Uint32Array<ArrayBuffer> = new Uint32Array(
    this._cameraUboData.buffer, this._cameraUboData.byteOffset, CAMERA_UBO_SIZE / 4);
  private _cameraUboUploaded: Uint32Array<ArrayBuffer> | null = null;
  /** `buildCameraRtcTail` 的就地重填壳（Scene 自持一份，不与 TransparentPass 共享）。 */
  private readonly _cameraRtcTail: CameraRtcTailScratch = createCameraRtcTailScratch();
  /** 传给 `shadow.execute` 的惰性管线 getter（每帧同一个函数对象，不再新建闭包）。 */
  private readonly _opaquePipelineGetter = (): GPURenderPipeline | null => this.getOpaquePipeline();

  /** GPU picking (lazily created on the first {@link pick} call). */
  private _pickPass: PickPass | null = null;

  /** Screen-space entity billboards (points, labels). */
  private _overlayPass: OverlayPass | null = null;
  private _entityVisualizer: EntityVisualizer | null = null;
  /** P2-5：动态实体推进的去重时间戳（updateDynamicEntities 幂等）。 */
  private _lastDynamicTime = -1;
  /** P2-5：Viewer RenderScheduler 挂接的 requestRender 钩子。 */
  private _requestRenderHook: (() => void) | null = null;

  /**
   * LOD 源注册表（自动画质用）：页面自建的 3D Tiles / OSGB 瓦片集构造时登记、销毁时
   * 注销，全局 SSE 缩放系数经本表统一分发。用 Set：重复登记 / 注销天然幂等。
   */
  private readonly _lodSources = new Set<SseScaledSource>();

  /**
   * 自动画质运行时（缺省关闭 = 零回归：不建 GPU 对象、render() 不编码时间戳、renderScale 恒 1）。
   * 显示循环经 armDisplayFrame() 点名的那一次 render() 才计时；页面经 scene.autoQuality.* 开关与调参。
   */
  readonly autoQuality: AutoQualityRuntime;

  /**
   * GPU 帧计时 opt-in（`ViewerOptions.gpuTiming`；缺省 false = 零回归：不建 GpuFrameTimer、
   * 不编码时间戳命令）。与 `autoQuality` 的计时路径互不共用（后者超预算会降画质）。
   */
  private readonly _gpuTiming: boolean;
  /**
   * GPU 时间戳 stride 采样（`ViewerOptions.gpuTimingStride`，正整数，缺省 1 = 逐帧）：只有
   * `_gpuTimingSeq % stride === 0` 的帧才编码时间戳括号并把 cpuMs 记入 `_gpuPendingCpu`；
   * 非采样帧 gpuSeq = -1（零命令、零 mapAsync）。`_gpuTimingSeq` 仍逐帧自增（seq = 帧序号）。
   */
  private readonly _gpuTimingStride: number;
  /** 帧计时器：initialize() 时创建；适配器不支持 timestamp-query 时 supported=false（方法全 no-op）。 */
  private _gpuTimer: GpuFrameTimer | null = null;
  /**
   * gpuTiming 帧序号（gpuTiming 可用时每次 render() +1，**含 stride 非采样帧**：seq = 帧序号，
   * 基准页用它界定采样窗）。只有 seq 是 stride 倍数的帧会出现在 `_gpuPendingCpu` / 样本里。
   */
  private _gpuTimingSeq = 0;
  /** seq → 该帧 `Scene.render()` 同步耗时（等 readback 到账后配对成样本）。 */
  private readonly _gpuPendingCpu = new Map<number, number>();
  /** 公开样本（上限 GPU_TIMING_MAX_SAMPLES，超出丢最旧；`{ seq, gpuMs, cpuMs }`）。 */
  private readonly _gpuFrameSamples: Array<{ seq: number; gpuMs: number; cpuMs: number }> = [];

  /** 局部光源管理器（{@link localLights} 惰性创建；默认关闭的页面永不创建）。 */
  private _localLights: LocalLightManager | null = null;
  /** 局部光 UBO（localLightingEnabled 首次为 true 时创建，size = LOCAL_LIGHT_UBO_BYTES）。 */
  private _localLightBuffer: GPUBuffer | null = null;
  /** 打包复用缓冲与上次上传快照（逐浮点比对判脏，关闭时不分配）。 */
  private _localLightPack: Float32Array<ArrayBuffer> | null = null;
  private _localLightUploaded: Float32Array<ArrayBuffer> | null = null;
  /** SSAO pass（scene.ssao.enabled 首次为 true 时创建；默认关闭不分配任何资源）。 */
  private _ssaoPass: SsaoPass | null = null;

  private _prepared = false;
  /**
   * `recover()` 的释放前快照 + 待重试状态（W3 审查 V1 / V2）：`_releaseGpu(true)` 之后 `initialize()`
   * 失败时保留；再次 `recover()` 跳过 `_prepared` 守卫、不重复快照（释放后的开关已不能反映丢失前状态），
   * 只重新 `initialize()`。成功 / `destroy()` 清空。
   */
  private _recoverPending: SceneRecoverSnapshot | null = null;
  private _initPromise: Promise<void> | null = null;
  private _width  = 1;
  private _height = 1;
  /** 已提交的渲染帧总数（render() 末尾 +1，含 `temporal:false` 的传感器帧）。 */
  private _framesRendered = 0;
  /** 已销毁（就绪信号的即时返回依据；destroy() 首行置位）。 */
  private _destroyed = false;
  /** 场景就绪信号（`scene.whenReady()` / `scene.readiness`；构造末尾接线）。 */
  private readonly _readiness: SceneReadiness;
  /** 销毁诊断采集器（纯 CPU 只读采样；`getDiagnostics()` 的唯一实现）。 */
  private readonly _diagnostics: SceneDiagnostics;

  /**
   * @param options.gpuTiming 性能基准 GPU 帧计时（缺省 false）：true 时在 initialize() 建
   *   `GpuFrameTimer`，每帧编码起止时间戳并把 `{ seq, gpuMs, cpuMs }` 推入
   *   `gpuFrameSamples`。
   * @param options.gpuTimingStride GPU 时间戳采样步长（正整数，缺省 1 = 逐帧）：只有帧序号
   *   `seq % stride === 0` 的帧编码时间戳括号 / 回读 / 入样本，非采样帧零命令、零 mapAsync。
   *   非正整数在构造时抛 `RangeError`（此时本对象尚未改动任何状态）。
   */
  constructor(context: Context, options: { gpuTiming?: boolean; gpuTimingStride?: number } = {}) {
    this._context = context;
    this._gpuTiming = options?.gpuTiming === true;
    this._gpuTimingStride = resolveGpuTimingStride(options?.gpuTimingStride);

    // None of these touch context.device — safe to call before initialize().
    this.shadow = new ShadowMap(context);
    this.camera     = new Camera();
    this.globe      = new Globe(context);
    // Terrain-aware picking: pickGlobe snaps hits via globe.terrainLayer.
    this.camera.globe = this.globe;
    this.primitives = new PrimitiveCollection();

    // Default sun light
    this.lights.push(new DirectionalLight({
      direction:        [0.5, -0.3, -0.8],
      color:            [1.0, 0.98, 0.9],
      intensity:        1.2,

      ambientIntensity: 0.08,
    }));
    // 自动画质运行时：只记引用、不碰 context.device（同上，可在 initialize() 前构造）。
    // lodSources 直接给注册表本身——Set 身份不变（destroy 的 clear() 之后仍是同一个对象）。
    this.autoQuality = new AutoQualityRuntime(context, {
      globe: this.globe,
      shadow: this.shadow,
      lodSources: this._lodSources,
      canvas: context.canvas,
      requestRender: () => this.requestRender(),
    });

    // 就绪信号接线：只读计数 / 快照 + 泵帧钩子。构造期不碰 device（Globe/Camera 已就绪）。
    // 快照在 `_destroyed` 后返回全零安全值，避免 destroy 后查询重建 TAA 控制器或触到已释放资源。
    this._readiness = new SceneReadiness({
      prepared: () => this._prepared,
      destroyed: () => this._destroyed,
      framesRendered: () => this._framesRendered,
      imagery: () => {
        // `renderLayer` 不是纯读：≥2 个可见影像层时，可见层的增删 / show 切换 / 栈序刚变化后的首次
        // 读取会惰性重建合成层（新建的是纯 CPU 对象；旧合成层随之销毁、释放它的纹理）。这与下一帧
        // globe.update 走的是同一条路径——不创建 GPU 资源、不发渲染命令，只是时点最多提前一帧。
        // 合成层没有「免重建」的公开入口（`_compositeLayer` 私有），所以这里不做缓存读取。
        const completeness = this._destroyed ? null : this.globe.layers.renderLayer?.completeness;
        if (!completeness) {
          return {
            settled: true, selected: 0, own: 0, fallback: 0, missing: 0,
            inFlight: 0, pendingUploads: 0, drapePending: 0, failed: 0,
          };
        }
        return {
          settled: completeness.settled,
          selected: completeness.selected,
          own: completeness.own,
          fallback: completeness.fallback,
          missing: completeness.missing,
          inFlight: completeness.inFlight,
          pendingUploads: completeness.pendingUploads,
          drapePending: completeness.drapePending,
          failed: completeness.failed,
        };
      },
      terrain: () => {
        const layer = this._destroyed ? null : this.globe.terrainLayer;
        if (!layer) {
          return { attached: false, settled: true, inFlight: 0, fallbackTiles: 0, pendingNotifications: 0 };
        }
        let fallbackTiles = 0;
        for (const tile of layer.renderTiles) if (tile.ancestorLevels > 0) fallbackTiles++;
        const inFlight = layer.stats.inFlightRequests;
        const pendingNotifications = layer.pendingModifierNotifications;
        return {
          attached: true,
          settled: inFlight === 0 && pendingNotifications === 0 && fallbackTiles === 0,
          inFlight,
          fallbackTiles,
          pendingNotifications,
        };
      },
      tilesets: () => {
        let tracked = 0;
        let requested = 0;
        if (!this._destroyed) {
          for (const source of this._lodSources) {
            const stats = (source as { stats?: { requested?: unknown } }).stats;
            if (stats && typeof stats.requested === 'number') {
              tracked++;
              requested += stats.requested;
            }
          }
        }
        return { tracked, requested, settled: requested === 0 };
      },
      taa: () => {
        // 直接读 `_taa`：就绪查询不应惰性创建控制器（getter 会建）。
        const taa = this._destroyed ? null : this._taa;
        if (!taa) return { enabled: false, needsMoreFrames: false, contentAge: 0, settleFrames: 0 };
        return {
          enabled: taa.enabled,
          needsMoreFrames: taa.needsMoreFrames(),
          contentAge: taa.stats.contentAge,
          settleFrames: taa.settleFrames,
        };
      },
      requestFrame: () => this.requestRender(),
    });

    // 销毁诊断：纯只读采样，构造期不碰 device。采样器如实读真实状态，不做 `_destroyed`
    // 短路掩饰（掩饰会让 leaks 检测形同虚设）；「销毁后全零」由 destroy() 末尾的真实
    // 清理保证（见 destroy 尾部）。私有字段判空，不触发惰性创建（localLights）。
    this._diagnostics = new SceneDiagnostics({
      destroyed: () => this._destroyed,
      initialized: () => this._prepared,
      renderPasses: () => this._renderPasses.length,
      primitives: () => ({ opaque: this.primitives.opaque.length, transparent: this.primitives.transparent.length }),
      entities: () => this.entities.length,
      imageryLayers: () => this.globe.layers.length,
      tilesets: () => this._lodSources.size,
      splats: () => this.splats.list.length,
      effects: () => this.effects.list.length,
      localLights: () => (this._localLights ? this._localLights.list.length : 0),
      postProcessStages: () => {
        const pp = this._postProcess;
        if (!pp || !pp.enabled) return 0;
        return (pp.bloom.enabled ? 1 : 0) + (pp.lensFlare.enabled ? 1 : 0)
          + (pp.godRays.enabled ? 1 : 0) + (pp.fxaa.enabled ? 1 : 0);
      },
      readinessWaiters: () => this._readiness.waiterCount,
      taa: () => this._taa !== null,
      shadow: () => this.shadow.enabled,
    });
  }

  /**
   * P2-5 requestRenderMode：每帧一次的动态实体推进（CallbackProperty /
   * model / path / cylinder）。幂等——同一 `nowSec` 只跑一次；`render()`
   * 内部同帧调用不会重复采样（path 历史等按帧推进的状态不受影响）。
   *
   * @returns 自上次消费以来可视化层是否发生变化（按需渲染的脏源）。
   */
  updateDynamicEntities(nowSec: number): boolean {
    if (nowSec === this._lastDynamicTime) return false;
    this._lastDynamicTime = nowSec;
    // Scene.clock is null by default → `time` is undefined → every Property
    // consumer keeps its pre-W3 contract (see `Scene.clock`).
    this._entityVisualizer?.update(nowSec, this.clock?.currentTime);
    return this._entityVisualizer?.consumeChange() ?? false;
  }

  /**
   * 显式请求渲染下一帧（Cesium `scene.requestRender` 等价）。钩子由
   * Viewer 的 RenderScheduler 提供；未挂接（无 Viewer 场景）时 no-op。
   */
  requestRender(): void {
    this._requestRenderHook?.();
  }

  /** P2-5：Viewer 注册的 requestRender 钩子。 */
  setRequestRenderHook(hook: (() => void) | null): void {
    this._requestRenderHook = hook;
  }

  /**
   * 等待场景就绪：首帧已提交、影像选中瓦片全部到位（可选：地形/瓦片集/TAA 也到位）、
   * 连续 `stableFrames` 帧稳定。返回的 Promise **永不 reject**——超时、销毁、停滞都
   * 通过 {@link SceneReadyResult} 表达。可重复调用（每次独立计时）。
   *
   * 按需渲染（`requestRenderMode`）下本信号会自己请求帧（泵），直到就绪 / 超时 / 停滞。
   * 判据与不含项见 `docs/guides/readiness.md`。
   *
   * @example
   * ```js
   * const r = await viewer.scene.whenReady({ timeoutMs: 20000 });
   * if (r.ready) console.log('首屏就绪', r.waitedMs, 'ms');
   * ```
   */
  whenReady(options?: SceneReadyOptions): Promise<SceneReadyResult> {
    return this._readiness.whenReady(options);
  }

  /**
   * 即时应答快照（与 {@link whenReady} 结果同结构）：不发请求帧、不注册等待者。
   * `ready` 是「此刻判据全满足」的即时判定（不要求稳定帧）。只读各计数；唯一会动对象的地方
   * 是读合成层（与下一帧渲染同路径，见构造函数里 imagery 数据源的注释）。
   */
  get readiness(): SceneReadinessSnapshot {
    return this._readiness.snapshot();
  }

  /**
   * GPU 帧计时是否可用：`ViewerOptions.gpuTiming: true` 且适配器支持 `timestamp-query`。
   * 缺省关闭 / adapter 不支持时恒 false（此时 `gpuFrameSamples` 恒空）。
   */
  get gpuTimingSupported(): boolean {
    return this._gpuTimer?.supported === true;
  }

  /**
   * GPU 帧计时样本（`ViewerOptions.gpuTiming: true` 时逐帧推入 `{ seq, gpuMs, cpuMs }`；
   * `gpuTimingStride > 1` 时只含 `seq % stride === 0` 的采样帧，非采样帧不产生样本也不插值；
   * 上限 4096，超出丢最旧；`cpuMs` = `Scene.render()` 同步耗时；缺省关闭时恒空）。
   * 与 `autoQuality` 的计时路径完全独立。
   */
  get gpuFrameSamples(): ReadonlyArray<{ seq: number; gpuMs: number; cpuMs: number }> {
    return this._gpuFrameSamples;
  }

  /** gpuTiming 开启时在 device 就绪后建 GpuFrameTimer；重复调用幂等。 */
  private _ensureGpuTimer(): void {
    if (!this._gpuTiming || this._gpuTimer) return;
    const device = this._context.device;
    if (!device) return;
    const timer = new GpuFrameTimer(device, GPU_TIMING_RING_SLOTS);
    timer.onSample = (seq: number, gpuMs: number) => {
      const cpuMs = this._gpuPendingCpu.get(seq);
      this._gpuPendingCpu.delete(seq);
      if (cpuMs === undefined || !Number.isFinite(gpuMs)) return;
      this._gpuFrameSamples.push({ seq, gpuMs, cpuMs });
      if (this._gpuFrameSamples.length > GPU_TIMING_MAX_SAMPLES) {
        this._gpuFrameSamples.splice(0, this._gpuFrameSamples.length - GPU_TIMING_MAX_SAMPLES);
      }
    };
    this._gpuTimer = timer;
  }

  // ── 保持帧（Viewer GPU 背压门控）──────────────────────────────────────────────

  /**
   * 开启 / 关闭「保持帧留存」。大白话：让引擎每画完一帧都把最终画面复印一份存起来。
   *
   * 专业版：开启后每次 {@link render} 在同一 encoder 末尾（所有 pass / frameHooks / 后处理之后、
   * GPU 时间戳帧尾括号之前）`copyTextureToTexture(交换链 → 内部保持帧纹理)`，供 Viewer 背压门控
   * 跳帧时用 {@link presentHeldFrame} 原样拷回交换链——合成器每个 rAF 都要拿到一张画布帧，整帧
   * 不出会让 Chrome 把无节流 rAF 节流到 ~30 ms 一拍。缺省关闭：不建纹理、不编码任何命令（零回归）；
   * 关闭会释放保持帧纹理。需要画布配置带 `COPY_SRC`（`ContextOptions.canvasHoldUsage`）。
   * 只留存显示帧：`render({ temporal: false })`（SensorCam 等非显示采集）不留存，保持帧不会被
   * 传感器机位画面覆盖。拷贝被 WebGPU 校验拒绝 → 停用保持帧并 `console.warn` 一次（不逐帧刷错）。
   * Viewer 侧有滞回撤防：布防后连续 120 个空闲 rAF（GPU 在途为 0）即关闭留存（`GPU_HOLD_DISARM_FRAMES`）。
   */
  retainPresentFrame(enabled: boolean): void {
    if (!enabled) {
      this._retainPresentFrame = false;
      this._releaseHeldPresent();
      return;
    }
    if (this._destroyed) return;
    this._retainPresentFrame = true;
  }

  /** 当前是否有可重放的保持帧（false = 还没留过 / 已停用 / 已销毁 / 设备丢失）。 */
  get hasHeldPresentFrame(): boolean {
    return this._heldPresentTexture !== null && !this._heldPresentBroken
      && !this._destroyed && !this._context.deviceLost;
  }

  /**
   * 把最近的保持帧拷回交换链并提交（Viewer 背压门控跳帧时调用）：不跑任何 pass、不产生 GPU 计时
   * 样本、不计入 `_framesRendered`。返回 true = 已提交一张保持帧；false = 无保持帧 / 已停用 / 设备
   * 丢失 / 画布尺寸刚变（先释放，下一帧 render 按新尺寸重留）——调用方按「本 rAF 不出帧」处理。
   * 画布尺寸取 `context.drawingBufferWidth/Height`（= 本帧交换链纹理尺寸）。需要画布配置带 `COPY_DST`；
   * 拷贝被校验拒绝（页面自行 reconfigure 画布没带 COPY_DST）→ 停用保持帧并 `console.warn` 一次。
   */
  presentHeldFrame(): boolean {
    if (!this.hasHeldPresentFrame || !this._heldPresentTexture) return false;
    const ctx = this._context;
    const device = ctx.device;
    const w = ctx.drawingBufferWidth;
    const h = ctx.drawingBufferHeight;
    if (w !== this._heldPresentW || h !== this._heldPresentH) {
      this._releaseHeldPresent(); // 尺寸不同不能拷：释放，下一帧 render 按新尺寸重留
      return false;
    }
    const scoped = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    try {
      if (scoped) device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: 'Scene.HeldPresent' });
      encoder.copyTextureToTexture(
        { texture: this._heldPresentTexture },
        { texture: ctx.getCurrentTexture() }, // 同一帧内与 Scene.render 取到的是同一张交换链纹理
        [w, h, 1],
      );
      ctx.submit([encoder.finish()]);
    } catch (err) {
      if (scoped) device.popErrorScope().then(() => undefined, (e: unknown) => this._breakHeldPresent(e));
      this._breakHeldPresent(err);
      return false;
    }
    if (scoped) {
      const pop = device.popErrorScope();
      if (pop && typeof pop.then === 'function') {
        pop.then((err) => { if (err) this._breakHeldPresent(err); }, (err: unknown) => this._breakHeldPresent(err));
      }
    }
    return true;
  }

  /**
   * render() 末尾：交换链 → 保持帧（同一 encoder、GPU 时间戳帧尾括号之前 → 拷贝计入本帧 GPU 时间；
   * 规范保证同一帧内 getCurrentTexture() 返回同一张纹理，所以这里再取一次拿到的就是本帧的交换链纹理）。
   * 尺寸变了先释放重建。拷贝被校验拒绝（画布配置缺 COPY_SRC）→ 本 encoder 仍会作废（该帧丢失），
   * 作用域只为拿到错误并停用保持帧，后续帧不再出错。
   */
  private _retainHeldPresent(encoder: GPUCommandEncoder): void {
    if (this._heldPresentBroken || this._destroyed) return;
    const ctx = this._context;
    const device = ctx.device;
    const w = ctx.drawingBufferWidth;
    const h = ctx.drawingBufferHeight;
    if (w <= 0 || h <= 0) return;
    let tex = this._heldPresentTexture;
    if (tex && (this._heldPresentW !== w || this._heldPresentH !== h)) {
      this._releaseHeldPresent();
      tex = null;
    }
    if (!tex) {
      try {
        tex = device.createTexture({
          label: 'Scene.HeldPresent',
          size: [w, h, 1],
          format: ctx.preferredFormat,
          usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
        });
      } catch (err) {
        this._breakHeldPresent(err);
        return;
      }
      this._heldPresentTexture = tex;
      this._heldPresentW = w;
      this._heldPresentH = h;
    }
    const scoped = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    if (scoped) device.pushErrorScope('validation');
    // 源 = 本帧交换链纹理（同一帧内 getCurrentTexture() 与 render() 开头取到的是同一张）
    encoder.copyTextureToTexture({ texture: ctx.getCurrentTexture() }, { texture: tex }, [w, h, 1]);
    if (scoped) {
      const pop = device.popErrorScope();
      if (pop && typeof pop.then === 'function') {
        pop.then((err) => { if (err) this._breakHeldPresent(err); }, (err: unknown) => this._breakHeldPresent(err));
      }
    }
  }

  /** 停用保持帧（只告警一次）并释放纹理；之后 retain / present 全是 no-op。 */
  private _breakHeldPresent(err: unknown): void {
    if (this._heldPresentBroken) return;
    this._heldPresentBroken = true;
    this._releaseHeldPresent();
    console.warn('[Scene] 保持帧已停用（GPU 背压门控跳帧时将不出帧；页面若自行 reconfigure 画布须带 COPY_SRC | COPY_DST）：', err);
  }

  /** 释放保持帧纹理（幂等）。 */
  private _releaseHeldPresent(): void {
    if (this._heldPresentTexture) {
      try {
        this._heldPresentTexture.destroy();
      } catch (err) {
        console.warn('[Scene] 保持帧纹理释放失败：', err);
      }
      this._heldPresentTexture = null;
    }
    this._heldPresentW = 0;
    this._heldPresentH = 0;
  }

  /**
   * 结构化诊断快照（纯只读采样，不创建任何资源、不请求帧）。
   *
   * 契约：
   * - `initialize()` 之前可调用（`initialized:false`，其余为 0 / false），不抛异常；
   * - `destroy()` 之后全部计数为 0、标志为 false、`destroyed:true`，可重复调用；
   * - 采样失败不抛——该字段给安全值并记入 `errors`；`destroyed` 后仍非零的字段
   *   列进 `leaks`（真实场景恒空）。
   *
   * @example
   * ```js
   * viewer.scene.destroy();
   * console.log(viewer.scene.getDiagnostics()); // { destroyed:true, renderPasses:0, … }
   * ```
   */
  getDiagnostics(): SceneDiagnosticsSnapshot {
    return this._diagnostics.snapshot();
  }

  /**
   * 登记一个可被全局 SSE 缩放系数下发的选层源（自动画质用；`Tileset3D` / `OsgbTileset`
   * 构造时自登记，页面不必手调）。幂等——同一对象重复登记只算一条。
   * `destroy()` 会整表清空，所以瓦片集销毁时须自行 {@link unregisterLodSource}。
   * @throws TypeError 入参没有 `setSseScale(v)` 方法：JS 页面误传时在登记处就报错，
   *   而不是等到运行时分发系数时才在循环里炸。
   */
  registerLodSource(source: SseScaledSource): void {
    if (typeof (source as SseScaledSource | undefined)?.setSseScale !== 'function') {
      throw new TypeError('Scene.registerLodSource: 入参必须实现 setSseScale(v: number)');
    }
    this._lodSources.add(source);
  }

  /** 注销（幂等；注销一个未登记的对象无事发生）。 */
  unregisterLodSource(source: SseScaledSource): void {
    this._lodSources.delete(source);
  }

  /**
   * Initialise all render pipelines.  Must be called (and awaited) after
   * context.initialize() so that context.device is available.
   */
  async initialize(): Promise<void> {
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      // Read canvas size now — context.initialize() + _resizeCanvas() have already run.
      this._width  = this._context.drawingBufferWidth  || 1;
      this._height = this._context.drawingBufferHeight || 1;

      // Shared camera UBO for the G-Buffer pass
      this._cameraUniformBuffer = this._context.device.createBuffer({
        label: 'Scene.CameraUBO',
        size:  CAMERA_UBO_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, // COPY_SRC: RTC 诊断回读
      });
      // 新缓冲：清掉打包缓冲与「上次已上传」快照（首帧必须真正上传一次，不能与旧设备载荷去重）
      this._cameraUboData.fill(0);
      this._cameraUboUploaded = null;

      // Build globe geometry
      const globePrimitive = this.globe.initialize();

      // Build opaque render pipeline (shared)
      this._opaquePipeline = buildOpaquePipeline(this._context, 'depth32float');

      // Unlit G-Buffer pipeline variant (emissive effect primitives).
      // Shares bind group layouts with the opaque pipeline so per-primitive
      // bind groups stay valid when switching pipelines mid-pass.
      this._unlitPipeline = buildUnlitPipeline(this._context, 'depth32float', this._opaquePipeline);

      // 地球表面专用 G-Buffer 管线变体（影像 / 地形瓦片、底座椭球、极地填充，
      // enableLighting=true 时走它）：fs_globe 入口在法线 w 通道写地表标记，
      // 光照 pass 据标记做三处地表特例（无镜面 + 循环后下限 ≥ 反照率×0.3 + LDR 尾段跳过 Reinhard/gamma），曝光 ≈ 反照率原样。
      // 同 buildUnlitPipeline：从 opaquePipeline 提取同一身份的 BGL，瓦片绑定组
      //（经 setOpaquePipeline 的 opaque 管线构建）对 globe 管线依然有效。
      this._globePipeline = buildGlobePipeline(this._context, 'depth32float', this._opaquePipeline);

      // 地形多纹理披覆管线（webmercator 地形专用，组 2 = 15 张子瓦片纹理 + DrapeParams）：
      // lit 变体片段入口 fs_terrain（输出与 fs_globe 一致，含地表标记）、unlit 变体
      // fs_terrain_unlit（零法线标记）。两条都复用 opaque 的 BGL0/BGL1 身份，瓦片图元
      // 的组 1 对它们依然有效；Globe.drawTiles 按 enableLighting 选变体，与本处选
      // 球面管线的判据一致。无地形页不走它们（没有 drape 条目就不切管线）。
      const terrainPipelines = buildTerrainPipelines(this._context, 'depth32float', this._opaquePipeline);

      // Build per-primitive bind groups
      globePrimitive.buildOpaqueBindGroup(this._opaquePipeline);

      // Give the globe the shared pipeline so imagery-tile primitives can
      // build their per-tile bind groups (see Globe.update / Globe.drawTiles).
      this.globe.setOpaquePipeline(this._opaquePipeline);
      this.globe.setTerrainPipelines(terrainPipelines);

      // Camera bind group for G-Buffer pass
      this._cameraBindGroup = this._context.device.createBindGroup({
        label:  'Scene.CameraBG',
        layout: this._opaquePipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this._cameraUniformBuffer } }],
      });

      // G-Buffer pass: rasterises opaque geometry into its own targets.
      // Draw inputs are injected now that pipelines/bind groups exist.
      this._gbufferPass = new GBufferPass(this._context, this._width, this._height, {
        globe:                this.globe,
        primitives:           this.primitives,
        cameraBindGroup:      this._cameraBindGroup,
        opaquePipeline:       this._opaquePipeline,
        unlitPipeline:        this._unlitPipeline,
        globePipeline:        this._globePipeline!,
        frustumCullingEnabled: () => this.debugFrustumCulling,
      });
      this._gbufferPass.prepare();

      // Lighting pass (creates GPU buffers in constructor — device is now available)
      // T5 真 HDR：构造参 = _sceneColorFormat 单一来源（HDR 路径目标）；
      // LDR 路径（交换链 preferredFormat）由 LightingPass.prepare 按
      // setHdrOutput 状态自行选择。
      this._lightingPass = new LightingPass(
        this._context,
        this._gbufferPass,
        this._sceneColorFormat
      );
      this._lightingPass.prepare();

      // 背景色 pass（包 D）：光照之后、Overlay / Transparent 之前，只在没有几何的像素
      // （GBuffer 深度 == 清屏值 1.0）画 scene.backgroundColor。懒创建——这里不 prepare：
      // 缺省黑时它永远不编码命令、也不建管线 / UBO。目标格式由 render 每帧下发。
      this._backgroundPass = new BackgroundPass(this._context, this._gbufferPass);

      // 3D 高斯泼溅 pass：Background 之后、Overlay 之前（画在 TAA resolve 之前）。
      // 构造 / prepare 不建资源；首次 execute 遇到可见模型才建（空集合零命令）。
      // 相机 UBO 与 G-Buffer / Transparent 共用同一缓冲；目标格式与抖动由 render 每帧下发。
      this._splatPass = new SplatPass(
        this._context,
        this._gbufferPass,
        this._cameraUniformBuffer!,
        this.splats,
        this._sceneColorFormat
      );

      // 点云 pass：Splat 之后、Overlay 之前（深度只读挂 GBuffer 深度，alpha 混合到场景色）。
      // 构造不建资源；首次 execute 遇到可见批次才建（空集合零命令、零资源）。
      this._pointCloudPass = new PointCloudPass(
        this._context,
        this._gbufferPass,
        this._cameraUniformBuffer!,
        this.pointClouds,
        this._sceneColorFormat
      );

      // Transparent pass (accumulation + composite encapsulated in execute)
      // 第 6 参 = _sceneColorFormat（composite 目标）；accum/reveal 是内部
      // 纹理（rgba16float / r8unorm）不受影响。LDR 切换经 setTargetFormat。
      this._transparentPass = new TransparentPass(
        this._context,
        this._gbufferPass,
        this.primitives,
        this._width,
        this._height,
        this._sceneColorFormat,
        () => this.debugFrustumCulling
      );
      this._transparentPass.prepare();

      // Entity layer: screen-space billboards + polygon/polyline bridging.
      // Created last so host pipelines are ready for any pre-added entities.
      // 第 4 参 = _sceneColorFormat；LDR 切换经 setTargetFormat；第 5 参 =
      // 地形采样（P2-4 HeightReference），terrainLayer 挂载前后均可取到。
      this._overlayPass = new OverlayPass(
        this._context,
        this.entities,
        this._gbufferPass,
        this._sceneColorFormat,
        {
          sampleHeight: (lon, lat) =>
            this.globe.terrainLayer?.sampleHeight(lon, lat) ?? 0,
        }
      );
      this._overlayPass.prepare();
      // W3：billboard 图片异步到位后请求一帧（按需渲染模式下由 RenderScheduler 出帧）。
      this._overlayPass.onBillboardLoaded = () => this.requestRender();
      this._entityVisualizer = new EntityVisualizer(this._context, this.entities, this);

      // Frame pipeline order — overlay stays before transparent so WBOIT
      // blends over the billboards (behaviour preserved from the previous
      // hand-rolled render sequence).
      this._renderPasses = [
        this._gbufferPass,
        this._lightingPass,
        this._backgroundPass,
        this._splatPass,
        this._pointCloudPass,
        this._overlayPass,
        this._transparentPass,
      ];

      // GPU 帧计时（gpuTiming opt-in）：device 已就绪才建 GpuFrameTimer。
      this._ensureGpuTimer();

      this._prepared = true;
      // 植被 pass 插槽：页面在 initialize() 完成前就调了 setVegetation 的情形——此时才建并插入
      this._syncVegetationPass();
    })();

    return this._initPromise;
  }

  /**
   * Add a transparent primitive to the scene.
   */
  addTransparentPrimitive(primitive: Primitive): void {
    if (!this._transparentPass || !this._transparentPass.attachPrimitive(primitive)) {
      console.warn('Scene.addTransparentPrimitive: scene not yet prepared');
      return;
    }
    this.primitives.add(primitive);
  }
  private static _warnedTranslucent = false;

  /**
   * Add an opaque primitive to the scene.
   */
  addPrimitive(primitive: Primitive): void {
    if (primitive.translucent && !Scene._warnedTranslucent) {
      Scene._warnedTranslucent = true;
      console.warn('Scene.addPrimitive: translucent primitive is skipped by the opaque pass; use addTransparentPrimitive instead.');
    }
    if (this._opaquePipeline) {
      primitive.buildOpaqueBindGroup(this._opaquePipeline);
    }
    this.primitives.add(primitive);
  }

  /**
   * 挂载 / 摘除森林植被（替身图集步进，`VegetationPass`；森林数据由页面用 `ForestScene` 构建）。
   *
   * - **不调用（缺省）**：`_renderPasses` 仍是 gbuffer → lighting → background → splat → pointCloud →
   *   overlay → transparent 这 7 个 pass，渲染命令流与 GPU 资源逐字节不变；
   * - `forest` 非 null：懒创建 pass 并插在 background 之后（splat 之前）；本 pass 写 **TAA 之前**的场景色，
   *   并把树深度写进 G-Buffer 深度——之后的 Splat / PointCloud / Overlay / Transparent 与 TAA 重投影
   *   都按同一深度。重复调用只换数据源，不多建 pass；`forest.show === false` 时该 pass 零命令；
   * - `null`：从 `_renderPasses` 摘掉并销毁 pass（恢复 7 个 pass）；
   * - 设备丢失恢复（`recover()` / `destroy()`）：森林的 GPU 缓冲随旧设备失效，本类**不自动重挂**
   *   （数据源置 null），页面须重建 `ForestScene` 后再次调用本方法。
   */
  setVegetation(forest: ForestScene | null): void {
    this._forest = forest;
    this._syncVegetationPass();
  }

  /**
   * 按数据源同步植被 pass（仅 `_prepared` 后生效）：有源 → 建（若未建）并插入、注入；无源 → 摘除并销毁。
   * `_backgroundPass` 恒在 `_renderPasses` 里，插入点用 `indexOf` 动态找（不写死下标）。
   */
  private _syncVegetationPass(): void {
    if (!this._prepared) return;
    const forest = this._forest;
    if (!forest) {
      const pass = this._vegetationPass;
      if (pass) {
        const index = this._renderPasses.indexOf(pass);
        if (index >= 0) this._renderPasses.splice(index, 1);
        pass.destroy();
        this._vegetationPass = null;
      }
      return;
    }
    if (!this._vegetationPass && this._gbufferPass && this._cameraUniformBuffer) {
      this._vegetationPass = new VegetationPass(
        this._context,
        this._gbufferPass,
        this._cameraUniformBuffer,
        this._sceneColorFormat,
      );
      const at = this._backgroundPass ? this._renderPasses.indexOf(this._backgroundPass) : -1;
      this._renderPasses.splice(at >= 0 ? at + 1 : this._renderPasses.length, 0, this._vegetationPass);
    }
    this._vegetationPass?.setForest(forest);
  }

  /**
   * Handle canvas resize.
   */
  resize(width: number, height: number): void {
    this._width  = width;
    this._height = height;
    this._context.resize(width, height);
    // Pass order guarantees GBufferPass recreates its textures before
    // LightingPass rebuilds its bind group against the new views.
    for (const pass of this._renderPasses) pass.resize?.(width, height);
    this.effects.resize(width, height);
    // P2：仅在后处理已被创建时转发（未启用不分配任何资源）
    this._postProcess?.resize(width, height);
    // SSAO 同理：RT 跟随 drawingBuffer，下一帧 execute 重建
    this._ssaoPass?.resize(width, height);
    // TAA：RT 尺寸由下一帧 beginFrame 的 ensure 跟随（尺寸变化 → 历史 reset）
    this._taaPassInstance?.resize(width, height);
    this.camera.setAspectRatio(width / height);
  }

  /**
   * GPU-pick the object under canvas CSS-pixel coordinates (top-left
   * origin — the same space as `ScreenSpaceEventHandler` positions;
   * converted to pick-texture texels internally).  At most one readback
   * per rendered frame; results are cached until the camera or the scene
   * content changes.
   *
   * @returns null when the scene is not initialised yet, otherwise a
   * `PickResult` (`id === 0` means background / no hit).
   */
  pick(x: number, y: number): Promise<PickResult | null> {
    if (!this._prepared) return Promise.resolve(null);
    // createPickPass() returns the shared lazy instance (idempotent).
    return this.createPickPass().pick(x, y);
  }

  /**
   * Return the shared GPU picking pass, creating it (with explicitly injected
   * dependencies — PickPass has no Scene import) on first use. Callers that
   * need direct access beyond {@link pick} (e.g. `verifyIdPrecision`, debug
   * counters, manual `register`) use this factory instead of constructing
   * PickPass themselves.
   */
  createPickPass(): PickPass {
    if (!this._pickPass) this._pickPass = new ScenePickPass(this._buildPickDeps());
    return this._pickPass;
  }

  /**
   * Render one frame.
   *
   * @param options.temporal 本帧是否推进 TAA 时域状态，缺省 true（= 旧行为）。
   *   `SensorCam` 在临时换相机位姿后直接调 `render()`，必须传 `{ temporal: false }`：
   *   该帧抖动为 0、走 TAA 关闭分支的编码路径，不推进帧号 / 相位 / 历史 / prev 快照，
   *   传感器导出的 RGB / 深度 / 法线也不带抖动（设计稿 §5.5 追加批准）。
   */
  render(options?: { temporal?: boolean }): void {
    // No point encoding frames against a lost device (validation errors only).
    if (this._context.deviceLost) return;

    if (!this._prepared || !this._lightingPass) return;

    const ctx     = this._context;
    const device  = ctx.device;
    // GPU 帧计时（gpuTiming opt-in）：cpuStart / 采样门控只在计时器可用时评估；缺省路径多一次 null 判断即返回。
    const gpuTimer = this._gpuTimer;
    const gpuOn = gpuTimer !== null && gpuTimer.supported;
    // stride 门控：只有本帧 seq（= 自增前的 _gpuTimingSeq）是 stride 倍数才采样；缺省 stride=1 → 恒 true，
    // 与引入前逐字节相同。_gpuTimingSeq 无论是否采样都自增（seq = 帧序号，基准页据此界定采样窗）。
    const gpuSample = gpuOn && this._gpuTimingSeq % this._gpuTimingStride === 0;
    const cpuStart = gpuSample ? performance.now() : 0;
    const encoder = device.createCommandEncoder({ label: 'Frame Encoder' });
    // GPU 帧计时括号（帧首）：空 compute pass 写 beginning 时间戳；关闭 / 非采样帧 gpuSeq = -1、不编码任何命令。
    let gpuSeq = -1;
    if (gpuOn && gpuTimer) {
      const seq = this._gpuTimingSeq++;
      if (gpuSample) {
        gpuSeq = seq;
        gpuTimer.beginFrame(encoder, gpuSeq);
      }
    }
    // 自动画质 GPU 时间戳括号（帧首）：只有被显示循环 armDisplayFrame() 点过名的这一次 render()
    // 才编码（SensorCam 等一帧内的额外 render() 拿不到点名，返回 -1）；关闭时首行早退、不编码任何命令。
    const aqSeq = this.autoQuality.beginFrameEncode(encoder);

    // ── TAA 本帧开关与抖动（设计稿 §5.5）──────────────────────────────────
    // taaOn = 开关 && 时域帧；关闭 / 非时域帧 → jitter = null，相机 UBO 逐位同引入前，
    // TAA 的任何状态（帧号 / 相位 / 指纹 / prev 快照 / 历史）都不推进。
    const temporal = options?.temporal !== false;
    const taaOn = this.taa.enabled && temporal;
    const jitter: CameraJitter | null =
      taaOn ? this.taa.beginFrame(this.camera, this._width, this._height) : null;

    // ── Per-frame CPU prep: camera uniforms, lighting state, tile streaming ─
    this._uploadCameraUBO(jitter);
    this._lightingPass.updateLights(this.lights);
    // lit 半透明图元跟随场景首盏方向光（太阳）：TransparentPass 第 3 组 UBO，与不透明通道的
    // lights[0] 同源（2026-12-07 前透明着色器用写死的固定光向，页面调太阳时间时半透明部分不跟着变）。
    this._transparentPass?.setLightDirection(this.lights[0]?.direction ?? null);
    // TAA 抖动下发：半透明通道必须与 G-Buffer 用同一抖动（WBOIT 拿裁剪深度与 G-Buffer
    // 深度做 less 比较）；非时域帧传 null = 未抖动（与 TAA 关逐位相同）。
    this._transparentPass?.setCameraJitter(jitter);
    // 标注延后到 resolve 之后执行、按未抖动投影定位，但遮挡判定读抖动渲染的 G-Buffer；
    // OverlayPass 用同一抖动把深度取样坐标还原到「内容在 p」的位置（null → (0,0) 逐位不变）。
    this._overlayPass?.setCameraJitter(jitter);
    // W3 时间通路：把绑定的场景时钟下发给标注通道（未绑定 = null → resolveProperty
    // 收到 undefined，与引入前逐位一致）。必须在 pass 的 updateCamera 之前。
    this._overlayPass?.setTime(this.clock?.currentTime ?? null);
    // scene 层屏幕空间特效（OutlineHalo 等）按「未抖动内容坐标」采样 G-Buffer：下发同一抖动（null → 0，逐位同引入前）。
    this.effects.setCameraJitter(jitter);

    // Imagery tile streaming: quadtree selection + per-frame texture uploads.
    // No-op while globe.layers is empty (legacy single-texture path).
    this.globe.update(this.camera);

    // 影像 / 地形绘制集合变了（新瓦片到位等）→ TAA 内容年龄清零：新内容按短历史采纳。
    // 必须在 globe.update 之后：contentVersion 在那里递增，本帧到位的瓦片当帧就按短历史
    // 采纳。beginFrame 末尾的 _contentAge++ 在此之前发生、被清零覆盖；packParams 在后面的
    // TAAPass.execute 之前才读内容年龄，时序成立。
    if (taaOn && this.globe.contentVersion !== this._taaContentVersion) {
      this._taaContentVersion = this.globe.contentVersion;
      this.taa.notifyContentChange();
    }

    // ── A1 CSSM 阴影挂点 ──────────────────────────────────────────────────
    // 深度 pass 必须先于 Lighting（receiver 同帧同 encoder 采样阴影图），
    // frameHooks 在全部 pass 之后执行、来不及喂 Lighting —— 故在此以
    // 最小挂点接入（渲染顺序不动；关阴影时 execute/receiverBinding 均为
    // no-op/null，LightingPass 保持原双组管线逐字节回归安全）。
    this.shadow.updateFrame(this.camera, this.lights);
    this.shadow.execute(encoder, this._opaquePipelineGetter);
    this._lightingPass.setShadowSource(this.shadow.receiverBinding());
    // ── Track C 云影挂点：每帧惰性求值工厂（CloudLayer prepare 前为 null，
    // LightingPass 同引用零开销早退内置；null 时保持原 4 变体管线零回归）──
    this._lightingPass.setCloudShadowSource(this.cloudShadowSource?.() ?? null);

    // ── Track A 大气透视挂点：每帧惰性求值工厂（同上；null / 天空资源未就绪
    // 时保持原 8 变体管线零回归）+ AerialParams UBO 每帧写（未接时 no-op）──
    const aerial = this.aerialSource?.() ?? null;
    this._lightingPass.setAerialSource(aerial);
    this._lightingPass.writeAerialParams(
      this.aerialPerspective.strength,
      this.aerialPerspective.distM,
    );

    // ── 局部光照挂点：开关开 → 惰性建 UBO、脏时上传、喂 LightingPass（组 3
    // binding 8）；关 → 摘除（null === null 早退，零开销）──────────────────
    this._syncLocalLighting();

    // ── PBR 挂点：有 PBR 图元且 scene.pbr.enabled → LightingPass 选 PBR 着色变体并下发
    // IBL 强度；无 PBR 图元 / 关闭 → 原变体（着色器文本逐字节不变，零回归）─────────
    this._lightingPass.setPbrActive(this.primitives.hasPbr && this.pbr.enabled);
    this._lightingPass.setPbrIblScale(this.pbr.iblScale);

    // ── Pass loop: gbuffer → lighting → [background] → [splat] → [overlay] → transparent ─────
    const swapChainView = ctx.getCurrentTextureView();
    const time = performance.now() / 1000;
    // Dynamic Entity properties (CallbackProperty positions / model / path):
    // poll + advance before any pass consumes the scene state.
    //（P2-5：经 updateDynamicEntities 幂等入口——requestRenderMode 下 Viewer
    // 在渲染决策前先行推进并读取脏标记，渲染帧内同 time 不会双跑。）
    this.updateDynamicEntities(time);
    // 帧前更新（glTF 节点动画等）：在动态实体之后、pass 消费之前推进
    // 空表跳过（绝大多数页面不注册）：避免每帧空数组 slice 分配；非空仍走副本迭代
    //（updater 内增删自身数组安全）。
    if (this.preFrameUpdaters.length > 0) {
      for (const fn of this.preFrameUpdaters.slice()) fn(time);
    }

    // ── 统一线性 HDR 色彩管线（设计 §2）────────────────────────────────────
    // 规范：HDR（postProcess.enabled）且 toneMapping !== 'none' 时，场景颜色 RT 为线性域、
    // 可 >1，显示编码只在 ToneMappingPass 发生一次（地表 / lit / unlit / 透明 / 标注全部
    // 输出前转线性）。toneMapping === 'none' = 调试直通：各写入方输出显示域、不转换
    //（与 BackgroundPass / SplatPass 的 setToneMapped 判据同源）；LDR 模式不变。
    const hdr = this.postProcess.enabled;
    const outputLinear = hdr && this.postProcess.toneMapping !== 'none';

    // ── P2 后处理 target 分叉（唯一回归敏感点）─────────────────────────────
    // enabled=false：target === swapChainView，后续所有调用与旧路径完全一致；
    // enabled=true ：场景写离屏 _sceneColorRT（rgba16float 真 HDR），frameHooks
    // 后由后处理链输出。
    let target = swapChainView;
    // TAA 之前的绘制写这里（pass 循环 + scene 层特效）：TAA 关时与 target 相同；
    // TAA 开时 LDR = 本 pass 自持的 scene RT / HDR = _sceneColorRT。
    let sceneTarget: GPUTextureView = swapChainView;
    // T5 真 HDR：特效目标格式与 pass 循环同源（enabled → rgba16float 离屏
    // RT；否则交换链 preferredFormat —— LDR 旧路径零回归）。
    let effectTargetFormat: GPUTextureFormat = ctx.preferredFormat;
    if (hdr) {
      if (!this._sceneColorRT) {
        // extraUsage COPY_SRC：折射需要把本 RT 拷入 history（原构造无 COPY_SRC，
        // copyTextureToTexture 会触发 usage 校验错误）
        this._sceneColorRT = new RenderTexture(
          ctx.device, this._sceneColorFormat, 'Scene.SceneColorRT', GPUTextureUsage.COPY_SRC);
      }
      this._sceneColorRT.ensure(this._width, this._height);
      target = this._sceneColorRT.view!;
      effectTargetFormat = this._sceneColorFormat;
      // LightingShader 双路径同步：线性尾段（outputLinear）vs 旧 Reinhard+gamma / 直通
      this._lightingPass.setHdrOutput(true, outputLinear);

      // ── B1 场景颜色历史（折射 / 传感器滤镜数据源）───────────────────
      // 此处只创建并同步尺寸；真正的 RT → history 拷贝在 _renderPasses 全部
      // 结束后、effects.execute 之前入队（见下方 frame copy），确保采样到的
      // 是本帧「无特效的底层场景色」且避免跨帧反馈环。未开启 postProcess
      // 时 _sceneColorHistory 恒 null，特效侧自动降级为不混色 / 旧 overlay。
      if (!this._sceneColorHistory) {
        this._sceneColorHistory = new RenderTexture(
          ctx.device, this._sceneColorFormat, 'Scene.SceneColorHistory', GPUTextureUsage.COPY_DST);
      }
      this._sceneColorHistory.ensure(this._width, this._height);
    } else {
      this._lightingPass.setHdrOutput(false, false);
    }

    // ── TAA 目标分叉（设计稿 §5.5 ②）──────────────────────────────────────
    // sceneTarget = TAA 之前的写目标；target = TAA 之后的一切（Overlay / post 特效 /
    // 后处理）。LDR：pass 循环写 TAA 自持的 scene RT，resolve 直接写交换链；HDR：
    // pass 循环仍写 _sceneColorRT，resolve 写 rgba16float 的 resolve RT。
    if (taaOn) {
      sceneTarget = target;
      const views = this._taaPass().beginFrame(
        this._width, this._height, this.postProcess.enabled);
      if (this.postProcess.enabled) {
        target = views.resolveView ?? target;
      } else {
        sceneTarget = views.sceneView ?? sceneTarget;
      }
      // TAA 与 FXAA 互斥（叠加 = 双重模糊）：只碰已存在的后处理器（getter 会惰性建）。
      if (this._postProcess) this._postProcess.taaActive = true;
    } else if (this._postProcess) {
      // TAA 关 / 非时域帧：FXAA 按页面配置恢复（同一帧内下一次 execute 生效）。
      this._postProcess.taaActive = false;
      // TAA 关时 pass 循环写的就是 target（postProcess 开 = 场景 RT rgba16float；
      // 关 = 交换链）。漏这一句会让开后处理的页面在 TAA 关闭时把场景画进交换链，
      // 而光照管线是 HDR 变体 → 每帧 attachment state 校验失败、整帧作废
      //（2026-12-09 真机：96 页开后处理时每帧 4 条校验错误）。
      sceneTarget = target;
    }

    // ── T5 真 HDR：Overlay/Transparent 无 HDR 开关感知，逐帧同步目标格式 ──
    // 切换帧各重建一次管线（同格式幂等早退）；Transparent 的 accum/reveal
    // 目标是内部纹理，不随场景目标变，仅 composite 管线与压顶混合四条
    //（Primitive.blendOnTop，目标 = 场景颜色输出）跟随。
    this._transparentPass?.setTargetFormat(effectTargetFormat);
    this._overlayPass?.setTargetFormat(effectTargetFormat);
    // 背景色 pass（包 D）：每帧同步颜色引用与目标格式（同格式幂等早退）。缺省黑 →
    // execute 首行早退，不编码任何命令（缺省路径逐字节不变）。
    this._backgroundPass?.setColor(this.backgroundColor);
    this._backgroundPass?.setTargetFormat(effectTargetFormat);
    // 后处理开且 toneMapping = 'none' 时 ToneMappingPass 直通（不做 gamma）→ 背景色按显示色
    // 直写，不做 pow(2.2)（否则天空是设定值的 2.2 次方；独立检查 2026-12-06 W1-1）。
    this._backgroundPass?.setToneMapped(
      !(this.postProcess.enabled && this.postProcess.toneMapping === 'none'),
    );
    // 3D 高斯泼溅（Task 17）：目标格式 / 线性输出与 Background 同源；抖动必须是给
    // Transparent / Overlay / effects 的同一份 jitter 对象——静态相机指纹含抖动，
    // 否则开 TAA 时投影字按未抖动矩阵算出的 NDC 会与 G-Buffer 错位。
    this._splatPass?.setTargetFormat(effectTargetFormat);
    this._splatPass?.setToneMapped(
      !(this.postProcess.enabled && this.postProcess.toneMapping === 'none'),
    );
    this._splatPass?.setCameraJitter(jitter);
    // 点云 pass：目标格式 / 线性输出与 Background / Splat 同源。TAA 抖动无需单独下发——
    // 点云顶点着色器读共享相机 UBO 的 viewRotProj（Scene 已把抖动写进去，与 G-Buffer 同投影）。
    this._pointCloudPass?.setTargetFormat(effectTargetFormat);
    this._pointCloudPass?.setToneMapped(
      !(this.postProcess.enabled && this.postProcess.toneMapping === 'none'),
    );
    // 植被 pass（仅页面 setVegetation 后非 null）：目标格式 / 线性输出与 PointCloud 同源。
    this._vegetationPass?.setTargetFormat(effectTargetFormat);
    this._vegetationPass?.setToneMapped(
      !(this.postProcess.enabled && this.postProcess.toneMapping === 'none'),
    );
    // ── 统一线性 HDR：透明 / 标注写入方逐帧同步输出域（同值幂等早退；仅在切换帧重建管线）──
    // LDR 或 toneMapping:'none' → false（显示域直写，管线 / UBO 与旧路径逐位相同）。
    this._transparentPass?.setOutputLinear(outputLinear);
    this._overlayPass?.setOutputLinear(outputLinear);

    // ── Pass loop: gbuffer → (SSAO) → lighting → [background] → [splat] → [overlay] → transparent ─────
    // TAA 开时 Overlay 延后到 resolve 之后执行（文字不进历史 = 结构上不可能拖影）；
    // 第 4 参 = 要跳过的 pass（undefined = 不跳，旧路径逐字不变）。
    const deferredOverlay = taaOn ? this._overlayPass : null;
    this._encodeRenderPasses(encoder, sceneTarget, time, deferredOverlay);

    if (taaOn) {
      this._encodeTaaFrame(
        encoder, sceneTarget, target, swapChainView,
        deferredOverlay, time, effectTargetFormat);
    } else {
      // 本帧所有渲染 pass 结束后、特效执行前，把干净的场景色拷入 history
      if (this.postProcess.enabled && this._sceneColorRT && this._sceneColorHistory) {
        const histSrc = this._sceneColorRT.texture;
        const histDst = this._sceneColorHistory.texture;
        if (histSrc && histDst) {
          encoder.copyTextureToTexture(
            { texture: histSrc },
            { texture: histDst },
            [this._width, this._height, 1],
          );
        }
      }

      // ── Effects (additive / emissive overlays, drawn last) ────────────────
      // 与 _renderPasses 对齐：execute 前注入相机，供依赖相机矩阵的特效
      // （如 OceanFFTWater）写 camera UBO；不依赖的特效不受影响（可选协议）。
      // T5 真 HDR：第 4 参下发当前目标格式（实现 setTargetFormat 协议的特效
      // 据此重建管线；未实现的保持 preferredFormat 旧行为）。
      for (const effect of this.effects.list) effect.updateCamera?.(this.camera);
      this.effects.execute(encoder, target, time, effectTargetFormat);

      // ── Frame hooks (extra compute / render passes on the same encoder) ───
      for (const hook of this.frameHooks) hook(encoder, target);

      // ── P2 后处理链：sceneColor → bloom/flare/toneMapping → swapChain ──────
      if (this.postProcess.enabled) {
        // E6 地表旁路（**已废弃**，字段保留仅为兼容、缺省关）：开关打开时每帧下发 GBuffer 法线视图作
        // 地表掩膜（GBuffer 随 resize 重建后视图身份会变；setGlobeMask 对同一视图幂等早退）。
        // HDR 线性化后地表像素已是线性值，旁路会把它钳到 [0,1] → 偏暗；缺省关 → 传 null = 旁路关闭。
        this.postProcess.setGlobeMask(
          this.postProcess.bypassGlobeSurface ? (this._gbufferPass?.textures.normalView ?? null) : null,
        );
        this.postProcess.execute(encoder, target, swapChainView, time, this.camera);
        this._sceneColorRT!.onFrameEnd();
      }
    }

    // ── 保持帧留存（Viewer GPU 背压门控；默认关闭 → 零命令、零纹理）──────────────
    // 本帧最终成品已在交换链上（TAA / 后处理 / frameHooks 之后）；拷一份到内部纹理，供门控跳帧的
    // rAF 用 presentHeldFrame() 原样拷回交换链。放在 GPU 时间戳帧尾括号之前 → 拷贝计入本帧 GPU 时间。
    // 只留存显示帧：`render({ temporal: false })`（SensorCam 等非显示采集直接渲染主画布）不留存——
    // 否则保持帧会被传感器机位画面覆盖，门控跳帧时持续把错误机位重放到用户画布。
    if (this._retainPresentFrame && temporal) this._retainHeldPresent(encoder);

    // ── Submit ────────────────────────────────────────────────────────────
    // GPU 帧计时括号（帧尾）：空 pass 写 end 时间戳 + resolve + 拷到 staging（关闭 / 非采样帧 gpuSeq < 0 时 no-op）
    let gpuCopied = false;
    if (gpuOn && gpuTimer && gpuSeq >= 0) gpuCopied = gpuTimer.endFrame(encoder, gpuSeq);
    // 自动画质时间戳括号（帧尾）：空 pass 写 end 时间戳 + resolve + 拷到 staging（seq < 0 时 no-op）
    this.autoQuality.endFrameEncode(encoder, aqSeq);
    ctx.submit([encoder.finish()]);
    // 提交之后才能 mapAsync 回读（挂起映射的缓冲不能再当拷贝目的地）；顺带做一次队列探针
    this.autoQuality.afterFrameSubmit(aqSeq);
    if (gpuOn && gpuTimer && gpuSeq >= 0 && gpuCopied) {
      // cpuMs = Scene.render() 同步耗时（含编码与提交）；先登记再回读，等 onSample 配对。
      // 只有采样帧（gpuSeq >= 0）走到这里：非采样帧不写 _gpuPendingCpu、不发 mapAsync。
      this._gpuPendingCpu.set(gpuSeq, performance.now() - cpuStart);
      if (this._gpuPendingCpu.size > GPU_TIMING_MAX_PENDING) {
        const oldest = this._gpuPendingCpu.keys().next().value;
        if (oldest !== undefined) this._gpuPendingCpu.delete(oldest);
      }
      gpuTimer.readback(gpuSeq);
    }
    // 就绪信号采样点：本帧已提交（计数含 temporal:false 的传感器帧；传感器帧不采样不解锁）
    this._framesRendered++;
    this._readiness.onFrame(temporal);
  }

  destroy(): void {
    if (this._destroyed) return; // 销毁幂等（同 Viewer.destroy）：二次调用完全 no-op
    // 就绪信号：先置销毁位并放行全部等待者（destroyed:true），再释放资源。
    this._destroyed = true;
    this._recoverPending = null;
    this._readiness.destroyAll();
    this._releaseGpu(false);
    // 诊断契约：销毁后 getDiagnostics() 必须全零（leaks 恒空）。destroy 原本不清理的
    // 骨架在这里补清——诊断采样如实读真实状态（不做 _destroyed 短路掩饰），泄漏必须真清。
    this.entities.removeAll();    // EntityVisualizer 已在上方解绑销毁，清实体集合安全
    this.preFrameUpdaters.length = 0;
    this._localLights?.clear();   // 清列表；采样器读 _localLights 判空，置 null 后恒 0
    this._localLights = null;
    this.shadow.enabled = false;  // ShadowMap.destroy 不动 enabled 标志，这里复位
  }

  /**
   * `device.lost` 后的原地恢复（第三波 W3）：释放旧设备上的全部 GPU 资源（CPU 真值与可恢复
   * 配置保留），重新 `initialize()` 建管线 / pass / 相机 UBO / Globe 底座，并返回
   * {@link RecoverReport}。
   *
   * 前置条件：`Context.recreate()` 已成功（`context.deviceLost === false`）、场景已
   * `initialize()` 且未销毁（或上一次 `recover()` 失败、尚待重试）；不满足直接抛错。重建失败把
   * `_prepared` 置 false、重置 `_initPromise` 并重抛（由 `Viewer.recover()` 捕获，调用方不会拿到
   * 半恢复的渲染循环）；失败后**可再次调用 `recover()` 重试**——跳过 `_prepared` 守卫与重复快照，
   * 重新 `initialize()`，恢复开关沿用首次释放前快照。
   *
   * 自动恢复：相机 / 光照 / 背景色 / 局部光 / 阴影配置与 casters / TAA·SSAO 配置 / 自动画质 /
   * GPU 帧计时 / 影像层与地形层对象（纹理从 provider 重拉）/ 实体（EntityVisualizer 重建）。
   * **不自动恢复**（见 {@link RecoverReport.needsRemount}）：页面自挂的 `primitives`、`splats`、
   * `pointClouds`、`effects`、瓦片集等 LOD 源、`postProcess` 配置、`PickPass` 手动注册项。
   *
   * 页面级首选仍是 `onDeviceLost` 里 `viewer.destroy()` 后重建（状态最确定）；`recover()` 面向
   * 不愿重放初始化代码的页面，必须在 `Viewer.onRecover` 里按 `needsRemount` 重挂内容。
   */
  async recover(): Promise<RecoverReport> {
    if (this._destroyed) {
      throw new Error('Scene.recover(): scene has been destroyed.');
    }
    if (this._context.deviceLost) {
      throw new Error('Scene.recover(): WebGPU device is still lost (await context.recreate() first).');
    }

    let snap: SceneRecoverSnapshot;
    if (this._recoverPending === null) {
      if (!this._prepared) {
        throw new Error('Scene.recover(): scene is not initialized.');
      }
      // 释放前快照 CPU 真值（重放与报告都依赖它们；读 _taa 私有字段，不触发惰性创建）
      const shadowWasEnabled = this.shadow.enabled;
      const taaWasEnabled = this._taa?.enabled === true;
      const ssaoWasEnabled = this.ssao.enabled;
      const autoQualityWasEnabled = this.autoQuality.enabled;
      const localLightsPresent = this.localLightingEnabled
        || (this._localLights !== null && this._localLights.list.length > 0);
      const hadImagery = this.globe.layers.length > 0;
      const hadTerrain = this.globe.terrainLayer !== null;
      const hadEntities = this.entities.length > 0;

      const needsRemount = this._releaseGpu(true);
      snap = {
        shadowWasEnabled, taaWasEnabled, ssaoWasEnabled, autoQualityWasEnabled, localLightsPresent,
        hadImagery, hadTerrain, hadEntities, needsRemount,
      };
      this._recoverPending = snap; // 提前记录：initialize 失败后仍可再次 recover() 重试
    } else {
      snap = this._recoverPending;
      // 重试路径：上次 initialize() 可能已建了部分新设备资源，再释放一遍同时清掉（needsRemount 以首次
      // 释放前的快照为准，忽略本次返回值；开关也按首次快照而非当前已释放状态恢复）。
      this._releaseGpu(true);
    }

    this._initPromise = null;
    try {
      await this.initialize();
    } catch (err) {
      this._prepared = false;
      this._initPromise = null; // 允许再次尝试（不缓存 rejection）
      throw err; // _recoverPending 保留 → 下次 recover() 直接重试场景重建
    }
    this._recoverPending = null;

    // 重放阴影开关（disposeGpu 不动它；按快照显式回写，保证与释放前一致）
    this.shadow.enabled = snap.shadowWasEnabled;
    // 自动画质：释放时走 enabled=false（_stop 释放计时器、回第 0 档），这里按新 device 重新启动
    //（AutoQualityRuntime.destroy() 置 _destroyed 终态，之后 configure/_start 全部早退，不可重入）
    if (snap.autoQualityWasEnabled) this.autoQuality.enabled = true;

    const recovered: string[] = ['camera', 'lights', 'globe'];
    if (snap.hadImagery) recovered.push('imagery');
    if (snap.hadTerrain) recovered.push('terrain');
    if (snap.hadEntities) recovered.push('entities');
    if (snap.localLightsPresent) recovered.push('localLights');
    if (snap.shadowWasEnabled) recovered.push('shadow');
    if (snap.taaWasEnabled) recovered.push('taa');
    if (snap.ssaoWasEnabled) recovered.push('ssao');
    if (snap.autoQualityWasEnabled) recovered.push('autoQuality');
    if (this._gpuTiming) recovered.push('gpuTiming');
    return { recovered, needsRemount: snap.needsRemount };
  }

  /**
   * 释放全部 GPU 资源与 GPU 派生状态（`destroy()` 与 `recover()` 共用）。
   *
   * - `recovering === false`：与拆分前 `destroy()` 的释放段逐行等价（含 `_taa = null`、
   *   `shadow.destroy()`、`globe.destroy()`、`autoQuality.destroy()`），末尾 `_prepared = false`。
   * - `recovering === true`：保留可重建的 CPU 状态——`_taa` 控制器（只 reset 历史）、
   *   `_localLights` 对象（脏标记复位）、`shadow` 的配置与 enabled（`disposeGpu()`；失效的
   *   caster 引用清掉并记入 needsRemount）、`globe.layers` / `globe.terrainLayer`
   *   （`globe.disposeGpu()`）、`preFrameUpdaters`、`entities`、`frameHooks`、`_requestRenderHook`；
   *   `EntityVisualizer` 销毁后由 `initialize()` 重建。
   *
   * 返回页面须在 `Viewer.onRecover` 重挂的类别名（固定顺序，见 `RECOVER_REMOUNT_ORDER`）。
   */
  private _releaseGpu(recovering: boolean): string[] {
    const needsRemount = new Set<string>();
    // 自动画质：释放时间戳查询集与 staging 缓冲（未开启 / 已释放时 no-op）
    if (!recovering) {
      this.autoQuality.destroy();
    } else if (this.autoQuality.enabled) {
      this.autoQuality.enabled = false; // → _stop()：销毁计时器、恒回第 0 档
    }
    // GPU 帧计时（gpuTiming opt-in）：释放计时器与在途 pending / 样本（未开启时 no-op）；
    // recover 后 initialize() 的 _ensureGpuTimer() 按新 device 重建
    this._gpuTimer?.destroy();
    this._gpuTimer = null;
    this._gpuPendingCpu.clear();
    this._gpuFrameSamples.length = 0;
    if (recovering) {
      // 阴影配置与 enabled 保留；但 caster 是页面自挂的 Primitive，缓冲已随设备丢失 / 下面的
      // primitives.removeAll() 失效——继续按它们画深度 pass 会每帧校验失败，故清掉死引用，
      // 页面须在 onRecover 对重建的图元重新 addCaster（记入 needsRemount）。
      if (this.shadow.casterCount > 0) needsRemount.add('shadowCasters');
      this.shadow.disposeGpu();
      this.shadow.clearCasters();
    } else {
      this.shadow.destroy();
    }
    // PickPass：手动 register() 的图元不在场景图里，销毁后须页面重新注册
    if (this._pickPass) {
      if (this._pickPass instanceof ScenePickPass && this._pickPass.manualRegistrationCount > 0) {
        needsRemount.add('pickPass');
      }
      this._pickPass.destroy();
      this._pickPass = null;
    }
    this._ssaoPass?.destroy();
    this._ssaoPass = null;
    if (this.splats.list.length > 0) needsRemount.add('splats');
    // 高斯泼溅：模型 GPU 缓冲随集合释放；pass 将在下方 _renderPasses 循环里 destroy。
    // 必须早于 `_taa = null`：SplatModel.destroy 会经 taa getter 通知，若 _taa 已为 null，
    // 惰性 getter 会在销毁过程中重建一个 TaaController。
    this.splats.destroy();
    if (this.pointClouds.list.length > 0) needsRemount.add('pointClouds');
    // 点云批次：GPU 实例缓冲随批次释放（pass 的共享资源在下方 _renderPasses 循环里 destroy；
    // PointCloudBatch.destroy 是幂等空操作，瓦片集 destroy 时再调一次安全）。
    this.pointClouds.destroy();
    // TAA：释放 self-owned RT / 管线 / UBO；控制器只随 destroy 丢弃（recover 保留配置与状态机，
    // 但丢弃历史：新 pass 的历史为空，下一帧必须 reset）
    this._taaPassInstance?.destroy();
    this._taaPassInstance = null;
    this._taaParams = null;
    if (recovering) {
      this._taaContentVersion = -1;
      this._taa?.reset();
    } else {
      this._taa = null;
    }
    this._localLightBuffer?.destroy();
    this._localLightBuffer = null;
    this._localLightPack = null;
    this._localLightUploaded = null; // 脏标记复位：开启局部光时首帧重新上传 UBO
    // 后处理：PostProcessManager 持有旧 device 的 pass / RT 且 destroy 为终态，只能丢弃；
    // 已开启的配置无法重建 → 报给页面重放
    if (this._postProcess) {
      if (this._postProcess.enabled) needsRemount.add('postProcess');
      this._postProcess.destroy();
      this._postProcess = null;
    }
    this._sceneColorRT?.destroy();
    this._sceneColorRT = null;
    this._sceneColorHistory?.destroy();
    this._sceneColorHistory = null;
    this._retainPresentFrame = false; // 保持帧随 GPU 资源一起释放（Viewer 复位门控后会重新布防）
    this._heldPresentBroken = false;  // 新设备（recover）重新给保持帧机会：旧设备的瞬态失败（如建纹理 OOM）不再永久停用
    this._releaseHeldPresent();
    // EntityVisualizer：解绑实体图元（同时从 primitives 摘除并销毁）；recover 后由 initialize()
    // 重建并按保留的 entities 集合重新跟踪（glTF model 重新异步加载）
    this._entityVisualizer?.destroy();
    this._entityVisualizer = null;
    for (const pass of this._renderPasses) pass.destroy();
    this._renderPasses = [];
    this._gbufferPass     = null;
    this._lightingPass    = null;
    this._overlayPass     = null;
    this._transparentPass = null;
    this._backgroundPass  = null;
    this._splatPass = null;
    this._pointCloudPass = null;
    // 植被 pass 已在上面的循环里 destroy（在 `_renderPasses` 中时）；森林的 GPU 缓冲随设备失效，
    // 数据源置 null = 不自动重挂（页面须在 onRecover 里重建 ForestScene 并重新 setVegetation）
    this._vegetationPass = null;
    this._forest = null;
    if (recovering) {
      this.globe.disposeGpu(); // 保留 layers / terrainLayer / 影像壳缩放
    } else {
      this.globe.destroy();
    }
    // 此时集合里只剩页面自挂的图元（实体图元已随 EntityVisualizer.destroy 摘除）
    if (this.primitives.opaque.length + this.primitives.transparent.length > 0) {
      needsRemount.add('primitives');
    }
    this.primitives.removeAll();
    this._cameraUniformBuffer?.destroy();
    this._cameraUboUploaded = null; // 缓冲已销毁：恢复 / 重建后首帧必须重新上传
    if (this.effects.list.length > 0) needsRemount.add('effects');
    this.effects.destroy();
    // LOD 源注册表随场景清空（瓦片集 destroy 时各自注销，这里兜底）。
    if (this._lodSources.size > 0) needsRemount.add('tilesets');
    this._lodSources.clear();
    this._prepared = false;       // initialized 标志复位（否则采集器 leaks 报 'initialized'）
    return RECOVER_REMOUNT_ORDER.filter((key) => needsRemount.has(key));
  }

  // ── Private ────────────────────────────────────────────────────────────────

  private _uploadCameraUBO(jitter?: CameraJitter | null): void {
    const buffer = this._cameraUniformBuffer;
    if (!buffer) return;
    const cam = this.camera;
    // 复用缓冲（首次 / 重新 initialize 后内容为 0 或上一帧的载荷）：writeCameraUniforms 对
    // 同一组下标逐个覆盖（54 / 55 / 58 / 59 四个垫片槽永远不写、保持 0），与每次 new 的全零
    // 数组结果逐位相同。
    const data = this._cameraUboData;

    // RTC（相对相机渲染）尾段：proj·viewRot（f64 预乘，view 平移列置零）+
    // 相机位置 double-single 高低位拆分。f64 消除矩阵 f32 化的抵消损失，
    // shader 侧相对量 ~1e-3 量级 f32 无损（掠墙深度量化残差根除，2026-10-18）。
    // 算式单一来源 = buildCameraRtcTail（TransparentPass / SsaoPass 调的是同一函数）：
    // 三个 pass 的相机缓冲逐位相同，半透明图元拿去和 G-Buffer 深度比较的裁剪坐标才和
    // 不透明图元落在同一个网格上。
    // TAA 第 ② 波：可选 jitter 只改 viewRotProj（光栅化入口）；省略 / null → 逐位同
    // 引入前（PickPass 的内联副本永远不抖动——拾取结果不能因抖动偏移）。
    const rtcTail = buildCameraRtcTail(cam, jitter ?? undefined, this._cameraRtcTail);

    // Layout lives in src/renderer/CameraUniforms.ts (single source of truth).
    writeCameraUniforms(data, {
      viewMatrix:           cam.viewMatrix.values,
      projectionMatrix:     cam.projectionMatrix.values,
      viewProjectionMatrix: cam.viewProjectionMatrix.values,
      position:             cam.position,
      viewportWidth:        this._width,
      viewportHeight:       this._height,
      near:                 cam.frustum.near,
      far:                  cam.frustum.far,
      viewRotProjMatrix:    rtcTail.viewRotProjMatrix,
      positionHi:           rtcTail.positionHi,
      positionLo:           rtcTail.positionLo,
    });

    // 逐位去重：打包结果与上次已上传的 32 位位完全相同 → 不写（NaN / ±0 载荷按位区分，稳定）。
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
    this._context.writeBuffer(buffer, 0, data);
    (this._cameraUboUploaded ??= new Uint32Array(bits.length)).set(bits);
  }

  /**
   * 局部光照每帧同步：`localLightingEnabled` 为 true 时惰性建 UBO，打包
   * `localLights.packUniformBuffer()` 并与上次上传逐浮点比对，不同才 writeBuffer，
   * 再把 buffer 喂 LightingPass；false 时喂 null 摘除（同一引用早退，零开销）。
   */
  private _syncLocalLighting(): void {
    const lighting = this._lightingPass;
    if (!lighting) return;
    if (!this.localLightingEnabled) {
      lighting.setLocalLights(null);
      return;
    }
    if (!this._localLightBuffer) {
      this._localLightBuffer = this._context.device.createBuffer({
        label: 'Scene.LocalLightUBO',
        size:  LOCAL_LIGHT_UBO_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    const mgr = this._localLights;
    if (!mgr) {
      // 开关开了但从未访问过 localLights：没有光可打包，绑定一个全零 UBO（count = 0、
      // 半球光关）→ 着色器累加恒 0，画面与原变体一致。
      lighting.setLocalLights(this._localLightBuffer);
      return;
    }
    const pack = this._localLightPack ?? new Float32Array(LOCAL_LIGHT_UBO_FLOATS);
    this._localLightPack = pack;
    const packed = mgr.packUniformBuffer(pack); // 返回的就是 pack 本身
    const uploaded = this._localLightUploaded;
    let dirty = uploaded === null;
    if (uploaded) {
      for (let i = 0; i < LOCAL_LIGHT_UBO_FLOATS && !dirty; i++) {
        if (uploaded[i] !== packed[i]) dirty = true;
      }
    }
    if (dirty) {
      this._context.writeBuffer(this._localLightBuffer, 0, pack);
      this._localLightUploaded ??= new Float32Array(LOCAL_LIGHT_UBO_FLOATS);
      this._localLightUploaded.set(packed);
    }
    lighting.setLocalLights(this._localLightBuffer);
  }

  /**
   * 按序编码 `_renderPasses`：每个 pass 先 `updateCamera` 再 `execute`（与抽出前逐字相同）。
   * SSAO 挂点在 GBufferPass **执行完之后**、LightingPass 之前：`_executeSsao` 里的
   * `SsaoPass.execute` 立即在同一 encoder 上编码 AO + 去噪两个 pass，读的是本帧刚写完的
   * G-Buffer 深度 / 法线；它还把 AO 绑定喂给 LightingPass，所以必须先于 LightingPass。
   * 从 render() 的循环原样抽出（行为不变），只是让编码顺序能被单测钉住。
   */
  private _encodeRenderPasses(
    encoder: GPUCommandEncoder,
    target: GPUTextureView,
    time: number,
    defer?: IPass | null,
  ): void {
    for (const pass of this._renderPasses) {
      // TAA 开时 Overlay 由 `_encodeTaaFrame` 在 resolve 之后执行（唯一的跳过分支）。
      if (defer && pass === defer) continue;
      pass.updateCamera?.(this.camera);
      pass.execute(encoder, target, time);
      // SSAO 挂点：GBuffer 写完法线 / 世界坐标之后、Lighting 读它们之前执行（关 → 一次
      // 布尔判断早退，零回归）。必须在 GBufferPass.execute **之后**：此前写在 execute 之前，
      // SsaoPass 读到的是上一帧的 G-Buffer、却按本帧相机重建位置，相机运动时 AO 错位一帧。
      if (pass === this._gbufferPass) this._executeSsao(encoder, target, time);
    }
  }

  /**
   * SSAO 每帧同步：`ssao.enabled` 为 true 时惰性建 SsaoPass，同步参数与相机后在
   * GBuffer 之后、Lighting 之前执行，并把 AO 绑定喂 LightingPass；false 时喂 null
   * 摘除（同一引用早退，零开销）。
   */
  private _executeSsao(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    const lighting = this._lightingPass;
    const gbuffer = this._gbufferPass;
    if (!lighting || !gbuffer) return;
    if (!this.ssao.enabled) {
      lighting.setSsaoSource(null);
      return;
    }
    if (!this._ssaoPass) this._ssaoPass = new SsaoPass(this._context, gbuffer);
    this._ssaoPass.setOptions(this.ssao);
    this._ssaoPass.updateCamera(this.camera);
    this._ssaoPass.execute(encoder, target, time);
    lighting.setSsaoSource(this._ssaoPass.binding);
  }

  /** 惰性创建 TAA resolve pass（只在 taa.enabled 的时域帧调用，关闭不分配资源）。 */
  private _taaPass(): TAAPass {
    if (!this._taaPassInstance) {
      // taaOn 只在 _prepared 之后成立，_gbufferPass 此时必非 null。
      this._taaPassInstance = new TAAPass(this._context, this._gbufferPass!);
    }
    return this._taaPassInstance;
  }

  /**
   * TAA 开启时的帧尾（设计稿 §5.5 / §3.2）：scene 层特效 → 场景色历史拷贝 →
   * TAA resolve → Overlay → post 层特效 → frameHooks → 后处理。
   *
   * 与 TAA 关闭路径的差异只在栈序（Overlay 挪到 resolve 之后 = 标注不进历史，
   * 结构上不可能拖影）；`target` 是 resolve 之后的写目标（LDR = 交换链，
   * HDR = rgba16float resolve RT），`swapChainView` 仍是最终呈现目标。
   */
  private _encodeTaaFrame(
    encoder: GPUCommandEncoder,
    sceneTarget: GPUTextureView,
    target: GPUTextureView,
    swapChainView: GPUTextureView,
    overlay: IPass | null,
    time: number,
    effectTargetFormat: GPUTextureFormat,
  ): void {
    const taaPass = this._taaPass();

    // 相机注入提前到 scene 层特效之前（scene 层写的是 TAA 输入，必须拿到本帧相机）。
    for (const effect of this.effects.list) effect.updateCamera?.(this.camera);
    this.effects.executeLayer(encoder, sceneTarget, time, effectTargetFormat, 'scene');

    // B1 场景颜色历史（折射 / 传感器滤镜）：拷贝 TAA 之前的场景色，且必须在
    // TAA Resolve 之前入队——读到的是不含标注、不含后处理特效的抖动场景色。
    if (this.postProcess.enabled && this._sceneColorRT && this._sceneColorHistory) {
      const histSrc = this._sceneColorRT.texture;
      const histDst = this._sceneColorHistory.texture;
      if (histSrc && histDst) {
        encoder.copyTextureToTexture(
          { texture: histSrc },
          { texture: histDst },
          [this._width, this._height, 1],
        );
      }
    }

    // 256 B `TaaParams`：本类的 reset 位 + pass 侧的 RT / 模式翻转检测 OR 在一起。
    this._taaParams = this.taa.packParams(taaPass.resetPending);
    taaPass.execute(
      encoder,
      this._taaParams,
      this.postProcess.enabled ? (this._sceneColorRT?.view ?? null) : null,
    );

    overlay?.updateCamera?.(this.camera);
    overlay?.execute(encoder, target, time);

    this.effects.executeLayer(encoder, target, time, effectTargetFormat, 'post');
    for (const hook of this.frameHooks) hook(encoder, target);

    if (this.postProcess.enabled) {
      this.postProcess.setGlobeMask(
        this.postProcess.bypassGlobeSurface ? (this._gbufferPass?.textures.normalView ?? null) : null,
      );
      this.postProcess.execute(encoder, target, swapChainView, time, this.camera);
      this._sceneColorRT!.onFrameEnd();
    }

    // 先推进 pass 的历史 ping-pong，再让控制器把本帧相机存为 prev。
    taaPass.endFrame();
    this.taa.endFrame();
  }

  // ── Accessors for subsystems (GPU picking, debugging) ──────────────────────

  /** The G-Buffer pass (null before initialize()). */
  get gbufferPass(): GBufferPass | null { return this._gbufferPass; }

  /** The 3D 高斯泼溅 pass (null before initialize() / after destroy()). */
  get splatPass(): SplatPass | null { return this._splatPass; }

  /** The point-cloud pass (null before initialize() / after destroy()). */
  get pointCloudPass(): PointCloudPass | null { return this._pointCloudPass; }

  /** The shared opaque render pipeline used by the G-Buffer pass (null before initialize()). */
  getOpaquePipeline(): GPURenderPipeline | null { return this._opaquePipeline; }

  /**
   * The G-Buffer world-position texture used for the GPU-pick 1×1 readback
   * (null before initialize()).
   */
  getWorldPosTexture(): GPUTexture | null {
    return this._gbufferPass?.getWorldPosTexture() ?? null;
  }

  /**
   * The G-Buffer depth texture (depth32float, COPY_SRC) used by the synthetic
   * sensor channel for full-frame metric-depth readback — null before
   * initialize().
   */
  getDepthTexture(): GPUTexture | null {
    return this._gbufferPass?.getDepthTexture() ?? null;
  }

  /**
   * Scene depth view (G-Buffer depth32float) handed to EntityVisualizer as
   * the `sceneDepthView` host capability — consumed by depth-tested entity
   * effects (FlowArrow terrain/globe occlusion).  Null before initialize().
   */
  sceneDepthView(): GPUTextureView | null {
    return this._gbufferPass?.getDepthView() ?? null;
  }

  /**
   * CSS-pixel viewport height (falls back to the device buffer when the
   * canvas is not laid out) — consumed by `EntityVisualizer` for
   * `model.minimumPixelSize` scaling.
   */
  get viewportHeightPx(): number {
    const canvas = this._context.canvas;
    return canvas.clientHeight || this._height;
  }

  /** The WebGPU context (null-safe only after Viewer.initialize()). */
  get context(): Context { return this._context; }

  /**
   * Terrain height sampler handed to EntityVisualizer (P2-4
   * HeightReference); returns 0 while no terrain layer is attached.
   *
   * 取的是「被渲染的面」（`sampleRenderedHeight`），不是缓存里最细的一级：
   * 贴地要贴到画面上实际画出来的面上。细瓦片没到时引擎把最近的祖先整块
   * 画出来，粗面在山谷处比细地形高几十到几百米，按最细一级贴地的线 / 面会
   * 真的落在被画出来的面之下（深度偏置盖不住）。
   */
  get sampleTerrainHeight(): (lon: number, lat: number) => number {
    return (lon, lat) => this.globe.terrainLayer?.sampleRenderedHeight(lon, lat) ?? 0;
  }

  /**
   * 被渲染地形瓦片的成员版本号（`TerrainLayer.renderSetVersion`）：LOD 切换 /
   * 粗层回退块进出时递增。EntityVisualizer 把它拼进贴地轮询的探针签名——
   * 换层后探针处的高程可能恰好没变（同一分桶），只看采样值不会重贴地。
   * 未挂地形层时恒为 0。
   */
  get terrainRenderVersion(): () => number {
    return () => this.globe.terrainLayer?.renderSetVersion ?? 0;
  }

  /**
   * 自某版本号以来地形渲染集每次成员变化涉及到的瓦片范围
   * （`TerrainLayer.renderChangesSince`）。EntityVisualizer 在版本号变了时用它
   * 判定这次变化是否涉及某个贴地实体的输入顶点范围：不涉及就只更新签名里的
   * 版本号、不重建。未挂地形层时恒为 null（= 可能受影响）。
   */
  get terrainRenderChanges(): (sinceVersion: number) => TerrainTileBounds[] | null {
    return (sinceVersion) => this.globe.terrainLayer?.renderChangesSince(sinceVersion) ?? null;
  }

  /**
   * 场景颜色历史视图（B1 折射数据源）。仅 postProcess.enabled 时非 null；
   * 特效以惰性 getter 读取（每帧重查，resize/开关自动跟随）。
   */
  get sceneColorHistory(): GPUTextureView | null {
    if (!this.postProcess.enabled) return null;
    return this._sceneColorHistory?.view ?? null;
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * Wire the explicit dependency object handed to PickPass. Getters are polled
   * lazily so a PickPass created after initialize() keeps working across
   * resize / destroy cycles of the underlying GPU resources.
   */
  private _buildPickDeps(): PickPassDeps {
    return {
      context:    this._context,
      camera:     this.camera,
      primitives: this.primitives,
      globe:      this.globe,
      getOpaquePipeline: () => this.getOpaquePipeline(),
      getWorldPosTexture: () => this.getWorldPosTexture(),
      frustumCullingEnabled: () => this.debugFrustumCulling,
      // TAA 开 → 拾取走 MRT 变体（自带未抖动 worldPos 附件）：G-Buffer 的 worldPos
      // 是抖动采样，直接拷 1×1 会偏 ≤ 0.5 px（见 PickPass / PickShader）。
      taaJitterActive: () => this.taa.enabled,
      addFrameHook: (hook) => { this.frameHooks.push(hook); },
      removeFrameHook: (hook) => {
        const idx = this.frameHooks.indexOf(hook);
        if (idx !== -1) this.frameHooks.splice(idx, 1);
      },
    };
  }
}

export default Scene;
