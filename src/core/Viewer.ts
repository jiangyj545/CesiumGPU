import { Context } from '../renderer/Context';
import { detectWebGPUSupport, WebGPUInitError } from '../renderer/webgpuSupport';
import type { WebGPUSupportInfo } from '../renderer/webgpuSupport';
import { Scene, resolveGpuTimingStride } from '../scene/Scene';
import { Cartesian3 } from '../math/Cartesian3';
import { Camera } from '../scene/Camera';
import type { PanState, TiltState } from '../scene/Camera';
import { Globe } from '../scene/Globe';
import { Color } from '../math/Color';
import { ScreenSpaceEventHandler } from './ScreenSpaceEventHandler';
import type { PinchPosition, WheelPosition, ScreenSpacePosition } from './ScreenSpaceEventHandler';
import type { PickResult } from '../picking/PickPass';
import { VideoRecorder } from '../media/VideoRecorder';
import type { RecordingOptions } from '../media/VideoRecorder';
import { Entity } from '../dataSource/Entity';
import { resolveProperty } from '../dataSource/CallbackProperty';
import { Clock } from './Clock';
import { EntityTracker } from '../scene/EntityTracker';
import { BoundingSphere } from '../scene/BoundingSphere';
import { HeadingPitchRange } from '../scene/HeadingPitchRange';
import type { Tileset3D } from '../tileset/Tileset3D';
import type { TerrainLayer } from '../terrain/TerrainLayer';
import { RenderScheduler } from './RenderScheduler';
import { autoQualityFromUrl, effectiveDpr, type AutoQualityOptions } from './AutoQuality';
import type { SceneDiagnosticsSnapshot } from './SceneDiagnostics';
import type { RecoverReport, RecoverResult } from '../scene/Scene';

export interface ViewerOptions {
  /** GPU power preference. Default: 'high-performance' */
  powerPreference?: GPUPowerPreference;
  /** Initial background color (space). */
  backgroundColor?: Color;
  /**
   * 自动画质（第三梯队第 ① 波）。缺省 undefined = 完全关闭：不申请 `timestamp-query` 特性，
   * 设备创建与以往逐位相同。给了 truthy 值（`true` / 选项对象，含 `{ enabled: false }`）才在
   * `initialize` 时申请该特性；`{ enabled: false }` 专供「申请特性但不开」的零回归验收。
   */
  autoQuality?: boolean | AutoQualityOptions;
  /**
   * 性能基准 GPU 帧计时（opt-in，缺省 false = 零回归：不申请 `timestamp-query`、设备创建
   * 与以往逐位相同）。true 时申请可选 `timestamp-query` 特性，并由 Scene 为每帧编码起止
   * 时间戳、把 `{ seq, gpuMs, cpuMs }` 推入 `scene.gpuFrameSamples`。与 `autoQuality`
   * 的计时路径互相独立（不共用计时器、不改变画质）。
   */
  gpuTiming?: boolean;
  /**
   * GPU 帧计时采样步长（正整数，缺省 1 = 逐帧，行为与引入前逐字节相同；仅 `gpuTiming: true`
   * 时有意义）。只有帧序号 `seq % gpuTimingStride === 0` 的帧才编码时间戳括号 / 回读 / 推入
   * `scene.gpuFrameSamples`，非采样帧零命令、零 mapAsync；`scene._gpuTimingSeq` 仍逐帧自增。
   * 非正整数在构造时抛 `RangeError`（校验先于创建画布与场景，不留半截 DOM / 状态）。
   */
  gpuTimingStride?: number;
  /**
   * GPU 背压感知帧门控（第四波 W4，缺省 `true`）。大白话：上一帧的 GPU 活还没干完、又已经排了
   * 2 帧没消化时，这个 rAF 就不再往 GPU 嘴里塞新帧（跳过 `Scene.render`），等 GPU 干完再画——
   * 主线程不再卡在交换链 `getCurrentTexture` 上等缓冲。
   *
   * 专业版：每帧 `Scene.render()` 提交后调 `queue.onSubmittedWorkDone()` 登记一个「在途帧」，
   * 兑现即归还名额；在途帧数达到上限（2）时本 rAF 视为 `rendered = false`（帧间隔环 / FPS
   * 不采样、自动画质按跳帧记录；`requestRenderMode` 下**不轮询也不消费**调度器脏标记，脏状态
   * 保留到下一个空闲 rAF 补画）。跳帧的 rAF 用**保持帧**填上：一旦发现上一帧到下一个 rAF 仍未
   * 干完，`Scene` 就在每帧末尾把交换链成品 `copyTextureToTexture` 进内部纹理，门控跳帧的 rAF
   * 把它原样拷回交换链——合成器每个 rAF 都要拿到一张画布帧，整帧不出会让 Chrome 把无节流 rAF
   * 节流到 ~30 ms 一拍（只留存显示帧：`render({ temporal: false })` 的 SensorCam 采集不覆盖保持帧）。
   * 布防有滞回撤防（连续 120 个空闲 rAF 即停掉留存、释放纹理，一次主线程卡顿导致的偶然布防约
   * 2 s@60Hz 后自动退场）；为此门控开启时画布配置多带 `COPY_SRC | COPY_DST` usage（渲染路径与
   * 像素不变）。垂直同步页面里 GPU 远快于帧间隔时永不布防、行为与以往相同；无节流 rAF
   * （`--disable-frame-rate-limit`）下提交速度超过 GPU 消化速度时才生效。
   * 看门狗按**最早未兑现帧的提交时刻**计时：`onSubmittedWorkDone` 超过 2000 ms 未兑现则强制解锁并
   * 只告警一次（`recover()` 换新设备后重置告警位；渲染不因异常队列停摆）；主线程长停顿（相邻 rAF
   * 间隔 > 1000 ms：同步长任务 / 长 GC / 断点 / 系统睡眠）期间已完成的 Promise 兑现任务排不到前面，
   * 停顿结束时在途帧的提交时刻整体平移到当前时刻重新计时（不把停顿算成「未兑现」，不误报）；
   * `destroy()` / `recover()` 复位在途登记、撤防保持帧并丢弃迟到回调。`false` 关闭：行为与引入前逐字节相同。
   */
  gpuBackpressureGating?: boolean;
  /**
   * P2-5 按需渲染（Cesium requestRenderMode 对齐）：场景静止时跳过
   * Scene.render 省 CPU。`scene.requestRender()` / 相机 / 实体 / 图元 /
   * 瓦片 / 特效 / resize 变化自动触发渲染。默认 false（每帧渲染）。
   */
  requestRenderMode?: boolean;
  /**
   * 静止超过该秒数自动补渲一帧（P2-5，Cesium maximumRenderTimeChange
   * 简化语义）。默认 Infinity（永不，对齐 hexapod mapController）。
   */
  maximumRenderTimeChange?: number;
  /**
   * 模拟时钟（W3 时间通路）。缺省 `new Clock({ shouldAnimate: false })`：每帧 `tick()`
   * 但不推进，场景内容逐位不变。页面可 `viewer.clock.shouldAnimate = true` 并显式
   * `viewer.scene.clock = viewer.clock` 绑定后，`SampledProperty` / `entity.availability`
   * 才按时间求值（未绑定时 `resolveProperty` 仍收到 `undefined`）。
   */
  clock?: Clock;
}

/**
 * `viewer.getDiagnostics()` 返回的结构化快照：Viewer 侧运行状态 + 原样转发的
 * {@link SceneDiagnosticsSnapshot}（含 `leaks` / `errors`）。任何生命周期阶段可调用。
 */
export interface ViewerDiagnosticsSnapshot {
  viewer: {
    /** Viewer 已销毁（`destroy()` 首行置位）。 */
    destroyed: boolean;
    /** 场景已 initialize 完成且未销毁（同 `scene.getDiagnostics().initialized`）。 */
    initialized: boolean;
    /** 是否启用按需渲染（`requestRenderMode`）。 */
    requestRenderMode: boolean;
    /** 渲染分辨率系数（自动画质下发 / 手动设置；1 = 不缩放）。 */
    renderScale: number;
    /** 最近一次统计的 FPS（未出帧时 0）。 */
    fps: number;
    /**
     * GPU 背压感知帧门控是否生效：`ViewerOptions.gpuBackpressureGating` 未显式关闭，且运行时
     * `queue.onSubmittedWorkDone` 可用（测试桩 / 旧实现缺它时自动停用）。
     */
    gpuBackpressureGating: boolean;
    /** 因 GPU 在途帧已满而被门控跳过 `Scene.render` 的 rAF 帧数（destroy 后归零）。 */
    gpuGatedFrames: number;
    /** 被门控跳帧、改用保持帧（上一帧成品重放到交换链）填上的 rAF 帧数（destroy 后归零）。 */
    gpuHeldFrames: number;
  };
  scene: SceneDiagnosticsSnapshot;
}

/** 一次左键拖拽在 Viewer 侧的记录（几何状态在 {@link PanState}，CesiumJS spin3D 的 movement 逐事件喂给 Camera.spin3D）。 */
interface PanDrag {
  state: PanState;
  pressTime: number;
  /** 上一事件光标（Cesium movement.startPosition）；按下时 = 按下位置。 */
  lastX: number;
  lastY: number;
  /** 松手前最后一个 move 事件（start = 上一事件位置，end = 当前）。 */
  lastMove: { sx: number; sy: number; ex: number; ey: number } | null;
  /** P₀ 是否已定（GBuffer 回读到账，或首步已改用解析拾取 → 迟到的回读不再覆盖）。 */
  pickResolved: boolean;
}

/**
 * GPU 背压帧门控允许同时在途（已提交、`onSubmittedWorkDone` 未兑现）的渲染帧数上限（第四波 W4）。
 * 取 2 而不是 1：垂直同步 60 Hz 页面里 GPU 一帧 15 ms 加上完成回调的调度延迟就可能跨过下一个
 * rAF，上限 1 会把临界场景从 60 fps 砍到 30 fps；上限 2 时只要 GPU 跟得上刷新率就永不跳帧，
 * 而无节流 rAF 下队列深度被钉在 ≤ 2 帧，交换链不再被塞满、主线程不再阻塞在 `getCurrentTexture`。
 */
export const GPU_GATE_MAX_IN_FLIGHT = 2;
/**
 * 在途帧最长容忍时长（ms）：最早一帧提交后超过它仍未见 `onSubmittedWorkDone` 兑现（异常队列 /
 * 测试桩返回永不兑现的 Promise）→ 强制解锁并 `console.warn`，渲染不会因此永久停摆。
 */
export const GPU_GATE_STALE_MS = 2000;
/**
 * 保持帧撤防滞回（第四波 W4）：布防后连续这么多个「在途帧为 0」的 rAF 就撤防（停止每帧留存拷贝、
 * 释放保持帧纹理）。只在 rAF 真有空闲（GPU 每帧都在下一个 rAF 前干完）时才会累计到——一次主线程
 * 卡顿导致的偶然布防约 2 s@60Hz 后自动退场；持续 GPU-bound 页面在途帧总 ≥1，不会累计也不会撤防。
 */
export const GPU_HOLD_DISARM_FRAMES = 120;

/**
 * Viewer - The main CesiumGPU viewer class.
 *
 * Usage:
 * ```typescript
 * const viewer = new Viewer('cesiumContainer');
 * await viewer.initialize();
 * viewer.camera.setView({
 *   destination: Cartesian3.fromDegrees(116.4, 39.9, 10_000_000),
 * });
 * ```
 *
 * Matches Cesium's Viewer API.
 */
export class Viewer {
  private _container: HTMLElement;
  private _canvas: HTMLCanvasElement;
  private _context: Context;
  private _scene: Scene;
  private _handler: ScreenSpaceEventHandler | null = null;

  /**
   * Optional callback invoked at the beginning of every render frame, before
   * the scene is rendered.  Use this to update lights, primitives, or the clock
   * based on the current simulation time.
   *
   * ```typescript
   * viewer.preRender = () => {
   *   clock.tick();
   *   scene.lights[0].direction = SunPosition.computeSunDirection(clock.currentTime);
   * };
   * ```
   */
  preRender: (() => void) | null = null;

  /**
   * Optional GPU-pick callback invoked for every LEFT_CLICK once registered.
   * Receives the pick result (`null` = scene not ready) and the click
   * position in canvas CSS pixels.  Without a registered callback no picking
   * happens on click.
   *
   * ```typescript
   * viewer.onPick = (result) => console.log(result?.id, result?.worldPosition);
   * ```
   */
  onPick: ((result: PickResult | null, position: ScreenSpacePosition) => void) | null = null;

  /**
   * Optional callback invoked when the WebGPU device is lost at runtime
   * (before the viewer stops the render loop and shows its overlay).
   * A deliberate `destroy()` never triggers it. Throw inside and the error is
   * logged without blocking the default handling.
   *
   * 两条恢复路径（任选其一）：
   * 1. **首选（状态最确定）**：无状态 / 低状态页面在回调里 `viewer.destroy()` 后新建 Viewer 并重放初始化代码；
   * 2. 不愿重放初始化代码的页面：调 `await viewer.recover()` 原地恢复（相机 / 光照 / 影像 / 地形 /
   *    实体自动保留），并在 {@link onRecover} 里按 `report.needsRemount` 重挂页面自有的 GPU 内容。
   *
   * ```typescript
   * viewer.onDeviceLost = (info) => console.error('GPU lost', info.reason, info.message);
   * ```
   */
  onDeviceLost: ((info: { reason: string; message: string }) => void) | null = null;

  /**
   * Optional callback invoked after {@link recover} rebuilt the scene on the new device (success
   * path only; never on the idempotent no-op). `report.needsRemount` lists page-owned GPU content
   * that was **not** restored — `primitives` added to `scene.primitives` (including those mounted by
   * `Tileset3D`), `SplatModel`s in `scene.splats`, `PointCloudBatch`es, `effects`, tilesets / OSGB
   * sources registered as LOD sources, `shadow.addCaster()` registrations, an enabled `postProcess`
   * configuration and manually `PickPass.register()`-ed primitives. Re-create those from CPU data /
   * URLs here. Throw inside and the error is logged without breaking the recovered render loop.
   *
   * Two page-level wirings are **kept but not re-pointed** by `recover()`: `scene.cloudShadowSource` /
   * `scene.aerialSource` still reference the pre-loss producers (re-create those effects and re-assign
   * the getters here), and persistent `scene.frameHooks` entries survive as closures over GPU objects
   * from the lost device — remove the old hooks and re-register them against the rebuilt resources here.
   * This callback is also skipped on the idempotent no-op path and after a failed `recover()` retry
   * (`{ ok: false }`); it fires exactly once per successful rebuild.
   *
   * ```typescript
   * viewer.onRecover = (report) => {
   *   if (report.needsRemount.includes('tilesets')) reloadMyTileset();
   * };
   * ```
   */
  onRecover: ((report: RecoverReport) => void) | null = null;

  /**
   * When true (drawing tools active, e.g. DrawHandler), camera drag handlers
   * are suppressed so pointer input drives drawing instead of orbiting.
   * Wheel / pinch zoom stay active.
   */
  drawMode = false;

  /** W3 模拟时钟（`ViewerOptions.clock`，缺省 shouldAnimate=false）；见 {@link Viewer.clock}。 */
  private _clock: Clock;

  private _animFrameId: number | null = null;
  private _fps = 0;
  private _frameCount = 0;
/** 帧时间环形采样(600 帧 ≈ 10s@60fps,bench 分位数统计源)。 */
  private readonly _frameMs = new Float64Array(600);
  private _frameMsIdx = 0;
  private _frameMsCount = 0;
  /** 上一帧时间戳(<0 = 首帧不采样)。 */
  private _lastFrameNow = -1;
  /** 质量档 dpr 上限(Infinity=不限制;QualityTier 消费)。 */
  private _dprCap = Number.POSITIVE_INFINITY;
  private _fpsInterval = 0;
  private _fpsEl: HTMLElement | null = null;
  private _lastFrameTime: number | null = null;

  // Mouse pan state (left button) — CesiumJS spin3D → pan3D.
  // 拖拽期间 _panDrag 非空；松手置空，惯性期由 _panInertia 持有同一份粘性状态（含 pan 球半径 / 模式）。
  private _panDrag: PanDrag | null = null;

  // Mouse zoom state (right button)
  private _isRightDragging = false;
  private _lastRightMouseY = 0;

  // Mouse pitch/rotation state (middle button, Ctrl+left, Ctrl+right) — CesiumJS tilt3D.
  // 拖拽期间 _tiltDrag 非空；松手后置空，惯性期由 _tiltInertia 持有同一份粘性状态
  // （pivot 缓存整段复用，含惯性期——旧实现先置空 pivot 再起惯性，中键惯性永不推进）。
  private _lastMiddleMouseX = 0;
  private _lastMiddleMouseY = 0;
  private _tiltDrag: {
    state: TiltState;
    button: 'left' | 'middle' | 'right';
    pressTime: number;
    /** 松手前最后一个 move 事件（start = 上一事件位置，end = 当前）。 */
    lastMove: { sx: number; sy: number; ex: number; ey: number } | null;
  } | null = null;
  /** 中键惯性（CesiumJS maintainInertia）：按住 < 400 ms 松手才启用，每帧增量 = lastMove·0.5·exp(−2.5t)。 */
  private _tiltInertia: { state: TiltState; lastMove: { sx: number; sy: number; ex: number; ey: number }; releaseTime: number } | null = null;
  /**
   * 最近一次 mousedown 的 Ctrl 修饰键。ScreenSpaceEventHandler 不透传修饰键，这里在
   * 捕获阶段自己采样 mousedown.ctrlKey（同一事件先于 handler 的冒泡监听到达）。
   */
  private _ctrlDown = false;
  private _ctrlListener: ((e: MouseEvent) => void) | null = null;

  // ── Cesium 式输入状态（2026-12-01，见 _setupInputHandlers 头注）────────────
  /** 左键惯性（CesiumJS maintainInertia，inertiaSpin 0.9）：按住 < 400 ms 松手才启用，每帧增量 = lastMove·0.5·exp(−2.5t)。 */
  private _panInertia: { state: PanState; lastMove: { sx: number; sy: number; ex: number; ey: number }; releaseTime: number } | null = null;
  /** 滚轮缩放惯性（Cesium inertiaZoom = 0.8）：累积的对数缩放量按帧衰减施加。 */
  private _zoomInertia: { anchor: Cartesian3 | null; delta: number } | null = null;
  private _lastInertiaTime: number | null = null;

  /** CesiumJS inertiaZoom 缺省值（每帧衰减系数；左/中键惯性走 Camera.tiltInertiaStep 的 maintainInertia 公式）。 */
  static readonly INERTIA = 0.8;
  /** 滚轮每单位 deltaY 的对数缩放量（±100 一档 ≈ ×0.8 / ×1.25）。 */
  static readonly WHEEL_ZOOM = 0.0022;

  /**
   * 同步检测当前浏览器是否暴露 WebGPU（`navigator.gpu`）。
   * 薄封装、不缓存、立即返回；node / SSR 下无 `navigator` 时返回 `false` 不抛错。
   * 只判同步可见性——能否真正拿到适配器要等 `initialize()` 异步结果。
   */
  static isWebGPUSupported(): boolean {
    return Viewer.webgpuSupport().supported;
  }

  /**
   * 同步能力检测明细：`{ supported, reason }`，`reason` 为
   * `'supported'` / `'no-navigator-gpu'` / `'insecure-context'`。
   * 供页面在创建 Viewer 前显示具体原因；不缓存、不抛错。
   */
  static webgpuSupport(): WebGPUSupportInfo {
    return detectWebGPUSupport(typeof navigator === 'undefined' ? undefined : navigator);
  }

  private _destroyed = false;
  private _initPromise: Promise<void> | null = null;
  private _resizeObserver: ResizeObserver | null = null;

  /** 恢复进行中（并发 / 重入 recover() 直接返回失败结果，不重复重建）。 */
  private _recovering = false;

  /**
   * 设备已重建（`context.recreate()` 成功、`deviceLost === false`）但 `scene.recover()` 失败的待重试
   * 标记：此时再次 `recover()` 不再重复 `recreate()`，直接重试 `scene.recover()`（场景失败后可重试）。
   */
  private _sceneRebuildPending = false;

  /** Tracked-entity follow logic (`trackedEntity` getter/setter below). */
  private _tracker: EntityTracker;

  // 4K 视频输出（惰性创建，见 captureStream/startRecording/stopRecording）
  private _recorder: VideoRecorder | null = null;
  /** 录制期间挂起容器自适应 resize（否则 ResizeObserver 会改回录制分辨率）。 */
  private _autoResizePaused = false;

  // ── P2-5 按需渲染 ─────────────────────────────────────────────────────────
  private _requestRenderMode = false;
  private _scheduler = new RenderScheduler(Number.POSITIVE_INFINITY);
  private _lastCameraFp = '';
  private _lastSceneFp = '';
  /** `scene.clock.currentTime` 指纹（`dayNumber:secondsOfDay`）；null = 尚未建立基线。 */
  private _lastClockFp: string | null = null;

  /** 自动画质选项（构造时记下；initialize 据此决定是否申请 timestamp-query 特性）。 */
  private _autoQualityOpt: boolean | AutoQualityOptions | undefined;
  /** GPU 帧计时 opt-in（ViewerOptions.gpuTiming；initialize 据此申请 timestamp-query，传给 Scene）。 */
  private _gpuTimingEnabled = false;
  // ── GPU 背压感知帧门控（第四波 W4；ViewerOptions.gpuBackpressureGating）──────────
  /** 选项值（缺省 true）。 */
  private _gpuGating = true;
  /**
   * 在途帧登记表：帧 id → 提交时刻（rAF 时间戳 ms）。`onSubmittedWorkDone` 兑现（或拒绝）时按 id
   * 删除；看门狗取表内最早提交时刻判超时（不能只看「计数从 0 变 1 的时刻」：持续 GPU-bound 时
   * 计数永远在 1↔2 之间摆动、从不到 0，那样会把正常兑现的帧误判成超时）。
   */
  private readonly _gpuInFlightAt = new Map<number, number>();
  /** 在途帧自增 id（只用于登记表键）。 */
  private _gpuFrameSeq = 0;
  /** 门控代际：destroy / recover / 看门狗解锁时递增，迟到的兑现回调按代际丢弃、不再改计数。 */
  private _gpuGateToken = 0;
  /** 被门控跳过 Scene.render 的 rAF 帧数（诊断 / 基准留痕；destroy 归零）。 */
  private _gpuGatedFrames = 0;
  /** `onSubmittedWorkDone` 被拒绝只告警一次（设备丢失时的拒绝属预期，不逐帧刷屏）；复位时清零。 */
  private _gpuGateWarned = false;
  /** 看门狗超时告警只打一次（recover 换新设备后重置）；队列真挂死时只解锁不刷屏。 */
  private _gpuGateStaleWarned = false;
  /** 运行时探明队列没有 / 不返回 Promise 的 `onSubmittedWorkDone`（测试桩 / 旧实现）→ 永久停用门控。 */
  private _gpuGateUnsupported = false;
  /** 已让 Scene 留存保持帧（首次发现上一帧到下一 rAF 仍未完成时置位；连续空闲后撤防）。 */
  private _holdArmed = false;
  /** 布防后连续「在途帧为 0」的 rAF 计数；达到 GPU_HOLD_DISARM_FRAMES 即撤防保持帧。 */
  private _holdIdleFrames = 0;
  /** 上一次进 `_gpuGateBusy` 的 rAF 时间戳（-1 = 首个 rAF）；用于识别主线程长停顿（见 `_gpuGateBusy`）。 */
  private _lastGateRafNow = -1;
  /** 被门控跳过 Scene.render 但用保持帧重放填上的 rAF 帧数（诊断 / 基准留痕；destroy 归零）。 */
  private _gpuHeldFrames = 0;
  /**
   * 渲染分辨率系数（自动画质经 scene.autoQuality.renderScale 下发；1 = 不缩放）。
   * 画布 dpr = min(devicePixelRatio, _dprCap) × _renderScale——系数为 1 时乘法精确，行为逐位不变。
   */
  private _renderScale = 1;
  /** 上一个 rAF 是否出了帧（自动画质的帧间隔只在连续两帧都出帧时才有效）。 */
  private _aqPrevRendered = false;

  /** 显式请求渲染下一帧（等价 Cesium scene.requestRender；任何时候可用）。 */
  requestRender(): void {
    this._scheduler.requestRender();
  }

  /** 是否启用按需渲染（P2-5）。 */
  get requestRenderMode(): boolean {
    return this._requestRenderMode;
  }

  constructor(containerOrId: string | HTMLElement, options: ViewerOptions = {}) {
    // gpuTimingStride 先校验后写入：合法则透传 Scene，非法在创建画布 / 场景之前抛 RangeError
    const gpuTimingStride = resolveGpuTimingStride(options.gpuTimingStride);
    if (typeof containerOrId === 'string') {
      const el = document.getElementById(containerOrId);
      if (!el) throw new Error(`Container element not found: ${containerOrId}`);
      this._container = el;
    } else {
      this._container = containerOrId;
    }

    // Create canvas
    this._canvas = document.createElement('canvas');
    this._canvas.style.cssText = 'display:block;width:100%;height:100%;';
    this._container.appendChild(this._canvas);

    this._gpuTimingEnabled = options.gpuTiming === true;
    // 缺省开启（true）；显式 false 关闭。校验无需抛错：非 false 一律按开启处理。
    this._gpuGating = options.gpuBackpressureGating !== false;
    this._context = new Context(this._canvas);
    this._scene   = new Scene(this._context, { gpuTiming: this._gpuTimingEnabled, gpuTimingStride });
    this._tracker = new EntityTracker(this._scene.camera);
    this._clock   = options.clock ?? new Clock({ shouldAnimate: false });
    // P2-5 按需渲染：调度器 + scene.requestRender 钩子。
    this._requestRenderMode = options.requestRenderMode ?? false;
    this._scheduler = new RenderScheduler(options.maximumRenderTimeChange ?? Number.POSITIVE_INFINITY);
    this._scene.setRequestRenderHook(() => this._scheduler.requestRender());
    // 自动画质选项：ViewerOptions.autoQuality 优先；没给则看 URL（?autoq=…）；都没有 = 完全关闭
    this._autoQualityOpt = options.autoQuality !== undefined
      ? options.autoQuality : autoQualityFromUrl(location.search);

    // Look for FPS display element
    this._fpsEl = document.getElementById('fps');
  }

  // ── Accessors (Cesium-compatible) ─────────────────────────────────────────

  get scene(): Scene  { return this._scene; }
  get camera(): Camera { return this._scene.camera; }
  get globe(): Globe   { return this._scene.globe; }
  get canvas(): HTMLCanvasElement { return this._canvas; }
  /**
   * 模拟时钟（Cesium `viewer.clock` 同形）：渲染循环每帧 `tick()`（`shouldAnimate`
   * 为真时推进）。它**不**自动绑定到 `scene.clock`——显式 `viewer.scene.clock = viewer.clock`
   * 后实体属性才按时间求值。可整体替换（传 Cesium 风格自建时钟）。
   */
  get clock(): Clock { return this._clock; }
  set clock(value: Clock) {
    if (!(value instanceof Clock)) {
      throw new Error('Viewer.clock: expected a Clock instance');
    }
    this._clock = value;
  }
  /** WebGPU device context. Valid after {@link initialize}. */
  get context(): Context { return this._context; }
  /** True once the underlying WebGPU device has been lost (rendering is no longer possible). */
  get deviceLost(): boolean { return this._context.deviceLost; }
  /** The canvas input abstraction (T1.2). Null before {@link initialize}. */
  get screenSpaceEventHandler(): ScreenSpaceEventHandler | null { return this._handler; }

  /**
   * 结构化诊断快照：Viewer 侧状态 + `scene.getDiagnostics()` 转发。
   * 纯只读采样（不创建资源、不请求帧），initialize 前 / destroy 后均可调用、不抛。
   * destroy 后全部计数为 0（场景侧 `destroyed:true`、`leaks` 恒空）。
   */
  getDiagnostics(): ViewerDiagnosticsSnapshot {
    const scene = this._scene.getDiagnostics();
    return {
      viewer: {
        destroyed: this._destroyed,
        initialized: scene.initialized,
        requestRenderMode: this._requestRenderMode,
        renderScale: this._renderScale,
        fps: this._fps,
        gpuBackpressureGating: !this._destroyed && this._gpuGating && !this._gpuGateUnsupported,
        gpuGatedFrames: this._destroyed ? 0 : this._gpuGatedFrames,
        gpuHeldFrames: this._destroyed ? 0 : this._gpuHeldFrames,
      },
      scene,
    };
  }

  // ── Initialization ────────────────────────────────────────────────────────

  /**
   * Initialize WebGPU and prepare all render resources.
   * Must be awaited before the viewer is usable.
   *
   * WebGPU 初始化失败（无 WebGPU / 无适配器 / 无 canvas context 等）时，容器内显示
   * 友好 `[data-gpu-error]` 提示层并原样 rethrow {@link WebGPUInitError}；
   * `_scene.initialize()` 等其它失败不走该分档提示。因为 init promise 缓存 rejection，
   * 重试前请 `destroy()` 后新建 Viewer。
   */
  async initialize(): Promise<void> {
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      // 只有显式给了 autoQuality（truthy）或 gpuTiming 才申请 GPU 时间戳特性；缺省时 Context 收到的选项与以往相同。
      // 门控开启时另带 canvasHoldUsage（交换链纹理允许拷出 / 拷入，供保持帧）；关闭时 Context 选项与以往相同。
      try {
        await this._context.initialize({
          optionalFeatures: (this._autoQualityOpt || this._gpuTimingEnabled) ? ['timestamp-query'] : undefined,
          ...(this._gpuGating ? { canvasHoldUsage: true } : {}),
        });
      } catch (err) {
        // 容器内友好提示（按 WebGPUInitError.code 分档），原样 rethrow 供调用方处理
        this._showInitErrorOverlay(err);
        throw err;
      }

      // Stop the render loop and surface a message as soon as the device is lost
      //（与拆分前同一时序：context 就绪后、场景初始化前绑定）
      this._bindDeviceLostHandler();

      this._resizeCanvas();
      await this._scene.initialize();

      // 自动画质：只有显式给了选项（或 URL ?autoq=…）才配置；触屏由运行环境探测（预算取 14 ms）。
      // true → { enabled: true }；选项对象原样下发（含 { enabled: false }：只申请特性、不开启）。
      const aq = this._autoQualityOpt;
      if (aq) {
        this._scene.autoQuality.configure({
          ...(typeof aq === 'object' ? aq : { enabled: aq === true }),
          touch: this._isTouchDevice(),
        });
      }

      // Default camera position: 3× Earth radius above equator
      this._scene.camera.position.set(0, 0, 3.0);
      this._scene.camera.setAspectRatio(this._canvas.width / this._canvas.height);

      this._setupInputHandlers();
      this._startRenderLoop();
    })();

    return this._initPromise;
  }

  /**
   * Stop rendering and release all GPU resources.
   */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._fps = 0;          // 诊断契约：销毁后 viewer 侧统计归零（getDiagnostics 反映真实状态）
    this._frameCount = 0;
    this._gpuGatedFrames = 0;
    this._gpuHeldFrames = 0;
    this._gpuGateStaleWarned = false;
    this._resetGpuGate();   // 在途计数归零、代际递增：设备销毁后队列兑现回调（含拒绝）不再改状态
    if (this._animFrameId !== null) cancelAnimationFrame(this._animFrameId);
    this._resizeObserver?.disconnect();
    this._resizeObserver = null;
    if (this._ctrlListener) this._canvas.removeEventListener('mousedown', this._ctrlListener, { capture: true });
    this._ctrlListener = null;
    this._handler?.destroy();
    this._handler = null;
    this._scene.destroy();
    this._context.destroy();
    this._canvas.remove();
    // 清理 GPU 提示层（初始化失败提示 / device.lost 遮罩），避免 destroy 后残留覆盖容器
    this._container.querySelectorAll('[data-gpu-lost],[data-gpu-error]').forEach((el) => el.remove());
  }

  /**
   * `device.lost` 后的原地恢复（第三波 W3）：在同一画布 / 同一 Viewer 上重建 WebGPU 设备
   * （`Context.recreate()`）与场景 GPU 资源（`Scene.recover()`），保留相机、光照、影像 / 地形层、
   * 实体与各类配置，然后重启渲染循环。
   *
   * **永不 reject、不抛**：
   * - `{ ok: true, report }`：恢复完成（或设备并未丢失时的幂等 no-op，`report` 两表为空）；
   * - `{ ok: false, error }`：Viewer 已销毁、恢复正在进行中、设备重建失败或场景重建失败——
   *   失败时 `[data-gpu-lost]` 遮罩文案改为「恢复失败，请刷新页面」，原始错误原样带回。
   *   场景重建失败（设备已重建成功）后再次调用 `recover()` **不会**返回假成功：它跳过
   *   `Context.recreate()`、直接重试 `Scene.recover()`；成功后才清遮罩、重启循环。
   *   设备重建失败（`deviceLost` 仍为 true）则再次调用会重新走 `recreate()`。
   *
   * 页面级首选模式仍是 `onDeviceLost` 里 `destroy()` 后重建（无状态页面，状态最确定）；
   * `recover()` 面向不愿重放初始化代码的页面：自动保留相机 / 光照 / 背景色 / 阴影 / TAA·SSAO
   * 配置 / 自动画质 / 影像与地形图层 / 实体；**页面自有的 GPU 内容不自动恢复**——
   * `scene.primitives`（含 `Tileset3D` 挂入的）、`SplatModel`、`PointCloudBatch`、effects、
   * 已开启的 postProcess 配置、`PickPass` 手动 `register()` 项——必须在 {@link onRecover} 里按
   * `report.needsRemount` 重挂，否则画面会「看起来恢复但其实丢内容」。
   *
   * 输入处理器、`ResizeObserver`、canvas 元素与 `_initPromise` 不动；只换底层 GPUDevice。
   *
   * ```typescript
   * viewer.onDeviceLost = () => { void viewer.recover(); };
   * viewer.onRecover = (report) => { for (const c of report.needsRemount) remount(c); };
   * ```
   */
  async recover(): Promise<RecoverResult> {
    if (this._destroyed) {
      return { ok: false, error: new Error('Viewer.recover(): viewer has been destroyed.') };
    }
    if (this._recovering) {
      return { ok: false, error: new Error('Viewer.recover(): recovery is already in progress.') };
    }
    const deviceLost = this._context.deviceLost;
    if (!deviceLost && !this._sceneRebuildPending) {
      return { ok: true, report: { recovered: [], needsRemount: [] } }; // 幂等 no-op
    }

    this._recovering = true;
    try {
      // 设备仍丢失 → 先重建设备；设备已重建但上次场景重建失败（_sceneRebuildPending）→ 跳过 recreate
      // 直接重试 scene.recover()（V1：场景重建失败后可重试，不假成功、不重复 recreate）。
      if (deviceLost) {
        try {
          await this._context.recreate();
        } catch (err) {
          console.error('[Viewer] recover: WebGPU device recreate failed:', err);
          this._showRecoverFailedMessage();
          return { ok: false, error: err };
        }
        // 新设备的 lost 事件走同一处理（停循环 + 遮罩 + 用户回调）
        this._bindDeviceLostHandler();
      }

      let report: RecoverReport;
      try {
        report = await this._scene.recover();
      } catch (err) {
        console.error('[Viewer] recover: scene rebuild failed:', err);
        this._sceneRebuildPending = true; // 设备已就绪，下次 recover() 只重试场景重建
        this._showRecoverFailedMessage();
        return { ok: false, error: err };
      }
      this._sceneRebuildPending = false;

      this._resizeCanvas(); // 画布尺寸 / aspect 与容器重新对齐（录制挂起时早退）
      this._lastFrameTime = null; // 帧间隔统计不把恢复耗时算成慢帧
      this._lastInertiaTime = null;
      this._lastFrameNow = -1;
      this._resetGpuGate(); // 旧设备队列的在途登记作废（新设备从 0 起；旧 Promise 迟到按代际丢弃）
      this._gpuGateStaleWarned = false; // 新设备：看门狗超时告警位重置（新设备可再告警一次）
      this._container.querySelectorAll('[data-gpu-lost]').forEach((el) => el.remove());
      this._startRenderLoop();

      try {
        this.onRecover?.(report);
      } catch (err) {
        // 回调抛错只记日志，不阻断已恢复的渲染循环
        console.error('[Viewer] onRecover callback threw:', err);
      }
      return { ok: true, report };
    } finally {
      this._recovering = false;
    }
  }

  // ── 4K 视频输出（委托 VideoRecorder） ─────────────────────────────────────

  /**
   * 采集画布为 MediaStream。
   * @param fps 采集帧率，默认 60。
   */
  captureStream(fps = 60): MediaStream {
    return this._getRecorder().captureStream(fps);
  }

  /**
   * 开始录制：保存旧尺寸 → resize 到目标分辨率（如 4K）→ 等一帧 → start。
   * 录制期间挂起 ResizeObserver 自适应 resize。
   * @throws 已在录制中、环境不支持或 mime 候选链全失败时 reject 带原因。
   */
  async startRecording(opts?: RecordingOptions): Promise<void> {
    this._autoResizePaused = true;
    try {
      await this._getRecorder().startRecording(opts);
    } catch (err) {
      this._autoResizePaused = false; // 失败不留挂起态，原因照原样上抛（Invariant 1）
      throw err;
    }
  }

  /**
   * 停止录制并 resolve 视频 Blob；同时恢复原尺寸并解除 resize 挂起。
   * @throws 非 recording 态调用时 reject 带原因。
   */
  async stopRecording(): Promise<Blob> {
    const blob = await this._getRecorder().stopRecording();
    this._autoResizePaused = false;
    this._resizeCanvas(); // 与容器重新对齐一次（录制期间容器可能变化）
    return blob;
  }

  /** 当前录制状态：'idle' | 'recording'。 */
  get recordingState(): 'idle' | 'recording' {
    return this._recorder ? this._recorder.state : 'idle';
  }

  /** 惰性创建 VideoRecorder（Viewer 满足其最小宿主接口）。 */
  private _getRecorder(): VideoRecorder {
    if (!this._recorder) this._recorder = new VideoRecorder(this);
    return this._recorder;
  }


  // ── Tracked entity / zoomTo ───────────────────────────────────────────────

  /**
   * The live terrain layer backing the globe (read-only), or `undefined`
   * while no terrain provider is attached — direct drop-in for
   * `sampleTerrainMostDetailed(viewer.terrainLayer, positions)`
   * (hexapod measurement.js / waypointEditor.js call shape).
   */
  get terrainLayer(): TerrainLayer | undefined {
    return this._scene.globe.terrainLayer ?? undefined;
  }

  /**
   * The entity the camera follows, mirroring Cesium's `Viewer.trackedEntity`.
   *
   * Setting an entity captures the current camera→entity offset (distance +
   * heading / pitch) and the render loop then translates the camera in
   * lockstep with the entity every frame (`EntityTracker.update`). User
   * orbit / zoom while tracking adjust the offset freely — following resumes
   * from the new relative placement on the next frame. Assign `undefined` to
   * release (call `camera.lookAtTransform(Matrix4.IDENTITY)` afterwards for
   * Cesium call-site parity; it is a no-op unlock in this engine).
   */
  get trackedEntity(): Entity | undefined {
    return this._tracker.entity;
  }

  set trackedEntity(entity: Entity | undefined) {
    if (entity) this._tracker.track(entity);
    else this._tracker.release();
  }

  /**
   * Fly the camera to frame a target (Cesium `Viewer.zoomTo`).
   *
   * - `Entity` → its (resolved) position; `Cartesian3` (metres ECEF) → that
   *   point; `Cartesian3[]` (normalised ECEF) → bounding sphere of the points;
   *   `Tileset3D` → its root tile's bounding sphere.
   * - `headingPitchRange` defaults to heading 0 / pitch −90° with a range
   *   sized from the bounding sphere (entities: 50 m).
   */
  zoomTo(
    target: Entity | Cartesian3 | Cartesian3[] | Tileset3D,
    headingPitchRange?: HeadingPitchRange
  ): void {
    const sphere = Viewer.boundingSphereForTarget(target);
    if (!sphere) return;
    const offset =
      headingPitchRange ??
      new HeadingPitchRange(0, -Math.PI / 2, Math.max(sphere.radius * 2.5, 50));
    this._scene.camera.flyToBoundingSphere(sphere, { offset });
  }

  /** Resolve the bounding sphere for a `zoomTo` target (null = nothing to do). */
  private static boundingSphereForTarget(
    target: Entity | Cartesian3 | Cartesian3[] | Tileset3D
  ): BoundingSphere | null {
    if (target instanceof Entity) {
      const pos = resolveProperty(target.position);
      if (!pos) return null;
      return new BoundingSphere(pos, 0);
    }
    if (Array.isArray(target)) return BoundingSphere.fromPoints(target);
    if ('uri' in target || 'readyPromise' in target || 'root' in target) {
      // Tileset3D: root tile world bounding sphere (center normalised ECEF,
      // radius in normalised units → convert to metres).
      const sphere = (target as Tileset3D).root?.sphere;
      if (!sphere) return null;
      return new BoundingSphere(sphere.center, sphere.radius * 6378137.0);
    }
    // Plain metre-ECEF Cartesian3 → normalised.
    return new BoundingSphere(
      Cartesian3.multiplyByScalar(target, 1 / 6378137.0, new Cartesian3()),
      0
    );
  }

  // ── Private ────────────────────────────────────────────────────────────────

  private _resizeCanvas(): void {
    if (this._autoResizePaused) return; // 录制 4K 期间禁止把画布改回容器尺寸
    const w = this._container.clientWidth  || window.innerWidth;
    const h = this._container.clientHeight || window.innerHeight;
    const dpr = effectiveDpr(window.devicePixelRatio || 1, this._dprCap, this._renderScale);
    this._canvas.width  = Math.round(w * dpr);
    this._canvas.height = Math.round(h * dpr);
    this._scene.resize(this._canvas.width, this._canvas.height);
    this._scheduler.markDirty(); // P2-5：resize 即脏
  }

  /**
   * 质量档 dpr 上限(QualityTier 技巧 7 的 Viewer 消费点)。
   * 设定即重算画布尺寸;Infinity=不限制(默认,零行为变化)。
   * clamp 0.5~4 防误值。
   */
  setQualityDprCap(v: number): void {
    const c = Math.min(4, Math.max(0.5, v));
    if (c !== this._dprCap) {
      this._dprCap = c;
      this._resizeCanvas();
    }
  }

  /**
   * 设定渲染分辨率系数（自动画质用；范围 0.25–1，1 = 原始分辨率，不做超采样）。
   * 与 setQualityDprCap 是两回事：dprCap 是静态档位的底座，本系数只在其上乘一个比例。
   * 变化才重算画布；录制期间 _resizeCanvas 早退，只存值，stopRecording 时落地。
   * @param v 非有限值忽略（防止 NaN 把画布尺寸算成 0）
   */
  setRenderScale(v: number): void {
    if (!Number.isFinite(v)) return;
    const c = Math.min(1, Math.max(0.25, v));
    if (c !== this._renderScale) {
      this._renderScale = c;
      this._resizeCanvas();
    }
  }

  /** 触屏探测（自动画质的预算档位用）：有触点或指针类型为 coarse 即算触屏。 */
  private _isTouchDevice(): boolean {
    const points = typeof navigator !== 'undefined' ? (navigator.maxTouchPoints ?? 0) : 0;
    const coarse = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches === true;
    return points > 0 || coarse;
  }

  /**
   * 帧时间统计(bench 技巧 12)。环形缓冲(600 帧窗口)上算分位数:
   * median 与 p99(毫秒)。sampleCount < 2 时 median/p99 返回 NaN。
   */
  getFrameStats(): { fps: number; medianMs: number; p99Ms: number; sampleCount: number } {
    const n = this._frameMsCount;
    if (n < 2) {
      return { fps: this._fps, medianMs: NaN, p99Ms: NaN, sampleCount: n };
    }
    const arr = Array.from(this._frameMs.slice(0, n)).sort((a, b) => a - b);
    const pick = (q: number) => arr[Math.min(arr.length - 1, Math.floor(arr.length * q))]!;
    return {
      fps: this._fps,
      medianMs: pick(0.5)!,
      p99Ms: pick(0.99)!,
      sampleCount: n,
    };
  }

  /** 当前在途（已提交、`onSubmittedWorkDone` 尚未兑现）的渲染帧数；≥ GPU_GATE_MAX_IN_FLIGHT 即跳帧。 */
  private get _gpuInFlight(): number {
    return this._gpuInFlightAt.size;
  }

  /** 最早一个在途帧的提交时刻（rAF 时间戳 ms）；-1 = 无在途帧。看门狗据此判超时。 */
  private get _gpuInFlightSince(): number {
    let oldest = -1;
    for (const t of this._gpuInFlightAt.values()) {
      if (oldest < 0 || t < oldest) oldest = t;
    }
    return oldest;
  }

  /**
   * GPU 背压门控（W4）：本 rAF 是否应跳过 `Scene.render`（在途帧数达到上限）。
   * 兼做保持帧布防 / 撤防滞回与看门狗：最早一帧在途超过 GPU_GATE_STALE_MS（2000 ms）仍未兑现
   *（异常队列 / 永不兑现的测试桩）→ 强制复位并告警一次，渲染不因此永久停摆。主线程长停顿
   *（rAF 间隔 > 半阈值）后把在途帧提交时刻整体平移到 now 重新计时（见函数体内注释）。
   */
  private _gpuGateBusy(now: number): boolean {
    if (!this._gpuGating || this._gpuGateUnsupported) return false;
    // 主线程长停顿（> 半看门狗阈值：同步长任务 / 长 GC / 断点 / 系统睡眠）会让已完成的 Promise 兑现任务
    // 排在下一个 rAF 之后：这一段 rAF 间隔不能算进「未兑现时长」——把表内提交时刻整体平移到 now，
    // 给这批帧重新计时，避免误报「强制解锁」并白白消耗一次性告警位。
    const gap = this._lastGateRafNow >= 0 ? now - this._lastGateRafNow : 0;
    this._lastGateRafNow = now;
    if (gap > GPU_GATE_STALE_MS / 2 && this._gpuInFlight > 0) {
      for (const id of this._gpuInFlightAt.keys()) this._gpuInFlightAt.set(id, now);
    }
    if (this._gpuInFlight === 0) {
      // 本 rAF 没有在途帧同时空闲：布防后连续 GPU_HOLD_DISARM_FRAMES 个这种 rAF → 撤防保持帧
      //（回到零纹理 / 零拷贝；一次主线程卡顿导致的偶然布防自动退场）
      if (this._holdArmed) {
        this._holdIdleFrames++;
        if (this._holdIdleFrames >= GPU_HOLD_DISARM_FRAMES) this._disarmHold();
      }
      return false;
    }
    // 看门狗：最早一帧在途超过 GPU_GATE_STALE_MS 仍未兑现（异常队列 / 永不兑现的测试桩）→ 强制复位并
    // 告警一次（放在布防之前：超时帧不再先布防再立刻撤防空转）。
    if (this._gpuInFlightSince >= 0 && now - this._gpuInFlightSince > GPU_GATE_STALE_MS) {
      if (!this._gpuGateStaleWarned) {
        this._gpuGateStaleWarned = true;
        console.warn(
          `[Viewer] GPU 背压门控：onSubmittedWorkDone 超过 ${GPU_GATE_STALE_MS} ms 未兑现，强制解锁（在途 ${this._gpuInFlight} 帧）`,
        );
      }
      this._resetGpuGate();
      return false;
    }
    this._holdIdleFrames = 0;
    // 布防保持帧：上一个 rAF 提交的帧到本 rAF 还没干完 = GPU 可能成为瓶颈 → 让 Scene 从本帧起把
    // 交换链成品留一份（首个被门控的 rAF 就有帧可重放）。GPU 每帧都在下一个 rAF 前干完的页面
    //（垂直同步下的绝大多数页面）永不布防：Scene 不多编码任何命令、不多建任何纹理。
    if (!this._holdArmed) {
      this._holdArmed = true;
      this._scene.retainPresentFrame(true);
    }
    return this._gpuInFlight >= GPU_GATE_MAX_IN_FLIGHT;
  }

  /**
   * `Scene.render()` 提交后登记一个在途帧：`queue.onSubmittedWorkDone()` 兑现（或拒绝）时按帧 id 归还。
   * 门控关闭 / 队列缺 `onSubmittedWorkDone`（测试桩、旧实现）/ 调用抛错或返回非 Promise → 不登记，
   * 后者永久停用门控并复位门控状态（含撤防保持帧，不把纹理 / 每帧留存留在已停用的门控后面）。
   * 拒绝只在第一次 `console.warn`（设备丢失导致的拒绝属预期）。
   */
  private _trackGpuFrame(now: number): void {
    if (!this._gpuGating || this._gpuGateUnsupported) return;
    const queue = this._context?.device?.queue as
      | (GPUQueue & { onSubmittedWorkDone?: () => Promise<unknown> })
      | undefined;
    const done = queue?.onSubmittedWorkDone;
    if (typeof done !== 'function') {
      this._gpuGateUnsupported = true;
      this._resetGpuGate();
      return;
    }
    let p: Promise<unknown>;
    try {
      p = done.call(queue);
    } catch (err) {
      this._gpuGateUnsupported = true;
      console.warn('[Viewer] GPU 背压门控：onSubmittedWorkDone 调用失败，已停用门控（渲染不受影响）', err);
      this._resetGpuGate();
      return;
    }
    if (!p || typeof p.then !== 'function') {
      this._gpuGateUnsupported = true;
      this._resetGpuGate();
      return;
    }
    const id = ++this._gpuFrameSeq;
    this._gpuInFlightAt.set(id, now);
    const token = this._gpuGateToken;
    p.then(
      () => this._releaseGpuFrame(token, id),
      (err: unknown) => {
        if (token === this._gpuGateToken && !this._gpuGateWarned) {
          this._gpuGateWarned = true;
          console.warn('[Viewer] GPU 背压门控：onSubmittedWorkDone 被拒绝（设备丢失时属预期），归还名额继续渲染', err);
        }
        this._releaseGpuFrame(token, id);
      },
    );
  }

  /** 归还一个在途帧名额（迟到回调按代际丢弃：destroy / recover / 看门狗复位后不再改计数）。 */
  private _releaseGpuFrame(token: number, id: number): void {
    if (token !== this._gpuGateToken) return;
    this._gpuInFlightAt.delete(id);
  }

  /** 撤防保持帧：Viewer 侧清标志 + 让 Scene 释放保持帧纹理并停止每帧留存。 */
  private _disarmHold(): void {
    this._holdArmed = false;
    this._holdIdleFrames = 0;
    this._scene.retainPresentFrame(false);
  }

  /**
   * 复位门控状态并递增代际（destroy / recover / 看门狗解锁）；保持帧一并撤防（新场景重新布防）、
   * 拒绝告警位清零（新设备可再告警一次）。看门狗超时告警位不在此清零（只告警一次，recover 重置）。
   */
  private _resetGpuGate(): void {
    this._gpuGateToken++;
    this._gpuInFlightAt.clear();
    this._holdIdleFrames = 0;
    this._lastGateRafNow = -1;
    this._gpuGateWarned = false;
    if (this._holdArmed) this._disarmHold();
  }

  /** Cancel the pending animation frame so no further frames are rendered. */
  private _stopRenderLoop(): void {
    if (this._animFrameId !== null) {
      cancelAnimationFrame(this._animFrameId);
      this._animFrameId = null;
    }
  }

  /**
   * Wire the Context device-lost handler（`initialize()` 与 `recover()` 复用）：
   * 用户回调先于默认处理（停循环 + 提示层）；回调抛错只记日志，不阻断默认处理。
   */
  private _bindDeviceLostHandler(): void {
    this._context.onDeviceLost = (reason: string, message: string) => {
      if (this._destroyed || reason === 'destroyed') return; // deliberate destroy() also resolves device.lost
      try {
        this.onDeviceLost?.({ reason, message });
      } catch (err) {
        console.error('[Viewer] onDeviceLost callback threw:', err);
      }
      this._stopRenderLoop();
      this._showDeviceLostMessage();
    };
  }

  /** Show a device-lost overlay in the container (created once). */
  private _showDeviceLostMessage(): void {
    this._showOverlay('data-gpu-lost', 'WebGPU device lost — rendering stopped. Reload the page to recover.');
  }

  /** `recover()` 失败：把已存在的 `[data-gpu-lost]` 遮罩文案改成失败提示（没有则新建）。 */
  private _showRecoverFailedMessage(): void {
    if (this._destroyed) return;
    const existing = this._container.querySelector('[data-gpu-lost]');
    if (existing) {
      existing.textContent = '恢复失败，请刷新页面';
      return;
    }
    this._showOverlay('data-gpu-lost', '恢复失败，请刷新页面');
  }

  /** Create the absolute-positioned GPU message overlay (once per attribute) inside the container. */
  private _showOverlay(attr: string, text: string): void {
    // destroy() 后不再重插遮罩：用户在 onDeviceLost 回调里同步 destroy()（文档推荐恢复路径），
    // 或 destroy 先于 initialize reject 时，回调返回后不得把提示层重新插回
    if (this._destroyed) return;
    if (this._container.querySelector(`[${attr}]`)) return;
    const el = document.createElement('div');
    el.setAttribute(attr, '');
    el.style.cssText =
      'position:absolute;inset:0;display:flex;align-items:center;justify-content:center;' +
      'background:rgba(0,0,0,0.75);color:#fff;font:14px/1.5 system-ui,sans-serif;' +
      'text-align:center;padding:16px;z-index:10;';
    el.textContent = text;
    this._container.appendChild(el);
  }

  /** Show a friendly `[data-gpu-error]` overlay; wording depends on `WebGPUInitError.code`. */
  private _showInitErrorOverlay(err: unknown): void {
    let text: string;
    const code = err instanceof WebGPUInitError ? err.code : null;
    switch (code) {
      case 'no-navigator-gpu':
        text = '此浏览器不支持 WebGPU。请使用 Chrome/Edge 113+、Firefox 141+ 或 Safari 26，并确认页面通过 HTTPS/localhost 打开。';
        break;
      case 'insecure-context':
        text = 'WebGPU 需要 HTTPS 或 localhost 安全上下文。';
        break;
      case 'no-adapter':
        text = '未能获取 GPU 适配器（显卡驱动被禁用/黑名单或远程桌面环境）。';
        break;
      default:
        text = `WebGPU 初始化失败：${err instanceof Error ? err.message : String(err)}`;
        break;
    }
    this._showOverlay('data-gpu-error', text);
  }

  private _startRenderLoop(): void {
    this._fpsInterval = performance.now();

    const loop = (now: number) => {
      if (this._destroyed) return;

      // Stop the loop once the GPU device is lost (further frames would only
      // keep failing on getCurrentTexture / command submission).
      if (this._context.deviceLost) {
        console.error('[Viewer] WebGPU device lost — rendering stopped. Reload the page to recover.');
        this._stopRenderLoop();
        this._showDeviceLostMessage();
        return;
      }

      // 主线程本帧忙碌时长的起点（自动画质的帧样本用）
      const cpuStart = performance.now();

      this._animFrameId = requestAnimationFrame(loop);

      // W3 模拟时钟：每帧 tick（shouldAnimate=false 时 no-op，不推进）。放在页面
      // preRender 钩子之前——页面自建的时钟与 viewer.clock 互不影响。
      this._clock.tick();

      // Pre-render hook (clock tick, sun direction update, etc.)
      this.preRender?.();

      // Camera flight (T2.6): advance the active flyTo by the frame delta time.
      // 飞行用宽松上限（1s/帧 vs 渲染 dt 的 0.1s）：动画应走墙钟——慢机/
      // 标签页冻结解冻后 3s 飞行被 0.1s 上限拉长成 15s+ 墙钟（96 页
      // 「相机 15 秒还悬在半空」的放大器），1s/帧保证低速下也在墙钟内
      // 走完、解冻后 3 帧内到位。
      const dtFlight = this._lastFrameTime === null ? 0 : Math.min((now - this._lastFrameTime) / 1000, 1.0);
      //（渲染侧其他 dt 消费者仍用 0.1s 上限，此处不再重复计算）
      this._lastFrameTime = now;
      this._scene.camera.updateFlight(dtFlight);
      // 松手惯性 / 滚轮平滑缩放（CesiumJS inertiaSpin·Zoom = 0.8，按帧衰减）
      this._applyInertia(now);

      // trackedEntity follow: translate the camera by the entity's
      // frame-to-frame position delta (see EntityTracker).
      this._tracker.update();

      // P2-5 按需渲染：静止场景跳过 Scene.render（相机/实体/图元/瓦片/
      // 特效/动态 Property 任一变化 → RenderScheduler 置脏）。
      // GPU 背压门控（W4）：在途帧已满 → 本 rAF 不出帧；requestRenderMode 下连轮询与 shouldRender
      // 都不碰——shouldRender 返回 true 会消费脏标记，消费了却不画就等于丢帧。
      let rendered = true;
      const gpuBusy = this._gpuGateBusy(now);
      if (gpuBusy) {
        rendered = false;
        this._gpuGatedFrames++;
        // 保持帧重放：把上一帧成品拷回交换链并提交（不跑任何 pass）。合成器每个 rAF 都要拿到一张
        // 画布帧——整帧不出会让 Chrome 把无节流 rAF 节流到 ~30 ms 一拍（真机对照：跳过出帧时
        // 600 帧里 211 帧 rAF 间隔 >10 ms；每 rAF 都出帧后降到 12 帧）。尚无保持帧（首个被门控的
        // rAF）或保持帧路径已停用 → 本帧不出（与纯跳帧相同）。
        if (this._scene.presentHeldFrame()) this._gpuHeldFrames++;
      } else if (this._requestRenderMode) {
        this._pollDirtySources(now / 1000);
        if (!this._scheduler.shouldRender(now / 1000)) rendered = false;
      }

      if (rendered) {
        // 自动画质（D2）：帧级测量挂在显示循环——先点名，这一次（也只有这一次）render 编码 GPU
        // 时间戳；SensorCam 等一帧内的额外 scene.render() 拿不到点名、不计时。
        this._scene.autoQuality.armDisplayFrame();
        this._scene.render();
        this._trackGpuFrame(now); // 提交后登记在途帧（门控关闭 / 不支持时首行即返回）
        // TAA 收敛尾帧（第 ② 波 S3）：按需渲染静止时 TAA 需要连续时域帧积累历史；
        // 未收敛 → 继续置脏出帧。TAA 关闭时 needsMoreFrames() 恒 false（零开销）。
        if (this._requestRenderMode && this._scene.taa.needsMoreFrames()) {
          this._scheduler.requestRender();
        }
      }

      // 自动画质帧样本（出帧与否都报；跳帧 rAF 的帧间隔记 null，不会把空闲间隔当成慢帧）。
      // 关闭时 endFrame 首行早退、renderScale 恒 1，下面的分支不会触发 resize。
      this._scene.autoQuality.endFrame(now, {
        rendered,
        prevRendered: this._aqPrevRendered,
        cpuMs: performance.now() - cpuStart,
      });
      this._aqPrevRendered = rendered;
      const aqScale = this._scene.autoQuality.renderScale;
      if (aqScale !== this._renderScale) this.setRenderScale(aqScale);
      if (!rendered) return;

      // frame time ring sampling (bench percentile source)
      const dtMs = this._lastFrameNow < 0 ? 0 : now - this._lastFrameNow;
      this._lastFrameNow = now;
      this._frameMs[this._frameMsIdx] = dtMs;
      this._frameMsIdx = (this._frameMsIdx + 1) % 600;
      if (this._frameMsCount < 600) this._frameMsCount++;

      // FPS counter
      this._frameCount++;
      if (now - this._fpsInterval >= 500) {
        this._fps = Math.round((this._frameCount * 1000) / (now - this._fpsInterval));
        this._frameCount = 0;
        this._fpsInterval = now;
        if (this._fpsEl) this._fpsEl.textContent = `${this._fps} FPS`;
      }
    };

    this._animFrameId = requestAnimationFrame(loop);
  }

  /**
   * P2-5 脏源轮询：相机指纹（拖拽/飞行/滚轮）、场景内容指纹（图元与
   * 实体增删、瓦片/地形到达）、动态实体变更（CallbackProperty 每帧变
   * 化经 updateDynamicEntities 检出）、活动特效（视为持续动画）。
   */
  private _pollDirtySources(timeSec: number): void {
    if (this._scene.updateDynamicEntities(timeSec)) this._scheduler.markDirty();

    // W3：场景绑定了正在推进的时钟 → SampledProperty / availability 逐帧变化，持续脏。
    if (this._scene.clock?.shouldAnimate) {
      this._scheduler.markDirty();
    } else {
      // 暂停 / 不推进的时钟：外部直接改 `clock.currentTime`（拖时间滑块）也要触发重绘（W3 审查 R4）。
      const ct = this._scene.clock?.currentTime;
      const clockFp = ct ? `${ct.dayNumber}:${ct.secondsOfDay}` : '';
      if (this._lastClockFp === null) {
        this._lastClockFp = clockFp;
      } else if (clockFp !== this._lastClockFp) {
        this._lastClockFp = clockFp;
        this._scheduler.markDirty();
      }
    }

    // W3 R4：glTF 节点动画（Model.playAnimation）注册在 `preFrameUpdaters`，只在 Scene.render 内推进
    // → 存在即视为持续动画（按需渲染模式下必须每帧出帧，否则动画停住）。
    if (this._scene.preFrameUpdaters.length > 0) this._scheduler.markDirty();

    const cam = this._scene.camera;
    const camFp = [
      cam.position.x, cam.position.y, cam.position.z,
      cam.direction.x, cam.direction.y, cam.direction.z,
      cam.up.x, cam.up.y, cam.up.z,
      cam.frustum.fov, cam.inFlight ? 1 : 0,
    ].join(',');
    if (camFp !== this._lastCameraFp) {
      this._lastCameraFp = camFp;
      this._scheduler.markDirty();
    }

    const globe = this._scene.globe;
    const sceneFp = [
      this._scene.primitives.opaque.length,
      this._scene.primitives.transparent.length,
      this._scene.entities.values.length,
      globe.tilePrimitiveCount,
      globe.terrainLayer ? globe.terrainLayer.meshCount : 0,
      this._scene.effects.list.length,
    ].join(',');
    if (sceneFp !== this._lastSceneFp) {
      this._lastSceneFp = sceneFp;
      this._scheduler.markDirty();
    }

    // 特效（粒子/天气/水面等）有逐帧动画：挂载即持续脏。
    if (this._scene.effects.list.length > 0) this._scheduler.markDirty();
  }

  // ── Cesium 式输入辅助（2026-12-01；左键 2026-12-03 对齐 spin3D）────────────────

  /** CSS px → NDC（拾取射线用）。 */
  private _ndcOf(x: number, y: number): [number, number] {
    return [(x / this._canvas.clientWidth) * 2 - 1, 1 - (y / this._canvas.clientHeight) * 2];
  }

  // ── 左键（CesiumJS spin3D：LEFT_DRAG 的 3D 动作）────────────────────────────
  // 分派（pan / rotate / look / strafe）与几何在 Camera.spin3D；Viewer 只负责按下拾取 P₀、
  // 逐事件增量和 maintainInertia。

  /** 按下：新建粘性状态（新拖拽 = 粘性标志复位），打断飞行与惯性；P₀ 拾取见 _resolvePanPick。 */
  private _beginPan(pos: ScreenSpacePosition): void {
    this._scene.camera.cancelFlight(); // user input interrupts flyTo (T2.6)
    this._cancelInertia();
    this._scene.camera.armCollisionDetection(); // 水下 / 地下开始的手势整段不做碰撞抬升（含惯性期）
    const drag: PanDrag = {
      state: {
        pressX: pos.x, pressY: pos.y, p0: null, radius: 0, undecided: true, mode: 'pan',
        strafeStart: null, strafeEndX: pos.x, strafeEndY: pos.y,
      },
      pressTime: performance.now(),
      lastX: pos.x,
      lastY: pos.y,
      lastMove: null,
      pickResolved: false,
    };
    this._panDrag = drag;
    // P₀（Cesium pickPosition = 深度拾取 ∪ 地形射线求交取近者）：GBuffer 回读（渲染面：地形 / 模型 /
    // 影像壳）优先；回读在首个 move 前没到账或脱靶 → 解析「射线 ∩ 地形」（Camera.pickPositionOnTerrain）。
    // 回读是异步的（下一帧编码 + mapAsync），不等它——真实拖拽的首个 move 多半晚于一帧，到账即用。
    // 地下 / 水下相机：Cesium 的深度拾取靠关背面剔除拿到远侧出射点，引擎 GBuffer 没有这层语义（实测 UG 回读
    // 落在离射线 270 m 的 h=0 点、U5 回零向量），一律解析（射线穿出地表点 → strafe 力臂 = 离地距离）。
    if (this._scene.camera.isCameraUnderground) {
      this._resolvePanPick(drag, null);
      return;
    }
    this._scene.pick(pos.x, pos.y).then(
      (result) => this._resolvePanPick(drag, result?.worldPosition ?? null),
      (err: unknown) => {
        console.error('[Viewer] pan pick failed:', err);
        this._resolvePanPick(drag, null);
      },
    );
  }

  /**
   * GBuffer 回读到账：拖拽仍在进行且 P₀ 尚未定 → 世界坐标有效即用（渲染面），否则解析回退。
   * 拖拽已结束 / 首步已按解析拾取处理 → 迟到结果丢弃。
   */
  private _resolvePanPick(drag: PanDrag, worldPosition: Cartesian3 | null): void {
    if (this._panDrag !== drag || drag.pickResolved) return;
    const ok = worldPosition !== null
      && Number.isFinite(worldPosition.x) && Number.isFinite(worldPosition.y) && Number.isFinite(worldPosition.z)
      && Cartesian3.magnitude(worldPosition) > 0.5;
    drag.state.p0 = ok ? worldPosition.clone() : this._analyticPanPick(drag);
    drag.pickResolved = true;
  }

  /** P₀ 的解析回退：按下位置射线 ∩ 地形（无地形 = 椭球）；地下相机 = 射线穿出地表的点；天空 → null。 */
  private _analyticPanPick(drag: PanDrag): Cartesian3 | null {
    const [nx, ny] = this._ndcOf(drag.state.pressX, drag.state.pressY);
    return this._scene.camera.pickPositionOnTerrain(nx, ny);
  }

  /** 一个 move 事件 = Cesium 一帧的 movement（start = 上一事件位置，end = 当前）。 */
  private _panMove(x: number, y: number): void {
    const drag = this._panDrag;
    if (!drag) return;
    if (!drag.pickResolved) {
      drag.pickResolved = true;
      drag.state.p0 = this._analyticPanPick(drag);
    }
    drag.lastMove = { sx: drag.lastX, sy: drag.lastY, ex: x, ey: y };
    this._scene.camera.spin3D(
      drag.state, drag.lastX, drag.lastY, x, y, this._canvas.clientWidth, this._canvas.clientHeight,
    );
    drag.lastX = x;
    drag.lastY = y;
  }

  /** 松手：按住 < 400 ms 且最后一段位移非零 → 进入惯性（CesiumJS maintainInertia），粘性状态随惯性保留。 */
  private _endPan(): void {
    const drag = this._panDrag;
    this._panDrag = null;
    if (!drag || !drag.lastMove || this.drawMode) return;
    const releaseTime = performance.now();
    if (!Camera.tiltInertiaEnabled(drag.pressTime, releaseTime)) return;
    this._panInertia = { state: drag.state, lastMove: drag.lastMove, releaseTime };
  }

  /**
   * 左键惯性一帧（Cesium maintainInertia → spin3D(pressPos, {start: lastStart, end: lastStart + motion·d})）：
   * 增量 = 最后位移 × 0.5 × exp(−2.5·t)，< 0.5 px 停；时钟用 performance.now()（同 _applyTiltInertia 的理由）。
   */
  private _applyPanInertia(): void {
    const inertia = this._panInertia;
    if (!inertia) return;
    if (this.drawMode) {
      this._panInertia = null;
      return;
    }
    const elapsedSec = Math.max(0, (performance.now() - inertia.releaseTime) / 1000);
    const step = Camera.tiltInertiaStep(inertia.lastMove, elapsedSec);
    if (step === null) {
      this._panInertia = null;
      return;
    }
    const { sx, sy } = inertia.lastMove;
    this._scene.camera.spin3D(
      inertia.state, sx, sy, sx + step.dx, sy + step.dy, this._canvas.clientWidth, this._canvas.clientHeight,
    );
  }

  // ── 中键倾斜（CesiumJS tilt3D：MIDDLE_DRAG / Ctrl+LEFT_DRAG / Ctrl+RIGHT_DRAG）──
  // 分发与惯性在 Viewer，几何在 Camera.tilt3D（pivot 选择 / 角度 / 钳制 / 碰撞检测）。

  /** 按下：新建粘性状态（新拖拽 = 粘性标志复位），打断飞行与惯性。 */
  private _beginTilt(button: 'left' | 'middle' | 'right', pos: ScreenSpacePosition): void {
    this._scene.camera.cancelFlight(); // user input interrupts flyTo (T2.6)
    this._cancelInertia();
    this._scene.camera.armCollisionDetection(); // 水下 / 地下开始的手势整段不做碰撞抬升（含惯性期）
    this._lastMiddleMouseX = pos.x;
    this._lastMiddleMouseY = pos.y;
    this._tiltDrag = {
      button,
      state: { pressX: pos.x, pressY: pos.y, center: null, onEllipsoid: false, looking: false, pivotRecorded: false },
      pressTime: performance.now(),
      lastMove: null,
    };
  }

  /** 松手：按住 < 400 ms 且最后一段位移非零 → 进入惯性（CesiumJS maintainInertia），pivot 缓存随状态保留。 */
  private _endTilt(): void {
    const drag = this._tiltDrag;
    this._tiltDrag = null;
    if (!drag || !drag.lastMove || this.drawMode) return;
    const releaseTime = performance.now();
    if (!Camera.tiltInertiaEnabled(drag.pressTime, releaseTime)) return;
    this._tiltInertia = { state: drag.state, lastMove: drag.lastMove, releaseTime };
  }

  /**
   * 惯性一帧：增量 = 最后位移 × 0.5 × exp(−2.5·t)，< 0.5 px 停。时钟统一用 performance.now()
   * （与 _endTilt 的 releaseTime 同源）：rAF 帧时间戳是「帧开始时刻」，可能早于同一帧内处理的
   * mouseup → elapsed < 0 → d = 0 → 增量 0 被当成停机，快速甩动偶发零惯性（地形页 3/14）。
   */
  private _applyTiltInertia(): void {
    const inertia = this._tiltInertia;
    if (!inertia) return;
    if (this.drawMode || !this._scene.camera) {
      this._tiltInertia = null;
      return;
    }
    const elapsedSec = Math.max(0, (performance.now() - inertia.releaseTime) / 1000);
    const step = Camera.tiltInertiaStep(inertia.lastMove, elapsedSec);
    if (step === null) {
      this._tiltInertia = null;
      return;
    }
    // Cesium 惯性 movement = { start: lastStart, end: lastStart + motion·d }
    this._scene.camera.tilt3D(
      inertia.state, step.dx, step.dy, this._canvas.clientWidth, this._canvas.clientHeight,
      inertia.lastMove.sx, inertia.lastMove.sy,
    );
  }

  /** 新输入打断惯性；`keep` = 'zoom' 时保留滚轮缩放惯性（拖拽与缩放互不打断）。 */
  private _cancelInertia(keep?: 'zoom'): void {
    this._panInertia = null;
    this._tiltInertia = null;
    if (keep !== 'zoom') this._zoomInertia = null;
  }

  /**
   * 每帧推进惯性：左键 pan / 中键倾斜按 CesiumJS maintainInertia（时间常数 exp(−2.5t)）；
   * 滚轮每帧施加剩余量的 (1−decay) 后剩余量 ×decay（几何级数 Σ = 入账量 = 一档）。
   */
  private _applyInertia(now: number): void {
    const dt = this._lastInertiaTime === null ? 1 / 60 : Math.min((now - this._lastInertiaTime) / 1000, 0.1);
    this._lastInertiaTime = now;
    const decay = Math.pow(Viewer.INERTIA, dt * 60);
    this._applyPanInertia();
    this._applyTiltInertia();
    if (this._zoomInertia) {
      const zoom = this._zoomInertia;
      if (Math.abs(zoom.delta) < 1e-5) {
        this._zoomInertia = null;
      } else {
        // 每帧施加剩余量的 (1−decay)，剩余量 ×decay：Σ = 入账总量，与帧率无关
        const apply = zoom.delta * (1 - decay);
        this._scene.camera.zoomTo(zoom.anchor, apply);
        zoom.delta -= apply;
      }
    }
  }

  private _setupInputHandlers(): void {
    // Resize observer
    this._resizeObserver = new ResizeObserver(() => this._resizeCanvas());
    this._resizeObserver.observe(this._container);

    // All raw DOM input goes through the event abstraction layer (T1.2).
    const handler = new ScreenSpaceEventHandler(this._canvas);
    this._handler = handler;
    const camera = this._scene.camera;

    // ── 鼠标控制（2026-12-01 对齐 CesiumJS ScreenSpaceCameraController 习惯）──
    // 左键 = spin3D（2026-12-03 与 CesiumJS 逐句一致）：<150 km 按下位置拾取 P₀（GBuffer 回读优先、
    //        解析射线∩地形回退；地下相机一律解析 = 射线穿出地表点），在地心球 R=|P₀| 上求「上一光标 / 当前光标」
    //        两射线交点、刚体转 R(p₁→p₀)（抓住点跟指，pitch/heading 不变）；没拾到地面 → look3D 原地环视；
    //        地下（起点 = 离地距离）/ 掠射 / |cam|<|P₀| → strafe 纯平移；≥150 km 按椭球求交 pan；
    //        朝天且 >7500 km → rotate3D。几何见 Camera.spin3D。
    // 中键 / Ctrl+左键 / Ctrl+右键 = tilt3D（2026-12-02 与 CesiumJS 语义一致）：
    //        >15 km 走椭球路径（屏幕中心 pivot，粘性）；否则绕按下位置拾取的 pivot（pitch 绕
    //        verticalCenter、yaw 绕 pivot；地下 pivot = 按下射线上 max(dSurf/5, 100 m)）；
    //        pivot 射线打不到地面 → 粘性切 look3D 原地环视；
    //        天顶/天底钳制 + 碰撞检测；角度 = 1.77·2π·dx/W、1.77·π·dy/H。几何见 Camera.tilt3D。
    // 滚轮 = 锚在光标下缩放（zoom3D；锚点 = 真·射线∩地形，见 Camera.wheelAnchor）；右键拖 = 缩放（不变）。
    // 惯性：左键 / 中键都按 CesiumJS maintainInertia（inertiaSpin 0.9：按住 <0.4 s 才启用，每帧 =
    //        末段位移·0.5·exp(−2.5t)，惯性帧仍走 spin3D / tilt3D 的合成像素位置）；
    //        滚轮缩放平滑铺开（inertiaZoom = 0.8，总量仍等于档位）。

    // Ctrl 修饰键：事件抽象层不透传，捕获阶段采样（先于 handler 的冒泡监听）。
    // CDP 合成事件只带 modifiers 不发 keydown，所以必须从 mousedown 本身取。
    this._ctrlListener = (e: MouseEvent) => { this._ctrlDown = e.ctrlKey; };
    this._canvas.addEventListener('mousedown', this._ctrlListener, { capture: true });

    handler.setInputAction((pos) => {
      if (this.drawMode) return; // drawing tools own pointer input (T2.5)
      if (this._ctrlDown) { // Ctrl+左键 = tilt（Cesium {LEFT_DRAG, CTRL}）
        this._beginTilt('left', pos);
        return;
      }
      this._beginPan(pos);
    }, 'LEFT_DOWN');

    handler.setInputAction(() => {
      if (this._tiltDrag && this._tiltDrag.button === 'left') { // Ctrl+左键 tilt 松手
        this._endTilt();
        return;
      }
      this._endPan();
    }, 'LEFT_UP');

    // ── Mouse move: pan / tilt / right-drag zoom ────────────────────────────
    handler.setInputAction((pos) => {
      if (this._panDrag) this._panMove(pos.x, pos.y); // 增量 = 上一事件位置 → 当前（Cesium 一帧的 movement）

      const tilt = this._tiltDrag;
      if (tilt) {
        const dx = pos.x - this._lastMiddleMouseX;
        const dy = pos.y - this._lastMiddleMouseY;
        this._lastMiddleMouseX = pos.x;
        this._lastMiddleMouseY = pos.y;
        tilt.lastMove = { sx: pos.x - dx, sy: pos.y - dy, ex: pos.x, ey: pos.y };
        // 增量 = 本事件（上一事件位置 → 当前），W/H = canvas CSS 尺寸（与 Cesium 一致）；
        // 起点绝对位置给 look3D 算射线夹角
        camera.tilt3D(tilt.state, dx, dy, this._canvas.clientWidth, this._canvas.clientHeight, pos.x - dx, pos.y - dy);
      }

      if (this._isRightDragging) {
        const dy = pos.y - this._lastRightMouseY;
        this._lastRightMouseY = pos.y;
        // Right-drag down → zoom in (matches Cesium: drag toward globe = move closer).
        // zoom 吃 ln 缩放因子：拖 100px ≈ ×1.35
        camera.zoom(-dy * 0.003);
      }
    }, 'MOUSE_MOVE');

    // ── Middle button: CesiumJS tilt3D ─────────────────────────────────────
    handler.setInputAction((pos) => {
      if (this.drawMode) return; // drawing tools own pointer input (T2.5)
      this._beginTilt('middle', pos);
    }, 'MIDDLE_DOWN');

    handler.setInputAction(() => {
      if (this._tiltDrag && this._tiltDrag.button === 'middle') this._endTilt();
    }, 'MIDDLE_UP');

    // ── Right button drag → zoom；Ctrl+右键 → tilt ──────────────────────────
    handler.setInputAction((pos) => {
      if (this.drawMode) return; // drawing tools own pointer input (T2.5)
      if (this._ctrlDown) { // Ctrl+右键 = tilt（Cesium {RIGHT_DRAG, CTRL}）
        this._beginTilt('right', pos);
        return;
      }
      camera.cancelFlight(); // user input interrupts flyTo (T2.6)
      this._cancelInertia();
      camera.armCollisionDetection();
      this._isRightDragging = true;
      this._lastRightMouseY = pos.y;
    }, 'RIGHT_DOWN');

    handler.setInputAction(() => {
      if (this._tiltDrag && this._tiltDrag.button === 'right') { // Ctrl+右键 tilt 松手
        this._endTilt();
        return;
      }
      this._isRightDragging = false;
    }, 'RIGHT_UP');

    // ── Scroll wheel → zoom toward the cursor (Cesium zoom3D) ──────────────
    handler.setInputAction((pos: WheelPosition) => {
      camera.cancelFlight(); // user input interrupts flyTo (T2.6)
      camera.armCollisionDetection();
      this._panInertia = null; // 滚轮打断拖拽惯性（Cesium：zoom 输入禁用 spin 惯性），缩放惯性继续累积
      this._tiltInertia = null; // Cesium：zoom 输入禁用 tilt 惯性
      // Scroll up (deltaY < 0) → zoom in; scroll down → zoom out. 锚在光标下的
      // 地表点（Cesium handleZoom 的 _zoomWorldPosition = pickPosition：有地形层取真·射线 ∩ 地形，
      // 倾斜地形处比「h=0 求交再贴地形高」水平差可达数百米；天空 → 视场中心锚定，见 Camera.zoom）；
      // 按帧平滑铺开（每帧施加剩余量的 (1−0.8)、剩余量 ×0.8，几何级数收敛到入账总量 = 旧的一档 ×0.8 / ×1.25，
      // 与帧率无关）。
      const [nx, ny] = this._ndcOf(pos.x, pos.y);
      const anchor = camera.wheelAnchor(nx, ny);
      const delta = pos.deltaY * Viewer.WHEEL_ZOOM;
      if (this._zoomInertia) {
        this._zoomInertia.delta += delta;
        if (anchor) this._zoomInertia.anchor = anchor;
      } else {
        this._zoomInertia = { anchor, delta };
      }
    }, 'WHEEL');

    // ── Two-finger pinch → proportional zoom ───────────────────────────────
    handler.setInputAction((pos: PinchPosition) => {
      camera.cancelFlight(); // user input interrupts flyTo (T2.6)
      // Pinch apart → zoom in (negative delta), pinch together → zoom out
      camera.zoom((pos.lastDist - pos.dist) * 0.004);
    }, 'PINCH');

    // ── GPU pick on left click (only when a consumer registered onPick) ─────
    handler.setInputAction((pos: ScreenSpacePosition) => {
      if (!this.onPick) return;
      // Handler reports CSS pixels; scene.pick converts them to texels.
      this._scene
        .pick(pos.x, pos.y)
        .then((result) => this.onPick?.(result, pos))
        .catch((err: unknown) => console.error('[Viewer] GPU pick failed:', err));
    }, 'LEFT_CLICK');
  }
}

// Allow `camera.position.set(x, y, z)` by augmenting Cartesian3
declare module '../math/Cartesian3' {
  interface Cartesian3 {
    set(x: number, y: number, z: number): void;
  }
}

Cartesian3.prototype.set = function(x: number, y: number, z: number): void {
  this.x = x; this.y = y; this.z = z;
};

export default Viewer;
