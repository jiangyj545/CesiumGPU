/**
 * SceneReadiness — 场景就绪信号（`scene.whenReady()`）的纯逻辑核心。
 *
 * 判据（每渲染帧采样一次，采样点在 `Scene.render()` 提交之后）：
 *
 * ```
 * ready = prepared && !destroyed && framesRendered >= 1
 *         && imagery.settled
 *         && (!includeTerrain  || terrain.settled)
 *         && (!includeTilesets || tilesets.requested === 0)
 *         && (!includeTaa      || !taa.enabled || !taa.needsMoreFrames)
 * ```
 *
 * 并要求连续 `stableFrames` 个渲染帧都满足（防上传 / 选层在帧间闪一下即判完成）。
 *
 * 按需渲染（`Viewer({ requestRenderMode: true })`）：没人要帧时 `Scene.render()` 不跑，
 * `globe.update → ImageryLayer._flushUploads` 不执行，取回的位图永远排在上传队列里，
 * `completeness.settled` 永不成立。所以本类在「有等待者且未就绪」时自己调
 * `source.requestFrame()` 泵帧（每个渲染帧请求下一帧）；距上次「进度签名」变化超过
 * `stallMs` 时以 `stalled:true` 提前返回并停泵（顶行黑瓦等 `settled` 永不成立的视野
 * 不至于空转到 `timeoutMs`）。
 *
 * 纯逻辑 + 依赖注入：不 import 任何引擎模块，node 直接可测（定位同 `RenderScheduler`）。
 */

/** 影像来源的完成度快照（映射自 `ImageryLayer.completeness`）。 */
export interface SceneImageryReadiness {
  settled: boolean;
  selected: number;
  own: number;
  fallback: number;
  missing: number;
  inFlight: number;
  pendingUploads: number;
  drapePending: number;
  failed: number;
}

/** 地形来源快照（`globe.terrainLayer === null` 时 attached=false、settled=true）。 */
export interface SceneTerrainReadiness {
  attached: boolean;
  settled: boolean;
  inFlight: number;
  /** 渲染集里「用祖先网格凑数」的瓦片数（`TerrainRenderTile.ancestorLevels > 0`）。 */
  fallbackTiles: number;
  pendingNotifications: number;
}

/** 3D Tiles / OSGB 来源快照（只统计带数值 `stats.requested` 的已登记 LOD 源）。 */
export interface SceneTilesetsReadiness {
  tracked: number;
  requested: number;
  settled: boolean;
}

/** TAA 来源快照（`scene.taa` 未创建 / 关闭时恒为「不需要更多帧」）。 */
export interface SceneTaaReadiness {
  enabled: boolean;
  needsMoreFrames: boolean;
  contentAge: number;
  settleFrames: number;
}

/** `scene.whenReady()` 选项（全部可省略）。 */
export interface SceneReadyOptions {
  /**
   * 超时（墙钟毫秒，缺省 15000）。到点返回 `timedOut:true`，不抛错。
   * 夹到 `[0, 2147483647]`：`Infinity`（以及任何超过该上限的值）取上限，而不是静默换缺省
   * （`setTimeout` 延时超过 32 位上限会溢出成立即触发）；`undefined` / `NaN` 用缺省；
   * 负值 / `-Infinity` 取 0（立即超时）。
   */
  timeoutMs?: number;
  /** 需要连续满足判据的渲染帧数（缺省 2，最小 1；非有限值用缺省）。 */
  stableFrames?: number;
  /**
   * 进度签名停滞多久判 `stalled`（毫秒，缺省 5000；0 = 关闭停滞检测；非有限值用缺省）。
   * 只差 TAA 收敛帧（已纳入的非 TAA 判据全满足）时不判停滞：TAA 自有催帧，相机持续运动
   * 会一直不收敛——那不是流送停滞，一直动到头由 `timeoutMs` 超时表达。
   */
  stallMs?: number;
  /** 是否把地形网格纳入判据（缺省 false；快照里始终可见 `terrain`）。 */
  includeTerrain?: boolean;
  /** 是否把已登记瓦片集的在途请求纳入判据（缺省 false）。 */
  includeTilesets?: boolean;
  /** 是否等 TAA 收敛帧（缺省 true；TAA 关闭时恒真）。 */
  includeTaa?: boolean;
}

/**
 * `whenReady()` 的结果 / `scene.readiness` 的快照（两者同结构）。
 * 超时、已销毁、停滞都通过本对象表达，Promise 永不 reject。
 */
export interface SceneReadyResult {
  ready: boolean;
  timedOut: boolean;
  destroyed: boolean;
  stalled: boolean;
  /**
   * 还差的瓦片数：
   * `影像 fallback + missing（renderLayer）+ 地形 fallbackTiles（纳入时）+
   * 瓦片集 requested 之和（纳入时）`。
   * **不含在途请求**：影像 / 地形的在途下载与待上传数见 `imagery.inFlight` /
   * `imagery.pendingUploads` / `imagery.drapePending` / `terrain.inFlight`
   * （在途很多时 `pendingTiles` 仍可能为 0 —— 它数的是「凑数 / 缺图」的瓦片）。
   */
  pendingTiles: number;
  /** Scene 已提交的渲染帧总数（含 `temporal:false` 的传感器帧）。 */
  framesRendered: number;
  /** 从调用到返回的墙钟毫秒（`scene.readiness` 恒为 0）。 */
  waitedMs: number;
  imagery: SceneImageryReadiness;
  terrain: SceneTerrainReadiness;
  tilesets: SceneTilesetsReadiness;
  taa: SceneTaaReadiness;
}

/** `scene.readiness` 返回的即时应答快照（与 {@link SceneReadyResult} 同结构）。 */
export type SceneReadinessSnapshot = SceneReadyResult;

/** 宿主（`Scene`）注入的只读数据源 + 泵帧钩子。 */
export interface SceneReadinessSource {
  prepared(): boolean;
  destroyed(): boolean;
  framesRendered(): number;
  imagery(): SceneImageryReadiness;
  terrain(): SceneTerrainReadiness;
  tilesets(): SceneTilesetsReadiness;
  taa(): SceneTaaReadiness;
  /** 请求渲染下一帧（缺省接到 `Scene.requestRender()`）。 */
  requestFrame(): void;
}

const DEFAULT_TIMEOUT_MS = 15_000;
const DEFAULT_STABLE_FRAMES = 2;
const DEFAULT_STALL_MS = 5_000;
/** `setTimeout` 延时上限（32 位有符号毫秒）：超过会被宿主溢出成立即触发，故夹到该值。 */
const MAX_TIMEOUT_MS = 2_147_483_647;
/** 按消息去重的告警条数上限：消息带变化内容时不会无限累积（装满后清空重新计）。 */
const MAX_REPORTED_ERROR_MESSAGES = 16;

type ResolvedOptions = Required<SceneReadyOptions>;

interface SourceSnapshot {
  imagery: SceneImageryReadiness;
  terrain: SceneTerrainReadiness;
  tilesets: SceneTilesetsReadiness;
  taa: SceneTaaReadiness;
}

interface Waiter {
  options: ResolvedOptions;
  startedAt: number;
  streak: number;
  lastProgressAt: number;
  lastSignature: string;
  timer: ReturnType<typeof setTimeout> | null;
  resolve: (result: SceneReadyResult) => void;
  done: boolean;
}

interface ResultFlags {
  timedOut?: boolean;
  destroyed?: boolean;
  stalled?: boolean;
}

function clampNumber(value: number | undefined, fallback: number, min: number): number {
  if (value === undefined || !Number.isFinite(value)) return fallback;
  return Math.max(min, Math.floor(value));
}

/**
 * 超时归一化：夹到 `[0, MAX_TIMEOUT_MS]`。`undefined` / `NaN` 用缺省；`Infinity`（以及任何
 * 超过上限的有限值）取上限值，不静默换缺省；负值 / `-Infinity` 取 0（立即超时）。
 */
function normalizeTimeoutMs(value: number | undefined): number {
  if (value === undefined || Number.isNaN(value)) return DEFAULT_TIMEOUT_MS;
  if (value === Number.POSITIVE_INFINITY) return MAX_TIMEOUT_MS;
  if (value === Number.NEGATIVE_INFINITY) return 0;
  return Math.min(MAX_TIMEOUT_MS, Math.max(0, Math.floor(value)));
}

function normalizeOptions(options?: SceneReadyOptions): ResolvedOptions {
  const o = options ?? {};
  return {
    timeoutMs: normalizeTimeoutMs(o.timeoutMs),
    stableFrames: clampNumber(o.stableFrames, DEFAULT_STABLE_FRAMES, 1),
    stallMs: clampNumber(o.stallMs, DEFAULT_STALL_MS, 0),
    includeTerrain: o.includeTerrain === true,
    includeTilesets: o.includeTilesets === true,
    includeTaa: o.includeTaa !== false,
  };
}

function pendingTileCount(snapshot: SourceSnapshot, options: ResolvedOptions): number {
  return (
    snapshot.imagery.fallback +
    snapshot.imagery.missing +
    (options.includeTerrain ? snapshot.terrain.fallbackTiles : 0) +
    (options.includeTilesets ? snapshot.tilesets.requested : 0)
  );
}

/** 停滞检测的「进度签名」：这些计数任一变 = 流送有进展。 */
function progressSignature(snapshot: SourceSnapshot): string {
  const i = snapshot.imagery;
  const t = snapshot.terrain;
  return [
    i.fallback, i.missing, i.inFlight, i.pendingUploads, i.drapePending,
    t.inFlight, t.fallbackTiles, t.pendingNotifications,
    snapshot.tilesets.requested,
  ].join('|');
}

/**
 * 数据源读取失败时的保守快照：影像判据不成立（其余计数读不到，置 0）。
 * 任何调用方都不可能因它得到 `ready:true`。
 */
function unknownSnapshot(): SourceSnapshot {
  return {
    imagery: {
      settled: false, selected: 0, own: 0, fallback: 0, missing: 0,
      inFlight: 0, pendingUploads: 0, drapePending: 0, failed: 0,
    },
    terrain: { attached: false, settled: true, inFlight: 0, fallbackTiles: 0, pendingNotifications: 0 },
    tilesets: { tracked: 0, requested: 0, settled: true },
    taa: { enabled: false, needsMoreFrames: false, contentAge: 0, settleFrames: 0 },
  };
}

/** 纯兜底结果（不触碰数据源）：恒 `ready:false`，结局由 flags 表达。 */
function unknownResult(waitedMs: number, flags: ResultFlags): SceneReadyResult {
  const snapshot = unknownSnapshot();
  return {
    ready: false,
    timedOut: flags.timedOut === true,
    destroyed: flags.destroyed === true,
    stalled: flags.stalled === true,
    pendingTiles: 0,
    framesRendered: 0,
    waitedMs,
    imagery: snapshot.imagery,
    terrain: snapshot.terrain,
    tilesets: snapshot.tilesets,
    taa: snapshot.taa,
  };
}

/**
 * 场景就绪信号。宿主（`Scene`）只负责注入数据源并逐帧调 {@link onFrame}；
 * 等待者生命周期、稳定帧计数、停滞检测与泵帧全在本类。
 *
 * - 可重复调用：每次 `whenReady()` 独立计稳定帧 / 超时 / 停滞；
 * - 已销毁：立即以 `destroyed:true` 返回；
 * - 永不 reject：超时 / 停滞 / 销毁都走结果对象；
 * - 零渲染影响的结构性保证：数据源 getter 抛错按「未就绪」处理（影像判据不成立），
 *   {@link whenReady} 不 reject、{@link onFrame} 不向 `Scene.render()` 抛错；失败按消息去重
 *   `console.warn`（同一条只报一次、不同缺陷各报一次，不逐帧刷屏），等待者最终由停滞 /
 *   超时 / 销毁收尾。
 */
export class SceneReadiness {
  private readonly _source: SceneReadinessSource;
  private readonly _now: () => number;
  private readonly _waiters: Waiter[] = [];
  /** 已告警过的错误消息（按消息去重：同一条只报一次、不同缺陷各报一次；条数有上限）。 */
  private _reportedErrors = new Set<string>();

  /**
   * @param source 宿主的只读数据源 + 泵帧钩子。
   * @param now 单调时钟（毫秒；缺省 `performance.now`，测试可注入手动时钟）。
   */
  constructor(source: SceneReadinessSource, now: () => number = () => performance.now()) {
    this._source = source;
    this._now = now;
  }

  /** 当前注册中的等待者数（诊断 / 测试）。 */
  get waiterCount(): number {
    return this._waiters.length;
  }

  /**
   * 等待场景就绪。返回的 Promise 永不 reject：超时、已销毁、停滞都以结果对象表达；
   * 数据源读取失败按「未就绪」处理（影像判据不成立），等待者由停滞 / 超时收尾。
   * 调用即注册等待者并请求一帧（按需渲染下静止场景不会自己出帧）。
   */
  whenReady(options?: SceneReadyOptions): Promise<SceneReadyResult> {
    const opts = normalizeOptions(options);
    const startedAt = this._now();
    if (this._isDestroyed(false)) {
      return Promise.resolve(this._buildResult(startedAt, startedAt, opts, { destroyed: true }));
    }
    return new Promise<SceneReadyResult>((resolve) => {
      let waiter: Waiter | null = null;
      try {
        waiter = {
          options: opts,
          startedAt,
          streak: 0,
          lastProgressAt: startedAt,
          lastSignature: progressSignature(this._safeSample()),
          timer: null,
          resolve,
          done: false,
        };
        const registered = waiter;
        registered.timer = setTimeout(() => {
          this._finish(
            registered,
            this._buildResult(this._now(), registered.startedAt, registered.options, { timedOut: true }),
          );
        }, opts.timeoutMs);
        this._waiters.push(registered);
        this._requestFrameSafely();
      } catch (error) {
        // 结构性保证：注册阶段的任何意外异常都转成结果对象，Promise 不 reject
        // （数据源读取失败已在 _safeSample / _requestFrameSafely 内按未就绪处理，不会走到这里）。
        this._reportError(error);
        if (waiter !== null) this._dequeue(waiter);
        resolve(unknownResult(this._elapsedSince(startedAt), { stalled: true }));
      }
    });
  }

  /**
   * 即时应答快照：不发请求帧、不注册等待者、不计 `waitedMs`。
   * `ready` 是「此刻判据全满足」的即时判定（不要求稳定帧）。
   */
  snapshot(options?: SceneReadyOptions): SceneReadinessSnapshot {
    const opts = normalizeOptions(options);
    const now = this._now();
    return this._buildResult(now, now, opts, {});
  }

  /**
   * 场景销毁时调用：全部等待者立即以 `destroyed:true` 返回并清掉计时器。
   * 幂等（无等待者时无事发生）。
   */
  destroyAll(): void {
    const waiters = this._waiters.splice(0);
    for (const waiter of waiters) {
      if (waiter.done) continue;
      this._dequeue(waiter);
      waiter.resolve(this._buildResult(this._now(), waiter.startedAt, waiter.options, { destroyed: true }));
    }
  }

  /**
   * 每帧采样点（`Scene.render()` 提交之后调用）。无等待者时首行早退；
   * `temporal:false` 的传感器帧只计帧（由宿主计数），不采样、不解锁、不泵帧。
   */
  onFrame(temporal = true): void {
    if (this._waiters.length === 0) return;
    if (!temporal) return;

    try {
      this._sampleFrame();
    } catch (error) {
      // 结构性保证：采样 / 判定期间的任何异常都不能冒泡出 Scene.render()。
      // 本帧不解锁任何等待者（按未就绪处理），也不续泵——由各等待者的超时计时器兜底收尾。
      // 数据源 getter 抛错已在 _safeSample / _read 内按未就绪处理，不会走到这里。
      this._reportError(error);
    }
  }

  /** onFrame 的主体：采样 → 逐等待者判稳定帧 / 停滞 → 仍有等待者则泵下一帧。 */
  private _sampleFrame(): void {
    const now = this._now();
    const snapshot = this._safeSample();
    const canBeReady = !this._isDestroyed(false)
      && this._read(() => this._source.prepared() === true, false)
      && this._read(() => this._source.framesRendered(), 0) >= 1;

    for (const waiter of this._waiters.slice()) {
      if (waiter.done) continue;
      const satisfied = canBeReady && this._criteriaSatisfied(snapshot, waiter.options);

      if (satisfied) {
        waiter.streak++;
        if (waiter.streak >= waiter.options.stableFrames) {
          this._finish(
            waiter,
            this._buildResult(now, waiter.startedAt, waiter.options, {}, snapshot),
          );
          continue;
        }
      } else {
        waiter.streak = 0;
        // 只差 TAA 收敛帧时不判停滞：TAA 自有催帧，相机持续运动就一直不收敛——那不是流送停滞，
        // 一直动到头由 timeoutMs 超时表达（内容一旦有变化，签名变化会重置停滞基准）。
        const onlyTaaPending = canBeReady && this._contentSatisfied(snapshot, waiter.options);
        if (waiter.options.stallMs > 0 && !onlyTaaPending) {
          const signature = progressSignature(snapshot);
          if (signature !== waiter.lastSignature) {
            // 有进展：刷新停滞基准，不判停。
            waiter.lastSignature = signature;
            waiter.lastProgressAt = now;
          } else if (now - waiter.lastProgressAt >= waiter.options.stallMs) {
            this._finish(
              waiter,
              this._buildResult(now, waiter.startedAt, waiter.options, { stalled: true }, snapshot),
            );
            continue;
          }
        }
      }
    }

    // 还有等待者 → 泵下一帧（按需渲染下瓦片上传只在渲染帧里发生）。
    if (this._waiters.length > 0) this._requestFrameSafely();
  }

  /** 读一次完整快照；任一数据源 getter 抛错 → 保守快照（影像判据不成立）并报告。 */
  private _safeSample(): SourceSnapshot {
    try {
      return this._sampleSource();
    } catch (error) {
      this._reportError(error);
      return unknownSnapshot();
    }
  }

  private _sampleSource(): SourceSnapshot {
    return {
      imagery: this._source.imagery(),
      terrain: this._source.terrain(),
      tilesets: this._source.tilesets(),
      taa: this._source.taa(),
    };
  }

  /** 读一个标量数据源：抛错按保守值处理并报告，不让异常冒泡到帧 / 计时器回调 / Promise。 */
  private _read<T>(read: () => T, fallback: T): T {
    try {
      return read();
    } catch (error) {
      this._reportError(error);
      return fallback;
    }
  }

  /** 是否已销毁（结局已带销毁位时不再读数据源）。 */
  private _isDestroyed(alreadyDestroyed: boolean): boolean {
    return alreadyDestroyed || this._read(() => this._source.destroyed() === true, false);
  }

  /** 泵一帧；泵钩子抛错不冒泡（等待者由停滞 / 超时收尾）。 */
  private _requestFrameSafely(): void {
    try {
      this._source.requestFrame();
    } catch (error) {
      this._reportError(error);
    }
  }

  /** 数据源 / 内部异常的统一出口：按消息去重告警（不逐帧刷屏），不静默吞掉。 */
  private _reportError(error: unknown): void {
    const message = error instanceof Error ? error.message : String(error);
    if (this._reportedErrors.has(message)) return;
    if (this._reportedErrors.size >= MAX_REPORTED_ERROR_MESSAGES) this._reportedErrors.clear();
    this._reportedErrors.add(message);
    console.warn(`SceneReadiness: 读取就绪数据源失败（按未就绪处理）：${message}`);
  }

  private _elapsedSince(startedAt: number): number {
    return Math.max(0, Math.round(this._now() - startedAt));
  }

  /** 已纳入的非 TAA 判据是否全部满足（影像 + 可选地形 / 瓦片集）。 */
  private _contentSatisfied(snapshot: SourceSnapshot, options: ResolvedOptions): boolean {
    if (!snapshot.imagery.settled) return false;
    if (options.includeTerrain && !snapshot.terrain.settled) return false;
    if (options.includeTilesets && snapshot.tilesets.requested !== 0) return false;
    return true;
  }

  private _criteriaSatisfied(snapshot: SourceSnapshot, options: ResolvedOptions): boolean {
    if (!this._contentSatisfied(snapshot, options)) return false;
    if (options.includeTaa && snapshot.taa.enabled && snapshot.taa.needsMoreFrames) return false;
    return true;
  }

  private _buildResult(
    now: number,
    startedAt: number,
    options: ResolvedOptions,
    flags: ResultFlags,
    snapshot: SourceSnapshot = this._safeSample(),
  ): SceneReadyResult {
    const destroyed = this._isDestroyed(flags.destroyed === true);
    const blocked = flags.timedOut === true || flags.stalled === true;
    const frames = this._read(() => this._source.framesRendered(), 0);
    const framesRendered = Number.isFinite(frames) ? frames : 0;
    const settled = !destroyed
      && this._read(() => this._source.prepared() === true, false)
      && framesRendered >= 1
      && this._criteriaSatisfied(snapshot, options);
    return {
      ready: settled && !blocked,
      timedOut: flags.timedOut === true,
      destroyed,
      stalled: flags.stalled === true,
      pendingTiles: pendingTileCount(snapshot, options),
      framesRendered,
      waitedMs: Math.max(0, Math.round(now - startedAt)),
      imagery: snapshot.imagery,
      terrain: snapshot.terrain,
      tilesets: snapshot.tilesets,
      taa: snapshot.taa,
    };
  }

  private _finish(waiter: Waiter, result: SceneReadyResult): void {
    if (waiter.done) return;
    this._dequeue(waiter);
    waiter.resolve(result);
  }

  /** 出队并清计时器（不决议；幂等）。 */
  private _dequeue(waiter: Waiter): void {
    waiter.done = true;
    if (waiter.timer !== null) {
      clearTimeout(waiter.timer);
      waiter.timer = null;
    }
    const index = this._waiters.indexOf(waiter);
    if (index >= 0) this._waiters.splice(index, 1);
  }
}
