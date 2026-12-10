/**
 * AutoQualityRuntime — 自动画质的运行时薄壳（GPU / DOM 相关部分；纯逻辑在 core/AutoQuality）。
 *
 * 大白话：控制器只会「算该降到第几档」，不知道怎么真的去改引擎。这个类负责三件事：
 * ① 把控制器的决定落到宿主身上（挑瓦片的标准、阴影图大小、渲染分辨率）；
 * ② 每一帧把「GPU 忙了多久 / 两帧隔了多久 / 主线程忙了多久 / 提交后多久算完」喂给控制器；
 * ③ 把稳定下来的档位记到 localStorage，下次开启直接从那儿起步。
 *
 * 专业版：不 import Scene——宿主以结构化对象（AutoQualityHost）注入，避免模块循环；
 * 控制器的全部时间由调用方传入（队列探针除外：它在提交后自己取当前时刻）。
 * GPU 时间戳只包住「被显示循环 armDisplayFrame() 点名的那一次 Scene.render()」：
 * SensorCam 等会在一帧内额外调 scene.render()，点名额一次即消耗，额外渲染不计时。
 *
 * 缺省关闭 = 零回归：不建任何 GPU 对象，armDisplayFrame / endFrame 首行早退，
 * beginFrameEncode 返回 -1，renderScale 恒为 1。
 * 设计文档：`.omc/plans/tier3/wave1-auto-quality.md` 4.3。
 */

import type { Context } from '../renderer/Context';
import { GpuFrameTimer } from '../renderer/GpuFrameTimer';
import {
  AUTO_QUALITY_CONSTANTS,
  AutoQualityController,
  buildQualityLadder,
  parseQualityMemory,
  serializeQualityMemory,
  type AutoQualityDebugSnapshot,
  type AutoQualityDecision,
  type AutoQualityMetrics,
  type AutoQualityOptions,
  type AutoQualityScreen,
  type QualityRung,
} from '../core/AutoQuality';
import type { SseScaledSource } from './SseScaledSource';

const C = AUTO_QUALITY_CONSTANTS;

/** 自动画质的宿主（由 Scene 实现；结构化类型，运行时不 import Scene）。 */
export interface AutoQualityHost {
  readonly globe: { sseScale: number };
  readonly shadow: { enabled: boolean; mapSize: number; setMapSize(px: number): void };
  /** 3D Tiles / OSGB 等不归 Globe 管的选层源（Scene 的注册表）。 */
  readonly lodSources: Iterable<SseScaledSource>;
  /**
   * 画布。后备缓冲尺寸（width / height）变化 = 时间线断裂；CSS 尺寸 + dpr = 记忆的屏幕指纹。
   * 可选：没有画布的测试桩仍可开启（不做断裂检测，指纹的 w / h 记 0）。
   */
  readonly canvas?: {
    readonly width: number; readonly height: number;
    readonly clientWidth?: number; readonly clientHeight?: number;
  };
  requestRender(): void;
}

/** 显示循环每个 rAF 交给 endFrame 的帧信息。 */
export interface AutoQualityFrameInfo {
  /** 本 rAF 是否调用了 scene.render()。 */
  rendered: boolean;
  /** 上一个 rAF 是否出了帧（帧间隔只在连续两帧都出帧时才有效）。 */
  prevRendered: boolean;
  /** 主线程本帧忙碌时长（ms）；未出帧记 NaN。 */
  cpuMs: number;
}

export class AutoQualityRuntime {
  private readonly _context: Context;
  private readonly _host: AutoQualityHost;
  private readonly _controller = new AutoQualityController();
  /** seq → 该帧的 nowMs（GPU 样本按所在帧的时刻归属，而不是到账时刻）。 */
  private readonly _seqFrame = new Float64Array(C.RING_SLOTS + 2).fill(Number.NaN);
  /** 运行时自己的日志行（存储失败等），与控制器日志合并输出。 */
  private readonly _ownLog: string[] = [];
  private _enabled = false;
  /** 已开启且控制器已 start。device 未初始化时开启会推迟到第一次 armDisplayFrame()。 */
  private _started = false;
  private _destroyed = false;
  private _budgetMs: number | 'auto' = 'auto';
  private _maxSseScale: number = C.MAX_SSE_SCALE;
  private _minRenderScale: number = C.RES_STEPS[C.RES_STEPS.length - 1] ?? 0.5;
  private _remember = false;
  private _timer: GpuFrameTimer | null = null;
  /** 显示循环点过名：下一次 beginFrameEncode 才计时（一次即消耗）。 */
  private _armed = false;
  private _seq = 0;
  private _pendingSeq = -1;
  private _pendingCopied = false;
  private _lastW = -1;
  private _lastH = -1;
  private _lastRenderedNow = -1;
  private _queueInFlight = false;
  private _applied: QualityRung | null = null;
  private _renderScale = 1;
  private _baseShadowSize = 0;
  /** 建当前阶梯时的宿主阴影开关（_start / _installLadder 记下；运行期间每帧比对，变了就换阶梯）。 */
  private _shadowEnabledSeen = false;
  private _ladder: QualityRung[] = [];
  private _measureUntilMs = 0;
  private _lastStepAtMs = 0;
  /** 已知存储里的记忆文本（开启时读入、写入后更新）；null = 没有 / 不可用。 */
  private _memoryRaw: string | null = null;
  /** localStorage 读写失败过一次（隐私模式 / 配额满 / 无存储）：之后不再尝试。 */
  private _storageBroken = false;

  /** 构造只记引用、不碰 context.device（可先于 initialize() 调用；GPU 对象在开启时才建）。 */
  constructor(context: Context, host: AutoQualityHost) {
    this._context = context;
    this._host = host;
  }

  // ── 公开 API（scene.autoQuality.*）────────────────────────────────────────

  get enabled(): boolean { return this._enabled; }
  set enabled(v: boolean) {
    if (v === this._enabled) return;
    this._enabled = v;
    if (v) this._start();
    else this._stop();
  }

  /** 预算（ms）或 'auto'（按刷新率算）。非有限或 ≤ 0 → RangeError（先校验后写入）。 */
  get budgetMs(): number | 'auto' { return this._budgetMs; }
  set budgetMs(v: number | 'auto') {
    this._controller.setBudget(v); // 越界在此抛 RangeError，此时运行时状态尚未改变
    this._budgetMs = v;
  }

  /** 最近一次评估的生效预算（ms）：'auto' 时 = max(下限, 0.8 × 显示帧估计)。 */
  get effectiveBudgetMs(): number { return this._controller.metrics.budgetMs; }

  /** SSE 系数上限（缺省 4；范围 (1, 16]）。生效即重建阶梯、保留下标，并把新含义的当前档重新下发。 */
  get maxSseScale(): number { return this._maxSseScale; }
  set maxSseScale(v: number) {
    // 先生成（越界在此抛 RangeError，此时运行时状态尚未改变），成功后才写入
    const ladder = buildQualityLadder({ maxSseScale: v, minRenderScale: this._minRenderScale, ...this._shadowConfig() });
    this._maxSseScale = v;
    this._installLadder(ladder);
  }

  /** 渲染分辨率下限（缺省 0.5；范围 [0.25, 1)）。 */
  get minRenderScale(): number { return this._minRenderScale; }
  set minRenderScale(v: number) {
    const ladder = buildQualityLadder({ maxSseScale: this._maxSseScale, minRenderScale: v, ...this._shadowConfig() });
    this._minRenderScale = v;
    this._installLadder(ladder);
  }

  /** 是否把稳定档位记进 localStorage（缺省 false）。中途打开时先读一次已存内容，避免无谓重写。 */
  get remember(): boolean { return this._remember; }
  set remember(v: boolean) {
    this._remember = v;
    if (v && this._started) this._memoryRaw = this._readMemoryRaw();
  }

  /** GPU 时间戳是否可用：device 已就绪且带 timestamp-query 特性（没申请 = false，自动走帧间隔回退）。 */
  get timingSupported(): boolean {
    return this._context.initialized && this._context.device?.features?.has('timestamp-query') === true;
  }

  /** 当前档下标（越大画质越低）。 */
  get rung(): number { return this._controller.rung; }
  /** 已下发到宿主的三个系数（从未下发 = 全 1）。 */
  get sseScale(): number { return this._applied?.sseScale ?? 1; }
  get shadowScale(): number { return this._applied?.shadowScale ?? 1; }
  /** 渲染分辨率系数：Viewer 逐帧轮询，变化才 _resizeCanvas。 */
  get renderScale(): number { return this._renderScale; }
  /** 最近一次评估的指标（只读引用）。 */
  get metrics(): Readonly<AutoQualityMetrics> { return this._controller.metrics; }
  /** 决策日志 + 运行时日志（最新在末尾，副本）。 */
  get log(): readonly string[] { return [...this._controller.log, ...this._ownLog]; }

  /** 保持开启，回第 0 档并重新预热、重开测量窗。 */
  reset(): void {
    if (!this._started) return;
    const now = performance.now();
    this._apply(this._controller.reset(now));
    this._measureUntilMs = Math.max(this._measureUntilMs, now + C.WARMUP_MS + C.MEASURE_MS);
  }

  /** 诊断快照（纯数据，真机验收用）。 */
  debugSnapshot(): AutoQualityDebugSnapshot {
    const now = performance.now();
    return {
      ...this._controller.snapshot(now),
      enabled: this._enabled,
      timingSupported: this.timingSupported,
      baseShadowSize: this._started ? this._baseShadowSize : this._host.shadow.mapSize,
      measureWindowRemainingMs: Math.max(0, this._measureUntilMs - now),
      log: [...this.log], // 快照契约是可变数组；getter 是只读数组，拷一份
    };
  }

  /**
   * 一次性配置（Viewer 初始化后调；可重复调）：写 budgetMs / maxSseScale / minRenderScale /
   * remember / touch，最后 enabled = opts.enabled ?? true。任一项越界 → RangeError，
   * 且此时尚未改动任何状态（先全部校验，再逐项写入）。
   */
  configure(opts: AutoQualityOptions): void {
    const budget = opts.budgetMs;
    if (budget !== undefined && budget !== 'auto' && (!Number.isFinite(budget) || budget <= 0)) {
      throw new RangeError(`budgetMs 须为有限正数或 'auto'，收到 ${String(budget)}`);
    }
    // 两个阶梯参数的越界校验由 buildQualityLadder 负责（它先校验后生成）
    buildQualityLadder({
      maxSseScale: opts.maxSseScale ?? this._maxSseScale,
      minRenderScale: opts.minRenderScale ?? this._minRenderScale,
      ...this._shadowConfig(),
    });
    if (budget !== undefined) this.budgetMs = budget;
    if (opts.maxSseScale !== undefined) this.maxSseScale = opts.maxSseScale;
    if (opts.minRenderScale !== undefined) this.minRenderScale = opts.minRenderScale;
    if (opts.remember !== undefined) this.remember = opts.remember;
    if (opts.touch !== undefined) this._controller.setTouch(opts.touch);
    this.enabled = opts.enabled ?? true;
  }

  // ── 仅供 Viewer / Scene 调用 ──────────────────────────────────────────────

  /** 显示循环在 scene.render() 之前点名；只有被点名的那一次 render() 才编码时间戳。 */
  armDisplayFrame(): void {
    if (!this._enabled) return;
    this._ensureStarted();
    this._armed = this._started;
  }

  /**
   * Scene.render() 建好 encoder 后、整帧命令之前调用。返回时间戳序号（≥ 0），
   * -1 = 本帧不计时（未开启 / 未被点名 / 时间戳不可用）。点名额一次即消耗。
   */
  beginFrameEncode(encoder: GPUCommandEncoder): number {
    if (!this._armed) return -1;
    this._armed = false;
    const timer = this._timer;
    if (!timer) {
      this._pendingSeq = -1;
      return -1;
    }
    const seq = this._seq++;
    timer.beginFrame(encoder, seq);
    this._pendingSeq = seq;
    this._pendingCopied = false;
    return seq;
  }

  /** 整帧命令编码之后、encoder.finish() 之前：帧尾时间戳 + resolve + 拷到 staging。 */
  endFrameEncode(encoder: GPUCommandEncoder, seq: number): void {
    if (seq < 0) return;
    const timer = this._timer;
    this._pendingCopied = timer ? timer.endFrame(encoder, seq) : false;
  }

  /**
   * Scene.render() 提交之后调用：时间戳回读（仅本帧确实拷贝了）+ 队列探针。队列探针无论有没有
   * 时间戳都做（帧间隔模式下队列积压同样要挡住上调），至多一个在途；seq < 0 时只做队列探针。
   */
  afterFrameSubmit(seq: number): void {
    if (!this._enabled || !this._started) return;
    if (seq >= 0 && seq === this._pendingSeq && this._pendingCopied) this._timer?.readback(seq);
    this._probeQueue();
  }

  /**
   * 显示循环每个 rAF 一次（出帧与否都调）。关闭时首行早退，剩余成本为零。
   * 顺序：⓪ 宿主阴影开关 → ① 时间线断裂 → ② 帧样本 → ③ 测量窗 → 记忆 → ④ 出帧才评估。
   */
  endFrame(nowMs: number, info: AutoQualityFrameInfo): void {
    if (!this._enabled) return;
    this._ensureStarted();
    if (!this._started) return; // 已开启但 device 未初始化：等 device 就绪后的下一次点名再启动
    this._syncShadowSwitch(); // ⓪ 阴影开关变了才换阶梯（没变 = 零动作）；出帧与否都查，换完自己请求帧
    const canvas = this._host.canvas;
    if (canvas && (canvas.width !== this._lastW || canvas.height !== this._lastH)) {
      this._lastW = canvas.width;
      this._lastH = canvas.height;
      this._controller.noteDiscontinuity(nowMs); // ① 画布后备缓冲尺寸变了（窗口 resize / 分辨率档）
    }
    if (info.rendered && this._lastRenderedNow >= 0 && nowMs - this._lastRenderedNow > C.GAP_MS) {
      this._controller.noteDiscontinuity(nowMs); // ① 两帧间隔超过 GAP_MS（切后台再回来）
    }
    // ② 帧间隔：只有「上一 rAF 也出了帧」时才有效，否则记 null（控制器按非法处理）
    const frameMs = info.rendered && info.prevRendered && this._lastRenderedNow >= 0
      ? nowMs - this._lastRenderedNow : null;
    if (info.rendered) this._lastRenderedNow = nowMs;
    const seq = this._pendingSeq;
    if (seq >= 0) {
      this._seqFrame[seq % this._seqFrame.length] = nowMs; // 本帧的时间戳样本到账时回查
      this._pendingSeq = -1;
    }
    this._controller.pushFrame({ nowMs, frameMs, cpuMs: info.rendered ? info.cpuMs : Number.NaN });
    if (nowMs < this._measureUntilMs) this._host.requestRender(); // ③ 测量窗（D9）：窗外不再请求帧
    this._rememberIfStable(nowMs);
    if (!info.rendered) return;                              // ④ 出帧才评估
    const d = this._controller.evaluate(nowMs);
    if (d) this._apply(d);
  }

  /** 释放 GPU 资源（Scene.destroy 调用）。在途的回读会随缓冲销毁被 reject，计时器内部已按预期处理。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._enabled = false;
    this._started = false;
    this._armed = false;
    this._pendingSeq = -1;
    this._measureUntilMs = 0;
    this._timer?.destroy();
    this._timer = null;
  }

  // ── 内部：开启 / 关闭 / 应用 ──────────────────────────────────────────────

  /** 已开启但尚未启动（开启时 device 未初始化）→ 现在启动。 */
  private _ensureStarted(): void {
    if (!this._started && this._enabled && !this._destroyed) this._start();
  }

  /** 开启：快照阴影基准、按当前阴影状态建阶梯、建计时器、从记忆档位起步、开测量窗。 */
  private _start(): void {
    if (this._started || this._destroyed || !this._context.initialized) return; // device 未初始化：推迟
    const now = performance.now();
    const shadow = this._host.shadow;
    this._baseShadowSize = shadow.mapSize; // 开启时的阴影图边长 = 基准（关闭时恒回它）
    this._shadowEnabledSeen = shadow.enabled; // 之后每帧比对宿主开关：变了就换阶梯（基准不动）
    this._ladder = buildQualityLadder({
      maxSseScale: this._maxSseScale,
      minRenderScale: this._minRenderScale,
      shadowEnabled: shadow.enabled,
      baseShadowSize: this._baseShadowSize,
    });
    this._controller.setLadder(this._ladder, now);
    this._memoryRaw = this._remember ? this._readMemoryRaw() : null;
    this._seqFrame.fill(Number.NaN);
    this._pendingSeq = -1;
    this._armed = false;
    this._started = true;
    this._lastRenderedNow = -1;
    this._lastStepAtMs = now;
    this._applied = null; // 尚未下发：第一条决策（或关闭恢复）全量下发
    const canvas = this._host.canvas;
    this._lastW = canvas ? canvas.width : -1;
    this._lastH = canvas ? canvas.height : -1;
    this._timer = this.timingSupported ? new GpuFrameTimer(this._context.device, C.RING_SLOTS) : null;
    if (this._timer) this._timer.onSample = (seq, gpuMs) => this._onGpuSample(seq, gpuMs);
    this._measureUntilMs = now + C.WARMUP_MS + C.MEASURE_MS;
    const startRung = this._remember
      ? parseQualityMemory(this._memoryRaw, this._screen(), this._ladder.length) : 0;
    const d = this._controller.start(now, startRung);
    if (d) this._apply(d); // 记忆档位 ≠ 0：立即下发
  }

  /** 关闭：恒回第 0 档（无条件全量下发），销毁计时器，清测量窗。 */
  private _stop(): void {
    if (!this._started) return;
    this._started = false;
    this._armed = false;
    this._pendingSeq = -1;
    this._measureUntilMs = 0;
    this._timer?.destroy();
    this._timer = null;
    this._applied = null;
    this._apply(this._controller.stop(performance.now()));
  }

  private _apply(d: AutoQualityDecision): void {
    this._applyRung(d.rung, d.atMs);
  }

  /** 把一档的三个系数下发到宿主（与上次下发的档比较，没变的不重复下发）。 */
  private _applyRung(r: QualityRung, atMs: number): void {
    const host = this._host;
    const prev = this._applied;
    if (!prev || r.sseScale !== prev.sseScale) {
      host.globe.sseScale = r.sseScale;                            // Globe 扇出地形 / 影像 / 披覆阈值
      for (const s of host.lodSources) s.setSseScale(r.sseScale);  // 3D Tiles / OSGB
    }
    if (!prev || r.shadowScale !== prev.shadowScale) {
      // 阴影关着时不碰阴影图；恢复（shadowScale = 1）恒执行
      if (host.shadow.enabled || r.shadowScale === 1) {
        const base = this._baseShadowSize || host.shadow.mapSize;
        host.shadow.setMapSize(Math.min(8192, Math.max(256, Math.round(base * r.shadowScale))));
      }
    }
    this._renderScale = r.renderScale; // Viewer 逐帧轮询，变化才 _resizeCanvas
    this._lastStepAtMs = atMs;
    this._applied = { sseScale: r.sseScale, shadowScale: r.shadowScale, renderScale: r.renderScale };
    if (this._started) this._measureUntilMs = Math.max(this._measureUntilMs, atMs + C.MEASURE_MS);
    host.requestRender(); // RRM 下让新系数下一帧就参与选层
  }

  /**
   * 换阶梯：保留下标（控制器钳到新长度），并把新含义的当前档重新下发，宿主与控制器保持一致。
   * 入参阶梯恒按宿主当前的阴影开关生成（两个 setter 与 _syncShadowSwitch 都经 _shadowConfig），
   * 所以装的时候把开关记进 _shadowEnabledSeen：下一帧的开关比对不会把同一次换阶梯再做一遍。
   * **日志盲区（第③波 I3 复审）**：本文件不写业务日志；若阴影开关的变化恰好被一次
   * `_installLadder` 吸收（页面先改 `shadow.enabled`、再调 `enabled` / `maxSseScale` /
   * `minRenderScale` 的 setter，或 `_start()` 读到新开关），下一帧 `_syncShadowSwitch` 比对不出
   * 变化、**不再单独留一次帧路径记录**。排查「阶梯里有没有阴影档 / 下发对不对」看 `shadowScale`
   * 与 `shadow.mapSize` 的实测值（或在此处临时加日志），别只查帧循环。
   */
  private _installLadder(ladder: QualityRung[]): void {
    this._ladder = ladder;
    this._shadowEnabledSeen = this._host.shadow.enabled;
    if (!this._started) return; // 未开启：开启时按当时的阴影状态重建
    const now = performance.now();
    this._controller.setLadder(ladder, now);
    const rung = ladder[this._controller.rung];
    if (rung) this._applyRung(rung, now);
  }

  /**
   * 宿主阴影开关与建当前阶梯时不一致（页面在自动画质运行期间才开 / 关阴影，例如 ?autoq=1 的页面
   * 在 init 末尾才 `shadow.enabled = true`）→ 按新状态换阶梯：保留下标、把新含义的当前档重新下发，
   * 语义同 maxSseScale / minRenderScale 的 setter。
   * - 基准 _baseShadowSize 不动——它就是「自动画质启动时的阴影图边长」。阴影关闭期间运行时不管
   *   阴影图，宿主的 mapSize 可能被缩过、也可能被页面改过，都不能当成基准。
   * - 关着时重建出的阶梯没有阴影档，_applyRung 不碰阴影图（当前档 shadowScale 回到 1 算恢复，恒执行）；
   *   之后阴影再开 → 再重建 → 当前档的 shadowScale ≠ 1 就按「基准 × shadowScale」下发一次。
   * - 没变 = 零动作（不重建、不记日志、不请求帧）。
   */
  private _syncShadowSwitch(): void {
    const enabled = this._host.shadow.enabled;
    const seen = this._shadowEnabledSeen;
    if (enabled === seen) return;
    // 已开启：_shadowConfig 的基准即 _baseShadowSize（启动时的快照）
    this._installLadder(buildQualityLadder({
      maxSseScale: this._maxSseScale,
      minRenderScale: this._minRenderScale,
      ...this._shadowConfig(),
    }));
    this._logOwn(`shadow enabled ${seen} → ${enabled}: ladder rebuilt (${this._ladder.length} rungs)`);
  }

  /** 生成阶梯用的阴影信息：开启期间用开启时的基准；否则取宿主当前值。 */
  private _shadowConfig(): { shadowEnabled: boolean; baseShadowSize: number } {
    return {
      shadowEnabled: this._host.shadow.enabled,
      baseShadowSize: this._started ? this._baseShadowSize : this._host.shadow.mapSize,
    };
  }

  // ── 内部：样本与记忆 ──────────────────────────────────────────────────────

  /** 时间戳到账：按 seq 回查它所在帧的时刻（查不到就丢弃），再喂给控制器。 */
  private _onGpuSample(seq: number, gpuMs: number): void {
    if (!this._enabled || !this._started) return;
    const frameNowMs = this._seqFrame[seq % this._seqFrame.length];
    if (Number.isNaN(frameNowMs)) return;
    this._controller.pushGpu({ frameNowMs, gpuMs });
  }

  /** 队列探针：提交 → 完成延迟。至多一个在途。 */
  private _probeQueue(): void {
    if (this._queueInFlight) return;
    const queue = this._context.device.queue as GPUQueue & { onSubmittedWorkDone?: () => Promise<unknown> };
    const done = queue?.onSubmittedWorkDone;
    if (typeof done !== 'function') return; // 没有 API（测试桩 / 旧实现）：没有队列信号，不报错
    this._queueInFlight = true;
    const t0 = performance.now();
    done.call(queue).then(
      () => {
        this._queueInFlight = false;
        if (this._enabled && this._started) {
          this._controller.pushQueue({ nowMs: t0, queueMs: performance.now() - t0 });
        }
      },
      (err: unknown) => {
        this._queueInFlight = false;
        if (this._destroyed) return; // 销毁后的拒绝属预期（同 GpuFrameTimer）
        console.warn('AutoQuality: onSubmittedWorkDone 被拒绝，丢弃本次队列样本', err);
      },
    );
  }

  /** 记忆：开启、距上次调档 ≥ REMEMBER_STABLE_MS、与已存不同 → 写入。 */
  private _rememberIfStable(nowMs: number): void {
    if (!this._remember || this._storageBroken || nowMs - this._lastStepAtMs < C.REMEMBER_STABLE_MS) return;
    const next = serializeQualityMemory({ rung: this._controller.rung, ...this._screen() });
    if (next === this._memoryRaw) return;
    try {
      if (typeof localStorage === 'undefined') throw new Error('当前环境没有 localStorage');
      localStorage.setItem(C.REMEMBER_KEY, next);
      this._memoryRaw = next;
    } catch (err) {
      this._storageBroken = true; // 只报一次，不逐帧重试
      this._logOwn(`remember：写入 localStorage 失败，已停用记忆（${err instanceof Error ? err.message : String(err)}）`);
    }
  }

  private _readMemoryRaw(): string | null {
    try {
      if (typeof localStorage === 'undefined') throw new Error('当前环境没有 localStorage');
      return localStorage.getItem(C.REMEMBER_KEY);
    } catch (err) {
      this._storageBroken = true;
      this._logOwn(`remember：读取 localStorage 失败，已停用记忆（${err instanceof Error ? err.message : String(err)}）`);
      return null;
    }
  }

  /** 屏幕指纹：画布 CSS 尺寸 × 设备像素比（不含 renderScale）；没有 CSS 尺寸（离屏 / 测试桩）退回后备缓冲尺寸。 */
  private _screen(): AutoQualityScreen {
    const canvas = this._host.canvas;
    const w = canvas?.clientWidth || canvas?.width || 0;
    const h = canvas?.clientHeight || canvas?.height || 0;
    const dpr = typeof devicePixelRatio === 'number' && devicePixelRatio > 0 ? devicePixelRatio : 1;
    return { w, h, dpr };
  }

  private _logOwn(line: string): void {
    this._ownLog.push(line);
    while (this._ownLog.length > C.LOG_SIZE) this._ownLog.shift();
  }
}
