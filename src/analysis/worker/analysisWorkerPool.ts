/**
 * analysisWorkerPool.ts —— 分析 Worker 池：队列 / 状态机 / 取消 / 超时 / 降级 / 空闲回收 / 统计。
 * 硬规则见设计稿 .omc/plans/analysis-worker-host.md 3.4/3.5。
 */

import { isKnownAnalysisKind, runAnalysisJob } from './analysisJobs';
import { resolveWorkerUrl } from '../../sensors/workerUrl';
import {
  AnalysisProtocolError,
  ANALYSIS_PROTOCOL,
  ANALYSIS_RASTER_FIELDS,
  prepareRequestTransfers,
  estimatePayloadBytes,
  rebuildError,
  validateResult,
} from './analysisProtocol';
import type {
  AnalysisCancelMessage,
  AnalysisErrorMessage,
  AnalysisJobKind,
  AnalysisPayload,
  AnalysisProgressMessage,
  AnalysisRequestMessage,
  AnalysisResult,
  AnalysisResultMessage,
  AnalysisWorkerToMainMessage,
} from './analysisProtocol';

/** 分析 Worker 地址覆盖值（模块级，独立于传感器的 configureSensorWorkerUrl）。 */
let analysisWorkerUrlOverride: string | null = null;

/** 显式指定分析 Worker 地址（null / 空串恢复默认相对解析；非 string/null 抛 TypeError）。
 *  需在首次 run/warmup/usesWorkers 之前调用；已创建的槽位不受后续配置影响（与 sensor 同规）。 */
export function configureAnalysisWorkerUrl(workerUrl: string | null): void {
  if (workerUrl !== null && typeof workerUrl !== 'string') {
    throw new TypeError('configureAnalysisWorkerUrl: workerUrl 必须是字符串或 null');
  }
  const trimmed = workerUrl === null ? '' : workerUrl.trim();
  analysisWorkerUrlOverride = trimmed.length > 0 ? trimmed : null;
}

/** 读取分析 Worker 地址覆盖值（未设置返回 null）。 */
export function getAnalysisWorkerUrlOverride(): string | null {
  return analysisWorkerUrlOverride;
}

/**
 * Vite `?worker&url` 资产表（与 sensorWorkerPool 同法）：lib 构建产出
 * `./assets/analysis.worker-*.js` 相对字面量，运行时经 resolveWorkerUrl 以库文件目录为基准解析。
 * vitest node 环境下该 glob 可导入但形态未知，故槽位创建时有 assetUrl 用之、无则用字面量兜底。
 */
const ANALYSIS_WORKER_ASSET_URLS: Record<string, string> = import.meta.glob('./analysis.worker.ts', {
  query: '?worker&url',
  import: 'default',
  eager: true,
}) as Record<string, string>;

/** 池需要的最小 Worker 接口（测试注入假 Worker 用）。 */
export interface AnalysisWorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
  onmessage: ((ev: MessageEvent) => void) | null;
  onerror: ((ev: ErrorEvent) => void) | null;
  onmessageerror: ((ev: MessageEvent) => void) | null;
}

/** Worker 工厂：slot 序号 + 解析后的 workerUrl（测试断言覆盖值是否生效）。 */
export type AnalysisWorkerFactory = (slot: number, info: { workerUrl: string }) => AnalysisWorkerLike;

/** 一次 run() 的可选参数。 */
export interface AnalysisRunOptions {
  /** 取消信号；排队中取消直接出队，运行中协作取消 + 100 ms 硬杀。 */
  signal?: AbortSignal;
  /** 进度回调（0/1 不节流；其余按 50 ms 节流）。 */
  onProgress?: (p: { fraction: number; stage: string }) => void;
  /** 单条作业超时（ms）；缺省 120000，0 = 不限时。到期 reject TimeoutError。
   *  - worker 模式：排队 ≤ timeoutMs，派发时重置再计执行 ≤ timeoutMs（两段各自计时）。
   *  - inline 模式：入队起绝对截止（排队 + 执行 ≤ timeoutMs）。 */
  timeoutMs?: number;
  /** true = 输入 TypedArray 缓冲 transfer 给 worker（之后调用方不可再读）；缺省 false（拷贝）。 */
  transferInputs?: boolean;
  /** 指定池；缺省共享单例。仅便捷函数读取，池自身 run() 忽略它。 */
  pool?: AnalysisWorkerPool;
}

/** 池统计快照。 */
export interface AnalysisPoolStats {
  queued: number;
  running: number;
  workers: number;
  completed: number;
  failed: number;
  cancelled: number;
  fallbacks: number;
}

/** 池构造参数。 */
export interface AnalysisWorkerPoolOptions {
  poolSize?: number;
  queueLimit?: number;
  queueBytesLimit?: number;
  idleTimeoutMs?: number;
  readyTimeoutMs?: number;
  workerFactory?: AnalysisWorkerFactory;
  mode?: 'auto' | 'inline';
}

/** 内部任务状态（queued → dispatched → running → settled，单向不回退）。 */
type AnalysisTaskState = 'queued' | 'dispatched' | 'running' | 'settled';
/** 结算原因（abort/timeout 走协作取消 + 硬杀路径）。 */
type AnalysisPendingReason = 'abort' | 'timeout';

/** 池内部任务记录。 */
interface AnalysisTask {
  id: number;
  kind: AnalysisJobKind;
  payload: unknown;
  opts: AnalysisRunOptions;
  state: AnalysisTaskState;
  bytes: number;
  transferRequested: boolean;
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
  timeoutTimer: ReturnType<typeof setTimeout> | null;
  hardKillTimer: ReturnType<typeof setTimeout> | null;
  pendingReason: AnalysisPendingReason | null;
  slot: WorkerSlot | null;
  abortListener: (() => void) | null;
  /** 入队时刻（inline 完成时检查 deadline 用）。 */
  enqueueAt: number;
  /** 绝对截止时刻（timeoutMs>0 时为 enqueueAt + timeoutMs；0 = 不限时为 null）。 */
  deadlineMs: number | null;
}

/** 池内部 worker 槽位记录。 */
interface WorkerSlot {
  index: number;
  worker: AnalysisWorkerLike;
  ready: boolean;
  readyTimer: ReturnType<typeof setTimeout> | null;
  current: AnalysisTask | null;
  idleTimer: ReturnType<typeof setTimeout> | null;
}

const DEFAULT_QUEUE_LIMIT = 32;
const DEFAULT_QUEUE_BYTES_LIMIT = 128 * 1024 * 1024;
const DEFAULT_IDLE_TIMEOUT_MS = 30_000;
const DEFAULT_READY_TIMEOUT_MS = 5_000;
const DEFAULT_TIMEOUT_MS = 120_000;
const CANCEL_HARD_KILL_MS = 100;

/** 构造 AbortError（不用 DOMException：其 code 只读，赋值会抛 TypeError）。 */
function makeAbortError(): Error {
  const err = new Error('分析作业已取消') as Error & { code: string };
  err.name = 'AbortError';
  err.code = 'ABORTED';
  return err;
}

/** 构造 TimeoutError（同上）。 */
function makeTimeoutError(): Error {
  const err = new Error('分析作业超时') as Error & { code: string };
  err.name = 'TimeoutError';
  err.code = 'TIMEOUT';
  return err;
}

/**
 * 主线程侧输入预处理：栅格字段里的 number[] 转 Float64Array（双精度无损；
 * 空洞经迭代器变 undefined 再变 NaN，与同步路径「非有限数即 NoData」等价）。
 * 只有发生转换才浅拷贝 payload，不修改调用方对象。
 */
function normalizePayload(kind: AnalysisJobKind, payload: unknown): unknown {
  if (payload === null || typeof payload !== 'object') return payload;
  const fields = ANALYSIS_RASTER_FIELDS[kind];
  if (fields.length === 0) return payload;
  const src = payload as Record<string, unknown>;
  let copy: Record<string, unknown> | null = null;
  for (const field of fields) {
    const value = src[field];
    if (!Array.isArray(value)) continue;
    if (copy === null) copy = { ...src };
    copy[field] = Float64Array.from(value as number[]);
  }
  return copy === null ? payload : copy;
}

/**
 * 分析 Worker 池。生命周期独立于渲染对象（引擎级共享单例由 asyncAnalysis 提供）；
 * 同一 worker 同时只跑 1 条作业；空闲超时 terminate，下次请求懒重建。
 */
export class AnalysisWorkerPool {
  private readonly _poolSize: number;
  private readonly _queueLimit: number;
  private readonly _queueBytesLimit: number;
  private readonly _idleTimeoutMs: number;
  private readonly _readyTimeoutMs: number;
  private readonly _workerFactory: AnalysisWorkerFactory | undefined;
  private readonly _mode: 'auto' | 'inline';
  private readonly _queue: AnalysisTask[] = [];
  private readonly _inlineQueue: AnalysisTask[] = [];
  private readonly _slots: WorkerSlot[] = [];
  private _queueBytes = 0;
  private _nextId = 1;
  private _disposed = false;
  private _inlineOnly = false;
  private _useInlineFallback = false;
  private _inlineRunning = 0;
  private _inlinePumpScheduled = false;
  private _dispatching = false;
  private _completed = 0;
  private _failed = 0;
  private _cancelled = 0;
  private _fallbacks = 0;

  constructor(opts: AnalysisWorkerPoolOptions = {}) {
    const hw = typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 4;
    const requested = opts.poolSize ?? Math.max(1, hw >> 1);
    this._poolSize = Math.max(1, Math.min(4, Math.floor(requested)));
    this._queueLimit = Math.max(0, Math.floor(opts.queueLimit ?? DEFAULT_QUEUE_LIMIT));
    this._queueBytesLimit = Math.max(0, opts.queueBytesLimit ?? DEFAULT_QUEUE_BYTES_LIMIT);
    this._idleTimeoutMs = Math.max(0, opts.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS);
    this._readyTimeoutMs = Math.max(1, opts.readyTimeoutMs ?? DEFAULT_READY_TIMEOUT_MS);
    this._workerFactory = opts.workerFactory;
    this._mode = opts.mode === 'inline' ? 'inline' : 'auto';
    if (this._mode === 'inline') this._inlineOnly = true;
  }

  /** 预建 worker 槽位（inline 模式无效但无害）。 */
  warmup(): void {
    if (this._disposed) return;
    this._ensureInit();
    if (this._inlineOnly || this._useInlineFallback) return;
    this._ensureSlots();
  }

  /** 是否真用 worker（已销毁 / inline-only / 已降级都算 false）。 */
  get usesWorkers(): boolean {
    this._ensureInit();
    return !this._disposed && !this._inlineOnly && !this._useInlineFallback;
  }

  /** 是否已销毁。 */
  get disposed(): boolean {
    return this._disposed;
  }

  /** 统计快照（running = 各槽当前任务数 + inline 正在执行数）。 */
  get stats(): AnalysisPoolStats {
    let running = this._inlineRunning;
    for (const slot of this._slots) {
      if (slot.current !== null) running += 1;
    }
    return {
      queued: this._queue.length + this._inlineQueue.length,
      running,
      workers: this._slots.length,
      completed: this._completed,
      failed: this._failed,
      cancelled: this._cancelled,
      fallbacks: this._fallbacks,
    };
  }

  /** 销毁：未完成任务一律 DISPOSED，槽位全杀。 */
  dispose(): void {
    if (this._disposed) return;
    this._disposed = true;
    const err = new AnalysisProtocolError('DISPOSED', '分析池已销毁');
    const pending = [...this._queue, ...this._inlineQueue];
    for (const slot of [...this._slots]) {
      this._killSlot(slot, () => err);
    }
    for (const task of pending) this._settle(task, false, err);
    this._queue.length = 0;
    this._inlineQueue.length = 0;
    this._queueBytes = 0;
  }

  /** 初始化判定：mode=inline 或环境没有 Worker → inline-only（fallbacks++ + warn 一次）。 */
  private _ensureInit(): void {
    if (this._inlineOnly) return;
    if (this._workerFactory === undefined && typeof Worker === 'undefined') {
      this._inlineOnly = true;
      this._fallbacks += 1;
      console.warn('[analysisWorkerPool] 环境无 Worker，分析作业改主线程 inline 执行');
    }
  }

  /** 懒建槽位，直到 poolSize。 */
  private _ensureSlots(): void {
    while (
      this._slots.length < this._poolSize &&
      !this._disposed &&
      !this._inlineOnly &&
      !this._useInlineFallback
    ) {
      if (!this._createSlot()) return;
    }
  }

  /** 解析分析 Worker URL：显式传分析池自己的覆盖值（string | null），绝不传 undefined。 */
  private _workerUrlFor(assetUrl: string | undefined): string {
    const asset = typeof assetUrl === 'string' && assetUrl.length > 0 ? assetUrl : './analysis.worker.ts';
    return resolveWorkerUrl(asset, getAnalysisWorkerUrlOverride());
  }

  /** 建一个槽位；构造失败 / URL 解析失败 → 全池切 inline 并返回 false。 */
  private _createSlot(): boolean {
    const index = this._slots.length;
    let workerUrl: string;
    try {
      workerUrl = this._workerUrlFor(ANALYSIS_WORKER_ASSET_URLS['./analysis.worker.ts']);
    } catch (err) {
      this._enterFallback(`worker URL 解析失败: ${String(err)}`);
      return false;
    }
    let worker: AnalysisWorkerLike;
    try {
      worker = this._workerFactory !== undefined
        ? this._workerFactory(index, { workerUrl })
        : (new Worker(workerUrl, { type: 'module' }) as unknown as AnalysisWorkerLike);
      if (typeof worker.postMessage !== 'function' || typeof worker.terminate !== 'function') {
        throw new TypeError('worker 缺少 postMessage/terminate 方法');
      }
    } catch (err) {
      this._enterFallback(`Worker 构造失败: ${String(err)}`);
      return false;
    }
    const slot: WorkerSlot = {
      index,
      worker,
      ready: false,
      readyTimer: null,
      current: null,
      idleTimer: null,
    };
    this._slots.push(slot);
    worker.onmessage = (ev) => { this._handleSlotMessage(slot, ev); };
    worker.onerror = (ev) => { this._handleSlotFatal(slot, ev, 'error'); };
    worker.onmessageerror = (ev) => { this._handleSlotFatal(slot, ev, 'messageerror'); };
    slot.readyTimer = setTimeout(() => {
      slot.readyTimer = null;
      if (!slot.ready) this._enterFallback(`Worker 握手超时（${this._readyTimeoutMs} ms 无 ready）`);
    }, this._readyTimeoutMs);
    return true;
  }

  /** 把队头任务派发给空闲且已 ready 的槽位。 */
  private _dispatch(): void {
    if (this._dispatching || this._disposed) return;
    if (this._inlineOnly || this._useInlineFallback) return;
    this._dispatching = true;
    try {
      this._ensureSlots();
      while (this._queue.length > 0 && !this._useInlineFallback && !this._disposed) {
        const slot = this._slots.find((s) => s.ready && s.current === null);
        if (slot === undefined) return;
        const task = this._queue.shift() as AnalysisTask;
        if (task.state !== 'queued') continue;
        this._queueBytes = Math.max(0, this._queueBytes - task.bytes);
        task.state = 'dispatched';
        task.slot = slot;
        slot.current = task;
        this._armTimeout(task);
        if (slot.idleTimer !== null) {
          clearTimeout(slot.idleTimer);
          slot.idleTimer = null;
        }
        const request: AnalysisRequestMessage = {
          protocol: ANALYSIS_PROTOCOL,
          id: task.id,
          kind: task.kind,
          payload: task.payload,
        };
        const transfers = task.transferRequested ? prepareRequestTransfers(task.payload) : undefined;
        try {
          slot.worker.postMessage(request, transfers);
        } catch (err) {
          task.slot = null;
          slot.current = null;
          this._settle(task, false, err);
        }
      }
    } finally {
      this._dispatching = false;
    }
  }

  private _armTimeout(task: AnalysisTask): void {
    if (task.timeoutTimer !== null) {
      clearTimeout(task.timeoutTimer);
      task.timeoutTimer = null;
    }
    const ms = task.opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    if (typeof ms !== 'number' || !Number.isFinite(ms) || ms <= 0) return;
    task.timeoutTimer = setTimeout(() => {
      task.timeoutTimer = null;
      if (task.state === 'settled') return;
      this._requestCooperativeCancel(task, 'timeout');
    }, ms);
  }

  private _armIdle(slot: WorkerSlot): void {
    if (slot.idleTimer !== null) {
      clearTimeout(slot.idleTimer);
      slot.idleTimer = null;
    }
    if (this._idleTimeoutMs <= 0) return;
    slot.idleTimer = setTimeout(() => {
      slot.idleTimer = null;
      if (!this._disposed && slot.current === null) this._killSlot(slot);
    }, this._idleTimeoutMs);
  }

  /** 进度上报（回调抛错只 console.error，不影响任务结算）。 */
  private _emitProgress(task: AnalysisTask, fraction: number, stage: string): void {
    if (task.state === 'settled') return;
    const cb = task.opts.onProgress;
    if (typeof cb !== 'function') return;
    try {
      cb({ fraction, stage });
    } catch (err) {
      console.error('[analysisWorkerPool] onProgress 回调抛错:', err);
    }
  }

  /** 取消/超时统一入口：排队中直接出队结算；运行中发 cancel + 100 ms 硬杀。 */
  private _requestCooperativeCancel(task: AnalysisTask, reason: AnalysisPendingReason): void {
    if (this._disposed || task.state === 'settled') return;
    if (task.pendingReason !== null) return;
    if (task.state === 'queued') {
      const err = reason === 'abort' ? makeAbortError() : makeTimeoutError();
      this._settle(task, false, err);
      return;
    }
    task.pendingReason = reason;
    const slot = task.slot;
    if (slot === null) return;
    const cancel: AnalysisCancelMessage = { protocol: ANALYSIS_PROTOCOL, id: task.id, type: 'cancel' };
    try {
      slot.worker.postMessage(cancel);
    } catch (err) {
      console.error('[analysisWorkerPool] 发送 cancel 失败，直接硬杀:', err);
      this._killSlot(slot);
      return;
    }
    task.hardKillTimer = setTimeout(() => {
      task.hardKillTimer = null;
      if (task.state === 'settled') return;
      this._killSlot(slot);
    }, CANCEL_HARD_KILL_MS);
  }

  /** 槽位消息分发（ready / progress / result / error）。 */
  private _handleSlotMessage(slot: WorkerSlot, ev: MessageEvent): void {
    const msg = ev.data as AnalysisWorkerToMainMessage | null | undefined;
    if (msg === null || typeof msg !== 'object') return;
    if ((msg as { protocol?: unknown }).protocol !== ANALYSIS_PROTOCOL) return;
    if (msg.type === 'ready') {
      slot.ready = true;
      if (slot.readyTimer !== null) {
        clearTimeout(slot.readyTimer);
        slot.readyTimer = null;
      }
      // 空闲回收统一入口（C-3）：warmup 出或未跑过任务的槽进入空闲态也要计时；派发会清掉该定时器
      this._armIdle(slot);
      this._dispatch();
      return;
    }
    const task = slot.current;
    if (task === null) return;
    if ((msg as { id?: unknown }).id !== task.id) return;
    if (task.state === 'dispatched') task.state = 'running';
    if (msg.type === 'progress') this._handleProgress(task, slot, msg);
    else if (msg.type === 'result') this._handleResult(task, slot, msg);
    else if (msg.type === 'error') this._handleError(task, msg);
  }

  private _handleProgress(task: AnalysisTask, slot: WorkerSlot, msg: AnalysisProgressMessage): void {
    const fraction = msg.fraction;
    const valid = typeof fraction === 'number' && Number.isFinite(fraction) && fraction >= 0 && fraction <= 1;
    if (!valid || typeof msg.stage !== 'string') {
      // 非法进度消息：视为 worker 协议损坏，硬杀槽位并按 RESULT_INVALID 结算
      this._killSlot(slot, () => new AnalysisProtocolError('RESULT_INVALID', `非法进度消息: ${String(fraction)}`));
      return;
    }
    if (task.pendingReason !== null) return;
    this._emitProgress(task, fraction, msg.stage);
  }

  private _handleResult(task: AnalysisTask, slot: WorkerSlot, msg: AnalysisResultMessage): void {
    if (task.pendingReason !== null) {
      // abort/timeout 已触发：100 ms 宽限窗口内迟到的结果一律不取，按 pendingReason 结算并杀槽
      this._killSlot(slot);
      return;
    }
    try {
      validateResult(task.kind, msg.result, task.payload);
    } catch (err) {
      this._settle(task, false, err);
      return;
    }
    this._settle(task, true, msg.result);
  }

  private _handleError(task: AnalysisTask, msg: AnalysisErrorMessage): void {
    if (task.pendingReason !== null) {
      const err = task.pendingReason === 'timeout' ? makeTimeoutError() : makeAbortError();
      this._settle(task, false, err);
      return;
    }
    const shape = msg.error;
    if (shape === null || typeof shape !== 'object') {
      this._settle(task, false, new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', '错误消息缺少 error 形状'));
      return;
    }
    this._settle(task, false, rebuildError(shape));
  }

  /** worker onerror / onmessageerror：ready 前 = 脚本加载失败切 inline（不重建防风暴）；ready 后 = 崩溃杀槽重建。 */
  private _handleSlotFatal(slot: WorkerSlot, ev: unknown, kind: 'error' | 'messageerror'): void {
    const message = (ev as { message?: unknown } | null)?.message;
    const detail = typeof message === 'string' && message.length > 0 ? message : kind;
    if (!slot.ready) {
      // 404 / 语法错 / CSP / URL 配错：ready 前异步 onerror 视为加载失败 → 全池切 inline，
      // 排队/在途任务经 _enterFallback 重排走主线程；不要再 _dispatch 重建（否则无限重建风暴）。
      this._enterFallback(`Worker 加载失败（ready 前 ${kind}: ${detail}）`);
      return;
    }
    this._killSlot(slot, () => new AnalysisProtocolError('WORKER_CRASHED', `worker ${kind}: ${detail}`));
    this._dispatch();
  }

  /** 任务终态：清定时器/监听、出队、槽位交还或回收、统计、resolve/reject。 */
  private _settle(task: AnalysisTask, ok: boolean, value: unknown): void {
    if (task.state === 'settled') return;
    task.state = 'settled';
    if (task.timeoutTimer !== null) {
      clearTimeout(task.timeoutTimer);
      task.timeoutTimer = null;
    }
    if (task.hardKillTimer !== null) {
      clearTimeout(task.hardKillTimer);
      task.hardKillTimer = null;
    }
    if (task.abortListener !== null && task.opts.signal !== undefined) {
      task.opts.signal.removeEventListener('abort', task.abortListener);
      task.abortListener = null;
    }
    const qi = this._queue.indexOf(task);
    if (qi >= 0) {
      this._queue.splice(qi, 1);
      this._queueBytes = Math.max(0, this._queueBytes - task.bytes);
    }
    const ii = this._inlineQueue.indexOf(task);
    if (ii >= 0) this._inlineQueue.splice(ii, 1);
    const slot = task.slot;
    if (slot !== null) {
      task.slot = null;
      if (slot.current === task) slot.current = null;
      if (this._useInlineFallback || this._disposed) this._killSlot(slot);
      else this._armIdle(slot);
    }
    if (ok) {
      this._completed += 1;
      task.resolve(value);
    } else {
      const code = (value as { code?: unknown } | null)?.code;
      if (code === 'ABORTED') this._cancelled += 1;
      else this._failed += 1;
      task.reject(value);
    }
    if (!this._disposed && !this._useInlineFallback && !this._inlineOnly) this._dispatch();
  }

  /** 终止并摘除槽位；若有在途任务按 pendingReason / errorFactory / WORKER_CRASHED 结算。 */
  private _killSlot(slot: WorkerSlot, errorFactory?: () => unknown): void {
    const idx = this._slots.indexOf(slot);
    if (idx >= 0) this._slots.splice(idx, 1);
    if (slot.readyTimer !== null) {
      clearTimeout(slot.readyTimer);
      slot.readyTimer = null;
    }
    if (slot.idleTimer !== null) {
      clearTimeout(slot.idleTimer);
      slot.idleTimer = null;
    }
    slot.worker.onmessage = null;
    slot.worker.onerror = null;
    slot.worker.onmessageerror = null;
    try {
      slot.worker.terminate();
    } catch (err) {
      console.error('[analysisWorkerPool] worker.terminate 抛错:', err);
    }
    const current = slot.current;
    slot.current = null;
    if (current === null) return;
    current.slot = null;
    let err: unknown;
    if (current.pendingReason === 'timeout') err = makeTimeoutError();
    else if (current.pendingReason === 'abort') err = makeAbortError();
    else err = errorFactory !== undefined ? errorFactory() : new AnalysisProtocolError('WORKER_CRASHED', 'worker 已终止');
    this._settle(current, false, err);
  }

  private _enterFallback(reason: string): void {
    if (this._useInlineFallback || this._inlineOnly || this._disposed) return;
    this._useInlineFallback = true;
    this._fallbacks += 1;
    console.warn(`[analysisWorkerPool] 切到主线程 inline 降级（${reason}）；fallbacks=${this._fallbacks}`);
    this._queueBytes = 0;
    for (const task of this._queue) this._inlineQueue.push(task);
    this._queue.length = 0;
    this._fallbackSlots();
    this._scheduleInlinePump();
  }

  private _fallbackSlots(): void {
    for (const slot of [...this._slots]) {
      const current = slot.current;
      slot.current = null;
      if (current !== null) {
        current.slot = null;
        if (current.timeoutTimer !== null) {
          clearTimeout(current.timeoutTimer);
          current.timeoutTimer = null;
        }
        if (current.pendingReason === 'abort') this._settle(current, false, makeAbortError());
        else if (current.pendingReason === 'timeout') this._settle(current, false, makeTimeoutError());
        else if (current.transferRequested) {
          // R2-2：在途且 transferInputs 的输入缓冲已移交 detach，主线程重跑只会得空数组；
          // 直接以明确错误结算，不塞回 inlineQueue。
          this._settle(
            current,
            false,
            new AnalysisProtocolError('WORKER_CRASHED', 'worker 降级：输入已移交（transferInputs），无法在主线程重跑'),
          );
        } else {
          current.state = 'queued';
          this._inlineQueue.push(current);
        }
      }
      this._killSlot(slot);
    }
  }

  private _scheduleInlinePump(): void {
    if (this._inlinePumpScheduled) return;
    this._inlinePumpScheduled = true;
    setTimeout(() => {
      this._inlinePumpScheduled = false;
      this._pumpInline();
    }, 0);
  }

  private _pumpInline(): void {
    if (this._disposed || this._inlineRunning > 0) return;
    for (;;) {
      const task = this._inlineQueue.shift();
      if (task === undefined) return;
      if (task.state !== 'queued') continue;
      task.state = 'running';
      this._inlineRunning += 1;
      let jobErr: unknown = null;
      let result: unknown = null;
      try {
        result = runAnalysisJob(task.kind, task.payload, {
          reportProgress: (fraction, stage) => { this._emitProgress(task, fraction, stage); },
          isCancelled: () => this._disposed || task.pendingReason !== null,
        });
      } catch (err) {
        jobErr = err;
      } finally {
        this._inlineRunning -= 1;
      }
      if (jobErr !== null) {
        this._settle(task, false, jobErr);
      } else if (task.pendingReason !== null) {
        this._settle(task, false, task.pendingReason === 'timeout' ? makeTimeoutError() : makeAbortError());
      } else if (task.deadlineMs !== null && Date.now() > task.deadlineMs) {
        this._settle(task, false, makeTimeoutError());
      } else {
        try {
          validateResult(task.kind, result, task.payload);
          this._settle(task, true, result);
        } catch (err) {
          this._settle(task, false, err);
        }
      }
      if (!this._disposed && this._inlineQueue.length > 0) this._scheduleInlinePump();
      return;
    }
  }

  /** 提交作业（未知 kind / opts 非对象 / disposed → 同步 reject；队列满 → QUEUE_FULL）。 */
  run<K extends AnalysisJobKind>(
    kind: K,
    payload: AnalysisPayload<K>,
    opts: AnalysisRunOptions = {},
  ): Promise<AnalysisResult<K>> {
    if (this._disposed) {
      return Promise.reject(new AnalysisProtocolError('DISPOSED', '分析池已销毁'));
    }
    if (!isKnownAnalysisKind(kind)) {
      return Promise.reject(new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `未知作业类型: ${String(kind)}`));
    }
    if (opts === null || typeof opts !== 'object') {
      return Promise.reject(new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', 'run: opts 必须是对象'));
    }
    const timeoutMs = opts.timeoutMs;
    if (timeoutMs !== undefined && (typeof timeoutMs !== 'number' || !Number.isFinite(timeoutMs) || timeoutMs < 0)) {
      return Promise.reject(new TypeError('run: timeoutMs 必须是非负有限数（0 = 不限时）'));
    }
    const signal = opts.signal;
    if (signal !== undefined && signal.aborted) {
      this._cancelled += 1;
      return Promise.reject(makeAbortError());
    }
    const normalized = normalizePayload(kind, payload);
    this._ensureInit();
    if (this._inlineOnly || this._useInlineFallback) {
      return this._enqueueInline(kind, normalized, opts) as Promise<AnalysisResult<K>>;
    }
    return this._enqueueWorker(kind, normalized, opts);
  }

  private _makeTask<K extends AnalysisJobKind>(
    kind: K,
    payload: unknown,
    opts: AnalysisRunOptions,
    bytes: number,
    resolve: (value: AnalysisResult<K>) => void,
    reject: (reason: unknown) => void,
  ): AnalysisTask {
    const now = Date.now();
    const ms = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    const task: AnalysisTask = {
      id: this._nextId++,
      kind,
      payload,
      opts,
      state: 'queued',
      bytes,
      transferRequested: opts.transferInputs === true,
      resolve: resolve as (value: unknown) => void,
      reject,
      timeoutTimer: null,
      hardKillTimer: null,
      pendingReason: null,
      slot: null,
      abortListener: null,
      enqueueAt: now,
      deadlineMs: typeof ms === 'number' && Number.isFinite(ms) && ms > 0 ? now + ms : null,
    };
    if (opts.signal !== undefined) {
      const onAbort = (): void => { this._requestCooperativeCancel(task, 'abort'); };
      task.abortListener = onAbort;
      opts.signal.addEventListener('abort', onAbort, { once: true });
    }
    return task;
  }

  private _enqueueWorker<K extends AnalysisJobKind>(
    kind: K,
    payload: unknown,
    opts: AnalysisRunOptions,
  ): Promise<AnalysisResult<K>> {
    const bytes = estimatePayloadBytes(payload);
    if (this._queue.length >= this._queueLimit) {
      this._failed += 1;
      return Promise.reject(new AnalysisProtocolError('QUEUE_FULL', `分析队列已满（上限 ${this._queueLimit} 条）`));
    }
    if (this._queueBytes + bytes > this._queueBytesLimit) {
      this._failed += 1;
      return Promise.reject(new AnalysisProtocolError('QUEUE_FULL', `分析队列字节数超限（上限 ${this._queueBytesLimit} B）`));
    }
    return new Promise<AnalysisResult<K>>((resolve, reject) => {
      const task = this._makeTask(kind, payload, opts, bytes, resolve, reject);
      this._queue.push(task);
      this._queueBytes += bytes;
      this._armTimeout(task); // 入队即计时（排队期也会超时）；派发时 _dispatch 重置计时
      this._dispatch();
    });
  }

  private _enqueueInline<K extends AnalysisJobKind>(
    kind: K,
    payload: unknown,
    opts: AnalysisRunOptions,
  ): Promise<AnalysisResult<K>> {
    const bytes = estimatePayloadBytes(payload);
    if (this._inlineQueue.length >= this._queueLimit) {
      this._failed += 1;
      return Promise.reject(new AnalysisProtocolError('QUEUE_FULL', `分析队列已满（上限 ${this._queueLimit} 条）`));
    }
    let queuedBytes = 0;
    for (const t of this._inlineQueue) queuedBytes += t.bytes;
    if (queuedBytes + bytes > this._queueBytesLimit) {
      this._failed += 1;
      return Promise.reject(new AnalysisProtocolError('QUEUE_FULL', `分析队列字节数超限（上限 ${this._queueBytesLimit} B）`));
    }
    return new Promise<AnalysisResult<K>>((resolve, reject) => {
      const task = this._makeTask(kind, payload, opts, bytes, resolve, reject);
      this._inlineQueue.push(task);
      this._armTimeout(task); // inline 下同样入队计时（到期 reject TimeoutError）
      this._scheduleInlinePump();
    });
  }
}

let sharedPool: AnalysisWorkerPool | null = null;

/** 引擎级共享分析池（销毁后再次调用会重建）。 */
export function getSharedAnalysisPool(): AnalysisWorkerPool {
  if (sharedPool === null || sharedPool.disposed) sharedPool = new AnalysisWorkerPool();
  return sharedPool;
}

/** 销毁并释放共享分析池。 */
export function disposeSharedAnalysisPool(): void {
  if (sharedPool !== null && !sharedPool.disposed) sharedPool.dispose();
  sharedPool = null;
}
