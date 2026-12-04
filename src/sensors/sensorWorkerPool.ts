/**
 * sensorWorkerPool.ts —— SensorCam 异步编码 Worker 池。
 *
 * - 浏览器环境：通过 Vite 标准 `new Worker(new URL('./sensorEncode.worker.ts', import.meta.url), { type: 'module' })`
 *   懒创建固定大小的 Worker 池（默认 2~4 个），支持多帧并行编码且所有原始缓冲零拷贝 transfer。
 * - Node / 无 Worker 环境：自动降级为同进程异步执行 `processEncodeJob`，保持单测与无 Worker 环境完全可用。
 */

import { collectJobTransfers, processEncodeJob } from './sensorEncodeCore';
import type {
  EncodeJobPayload,
  EncodeJobResult,
  EncodeWorkerMessage,
  EncodeWorkerResponse,
} from './sensorEncodeCore';

interface PendingTask {
  id: number;
  job: EncodeJobPayload;
  resolve: (r: EncodeJobResult) => void;
  reject: (err: unknown) => void;
}

interface WorkerSlot {
  worker: Worker;
  busy: boolean;
  current: PendingTask | null;
}

export class SensorEncodeWorkerPool {
  private readonly _size: number;
  private readonly _slots: WorkerSlot[] = [];
  private readonly _queue: PendingTask[] = [];
  private _nextId = 1;
  private _initialized = false;
  private _useInlineFallback = false;
  private _disposed = false;

  constructor(poolSize?: number) {
    const hw = typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 4;
    const defaultSize = Math.min(4, Math.max(2, hw >> 1));
    this._size = Math.max(1, Math.floor(poolSize ?? defaultSize));
  }

  /** 是否正在使用真实 Web Worker（false 表示 Node/不支持环境下的同进程降级）。 */
  get usesWorkers(): boolean {
    this._ensureInit();
    return !this._useInlineFallback && this._slots.length > 0;
  }

  get poolSize(): number {
    return this._size;
  }

  /** 预热 Worker 池：提前加载/编译模块 Worker，避免首帧采集承受冷启动抖动。 */
  warmup(): void {
    if (!this._disposed) this._ensureInit();
  }

  /** 提交一帧编码任务（job 内 ArrayBuffer 将被 transfer 零拷贝移交，调用方不可再读）。 */
  encode(job: EncodeJobPayload): Promise<EncodeJobResult> {
    if (this._disposed) {
      return Promise.reject(new Error('SensorEncodeWorkerPool 已销毁'));
    }
    this._ensureInit();
    if (this._useInlineFallback) {
      return processEncodeJob(job).then((r) => r.result);
    }

    return new Promise<EncodeJobResult>((resolve, reject) => {
      const task: PendingTask = { id: this._nextId++, job, resolve, reject };
      this._queue.push(task);
      this._dispatch();
    });
  }

  /** 终止所有 Worker 并拒绝未完成队列。 */
  dispose(): void {
    this._disposed = true;
    const err = new Error('SensorEncodeWorkerPool 已销毁');
    while (this._queue.length > 0) {
      this._queue.shift()!.reject(err);
    }
    for (const slot of this._slots) {
      if (slot.current) {
        slot.current.reject(err);
        slot.current = null;
      }
      slot.worker.terminate();
    }
    this._slots.length = 0;
  }

  private _ensureInit(): void {
    if (this._initialized) return;
    this._initialized = true;

    if (typeof Worker === 'undefined') {
      this._useInlineFallback = true;
      return;
    }

    try {
      for (let i = 0; i < this._size; i++) {
        const worker = new Worker(
          new URL('./sensorEncode.worker.ts', import.meta.url),
          { type: 'module' },
        );
        const slot: WorkerSlot = { worker, busy: false, current: null };
        worker.onmessage = (ev: MessageEvent<EncodeWorkerResponse>) => {
          const resp = ev.data;
          const task = slot.current;
          slot.current = null;
          slot.busy = false;
          if (task) {
            if (resp.ok) task.resolve(resp.result);
            else task.reject(new Error(resp.error));
          }
          this._dispatch();
        };
        worker.onerror = (ev: ErrorEvent) => {
          const task = slot.current;
          slot.current = null;
          slot.busy = false;
          if (task) {
            task.reject(new Error(`SensorEncodeWorker 错误: ${ev.message || 'unknown'}`));
          }
          this._dispatch();
        };
        this._slots.push(slot);
      }
    } catch (err) {
      // 某些受限环境构造 module worker 抛错时清理已建槽位并退回同进程编码
      console.warn('[SensorEncodeWorkerPool] 创建 Worker 失败，降级为同进程异步编码:', err);
      for (const slot of this._slots) slot.worker.terminate();
      this._slots.length = 0;
      this._useInlineFallback = true;
    }
  }

  private _dispatch(): void {
    if (this._disposed || this._queue.length === 0) return;
    for (const slot of this._slots) {
      if (slot.busy) continue;
      const task = this._queue.shift();
      if (!task) return;
      slot.busy = true;
      slot.current = task;
      const msg: EncodeWorkerMessage = { id: task.id, job: task.job };
      const transfers = collectJobTransfers(task.job);
      slot.worker.postMessage(msg, transfers);
    }
  }
}
