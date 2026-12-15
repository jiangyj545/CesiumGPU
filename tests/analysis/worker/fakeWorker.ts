/**
 * fakeWorker.ts —— 测试用假 Worker（实现 AnalysisWorkerLike）。
 * postMessage 忠实模拟 structured clone + transfer（源缓冲 detach），再调 runAnalysisJob 回包。
 */

import { runAnalysisJob } from '../../../src/analysis/worker/analysisJobs';
import {
  ANALYSIS_JOB_KINDS,
  ANALYSIS_PROTOCOL,
  collectResultTransfers,
} from '../../../src/analysis/worker/analysisProtocol';
import type {
  AnalysisMainToWorkerMessage,
  AnalysisRequestMessage,
  AnalysisWorkerToMainMessage,
} from '../../../src/analysis/worker/analysisProtocol';
import type { AnalysisWorkerLike } from '../../../src/analysis/worker/analysisWorkerPool';

export interface FakeWorkerOptions {
  /** 作业执行前延迟（ms；模拟运行中取消窗口）。 */
  delayMs?: number;
  /** 不发 ready（握手超时测试）。 */
  noReady?: boolean;
  /** 永不回包（超时测试）。 */
  noReply?: boolean;
  /** ready 前异步触发 onerror（模拟脚本加载失败：404 / 语法错 / CSP）。 */
  loadFail?: boolean;
  /** 忽略 cancel（硬杀测试）。 */
  ignoreCancel?: boolean;
  /** 收到请求触发 onerror。 */
  crashOnRequest?: boolean;
  /** 收到请求触发 onmessageerror。 */
  messageErrorOnRequest?: boolean;
  /** 进度 fraction 越界（反例测试）。 */
  badProgress?: boolean;
  /** 作业抛错时吞掉不回包（反例测试）。 */
  swallowError?: boolean;
  /** 改写结果（反例测试）。 */
  tamperResult?: (result: unknown) => unknown;
}

/** 测试用假 Worker。 */
export class FakeWorker implements AnalysisWorkerLike {
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: ErrorEvent) => void) | null = null;
  onmessageerror: ((ev: MessageEvent) => void) | null = null;
  readonly requests: Array<{ id: number; kind: string }> = [];
  readonly cancels: number[] = [];
  readonly transfers: Transferable[][] = [];
  readonly resultTransfers: Transferable[][] = [];
  terminated = false;
  readonly workerUrl: string;
  private readonly opts: FakeWorkerOptions;
  private readonly timers = new Set<ReturnType<typeof setTimeout>>();
  private readonly cancelledIds = new Set<number>();
  private readonly pendingIds = new Set<number>();

  constructor(workerUrl: string, opts: FakeWorkerOptions = {}) {
    this.workerUrl = workerUrl;
    this.opts = opts;
    if (!opts.noReady) {
      if (opts.loadFail) {
        // 模拟加载失败：ready 前异步 onerror（pool 应切 inline，不得重建风暴）
        this.schedule(() => { this.onerror?.({ message: 'fake load fail (404)' } as ErrorEvent); }, 0);
        return;
      }
      queueMicrotask(() => {
        if (this.terminated) return;
        this.emit({ protocol: ANALYSIS_PROTOCOL, type: 'ready', kinds: [...ANALYSIS_JOB_KINDS] });
      });
    }
  }

  /** 主线程 → worker 消息（模拟 structured clone + transfer）。 */
  postMessage(message: unknown, transfer?: Transferable[]): void {
    const list = Array.isArray(transfer) ? [...transfer] : [];
    this.transfers.push(list);
    const received = structuredClone(message, { transfer: list }) as AnalysisMainToWorkerMessage;
    if (this.terminated) return;
    if ((received as { type?: unknown }).type === 'cancel') {
      const cancelId = (received as { id?: number }).id;
      if (typeof cancelId === 'number') {
        this.cancels.push(cancelId);
        if (!this.opts.ignoreCancel) this.cancelledIds.add(cancelId);
      }
      return;
    }
    const req = received as AnalysisRequestMessage;
    this.requests.push({ id: req.id, kind: req.kind });
    if (this.opts.crashOnRequest) {
      this.schedule(() => { this.onerror?.({ message: 'fake worker crash' } as ErrorEvent); });
      return;
    }
    if (this.opts.messageErrorOnRequest) {
      this.schedule(() => { this.onmessageerror?.({ data: null } as MessageEvent); });
      return;
    }
    if (this.opts.noReply) return;
    this.pendingIds.add(req.id);
    this.schedule(() => {
      this.pendingIds.delete(req.id);
      this.runRequest(req);
    }, this.opts.delayMs ?? 0);
  }

  private schedule(fn: () => void, delayMs = 0): void {
    const timer = setTimeout(() => {
      this.timers.delete(timer);
      if (this.terminated) return;
      fn();
    }, delayMs);
    this.timers.add(timer);
  }

  private runRequest(req: AnalysisRequestMessage): void {
    const id = req.id;
    if (this.cancelledIds.has(id)) {
      this.emitError(id, { name: 'AnalysisProtocolError', code: 'ABORTED', message: 'cancelled before start' });
      return;
    }
    let result: unknown;
    try {
      result = runAnalysisJob(req.kind, req.payload, {
        reportProgress: (fraction, stage) => {
          this.emit({
            protocol: ANALYSIS_PROTOCOL,
            id,
            type: 'progress',
            fraction: this.opts.badProgress ? 1.5 : fraction,
            stage,
          });
        },
        isCancelled: () => this.cancelledIds.has(id),
      });
    } catch (err) {
      if (this.opts.swallowError) return;
      const e = err instanceof Error ? err : new Error(String(err));
      const code = (e as { code?: unknown }).code;
      this.emitError(id, {
        name: e.name,
        message: e.message,
        code: typeof code === 'string' ? code : undefined,
      });
      return;
    }
    const out = this.opts.tamperResult ? this.opts.tamperResult(result) : result;
    const transferList = collectResultTransfers(out);
    this.resultTransfers.push(transferList);
    this.emit({ protocol: ANALYSIS_PROTOCOL, id, type: 'result', result: out });
  }

  private emit(msg: AnalysisWorkerToMainMessage): void {
    this.onmessage?.({ data: msg } as MessageEvent);
  }

  private emitError(id: number, error: { name: string; message: string; code?: string }): void {
    this.emit({ protocol: ANALYSIS_PROTOCOL, id, type: 'error', error });
  }

  /** 模拟 worker 崩溃（触发 onerror）。 */
  simulateError(message = 'fake onerror'): void {
    this.onerror?.({ message } as ErrorEvent);
  }

  /** 模拟反序列化失败（触发 onmessageerror）。 */
  simulateMessageError(): void {
    this.onmessageerror?.({ data: null } as MessageEvent);
  }

  terminate(): void {
    this.terminated = true;
    for (const timer of this.timers) clearTimeout(timer);
    this.timers.clear();
  }
}


