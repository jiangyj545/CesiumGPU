/**
 * analysis.worker.ts —— 空间分析 Web Worker 入口（任务 C · 分析 Worker 宿主化）。
 *
 * 消息循环（协议常量与消息类型见 analysisProtocol.ts）：
 *   主 → W  { protocol, id, kind, payload }   作业请求
 *   主 → W  { protocol, id, type: 'cancel' }  协作取消
 *   W → 主  { protocol, type: 'ready', kinds } 启动握手
 *   W → 主  { protocol, id, type: 'progress', fraction, stage }
 *   W → 主  { protocol, id, type: 'result', result }（结果 TypedArray 一律 transfer）
 *   W → 主  { protocol, id, type: 'error', error: {name, message, stack?, code?} }
 *
 * 同一 worker 同时只跑一条作业；照 sensorEncode.worker.ts 的
 * `self as unknown as {...}` 写法（不改 tsconfig）。
 */

import { runAnalysisJob } from './analysisJobs';
import {
  AnalysisProtocolError,
  ANALYSIS_JOB_KINDS,
  ANALYSIS_PROTOCOL,
  collectResultTransfers,
  serializeError,
} from './analysisProtocol';
import type {
  AnalysisCancelMessage,
  AnalysisJobKind,
  AnalysisMainToWorkerMessage,
  AnalysisRequestMessage,
  AnalysisWorkerToMainMessage,
} from './analysisProtocol';

const scope = self as unknown as {
  onmessage: ((ev: MessageEvent<AnalysisMainToWorkerMessage>) => void) | null;
  postMessage: (msg: AnalysisWorkerToMainMessage, transfer?: Transferable[]) => void;
};

/** 当前正在执行的作业（同一 worker 同时只跑一条）；cancel 按 id 对号。 */
let currentJob: { id: number; cancelled: boolean } | null = null;

/** 回结构化错误；错误回传自身再失败时记录原因（主线程按 timeoutMs 兜底拒绝）。 */
function postError(id: number, err: unknown): void {
  try {
    scope.postMessage({ protocol: ANALYSIS_PROTOCOL, id, type: 'error', error: serializeError(err) });
  } catch (postErr) {
    console.error('[analysis.worker] 错误消息回传失败:', postErr, '原始错误:', err);
  }
}

scope.onmessage = (ev) => {
  const msg = ev.data;
  if (!msg || typeof msg !== 'object' || msg.protocol !== ANALYSIS_PROTOCOL) {
    const id = (msg as { id?: unknown } | null)?.id;
    if (typeof id === 'number') {
      const got = (msg as { protocol?: unknown } | null)?.protocol;
      postError(id, new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `协议版本不符: ${String(got)}`));
    }
    return;
  }
  if ((msg as AnalysisCancelMessage).type === 'cancel') {
    const cancel = msg as AnalysisCancelMessage;
    if (currentJob !== null && currentJob.id === cancel.id) currentJob.cancelled = true;
    return;
  }
  const req = msg as AnalysisRequestMessage;
  if (typeof req.id !== 'number') return;
  if (typeof req.kind !== 'string') {
    postError(req.id, new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `kind 必须是字符串: ${String(req.kind)}`));
    return;
  }
  if (currentJob !== null) {
    postError(req.id, new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', '同一 worker 同时只跑一条作业'));
    return;
  }
  currentJob = { id: req.id, cancelled: false };
  let lastProgressAt = 0;
  const ctx = {
    reportProgress: (fraction: number, stage: string): void => {
      const now = Date.now();
      if (fraction !== 0 && fraction !== 1 && now - lastProgressAt < 50) return;
      lastProgressAt = now;
      scope.postMessage({ protocol: ANALYSIS_PROTOCOL, id: req.id, type: 'progress', fraction, stage });
    },
    isCancelled: (): boolean => currentJob !== null && currentJob.id === req.id && currentJob.cancelled,
  };
  try {
    const result = runAnalysisJob(req.kind as AnalysisJobKind, req.payload, ctx);
    scope.postMessage(
      { protocol: ANALYSIS_PROTOCOL, id: req.id, type: 'result', result },
      collectResultTransfers(result),
    );
  } catch (err) {
    postError(req.id, err);
  } finally {
    currentJob = null;
  }
};

// 启动握手：脚本加载成功即发 ready（语法错误 / 404 / CSP 拦截都不会执行到这里）。
scope.postMessage({ protocol: ANALYSIS_PROTOCOL, type: 'ready', kinds: ANALYSIS_JOB_KINDS });
