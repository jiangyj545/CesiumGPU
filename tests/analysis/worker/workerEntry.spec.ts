/** workerEntry.spec.ts —— 协议往返：直接驱动 analysis.worker.ts 的消息循环（stub self）。 */

import { beforeAll, describe, expect, it } from 'vitest';

import {
  ANALYSIS_JOB_KINDS,
  ANALYSIS_PROTOCOL,
  validateResult,
} from '../../../src/analysis/worker/analysisProtocol';
import type { AnalysisJobKind } from '../../../src/analysis/worker/analysisProtocol';
import { makePayloads } from './fixtures';

interface Posted {
  data: unknown;
  transfer: Transferable[];
}

const posted: Posted[] = [];
const scope = {
  onmessage: null as ((ev: { data: unknown }) => void) | null,
  postMessage: (msg: unknown, transfer?: Transferable[]): void => {
    posted.push({ data: msg, transfer: transfer ?? [] });
  },
};

let onmessage: (ev: { data: unknown }) => void;

beforeAll(async () => {
  (globalThis as { self?: unknown }).self = scope;
  await import('../../../src/analysis/worker/analysis.worker');
  onmessage = scope.onmessage as (ev: { data: unknown }) => void;
});

let nextId = 1;

interface Reply {
  progress: number[];
  result?: unknown;
  error?: { name: string; message: string; code?: string };
}

/** 同步驱动一条请求消息，收集回包（worker 入口逐消息同步处理）。 */
function sendRequest(kind: string, payload: unknown): Reply {
  const start = posted.length;
  onmessage({ data: { protocol: ANALYSIS_PROTOCOL, id: nextId++, kind, payload } });
  const reply: Reply = { progress: [] };
  for (let i = start; i < posted.length; i++) {
    const msg = posted[i].data as Record<string, unknown>;
    if (msg.type === 'progress') reply.progress.push(msg.fraction as number);
    else if (msg.type === 'result') reply.result = msg.result;
    else if (msg.type === 'error') reply.error = msg.error as Reply['error'];
  }
  return reply;
}

/** 每个 kind 在合法 payload 上改坏一个字段（validateRequest 必拒绝）。 */
const INVALID_FIELD: { [K in AnalysisJobKind]: Record<string, unknown> } = {
  'hydro.fillDepressions': { nx: 1 },
  'hydro.flowDirectionD8': { nx: 1 },
  'hydro.flowAccumulation': { nx: 1 },
  'hydro.watershed': { nx: 1 },
  'hydro.slope': { nx: 1 },
  'hydro.twi': { nx: 1 },
  'hydro.streams': { grid: 42 },
  'hydro.vectorize': { nx: 1 },
  'buffer.point': { centerLonLat: [Number.NaN, 30] },
  'buffer.line': { lineLonLat: 42 },
  'buffer.polygon': { polyLonLat: 42 },
  'buffer.dissolve': { inputs: 42 },
  'buffer.union': { b: 42 },
};

describe('analysis.worker 消息入口（stub self）', () => {
  it('import 时先发 ready 握手（protocol 与 kinds 齐全）', () => {
    expect(posted.length).toBeGreaterThan(0);
    const ready = posted[0].data as Record<string, unknown>;
    expect(ready.protocol).toBe(ANALYSIS_PROTOCOL);
    expect(ready.type).toBe('ready');
    expect(ready.kinds).toEqual([...ANALYSIS_JOB_KINDS]);
  });

  it('13 种 kind 合法 payload → progress 首 0 尾 1 + result 通过 validateResult', () => {
    const payloads = makePayloads();
    for (const kind of ANALYSIS_JOB_KINDS) {
      const payload = payloads[kind];
      const reply = sendRequest(kind, payload);
      expect(reply.error, kind).toBeUndefined();
      expect(reply.progress[0], kind).toBe(0);
      expect(reply.progress[reply.progress.length - 1], kind).toBe(1);
      expect(() => validateResult(kind, reply.result, payload), kind).not.toThrow();
    }
  });

  it('13 种 kind 非法 payload → PROTOCOL_UNSUPPORTED 错误回包（无 result）', () => {
    const payloads = makePayloads();
    for (const kind of ANALYSIS_JOB_KINDS) {
      const payload = { ...payloads[kind], ...INVALID_FIELD[kind] } as unknown;
      const reply = sendRequest(kind, payload);
      expect(reply.error, kind).toBeDefined();
      expect(reply.error?.code, kind).toBe('PROTOCOL_UNSUPPORTED');
      expect(reply.error?.name, kind).toBe('AnalysisProtocolError');
      expect(reply.result, kind).toBeUndefined();
    }
  });

  it('buffer.dissolve inputs=[] 通过协议校验但同步作业抛普通 Error（无 code）', () => {
    const payloads = makePayloads();
    const payload = { ...payloads['buffer.dissolve'], inputs: [] } as unknown;
    const reply = sendRequest('buffer.dissolve', payload);
    expect(reply.result).toBeUndefined();
    expect(reply.error?.name).toBe('Error');
    expect(reply.error?.code).toBeUndefined();
  });

  it('未知 kind → PROTOCOL_UNSUPPORTED', () => {
    const reply = sendRequest('hydro.notExists', {});
    expect(reply.result).toBeUndefined();
    expect(reply.error?.code).toBe('PROTOCOL_UNSUPPORTED');
  });

  it('protocol 版本不符 → 按 id 回 PROTOCOL_UNSUPPORTED', () => {
    const start = posted.length;
    onmessage({ data: { protocol: 2, id: 9999, kind: 'hydro.slope', payload: {} } });
    expect(posted.length).toBe(start + 1);
    const msg = posted[posted.length - 1].data as Record<string, unknown>;
    expect(msg.type).toBe('error');
    expect(msg.id).toBe(9999);
    expect((msg.error as { code?: string }).code).toBe('PROTOCOL_UNSUPPORTED');
  });

  it('对已结算 id 发 cancel 无副作用（不崩溃、不回包）', () => {
    const reply = sendRequest('hydro.fillDepressions', makePayloads()['hydro.fillDepressions']);
    expect(reply.error).toBeUndefined();
    const start = posted.length;
    const lastId = nextId - 1;
    onmessage({ data: { protocol: ANALYSIS_PROTOCOL, id: lastId, type: 'cancel' } });
    expect(posted.length).toBe(start);
  });

  it('C-6 kind 非字符串但 id 为 number → 回 PROTOCOL_UNSUPPORTED（不静默丢弃）', () => {
    const start = posted.length;
    onmessage({ data: { protocol: ANALYSIS_PROTOCOL, id: 9998, kind: 42, payload: {} } });
    expect(posted.length).toBe(start + 1);
    const msg = posted[posted.length - 1].data as Record<string, unknown>;
    expect(msg.type).toBe('error');
    expect(msg.id).toBe(9998);
    expect((msg.error as { code?: string }).code).toBe('PROTOCOL_UNSUPPORTED');
  });
});
