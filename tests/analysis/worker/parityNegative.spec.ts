/**
 * parityNegative.spec.ts —— 逐位一致（同步 vs FakeWorker 假 Worker 池与 inline 池三路对比）+ 反例。
 * 检查点：栅格类结果逐字节一致；streams/vectorize/buffer 类深比较；
 * tamper / badProgress / swallowError 反例按 RESULT_INVALID / TimeoutError / DISPOSED 结算。
 */

import { afterAll, describe, expect, it } from 'vitest';

import { AnalysisWorkerPool } from '../../../src/analysis/worker/analysisWorkerPool';
import { ANALYSIS_JOB_KINDS } from '../../../src/analysis/worker/analysisProtocol';
import type { AnalysisJobKind, AnalysisPayload } from '../../../src/analysis/worker/analysisProtocol';
import {
  computeFlowAccumulation,
  computeFlowDirectionD8,
  computeSlope,
  computeTopographicWetnessIndex,
  computeWatershed,
  extractStreams,
  fillDepressions,
  vectorizeMask,
} from '../../../src/analysis/HydroAnalysis';
import type { FillResult, SlopeResult } from '../../../src/analysis/HydroAnalysis';
import {
  bufferLine,
  bufferPoint,
  bufferPolygon,
  dissolveBuffers,
  unionBuffered,
} from '../../../src/analysis/BufferAnalysis';

import { FakeWorker } from './fakeWorker';
import { makeDem, makePayloads, NX, NY } from './fixtures';

const payloads = makePayloads();

const fakePool = new AnalysisWorkerPool({
  poolSize: 1,
  idleTimeoutMs: 0,
  workerFactory: (_slot, info) => new FakeWorker(info.workerUrl),
});
const inlinePool = new AnalysisWorkerPool({ mode: 'inline' });

/** TypedArray → Buffer（逐字节比较用）。 */
function toBuffer(t: ArrayBufferView): Buffer {
  return Buffer.from(t.buffer as ArrayBuffer, t.byteOffset, t.byteLength);
}

/** 同步路径 dispatcher：与 analysisJobs.ts 的薄包装一一对应。 */
const SYNC: { [K in AnalysisJobKind]: (payload: AnalysisPayload<K>) => unknown } = {
  'hydro.fillDepressions': (p) => fillDepressions(p.dem, p.nx, p.ny, { maxFillDepthM: p.maxFillDepthM }),
  'hydro.flowDirectionD8': (p) => computeFlowDirectionD8(p.dem, p.nx, p.ny, p.cellSizeM),
  'hydro.flowAccumulation': (p) => computeFlowAccumulation(p.dir, p.nx, p.ny),
  'hydro.watershed': (p) => computeWatershed(p.dir, p.nx, p.ny, p.outletIdx),
  'hydro.slope': (p) => computeSlope(p.dem, p.nx, p.ny, p.cellSizeM),
  'hydro.twi': (p) => computeTopographicWetnessIndex(p.acc, p.filled, p.nx, p.ny, p.cellSizeM),
  'hydro.streams': (p) => extractStreams(p.acc, p.grid, p.thresholdKm2, { minLenCells: p.minLenCells, dir: p.dir, dem: p.dem }),
  'hydro.vectorize': (p) => vectorizeMask(p.mask, p.nx, p.ny, { minLenCells: p.minLenCells }),
  'buffer.point': (p) => bufferPoint(p.centerLonLat, p.radiusM, p.segments ?? 32),
  'buffer.line': (p) => bufferLine(p.lineLonLat, p.radiusM, { cap: p.cap, cellSizeM: p.cellSizeM, maxCells: p.maxCells, segments: p.segments }),
  'buffer.polygon': (p) => bufferPolygon(p.polyLonLat, p.distanceM, { cellSizeM: p.cellSizeM, maxCells: p.maxCells }),
  'buffer.dissolve': (p) => dissolveBuffers(p.inputs, { cellSizeM: p.cellSizeM, maxCells: p.maxCells }),
  'buffer.union': (p) => unionBuffered(p.a, p.b, { cellSizeM: p.cellSizeM, maxCells: p.maxCells }),
};

/** kind → 结果里要逐字节比较的 TypedArray；null = 深比较（streams/vectorize/buffer 类）。 */
function rasterArrays(kind: AnalysisJobKind, result: unknown): ArrayBufferView[] | null {
  if (kind === 'hydro.fillDepressions') {
    const r = result as FillResult;
    return [r.filled, r.fillDepth, r.filledMask];
  }
  if (kind === 'hydro.slope') {
    const r = result as SlopeResult;
    return [r.slopeDeg, r.tanBeta];
  }
  if (kind === 'hydro.streams' || kind === 'hydro.vectorize' || kind.startsWith('buffer.')) return null;
  return [result as ArrayBufferView];
}

describe('同步 vs FakeWorker 池 vs inline 池逐位一致', () => {
  it('13 种 kind 三路结果一致', async () => {
    for (const kind of ANALYSIS_JOB_KINDS) {
      const payload = payloads[kind];
      const expected = SYNC[kind](payload);
      const viaFake = await fakePool.run(kind, payload);
      const viaInline = await inlinePool.run(kind, payload);
      const arrays = rasterArrays(kind, expected);
      if (arrays === null) {
        expect(viaFake, kind).toEqual(expected);
        expect(viaInline, kind).toEqual(expected);
      } else {
        const fakeArr = rasterArrays(kind, viaFake) as ArrayBufferView[];
        const inlineArr = rasterArrays(kind, viaInline) as ArrayBufferView[];
        for (let i = 0; i < arrays.length; i++) {
          expect(Buffer.compare(toBuffer(fakeArr[i]), toBuffer(arrays[i])), `${kind}[${i}]`).toBe(0);
          expect(Buffer.compare(toBuffer(inlineArr[i]), toBuffer(arrays[i])), `${kind}[${i}]`).toBe(0);
        }
      }
    }
  });
});

describe('反例（协议完整性）', () => {
  it('tamperResult 截短 TypedArray → RESULT_INVALID', async () => {
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => new FakeWorker(info.workerUrl, {
        tamperResult: (result: unknown) => {
          const r = result as FillResult;
          return { ...r, filled: r.filled.subarray(0, 8) };
        },
      }),
    });
    await expect(pool.run('hydro.fillDepressions', payloads['hydro.fillDepressions'])).rejects.toMatchObject({
      code: 'RESULT_INVALID',
    });
    pool.dispose();
  });
});

describe('反例（结果损坏 / 非法进度 / 吞错不回包）', () => {
  it('tamperResult 缺字段 → RESULT_INVALID', async () => {
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => new FakeWorker(info.workerUrl, {
        tamperResult: () => ({}),
      }),
    });
    await expect(pool.run('hydro.fillDepressions', payloads['hydro.fillDepressions'])).rejects.toMatchObject({
      code: 'RESULT_INVALID',
    });
    pool.dispose();
  });

  it('tamperResult 类型错（Float64Array 位置给 Uint8Array）→ RESULT_INVALID', async () => {
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => new FakeWorker(info.workerUrl, {
        tamperResult: () => new Uint8Array(NX * NY),
      }),
    });
    await expect(pool.run('hydro.flowAccumulation', payloads['hydro.flowAccumulation'])).rejects.toMatchObject({
      code: 'RESULT_INVALID',
    });
    pool.dispose();
  });

  it('badProgress 越界 fraction → RESULT_INVALID 并硬杀槽位', async () => {
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => new FakeWorker(info.workerUrl, { badProgress: true }),
    });
    await expect(pool.run('hydro.slope', payloads['hydro.slope'])).rejects.toMatchObject({
      code: 'RESULT_INVALID',
    });
    pool.dispose();
  });

  it('swallowError 不回包 → timeoutMs 到期 TimeoutError', async () => {
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => new FakeWorker(info.workerUrl, { swallowError: true }),
    });
    const bad = { ...payloads['buffer.union'], b: 42 };
    await expect(pool.run('buffer.union', bad, { timeoutMs: 30 })).rejects.toMatchObject({
      name: 'TimeoutError',
      code: 'TIMEOUT',
    });
    pool.dispose();
  });

  it('swallowError 不回包 → dispose() 时 reject DISPOSED', async () => {
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => new FakeWorker(info.workerUrl, { swallowError: true }),
    });
    const bad = { ...payloads['buffer.union'], b: 42 };
    const p = pool.run('buffer.union', bad, { timeoutMs: 0 });
    await new Promise((resolve) => setTimeout(resolve, 5));
    pool.dispose();
    await expect(p).rejects.toMatchObject({ code: 'DISPOSED' });
  });
});

describe('C-8 number[] 输入逐位一致', () => {
  it('dem 以 number[] 传入：FakeWorker 池 / inline 池与同步 computeSlope 逐位一致', async () => {
    const arr = Array.from(makeDem());
    const expected = computeSlope(Float64Array.from(arr), NX, NY, 100);
    const fake = await fakePool.run('hydro.slope', { dem: arr, nx: NX, ny: NY, cellSizeM: 100 });
    const inline = await inlinePool.run('hydro.slope', { dem: arr, nx: NX, ny: NY, cellSizeM: 100 });
    expect(Buffer.compare(toBuffer(fake.slopeDeg), toBuffer(expected.slopeDeg))).toBe(0);
    expect(Buffer.compare(toBuffer(fake.tanBeta), toBuffer(expected.tanBeta))).toBe(0);
    expect(Buffer.compare(toBuffer(inline.slopeDeg), toBuffer(expected.slopeDeg))).toBe(0);
    expect(Buffer.compare(toBuffer(inline.tanBeta), toBuffer(expected.tanBeta))).toBe(0);
  });
});

afterAll(() => {
  fakePool.dispose();
  inlinePool.dispose();
});
