/**
 * poolBehavior.spec.ts —— 池行为：取消 / 超时 / 降级 / 队列上限 / 崩溃恢复 / 传输 / URL 覆盖隔离。
 * 全部用 FakeWorker 经 workerFactory 注入，不依赖真实 Worker。
 */

import { afterAll, describe, expect, it } from 'vitest';

import {
  AnalysisWorkerPool,
  configureAnalysisWorkerUrl,
  disposeSharedAnalysisPool,
  getAnalysisWorkerUrlOverride,
  getSharedAnalysisPool,
} from '../../../src/analysis/worker/analysisWorkerPool';
import { fillDepressions } from '../../../src/analysis/HydroAnalysis';
import {
  configureSensorWorkerUrl,
  getSensorWorkerUrlOverride,
} from '../../../src/sensors/workerUrl';
import { FakeWorker } from './fakeWorker';
import type { FakeWorkerOptions } from './fakeWorker';
import type { AnalysisWorkerPoolOptions } from '../../../src/analysis/worker/analysisWorkerPool';
import { makeDem, makePayloads } from './fixtures';

const payloads = makePayloads();

/** 造池：默认 poolSize 1、ready 1s、无空闲回收，fake 经工厂注入并记录到 createdWorkers。 */
const createdWorkers: FakeWorker[] = [];

function makePool(fakeOpts: FakeWorkerOptions = {}, poolOpts: Partial<AnalysisWorkerPoolOptions> = {}) {
  createdWorkers.length = 0;
  return new AnalysisWorkerPool({
    poolSize: 1,
    readyTimeoutMs: 1000,
    idleTimeoutMs: 0,
    ...poolOpts,
    workerFactory: (_slot, info) => {
      const worker = new FakeWorker(info.workerUrl, fakeOpts);
      createdWorkers.push(worker);
      return worker;
    },
  });
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

describe('取消与超时', () => {
  it('排队中取消：出队 reject AbortError，且从未派发给 worker', async () => {
    const pool = makePool({ delayMs: 40 }, { poolSize: 1 });
    const a = pool.run('hydro.fillDepressions', payloads['hydro.fillDepressions']);
    const ctrl = new AbortController();
    const b = pool.run('hydro.slope', payloads['hydro.slope'], { signal: ctrl.signal });
    ctrl.abort();
    await expect(b).rejects.toMatchObject({ name: 'AbortError', code: 'ABORTED' });
    const res = await a;
    expect(res).toBeDefined();
    expect(createdWorkers[0].requests.length).toBe(1);
    expect(pool.stats.cancelled).toBe(1);
    expect(pool.stats.completed).toBe(1);
    pool.dispose();
  });

  it('协作取消（FakeWorker 延迟档实为开工前取消；真 worker 同步作业只在结束后看到 cancel）：发 cancel → reject AbortError', async () => {
    const pool = makePool({ delayMs: 40 });
    const ctrl = new AbortController();
    const a = pool.run('hydro.fillDepressions', payloads['hydro.fillDepressions'], { signal: ctrl.signal });
    await sleep(5);
    ctrl.abort();
    await expect(a).rejects.toMatchObject({ name: 'AbortError', code: 'ABORTED' });
    expect(createdWorkers[0].cancels.length).toBe(1);
    expect(createdWorkers[0].terminated).toBe(false);
    expect(pool.stats.cancelled).toBe(1);
    pool.dispose();
  });

  it('忽略 cancel：100 ms 硬杀 terminate，任务 reject AbortError', async () => {
    const pool = makePool({ delayMs: 500, ignoreCancel: true });
    const ctrl = new AbortController();
    const a = pool.run('hydro.fillDepressions', payloads['hydro.fillDepressions'], { signal: ctrl.signal });
    await sleep(5);
    const t0 = Date.now();
    ctrl.abort();
    await expect(a).rejects.toMatchObject({ name: 'AbortError', code: 'ABORTED' });
    expect(Date.now() - t0).toBeGreaterThanOrEqual(80);
    expect(createdWorkers[0].terminated).toBe(true);
    expect(pool.stats.cancelled).toBe(1);
    pool.dispose();
  });

  it('双重 abort 幂等：cancel 只发一次，统计 cancelled 只加一', async () => {
    const pool = makePool({ delayMs: 40 });
    const ctrl = new AbortController();
    const a = pool.run('hydro.fillDepressions', payloads['hydro.fillDepressions'], { signal: ctrl.signal });
    await sleep(5);
    ctrl.abort();
    ctrl.abort();
    await expect(a).rejects.toMatchObject({ code: 'ABORTED' });
    expect(createdWorkers[0].cancels.length).toBe(1);
    expect(pool.stats.cancelled).toBe(1);
    pool.dispose();
  });

  it('timeoutMs 到期：reject TimeoutError（code TIMEOUT），硬杀无响应 worker', async () => {
    const pool = makePool({ noReply: true });
    const t0 = Date.now();
    const a = pool.run('hydro.fillDepressions', payloads['hydro.fillDepressions'], { timeoutMs: 50 });
    await expect(a).rejects.toMatchObject({ name: 'TimeoutError', code: 'TIMEOUT' });
    expect(Date.now() - t0).toBeGreaterThanOrEqual(120);
    expect(createdWorkers[0].terminated).toBe(true);
    expect(pool.stats.failed).toBe(1);
    pool.dispose();
  });

  it('timeoutMs=0 不限时：正常完成', async () => {
    const pool = makePool();
    const res = await pool.run('hydro.slope', payloads['hydro.slope'], { timeoutMs: 0 });
    expect(res).toBeDefined();
    pool.dispose();
  });
});

describe('降级', () => {
  it('环境无 Worker（无工厂）→ inline-only，fallbacks=1，结果正确', async () => {
    const pool = new AnalysisWorkerPool({ poolSize: 1, idleTimeoutMs: 0 });
    expect(pool.usesWorkers).toBe(false);
    const res = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    expect(pool.stats.fallbacks).toBe(1);
    expect(pool.stats.completed).toBe(1);
    pool.dispose();
  });

  it('工厂抛错 → 切 inline 完成，fallbacks=1', async () => {
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      workerFactory: () => {
        throw new Error('boom');
      },
    });
    const res = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    expect(pool.stats.fallbacks).toBe(1);
    pool.dispose();
  });

  it('noReady 握手超时 → 切 inline，排队任务改道完成', async () => {
    const pool = makePool({ noReady: true }, { readyTimeoutMs: 20 });
    const res = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    expect(pool.stats.fallbacks).toBe(1);
    pool.dispose();
  });

  it('ready 前 onerror（脚本加载失败）→ 切 inline 不重建风暴（created===1）', async () => {
    const pool = makePool({ loadFail: true }, { readyTimeoutMs: 200 });
    const res = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    expect(pool.stats.fallbacks).toBe(1);
    expect(createdWorkers.length).toBe(1);
    expect(pool.usesWorkers).toBe(false);
    const res2 = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res2).toBeDefined();
    expect(createdWorkers.length).toBe(1);
    pool.dispose();
  });
});

describe('传输语义', () => {
  it('缺省：输入不被 detach，结果缓冲独立于输入', async () => {
    const pool = makePool();
    const dem = makeDem();
    const before = dem[0];
    const filled = (await pool.run('hydro.fillDepressions', { dem, nx: 8, ny: 8 })) as {
      filled: Float32Array;
    };
    expect(dem[0]).toBe(before);
    expect(filled.filled.buffer).not.toBe(dem.buffer);
    pool.dispose();
  });

  it('transferInputs:true → 输入 dem 被 detach（byteLength===0），结果仍完整', async () => {
    const pool = makePool();
    const dem = makeDem();
    const out = (await pool.run('hydro.fillDepressions', { dem, nx: 8, ny: 8 }, { transferInputs: true })) as {
      filled: Float32Array;
    };
    expect(dem.byteLength).toBe(0);
    expect(out.filled.byteLength).toBe(256);
    pool.dispose();
  });
});

describe('队列与崩溃恢复', () => {
  it('200 任务 / poolSize 2 / queueLimit 32：超限 QUEUE_FULL，其余全部完成', async () => {
    const pool = makePool({}, { poolSize: 2, queueLimit: 32 });
    const results = await Promise.allSettled(
      Array.from({ length: 200 }, () => pool.run('hydro.slope', payloads['hydro.slope'])),
    );
    const rejected = results.filter((r): r is PromiseRejectedResult => r.status === 'rejected');
    const fulfilled = results.filter((r) => r.status === 'fulfilled');
    expect(fulfilled.length).toBe(32);
    expect(rejected.length).toBe(168);
    for (const r of rejected) expect((r.reason as { code?: string }).code).toBe('QUEUE_FULL');
    expect(pool.stats.failed).toBe(168);
    pool.dispose();
  });

  it('onerror 崩溃：当前任务 WORKER_CRASHED，下一任务重建 worker 并成功', async () => {
    let count = 0;
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => {
        count += 1;
        return new FakeWorker(info.workerUrl, count === 1 ? { crashOnRequest: true } : {});
      },
    });
    await expect(pool.run('hydro.slope', payloads['hydro.slope'])).rejects.toMatchObject({
      code: 'WORKER_CRASHED',
    });
    const res = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    expect(count).toBeGreaterThanOrEqual(2);
    pool.dispose();
  });

  it('onmessageerror 崩溃：同样按 WORKER_CRASHED 结算并可恢复', async () => {
    let count = 0;
    const pool = new AnalysisWorkerPool({
      poolSize: 1,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => {
        count += 1;
        return new FakeWorker(info.workerUrl, count === 1 ? { messageErrorOnRequest: true } : {});
      },
    });
    await expect(pool.run('hydro.slope', payloads['hydro.slope'])).rejects.toMatchObject({
      code: 'WORKER_CRASHED',
    });
    const res = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    pool.dispose();
  });
});

describe('Worker URL 覆盖隔离', () => {
  it('分析池用自己的覆盖值，不误用传感器覆盖值', () => {
    configureSensorWorkerUrl('https://sensor.example/s.js');
    configureAnalysisWorkerUrl(null);
    try {
      const pool = makePool();
      pool.warmup();
      expect(createdWorkers.length).toBe(1);
      expect(createdWorkers[0].workerUrl).toContain('analysis.worker');
      expect(createdWorkers[0].workerUrl).not.toContain('sensor.example');
      pool.dispose();

      configureAnalysisWorkerUrl('https://cdn.example/a.js');
      const pool2 = makePool();
      pool2.warmup();
      expect(createdWorkers[0].workerUrl).toBe('https://cdn.example/a.js');
      expect(getAnalysisWorkerUrlOverride()).toBe('https://cdn.example/a.js');
      expect(getSensorWorkerUrlOverride()).toBe('https://sensor.example/s.js');
      pool2.dispose();
    } finally {
      configureAnalysisWorkerUrl(null);
      configureSensorWorkerUrl(null);
    }
  });
});

describe('C-2 迟到结果不取（abort/timeout 宽限窗口内）', () => {
  it('abort 后结果到达 → reject AbortError', async () => {
    const pool = makePool({ delayMs: 20, ignoreCancel: true });
    const ctrl = new AbortController();
    const a = pool.run('hydro.slope', payloads['hydro.slope'], { signal: ctrl.signal });
    await sleep(5);
    ctrl.abort();
    await expect(a).rejects.toMatchObject({ name: 'AbortError', code: 'ABORTED' });
    expect(pool.stats.cancelled).toBe(1);
    expect(pool.stats.completed).toBe(0);
    expect(createdWorkers[0].terminated).toBe(true);
    pool.dispose();
  });

  it('timeout 后结果到达 → reject TimeoutError', async () => {
    const pool = makePool({ delayMs: 25, ignoreCancel: true });
    const a = pool.run('hydro.slope', payloads['hydro.slope'], { timeoutMs: 10 });
    await expect(a).rejects.toMatchObject({ name: 'TimeoutError', code: 'TIMEOUT' });
    expect(pool.stats.failed).toBe(1);
    expect(pool.stats.completed).toBe(0);
    expect(createdWorkers[0].terminated).toBe(true);
    pool.dispose();
  });
});
describe('C-3 warmup 槽位 idle 回收', () => {
  it('warmup 建 2 槽 → idleTimeoutMs 到期 workers 归零，再跑任务懒重建', async () => {
    const pool = makePool({}, { poolSize: 2, idleTimeoutMs: 150 });
    pool.warmup();
    expect(pool.stats.workers).toBe(2);
    await sleep(210);
    expect(pool.stats.workers).toBe(0);
    const res = await pool.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    expect(pool.stats.workers).toBe(2);
    pool.dispose();
  });
});
describe('C-4 inline 降级后上限与超时不失效', () => {
  it('inline 队列满 → 超限 reject QUEUE_FULL', async () => {
    const pool = new AnalysisWorkerPool({ mode: 'inline', queueLimit: 2 });
    const ps: Array<Promise<unknown>> = [];
    for (let i = 0; i < 5; i += 1) ps.push(pool.run('hydro.slope', payloads['hydro.slope']));
    const rs = await Promise.allSettled(ps);
    const ok = rs.filter((r) => r.status === 'fulfilled').length;
    const rej = rs.filter((r) => r.status === 'rejected' && (r.reason as { code?: string }).code === 'QUEUE_FULL');
    expect(ok).toBe(2);
    expect(rej.length).toBe(3);
    expect(pool.stats.failed).toBe(3);
    pool.dispose();
  });

  it('inline 长作业跑超 timeoutMs → reject TimeoutError', async () => {
    const pool = new AnalysisWorkerPool({ mode: 'inline' });
    const n = 256;
    const dem = new Float64Array(n * n);
    for (let i = 0; i < dem.length; i += 1) dem[i] = Math.random();
    const a = pool.run('hydro.fillDepressions', { dem, nx: n, ny: n }, { timeoutMs: 1 });
    await expect(a).rejects.toMatchObject({ name: 'TimeoutError', code: 'TIMEOUT' });
    expect(pool.stats.failed).toBe(1);
    pool.dispose();
  });

  it('inline 排队任务 timeoutMs 到期 → reject TimeoutError，前一条正常完成', async () => {
    const pool = new AnalysisWorkerPool({ mode: 'inline' });
    const n = 256;
    const dem = new Float64Array(n * n);
    for (let i = 0; i < dem.length; i += 1) dem[i] = Math.random();
    const a = pool.run('hydro.fillDepressions', { dem, nx: n, ny: n });
    const b = pool.run('hydro.slope', payloads['hydro.slope'], { timeoutMs: 1 });
    await expect(b).rejects.toMatchObject({ name: 'TimeoutError', code: 'TIMEOUT' });
    await expect(a).resolves.toBeDefined();
    expect(pool.stats.failed).toBe(1);
    pool.dispose();
  });
});
describe('C-5 transferInputs 子视图拷贝移交', () => {
  it('子视图输入先 slice 拷贝再移交：原缓冲不 detach、结果与同步一致、transfer 非原缓冲', async () => {
    const pool = makePool();
    const src = makeDem();
    const big = new Float32Array(128);
    const sub = big.subarray(0, 64);
    sub.set(src);
    const res = await pool.run('hydro.fillDepressions', { dem: sub, nx: 8, ny: 8 }, { transferInputs: true });
    expect(big.byteLength).toBe(512);
    expect(createdWorkers[0].transfers[0].length).toBe(1);
    expect(createdWorkers[0].transfers[0][0]).not.toBe(big.buffer);
    expect(res.filled.byteLength).toBe(256);
    expect(res.filled).toEqual(fillDepressions(src, 8, 8).filled);
    pool.dispose();
  });
});
describe('C-8 共享单例池', () => {
  it('getSharedAnalysisPool 幂等返回同实例；dispose 后 run reject DISPOSED，再取为新实例', async () => {
    disposeSharedAnalysisPool();
    const p1 = getSharedAnalysisPool();
    const p2 = getSharedAnalysisPool();
    expect(p2).toBe(p1);
    const res = await p1.run('hydro.slope', payloads['hydro.slope']);
    expect(res).toBeDefined();
    disposeSharedAnalysisPool();
    expect(p1.disposed).toBe(true);
    await expect(p1.run('hydro.slope', payloads['hydro.slope'])).rejects.toMatchObject({ code: 'DISPOSED' });
    const p3 = getSharedAnalysisPool();
    expect(p3).not.toBe(p1);
    disposeSharedAnalysisPool();
  });
});
describe('R2-2 降级时在途 transferInputs 任务不重排', () => {
  it('在途 transferInputs 任务在降级时以 WORKER_CRASHED 结算（输入已移交）', async () => {
    createdWorkers.length = 0;
    const pool = new AnalysisWorkerPool({
      poolSize: 2,
      readyTimeoutMs: 1000,
      idleTimeoutMs: 0,
      workerFactory: (_slot, info) => {
        const w = new FakeWorker(info.workerUrl, _slot === 1 ? { loadFail: true } : { delayMs: 50 });
        createdWorkers.push(w);
        return w;
      },
    });
    const a = pool.run('hydro.slope', payloads['hydro.slope'], { transferInputs: true });
    await expect(a).rejects.toMatchObject({ code: 'WORKER_CRASHED', message: expect.stringContaining('无法在主线程重跑') });
    expect(pool.stats.workers).toBe(0);
    pool.dispose();
  });
});
afterAll(() => {
  configureAnalysisWorkerUrl(null);
  configureSensorWorkerUrl(null);
});
