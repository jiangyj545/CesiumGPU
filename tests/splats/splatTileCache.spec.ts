// SplatTileCache（T4）：加载队列 / 并发限制 / 失败重试（退避）/ LRU 驱逐 / destroy 语义。
//
// 红-proof：
//  ① 把 _evictOverflow 的 `protectedSet.has(entry.url)` 跳过删掉 → 「保护集不驱逐」必红；
//  ② 把 _onLoadFailure 的 `entry.attempts <= this._loadRetries` 分支删掉（恒 failed）→
//     「重试上限 / onError 一次」必红；
//  ③ 把 _isCurrent 的 `this._destroyed` 检查删掉 → 「destroy 后迟到结果不提交」必红；
//  ④ 把 setResident / markFailed 里的 _cancelInFlight 调用删掉 → 「手动路径取消在途加载」必红；
//  ⑤ 驱逐 victim 比较去掉 `entry.url < victim.url` 平局分支 → 「平局 url 升序」必红。
import { describe, expect, it, vi } from 'vitest';
import {
  LruTileCache,
  type SplatTileCacheEntry,
  type SplatTileLoader,
} from '../../src/splats/SplatTileCache';

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (v: T) => void;
  reject: (e: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

/** 真实定时器下等待全部微任务与 0ms 定时器。 */
function flush(): Promise<void> {
  return new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });
}

/** 假定时器下只冲微任务，不推进时间。 */
async function tickFake(): Promise<void> {
  await vi.advanceTimersByTimeAsync(0);
}

describe('LruTileCache：选项校验', () => {
  it('非法选项抛错（前缀 SplatTileCache:）；合法边界值接受', () => {
    const bads: unknown[] = [
      { maxResidentSplats: -1 },
      { maxResidentSplats: 1.5 },
      { maxResidentTiles: -1 },
      { maxResidentTiles: '10' },
      { maxConcurrentLoads: 0 },
      { maxConcurrentLoads: 1.5 },
      { loadRetries: -1 },
      { loadRetries: 0.5 },
      { retryDelayMs: -0.1 },
      { retryDelayMs: Number.POSITIVE_INFINITY },
      { retryDelayMs: Number.NaN },
      { loader: 1 as unknown as SplatTileLoader<string> },
      { onResident: 'x' as unknown as (e: SplatTileCacheEntry<string>) => void },
      { onEvict: 'x' as unknown as (e: SplatTileCacheEntry<string>) => void },
      { onError: 'x' as unknown as (e: SplatTileCacheEntry<string>, err: Error) => void },
    ];
    for (const opts of bads) {
      expect(() => new LruTileCache<string>(opts as never)).toThrow(/^SplatTileCache: /);
    }
    expect(() => new LruTileCache<string>({
      maxResidentSplats: 0,
      maxResidentTiles: 0,
      maxConcurrentLoads: 1,
      loadRetries: 0,
      retryDelayMs: 0,
    })).not.toThrow();
  });
});

describe('LruTileCache：手动路径（无 loader）', () => {
  it('acquire 建条目（count 缺省 1、pending、attempts 0、lastSelectedFrame −1）', () => {
    const cache = new LruTileCache<string>();
    const e = cache.acquire('u');
    expect(e.url).toBe('u');
    expect(e.count).toBe(1);
    expect(e.state).toBe('pending');
    expect(e.attempts).toBe(0);
    expect(e.lastSelectedFrame).toBe(-1);
    expect(e.value).toBe(null);
    expect(e.error).toBe(null);
    expect(cache.size).toBe(1);
    expect(cache.has('u')).toBe(true);
    expect(cache.get('u')).toBe(e);
    expect(cache.get('missing')).toBeUndefined();
    expect(cache.list()).toEqual([e]);
    expect(cache.loadingCount).toBe(0);
    expect(cache.pendingCount).toBe(1);
    expect(cache.failedCount).toBe(0);
    expect(cache.destroyed).toBe(false);
  });

  it('acquire 同 url 去重（同一条目）并更新 count；非法参数抛错', () => {
    const cache = new LruTileCache<string>();
    const e1 = cache.acquire('u', 10);
    const e2 = cache.acquire('u', 25);
    expect(e2).toBe(e1);
    expect(e1.count).toBe(25);
    expect(cache.size).toBe(1);
    expect(() => cache.acquire('')).toThrow(/^SplatTileCache: /);
    expect(() => cache.acquire(3 as unknown as string)).toThrow(/^SplatTileCache: /);
    for (const bad of [0, -1, 1.5, Number.NaN]) {
      expect(() => cache.acquire('u', bad)).toThrow(/^SplatTileCache: /);
    }
  });

  it('setResident 建档/转 resident/计账，onResident 收到条目；重复提交按新 count 重算', () => {
    const seen: SplatTileCacheEntry<string>[] = [];
    const cache = new LruTileCache<string>({ onResident: (e) => seen.push(e) });
    const e = cache.setResident('a', 'A', 100);
    expect(e.state).toBe('resident');
    expect(e.value).toBe('A');
    expect(e.count).toBe(100);
    expect(cache.residentSplats).toBe(100);
    expect(cache.residentTiles).toBe(1);
    expect(seen.length).toBe(1);

    // 覆盖同一条目：先扣旧 count 再加新 count，residentTiles 不重复计
    const e2 = cache.setResident('a', 'A2', 40);
    expect(e2).toBe(e);
    expect(e.value).toBe('A2');
    expect(cache.residentSplats).toBe(40);
    expect(cache.residentTiles).toBe(1);
    expect(seen.length).toBe(2);

    // 不传 count 时沿用旧 count
    cache.setResident('a', 'A3');
    expect(cache.residentSplats).toBe(40);
  });

  it('acquire 更新 resident 条目的 count 会同步常驻计数；不传 count 不变', () => {
    const cache = new LruTileCache<string>();
    cache.setResident('a', 'v', 100);
    cache.acquire('a', 250);
    expect(cache.get('a')?.count).toBe(250);
    expect(cache.residentSplats).toBe(250);
    expect(cache.residentTiles).toBe(1);
    cache.acquire('a');
    expect(cache.get('a')?.count).toBe(250);
    cache.acquire('a', 250);
    expect(cache.residentSplats).toBe(250);
  });

  it('markFailed：转 failed、attempts+1、错误归一化、value 清空、onError 一次；原 resident 退计数', () => {
    const errs: Error[] = [];
    const cache = new LruTileCache<string>({ onError: (_e, err) => errs.push(err) });
    const e = cache.acquire('u', 10);
    cache.markFailed('u', 'boom');
    expect(e.state).toBe('failed');
    expect(e.value).toBe(null);
    expect(e.error).toBeInstanceOf(Error);
    expect(e.error?.message).toBe('boom');
    expect(e.attempts).toBe(1);
    expect(errs.length).toBe(1);
    expect(errs[0]).toBe(e.error);
    expect(cache.failedCount).toBe(1);

    const real = new Error('real');
    cache.setResident('r', 'v', 100);
    expect(cache.residentSplats).toBe(100);
    const rf = cache.markFailed('r', real);
    expect(rf.error).toBe(real); // Error 实例原样透传
    expect(cache.residentSplats).toBe(0);
    expect(cache.residentTiles).toBe(0);
    expect(cache.failedCount).toBe(2);

    const auto = cache.markFailed('never-seen', new Error('auto'));
    expect(auto.state).toBe('failed');
    expect(auto.count).toBe(1);
    expect(cache.failedCount).toBe(3);
    expect(errs.length).toBe(3);
  });

  it('retry 只对 failed 生效：重置为 pending（attempts 0、error/value 清空）；其余状态返回 false', () => {
    const cache = new LruTileCache<string>();
    expect(cache.retry('missing')).toBe(false);
    cache.acquire('p');
    expect(cache.retry('p')).toBe(false); // pending
    cache.setResident('r', 'v');
    expect(cache.retry('r')).toBe(false); // resident

    cache.acquire('f', 10);
    cache.markFailed('f', 'x');
    expect(cache.get('f')?.attempts).toBe(1);
    expect(cache.retry('f')).toBe(true);
    const f = cache.get('f');
    expect(f?.state).toBe('pending');
    expect(f?.attempts).toBe(0);
    expect(f?.error).toBe(null);
    expect(f?.value).toBe(null);
    expect(cache.retry('f')).toBe(false); // 已回到 pending
    expect(cache.failedCount).toBe(0);
    expect(cache.pendingCount).toBe(2);
  });

  it('touch / markSelected 校验与帧号更新', () => {
    const cache = new LruTileCache<string>();
    cache.setResident('a', 'A', 10);
    cache.touch('a', 7);
    expect(cache.get('a')?.lastSelectedFrame).toBe(7);
    cache.touch('absent', 9); // 不存在则忽略
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => cache.touch('a', bad)).toThrow(/^SplatTileCache: /);
      expect(() => cache.markSelected(['a'], bad)).toThrow(/^SplatTileCache: /);
    }
    expect(() => cache.markSelected(['a', ''], 1)).toThrow(/^SplatTileCache: /);
    expect(cache.get('a')?.lastSelectedFrame).toBe(7); // 校验失败不留下半更新的帧号
    expect(() => cache.markSelected([1 as unknown as string], 1)).toThrow(/^SplatTileCache: /);
    cache.markSelected(['a'], 11);
    expect(cache.get('a')?.lastSelectedFrame).toBe(11);
  });
});

describe('LruTileCache：加载队列 / 并发 / 去重', () => {
  it('缺省并发 4：第 5 个排队，完成一个后才启动它', async () => {
    const deferreds = new Map<string, Deferred<string>>();
    const loaderCalls: string[] = [];
    const cache = new LruTileCache<string>({
      loader: (entry) => {
        loaderCalls.push(entry.url);
        const d = deferred<string>();
        deferreds.set(entry.url, d);
        return d.promise;
      },
    });
    for (let i = 0; i < 5; i++) cache.acquire(`u${i}`, i === 4 ? 20 : 10);
    expect(loaderCalls).toEqual(['u0', 'u1', 'u2', 'u3']);
    expect(cache.loadingCount).toBe(4);
    expect(cache.pendingCount).toBe(1);

    deferreds.get('u0')?.resolve('v0');
    await flush();
    expect(loaderCalls).toEqual(['u0', 'u1', 'u2', 'u3', 'u4']);
    expect(cache.loadingCount).toBe(4);
    expect(cache.pendingCount).toBe(0);
    expect(cache.get('u0')?.state).toBe('resident');

    for (const u of ['u1', 'u2', 'u3', 'u4']) deferreds.get(u)?.resolve(`v-${u}`);
    await flush();
    expect(cache.residentTiles).toBe(5);
    expect(cache.residentSplats).toBe(60);
    expect(cache.loadingCount).toBe(0);
  });

  it('maxConcurrentLoads=2 严格按队列顺序启动；loader 收到 loading 条目与 AbortSignal', async () => {
    const calls: string[] = [];
    const signals: AbortSignal[] = [];
    const deferreds = new Map<string, Deferred<string>>();
    const cache = new LruTileCache<string>({
      maxConcurrentLoads: 2,
      loader: (entry, signal) => {
        calls.push(entry.url);
        expect(entry.state).toBe('loading');
        expect(signal.aborted).toBe(false);
        signals.push(signal);
        const d = deferred<string>();
        deferreds.set(entry.url, d);
        return d.promise;
      },
    });
    cache.acquire('a', 10);
    cache.acquire('b', 10);
    cache.acquire('c', 10);
    cache.acquire('d', 10);
    expect(calls).toEqual(['a', 'b']);
    expect(cache.loadingCount).toBe(2);
    expect(cache.pendingCount).toBe(2);

    deferreds.get('a')?.resolve('A');
    await flush();
    expect(calls).toEqual(['a', 'b', 'c']);
    deferreds.get('b')?.resolve('B');
    await flush();
    expect(calls).toEqual(['a', 'b', 'c', 'd']);
    deferreds.get('c')?.resolve('C');
    deferreds.get('d')?.resolve('D');
    await flush();
    expect(cache.residentTiles).toBe(4);
    expect(cache.residentSplats).toBe(40);
    expect(signals.length).toBe(4);
  });

  it('同 url 重复 acquire 只加载一次；加载中更新 count 生效', async () => {
    const d = deferred<string>();
    let calls = 0;
    const cache = new LruTileCache<string>({
      loader: () => {
        calls++;
        return d.promise;
      },
    });
    const e0 = cache.acquire('x', 10);
    const e1 = cache.acquire('x', 99);
    cache.acquire('x');
    expect(e1).toBe(e0);
    expect(calls).toBe(1);
    expect(e0.state).toBe('loading');
    expect(e0.count).toBe(99);
    d.resolve('X');
    await flush();
    expect(e0.state).toBe('resident');
    expect(e0.value).toBe('X');
    expect(e0.attempts).toBe(1);
    expect(cache.residentSplats).toBe(99);
  });
});

describe('LruTileCache：失败与重试', () => {
  it('loader 同步抛错按失败处理（loadRetries=0 立即 failed + onError 一次）', () => {
    let calls = 0;
    const errors: Error[] = [];
    const cache = new LruTileCache<string>({
      loadRetries: 0,
      onError: (_e, err) => errors.push(err),
      loader: () => {
        calls++;
        throw new Error('sync');
      },
    });
    const e = cache.acquire('u', 5);
    expect(calls).toBe(1);
    expect(e.state).toBe('failed');
    expect(e.attempts).toBe(1);
    expect(e.error?.message).toBe('sync');
    expect(errors.length).toBe(1);
    expect(cache.loadingCount).toBe(0);
    expect(cache.failedCount).toBe(1);
  });

  it('重试耗尽（loadRetries=2、delay=0 走微任务）：总尝试 3 次 → failed、onError 一次；acquire 不自动重试', async () => {
    let calls = 0;
    const resident: string[] = [];
    const errors: Error[] = [];
    const cache = new LruTileCache<string>({
      loadRetries: 2,
      retryDelayMs: 0,
      onResident: (e) => resident.push(e.url),
      onError: (_e, err) => errors.push(err),
      loader: () => {
        calls++;
        return Promise.reject(new Error(`net-${calls}`));
      },
    });
    const e = cache.acquire('u', 10);
    expect(e.state).toBe('loading');
    expect(cache.loadingCount).toBe(1);
    await flush();
    expect(calls).toBe(3);
    expect(e.state).toBe('failed');
    expect(e.attempts).toBe(3);
    expect(e.error?.message).toBe('net-3');
    expect(e.value).toBe(null);
    expect(errors.length).toBe(1);
    expect(resident.length).toBe(0);
    expect(cache.failedCount).toBe(1);
    expect(cache.pendingCount).toBe(0);
    expect(cache.loadingCount).toBe(0);

    cache.acquire('u', 10); // failed 终态：不自动重试
    await flush();
    expect(calls).toBe(3);
    expect(e.state).toBe('failed');
    expect(e.attempts).toBe(3);
  });

  it('retry(url) 对 failed 重置 attempts 并立即重新入队加载至成功', async () => {
    let calls = 0;
    const resident: string[] = [];
    const errors: Error[] = [];
    const cache = new LruTileCache<string>({
      loadRetries: 0,
      retryDelayMs: 0,
      onResident: (e) => resident.push(e.url),
      onError: (_e, err) => errors.push(err),
      loader: () => {
        calls++;
        return calls === 1 ? Promise.reject(new Error('first')) : Promise.resolve('ok');
      },
    });
    const e = cache.acquire('u', 10);
    await flush();
    expect(e.state).toBe('failed');
    expect(e.attempts).toBe(1);
    expect(errors.length).toBe(1);

    expect(cache.retry('u')).toBe(true);
    // 有 loader 时 retry 同步 kick 加载：立即 loading、attempts 从 0 重计为 1、错误/值清空
    expect(e.state).toBe('loading');
    expect(e.attempts).toBe(1);
    expect(e.error).toBe(null);
    expect(e.value).toBe(null);
    expect(calls).toBe(2);
    await flush();
    expect(e.state).toBe('resident');
    expect(e.value).toBe('ok');
    expect(e.attempts).toBe(1); // 重置后新一轮
    expect(calls).toBe(2);
    expect(resident.length).toBe(1);
    expect(errors.length).toBe(1);
    expect(cache.retry('u')).toBe(false); // resident 不可 retry
  });

  it('缺省退避 250ms 起、倍增至 500ms（假定时器）：attempts 2 在 250ms、3 在 750ms', async () => {
    vi.useFakeTimers();
    try {
      let calls = 0;
      const errors: Error[] = [];
      const cache = new LruTileCache<string>({
        onError: (_e, err) => errors.push(err),
        loader: () => {
          calls++;
          return Promise.reject(new Error(`e${calls}`));
        },
      });
      const e = cache.acquire('u', 10);
      await tickFake();
      expect(calls).toBe(1);
      expect(e.state).toBe('pending');
      expect(e.attempts).toBe(1);

      await vi.advanceTimersByTimeAsync(249);
      await tickFake();
      expect(calls).toBe(1);
      expect(e.attempts).toBe(1);

      await vi.advanceTimersByTimeAsync(1); // t = 250 → 第二次尝试
      await tickFake();
      expect(calls).toBe(2);
      expect(e.attempts).toBe(2);
      expect(e.state).toBe('pending');

      await vi.advanceTimersByTimeAsync(499); // t = 749：500ms 退避未到
      await tickFake();
      expect(calls).toBe(2);

      await vi.advanceTimersByTimeAsync(1); // t = 750 → 第三次尝试 → 耗尽
      await tickFake();
      expect(calls).toBe(3);
      expect(e.state).toBe('failed');
      expect(e.attempts).toBe(3);
      expect(e.error?.message).toBe('e3');
      expect(errors.length).toBe(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it('markFailed 取消退避定时器（假定时器推进后不再加载）并触发 onError', async () => {
    vi.useFakeTimers();
    try {
      let calls = 0;
      const errors: Error[] = [];
      const cache = new LruTileCache<string>({
        loadRetries: 2,
        retryDelayMs: 100,
        onError: (_e, err) => errors.push(err),
        loader: () => {
          calls++;
          return Promise.reject(new Error(`e${calls}`));
        },
      });
      const e = cache.acquire('u', 10);
      await tickFake();
      expect(calls).toBe(1);
      expect(e.state).toBe('pending');

      cache.markFailed('u', new Error('manual'));
      expect(e.state).toBe('failed');
      expect(e.error?.message).toBe('manual');
      expect(errors.length).toBe(1);

      await vi.advanceTimersByTimeAsync(500);
      await tickFake();
      expect(calls).toBe(1); // 定时器已清，不再重试
      expect(e.state).toBe('failed');
      expect(errors.length).toBe(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it('退避等待中再次 acquire 不绕过退避（不立即重启加载，到点才再试）', async () => {
    vi.useFakeTimers();
    try {
      let calls = 0;
      const cache = new LruTileCache<string>({
        loadRetries: 2,
        retryDelayMs: 100,
        loader: () => {
          calls++;
          return Promise.reject(new Error(`e${calls}`));
        },
      });
      const e = cache.acquire('u', 10);
      await tickFake();
      expect(calls).toBe(1);
      expect(e.state).toBe('pending'); // 退避计时 100ms 中

      const again = cache.acquire('u', 10); // 同 url 再请求：不重置 attempts、不立即 kick loader
      await tickFake();
      expect(again).toBe(e);
      expect(calls).toBe(1);
      expect(e.state).toBe('pending');
      expect(e.attempts).toBe(1);

      await vi.advanceTimersByTimeAsync(100); // 退避到点 → 第二次尝试
      await tickFake();
      expect(calls).toBe(2);
      expect(e.attempts).toBe(2);

      // 退避期间其它块不被队头阻塞：已有退避项的队列里新块仍能立即启动
      const d = deferred<string>();
      let otherCalls = 0;
      const cache2 = new LruTileCache<string>({
        loadRetries: 2,
        retryDelayMs: 1000,
        loader: (entry) => {
          if (entry.url === 'bad') {
            otherCalls++;
            return Promise.reject(new Error('bad'));
          }
          return d.promise;
        },
      });
      cache2.acquire('bad', 10);
      await tickFake();
      expect(otherCalls).toBe(1);
      cache2.acquire('good', 10);
      await tickFake();
      expect(cache2.get('good')?.state).toBe('loading'); // 不被 bad 的 1000ms 退避挡住
      d.resolve('ok');
      await tickFake();
      expect(cache2.get('good')?.state).toBe('resident');
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('LruTileCache：手动路径取消在途加载（代次防迟到结果）', () => {
  it('setResident 取消在途：abort signal，迟到的 resolve / reject 均被忽略', async () => {
    const dResolve = deferred<string>();
    const dReject = deferred<string>();
    const deferreds = [dResolve, dReject];
    const signals: AbortSignal[] = [];
    const resident: string[] = [];
    const errors: Error[] = [];
    const cache = new LruTileCache<string>({
      onResident: (e) => resident.push(e.url),
      onError: (_e, err) => errors.push(err),
      loader: (_entry, signal) => {
        signals.push(signal);
        const d = deferreds[signals.length - 1];
        return d.promise;
      },
    });
    const u = cache.acquire('u', 10);
    expect(u.state).toBe('loading');
    cache.setResident('u', 'manual', 20);
    expect(signals[0].aborted).toBe(true);
    expect(u.state).toBe('resident');
    expect(cache.residentSplats).toBe(20);
    expect(u.attempts).toBe(1);

    dResolve.resolve('late');
    await flush();
    expect(u.value).toBe('manual');
    expect(cache.residentSplats).toBe(20);
    expect(resident).toEqual(['u']);
    expect(errors.length).toBe(0);

    const v = cache.acquire('v', 10);
    expect(v.state).toBe('loading');
    cache.setResident('v', 'm2', 10);
    expect(signals[1].aborted).toBe(true);
    dReject.reject(new Error('late-reject'));
    await flush();
    expect(v.state).toBe('resident');
    expect(v.value).toBe('m2');
    expect(errors.length).toBe(0);
    expect(resident).toEqual(['u', 'v']);
  });

  it('markFailed 取消在途并 abort；迟到 resolve 不提交', async () => {
    const d = deferred<string>();
    let signal!: AbortSignal;
    const errors: Error[] = [];
    const resident: string[] = [];
    const cache = new LruTileCache<string>({
      onResident: (e) => resident.push(e.url),
      onError: (_e, err) => errors.push(err),
      loader: (_entry, s) => {
        signal = s;
        return d.promise;
      },
    });
    const e = cache.acquire('w', 10);
    expect(e.state).toBe('loading');
    cache.markFailed('w', new Error('manual'));
    expect(signal.aborted).toBe(true);
    expect(e.state).toBe('failed');
    expect(e.error?.message).toBe('manual');
    expect(e.attempts).toBe(2); // 1 次已发起尝试 + markFailed 计 1
    expect(errors.length).toBe(1);

    d.resolve('late');
    await flush();
    expect(e.state).toBe('failed');
    expect(e.value).toBe(null);
    expect(resident.length).toBe(0);
    expect(errors.length).toBe(1);
  });
});

describe('LruTileCache：LRU 驱逐', () => {
  it('提交时自动按常驻高斯上限驱逐：平局按 url 升序，驱逐到不超限为止；onEvict 保留 value/state', () => {
    const evicted: SplatTileCacheEntry<number>[] = [];
    const cache = new LruTileCache<number>({
      maxResidentSplats: 200,
      onEvict: (e) => evicted.push(e),
    });
    cache.setResident('a', 1, 100);
    cache.setResident('b', 2, 100);
    expect(cache.residentSplats).toBe(200);
    expect(evicted.length).toBe(0);

    cache.setResident('c', 3, 100); // 300 > 200 → 驱逐 a（平局 url 升序）
    expect(evicted.map((e) => e.url)).toEqual(['a']);
    expect(cache.has('a')).toBe(false);
    expect(cache.get('a')).toBeUndefined();
    expect(evicted[0].value).toBe(1);
    expect(evicted[0].state).toBe('resident');
    expect(cache.residentSplats).toBe(200);
    expect(cache.residentTiles).toBe(2);

    cache.setResident('d', 4, 150); // 350 → 驱逐 b → 250 → 再驱逐 c → 150
    expect(evicted.map((e) => e.url)).toEqual(['a', 'b', 'c']);
    expect(cache.residentSplats).toBe(150);
    expect(cache.residentTiles).toBe(1);
    expect(cache.has('d')).toBe(true);
  });

  it('按 lastSelectedFrame 升序驱逐（旧帧先走）；新提交块在保护集内不被误杀', () => {
    const evicted: string[] = [];
    const cache = new LruTileCache<number>({
      maxResidentSplats: 250,
      onEvict: (e) => evicted.push(e.url),
    });
    cache.setResident('a', 1, 100);
    cache.setResident('b', 2, 100);
    cache.touch('a', 10);
    cache.touch('b', 5);
    cache.markSelected(['c'], 20); // 保护新块 c（其帧号初始 −1，若不保护会被优先驱逐）
    cache.setResident('c', 3, 100);
    expect(evicted).toEqual(['b']); // b(5) 比 a(10) 旧
    expect(cache.has('a')).toBe(true);
    expect(cache.has('b')).toBe(false);
    expect(cache.has('c')).toBe(true);
    expect(cache.residentSplats).toBe(200);
  });

  it('平局按 url 升序（与插入顺序无关）', () => {
    const evicted: string[] = [];
    const cache = new LruTileCache<number>({
      maxResidentSplats: 150,
      onEvict: (e) => evicted.push(e.url),
    });
    cache.setResident('b', 1, 100);
    cache.setResident('a', 2, 100); // 200 > 150 → 平局（帧均 −1）url 升序 → a
    expect(evicted).toEqual(['a']);
    expect(cache.has('b')).toBe(true);
    expect(cache.has('a')).toBe(false);
    expect(cache.residentSplats).toBe(100);
  });

  it('保护集条目永不驱逐（全部受保护则保持超限）；解除保护后 evict() 才驱逐', () => {
    const evicted: string[] = [];
    const cache = new LruTileCache<number>({
      maxResidentSplats: 150,
      onEvict: (e) => evicted.push(e.url),
    });
    cache.markSelected(['a', 'b'], 1);
    cache.setResident('a', 1, 100);
    cache.setResident('b', 2, 100); // 200 > 150 但全受保护 → 不驱逐
    expect(evicted).toEqual([]);
    expect(cache.residentSplats).toBe(200);
    expect(cache.residentTiles).toBe(2);

    cache.markSelected(['b'], 2); // 只保护 b；a 帧号保持 −1
    const removed = cache.evict();
    expect(removed.map((e) => e.url)).toEqual(['a']);
    expect(evicted).toEqual(['a']);
    expect(cache.residentSplats).toBe(100);
    expect(cache.evict()).toEqual([]); // 已不超限
  });

  it('evict(selected) 覆盖本次保护集；返回被驱逐条目', () => {
    const evicted: string[] = [];
    const cache = new LruTileCache<number>({
      maxResidentSplats: 150,
      onEvict: (e) => evicted.push(e.url),
    });
    cache.markSelected(['a', 'b'], 1);
    cache.setResident('a', 1, 100);
    cache.setResident('b', 2, 100);
    expect(evicted).toEqual([]); // 均在记住的保护集内 → 超限未驱逐

    const removed = cache.evict(['a']);
    expect(removed.map((e) => e.url)).toEqual(['b']);
    expect(evicted).toEqual(['b']);
    expect(cache.residentSplats).toBe(100);
    expect(cache.evict([])).toEqual([]);
  });

  it('maxResidentTiles 上限：块数超限时同样按 LRU 驱逐', () => {
    const evicted: string[] = [];
    const cache = new LruTileCache<number>({
      maxResidentTiles: 2,
      onEvict: (e) => evicted.push(e.url),
    });
    cache.setResident('a', 1, 10);
    cache.setResident('b', 2, 10);
    cache.markSelected(['c'], 1);
    cache.setResident('c', 3, 10); // 3 块 > 2 → 非保护 a/b 平局 url 升序 → a
    expect(evicted).toEqual(['a']);
    expect(cache.residentTiles).toBe(2);
    expect(cache.residentSplats).toBe(20);
  });

  it('maxResidentSplats=0：未受保护的提交立即被驱逐；受保护则保留', () => {
    const evicted: string[] = [];
    const cache = new LruTileCache<number>({
      maxResidentSplats: 0,
      onEvict: (e) => evicted.push(e.url),
    });
    cache.setResident('a', 1, 10);
    expect(evicted).toEqual(['a']);
    expect(cache.residentSplats).toBe(0);
    expect(cache.residentTiles).toBe(0);
    expect(cache.size).toBe(0);

    cache.markSelected(['p'], 1);
    cache.setResident('p', 2, 10);
    expect(cache.has('p')).toBe(true);
    expect(cache.residentSplats).toBe(10);
  });
});

describe('LruTileCache：destroy', () => {
  it('abort 在途加载、清条目与计数、忽略迟到 resolve/reject、不触发任何回调', async () => {
    const d1 = deferred<string>();
    const d2 = deferred<string>();
    const signals: AbortSignal[] = [];
    const resident: string[] = [];
    const errors: Error[] = [];
    let calls = 0;
    const cache = new LruTileCache<string>({
      onResident: (e) => resident.push(e.url),
      onError: (_e, err) => errors.push(err),
      loader: (_entry, signal) => {
        calls++;
        signals.push(signal);
        return signals.length === 1 ? d1.promise : d2.promise;
      },
    });
    cache.acquire('u', 10);
    cache.acquire('v', 20);
    expect(cache.loadingCount).toBe(2);

    cache.destroy();
    expect(cache.destroyed).toBe(true);
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(true);
    expect(cache.size).toBe(0);
    expect(cache.residentSplats).toBe(0);
    expect(cache.residentTiles).toBe(0);
    expect(cache.loadingCount).toBe(0);
    expect(cache.pendingCount).toBe(0);
    expect(cache.failedCount).toBe(0);

    d1.resolve('late-ok');
    d2.reject(new Error('late-err'));
    await flush();
    expect(resident.length).toBe(0);
    expect(errors.length).toBe(0);
    expect(cache.size).toBe(0);
    expect(cache.residentSplats).toBe(0);
    expect(calls).toBe(2);
    expect(cache.get('u')).toBeUndefined();
    expect(cache.has('u')).toBe(false);
    expect(cache.list()).toEqual([]);
  });

  it('destroy 不触发 onEvict；幂等；清理退避定时器；之后写方法抛错', async () => {
    vi.useFakeTimers();
    const evicted: string[] = [];
    const errors: Error[] = [];
    let calls = 0;
    const cache = new LruTileCache<string>({
      retryDelayMs: 50,
      onEvict: (e) => evicted.push(e.url),
      onError: (_e, err) => errors.push(err),
      loader: () => {
        calls++;
        return Promise.reject(new Error('fail'));
      },
    });
    try {
      cache.setResident('a', 'A', 10);
      cache.setResident('b', 'B', 10);
      cache.acquire('c', 10);
      await tickFake();
      expect(calls).toBe(1);
      expect(cache.get('c')?.state).toBe('pending'); // 等退避定时器（假时钟排队中）

      cache.destroy();
      expect(cache.destroyed).toBe(true);
      expect(evicted).toEqual([]); // destroy 不走 onEvict
      expect(errors.length).toBe(0);
      expect(cache.size).toBe(0);
      cache.destroy(); // 幂等
      expect(cache.destroyed).toBe(true);
      await vi.advanceTimersByTimeAsync(500);
      await tickFake();
      expect(calls).toBe(1); // 定时器已清
      expect(errors.length).toBe(0);
    } finally {
      vi.useRealTimers();
    }

    expect(() => cache.acquire('x')).toThrow(/缓存已销毁/);
    expect(() => cache.touch('x', 0)).toThrow(/缓存已销毁/);
    expect(() => cache.markSelected([], 0)).toThrow(/缓存已销毁/);
    expect(() => cache.evict()).toThrow(/缓存已销毁/);
    expect(() => cache.setResident('x', 'v')).toThrow(/缓存已销毁/);
    expect(() => cache.markFailed('x', new Error('e'))).toThrow(/缓存已销毁/);
    expect(() => cache.retry('x')).toThrow(/缓存已销毁/);
    expect(cache.has('x')).toBe(false);
    expect(cache.list()).toEqual([]);
  });

  it('destroy 清退避定时器（假定时器全程）：推进不再加载', async () => {
    vi.useFakeTimers();
    try {
      let calls = 0;
      const cache = new LruTileCache<string>({
        loadRetries: 2,
        retryDelayMs: 100,
        loader: () => {
          calls++;
          return Promise.reject(new Error('x'));
        },
      });
      cache.acquire('u', 5);
      await tickFake();
      expect(calls).toBe(1);
      expect(cache.get('u')?.state).toBe('pending');
      cache.destroy();
      await vi.advanceTimersByTimeAsync(1000);
      await tickFake();
      expect(calls).toBe(1);
      expect(cache.size).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });
});
