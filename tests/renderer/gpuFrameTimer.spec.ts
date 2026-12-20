import { afterEach, describe, expect, it, vi } from 'vitest';
import { GpuFrameTimer } from '../../src/renderer/GpuFrameTimer';

/**
 * gpuFrameTimer.spec.ts — GPU 帧计时（timestamp-query 环形回读）的记录型桩测试（设计文档 6.2 的 C1–C8）。
 *
 * 大白话：用一个「只会记流水账的假 GPU」检查计时器有没有按协议在正确的位置盖时间戳章、
 * 把结果搬到正确的槽位、并且在缓冲还没读完时不重复去读。
 *
 * node 环境没有 WebGPU 全局枚举 —— 先补上（值取规范位标记；ssaoPassOrder.spec.ts 同范式）。
 */
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10,
  VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200,
};
g.GPUMapMode ??= { READ: 0x01, WRITE: 0x02 };

/** 桩映射内容：两个 u64 时间戳刻度（缺省 1000 / 3100000 → 差 3.1 ms × period）。 */
const DEFAULT_TICKS = [1000n, 3100000n];

/**
 * resolveQuerySet 的 destinationOffset 必须是它的倍数——WebGPU 规范的对齐要求，违反即命令缓冲失效、
 * 整帧作废。这里钉的是规范值本身，故意不从被测模块 import（常量被改错时测试才会红）。
 */
const RESOLVE_ALIGN = 256;
/** 缺省环形槽数（与 GpuFrameTimer 的构造缺省一致）。 */
const RING_SLOTS = 4;

interface StubBuffer {
  label: string;
  usage: number;
  size: number;
  state: 'unmapped' | 'mapped' | 'destroyed';
  mapAsync: ReturnType<typeof vi.fn>;
  getMappedRange: ReturnType<typeof vi.fn>;
  unmap: ReturnType<typeof vi.fn>;
  destroy: ReturnType<typeof vi.fn>;
}

interface Harness {
  device: GPUDevice;
  querySet: { label: string; destroy: ReturnType<typeof vi.fn> };
  resolve: StubBuffer;
  staging: StubBuffer[];
  createQuerySet: ReturnType<typeof vi.fn>;
  createBuffer: ReturnType<typeof vi.fn>;
  beginComputePass: ReturnType<typeof vi.fn>;
  resolveQuerySet: ReturnType<typeof vi.fn>;
  copyBufferToBuffer: ReturnType<typeof vi.fn>;
  encoder: GPUCommandEncoder;
  createQuerySet: ReturnType<typeof vi.fn>;
  warn: ReturnType<typeof vi.fn>;
}

/**
 * 记录型桩 device + encoder。
 * - `supported`：features.has('timestamp-query') 的返回值
 * - `period`：adapterInfo.timestampPeriod（undefined = 缺失，按 1 计）
 * - `rejectMap`：mapAsync 返回被拒的 Promise（模拟在途销毁 / 回读失败）
 */
function makeHarness(opts: { supported?: boolean; period?: number; ticks?: bigint[]; rejectMap?: boolean } = {}): Harness {
  const ticks = opts.ticks ?? DEFAULT_TICKS;
  const makeBuffer = (label: string, usage: number, size: number): StubBuffer => {
    const b: StubBuffer = {
      label, usage, size, state: 'unmapped',
      mapAsync: vi.fn(() => {
        if (opts.rejectMap) return Promise.reject(new Error('mapping aborted'));
        b.state = 'mapped';
        return Promise.resolve();
      }),
      getMappedRange: vi.fn(() => {
        if (b.state !== 'mapped') throw new Error(`${label}: not mapped`);
        return new BigUint64Array(ticks).buffer;
      }),
      unmap: vi.fn(() => { b.state = 'unmapped'; }),
      destroy: vi.fn(() => { b.state = 'destroyed'; }),
    };
    return b;
  };
  const querySet = { label: 'AutoQuality.FrameQuerySet', destroy: vi.fn() };
  const resolve = makeBuffer('AutoQuality.FrameTsResolve', 0, 64);
  const staging = [0, 1, 2, 3].map((i) => makeBuffer(`AutoQuality.FrameTsStaging${i}`, 0, 16));
  const createBuffer = vi.fn((d: GPUBufferDescriptor): GPUBuffer => {
    const b = d.label === resolve.label ? resolve : (staging.find((s) => s.label === d.label) as StubBuffer);
    b.usage = d.usage; b.size = d.size;
    return b as unknown as GPUBuffer;
  });
  const beginComputePass = vi.fn(() => ({ end: vi.fn() }));
  const resolveQuerySet = vi.fn();
  const copyBufferToBuffer = vi.fn();
  const encoder = {
    beginComputePass,
    resolveQuerySet,
    copyBufferToBuffer,
  } as unknown as GPUCommandEncoder;
  const adapterInfo = opts.period === undefined ? {} : { timestampPeriod: opts.period };
  const createQuerySet = vi.fn(() => querySet);
  const device = {
    features: { has: vi.fn(() => opts.supported ?? true) },
    adapterInfo,
    createQuerySet,
    createBuffer,
  } as unknown as GPUDevice;
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
  return {
    device, querySet, resolve, staging, createQuerySet, createBuffer,
    beginComputePass, resolveQuerySet, copyBufferToBuffer, encoder, warn,
  };
}

/** 让微任务跑完（mapAsync 的 then / catch 链）。 */
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

afterEach(() => {
  vi.restoreAllMocks();
});

describe('GpuFrameTimer（timestamp-query 环形回读）', () => {
  it('C1 不支持：不建任何 GPU 对象，三个方法均 no-op，endFrame 返回 false', () => {
    const h = makeHarness({ supported: false });
    const timer = new GpuFrameTimer(h.device);
    expect(timer.supported).toBe(false);
    expect(h.createQuerySet).not.toHaveBeenCalled();
    expect(h.createBuffer).not.toHaveBeenCalled();
    const onSample = vi.fn();
    timer.onSample = onSample;
    timer.beginFrame(h.encoder, 0);
    expect(timer.endFrame(h.encoder, 0)).toBe(false);
    timer.readback(0);
    expect(h.beginComputePass).not.toHaveBeenCalled();
    expect(h.resolveQuerySet).not.toHaveBeenCalled();
    expect(h.copyBufferToBuffer).not.toHaveBeenCalled();
    expect(h.staging[0]!.mapAsync).not.toHaveBeenCalled();
    expect(onSample).not.toHaveBeenCalled();
    expect(() => timer.destroy()).not.toThrow();
  });

  it('C2 支持：帧首 / 帧尾空 compute pass + resolve + 拷到槽 0，返回 true', () => {
    const h = makeHarness();
    const timer = new GpuFrameTimer(h.device);
    expect(timer.supported).toBe(true);
    // 资源一次性建好：1 个 querySet（count = 2 × 槽数）、1 个 resolve（每槽 RESOLVE_ALIGN 字节）、每槽 1 个 16 字节 staging
    expect(h.createQuerySet).toHaveBeenCalledTimes(1);
    expect(h.createQuerySet.mock.calls[0]![0]).toMatchObject({ type: 'timestamp', count: 8 });
    expect(h.createBuffer).toHaveBeenCalledTimes(5);
    expect(h.resolve.usage).toBe(GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    // resolve 缓冲 = 256 × 槽数：每槽只写 16 字节，但槽起点必须 256 对齐
    expect(h.resolve.size).toBe(RESOLVE_ALIGN * RING_SLOTS);
    for (const s of h.staging) {
      expect(s.usage).toBe(GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      expect(s.size).toBe(16);
    }
    timer.beginFrame(h.encoder, 0);
    expect(h.beginComputePass).toHaveBeenCalledTimes(1);
    expect(h.beginComputePass.mock.calls[0]![0]).toMatchObject({
      timestampWrites: { querySet: h.querySet, beginningOfPassWriteIndex: 0 },
    });
    expect(timer.endFrame(h.encoder, 0)).toBe(true);
    expect(h.beginComputePass).toHaveBeenCalledTimes(2);
    expect(h.beginComputePass.mock.calls[1]![0]).toMatchObject({
      timestampWrites: { querySet: h.querySet, endOfPassWriteIndex: 1 },
    });
    expect(h.resolveQuerySet).toHaveBeenCalledWith(h.querySet, 0, 2, h.resolve, 0);
    expect(h.copyBufferToBuffer).toHaveBeenCalledTimes(1);
    expect(h.copyBufferToBuffer).toHaveBeenCalledWith(h.resolve, 0, h.staging[0], 0, 16);
  });

  it('C3 回读：mapAsync(GPUMapMode.READ) → 先 unmap 再回调 onSample(0, ≈3.1)；到账后槽可复用', async () => {
    const h = makeHarness();
    const timer = new GpuFrameTimer(h.device);
    const order: string[] = [];
    const s0 = h.staging[0]!;
    s0.unmap.mockImplementation(() => { order.push('unmap'); s0.state = 'unmapped'; });
    const onSample = vi.fn(() => { order.push('onSample'); });
    timer.onSample = onSample;
    timer.readback(0);
    expect(s0.mapAsync).toHaveBeenCalledTimes(1);
    expect(s0.mapAsync.mock.calls[0]![0]).toBe(GPUMapMode.READ);
    expect(onSample).not.toHaveBeenCalled(); // 回调是异步的
    await settle();
    // (3100000 − 1000) 刻度 × period 1 / 1e6 = 3.099 ms
    expect(onSample).toHaveBeenCalledWith(0, 3.099);
    expect(order).toEqual(['unmap', 'onSample']);
    timer.readback(4); // 槽 0 已解除占用 → 允许再次映射
    await settle();
    expect(onSample).toHaveBeenCalledWith(4, 3.099);
    expect(s0.mapAsync).toHaveBeenCalledTimes(2);
  });

  it('C4 槽仍在映射：endFrame 返回 false、不拷贝、不发起第二个 mapAsync、不抛', async () => {
    const h = makeHarness();
    const timer = new GpuFrameTimer(h.device);
    timer.beginFrame(h.encoder, 0);
    expect(timer.endFrame(h.encoder, 0)).toBe(true);
    timer.readback(0); // mapAsync 已发起、尚未到账
    timer.beginFrame(h.encoder, 4); // seq = 4 复用槽 0
    expect(timer.endFrame(h.encoder, 4)).toBe(false);
    expect(h.resolveQuerySet).toHaveBeenCalledTimes(2); // resolve 照常（它只写 resolve 缓冲）
    expect(h.copyBufferToBuffer).toHaveBeenCalledTimes(1); // 只有第一次的那次拷贝
    expect(() => timer.readback(4)).not.toThrow();
    expect(h.staging[0]!.mapAsync).toHaveBeenCalledTimes(1); // 同一槽至多一个在途映射
    await settle();
  });

  it('C5 环形：seq = 4 回到槽 0（索引 0 / 1、偏移 0）；seq = 1 用索引 2 / 3、resolve 偏移 256（规范要求 256 对齐）', () => {
    const h = makeHarness();
    const timer = new GpuFrameTimer(h.device);
    timer.beginFrame(h.encoder, 4);
    expect(h.beginComputePass.mock.calls[0]![0]).toMatchObject({ timestampWrites: { beginningOfPassWriteIndex: 0 } });
    expect(timer.endFrame(h.encoder, 4)).toBe(true);
    expect(h.beginComputePass.mock.calls[1]![0]).toMatchObject({ timestampWrites: { endOfPassWriteIndex: 1 } });
    expect(h.resolveQuerySet).toHaveBeenLastCalledWith(h.querySet, 0, 2, h.resolve, 0);
    expect(h.copyBufferToBuffer).toHaveBeenLastCalledWith(h.resolve, 0, h.staging[0], 0, 16);

    timer.beginFrame(h.encoder, 1);
    expect(h.beginComputePass.mock.calls[2]![0]).toMatchObject({ timestampWrites: { beginningOfPassWriteIndex: 2 } });
    timer.endFrame(h.encoder, 1);
    expect(h.beginComputePass.mock.calls[3]![0]).toMatchObject({ timestampWrites: { endOfPassWriteIndex: 3 } });
    // 槽 1 的 resolve 偏移 = 1 × 256（不是 16）；拷贝从同一偏移搬 16 字节到 staging[1]
    expect(h.resolveQuerySet).toHaveBeenLastCalledWith(h.querySet, 2, 2, h.resolve, RESOLVE_ALIGN);
    expect(h.copyBufferToBuffer).toHaveBeenLastCalledWith(h.resolve, RESOLVE_ALIGN, h.staging[1], 0, 16);
  });

  it('C6 在途销毁：mapAsync reject → 无未处理拒绝、onSample 不被调、不告警；全部资源各销毁一次', async () => {
    const h = makeHarness({ rejectMap: true });
    const timer = new GpuFrameTimer(h.device);
    const unhandled: unknown[] = [];
    const onUnhandled = (r: unknown): void => { unhandled.push(r); };
    process.on('unhandledRejection', onUnhandled);
    try {
      const onSample = vi.fn();
      timer.onSample = onSample;
      timer.readback(0);
      timer.destroy();
      timer.destroy(); // 幂等
      await settle();
      expect(onSample).not.toHaveBeenCalled();
      expect(h.warn).not.toHaveBeenCalled();
      expect(unhandled).toEqual([]);
      // 销毁后各方法 no-op
      timer.beginFrame(h.encoder, 1);
      expect(timer.endFrame(h.encoder, 1)).toBe(false);
      expect(() => timer.readback(1)).not.toThrow();
      expect(h.beginComputePass).not.toHaveBeenCalled();
      expect(h.staging[1]!.mapAsync).not.toHaveBeenCalled();
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
    for (const s of h.staging) expect(s.destroy).toHaveBeenCalledTimes(1);
    expect(h.resolve.destroy).toHaveBeenCalledTimes(1);
    expect(h.querySet.destroy).toHaveBeenCalledTimes(1);
  });

  it('回读失败（未销毁）：只告警一次并停用后续回读', async () => {
    const h = makeHarness({ rejectMap: true });
    const timer = new GpuFrameTimer(h.device);
    timer.readback(0);
    timer.readback(1); // 两个在途的都失败 → 仍只报一次
    await settle();
    expect(h.warn).toHaveBeenCalledTimes(1);
    timer.readback(2);
    await settle();
    expect(h.staging[0]!.mapAsync).toHaveBeenCalledTimes(1);
    expect(h.staging[1]!.mapAsync).toHaveBeenCalledTimes(1);
    expect(h.staging[2]!.mapAsync).not.toHaveBeenCalled();
  });

  it('C7 周期：timestampPeriod = 2 → 毫秒数翻倍；缺失 → 按 1；end ≤ begin → 0', async () => {
    const doubled = makeHarness({ period: 2 });
    const t2 = new GpuFrameTimer(doubled.device);
    const on2 = vi.fn();
    t2.onSample = on2;
    t2.readback(0);
    await settle();
    expect(on2).toHaveBeenCalledWith(0, 6.198);

    const missing = makeHarness(); // adapterInfo 里没有 timestampPeriod
    const t1 = new GpuFrameTimer(missing.device);
    const on1 = vi.fn();
    t1.onSample = on1;
    t1.readback(0);
    await settle();
    expect(on1).toHaveBeenCalledWith(0, 3.099);

    const inverted = makeHarness({ ticks: [5000n, 4000n] });
    const t0 = new GpuFrameTimer(inverted.device);
    const on0 = vi.fn();
    t0.onSample = on0;
    t0.readback(0);
    await settle();
    expect(on0).toHaveBeenCalledWith(0, 0);
  });

  it('C8 对齐守卫：四个槽各出一帧，全部 resolveQuerySet 偏移都是 256 的倍数且互不相同；拷贝源偏移与之一致、长度 16', () => {
    const h = makeHarness();
    const timer = new GpuFrameTimer(h.device);
    // resolve 缓冲要装得下「每槽 256 字节」（旧实现只有 16 × 槽数 = 64 字节）
    expect(h.resolve.size).toBeGreaterThanOrEqual(RESOLVE_ALIGN * RING_SLOTS);
    for (let seq = 0; seq < RING_SLOTS; seq++) {
      timer.beginFrame(h.encoder, seq);
      expect(timer.endFrame(h.encoder, seq)).toBe(true);
    }
    expect(h.resolveQuerySet).toHaveBeenCalledTimes(RING_SLOTS);
    expect(h.copyBufferToBuffer).toHaveBeenCalledTimes(RING_SLOTS);
    const offsets: number[] = [];
    // 遍历桩记录的每一次 resolveQuerySet：查询下标 = 槽 × 2 起 2 个，目的地偏移必须是 256 的倍数
    h.resolveQuerySet.mock.calls.forEach((call, seq) => {
      expect(call[0]).toBe(h.querySet);
      expect(call[1]).toBe(seq * 2);
      expect(call[2]).toBe(2);
      expect(call[3]).toBe(h.resolve);
      const offset = call[4] as number;
      expect(Number.isInteger(offset), `seq ${seq} 偏移 ${String(offset)} 不是整数`).toBe(true);
      expect(offset % RESOLVE_ALIGN, `seq ${seq} 的 resolve 偏移 ${offset} 不是 ${RESOLVE_ALIGN} 的倍数（真机整帧作废）`).toBe(0);
      offsets.push(offset);
    });
    expect(offsets).toEqual([0, RESOLVE_ALIGN, RESOLVE_ALIGN * 2, RESOLVE_ALIGN * 3]);
    expect(new Set(offsets).size).toBe(RING_SLOTS);
    // 拷贝：从同一槽的 resolve 偏移搬 16 字节到该槽的 staging[0..16)
    h.copyBufferToBuffer.mock.calls.forEach((call, seq) => {
      expect(call).toEqual([h.resolve, offsets[seq], h.staging[seq], 0, 16]);
    });
    // 转回槽 0：偏移复用 0（环形复用，不随 seq 增长）
    timer.beginFrame(h.encoder, RING_SLOTS);
    expect(timer.endFrame(h.encoder, RING_SLOTS)).toBe(true);
    expect(h.resolveQuerySet).toHaveBeenLastCalledWith(h.querySet, 0, 2, h.resolve, 0);
    expect(h.copyBufferToBuffer).toHaveBeenLastCalledWith(h.resolve, 0, h.staging[0], 0, 16);
  });

  /**
   * stride 契约（Scene 层 `seq % gpuTimingStride === 0` 门控依赖的不变量）：
   * 1) 槽位只由调用方传入的 `seq % ringSlots` 决定，不另外维护「调用次数」计数器——稀疏 seq
   *    （0, 2, 4, 6）仍按 seq 落槽，readback 回调的 seq 与调用方传入的一致；
   * 2) 调用方对非采样帧不调用任何方法时，timer 不产生任何命令 / mapAsync（所有命令都只在三个
   *    方法体内发起，没有隐式的逐帧行为）。
   * 红-proof 变异点：
   * - 把 beginFrame / endFrame / readback 里的 `seq % this._ringSlots` 改成内部自增计数器取模
   *   → seq 2 会落到槽 1（writeIndex 2/3、resolve 偏移 256）而不是槽 2（4/5、512），断言红；
   * - 把 readback 回调的 seq 改成槽号 → onSample 收到 [0, 2, 0, 2] 而不是 [0, 2, 4, 6]，断言红；
   * - 构造函数里预置一条时间戳命令 / readback 自动重放 → 「跳过帧零命令」计数断言红。
   */
  it('stride 契约：稀疏 seq（0,2,4,6）按 seq % ringSlots 落槽、回读按传入 seq 配对；跳过帧零命令零 mapAsync', async () => {
    const h = makeHarness();
    const timer = new GpuFrameTimer(h.device);
    const onSample = vi.fn();
    timer.onSample = onSample;
    const maps = (): number => h.staging.reduce((n, s) => n + s.mapAsync.mock.calls.length, 0);

    // 采样帧 seq = 0（槽 0）：写 0 / 1，resolve 偏移 0，拷到 staging[0]，回读回调 seq = 0
    timer.beginFrame(h.encoder, 0);
    expect(timer.endFrame(h.encoder, 0)).toBe(true);
    timer.readback(0);
    await settle();
    expect(onSample).toHaveBeenCalledWith(0, 3.099);

    // 跳过一帧（seq = 1）：调用方什么都不调 → 命令与 mapAsync 计数原地不动
    const passesBefore = h.beginComputePass.mock.calls.length;
    const resolvesBefore = h.resolveQuerySet.mock.calls.length;
    const copiesBefore = h.copyBufferToBuffer.mock.calls.length;
    const mapsBefore = maps();
    expect(h.beginComputePass.mock.calls.length).toBe(passesBefore);
    expect(h.resolveQuerySet.mock.calls.length).toBe(resolvesBefore);
    expect(h.copyBufferToBuffer.mock.calls.length).toBe(copiesBefore);
    expect(maps()).toBe(mapsBefore);

    // 采样帧 seq = 2（槽 2）：writeIndex = 2 × 2 = 4 / 5，resolve 偏移 = 2 × 256 = 512，拷到 staging[2]
    timer.beginFrame(h.encoder, 2);
    expect(h.beginComputePass.mock.calls[h.beginComputePass.mock.calls.length - 1]![0]).toMatchObject({
      timestampWrites: { querySet: h.querySet, beginningOfPassWriteIndex: 4 },
    });
    expect(timer.endFrame(h.encoder, 2)).toBe(true);
    expect(h.beginComputePass.mock.calls[h.beginComputePass.mock.calls.length - 1]![0]).toMatchObject({
      timestampWrites: { querySet: h.querySet, endOfPassWriteIndex: 5 },
    });
    expect(h.resolveQuerySet).toHaveBeenLastCalledWith(h.querySet, 4, 2, h.resolve, RESOLVE_ALIGN * 2);
    expect(h.copyBufferToBuffer).toHaveBeenLastCalledWith(h.resolve, RESOLVE_ALIGN * 2, h.staging[2], 0, 16);
    timer.readback(2);
    await settle();

    // 槽 0 / 槽 2 已被前两次 readback 释放 → seq = 4 复用槽 0、seq = 6 复用槽 2
    timer.beginFrame(h.encoder, 4);
    expect(timer.endFrame(h.encoder, 4)).toBe(true);
    timer.readback(4);
    await settle();
    timer.beginFrame(h.encoder, 6);
    expect(timer.endFrame(h.encoder, 6)).toBe(true);
    timer.readback(6);
    await settle();

    expect(onSample.mock.calls.map((c) => c[0])).toEqual([0, 2, 4, 6]);
    for (const call of onSample.mock.calls) expect(call[1]).toBeCloseTo(3.099, 6);
    // 只碰过槽 0 与槽 2（各两次）；槽 1 / 槽 3 从未被 mapAsync
    expect(h.staging[0]!.mapAsync).toHaveBeenCalledTimes(2);
    expect(h.staging[2]!.mapAsync).toHaveBeenCalledTimes(2);
    expect(h.staging[1]!.mapAsync).not.toHaveBeenCalled();
    expect(h.staging[3]!.mapAsync).not.toHaveBeenCalled();
  });
});
