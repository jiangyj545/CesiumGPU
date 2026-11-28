import { describe, it, expect, vi, afterEach } from 'vitest';
import {
  HttpTerrainProviderBase,
  TERRAIN_PUBLIC_REQUEST_LIMITS,
} from '../../src/terrain/TerrainProvider';
import { LocalQuantizedMeshProvider } from '../../src/terrain/LocalQuantizedMeshProvider';
import { LercTerrainProvider } from '../../src/terrain/LercTerrainProvider';
import { TerrariumProvider } from '../../src/terrain/TerrariumProvider';
import type { TerrainMeshData } from '../../src/terrain/TerrainProvider';

/**
 * 方案 C（2026-11-28）闸门测试：地形请求吞吐按数据源配置。
 *
 * 第十二案为内网 7777（LocalQuantizedMeshProvider）镜像服务端限流形状
 * （并发 4 / 突发 120 / 补充 3/秒）不能退；公网源（Lerc / Terrarium）
 * 放宽为并发 12 / 突发 48 / 补充 12/秒（CesiumJS 公网地形默认 18 并发，
 * 我们按 12 保守放宽）。默认值按子类 defaultRequestLimits() 表达，基类
 * 不按 URL 猜；显式选项永远优先（options.x ?? limits.x）。
 *
 * 观察口：HttpTerrainProviderBase 的 `requestLimits` getter（诊断与测试
 * 探测口）；并发宽度另用 decodeTile 挂起计数法实测（最后一个用例）。
 */

/** 占位最小网格。 */
function stubMesh(): TerrainMeshData {
  return {
    positions: new Float32Array([1, 0, 0, 0, 0.6, 0, 0, 0, 0.6]),
    indices: new Uint16Array([0, 1, 2]),
    minHeight: 0,
    maxHeight: 0,
    center: [0, 0, 0],
  };
}

/** decodeTile 可控的基类桩：用于默认值与并发宽度实测。 */
class ControlStub extends HttpTerrainProviderBase {
  /** decodeTile 挂起闸：非 null 时 decodeTile await 它（并发宽度实测用）。 */
  gate: Promise<void> | null = null;
  decodeCalls = 0;

  constructor(opts?: { concurrency?: number; burst?: number; refill?: number }) {
    super({
      url: 'http://mock/{z}/{x}/{y}',
      tilingScheme: 'geographic',
      maximumLevel: 12,
      maxConcurrentRequests: opts?.concurrency,
      requestBurstCapacity: opts?.burst,
      requestRefillPerSec: opts?.refill,
    });
  }

  protected override async decodeTile(): Promise<TerrainMeshData | null> {
    this.decodeCalls++;
    if (this.gate) await this.gate;
    return stubMesh();
  }
}

/** fetch mock：一律 200 + 小 ArrayBuffer（decodeTile 消费 buffer 或挂起）。 */
function stubFetch200(): ReturnType<typeof vi.fn> {
  return vi.fn(async () => new Response(new ArrayBuffer(8), { status: 200 }));
}

describe('地形请求吞吐按数据源（方案 C）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('a. 公网源常量钉值：并发 12 / 突发 48 / 补充 12/秒', () => {
    expect(TERRAIN_PUBLIC_REQUEST_LIMITS.maxConcurrentRequests).toBe(12);
    expect(TERRAIN_PUBLIC_REQUEST_LIMITS.requestBurstCapacity).toBe(48);
    expect(TERRAIN_PUBLIC_REQUEST_LIMITS.requestRefillPerSec).toBe(12);
  });

  it('b. Lerc 与 Terrarium 无参构造 → 公网源默认档', () => {
    vi.stubGlobal('fetch', stubFetch200());
    const lerc = new LercTerrainProvider();
    const terr = new TerrariumProvider();
    expect(lerc.requestLimits.maxConcurrentRequests).toBe(TERRAIN_PUBLIC_REQUEST_LIMITS.maxConcurrentRequests);
    expect(lerc.requestLimits.requestBurstCapacity).toBe(TERRAIN_PUBLIC_REQUEST_LIMITS.requestBurstCapacity);
    expect(lerc.requestLimits.requestRefillPerSec).toBe(TERRAIN_PUBLIC_REQUEST_LIMITS.requestRefillPerSec);
    expect(terr.requestLimits.maxConcurrentRequests).toBe(TERRAIN_PUBLIC_REQUEST_LIMITS.maxConcurrentRequests);
    expect(terr.requestLimits.requestBurstCapacity).toBe(TERRAIN_PUBLIC_REQUEST_LIMITS.requestBurstCapacity);
    expect(terr.requestLimits.requestRefillPerSec).toBe(TERRAIN_PUBLIC_REQUEST_LIMITS.requestRefillPerSec);
  });

  it('c. LocalQuantizedMeshProvider 默认仍是 120/3/4（钉住第十二案）', () => {
    vi.stubGlobal('fetch', stubFetch200());
    const local = new LocalQuantizedMeshProvider();
    expect(local.requestLimits.maxConcurrentRequests).toBe(4);
    expect(local.requestLimits.requestBurstCapacity).toBe(120);
    expect(local.requestLimits.requestRefillPerSec).toBe(3);
  });

  it('d. 显式选项覆盖：Lerc 注入 {6,7,8} → 生效', () => {
    vi.stubGlobal('fetch', stubFetch200());
    const p = new LercTerrainProvider({
      maxConcurrentRequests: 6,
      requestBurstCapacity: 7,
      requestRefillPerSec: 8,
    });
    expect(p.requestLimits.maxConcurrentRequests).toBe(6);
    expect(p.requestLimits.requestBurstCapacity).toBe(7);
    expect(p.requestLimits.requestRefillPerSec).toBe(8);
  });

  it('e. 显式选项覆盖：Local 注入 {6,7,8} → 生效（第十二案默认值仍可被显式覆盖）', () => {
    vi.stubGlobal('fetch', stubFetch200());
    const local = new LocalQuantizedMeshProvider({
      maxConcurrentRequests: 6,
      requestBurstCapacity: 7,
      requestRefillPerSec: 8,
    });
    expect(local.requestLimits.maxConcurrentRequests).toBe(6);
    expect(local.requestLimits.requestBurstCapacity).toBe(7);
    expect(local.requestLimits.requestRefillPerSec).toBe(8);
  });

  it('f. 基类桩默认 {4,120,3}、注入覆盖生效', () => {
    const stub = new ControlStub();
    expect(stub.requestLimits).toEqual({
      maxConcurrentRequests: 4,
      requestBurstCapacity: 120,
      requestRefillPerSec: 3,
    });
    const tuned = new ControlStub({ concurrency: 6, burst: 7, refill: 8 });
    expect(tuned.requestLimits).toEqual({
      maxConcurrentRequests: 6,
      requestBurstCapacity: 7,
      requestRefillPerSec: 8,
    });
  });

  it('g. 并发宽度实测：decodeTile 恒挂起 + maxConcurrentRequests=2 → 同时挂起 2', async () => {
    vi.stubGlobal('fetch', stubFetch200());
    const stub = new ControlStub({ concurrency: 2 });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    stub.gate = gate;
    // 6 个并发请求（超并发宽 3 倍）：slot 闸只放 2 个进 decodeTile。
    const jobs = Array.from({ length: 6 }, (_, i) => stub.requestTileGeometry(0, i, 5));
    await new Promise((r) => setTimeout(r, 50));
    expect(stub.decodeCalls).toBe(2);
    release();
    // 释放后剩余 4 个依次补位，最终全部完成（6 次 decode）。
    await Promise.all(jobs);
    expect(stub.decodeCalls).toBe(6);
  });
});
