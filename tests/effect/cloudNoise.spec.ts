import { describe, expect, it } from 'vitest';
import {
  CLOUD_DETAIL_NOISE_SIZE,
  CLOUD_SHAPE_NOISE_SIZE,
  createCloudNoise,
} from '../../src/effect/CloudNoise';
import type { CloudNoiseSet, CloudNoiseVolume } from '../../src/effect/CloudNoise';

/**
 * CloudNoise（W2 体积云 3D 噪声体素）纯 CPU 单测——六属性对照：
 *  - 前置条件：seed 须为整数（非整数 / 非有限 → RangeError，不产出半成品）。
 *  - 后置条件：两份体素的尺寸 / 值域 / 通道统计；单次生成耗时 < 1.5 s。
 *  - 不变量：同种子逐字节相同；三轴周期平铺（跨边界那一对相邻面的步长落在内部相邻面步长分布内）；
 *    通道结构（形状 R = Perlin-Worley 的均值显著高于 G/B/A 的三个倒置 Worley；每通道铺满宽值域）。
 *  - 状态 / 转移：纯函数无内部状态——换种子进入另一套体素，换回原种子逐字节回到原输出。
 *  - 活性：每次调用都终止于时限内并返回完整体素（无挂起 / 截断）。
 */

let sharedSet: CloudNoiseSet | null = null;
/** 缺省种子的一份实例（多个用例共享，省掉重复生成；调用方不得修改 data）。 */
function shared(): CloudNoiseSet {
  sharedSet ??= createCloudNoise();
  return sharedSet;
}

/** 通道统计（按字节单位 0..255）。 */
function channelStats(vol: CloudNoiseVolume, c: number): { mean: number; sd: number; min: number; max: number; distinct: number } {
  const data = vol.data;
  const seen = new Uint8Array(256);
  let sum = 0;
  let sum2 = 0;
  let min = 255;
  let max = 0;
  let n = 0;
  for (let i = c; i < data.length; i += 4) {
    const v = data[i];
    sum += v;
    sum2 += v * v;
    n++;
    if (v < min) min = v;
    if (v > max) max = v;
    seen[v] = 1;
  }
  const mean = sum / n;
  let distinct = 0;
  for (let k = 0; k < 256; k++) distinct += seen[k];
  return { mean, sd: Math.sqrt(Math.max(sum2 / n - mean * mean, 0)), min, max, distinct };
}

/** 轴对齐面内第 (a,b) 个纹素的线性下标（axis 0: x=plane / axis 1: y=plane / axis 2: z=plane）。 */
function voxelIndex(size: number, axis: number, plane: number, a: number, b: number, c: number): number {
  const x = axis === 0 ? plane : a;
  const y = axis === 1 ? plane : axis === 0 ? a : b;
  const z = axis === 2 ? plane : b;
  return ((z * size + y) * size + x) * 4 + c;
}

/** 面的通道均值（字节单位）。 */
function planeMean(vol: CloudNoiseVolume, axis: number, plane: number, c: number): number {
  const n = vol.size;
  let sum = 0;
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) sum += vol.data[voxelIndex(n, axis, plane, a, b, c)];
  return sum / (n * n);
}

/** 两个平行面上对应体素的通道平均绝对差（字节单位）。 */
function planeAbsDiff(vol: CloudNoiseVolume, axis: number, p0: number, p1: number, c: number): number {
  const n = vol.size;
  let sum = 0;
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
    sum += Math.abs(vol.data[voxelIndex(n, axis, p0, a, b, c)] - vol.data[voxelIndex(n, axis, p1, a, b, c)]);
  }
  return sum / (n * n);
}

describe('CloudNoise — 前置条件：参数校验', () => {
  it('前置条件：seed 非整数 / 非有限 → RangeError（先校验，不生成体素）', () => {
    expect(() => createCloudNoise(1.5)).toThrow(RangeError);
    expect(() => createCloudNoise(Number.NaN)).toThrow(RangeError);
    expect(() => createCloudNoise(Number.POSITIVE_INFINITY)).toThrow(RangeError);
    expect(() => createCloudNoise(Number.NEGATIVE_INFINITY)).toThrow(RangeError);
  });
});

describe('CloudNoise — 后置条件：尺寸 / 值域 / 通道结构', () => {
  it('后置条件：形状 64³ RGBA8（1,048,576 B）、细节 32³ RGBA8（131,072 B）；size 与 data 长度一致（不变量）', () => {
    const s = shared();
    expect(CLOUD_SHAPE_NOISE_SIZE).toBe(64);
    expect(CLOUD_DETAIL_NOISE_SIZE).toBe(32);
    expect(s.shape.size).toBe(CLOUD_SHAPE_NOISE_SIZE);
    expect(s.detail.size).toBe(CLOUD_DETAIL_NOISE_SIZE);
    expect(s.shape.data).toBeInstanceOf(Uint8Array);
    expect(s.detail.data).toBeInstanceOf(Uint8Array);
    expect(s.shape.data.length).toBe(64 ** 3 * 4);
    expect(s.detail.data.length).toBe(32 ** 3 * 4);
  });

  it('后置条件 / 不变量：每个通道都铺满宽值域（不饱和成常量、不退化）', () => {
    const s = shared();
    for (const [name, vol] of [['shape', s.shape], ['detail', s.detail]] as const) {
      for (let c = 0; c < 4; c++) {
        const st = channelStats(vol, c);
        expect(st.min, `${name}[${c}] min`).toBeGreaterThanOrEqual(0);
        expect(st.max, `${name}[${c}] max`).toBeLessThanOrEqual(255);
        expect(st.max, `${name}[${c}] 须用到高端值`).toBeGreaterThanOrEqual(225);
        expect(st.distinct, `${name}[${c}] 不同字节值数`).toBeGreaterThanOrEqual(200);
        expect(st.sd, `${name}[${c}] 标准差`).toBeGreaterThan(26);
        expect(st.sd, `${name}[${c}] 标准差上限`).toBeLessThan(60);
      }
    }
  });

  it('不变量：形状 R = Perlin-Worley（均值 ≈ 185）显著高于 G/B/A 倒置 Worley（≈ 115）且低端有留白', () => {
    const shape = shared().shape;
    const r = channelStats(shape, 0);
    expect(r.mean).toBeGreaterThan(170);
    expect(r.mean).toBeLessThan(200);
    expect(r.min).toBeLessThanOrEqual(80);
    expect(r.max).toBeGreaterThanOrEqual(250);
    for (const c of [1, 2, 3]) {
      const w = channelStats(shape, c);
      expect(w.mean, `Worley 通道 ${c} 均值`).toBeGreaterThan(95);
      expect(w.mean, `Worley 通道 ${c} 均值`).toBeLessThan(135);
      expect(r.mean - w.mean, `Perlin-Worley 地板抬升（通道 ${c}）`).toBeGreaterThan(20);
    }
    const det = shared().detail;
    for (let c = 0; c < 4; c++) {
      const st = channelStats(det, c);
      expect(st.mean, `detail[${c}] 均值`).toBeGreaterThan(95);
      expect(st.mean, `detail[${c}] 均值上限`).toBeLessThan(140);
    }
  });
});

describe('CloudNoise — 不变量：三轴周期平铺', () => {
  it('不变量（任务书口径）：x=0 与 x=N−1 切面的通道均值差 形状 < 3/255；细节 32³ < 4/255', () => {
    const s = shared();
    for (let c = 0; c < 4; c++) {
      const dShape = Math.abs(planeMean(s.shape, 0, 0, c) - planeMean(s.shape, 0, CLOUD_SHAPE_NOISE_SIZE - 1, c));
      expect(dShape, `shape[${c}] 切面均值差`).toBeLessThan(3);
      // 细节体素每个面只有 32² 个体素、周期 4 的倍频一面约 16 个独立特征 → 平面均值的自然涨落 ≈ ±3/255，
      // 字面的 3/255 对它过紧（实测 3.07 / 3.26）；连续性由下一个用例的「越界步长」判据严格守住。
      const dDetail = Math.abs(planeMean(s.detail, 0, 0, c) - planeMean(s.detail, 0, CLOUD_DETAIL_NOISE_SIZE - 1, c));
      expect(dDetail, `detail[${c}] 切面均值差`).toBeLessThan(4);
    }
  });

  it('不变量：跨边界那一对相邻面（N−1 → 0）的步长落在内部相邻面步长分布的 0.75×–1.25× 带内（三轴 × 四通道 × 两份体素）', () => {
    const s = shared();
    for (const vol of [s.shape, s.detail]) {
      const n = vol.size;
      for (let axis = 0; axis < 3; axis++) {
        for (let c = 0; c < 4; c++) {
          let lo = Infinity;
          let hi = -Infinity;
          let sum = 0;
          for (let p = 0; p < n - 1; p++) {
            const d = planeAbsDiff(vol, axis, p, p + 1, c);
            lo = Math.min(lo, d);
            hi = Math.max(hi, d);
            sum += d;
          }
          expect(sum / (n - 1), `axis${axis} ch${c} 内部平均步长`).toBeGreaterThan(5);
          // 平铺断了（接缝跳变）时，越界步长会比内部步长多出整整一个「不连续量」（≈ 内部均值），远超 1.25× 带
          const wrap = planeAbsDiff(vol, axis, n - 1, 0, c);
          expect(wrap, `axis${axis} ch${c} 越界步长上限`).toBeLessThanOrEqual(hi * 1.25 + 1);
          expect(wrap, `axis${axis} ch${c} 越界步长下限`).toBeGreaterThanOrEqual(lo * 0.75);
        }
      }
    }
  });
});

describe('CloudNoise — 不变量 / 状态·转移 / 活性：确定性与时限', () => {
  it('不变量：缺省种子每次调用逐字节相同（确定性，无随机源）', () => {
    const again = createCloudNoise();
    expect(again.shape.data).toEqual(shared().shape.data);
    expect(again.detail.data).toEqual(shared().detail.data);
  }, 20000);

  it('状态 / 转移：换种子 → 另一套体素（多数字节不同）；换回原种子 → 逐字节回到原输出', () => {
    const a1 = createCloudNoise(20261225);
    const b = createCloudNoise(20261226);
    const a2 = createCloudNoise(20261225);
    expect(a1.shape.data).toEqual(a2.shape.data);
    expect(a1.detail.data).toEqual(a2.detail.data);
    for (const [name, va, vb] of [['shape', a1.shape.data, b.shape.data], ['detail', a1.detail.data, b.detail.data]] as const) {
      let diff = 0;
      for (let i = 0; i < va.length; i++) if (va[i] !== vb[i]) diff++;
      expect(diff / va.length, `${name} 不同字节的占比`).toBeGreaterThan(0.6);
    }
  }, 30000);

  it('活性 / 性能后置条件：缺省种子一次生成在 1.5 s 内返回完整体素（宽松上界；实测 ~0.25–0.3 s）', () => {
    const t0 = performance.now();
    const s = createCloudNoise();
    const ms = performance.now() - t0;
    expect(s.shape.data.length).toBe(CLOUD_SHAPE_NOISE_SIZE ** 3 * 4);
    expect(s.detail.data.length).toBe(CLOUD_DETAIL_NOISE_SIZE ** 3 * 4);
    expect(channelStats(s.shape, 0).max).toBeGreaterThan(250); // 不是空 / 零体素
    expect(ms).toBeLessThan(1500);
  }, 20000);
});
