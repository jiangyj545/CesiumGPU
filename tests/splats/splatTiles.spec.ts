// SplatTiles（T1）：Morton 编码 + 空间分块（守恒 / 确定性 / 纯度 / 重定心 / SH 切片）。
//
// 红-proof（先看它红，再还原）：
//  ① 在 partitionSplatsIntoChunks 末趟循环里故意 `break` 少处理最后一块（或跳过某高斯）→
//     「守恒」用例（Σcount=N、索引是 0..N-1 的排列）必红；
//  ② 把 `dstSh[dstBase + w] = sh[srcBase + w]` 改成 `= 0` → 「SH 逐字相等」必红；
//  ③ 把 `dstStatics[doff] = rx` 改成绝对坐标 `ax` → 「重定心精度 / bounds / center」必红；
//  ④ 把 `if (openCount >= tileTarget) closeOpen()` 删掉 → 「每块 ≥ tileTarget」必红。
import { describe, expect, it } from 'vitest';
import { SPLAT_SH_WORDS, buildSplatData, type SplatData, type SplatRawInput } from '../../src/splats/SplatData';
import {
  SPLAT_MAX_GRID_AXIS,
  SPLAT_MORTON_BITS,
  SPLAT_TILE_TARGET,
  mortonEncode,
  partitionSplatsIntoChunks,
  type SplatChunk,
} from '../../src/splats/SplatTiles';
import { synthRaw } from './splatFixtures';

/** 手工拼一个 SplatData（源数据坐标系；位置给绝对坐标，内部减 center 落 f32）。 */
function manualData(positions: ReadonlyArray<readonly [number, number, number]>, center: readonly [number, number, number] = [0, 0, 0]): SplatData {
  const count = positions.length;
  const statics = new Float32Array(count * 16);
  for (let i = 0; i < count; i++) {
    statics[i * 16] = positions[i][0] - center[0];
    statics[i * 16 + 1] = positions[i][1] - center[1];
    statics[i * 16 + 2] = positions[i][2] - center[2];
    statics[i * 16 + 3] = 0.5; // opacity
    statics[i * 16 + 14] = 1; // rot.w 归一
  }
  return {
    count,
    maxShDegree: 0,
    statics,
    sh: new Uint32Array(0),
    center: [center[0], center[1], center[2]],
    boundsRadius: 0,
    coordinateSystem: null,
    source: { format: 'ply' },
  };
}

function rawInput(n: number, degree: 0 | 1 | 2 = 0): SplatRawInput & { count: number } {
  return { count: n, ...synthRaw(n, degree) };
}

describe('mortonEncode', () => {
  it('精确值：单位轴位、组合位、全满 30 bit', () => {
    expect(mortonEncode(0, 0, 0)).toBe(0);
    expect(mortonEncode(1, 0, 0)).toBe(1);
    expect(mortonEncode(0, 1, 0)).toBe(2);
    expect(mortonEncode(0, 0, 1)).toBe(4);
    expect(mortonEncode(1, 1, 1)).toBe(7);
    expect(mortonEncode(2, 1, 0)).toBe(10);
    expect(mortonEncode(1023, 1023, 1023)).toBe((1 << 30) - 1);
    expect(mortonEncode(1, 1, 1, 1)).toBe(7);
    expect(mortonEncode(3, 3, 3, 2)).toBe(63);
  });

  it('单轴单调、注入性（8³ 共 512 个码互不相同）', () => {
    let prev = -1;
    for (let x = 0; x < 16; x++) {
      const code = mortonEncode(x, 0, 0);
      expect(code).toBeGreaterThan(prev);
      prev = code;
    }
    const seen = new Set<number>();
    for (let z = 0; z < 8; z++) {
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) seen.add(mortonEncode(x, y, z));
      }
    }
    expect(seen.size).toBe(512);
  });

  it('越界 / 非整数 / 非法 bits 抛错', () => {
    expect(() => mortonEncode(-1, 0, 0)).toThrow(/SplatTiles/);
    expect(() => mortonEncode(1024, 0, 0)).toThrow(/SplatTiles/);
    expect(() => mortonEncode(0, 1.5, 0)).toThrow(/SplatTiles/);
    expect(() => mortonEncode(0, 0, 4, 2)).toThrow(/SplatTiles/);
    expect(() => mortonEncode(0, 0, 0, 0)).toThrow(/SplatTiles/);
    expect(() => mortonEncode(0, 0, 0, SPLAT_MORTON_BITS + 1)).toThrow(/SplatTiles/);
  });
});

describe('partitionSplatsIntoChunks：守恒 / 确定性 / 纯度', () => {
  it('守恒：Σcount=N、splatIndices 合起来是 0..N-1 的排列、块内升序、块数 ≤ ⌈N/tileTarget⌉', () => {
    const n = 5000;
    const tileTarget = 1024;
    const chunks = partitionSplatsIntoChunks(rawInput(n, 0), { tileTarget });
    expect(chunks.length).toBeGreaterThan(1);
    expect(chunks.length).toBeLessThanOrEqual(Math.ceil(n / tileTarget));
    let sum = 0;
    const seen = new Uint8Array(n);
    for (const c of chunks) {
      expect(c.count).toBe(c.data.count);
      expect(c.count).toBeGreaterThanOrEqual(tileTarget); // N ≥ tileTarget 时每块 ≥ tileTarget（尾部并入）
      expect(c.splatIndices.length).toBe(c.count);
      sum += c.count;
      let prev = -1;
      for (const s of c.splatIndices) {
        expect(s).toBeGreaterThan(prev); // 块内按原索引升序
        prev = s;
        expect(seen[s]).toBe(0); // 不重复
        seen[s] = 1;
      }
    }
    expect(sum).toBe(n);
    expect(seen.reduce((a, b) => a + b, 0)).toBe(n); // 不遗漏
  });

  it('确定性：同输入两次调用逐字段相等（id / mortonCode / cell / 成员 / center / radius / data 字节）', () => {
    const input = rawInput(1500, 2);
    const a = partitionSplatsIntoChunks(input, { tileTarget: 400 });
    const b = partitionSplatsIntoChunks(rawInput(1500, 2), { tileTarget: 400 });
    expect(a.length).toBe(b.length);
    for (let k = 0; k < a.length; k++) {
      expect(a[k].id).toBe(b[k].id);
      expect(a[k].chunkIndex).toBe(b[k].chunkIndex);
      expect(a[k].mortonCode).toBe(b[k].mortonCode);
      expect(a[k].cell).toEqual(b[k].cell);
      expect(a[k].count).toBe(b[k].count);
      expect(a[k].center).toEqual(b[k].center);
      expect(a[k].radius).toBe(b[k].radius);
      expect(a[k].level).toBe(0);
      expect(Array.from(a[k].splatIndices)).toEqual(Array.from(b[k].splatIndices));
      expect(Array.from(a[k].data.statics)).toEqual(Array.from(b[k].data.statics));
      expect(Array.from(a[k].data.sh)).toEqual(Array.from(b[k].data.sh));
    }
  });

  it('纯度：不修改输入 SplatData 与原始数组；块 source 是独立浅拷贝', () => {
    const input = rawInput(600, 1);
    const rawPos = Array.from(input.positions);
    const rawScale = Array.from(input.scales);
    const rawSh = Array.from(input.shRest ?? []);
    const chunks = partitionSplatsIntoChunks(input, { tileTarget: 200 });
    expect(Array.from(input.positions)).toEqual(rawPos);
    expect(Array.from(input.scales)).toEqual(rawScale);
    expect(Array.from(input.shRest ?? [])).toEqual(rawSh);

    const data = buildSplatData(600, synthRaw(600, 1), { coordinateSystem: 'RUB', source: { format: 'spz' } });
    const staticsCopy = Array.from(data.statics);
    const shCopy = Array.from(data.sh);
    const chunks2 = partitionSplatsIntoChunks(data, { tileTarget: 200 });
    expect(Array.from(data.statics)).toEqual(staticsCopy);
    expect(Array.from(data.sh)).toEqual(shCopy);
    expect(chunks2[0].data.source).toEqual({ format: 'spz' });
    expect(chunks2[0].data.source).not.toBe(data.source);
    expect(chunks2[0].data.coordinateSystem).toBe('RUB');
    expect(chunks.length).toBeGreaterThan(0);
  });

  it('原始字段输入与 SplatData 输入结构等价', () => {
    const raw: SplatRawInput & { count: number } = { count: 700, ...synthRaw(700, 1) };
    const data = buildSplatData(700, raw, { coordinateSystem: null, source: { format: 'ply' } });
    const a = partitionSplatsIntoChunks(raw, { tileTarget: 256 });
    const b = partitionSplatsIntoChunks(data, { tileTarget: 256 });
    expect(a.length).toBe(b.length);
    for (let k = 0; k < a.length; k++) {
      expect(a[k].id).toBe(b[k].id);
      expect(a[k].count).toBe(b[k].count);
      expect(a[k].center).toEqual(b[k].center);
      expect(a[k].radius).toBe(b[k].radius);
      expect(Array.from(a[k].splatIndices)).toEqual(Array.from(b[k].splatIndices));
    }
  });
});

describe('partitionSplatsIntoChunks：重定心 / SH 切片 / 非位置字段', () => {
  it('块 center/radius/bounds 包住全部成员；重定心后 center + 相对位置还原绝对位置（f32 舍入内）', () => {
    const n = 3000;
    const data = buildSplatData(n, synthRaw(n, 0), { coordinateSystem: null, source: { format: 'ply' } });
    const chunks = partitionSplatsIntoChunks(data, { tileTarget: 512 });
    const relToAbs = (chunk: SplatChunk, j: number): [number, number, number] => {
      const base = j * 16;
      return [
        chunk.center[0] + chunk.data.statics[base],
        chunk.center[1] + chunk.data.statics[base + 1],
        chunk.center[2] + chunk.data.statics[base + 2],
      ];
    };
    for (const chunk of chunks) {
      let maxR2 = 0;
      for (let j = 0; j < chunk.count; j++) {
        const s = chunk.splatIndices[j];
        const abs: [number, number, number] = [
          data.center[0] + data.statics[s * 16],
          data.center[1] + data.statics[s * 16 + 1],
          data.center[2] + data.statics[s * 16 + 2],
        ];
        const got = relToAbs(chunk, j);
        for (let a = 0; a < 3; a++) {
          expect(Math.abs(got[a] - abs[a])).toBeLessThanOrEqual(1e-5 * (1 + Math.abs(abs[a])));
          expect(abs[a]).toBeGreaterThanOrEqual(chunk.bounds.min[a] - 1e-12);
          expect(abs[a]).toBeLessThanOrEqual(chunk.bounds.max[a] + 1e-12);
        }
        const dx = got[0] - chunk.center[0];
        const dy = got[1] - chunk.center[1];
        const dz = got[2] - chunk.center[2];
        maxR2 = Math.max(maxR2, dx * dx + dy * dy + dz * dz);
      }
      expect(chunk.radius).toBeCloseTo(Math.sqrt(maxR2), 4);
      expect(chunk.data.boundsRadius).toBe(chunk.radius);
      expect(chunk.center).toEqual(chunk.data.center);
      for (let a = 0; a < 3; a++) {
        expect(chunk.bounds.min[a]).toBeLessThanOrEqual(chunk.bounds.max[a]);
        expect(chunk.radius).toBeLessThanOrEqual(chunk.data.boundsRadius + 1e-12);
      }
      // 相对坐标必须是相对块中心（f32 小量级），不是绝对坐标
      for (let j = 0; j < Math.min(chunk.count, 8); j++) {
        const rel = Math.abs(chunk.data.statics[j * 16]);
        expect(rel).toBeLessThanOrEqual(chunk.radius + 1e-3);
      }
    }
  });

  it('非位置 13 个 f32 原样拷贝、SH 字流按 SPLAT_SH_WORDS[阶] 逐字切片（阶 2 = 每高斯 12 字）', () => {
    const degree = 2 as const;
    const n = 900;
    const data = buildSplatData(n, synthRaw(n, degree), { coordinateSystem: null, source: { format: 'ply' } });
    const stride = SPLAT_SH_WORDS[degree];
    expect(stride).toBe(12);
    const chunks = partitionSplatsIntoChunks(data, { tileTarget: 300 });
    for (const chunk of chunks) {
      expect(chunk.data.maxShDegree).toBe(degree);
      expect(chunk.data.sh.length).toBe(chunk.count * stride);
      expect(chunk.data.statics.length).toBe(chunk.count * 16);
      for (let j = 0; j < chunk.count; j++) {
        const s = chunk.splatIndices[j];
        for (let f = 3; f < 16; f++) {
          expect(chunk.data.statics[j * 16 + f]).toBe(data.statics[s * 16 + f]);
        }
        for (let w = 0; w < stride; w++) {
          expect(chunk.data.sh[j * stride + w]).toBe(data.sh[s * stride + w]);
        }
      }
    }
  });

  it('统计量：avgScale / avgOpacity 为块内均值（夹具 0.02 / 0.9）', () => {
    const chunks = partitionSplatsIntoChunks(rawInput(1000, 0), { tileTarget: 300 });
    for (const chunk of chunks) {
      expect(chunk.avgScale).toBeCloseTo(0.02, 6);
      expect(chunk.avgOpacity).toBeCloseTo(0.9, 6);
    }
  });
});

describe('partitionSplatsIntoChunks：顺序 / 退化 / 选项 / 错误', () => {
  it('tileTarget=1 + gridSize=[2,2,1]：四格按 Morton 升序各自成块，id 补零、cell/mortonCode 正确', () => {
    const data = manualData([
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
      [1, 1, 0],
    ]);
    const chunks = partitionSplatsIntoChunks(data, { tileTarget: 1, gridSize: [2, 2, 1], idPrefix: 'c' });
    expect(chunks.map((c) => c.id)).toEqual(['c-0000', 'c-0001', 'c-0002', 'c-0003']);
    expect(chunks.map((c) => c.mortonCode)).toEqual([0, 1, 2, 3]);
    expect(chunks.map((c) => c.cell)).toEqual([
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
      [1, 1, 0],
    ]);
    expect(chunks.map((c) => Array.from(c.splatIndices))).toEqual([[0], [1], [2], [3]]);
    expect(chunks.map((c) => c.chunkIndex)).toEqual([0, 1, 2, 3]);
    for (let k = 1; k < chunks.length; k++) {
      expect(chunks[k].mortonCode).toBeGreaterThan(chunks[k - 1].mortonCode);
    }
  });

  it('N=0 → []；单高斯 / 全部同点 → 单块、半径 0、bounds 为点', () => {
    const empty: SplatData = {
      count: 0,
      maxShDegree: 0,
      statics: new Float32Array(0),
      sh: new Uint32Array(0),
      center: [0, 0, 0],
      boundsRadius: 0,
      coordinateSystem: null,
      source: { format: 'ply' },
    };
    expect(partitionSplatsIntoChunks(empty)).toEqual([]);

    const single = partitionSplatsIntoChunks(manualData([[5, -3, 2]]), { tileTarget: 1 });
    expect(single.length).toBe(1);
    expect(single[0].count).toBe(1);
    expect(single[0].radius).toBe(0);
    expect(single[0].center).toEqual([5, -3, 2]);
    expect(single[0].bounds.min).toEqual([5, -3, 2]);
    expect(single[0].bounds.max).toEqual([5, -3, 2]);
    expect(single[0].cell).toEqual([0, 0, 0]);

    const allSame = partitionSplatsIntoChunks(manualData([[10, 20, 30], [10, 20, 30], [10, 20, 30]]), { tileTarget: 1 });
    expect(allSame.length).toBe(1);
    expect(allSame[0].count).toBe(3);
    expect(allSame[0].radius).toBe(0);
    expect(allSame[0].center).toEqual([10, 20, 30]);
    expect(Array.from(allSame[0].splatIndices)).toEqual([0, 1, 2]);
  });

  it('tileTarget 极大 → 单块装下全部；缺省 tileTarget = 65_536', () => {
    expect(SPLAT_TILE_TARGET).toBe(65_536);
    const data = manualData(Array.from({ length: 20 }, (_, i): [number, number, number] => [i * 0.1, i * 0.2, -i * 0.05]));
    const chunks = partitionSplatsIntoChunks(data, { tileTarget: 65_536 });
    expect(chunks.length).toBe(1);
    expect(chunks[0].count).toBe(20);
    expect(chunks[0].splatIndices.length).toBe(20);
  });

  it('显式 gridSize 上界常量与每轴 1..64 校验', () => {
    expect(SPLAT_MAX_GRID_AXIS).toBe(64);
    const data = manualData([[0, 0, 0], [1, 1, 1]]);
    for (const bad of [0, 65, -1, 1.5]) {
      expect(() => partitionSplatsIntoChunks(data, { gridSize: bad })).toThrow(/SplatTiles/);
    }
    expect(() => partitionSplatsIntoChunks(data, { gridSize: [1, 2] as unknown as [number, number, number] })).toThrow(/SplatTiles/);
    expect(() => partitionSplatsIntoChunks(data, { gridSize: [1, 2, 65] })).toThrow(/SplatTiles/);
  });

  it('非法选项 / 非法数据 / NaN 位置抛错（前缀 SplatTiles:）', () => {
    const data = manualData([[0, 0, 0], [1, 1, 1]]);
    expect(() => partitionSplatsIntoChunks(data, { tileTarget: 0 })).toThrow(/^SplatTiles: /);
    expect(() => partitionSplatsIntoChunks(data, { tileTarget: 1.5 })).toThrow(/^SplatTiles: /);
    expect(() => partitionSplatsIntoChunks(data, { idPrefix: '' })).toThrow(/^SplatTiles: /);

    const nanData = manualData([[0, 0, 0], [0, 0, 0]]);
    nanData.statics[16] = Number.NaN;
    expect(() => partitionSplatsIntoChunks(nanData)).toThrow(/^SplatTiles: /);

    const badLength = manualData([[0, 0, 0]]);
    (badLength as { statics: Float32Array }).statics = new Float32Array(8);
    expect(() => partitionSplatsIntoChunks(badLength)).toThrow(/^SplatTiles: /);

    const badSh = manualData([[0, 0, 0]]);
    (badSh as { maxShDegree: number }).maxShDegree = 1; // sh 长度 0 ≠ 1×8
    expect(() => partitionSplatsIntoChunks(badSh)).toThrow(/^SplatTiles: /);
  });
});
