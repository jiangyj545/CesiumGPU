/**
 * forestInstances.spec.ts – 森林实例布点（纯 CPU，不碰 GPU）：
 *  - 状态 / 确定性：count 精确、记录字节数 = count × 20、同 seed 两次逐字节相同（记录 + 格表）；
 *  - 不变量：cells 的 first 升序、首尾相接覆盖全部记录、每条记录的格号落在自己所属格内、
 *    radiusM ≥ treeRadiusM、nearM 初值 0；
 *  - 位置：所有 posRel 模长 < halfSizeM × 2.5 / EARTH、解码后东 / 北坐标在区域内；
 *  - 前置条件 / 契约：heightAt / normalAt 只对入选的每株调用一次（次数 = count）、返回非有限数抛错；
 *  - 密度噪声：阈值 0 时满铺（每个 100 m 分箱都有树）、阈值 0.65 时出现成片空地、阈值 1 凑不满抛错；
 *  - 解码：yaw / scale / variant（60/25/15）/ 8 位色调种子 / 地表法线（八面体 2 × 8 位）位域还原；
 *  - 远景 LOD 环：scaleRange 放大、innerSizeM 内孔不留树、clearings 留空、mergeForestData 合并多圈。
 *  - 近景真网格带候选 selectNearInstances（第 5 轮）：与全量扫描一致、按变体分段递增、确定性、容量截断、边界与前置条件。
 */
import { describe, expect, it } from 'vitest';
import {
  buildForestInstances,
  mergeForestData,
  readForestRecord,
  selectNearInstances,
  FOREST_NEAR_CAPACITY,
  FOREST_NEAR_MAX_SCALE,
  FOREST_NEAR_VARIANTS,
  FOREST_RECORD_BYTES,
  FOREST_SCALE_LIMIT,
  FOREST_SCALE_MAX,
  FOREST_SCALE_MIN,
  type ForestData,
} from '../../src/effect/ForestInstances';
import { EARTH_SEMI_MAJOR_M } from '../../src/effect/VegetationPlacement';

const LON0 = 114.3;
const LAT0 = 30.548;
const HALF = 600; // 1.2 km 见方（测试用小区域）

/** 解析起伏地形（米）+ 调用计数。 */
function makeHeight() {
  const counter = { calls: 0 };
  const heightAt = (lon: number, lat: number): number => {
    counter.calls++;
    return 80 + 30 * Math.sin((lon - LON0) * 900) + 20 * Math.cos((lat - LAT0) * 780);
  };
  return { heightAt, counter };
}

type Options = Parameters<typeof buildForestInstances>[0];

function build(count: number, extra: Partial<Options> = {}): ForestData {
  const { heightAt } = makeHeight();
  return buildForestInstances({ lon0: LON0, lat0: LAT0, halfSizeM: HALF, count, heightAt, seed: 11, treeRadiusM: 14, ...extra });
}

/** 解码后的东 / 北坐标（米，相对锚点）：posRel 与锚点 ENU 点积 × R。 */
function enOf(data: ForestData, index: number): [number, number] {
  const view = readForestRecord(data, index);
  const { east, north } = data.anchor.enu;
  const p = view.posRel;
  return [
    (p[0] * east[0] + p[1] * east[1] + p[2] * east[2]) * EARTH_SEMI_MAJOR_M,
    (p[0] * north[0] + p[1] * north[1] + p[2] * north[2]) * EARTH_SEMI_MAJOR_M,
  ];
}

describe('buildForestInstances（森林实例布点）', () => {
  it('count 精确、记录字节数 = count × 20、同 seed 两次逐字节相同、不同 seed 不同', () => {
    const a = build(4000);
    const b = build(4000);
    expect(a.count).toBe(4000);
    expect(a.records.byteLength).toBe(4000 * FOREST_RECORD_BYTES);
    expect(FOREST_RECORD_BYTES).toBe(20);
    expect(Buffer.compare(Buffer.from(a.records), Buffer.from(b.records))).toBe(0);
    expect(a.cells.length).toBe(b.cells.length);
    for (let i = 0; i < a.cells.length; i++) {
      expect(a.cells[i].first).toBe(b.cells[i].first);
      expect(a.cells[i].count).toBe(b.cells[i].count);
      expect(a.cells[i].center).toEqual(b.cells[i].center);
      expect(a.cells[i].radiusM).toBe(b.cells[i].radiusM);
    }
    const c = build(4000, { seed: 12 });
    expect(Buffer.compare(Buffer.from(a.records), Buffer.from(c.records))).not.toBe(0);
  });

  it('cells：first 升序、首尾相接覆盖全部记录；nearM 初值 0、radiusM ≥ treeRadiusM', () => {
    const data = build(6000);
    expect(data.cells.length).toBeGreaterThan(10);
    let cursor = 0;
    let total = 0;
    for (const cell of data.cells) {
      expect(cell.first).toBe(cursor);
      expect(cell.count).toBeGreaterThan(0);
      expect(Number.isInteger(cell.count)).toBe(true);
      expect(cell.nearM).toBe(0);
      expect(cell.radiusM).toBeGreaterThanOrEqual(14);
      expect(cell.radiusM).toBeLessThan(128); // 128 m 格：半径远小于一格边长
      for (const v of cell.center) expect(Number.isFinite(v)).toBe(true);
      cursor += cell.count;
      total += cell.count;
    }
    expect(cursor).toBe(6000);
    expect(total).toBe(6000);
    // 格边长 128 m、区域 1200 m → 每边 10 格 → 最多 100 格
    expect(data.cells.length).toBeLessThanOrEqual(100);
    expect(data.cellSizeM).toBe(128);
  });

  it('每条记录到所属格质心的距离 ≤ radiusM − treeRadiusM（位置与格表自洽）', () => {
    const data = build(6000);
    for (const cell of data.cells) {
      // 格质心（绝对归一化 ECEF，f64）→ 相对锚点
      const mx = cell.center[0] - data.anchor.center[0];
      const my = cell.center[1] - data.anchor.center[1];
      const mz = cell.center[2] - data.anchor.center[2];
      for (let k = cell.first; k < cell.first + cell.count; k++) {
        const p = readForestRecord(data, k).posRel;
        const distM = Math.hypot(p[0] - mx, p[1] - my, p[2] - mz) * EARTH_SEMI_MAJOR_M;
        expect(distM).toBeLessThanOrEqual(cell.radiusM - 14 + 0.01);
      }
    }
  });

  it('位置：posRel 模长 < halfSizeM × 2.5 / EARTH；解码的东 / 北落在区域内、高度贴合 heightAt', () => {
    const data = build(6000);
    const limit = (HALF * 2.5) / EARTH_SEMI_MAJOR_M;
    let maxNorm = 0;
    for (let i = 0; i < data.count; i++) {
      const p = readForestRecord(data, i).posRel;
      const norm = Math.hypot(p[0], p[1], p[2]);
      if (norm > maxNorm) maxNorm = norm;
      expect(norm).toBeLessThan(limit);
      const [e, n] = enOf(data, i);
      expect(Math.abs(e)).toBeLessThanOrEqual(HALF + 1e-2);
      expect(Math.abs(n)).toBeLessThanOrEqual(HALF + 1e-2);
      // 高度贴合 heightAt（±50 cm：存在 0.25 m 级的地形起伏与 f32 量化）
      const { heightAt } = makeHeight();
      const { up } = data.anchor.enu;
      const h = (p[0] * up[0] + p[1] * up[1] + p[2] * up[2]) * EARTH_SEMI_MAJOR_M;
      const lon = LON0 + e / (111319.49 * Math.cos((LAT0 * Math.PI) / 180));
      const lat = LAT0 + n / 111132.95;
      expect(Math.abs(h - heightAt(lon, lat))).toBeLessThan(0.5);
    }
    expect(maxNorm).toBeGreaterThan(0);
  });

  it('契约：heightAt 只对入选的每株调用一次（次数 = count）；返回非有限数抛 RangeError', () => {
    const { heightAt, counter } = makeHeight();
    const data = buildForestInstances({ lon0: LON0, lat0: LAT0, halfSizeM: HALF, count: 5000, heightAt, seed: 5 });
    expect(data.count).toBe(5000);
    expect(counter.calls).toBe(5000);
    expect(() => buildForestInstances({
      lon0: LON0, lat0: LAT0, halfSizeM: HALF, count: 10, seed: 5,
      heightAt: () => Number.NaN,
    })).toThrow(RangeError);
  });

  it('解码：yaw ∈ [0, 2π)、scale ∈ [0.65, 1.5]（多数 0.85~1.1）、variant 60/25/15、seed 8 位、法线 = 天向', () => {
    const data = build(8000);
    let mid = 0;
    let minScale = Infinity;
    let maxScale = 0;
    const seeds = new Set<number>();
    const variants = [0, 0, 0, 0];
    for (let i = 0; i < data.count; i++) {
      const v = readForestRecord(data, i);
      expect(v.yaw).toBeGreaterThanOrEqual(0);
      expect(v.yaw).toBeLessThan(Math.PI * 2 + 1e-9);
      expect(v.scale).toBeGreaterThanOrEqual(FOREST_SCALE_MIN - 0.001);
      expect(v.scale).toBeLessThanOrEqual(FOREST_SCALE_MAX + 0.001);
      if (v.scale >= 0.85 && v.scale <= 1.1) mid++;
      if (v.scale < minScale) minScale = v.scale;
      if (v.scale > maxScale) maxScale = v.scale;
      expect(v.variant).toBeLessThan(3);
      variants[Math.min(3, v.variant)]++;
      expect(Number.isInteger(v.seed)).toBe(true);
      expect(v.seed).toBeGreaterThanOrEqual(0);
      expect(v.seed).toBeLessThanOrEqual(255);
      seeds.add(v.seed);
      // 缺省 = 平地：单位法线 ≈ 天向（八面体 8 位量化 → [东, 天, 北] 的水平分量 < 1e-2）
      expect(Math.abs(Math.hypot(...v.terrainNormal) - 1)).toBeLessThan(1e-6);
      expect(v.terrainNormal[1]).toBeGreaterThan(0.999);
      expect(Math.abs(v.terrainNormal[0])).toBeLessThan(0.01);
      expect(Math.abs(v.terrainNormal[2])).toBeLessThan(0.01);
    }
    expect(mid / data.count).toBeGreaterThan(0.7); // 多数 0.85~1.1
    expect(minScale).toBeLessThan(0.8);            // 少数偏小
    expect(maxScale).toBeGreaterThan(1.25);        // 少数偏大
    // 混栽比例：阔叶 / 高窄阔叶 / 云杉 = 60 / 25 / 15（±5 个百分点）
    expect(variants[0] / data.count).toBeCloseTo(0.6, 1);
    expect(variants[1] / data.count).toBeCloseTo(0.25, 1);
    expect(variants[2] / data.count).toBeCloseTo(0.15, 1);
    expect(variants[3]).toBe(0);
    expect(seeds.size).toBeGreaterThan(200);        // 8 位色调种子基本用满
    // 原位写入 out
    const out = { posRel: [0, 0, 0] as [number, number, number], yaw: 0, scale: 1, variant: 0, seed: 0, terrainNormal: [0, 0, 0] as [number, number, number] };
    expect(readForestRecord(data, 3, out)).toBe(out);
    expect(out.scale).toBeCloseTo(readForestRecord(data, 3).scale, 12);
    expect(out.terrainNormal).toEqual(readForestRecord(data, 3).terrainNormal);
  });

  it('密度噪声：阈值 0 满铺（每个 100 m 分箱都有树）、阈值 0.65 出现成片空地、阈值 1 凑不满抛错', () => {
    const bin = 100;
    const nBins = Math.ceil((2 * HALF) / bin);
    const countBins = (data: ForestData): { empty: number; min: number } => {
      const occ = new Uint32Array(nBins * nBins);
      for (let i = 0; i < data.count; i++) {
        const [e, n] = enOf(data, i);
        const bi = Math.min(nBins - 1, Math.max(0, Math.floor((e + HALF) / bin)));
        const bj = Math.min(nBins - 1, Math.max(0, Math.floor((n + HALF) / bin)));
        occ[bj * nBins + bi]++;
      }
      let empty = 0;
      let min = Infinity;
      for (let k = 0; k < occ.length; k++) {
        if (occ[k] === 0) empty++;
        if (occ[k] < min) min = occ[k];
      }
      return { empty, min };
    };
    const full = countBins(build(12000, { densityThreshold: 0 }));
    expect(full.empty).toBe(0);
    expect(full.min).toBeGreaterThanOrEqual(2);
    const sparse = countBins(build(12000, { densityThreshold: 0.6 }));
    expect(sparse.empty).toBeGreaterThan(nBins * nBins * 0.35); // 成片空地
    expect(() => build(400, { densityThreshold: 1 })).toThrow(RangeError);
  });

  it('状态边界：count = 0 → 空记录、空格表；入参非法抛 RangeError / TypeError', () => {
    const zero = build(0);
    expect(zero.count).toBe(0);
    expect(zero.records.byteLength).toBe(0);
    expect(zero.cells).toEqual([]);
    expect(zero.anchor.center.length).toBe(3);
    const { heightAt } = makeHeight();
    const bad = (extra: Partial<Options>, ctor = RangeError): void => {
      expect(() => buildForestInstances({ lon0: LON0, lat0: LAT0, halfSizeM: HALF, count: 10, heightAt, ...extra })).toThrow(ctor);
    };
    bad({ halfSizeM: 0 });
    bad({ count: -1 });
    bad({ count: 1.5 });
    bad({ lon0: Number.NaN });
    bad({ heightAt: null as unknown as () => number }, TypeError);
    bad({ seed: 1.25 });
    bad({ cellSizeM: 0 });
    bad({ densityThreshold: 1.5 });
    bad({ scaleRange: [0, 1] });                       // min 须 > 0
    bad({ scaleRange: [2, 1] });                       // min ≤ max
    bad({ scaleRange: [1, FOREST_SCALE_LIMIT + 0.01] }); // 16 位定点上限 4.0
    bad({ innerSizeM: -1 });
    bad({ innerSizeM: HALF });                         // 内孔须小于区域
    bad({ candidateFactor: 0 });
    bad({ clearings: [{ eM: 0, nM: 0, radiusM: 0 }] });
    bad({ clearings: [{ eM: Number.NaN, nM: 0, radiusM: 5 }] });
    bad({ normalAt: 5 as unknown as () => [number, number, number] }, TypeError);
    bad({ variantWeights: [1, 2] as unknown as number[] });               // 须与 FOREST_VARIANT_WEIGHTS 同长
    bad({ variantWeights: [1, -1, 1] });                                  // 每项 ≥ 0
    bad({ variantWeights: [0, 0, 0] });                                   // 和 > 0
    bad({ variantWeights: [0.5, Number.NaN, 0.5] });
    bad({ variantWeights: 'xyz' as unknown as number[] }, TypeError);
    expect(() => readForestRecord(zero, 0)).toThrow(RangeError);
  });

  it('variantWeights（第 6 轮）：远景环可偏针叶（0.42/0.23/0.35）—— 比例随权重走、默认仍 60/25/15、同输入逐字节确定', () => {
    const ring = build(6000, { variantWeights: [0.42, 0.23, 0.35] });
    expect(ring.count).toBe(6000);
    const cnt = [0, 0, 0];
    for (let i = 0; i < ring.count; i++) cnt[Math.min(2, readForestRecord(ring, i).variant)]++;
    expect(cnt[2] / ring.count).toBeGreaterThan(0.28);       // 针叶 ~35%（默认 15%）
    expect(cnt[2] / ring.count).toBeLessThan(0.42);
    expect(cnt[0] / ring.count).toBeGreaterThan(0.34);       // 阔叶 ~42%（默认 60%）
    expect(cnt[0] / ring.count).toBeLessThan(0.50);
    expect(cnt[1] / ring.count).toBeGreaterThan(0.16);       // 高窄 ~23%
    expect(cnt[1] / ring.count).toBeLessThan(0.30);
    expect(Buffer.compare(
      Buffer.from(ring.records),
      Buffer.from(build(6000, { variantWeights: [0.42, 0.23, 0.35] }).records),
    )).toBe(0);
    // ×100 的整数权重归一后与小数权重同分布（逐字节一致）
    expect(Buffer.compare(
      Buffer.from(ring.records),
      Buffer.from(build(6000, { variantWeights: [42, 23, 35] }).records),
    )).toBe(0);
    // 缺省（不传）与显式 60/25/15 逐字节相同
    expect(Buffer.compare(
      Buffer.from(build(2000).records),
      Buffer.from(build(2000, { variantWeights: [0.6, 0.25, 0.15] }).records),
    )).toBe(0);
  });
});

describe('远景 LOD 环 / 留空 / 坡向 / 合并', () => {
  it('scaleRange + innerSizeM：环带里株数精确、内孔不出树、尺度落在放大区间内', () => {
    expect(FOREST_SCALE_LIMIT).toBe(4);
    expect(FOREST_SCALE_MIN).toBe(0.65);          // 第 6 轮下限 0.7 → 0.65（尺度分布再拉宽：0.65~1.5）
    expect(FOREST_SCALE_MAX).toBe(1.5);           // 第 4 轮上限 1.35 → 1.45 → 第 6 轮 1.5（树冠大小拉开，空中更读得出单株）
    const ring = build(2000, { halfSizeM: 1000, innerSizeM: 500, scaleRange: [3.2, 4], candidateFactor: 3, treeRadiusM: 30 });
    expect(ring.count).toBe(2000);
    expect(ring.anchor.halfSizeM).toBe(1000);
    let sMin = Infinity;
    let sMax = 0;
    for (let i = 0; i < ring.count; i++) {
      const v = readForestRecord(ring, i);
      const [e, n] = enOf(ring, i);
      // 方形内孔：|e| 与 |n| 同时 < 500 的位置没有树；外沿不超过 ±1000
      expect(Math.abs(e) < 500 && Math.abs(n) < 500).toBe(false);
      expect(Math.abs(e)).toBeLessThanOrEqual(1000 + 1e-2);
      expect(Math.abs(n)).toBeLessThanOrEqual(1000 + 1e-2);
      expect(v.scale).toBeGreaterThanOrEqual(3.2 - 0.001);
      expect(v.scale).toBeLessThanOrEqual(4 + 0.001);
      sMin = Math.min(sMin, v.scale);
      sMax = Math.max(sMax, v.scale);
    }
    // 钟形分布仍在：既有靠下限的也有靠上限的
    expect(sMin).toBeLessThan(3.4);
    expect(sMax).toBeGreaterThan(3.8);
    // 同样的选项再布一次 → 逐字节相同（环带也确定）
    expect(Buffer.compare(
      Buffer.from(ring.records),
      Buffer.from(build(2000, { halfSizeM: 1000, innerSizeM: 500, scaleRange: [3.2, 4], candidateFactor: 3, treeRadiusM: 30 }).records),
    )).toBe(0);
  });

  it('clearings：圆内不出树、株数仍精确、圆外的角落照常有树', () => {
    const radiusM = 120;
    const data = build(6000, { clearings: [{ eM: 0, nM: 0, radiusM }, { eM: 300, nM: -200, radiusM: 60 }] });
    expect(data.count).toBe(6000);
    let corner = 0;
    for (let i = 0; i < data.count; i++) {
      const [e, n] = enOf(data, i);
      expect(Math.hypot(e, n)).toBeGreaterThanOrEqual(radiusM);
      expect(Math.hypot(e - 300, n + 200)).toBeGreaterThanOrEqual(60);
      if (Math.abs(e) < radiusM && Math.abs(n) < radiusM) corner++;
    }
    expect(corner).toBeGreaterThan(0);
  });

  it('normalAt：只对入选的每株调用一次；八面体 2 × 8 位量化后还原（±0.03），缺省 / 非法返回 = 平地', () => {
    let calls = 0;
    const normalAt = (): [number, number, number] => {
      calls++;
      return [0.6, 0.8, 0];
    };
    const data = buildForestInstances({ lon0: LON0, lat0: LAT0, halfSizeM: HALF, count: 500, heightAt: () => 100, seed: 3, normalAt });
    expect(data.count).toBe(500);
    expect(calls).toBe(500);
    for (let i = 0; i < data.count; i++) {
      const nrm = readForestRecord(data, i).terrainNormal;
      expect(Math.abs(Math.hypot(nrm[0], nrm[1], nrm[2]) - 1)).toBeLessThan(1e-6);
      // 量化步长 2/255 → 方向误差 < 0.03
      expect(Math.abs(nrm[0] - 0.6)).toBeLessThan(0.03);
      expect(Math.abs(nrm[1] - 0.8)).toBeLessThan(0.03);
      expect(Math.abs(nrm[2])).toBeLessThan(0.03);
    }
    // 25° 倾角的西南坡也能还原（量化步长 2/255 → 方向误差 < 0.03）
    const s25 = Math.sin(Math.PI / 180 * 25);
    const c25 = Math.cos(Math.PI / 180 * 25);
    const steep = buildForestInstances({ lon0: LON0, lat0: LAT0, halfSizeM: HALF, count: 20, heightAt: () => 100, seed: 3, normalAt: () => [0.6 * s25, c25, -0.8 * s25] });
    for (let i = 0; i < steep.count; i++) {
      const nrm = readForestRecord(steep, i).terrainNormal;
      expect(Math.abs(nrm[0] - 0.6 * s25)).toBeLessThan(0.03);
      expect(Math.abs(nrm[1] - c25)).toBeLessThan(0.03);
      expect(Math.abs(nrm[2] + 0.8 * s25)).toBeLessThan(0.03);
    }
    // 非法返回（零向量 / NaN）不抛错、退化成平地
    for (const bad of [[0, 0, 0], [Number.NaN, 1, 0]]) {
      const flat = buildForestInstances({ lon0: LON0, lat0: LAT0, halfSizeM: HALF, count: 5, heightAt: () => 100, seed: 3, normalAt: () => bad as [number, number, number] });
      for (let i = 0; i < flat.count; i++) {
        expect(readForestRecord(flat, i).terrainNormal[1]).toBeGreaterThan(0.999);
      }
    }
  });

  it('mergeForestData：记录首尾相接、格表连续且 first 顺次偏移、区域取最大、外扩取最大；不一致抛错', () => {
    const near = build(1000, { halfSizeM: 400, treeRadiusM: 10 });
    const far = build(600, { halfSizeM: 900, innerSizeM: 380, scaleRange: [3.2, 4], candidateFactor: 3, treeRadiusM: 30 });
    const merged = mergeForestData([near, far]);
    expect(merged.count).toBe(1600);
    expect(merged.records.byteLength).toBe(1600 * FOREST_RECORD_BYTES);
    expect(Buffer.compare(
      Buffer.from(merged.records, 0, near.records.byteLength), Buffer.from(near.records),
    )).toBe(0);
    expect(Buffer.compare(
      Buffer.from(merged.records, near.records.byteLength, far.records.byteLength), Buffer.from(far.records),
    )).toBe(0);
    expect(merged.cells.length).toBe(near.cells.length + far.cells.length);
    let cursor = 0;
    let c = 0;
    for (const cell of merged.cells) {
      expect(cell.first).toBe(cursor);
      expect(cell.nearM).toBe(0);
      cursor += cell.count;
      c++;
    }
    expect(cursor).toBe(1600);
    expect(c).toBe(merged.cells.length);
    expect(merged.anchor.halfSizeM).toBe(900);
    expect(merged.treeRadiusM).toBe(30);
    expect(merged.cellSizeM).toBe(near.cellSizeM);
    // 读出来的记录与分片一致
    expect(readForestRecord(merged, 1000).scale).toBe(readForestRecord(far, 0).scale);
    expect(readForestRecord(merged, 999).posRel).toEqual(readForestRecord(near, 999).posRel);
    expect(() => mergeForestData([])).toThrow(TypeError);
    expect(() => mergeForestData([near, null as unknown as ForestData])).toThrow(TypeError);
    expect(() => mergeForestData([near, build(10, { lon0: 118 })])).toThrow(RangeError);        // 锚点不同
    expect(() => mergeForestData([near, build(10, { halfSizeM: 400, treeRadiusM: 10, cellSizeM: 64 })])).toThrow(RangeError); // 格边长不同
  });
});

/**
 * selectNearInstances（近景真网格带的候选实例）：
 *  - 不变量：圆内（锚点 EN 平面水平距离 ≤ radiusM）且 scale ≤ FOREST_NEAR_MAX_SCALE 的记录不多不少，与全量扫描一致；
 *  - 状态 / 确定性：同输入两次调用逐字节相同、不污染 out 之外的内存；
 *  - 分段：按变体分槽、段内下标严格递增、每段记录确实属于该变体；段起止 [start, end) 与计数一致；
 *  - 后置条件：返回值 = 实际写出数 = 各段长度之和（≤ out.length；容量不足按比例截断且不越界）；
 *  - 前置条件：非有限相机坐标抛 RangeError、segments 太短抛 RangeError、缺 out 抛 TypeError；
 *  - 边界（越界半径）：radius ≤ 0 / 非有限、相机远离森林、空森林 → 0 且段全 0。
 */
describe('selectNearInstances（近景真网格带候选）', () => {
  const data = build(3000, { seed: 23, densityThreshold: 0 });

  /** 暴力参考：全量线性扫描（同一条距离算式），返回按变体分组的记录下标。 */
  function brute(d: ForestData, camE: number, camN: number, radiusM: number): number[][] {
    const segs: number[][] = Array.from({ length: FOREST_NEAR_VARIANTS }, () => []);
    const r2 = radiusM * radiusM;
    for (let i = 0; i < d.count; i++) {
      const v = readForestRecord(d, i);
      if (v.scale > FOREST_NEAR_MAX_SCALE) continue;
      const [e, n] = enOf(d, i);
      const de = e - camE, dn = n - camN;
      if (de * de + dn * dn > r2) continue;
      segs[Math.min(FOREST_NEAR_VARIANTS - 1, v.variant)].push(i);
    }
    return segs;
  }

  it('不变量：半径内无遗漏、无多选（与全量线性扫描一致），按变体分段且段内下标递增、段起止连续', () => {
    const cams: Array<[number, number]> = [[0, 0], [120, -80], [-410, 515], [590, 590]];
    // 半径 260 m：圆内约 440 株（3000 株 / 1.2 km²），仍在 FOREST_NEAR_CAPACITY 之内 → 可以逐条对账
    const radii = [12, 30, 60, 150, 260];
    for (const [camE, camN] of cams) {
      for (const radius of radii) {
        const out = new Uint32Array(FOREST_NEAR_CAPACITY).fill(0xdeadbeef);
        const seg = new Uint32Array(2 * FOREST_NEAR_VARIANTS);
        const total = selectNearInstances(data, camE, camN, radius, out, seg);
        const ref = brute(data, camE, camN, radius);
        const refTotal = ref.reduce((s, a) => s + a.length, 0);
        expect(total, `cam(${camE},${camN}) r=${radius}`).toBe(refTotal);
        expect(total).toBeLessThanOrEqual(FOREST_NEAR_CAPACITY);
        let cursor = 0;
        for (let v = 0; v < FOREST_NEAR_VARIANTS; v++) {
          const got = Array.from(out.subarray(seg[v * 2], seg[v * 2 + 1]));
          expect(got).toEqual(ref[v]);                       // 不多不少、顺序 = 记录顺序（递增）
          for (let k = 1; k < got.length; k++) expect(got[k]).toBeGreaterThan(got[k - 1]);
          for (const idx of got) expect(readForestRecord(data, idx).variant).toBe(v);
          if (got.length === 0) {
            // 空段：没有命中时该段 [start, end) 全为 0
            expect(seg[v * 2]).toBe(0);
            expect(seg[v * 2 + 1]).toBe(0);
          } else {
            // 非空段首尾相接：start = 前面各段长度之和
            expect(seg[v * 2]).toBe(cursor);
            cursor = seg[v * 2 + 1];
          }
        }
        expect(cursor).toBe(total);
        // out 中 [total, 长度) 保持哨兵值（不越界写）
        if (total < FOREST_NEAR_CAPACITY) expect(out[total]).toBe(0xdeadbeef);
      }
    }
  });

  it('状态 / 确定性：同输入两次调用逐字节相同；远景环的巨型替身（scale > 1.6）不被选中；缺 segments 也能用', () => {
    const near = build(500, { seed: 5, densityThreshold: 0, halfSizeM: 240 });
    const giant = buildForestInstances({
      lon0: LON0, lat0: LAT0, halfSizeM: 240, count: 300, seed: 6, heightAt: makeHeight().heightAt,
      densityThreshold: 0, scaleRange: [1.8, 2.5], treeRadiusM: 20,
    });
    const merged = mergeForestData([near, giant]);
    const a = new Uint32Array(FOREST_NEAR_CAPACITY);
    const b = new Uint32Array(FOREST_NEAR_CAPACITY);
    const sa = new Uint32Array(2 * FOREST_NEAR_VARIANTS);
    const sb = new Uint32Array(2 * FOREST_NEAR_VARIANTS);
    const ta = selectNearInstances(merged, 10, -20, 120, a, sa);
    const tb = selectNearInstances(merged, 10, -20, 120, b, sb);
    expect(ta).toBe(tb);
    expect(Buffer.compare(Buffer.from(a.buffer), Buffer.from(b.buffer))).toBe(0);
    expect(Array.from(sa)).toEqual(Array.from(sb));
    expect(ta).toBeGreaterThan(0);
    const ref = brute(merged, 10, -20, 120).flat();
    expect(ta).toBe(ref.length);
    for (let k = 0; k < ta; k++) expect(readForestRecord(merged, a[k]).scale).toBeLessThanOrEqual(FOREST_NEAR_MAX_SCALE);
    // 不过滤尺度时圆内的记录数：确实有巨型替身落在圆内，但一条都没进近景
    let inCircle = 0;
    for (let i = 0; i < merged.count; i++) {
      const [e, n] = enOf(merged, i);
      if ((e - 10) ** 2 + (n + 20) ** 2 <= 120 * 120) inCircle++;
    }
    expect(inCircle).toBeGreaterThan(ref.length);
    expect(merged.count).toBe(800);
    // segments 可省略
    const c = new Uint32Array(FOREST_NEAR_CAPACITY);
    expect(selectNearInstances(merged, 10, -20, 120, c)).toBe(ta);
    expect(Buffer.compare(Buffer.from(c.buffer), Buffer.from(a.buffer))).toBe(0);
  });

  it('后置条件（容量截断）：out 太小按变体等比缩减、返回 ≤ out.length、下标仍全部合法且在圆内', () => {
    for (const cap of [1, 3, 7, 64]) {
      const out = new Uint32Array(cap).fill(0xdeadbeef);
      const seg = new Uint32Array(2 * FOREST_NEAR_VARIANTS);
      const total = selectNearInstances(data, 0, 0, 150, out, seg);
      const ref = brute(data, 0, 0, 150);
      const refTotal = ref.reduce((s, a) => s + a.length, 0);
      expect(refTotal).toBeGreaterThan(cap);              // 确有截断
      expect(total).toBe(cap);                             // 三个变体都远多于配额 → 余量补满
      let sum = 0;
      for (let v = 0; v < FOREST_NEAR_VARIANTS; v++) {
        const got = Array.from(out.subarray(seg[v * 2], seg[v * 2 + 1]));
        sum += got.length;
        for (const idx of got) {
          expect(ref[v]).toContain(idx);
          expect(readForestRecord(data, idx).variant).toBe(v);
        }
        // 段容量 ≈ 按比例分配（向下取整，余数补齐后与比例差 < 1.01）
        const ideal = (cap * ref[v].length) / refTotal;
        expect(got.length).toBeLessThanOrEqual(Math.ceil(ideal));
      }
      expect(sum).toBe(total);
    }
  });

  it('边界（越界半径）与前置条件：半径 ≤ 0 / 非有限 / 相机远离 / 空森林 → 0；非法入参抛错', () => {
    const out = new Uint32Array(FOREST_NEAR_CAPACITY).fill(7);
    const seg = new Uint32Array(2 * FOREST_NEAR_VARIANTS).fill(9);
    for (const r of [0, -5, -1e-9, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(selectNearInstances(data, 0, 0, r, out, seg)).toBe(0);
      expect(Array.from(seg)).toEqual(new Array(2 * FOREST_NEAR_VARIANTS).fill(0));
    }
    expect(selectNearInstances(data, 1e6, 0, 60, out, seg)).toBe(0);        // 相机远离森林（越界）
    expect(selectNearInstances(data, 0, -1e6, 60, out, seg)).toBe(0);
    expect(out.every((x) => x === 7)).toBe(true);                            // 一条都没写
    const empty = build(0);
    expect(selectNearInstances(empty, 0, 0, 60, out, seg)).toBe(0);
    expect(selectNearInstances(data, 0, 0, 60, new Uint32Array(0), seg)).toBe(0);
    expect(() => selectNearInstances(data, Number.NaN, 0, 60, out)).toThrow(RangeError);
    expect(() => selectNearInstances(data, 0, Number.POSITIVE_INFINITY, 60, out)).toThrow(RangeError);
    expect(() => selectNearInstances(data, 0, 0, 60, out, new Uint32Array(3))).toThrow(RangeError);
    expect(() => selectNearInstances(data, 0, 0, 60, null as unknown as Uint32Array)).toThrow(TypeError);
    // 安全放大：整个区域的半径 → 全部（scale 合格的）记录；容量足够时无遗漏
    const all = brute(data, 0, 0, 1e5).reduce((s, a) => s + a.length, 0);
    expect(all).toBe(data.count);                       // 本夹具尺度范围 0.7~1.45 → 全部合格
    const big = new Uint32Array(FOREST_NEAR_CAPACITY);
    expect(selectNearInstances(data, 0, 0, 1e5, big, seg)).toBe(Math.min(all, FOREST_NEAR_CAPACITY));
  });
});

describe('第 7 轮：空地毛边 clearingJitter / 圆环带 annuli / 成丛阈值 annulusThreshold', () => {
  const C0 = [{ eM: 0, nM: 0, radiusM: 150 }];
  /** 记录到 (eM, nM) 的距离（米）。 */
  const distTo = (data: ForestData, i: number, eM: number, nM: number): number => {
    const [e, n] = enOf(data, i);
    return Math.hypot(e - eM, n - nM);
  };
  /** 全部记录到圆心的距离范围。 */
  const spread = (data: ForestData, eM: number, nM: number): { min: number; max: number } => {
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < data.count; i++) { const d = distTo(data, i, eM, nM); if (d < min) min = d; if (d > max) max = d; }
    return { min, max };
  };

  it('缺省零回归：不传 / 传 0 / 传空数组 → 与旧输出逐字节相同；开启毛边或环带 → 输出改变', () => {
    const plain = build(4000);
    expect(Buffer.compare(Buffer.from(build(4000, { clearingJitter: 0, annuli: [], annulusThreshold: 0.4 }).records), Buffer.from(plain.records))).toBe(0);
    const withC = build(4000, { clearings: C0 });
    expect(Buffer.compare(Buffer.from(build(4000, { clearings: C0, clearingJitter: 0 }).records), Buffer.from(withC.records))).toBe(0);
    expect(Buffer.compare(Buffer.from(build(4000, { clearings: C0, clearingJitter: 0.2 }).records), Buffer.from(withC.records))).not.toBe(0);
  });

  it('毛边只向外：1.0r 内保证无树（多个圆叠成的空地内部不长树），1.0r~1.3r 环带里长出毛边树；同种子确定性', () => {
    const C = [{ eM: 0, nM: 0, radiusM: 150 }, { eM: 160, nM: 0, radiusM: 90 }];
    const a = build(8000, { clearings: C, clearingJitter: 0.2 });
    const b = build(8000, { clearings: C, clearingJitter: 0.2 });
    expect(Buffer.compare(Buffer.from(a.records), Buffer.from(b.records))).toBe(0);
    let inside = 0, ragged = 0, near = 0;
    for (let i = 0; i < a.count; i++) {
      const d0 = distTo(a, i, 0, 0), d1 = distTo(a, i, 160, 0);
      if (d0 < 150 || d1 < 90) inside++;                               // 后置条件：留空圆内部（1.0r 内）恒无树
      if ((d0 > 150 && d0 <= 150 * 1.3) || (d1 > 90 && d1 <= 90 * 1.3)) ragged++;
      if (d0 <= 150 * 1.3 || d1 <= 90 * 1.3) near++;
    }
    expect(inside).toBe(0);
    expect(ragged).toBeGreaterThan(40);                                // 毛边带里确有成片树（不是只在个别方位）
    // 无毛边时环带（1.0r~1.3r）是满的；开毛边后环带里的一部分位置被咬空 → 1.3r 内株数变少，但仍留有毛边树
    const noJit = build(8000, { clearings: C });
    let near0 = 0;
    for (let i = 0; i < noJit.count; i++) if (distTo(noJit, i, 0, 0) <= 150 * 1.3 || distTo(noJit, i, 160, 0) <= 90 * 1.3) near0++;
    expect(near0).toBeGreaterThan(ragged);
    expect(near).toBeLessThan(near0);
  });

  it('圆环带：株数照样精确凑满、全部记录落在环带内（不足就加密候选网格，绝不去环外凑数）、scaleRange 生效；成丛阈值 → 一丛一丛', () => {
    const ring = [{ eM: 0, nM: 0, rMin: 150, rMax: 213 }];
    const common = { annuli: ring, candidateFactor: 8, scaleRange: [0.26, 0.68] as [number, number] };
    const dense = build(2000, { ...common, annulusThreshold: 0 });
    const clumped = build(2000, { ...common, annulusThreshold: 0.42 });
    expect(dense.count).toBe(2000);
    expect(clumped.count).toBe(2000);
    for (const data of [dense, clumped]) {
      const { min, max } = spread(data, 0, 0);
      expect(min).toBeGreaterThanOrEqual(150 - 1e-6);
      expect(max).toBeLessThanOrEqual(213 + 1e-6);
      for (let i = 0; i < data.count; i += 7) {
        const s = readForestRecord(data, i).scale;
        expect(s).toBeGreaterThanOrEqual(0.26 - 1e-3);
        expect(s).toBeLessThanOrEqual(0.68 + 1e-3);
      }
    }
    // 成丛：每株 25 m 内的邻居数在成丛版里更参差（有丛、有空当），均匀版接近泊松
    const nbVar = (data: ForestData): number => {
      const pts = Array.from({ length: data.count }, (_, i) => enOf(data, i));
      let sum = 0, sum2 = 0;
      for (const [e, n] of pts) {
        let k = 0;
        for (const [e2, n2] of pts) if (Math.hypot(e - e2, n - n2) < 25) k++;
        sum += k; sum2 += k * k;
      }
      return sum2 / pts.length - (sum / pts.length) ** 2;
    };
    expect(nbVar(clumped)).toBeGreaterThan(nbVar(dense) * 1.15);
    // 确定性
    expect(Buffer.compare(Buffer.from(build(2000, { ...common, annulusThreshold: 0.42 }).records), Buffer.from(clumped.records))).toBe(0);
  });

  it('环带 × 留空圆叠加（页面林缘灌木的用法）：落进（毛边后的）留空圆内的候选一律剔除 → 只长在空地外缘', () => {
    // 圆 (90, 0) r=110 与环带 150~213（圆心原点）相交：环带在 e > ~60 的部分扎进了圆里 → 那一段不长灌木，其余照常
    const rings = [{ eM: 0, nM: 0, rMin: 150, rMax: 213 }];
    const petal = build(3000, { annuli: rings, annulusThreshold: 0, candidateFactor: 8, clearings: [{ eM: 90, nM: 0, radiusM: 110 }], clearingJitter: 0.2 });
    expect(petal.count).toBeGreaterThan(50);
    let insideCircle = 0, eastSide = 0, westSide = 0;
    for (let i = 0; i < petal.count; i++) {
      const [e] = enOf(petal, i);
      if (distTo(petal, i, 90, 0) < 110) insideCircle++;
      if (e > 60) eastSide++; else if (e < 0) westSide++;
    }
    expect(insideCircle).toBe(0);
    expect(westSide).toBeGreaterThan(0);
    expect(eastSide).toBeGreaterThan(0);                               // 圆外的那段弧（e>60 但在圆外）仍有灌木
  });

  it('校验（前置条件）：越界 / 非有限一律抛 RangeError，合法边界值通过', () => {
    for (const j of [-0.01, 0.31, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => build(200, { clearingJitter: j })).toThrow(RangeError);
    }
    expect(() => build(200, { clearingJitter: 0.3 })).not.toThrow();
    const badRings: unknown[] = [
      { eM: 0, nM: 0, rMin: -1, rMax: 10 }, { eM: 0, nM: 0, rMin: 10, rMax: 10 }, { eM: 0, nM: 0, rMin: 10, rMax: 5 },
      { eM: Number.NaN, nM: 0, rMin: 0, rMax: 10 }, { eM: 0, nM: Number.POSITIVE_INFINITY, rMin: 0, rMax: 10 }, { eM: 0, nM: 0, rMin: 0, rMax: Number.NaN },
    ];
    for (const bad of badRings) expect(() => build(200, { annuli: [bad as { eM: number; nM: number; rMin: number; rMax: number }] })).toThrow(RangeError);
    const ring0 = [{ eM: 0, nM: 0, rMin: 0, rMax: 10 }];
    expect(() => build(200, { annuli: ring0, annulusThreshold: 1 })).toThrow(RangeError);
    expect(() => build(200, { annuli: ring0, annulusThreshold: -0.1 })).toThrow(RangeError);
    expect(() => build(200, { annuli: ring0, annulusThreshold: Number.NaN })).toThrow(RangeError);
    expect(() => build(200, { annuli: [{ eM: 0, nM: 0, rMin: 0, rMax: 600 }], annulusThreshold: 0 })).not.toThrow();
  });
});

describe('第 8 轮：径向尺度渐变 scaleRamp（远景环从近景量级尺度随半径渐增，密度按 1/scale² 递减）', () => {
  // 方形内孔 halfSize 900 / inner 300：c = max(|e|,|n|) ∈ [300, 900]；尺度 1.0 → 3.0 线性；密度 ∝ 1/base²
  const RAMP = { fromM: 300, toM: 900, from: 1.0, to: 3.0 };
  const ring = (extra: Partial<Options> = {}): ForestData => build(4000, { halfSizeM: 900, innerSizeM: 300, scaleRange: [1.0, 3.0], candidateFactor: 8, densityThreshold: 0, scaleRamp: RAMP, treeRadiusM: 20, ...extra });
  const baseOf = (c: number): number => RAMP.from + (RAMP.to - RAMP.from) * Math.min(1, Math.max(0, (c - RAMP.fromM) / (RAMP.toM - RAMP.fromM)));
  const cheb = (data: ForestData, i: number): number => { const [e, n] = enOf(data, i); return Math.max(Math.abs(e), Math.abs(n)); };

  it('株数精确凑满、全部落在内孔之外、尺度沿切比雪夫坐标单调渐增（内孔边 ≈ from×、外沿 ≈ to×）、同种子确定性', () => {
    const d = ring();
    expect(d.count).toBe(4000);
    const bands: { n: number; s: number }[] = Array.from({ length: 6 }, () => ({ n: 0, s: 0 }));
    for (let i = 0; i < d.count; i++) {
      const c = cheb(d, i);
      expect(c).toBeGreaterThanOrEqual(300 - 1e-6);
      expect(c).toBeLessThanOrEqual(900 + 1e-6);
      const s = readForestRecord(d, i).scale;
      const b = Math.min(5, Math.floor((c - 300) / 100));
      bands[b].n++; bands[b].s += s;
      // 后置条件：scale = base(c) × [0.86, 1.14] 抖动，且不超过 FOREST_SCALE_LIMIT(=4)
      expect(s).toBeGreaterThanOrEqual(baseOf(c) * 0.86 - 1e-3);
      expect(s).toBeLessThanOrEqual(Math.min(FOREST_SCALE_LIMIT, baseOf(c) * 1.14) + 1e-3);
    }
    for (const b of bands) expect(b.n).toBeGreaterThan(20);                // 每个 100 m 带都有足够样本
    const means = bands.map((b) => b.s / b.n);
    for (let b = 1; b < 6; b++) expect(means[b]).toBeGreaterThan(means[b - 1] * 1.12);   // 单调渐增
    expect(means[0]).toBeGreaterThan(1.0);
    expect(means[0]).toBeLessThan(1.45);                                   // 内孔边：近景量级（1.0× 起步），无尺度台阶
    expect(means[5]).toBeGreaterThan(2.6);
    expect(means[5]).toBeLessThan(3.3);
    expect(Buffer.compare(Buffer.from(ring().records), Buffer.from(d.records))).toBe(0);  // 确定性
  });

  it('密度 ∝ 1/scale²（冠幅放大多少株距放大多少 → 林冠保持闭合）：各带「株数密度 × base²」相近', () => {
    const d = ring();
    const vals: number[] = [];
    for (let b = 0; b < 6; b++) {
      let n = 0, sb = 0;
      const lo = 300 + b * 100, hi = lo + 100;
      for (let i = 0; i < d.count; i++) { const c = cheb(d, i); if (c >= lo && c < hi) { n++; sb += baseOf(c); } }
      const area = 4 * (hi * hi - lo * lo);                                // 切比雪夫壳层面积（方形环带）
      vals.push((n / area) * (sb / n) ** 2);
    }
    const mean = vals.reduce((a, v) => a + v, 0) / vals.length;
    for (const v of vals) expect(Math.abs(v - mean) / mean).toBeLessThan(0.2);
  });

  it('圆环带（无方形内孔）按半径渐变；scaleRamp 与旧参数并存时以 scaleRamp 为准（scaleRange 不再参与采样）', () => {
    const d = build(3000, { halfSizeM: 800, count: 3000, candidateFactor: 8, densityThreshold: 0, scaleRange: [3.5, 3.9], scaleRamp: { fromM: 0, toM: 800, from: 0.8, to: 1.6 } });
    expect(d.count).toBe(3000);
    let inner = 0, innerN = 0, outer = 0, outerN = 0;
    for (let i = 0; i < d.count; i++) {
      const [e, n] = enOf(d, i);
      const r = Math.hypot(e, n);
      const s = readForestRecord(d, i).scale;
      if (r < 250) { inner += s; innerN++; expect(s).toBeLessThan(1.2); }
      if (r > 700) { outer += s; outerN++; expect(s).toBeGreaterThan(1.3); }   // 与 scaleRange [3.5,3.9] 无关
    }
    expect(innerN).toBeGreaterThan(50);
    expect(outerN).toBeGreaterThan(50);
    expect(outer / outerN).toBeGreaterThan(inner / innerN * 1.3);
  });

  it('校验（前置条件）：fromM/toM/from/to 越界或非有限抛 RangeError；合法边界（to = 上限）通过', () => {
    const bad: unknown[] = [
      { fromM: -1, toM: 900, from: 1, to: 2 }, { fromM: 900, toM: 900, from: 1, to: 2 }, { fromM: 300, toM: 200, from: 1, to: 2 },
      { fromM: 300, toM: 900, from: 0, to: 2 }, { fromM: 300, toM: 900, from: 2, to: 1 }, { fromM: 300, toM: 900, from: 1, to: FOREST_SCALE_LIMIT + 0.01 },
      { fromM: Number.NaN, toM: 900, from: 1, to: 2 }, { fromM: 300, toM: Number.POSITIVE_INFINITY, from: 1, to: 2 },
    ];
    for (const r of bad) expect(() => build(200, { halfSizeM: 900, scaleRamp: r as { fromM: number; toM: number; from: number; to: number } })).toThrow(RangeError);
    expect(() => build(500, { halfSizeM: 900, candidateFactor: 8, scaleRamp: { fromM: 0, toM: 900, from: 1, to: FOREST_SCALE_LIMIT } })).not.toThrow();
    // 不给 scaleRamp 时缺省尺度仍走 scaleRange（钟形 [0.65, 1.5]）
    const plain = build(500, { halfSizeM: 900, candidateFactor: 8 });
    for (let i = 0; i < plain.count; i++) { const s = readForestRecord(plain, i).scale; expect(s).toBeGreaterThanOrEqual(FOREST_SCALE_MIN - 1e-3); expect(s).toBeLessThanOrEqual(FOREST_SCALE_MAX + 1e-3); }
  });
});
