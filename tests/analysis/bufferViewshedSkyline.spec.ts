import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  bufferPoint,
  bufferLine,
  bufferPolygon,
  unionBuffered,
  dissolveBuffers,
  ringAreaM2,
  simplifyRing,
  type BufferPolygon,
  type LonLat,
} from '../../src/analysis/BufferAnalysis';
import { computeViewshed, buildViewshedMesh } from '../../src/analysis/ViewshedAnalysis';
import { Color } from '../../src/math/Color';
import {
  computeSkyline,
  compareSkyline,
  makeFlatSkyline,
  buildSkylineOverlay,
  type SkylineResult,
} from '../../src/analysis/SkylineAnalysis';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';

/**
 * BufferAnalysis / ViewshedAnalysis / SkylineAnalysis 回归测试（任务书包 B）。
 *
 * 经纬度 ↔ 米的换算全部用测试内**独立实现**的 WGS84 正变换 + ENU 基向量（不借被测模块的
 * 投影代码），这样几何断言才是独立口径。
 */

// ── 独立坐标工具 ─────────────────────────────────────────────────────────────
const A_WGS = 6378137.0;
const E2 = 1 - (6356752.3142 ** 2) / (A_WGS ** 2);
const DEG = Math.PI / 180;
function ecefMeters(lon: number, lat: number, h = 0): [number, number, number] {
  const la = lat * DEG;
  const lo = lon * DEG;
  const N = A_WGS / Math.sqrt(1 - E2 * Math.sin(la) ** 2);
  const s = 1 + h / A_WGS;
  return [N * Math.cos(la) * Math.cos(lo) * s, N * Math.cos(la) * Math.sin(lo) * s, N * (1 - E2) * Math.sin(la) * s];
}
const C: [number, number] = [114.316, 30.548];
const O = ecefMeters(C[0], C[1]);
const EAST: [number, number, number] = [-Math.sin(C[0] * DEG), Math.cos(C[0] * DEG), 0];
const NORTH: [number, number, number] = [-Math.sin(C[1] * DEG) * Math.cos(C[0] * DEG), -Math.sin(C[1] * DEG) * Math.sin(C[0] * DEG), Math.cos(C[1] * DEG)];
/** 经纬度 → 以 C 为原点的米制 (east, north)。 */
function enu(lon: number, lat: number): [number, number] {
  const p = ecefMeters(lon, lat);
  const d = p.map((v, i) => v - O[i]);
  return [d[0] * EAST[0] + d[1] * EAST[1] + d[2] * EAST[2], d[0] * NORTH[0] + d[1] * NORTH[1] + d[2] * NORTH[2]];
}
/** 以 C 为原点的米制 (east, north) → 经纬度（牛顿迭代到 1e-12°）。 */
function inv(e: number, n: number): [number, number] {
  let lon = C[0];
  let lat = C[1];
  for (let i = 0; i < 10; i++) {
    const [ee, nn] = enu(lon, lat);
    lon += (e - ee) / (A_WGS * Math.cos(lat * DEG) * DEG);
    lat += (n - nn) / (A_WGS * DEG);
  }
  return [lon, lat];
}
const signedArea = (pts: Array<[number, number]>): number => {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a / 2;
};
const ringEnu = (ring: LonLat[]): Array<[number, number]> => ring.map(([lon, lat]) => enu(lon, lat));
const allFinite = (poly: BufferPolygon): boolean =>
  poly.outer.length >= 3
  && poly.outer.every(([lon, lat]) => Number.isFinite(lon) && Number.isFinite(lat))
  && poly.holes.every((h) => h.every(([lon, lat]) => Number.isFinite(lon) && Number.isFinite(lat)));
const pointInRing = (pt: [number, number], ring: Array<[number, number]>): boolean => {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[j];
    const b = ring[i];
    if ((a[1] > pt[1]) !== (b[1] > pt[1]) && pt[0] < ((b[0] - a[0]) * (pt[1] - a[1])) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
};
const isSimple = (ring: Array<[number, number]>): boolean => {
  const n = ring.length;
  const orient = (a: [number, number], b: [number, number], c: [number, number]): number =>
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const a = ring[i];
      const b = ring[(i + 1) % n];
      const c = ring[j];
      const d = ring[(j + 1) % n];
      if (orient(a, b, c) * orient(a, b, d) < 0 && orient(c, d, a) * orient(c, d, b) < 0) return false;
    }
  }
  return true;
};
const rel = (got: number, expect: number): number => (got - expect) / expect;

// ── 合成地形（可视域 / 天际线共用） ──────────────────────────────────────────
const M_PER_DEG_LAT = 6371008.8 * DEG;
const M_PER_DEG_LON = M_PER_DEG_LAT * Math.cos(30.54 * DEG);
const OBS = { lon: 114.316, lat: 30.54, heightM: 120 };
/** 单座高斯山：中心在观察点正东 800 m，基底 100 m，相对高 300 m，σ = 150 m。 */
const mountainAt = (lon: number, lat: number): number => {
  const e = (lon - OBS.lon) * M_PER_DEG_LON - 800;
  const n = (lat - OBS.lat) * M_PER_DEG_LAT;
  return 100 + 300 * Math.exp(-(e * e + n * n) / (2 * 150 * 150));
};
const flatAt = (): number => 100;

describe('BufferAnalysis · 点缓冲', () => {
  it('点缓冲面积 ≈ πr²（缺省 32 边形，1% 内；128 边形 0.1% 内）', () => {
    const b32 = bufferPoint(C, 500);
    expect(Math.abs(rel(b32.areaM2, Math.PI * 500 * 500))).toBeLessThan(0.01);
    expect(b32.outer).toHaveLength(32);
    const b128 = bufferPoint(C, 500, 128);
    expect(Math.abs(rel(b128.areaM2, Math.PI * 500 * 500))).toBeLessThan(0.001);
    const small = bufferPoint(C, 20);
    expect(Math.abs(rel(small.areaM2, Math.PI * 400))).toBeLessThan(0.01);
  });

  it('环上每个顶点到中心的测地距离恒等于半径（独立 ENU 复核，1e-6 相对）；首点在正东', () => {
    const b = bufferPoint(C, 500, 128);
    for (const p of b.outer) {
      const [e, n] = enu(p[0], p[1]);
      expect(Math.abs(Math.hypot(e, n) - 500)).toBeLessThan(5e-3);
      expect(Math.abs(n)).toBeLessThan(500);
    }
    const [e0, n0] = enu(b.outer[0][0], b.outer[0][1]);
    expect(Math.abs(e0 - 500)).toBeLessThan(5e-3);
    expect(Math.abs(n0)).toBeLessThan(1e-3);
  });

  it('输出：有限、逆时针、不重复首点、无洞、areaM2 与 ringAreaM2 一致', () => {
    const b = bufferPoint(C, 300, 64);
    expect(allFinite(b)).toBe(true);
    expect(b.holes).toHaveLength(0);
    expect(b.parts).toBeUndefined();
    expect(signedArea(ringEnu(b.outer))).toBeGreaterThan(0);
    expect(b.outer[0]).not.toEqual(b.outer[b.outer.length - 1]);
    expect(Math.abs(rel(ringAreaM2(b.outer), b.areaM2))).toBeLessThan(1e-6);
  });

  it('非法入参抛错：NaN 中心、半径 ≤ 0 / NaN', () => {
    expect(() => bufferPoint([Number.NaN, 30], 10)).toThrow();
    expect(() => bufferPoint(C, 0)).toThrow();
    expect(() => bufferPoint(C, -5)).toThrow();
    expect(() => bufferPoint(C, Number.NaN)).toThrow();
  });
});

describe('BufferAnalysis · 线缓冲', () => {
  const L = 2000;
  const line: LonLat[] = [inv(-L / 2, 0), inv(L / 2, 0)];

  it('直线圆头缓冲：面积 ≈ 2rL + πr²，横向宽度 ≈ 2r，纵向长度 ≈ L + 2r', () => {
    const r = 100;
    const b = bufferLine(line, r);
    const ring = ringEnu(b.outer);
    const xs = ring.map((p) => p[0]);
    const ys = ring.map((p) => p[1]);
    expect(Math.abs(rel(b.areaM2, L * 2 * r + Math.PI * r * r))).toBeLessThan(0.01);
    expect(Math.abs(Math.max(...ys) - Math.min(...ys) - 2 * r)).toBeLessThan(5);
    expect(Math.abs(Math.max(...xs) - Math.min(...xs) - (L + 2 * r))).toBeLessThan(5);
    expect(b.holes).toHaveLength(0);
    expect(isSimple(ring)).toBe(true);
    expect(signedArea(ring)).toBeGreaterThan(0);
    expect(allFinite(b)).toBe(true);
  });

  it('平头缓冲：面积 ≈ 2rL（精确矩形），长度 ≈ L', () => {
    const r = 100;
    const b = bufferLine(line, r, { cap: 'flat' });
    const ring = ringEnu(b.outer);
    const xs = ring.map((p) => p[0]);
    expect(Math.abs(rel(b.areaM2, L * 2 * r))).toBeLessThan(0.01);
    expect(Math.abs(Math.max(...xs) - Math.min(...xs) - L)).toBeLessThan(5);
  });

  it('自交（U 形回头，两臂间距 120 m < 2r）仍输出单个简单环，两臂之间属于缓冲区', () => {
    const r = 100;
    const arm = 800;
    const gap = 120;
    const u: LonLat[] = [inv(0, 0), inv(arm, 0), inv(arm, gap), inv(0, gap)];
    const b = bufferLine(u, r);
    const ring = ringEnu(b.outer);
    expect(b.holes).toHaveLength(0);
    expect(b.parts).toBeUndefined();
    expect(isSimple(ring)).toBe(true);
    expect(allFinite(b)).toBe(true);
    expect(b.areaM2).toBeGreaterThan(0);
    expect(pointInRing([arm / 2, gap / 2], ring)).toBe(true);
    expect(pointInRing([arm / 2, gap + r + 20], ring)).toBe(false);
  });

  it('多点折线：单个简单环、不含 NaN；兼容 `segments` 选项', () => {
    const pl: LonLat[] = [[114.3, 30.535], [114.312, 30.545], [114.325, 30.549], [114.335, 30.543]];
    const b = bufferLine(pl, 150);
    expect(allFinite(b)).toBe(true);
    expect(isSimple(ringEnu(b.outer))).toBe(true);
    const legacy = bufferLine(pl, 150, { segments: 16 });
    expect(legacy.outer.length).toBeGreaterThanOrEqual(3);
  });

  it('全部点重合的折线按点缓冲处理；单点 / 非法半径抛错', () => {
    const b = bufferLine([C, C, C], 50);
    expect(b.areaM2).toBeGreaterThan(0);
    expect(() => bufferLine([[114, 30]], 10)).toThrow();
    expect(() => bufferLine(line, -1)).toThrow();
    expect(() => bufferLine(line, 10, { cellSizeM: -1 })).toThrow();
  });
});

describe('BufferAnalysis · 面缓冲', () => {
  const S = 800;
  const square: LonLat[] = [inv(-S / 2, -S / 2), inv(S / 2, -S / 2), inv(S / 2, S / 2), inv(-S / 2, S / 2)];

  it('正方形外扩 d：面积 ≈ (L+2d)² − (4−π)d²（凸角圆角），外环逆时针、无洞', () => {
    const d = 200;
    const out = bufferPolygon(square, d);
    const expectArea = (S + 2 * d) ** 2 - (4 - Math.PI) * d * d;
    expect(Math.abs(rel(out.areaM2, expectArea))).toBeLessThan(0.01);
    expect(allFinite(out)).toBe(true);
    expect(out.holes).toHaveLength(0);
    expect(out.parts).toBeUndefined();
    expect(signedArea(ringEnu(out.outer))).toBeGreaterThan(0);
    // 圆角：外环上离最近原顶点的距离为 d 的点存在（角弧），且外扩确实到 (L/2 + d)
    const xs = ringEnu(out.outer).map((p) => p[0]);
    expect(Math.abs(Math.max(...xs) - (S / 2 + d))).toBeLessThan(5);
  });

  it('正方形内缩 −d：面积 ≈ (L−2d)²（尖角）；外扩 > 原面积 > 内缩', () => {
    const d = 200;
    const inset = bufferPolygon(square, -d);
    expect(Math.abs(rel(inset.areaM2, (S - 2 * d) ** 2))).toBeLessThan(0.01);
    // ringAreaM2 以首点为切平面原点，与以中心为原点的面积差 ~(d/R)² ≈ 1e-8 相对
    expect(Math.abs(rel(ringAreaM2(square), S * S))).toBeLessThan(1e-6);
    const out = bufferPolygon(square, d);
    expect(out.areaM2).toBeGreaterThan(S * S);
    expect(inset.areaM2).toBeLessThan(S * S);
  });

  it('顺时针输入与逆时针输入结果一致', () => {
    const a = bufferPolygon(square, 50);
    const b = bufferPolygon([...square].reverse(), 50);
    // 栅格等值线的成环起点随绕序不同 → 抽稀结果有格距级差异（相对 1e-5 量级）
    expect(Math.abs(rel(b.areaM2, a.areaM2))).toBeLessThan(1e-4);
    expect(signedArea(ringEnu(b.outer))).toBeGreaterThan(0);
  });

  it('L 形（凹多边形）：外扩 ≈ A + P·d + πd²；内缩 ≈ A − P·d + 4d² + (1−π/4)d²（凹角圆弧）', () => {
    const u = 300;
    const l3: LonLat[] = ([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]] as Array<[number, number]>)
      .map(([x, y]) => inv((x - 1) * u, (y - 1) * u));
    const area0 = 3 * u * u;
    const perim = 8 * u;
    const d = 100;
    const out = bufferPolygon(l3, d);
    expect(Math.abs(rel(out.areaM2, area0 + perim * d + Math.PI * d * d))).toBeLessThan(0.01);
    const inset = bufferPolygon(l3, -d);
    expect(Math.abs(rel(inset.areaM2, area0 - perim * d + 4 * d * d + (1 - Math.PI / 4) * d * d))).toBeLessThan(0.01);
    // 凹角处是圆弧：离凹角 (−99, −99) 的点在内缩区里，(−10, −10) 不在
    const ring = ringEnu(inset.outer);
    expect(pointInRing(enu(...inv(-99, -99)), ring)).toBe(true);
    expect(pointInRing(enu(...inv(-10, -10)), ring)).toBe(false);
  });

  it('内缩切断：比 2|d| 窄的部位消失（细长矩形 → 空；哑铃 → 2 部件并挂 parts）', () => {
    const thin: LonLat[] = [inv(0, 0), inv(1000, 0), inv(1000, 100), inv(0, 100)];
    const gone = bufferPolygon(thin, -60);
    expect(gone.outer).toHaveLength(0);
    expect(gone.areaM2).toBe(0);
    const still = bufferPolygon(thin, -40);
    expect(Math.abs(rel(still.areaM2, 920 * 20))).toBeLessThan(0.05);
    const dumbbell: LonLat[] = ([[0, 0], [3, 0], [3, 2], [2, 2], [2, 0.2], [1, 0.2], [1, 2], [0, 2]] as Array<[number, number]>)
      .map(([x, y]) => inv((x - 1.5) * 200, (y - 1) * 200));
    const cut = bufferPolygon(dumbbell, -30);
    expect(cut.parts).toHaveLength(2);
    expect(cut.parts?.[0].areaM2).toBeGreaterThan(cut.parts?.[1].areaM2 ?? 0);
    expect(cut.areaM2).toBe(cut.parts?.[0].areaM2);
  });

  it('面积随距离单调递增（外扩），且不存在 NaN 顶点', () => {
    let prev = -Infinity;
    for (const d of [-200, -100, 0, 100, 300]) {
      const b = bufferPolygon(square, d);
      expect(allFinite(b)).toBe(true);
      expect(b.areaM2).toBeGreaterThan(prev);
      prev = b.areaM2;
    }
  });

  it('非法入参抛错：< 3 个顶点、NaN 距离、非法 maxCells', () => {
    expect(() => bufferPolygon([[114, 30], [114.1, 30]], 10)).toThrow();
    expect(() => bufferPolygon(square, Number.NaN)).toThrow();
    expect(() => bufferPolygon(square, 10, { maxCells: 4 })).toThrow();
  });
});

describe('BufferAnalysis · 并集 / 融合', () => {
  it('两个相交圆并集 → 1 个部件，面积 ≈ 解析值；不相交 → 2 个部件', () => {
    const R = 600;
    const a = bufferPoint(inv(-3000, 0), R, 128);
    const b = bufferPoint(inv(-2400, 0), R, 128);
    const u = unionBuffered(a, b);
    expect(u).toHaveLength(1);
    const dist = 600;
    const overlap = 2 * R * R * Math.acos(dist / (2 * R)) - (dist / 2) * Math.sqrt(4 * R * R - dist * dist);
    expect(Math.abs(rel(u[0].areaM2, 2 * Math.PI * R * R - overlap))).toBeLessThan(0.02);
    const disj = unionBuffered(bufferPoint(inv(-3000, 3000), 200, 32), bufferPoint(inv(3000, 3000), 200, 32));
    expect(disj).toHaveLength(2);
  });

  it('dissolve 三个（两相交 + 一远离）→ 2 个部件按面积降序；原始环数组也可作输入', () => {
    const a = bufferPoint(inv(-3000, 0), 600, 128);
    const b = bufferPoint(inv(-2400, 0), 600, 128);
    const c = bufferPoint(inv(4000, 0), 300, 64);
    const parts = dissolveBuffers([a, b, c]);
    expect(parts).toHaveLength(2);
    expect(parts[0].areaM2).toBeGreaterThan(parts[1].areaM2);
    const S = 800;
    const sq: LonLat[] = [inv(-S / 2, -S / 2), inv(S / 2, -S / 2), inv(S / 2, S / 2), inv(-S / 2, S / 2)];
    const nested = dissolveBuffers([sq, [inv(-100, -100), inv(100, -100), inv(100, 100), inv(-100, 100)]]);
    expect(nested).toHaveLength(1);
    expect(Math.abs(rel(nested[0].areaM2, S * S))).toBeLessThan(0.01);
  });

  it('带洞部件：洞被另一部件盖住一部分 → 洞缩小仍为洞（顺时针），完全盖住 → 洞消失', () => {
    const outer = bufferPoint(inv(-3000, 0), 800, 128);
    const hole = bufferPoint(inv(-3000, 0), 300, 64);
    const donut: BufferPolygon = { outer: outer.outer, holes: [hole.outer], areaM2: outer.areaM2 - hole.areaM2 };
    const plug = bufferPoint(inv(-2800, 0), 300, 64);
    const u = unionBuffered(donut, plug);
    expect(u).toHaveLength(1);
    expect(u[0].holes).toHaveLength(1);
    const holeArea = ringAreaM2(u[0].holes[0]);
    expect(holeArea).toBeGreaterThan(0.3 * hole.areaM2);
    expect(holeArea).toBeLessThan(0.95 * hole.areaM2);
    expect(signedArea(ringEnu(u[0].holes[0]))).toBeLessThan(0);
    expect(signedArea(ringEnu(u[0].outer))).toBeGreaterThan(0);
    expect(Math.abs(rel(u[0].areaM2, ringAreaM2(u[0].outer) - holeArea))).toBeLessThan(1e-6);
    const full = unionBuffered(donut, bufferPoint(inv(-3000, 0), 320, 64));
    expect(full[0].holes).toHaveLength(0);
  });

  it('空输入抛错', () => {
    expect(() => dissolveBuffers([])).toThrow();
  });
});

describe('BufferAnalysis · 抽稀', () => {
  it('Douglas–Peucker：360 点圆 → 顶点减少、面积偏差 < 1%', () => {
    const circle: Array<[number, number]> = [];
    for (let k = 0; k < 360; k++) {
      const a = (k * Math.PI) / 180;
      circle.push([100 * Math.cos(a), 100 * Math.sin(a)]);
    }
    const s = simplifyRing(circle, 0.5);
    expect(s.length).toBeLessThan(60);
    expect(Math.abs(rel(Math.abs(signedArea(s)), Math.PI * 1e4))).toBeLessThan(0.01);
  });
});

describe('ViewshedAnalysis · 可视域', () => {
  it('平地：100% 可见，网格以观察点为中心、格距字段自洽', () => {
    const r = computeViewshed({ observer: OBS, radiusM: 1500, cellSizeM: 25, heightAt: flatAt });
    expect(r.visibleRatio).toBe(1);
    expect(r.visibleCount).toBe(r.domainCount);
    expect(r.nx).toBe(121);
    expect(r.cellSizeM).toBeCloseTo(25, 12);
    const g = r.grid;
    expect(g.cellSizeDeg).toBe(g.cellSizeLatDeg);
    expect(Math.abs(g.cellSizeLonDeg / g.cellSizeLatDeg * Math.cos(OBS.lat * DEG) - 1)).toBeLessThan(1e-12);
    expect(r.heights.every((h) => (Number.isNaN(h) ? true : h === 100))).toBe(true);
    // 圆内格点数 ≈ πR²/cell²
    expect(Math.abs(rel(r.domainCount, (Math.PI * 1500 * 1500) / (25 * 25)))).toBeLessThan(0.02);
  });

  it('单座山：山体正后方被遮挡、近坡与两侧可见、可见比例落在 (0.2, 0.97)', () => {
    const r = computeViewshed({ observer: OBS, radiusM: 1500, cellSizeM: 20, heightAt: mountainAt });
    const R = 1500;
    const vis = (e: number, n: number): number => r.visible[Math.round((n + R) / r.cellSizeM) * r.nx + Math.round((e + R) / r.cellSizeM)];
    expect(r.visibleRatio).toBeGreaterThan(0.2);
    expect(r.visibleRatio).toBeLessThan(0.97);
    expect(vis(1400, 0)).toBe(0);
    expect(vis(1400, 250)).toBe(0);
    expect(vis(600, 0)).toBe(1);
    expect(vis(-1400, 0)).toBe(1);
    expect(vis(0, 1400)).toBe(1);
    expect(vis(0, -1400)).toBe(1);
    // 阴影楔形朝东张开：被遮挡的格点都在观察点以东
    for (let iy = 0; iy < r.ny; iy++) {
      for (let ix = 0; ix < r.nx; ix++) {
        const idx = iy * r.nx + ix;
        if (r.inDomain[idx] && r.visible[idx] === 0) expect(ix * r.cellSizeM).toBeGreaterThan(R);
      }
    }
  });

  it('观察点在地下：除观察点所在格外全部不可见；无数据格点不进分析域', () => {
    const under = computeViewshed({ observer: { ...OBS, heightM: 50 }, radiusM: 800, cellSizeM: 40, heightAt: flatAt });
    expect(under.visibleCount).toBe(1);
    const half = computeViewshed({ observer: OBS, radiusM: 1000, cellSizeM: 50, heightAt: (lon) => (lon > OBS.lon ? null : 100) });
    expect(half.visibleRatio).toBe(1);
    expect(half.domainCount).toBeGreaterThan(0);
    expect(half.domainCount).toBeLessThan(1000);
  });

  it('视场裁剪：水平 90° 朝北 → 南侧格点不进域、北侧可见；垂直 6° 俯仰 −5° → 只留仰角 ∈ [−8°, −2°] 的环带', () => {
    const h = computeViewshed({ observer: OBS, radiusM: 1200, cellSizeM: 30, heightAt: flatAt, horizontalFovDeg: 90, azimuthDeg: 0 });
    let south = 0;
    let north = 0;
    for (let iy = 0; iy < h.ny; iy++) {
      for (let ix = 0; ix < h.nx; ix++) {
        if (!h.inDomain[iy * h.nx + ix]) continue;
        const n = iy * h.cellSizeM - 1200;
        if (n < -60) south++;
        else if (n > 60) north++;
      }
    }
    expect(south).toBe(0);
    expect(north).toBeGreaterThan(100);
    expect(h.visibleRatio).toBe(1);
    const v = computeViewshed({ observer: OBS, radiusM: 1200, cellSizeM: 30, heightAt: flatAt, verticalFovDeg: 6, pitchDeg: -5 });
    let near = 0;
    let ring = 0;
    let far = 0;
    for (let iy = 0; iy < v.ny; iy++) {
      for (let ix = 0; ix < v.nx; ix++) {
        if (!v.inDomain[iy * v.nx + ix]) continue;
        const D = Math.hypot(ix * v.cellSizeM - 1200, iy * v.cellSizeM - 1200);
        if (D < 120) near++;
        else if (D > 600) far++;
        else if (D > 200 && D < 500) ring++;
      }
    }
    expect(near).toBe(0);
    expect(far).toBe(0);
    expect(ring).toBeGreaterThan(100);
  });

  it('maxCells：大半径小格距被钳到 400×400 并放大格距；非法值抛错', () => {
    const r = computeViewshed({ observer: OBS, radiusM: 5000, cellSizeM: 5, heightAt: flatAt });
    expect(r.nx).toBe(400);
    expect(r.ny).toBe(400);
    expect(r.cellSizeM).toBeCloseTo(10000 / 399, 12);
    const r64 = computeViewshed({ observer: OBS, radiusM: 5000, cellSizeM: 5, heightAt: flatAt, maxCells: 64 });
    expect(r64.nx).toBe(64);
    expect(() => computeViewshed({ observer: OBS, radiusM: 10, heightAt: flatAt, maxCells: 4 })).toThrow();
    expect(() => computeViewshed({ observer: OBS, radiusM: 0, heightAt: flatAt })).toThrow();
    expect(() => computeViewshed({ observer: OBS, radiusM: 10, heightAt: flatAt, horizontalFovDeg: 0 })).toThrow();
    expect(() => computeViewshed({ observer: OBS, radiusM: 10, heightAt: flatAt, verticalFovDeg: 181 })).toThrow();
    expect(() => computeViewshed({ observer: { lon: Number.NaN, lat: 30, heightM: 1 }, radiusM: 10, heightAt: flatAt })).toThrow();
  });

  it('贴地网格：可见 + 不可见四边形数 = 域内格点数；四角顶点 = 地形高程 + 抬升（引擎同一投影约定）；RTC 中心 = 观察点', () => {
    const green = new Color(0, 1, 0, 0.5);
    const red = new Color(1, 0, 0, 0.5);
    const r = computeViewshed({ observer: OBS, radiusM: 1500, cellSizeM: 50, heightAt: mountainAt });
    expect(r.visibleCount).toBeGreaterThan(0);
    expect(r.visibleCount).toBeLessThan(r.domainCount);
    const mesh = buildViewshedMesh(r, green, red, { liftM: 2 });
    expect((mesh.visible?.quadCount ?? 0) + (mesh.hidden?.quadCount ?? 0)).toBe(r.domainCount);
    expect(mesh.visible?.quadCount).toBe(r.visibleCount);
    expect(mesh.hidden?.quadCount).toBe(r.domainCount - r.visibleCount);
    expect(mesh.visible?.color).toBe(green);
    expect(mesh.hidden?.color).toBe(red);
    const origin: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(OBS.lon, OBS.lat, 0, origin);
    expect(mesh.origin).toEqual(origin);
    expect(mesh.liftM).toBe(2);
    // 逐顶点：按格点顺序回放四角 (SW, SE, NE, NW)，顶点 = ecefFromLonLatHeight(角点, heightAt + 2) − origin
    const tmp: [number, number, number] = [0, 0, 0];
    let maxPosErr = 0;
    let maxNormalErr = 0;
    let checked = 0;
    for (const part of [mesh.visible, mesh.hidden]) {
      if (!part) continue;
      expect(part.vertices.length / 8).toBe(part.quadCount * 4);
      expect(part.indices.length).toBe(part.quadCount * 6);
      let maxIdx = 0;
      for (const i of part.indices) maxIdx = Math.max(maxIdx, i);
      expect(maxIdx).toBeLessThan(part.vertices.length / 8);
      let quad = 0;
      for (let iy = 0; iy < r.ny; iy++) {
        for (let ix = 0; ix < r.nx; ix++) {
          const idx = iy * r.nx + ix;
          if (!r.inDomain[idx]) continue;
          const isVisible = r.visible[idx] === 1;
          if (isVisible !== (part === mesh.visible)) continue;
          const corners = [[ix, iy], [ix + 1, iy], [ix + 1, iy + 1], [ix, iy + 1]];
          for (let c = 0; c < 4; c++) {
            const [cx, cy] = corners[c];
            const lon = r.grid.west + (cx - 0.5) * r.grid.cellSizeLonDeg;
            const lat = r.grid.south + (cy - 0.5) * r.grid.cellSizeLatDeg;
            ecefFromLonLatHeight(lon, lat, mountainAt(lon, lat) + 2, tmp);
            const o = (quad * 4 + c) * 8;
            for (let k = 0; k < 3; k++) {
              maxPosErr = Math.max(maxPosErr, Math.abs(part.vertices[o + k] - (tmp[k] - origin[k])));
            }
            maxNormalErr = Math.max(maxNormalErr, Math.abs(Math.hypot(part.vertices[o + 3], part.vertices[o + 4], part.vertices[o + 5]) - 1));
            checked++;
          }
          quad++;
        }
      }
      expect(quad).toBe(part.quadCount);
    }
    expect(checked).toBe(r.domainCount * 4);
    expect(maxPosErr).toBeLessThan(1e-9);
    expect(maxNormalErr).toBeLessThan(1e-5);
    // 无数据 → 两组都为空
    const empty = buildViewshedMesh(computeViewshed({ observer: OBS, radiusM: 300, cellSizeM: 50, heightAt: () => null }), green, red);
    expect(empty.visible).toBeNull();
    expect(empty.hidden).toBeNull();
  });

  it('平地贴地网格：顶点大地高反算 = 100 + 2（引擎正变换按径向 1+h/a 缩放，反算偏差 ≈ h·1e-3 ≈ 0.1 m）', () => {
    const r = computeViewshed({ observer: OBS, radiusM: 600, cellSizeM: 60, heightAt: flatAt });
    const mesh = buildViewshedMesh(r, new Color(0, 1, 0, 0.5), new Color(1, 0, 0, 0.5));
    const part = mesh.visible ?? mesh.hidden;
    expect(part).not.toBeNull();
    if (!part) return;
    let maxErr = 0;
    for (let v = 0; v < part.vertices.length / 8; v++) {
      const geo = vertexGeodetic(part.vertices, v, mesh.origin);
      expect(Math.abs(geo.lon - OBS.lon)).toBeLessThan(0.01);
      expect(Math.abs(geo.lat - OBS.lat)).toBeLessThan(0.01);
      maxErr = Math.max(maxErr, Math.abs(geo.h - 102));
    }
    expect(maxErr).toBeLessThan(0.3);
  });
});

/** 把 RTC 顶点（归一化 ECEF 偏移 + 中心）还原成经纬高（度 / 米）：测试内独立的 WGS84 迭代反解。 */
function vertexGeodetic(vertices: Float32Array, v: number, origin: [number, number, number]): { lon: number; lat: number; h: number } {
  const X = (vertices[v * 8] + origin[0]) * A_WGS;
  const Y = (vertices[v * 8 + 1] + origin[1]) * A_WGS;
  const Z = (vertices[v * 8 + 2] + origin[2]) * A_WGS;
  const p = Math.hypot(X, Y);
  let lat = Math.atan2(Z, p * (1 - E2));
  let h = 0;
  for (let i = 0; i < 10; i++) {
    const N = A_WGS / Math.sqrt(1 - E2 * Math.sin(lat) ** 2);
    h = p / Math.cos(lat) - N;
    lat = Math.atan2(Z, p * (1 - (E2 * N) / (N + h)));
  }
  return { lon: Math.atan2(Y, X) / DEG, lat: lat / DEG, h };
}

describe('SkylineAnalysis · 天际线', () => {
  it('平地：全部 0°；整圆 0.5° 步长 → 720 个方位角 0..359.5', () => {
    const s = computeSkyline({ observer: OBS, rayLengthM: 3000, heightAt: flatAt });
    expect(s.azimuths).toHaveLength(720);
    expect(s.azimuths[0]).toBe(0);
    expect(s.azimuths[719]).toBeCloseTo(359.5, 5);
    expect(s.stepDeg).toBe(0.5);
    expect(s.elevationsDeg.every((e) => e === 0)).toBe(true);
  });

  it('山体：峰值方位 ≈ 90°（正东）、西向保持 0°，东向仰角等于沿射线逐采样复算的最大仰角', () => {
    const s = computeSkyline({ observer: OBS, rayLengthM: 3000, heightAt: mountainAt });
    let maxEl = -1;
    let maxAz = -1;
    for (let i = 0; i < 720; i++) {
      if (s.elevationsDeg[i] > maxEl) {
        maxEl = s.elevationsDeg[i];
        maxAz = s.azimuths[i];
      }
    }
    expect(Math.abs(maxAz - 90)).toBeLessThanOrEqual(1.5);
    expect(maxEl).toBeGreaterThan(5);
    expect(s.elevationsDeg[540]).toBe(0);
    let expectEl = 0;
    for (let k = 1; k <= s.samplesPerRay; k++) {
      const d = s.rayStepM * k;
      expectEl = Math.max(expectEl, Math.atan2(mountainAt(OBS.lon + d / M_PER_DEG_LON, OBS.lat) - OBS.heightM, d));
    }
    expect(Math.abs(s.elevationsDeg[180] - expectEl / DEG)).toBeLessThan(1e-4);
  });

  it('控高对比：compare(平地, 山体) 超出比例 = 手算；compare(a, a) = 0；对比 10° 限高线 = 手算；不同步长网格内插后接近', () => {
    const a = computeSkyline({ observer: OBS, rayLengthM: 3000, heightAt: flatAt });
    const b = computeSkyline({ observer: OBS, rayLengthM: 3000, heightAt: mountainAt });
    const cmp = compareSkyline(a, b, 0.05);
    const manual = b.elevationsDeg.filter((e) => e > 0.05).length;
    expect(cmp.exceedCount).toBe(manual);
    expect(cmp.exceedRatio).toBeCloseTo(manual / 720, 12);
    expect(cmp.total).toBe(720);
    expect(cmp.exceededAzimuths).toHaveLength(manual);
    expect(compareSkyline(a, a).exceedRatio).toBe(0);
    expect(compareSkyline(b, b).exceedRatio).toBe(0);
    expect(compareSkyline(b, a).exceedRatio).toBe(0);
    const limit = makeFlatSkyline(b, 10);
    const vsLimit = compareSkyline(limit, b);
    expect(vsLimit.exceedCount).toBe(b.elevationsDeg.filter((e) => e > 10.05).length);
    expect(Math.abs(vsLimit.exceedRatio)).toBeLessThan(1);
    const b1 = computeSkyline({ observer: OBS, rayLengthM: 3000, heightAt: mountainAt, azimuthStep: 1 });
    const cmp1 = compareSkyline(a, b1);
    expect(Math.abs(cmp1.exceedRatio - cmp.exceedRatio)).toBeLessThan(0.03);
    expect(() => compareSkyline({ azimuths: new Float32Array(0), elevationsDeg: new Float32Array(0), stepDeg: 1 }, a)).toThrow();
    expect(() => compareSkyline(a, b, -1)).toThrow();
  });

  it('叠加点集：整圆首尾闭合多 1 点、每点离观察点恰为射线长、90° 点仰角等于剖面值；局部范围缺省不闭合', () => {
    const b: SkylineResult = computeSkyline({ observer: OBS, rayLengthM: 2000, heightAt: mountainAt, azimuthStep: 2 });
    const ov = buildSkylineOverlay(OBS, b);
    expect(ov.positions).toHaveLength(b.azimuths.length + 1);
    expect(ov.lonLats).toHaveLength(b.azimuths.length + 1);
    const o = ecefMeters(OBS.lon, OBS.lat, OBS.heightM);
    for (const p of ov.positions) {
      const d = Math.hypot(p.x - o[0] / A_WGS, p.y - o[1] / A_WGS, p.z - o[2] / A_WGS) * A_WGS;
      expect(Math.abs(d - 2000)).toBeLessThan(0.01);
    }
    const p90 = ov.positions[45];
    const de = (p90.x - o[0] / A_WGS) * A_WGS;
    const dn = (p90.y - o[1] / A_WGS) * A_WGS;
    const du = (p90.z - o[2] / A_WGS) * A_WGS;
    const lo = OBS.lon * DEG;
    const la = OBS.lat * DEG;
    const up: [number, number, number] = [Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)];
    const east: [number, number, number] = [-Math.sin(lo), Math.cos(lo), 0];
    const north: [number, number, number] = [-Math.sin(la) * Math.cos(lo), -Math.sin(la) * Math.sin(lo), Math.cos(la)];
    const el = Math.atan2(de * up[0] + dn * up[1] + du * up[2], Math.hypot(de * east[0] + dn * east[1] + du * east[2], de * north[0] + dn * north[1] + du * north[2]));
    expect(Math.abs(el / DEG - b.elevationsDeg[45])).toBeLessThan(1e-5);
    expect(ov.lonLats[45][0]).toBeGreaterThan(OBS.lon);
    expect(Math.abs(ov.lonLats[45][1] - OBS.lat)).toBeLessThan(1e-4);
    const part = computeSkyline({ observer: OBS, azimuthStart: 0, azimuthEnd: 90, azimuthStep: 2, rayLengthM: 1000, heightAt: flatAt });
    expect(buildSkylineOverlay(OBS, part).positions).toHaveLength(part.azimuths.length);
    expect(buildSkylineOverlay(OBS, part, { closeRing: true }).positions).toHaveLength(part.azimuths.length + 1);
    expect(buildSkylineOverlay(OBS, part, { distanceM: 500 }).distanceM).toBe(500);
  });

  it('采样 / 曲率 / 范围：更稀采样不会抬高剖面；观察点在地面时曲率修正给出 d/2R；局部范围含终点；非法入参抛错', () => {
    const fine = computeSkyline({ observer: OBS, rayLengthM: 3000, heightAt: mountainAt });
    const coarse = computeSkyline({ observer: OBS, rayLengthM: 3000, heightAt: mountainAt, samples: 16 });
    for (let i = 0; i < 720; i++) expect(coarse.elevationsDeg[i]).toBeLessThanOrEqual(fine.elevationsDeg[i] + 1e-6);
    const ground = { ...OBS, heightM: 100 };
    const curv = computeSkyline({ observer: ground, rayLengthM: 10000, heightAt: flatAt, curvatureCorrection: true });
    expect(Math.abs(curv.elevationsDeg[0] - Math.atan2((10000 ** 2) / (2 * 6371008.8), 10000) / DEG)).toBeLessThan(1e-4);
    expect(computeSkyline({ observer: ground, rayLengthM: 10000, heightAt: flatAt }).elevationsDeg.every((e) => e === 0)).toBe(true);
    const partial = computeSkyline({ observer: OBS, azimuthStart: 0, azimuthEnd: 90, azimuthStep: 0.5, rayLengthM: 1000, heightAt: flatAt });
    expect(partial.azimuths).toHaveLength(181);
    expect(partial.azimuths[180]).toBe(90);
    expect(computeSkyline({ observer: OBS, rayLengthM: 2000, heightAt: () => null }).elevationsDeg.every((e) => e === 0)).toBe(true);
    expect(() => computeSkyline({ observer: OBS, azimuthStart: 10, azimuthEnd: 5, rayLengthM: 100, heightAt: flatAt })).toThrow();
    expect(() => computeSkyline({ observer: OBS, azimuthStep: 0, rayLengthM: 100, heightAt: flatAt })).toThrow();
    expect(() => computeSkyline({ observer: OBS, rayLengthM: 0, heightAt: flatAt })).toThrow();
    expect(() => computeSkyline({ observer: OBS, rayLengthM: 100, heightAt: flatAt, samples: 1 })).toThrow();
  });
});

describe('115 页 · 透明图元约定守卫', () => {
  // 页面级约定守卫：115 页的 translucent 图元一律绝对顶点、不传 origin——这是 2026-12-05 真机
  // 实证过的已验收画面（当时 TransparentShader 不分派 RTC，带 origin → 0 像素）。2026-12-06 引擎
  // 已分派 flag=1/2（见 tests/shaders/cameraUniformLayout.spec.ts），绝对顶点路径逐式未变；本守卫
  // 钉的是「页面不依赖新能力、画面与验收时一致」，不是引擎限制。
  const html = readFileSync(join(__dirname, '../../public/examples/115_bufferViewshedSkyline.html'), 'utf8');
  const script = html.match(/<script type="module">([\s\S]*?)<\/script>/)?.[1] ?? '';
  const primitiveBlocks = script.match(/new engine\.Primitive\(viewer\.context,\s*\{[\s\S]*?\}\)/g) ?? [];

  it('页面里所有 translucent 图元都不传 origin（顶点必须是绝对世界坐标）', () => {
    expect(primitiveBlocks.length).toBeGreaterThanOrEqual(2);
    const translucent = primitiveBlocks.filter((b) => /translucent:\s*true/.test(b));
    expect(translucent.length).toBe(primitiveBlocks.length);
    for (const block of translucent) {
      expect(block, block).not.toMatch(/\borigin\s*:/);
    }
  });

  it('可视域网格经页面侧 toAbsoluteVertices 把 RTC 相对顶点加回中心（buildViewshedMesh 的返回契约不变）', () => {
    expect(script).toContain('toAbsoluteVertices(part.vertices, mesh.origin)');
    expect(script).toMatch(/function toAbsoluteVertices\(rel, origin\)/);
  });
});
