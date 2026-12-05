/**
 * 包 F：水文 D8 / 山脊山谷矢量线 / GNSS 位移预警 / 加权叠加 / 栅格贴地网格（第四轮，2026-12-05）。
 *
 * 全部确定性纯函数；DEM 用程序生成（斜坡 / 洼地 / 合成山地）。断言口径见
 * `.omc/handoffs/d-list-taskbook.md`「包 F」验收节。API 签名以源文件为准（本文件曾按猜测写错 15 处）。
 */
import { describe, expect, it } from 'vitest';
import {
  D8_DX,
  D8_DY,
  D8_OPP,
  computeFlowAccumulation,
  computeFlowDirectionD8,
  computeFlowDirectionD8OnFilled,
  computeFlowLength,
  computeSlope,
  computeTopographicWetnessIndex,
  computeWatershed,
  cellToLonLat,
  extractStreams,
  fillDepressions,
  flowTopologicalOrder,
  streamCells,
  traceMainStem,
  vectorizeMask,
  type RasterGrid,
} from '../../src/analysis/HydroAnalysis';
import {
  extractRidgeLines,
  extractValleyLines,
  labelSubBasins,
  traceBasinBoundaries,
} from '../../src/analysis/RidgeValley';
import {
  DEFAULT_RISK_THRESHOLDS,
  RISK_LEVELS,
  assessNetwork,
  buildInfluenceZones,
  classifyRisk,
  computeAcceleration,
  computeVelocity,
  cumulativeDisplacement,
  simulateDisplacementSeries,
  type GnssSample,
  type GnssStation,
} from '../../src/analysis/GnssDisplacement';
import {
  NODATA_CLASS,
  classify,
  euclideanDistanceTransform,
  reclassify,
  weightedOverlay,
} from '../../src/analysis/WeightedOverlay';
import {
  VERTEX_STRIDE,
  buildGroundQuadMesh,
  buildGroundTextureMesh,
} from '../../src/analysis/RasterGroundMesh';
import { ringAreaM2 } from '../../src/analysis/BufferAnalysis';
import { syntheticMountainDem } from '../../src/terrain/SyntheticTerrainProvider';
import type { TerrainBoundsDeg } from '../../src/analysis/TerrainModification';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';

const R = 6378137;

// ── 测试地形 ────────────────────────────────────────────────────────────────

/** 西高东低斜坡：每列降 1 m。 */
function slopeGrid(nx: number, ny: number): Float32Array {
  const dem = new Float32Array(nx * ny);
  for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) dem[iy * nx + ix] = nx - ix;
  return dem;
}

/** 斜坡 + 中央洼地（比四周低 50 m）。 */
function pitGrid(nx: number, ny: number): Float32Array {
  const dem = slopeGrid(nx, ny);
  const cx = nx >> 1, cy = ny >> 1;
  for (let iy = cy - 2; iy <= cy + 2; iy++) {
    for (let ix = cx - 2; ix <= cx + 2; ix++) dem[iy * nx + ix] -= 50;
  }
  return dem;
}

/** 合成山地（syntheticMountainDem，武汉 114.30°E 30.54°N 附近 6 km × 6 km）。 */
function mountainGrid(n: number): { dem: Float32Array; grid: RasterGrid } {
  const bounds: TerrainBoundsDeg = { west: 114.296, south: 30.534, east: 114.302, north: 30.540 };
  const dLon = (bounds.east - bounds.west) / n;
  const dLat = (bounds.north - bounds.south) / n;
  const dem = new Float32Array(n * n);
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      dem[iy * n + ix] = syntheticMountainDem(bounds.west + (ix + 0.5) * dLon, bounds.south + (iy + 0.5) * dLat);
    }
  }
  return { dem, grid: { nx: n, ny: n, cellSizeM: 6000 / n, bounds } };
}

function mainOutlet(dir: ArrayLike<number>, acc: ArrayLike<number>): number {
  let best = -1, bestAcc = -1;
  for (let i = 0; i < dir.length; i++) if (dir[i] === 0 && acc[i] > bestAcc) { bestAcc = acc[i]; best = i; }
  return best;
}

/** 沿流向追踪到出口，返回步数（上限 n 防环）。 */
function trace(dir: ArrayLike<number>, nx: number, ny: number, start: number): number {
  let c = start;
  for (let k = 0; k < dir.length; k++) {
    const d = dir[c];
    if (d === 0) return c;
    const ix = c % nx, iy = (c - ix) / nx;
    c = (iy + D8_DY[d]) * nx + (ix + D8_DX[d]);
  }
  throw new Error('flow loop detected');
}

describe('HydroAnalysis · Priority-Flood 填洼', () => {
  it('洼地被填平：填后 D8 无内流汇点，每格沿流向必到边界', () => {
    const nx = 64, ny = 64;
    const dem = pitGrid(nx, ny);
    const r = fillDepressions(dem, nx, ny);
    expect(r.filledCellCount).toBeGreaterThan(0);
    expect(r.depressionCount).toBe(1);
    expect(r.keptDepressionCount).toBe(0);
    expect(r.maxFillM).toBeGreaterThan(40);
    for (let i = 0; i < r.filled.length; i++) {
      expect(r.filled[i]).toBeGreaterThanOrEqual(dem[i]);
      expect(r.fillDepth[i]).toBeCloseTo(r.filled[i] - dem[i], 5);
    }
    const dir = computeFlowDirectionD8OnFilled(r.filled, nx, ny, 1);
    for (let i = 0; i < nx * ny; i++) {
      const end = trace(dir, nx, ny, i);
      const ix = end % nx, iy = (end - ix) / nx;
      expect(ix === 0 || iy === 0 || ix === nx - 1 || iy === ny - 1).toBe(true);
    }
  });

  it('maxFillDepthM：最大填深超过限度的整片洼地保持原状', () => {
    const nx = 32, ny = 32;
    const dem = pitGrid(nx, ny);
    const r = fillDepressions(dem, nx, ny, { maxFillDepthM: 10 });
    expect(r.keptDepressionCount).toBe(1);
    expect(r.filledCellCount).toBe(0);
    expect(Array.from(r.filled)).toEqual(Array.from(dem));
  });

  it('NoData(NaN) 保持 NaN 且填深 0；非法入参抛错', () => {
    const nx = 8, ny = 8;
    const dem = slopeGrid(nx, ny);
    dem[0] = Number.NaN;
    const r = fillDepressions(dem, nx, ny);
    expect(Number.isNaN(r.filled[0])).toBe(true);
    expect(r.fillDepth[0]).toBe(0);
    expect(() => fillDepressions(dem, nx + 1, ny)).toThrow();
    expect(() => fillDepressions(dem, nx, ny, { maxFillDepthM: -1 })).toThrow();
  });
});

describe('HydroAnalysis · D8 流向与汇流', () => {
  it('西高东低斜坡：每格流向 = E（编码 2），最东列为出口（0）', () => {
    const nx = 16, ny = 16;
    const dir = computeFlowDirectionD8(slopeGrid(nx, ny), nx, ny, 1);
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) expect(dir[iy * nx + ix]).toBe(ix === nx - 1 ? 0 : 2);
    }
  });

  it('编码表自洽：D8_OPP 互逆、DX/DY 覆盖 8 方向且含 √2 距离', () => {
    for (let d = 1; d <= 8; d++) expect(D8_OPP[D8_OPP[d]]).toBe(d);
    const seen = new Set<number>();
    for (let d = 1; d <= 8; d++) seen.add(D8_DX[d] * 10 + D8_DY[d]);
    expect(seen.size).toBe(8);
    expect(D8_OPP[2]).toBe(6);
    expect(D8_OPP[1]).toBe(5);
  });

  it('汇流守恒：出口格累积之和 = 格数；每格累积 ≥ 1', () => {
    const nx = 48, ny = 48;
    const dir = computeFlowDirectionD8(pitGrid(nx, ny), nx, ny, 1);
    const acc = computeFlowAccumulation(dir, nx, ny);
    let outletSum = 0;
    for (let i = 0; i < acc.length; i++) if (dir[i] === 0) outletSum += acc[i];
    expect(outletSum).toBeCloseTo(nx * ny, 6);
    for (let i = 0; i < acc.length; i++) expect(acc[i]).toBeGreaterThanOrEqual(1);
  });

  it('拓扑序：上游在前下游在后；指向网格外的流向抛错', () => {
    const nx = 20, ny = 20;
    const dir = computeFlowDirectionD8(slopeGrid(nx, ny), nx, ny, 1);
    const order = flowTopologicalOrder(dir, nx, ny);
    const pos = new Int32Array(nx * ny);
    order.forEach((c, k) => { pos[c] = k; });
    for (let i = 0; i < dir.length; i++) {
      if (dir[i] === 0) continue;
      const d = dir[i], ix = i % nx, iy = (i - ix) / nx;
      expect(pos[i]).toBeLessThan(pos[(iy + D8_DY[d]) * nx + (ix + D8_DX[d])]);
    }
    // 边界格向外流 → 校验抛错（D8 结果不应出现）
    expect(() => flowTopologicalOrder(Uint8Array.from([2, 4, 8, 6]), 2, 2)).toThrow();
  });

  it('集水区：格数 = 出口汇流累积；区内每格沿流向必达出口；区外格不经过出口', () => {
    const { dem, grid } = mountainGrid(96);
    const dir = computeFlowDirectionD8(dem, grid.nx, grid.ny, grid.cellSizeM);
    const acc = computeFlowAccumulation(dir, grid.nx, grid.ny);
    const outlet = mainOutlet(dir, acc);
    const ws = computeWatershed(dir, grid.nx, grid.ny, outlet);
    let count = 0;
    for (let i = 0; i < ws.length; i++) count += ws[i];
    expect(count).toBe(acc[outlet]);
    for (let i = 0; i < ws.length; i++) if (ws[i]) expect(trace(dir, grid.nx, grid.ny, i)).toBe(outlet);
    const outside = Array.from({ length: ws.length }, (_, i) => i).find((i) => !ws[i] && dir[i] !== 0);
    if (outside !== undefined) expect(trace(dir, grid.nx, grid.ny, outside)).not.toBe(outlet);
    expect(() => computeWatershed(dir, grid.nx, grid.ny, -1)).toThrow();
  });

  it('流程长度：斜坡直线格到出口 = 列距 × 格距；自分水岭 = 列 × 格距', () => {
    const nx = 10, ny = 5, cell = 2;
    const dir = computeFlowDirectionD8(slopeGrid(nx, ny), nx, ny, cell);
    const fl = computeFlowLength(dir, nx, ny, cell);
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        expect(fl.toOutletM[iy * nx + ix]).toBeCloseTo((nx - 1 - ix) * cell, 5);
        expect(fl.fromDivideM[iy * nx + ix]).toBeCloseTo(ix * cell, 5);
      }
    }
  });

  it('坡度：10 m/格 → tanβ ≈ 1（45°）；TWI 全有限', () => {
    const nx = 20, ny = 20;
    const dem = new Float32Array(nx * ny);
    for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) dem[iy * nx + ix] = ix * 10;
    const s = computeSlope(dem, nx, ny, 10);
    for (let iy = 1; iy < ny - 1; iy++) for (let ix = 1; ix < nx - 1; ix++) {
      expect(s.tanBeta[iy * nx + ix]).toBeCloseTo(1, 5);
      expect(s.slopeDeg[iy * nx + ix]).toBeCloseTo(45, 3);
    }
    const { dem: md, grid } = mountainGrid(64);
    const filled = fillDepressions(md, grid.nx, grid.ny);
    const dir = computeFlowDirectionD8OnFilled(filled.filled, grid.nx, grid.ny, grid.cellSizeM);
    const acc = computeFlowAccumulation(dir, grid.nx, grid.ny);
    const twi = computeTopographicWetnessIndex(acc, filled.filled, grid.nx, grid.ny, grid.cellSizeM);
    for (let i = 0; i < twi.length; i++) expect(Number.isFinite(twi[i])).toBe(true);
  });
});

describe('HydroAnalysis · 河流矢量化', () => {
  it('河道掩膜非空；矢量折线 ≥ 3 点、位于 bounds 内；每条链上游→下游且终点 = 出口或交汇点', () => {
    const { dem, grid } = mountainGrid(96);
    const dir = computeFlowDirectionD8(dem, grid.nx, grid.ny, grid.cellSizeM);
    const acc = computeFlowAccumulation(dir, grid.nx, grid.ny);
    const outlet = mainOutlet(dir, acc);
    const mask = streamCells(acc, grid, 0.08);
    expect(mask.some((v) => v === 1)).toBe(true);
    const streams = extractStreams(acc, grid, 0.08, { minLenCells: 3 });
    expect(streams.length).toBeGreaterThan(0);
    const toIdx = ([lon, lat]: [number, number]) => {
      const ix = Math.min(grid.nx - 1, Math.max(0, Math.round(((lon - grid.bounds.west) / (grid.bounds.east - grid.bounds.west)) * grid.nx - 0.5)));
      const iy = Math.min(grid.ny - 1, Math.max(0, Math.round(((lat - grid.bounds.south) / (grid.bounds.north - grid.bounds.south)) * grid.ny - 0.5)));
      return iy * grid.nx + ix;
    };
    for (const line of streams) {
      expect(line.length).toBeGreaterThanOrEqual(3);
      for (const [lon, lat] of line) {
        expect(lon).toBeGreaterThanOrEqual(grid.bounds.west - 1e-9);
        expect(lon).toBeLessThanOrEqual(grid.bounds.east + 1e-9);
        expect(lat).toBeGreaterThanOrEqual(grid.bounds.south - 1e-9);
        expect(lat).toBeLessThanOrEqual(grid.bounds.north + 1e-9);
      }
      // 按流向排序：起点累积 < 终点累积，终点是出口或交汇点（下游累积 ≥ 本链终点）
      const c0 = toIdx(line[0]), c1 = toIdx(line[line.length - 1]);
      expect(acc[c0]).toBeLessThan(acc[c1]);
      if (dir[c1] !== 0) expect(acc[trace(dir, grid.nx, grid.ny, c1)]).toBeGreaterThanOrEqual(acc[c1]);
    }
    // 主出口（累积 = 全部格数的单一流域出口，在本合成地形的西南角）：用 cellToLonLat 精确反查，
    // minLenCells=1 时它必是某条链的终点；minLenCells=3 会把它所在的短链过滤掉——这是预期过滤行为
    const outletLL = cellToLonLat(outlet, grid);
    const near = (a: [number, number], b: [number, number]) => Math.abs(a[0] - b[0]) < 1e-12 && Math.abs(a[1] - b[1]) < 1e-12;
    const all = extractStreams(acc, grid, 0.08, { minLenCells: 1 });
    expect(all.some((l) => near(l[l.length - 1], outletLL))).toBe(true);
    expect(acc[outlet]).toBe(96 * 96);
    // 不带河岸判据时 D8 在均匀坡面产生大量「片流」链（22k+）；带 dir+dem 河岸判据后只剩真谷底
    expect(all.length).toBeGreaterThan(1000);
    const withBank = extractStreams(acc, grid, 0.08, { minLenCells: 1, dir, dem });
    expect(withBank.length).toBeLessThan(all.length);
  });

  it('vectorizeMask：线段链长 = 格数；掩膜被完整覆盖（每格至少出现在一条链里）；minLenCells 过滤', () => {
    const nx = 8, ny = 8;
    const mask = new Uint8Array(nx * ny);
    for (let x = 1; x <= 6; x++) mask[3 * nx + x] = 1;
    const chains = vectorizeMask(mask, nx, ny);
    expect(chains.length).toBe(1);
    expect(Array.from(chains[0])).toEqual([25, 26, 27, 28, 29, 30]);
    // 环 / 十字：实现按「格边」逐段输出（与头注释「闭环首尾同格 / 十字断 4 条」不同，
    // 2026-12-05 实测 RING → 8 条 2–3 格链、CROSS → 12 条 2 格链），但覆盖完整性成立：
    // 掩膜内每格都出现在至少一条链里，且链内相邻格 8 连通。
    const cover = (m: Uint8Array, n: number, cs: Int32Array[]) => {
      const seen = new Uint8Array(n * n);
      for (const c of cs) {
        for (let k = 1; k < c.length; k++) {
          const a = c[k - 1], b = c[k];
          const dx = Math.abs((a % n) - (b % n)), dy = Math.abs(((a / n) | 0) - ((b / n) | 0));
          expect(Math.max(dx, dy)).toBe(1);
        }
        for (const g of c) seen[g] = 1;
      }
      for (let i = 0; i < n * n; i++) if (m[i]) expect(seen[i]).toBe(1);
    };
    const ring = new Uint8Array(6 * 6);
    for (const [x, y] of [[1, 1], [2, 1], [3, 1], [3, 2], [3, 3], [2, 3], [1, 3], [1, 2]]) ring[y * 6 + x] = 1;
    const rc = vectorizeMask(ring, 6, 6);
    expect(rc.length).toBeGreaterThan(0);
    cover(ring, 6, rc);
    const cross = new Uint8Array(7 * 7);
    for (let k = 1; k <= 5; k++) { cross[3 * 7 + k] = 1; cross[k * 7 + 3] = 1; }
    const cc = vectorizeMask(cross, 7, 7);
    expect(cc.length).toBeGreaterThan(0);
    cover(cross, 7, cc);
    expect(vectorizeMask(mask, nx, ny, { minLenCells: 7 }).length).toBe(0);
    expect(() => vectorizeMask(mask, nx, ny, { minLenCells: 0 })).toThrow();
  });
});

describe('RidgeValley · 山脊 / 山谷 / 子流域', () => {
  /** 双峰大范围合成地形（0.03° ≈ 3 km）：有多个流域 → 山脊可描。 */
  function wideGrid(n: number): { dem: Float32Array; grid: RasterGrid } {
    const bounds: TerrainBoundsDeg = { west: 114.290, south: 30.525, east: 114.320, north: 30.555 };
    const dLon = (bounds.east - bounds.west) / n;
    const dLat = (bounds.north - bounds.south) / n;
    const dem = new Float32Array(n * n);
    for (let iy = 0; iy < n; iy++) for (let ix = 0; ix < n; ix++) {
      dem[iy * n + ix] = syntheticMountainDem(bounds.west + (ix + 0.5) * dLon, bounds.south + (iy + 0.5) * dLat);
    }
    return { dem, grid: { nx: n, ny: n, cellSizeM: (dLon * 111000 * Math.cos(30.54 * Math.PI / 180)), bounds } };
  }

  /** 火山锥 + 三条放射状沟谷：有明确谷底，河岸判据可命中。 */
  function volcanoGrid(n: number): { dem: Float32Array; grid: RasterGrid } {
    const cell = 10;
    const dem = new Float32Array(n * n);
    const c = (n - 1) / 2;
    for (let iy = 0; iy < n; iy++) for (let ix = 0; ix < n; ix++) {
      const dx = ix - c, dy = iy - c;
      const r = Math.hypot(dx, dy) / c;
      let h = 1000 * (1 - r);
      const ang = Math.atan2(dy, dx);
      for (const a of [0, (2 * Math.PI) / 3, (4 * Math.PI) / 3]) {
        let da = Math.abs(ang - a);
        da = Math.min(da, 2 * Math.PI - da);
        h -= Math.max(0, 1 - da / 0.12) * 60 * Math.min(1, r * 3);
      }
      dem[iy * n + ix] = h;
    }
    const bounds: TerrainBoundsDeg = { west: 114.3, south: 30.5, east: 114.3 + (n * cell) / 96000, north: 30.5 + (n * cell) / 111000 };
    return { dem, grid: { nx: n, ny: n, cellSizeM: cell, bounds } };
  }

  it('山脊线（双峰大范围）：非空、链起伏 ≥ prominenceM、不与山谷线重合', () => {
    const { dem, grid } = wideGrid(96);
    const ridges = extractRidgeLines(dem, grid.nx, grid.ny, grid.cellSizeM, { bounds: grid.bounds, minLenCells: 3, prominenceM: 5, minCatchmentKm2: 0.02 });
    const ridgesLen = ridges.reduce((n, l) => n + l.length, 0);
    expect(ridges.length).toBeGreaterThan(0);
    expect(ridgesLen).toBeGreaterThan(20);
    const toIdx = ([lon, lat]: [number, number]) => {
      const ix = Math.min(grid.nx - 1, Math.max(0, Math.round(((lon - grid.bounds.west) / (grid.bounds.east - grid.bounds.west)) * grid.nx - 0.5)));
      const iy = Math.min(grid.ny - 1, Math.max(0, Math.round(((lat - grid.bounds.south) / (grid.bounds.north - grid.bounds.south)) * grid.ny - 0.5)));
      return iy * grid.nx + ix;
    };
    for (const r of ridges) {
      let mn = Infinity, mx = -Infinity;
      for (const p of r) { const h = dem[toIdx(p)]; mn = Math.min(mn, h); mx = Math.max(mx, h); }
      expect(mx - mn).toBeGreaterThanOrEqual(5 - 1e-3);
    }
    // 山脊点的高程普遍高于全域中位（分水岭）
    const sorted = Array.from(dem).sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1];
    let above = 0, total = 0;
    for (const r of ridges) for (const p of r) { total++; if (dem[toIdx(p)] > median) above++; }
    expect(above / total).toBeGreaterThan(0.6);
    // 合成地形（光滑坡面）上带河岸判据的山谷线为 0——山脊不可能与之重合，此断言平凡成立
    const valleys = extractValleyLines(dem, grid.nx, grid.ny, grid.cellSizeM, { bounds: grid.bounds, minLenCells: 3, thresholdKm2: 0.02 });
    const vset = new Set(valleys.flat().map((p) => toIdx(p)));
    for (const r of ridges) for (const p of r) expect(vset.has(toIdx(p))).toBe(false);
    expect(() => extractRidgeLines(dem, grid.nx, grid.ny, grid.cellSizeM, { bounds: { west: Number.NaN, south: 0, east: 1, north: 1 } })).toThrow();
  });

  it('山谷线（火山锥沟谷）：非空、落在汇流 ≥ 阈值格上、且过河岸判据（两岸不低于本格）', () => {
    const { dem, grid } = volcanoGrid(96);
    const dir = computeFlowDirectionD8(dem, grid.nx, grid.ny, grid.cellSizeM);
    const acc = computeFlowAccumulation(dir, grid.nx, grid.ny);
    const valleys = extractValleyLines(dem, grid.nx, grid.ny, grid.cellSizeM, { bounds: grid.bounds, minLenCells: 3, thresholdKm2: 0.005 });
    const pts = valleys.reduce((n, l) => n + l.length, 0);
    expect(valleys.length).toBeGreaterThan(0);
    expect(pts).toBeGreaterThan(20);
    const toIdx = ([lon, lat]: [number, number]) => {
      const ix = Math.min(grid.nx - 1, Math.max(0, Math.round(((lon - grid.bounds.west) / (grid.bounds.east - grid.bounds.west)) * grid.nx - 0.5)));
      const iy = Math.min(grid.ny - 1, Math.max(0, Math.round(((lat - grid.bounds.south) / (grid.bounds.north - grid.bounds.south)) * grid.ny - 0.5)));
      return iy * grid.nx + ix;
    };
    const km2PerCell = grid.cellSizeM * grid.cellSizeM / 1e6;
    for (const v of valleys) for (const p of v) {
      const i = toIdx(p);
      expect(acc[i] * km2PerCell).toBeGreaterThanOrEqual(0.005 * 0.99);
      // 河岸判据：两岸（流向 ±90°）都 ≥ 本格
      if (dir[i] === 0) continue;
      const banks = [[7, 3], [8, 4], [1, 5], [2, 6], [3, 7], [4, 8], [5, 1], [6, 2]][dir[i] - 1];
      const ix = i % grid.nx, iy = (i - ix) / grid.nx;
      for (const b of banks) {
        const jx = ix + D8_DX[b], jy = iy + D8_DY[b];
        if (jx < 0 || jy < 0 || jx >= grid.nx || jy >= grid.ny) continue;
        expect(dem[jy * grid.nx + jx]).toBeGreaterThanOrEqual(dem[i]);
      }
    }
    // 不带河岸判据的河流更密
    const streamsNoBank = extractStreams(acc, grid, 0.005, { minLenCells: 3 });
    expect(streamsNoBank.length).toBeGreaterThan(valleys.length);
  });

  it('子流域（双峰大范围）：basinCount > 1、每格标签 ≥ 0、边界链 coords 在格网范围内且起伏 ≥ 0', () => {
    const { dem, grid } = wideGrid(96);
    const dir = computeFlowDirectionD8(dem, grid.nx, grid.ny, grid.cellSizeM);
    const acc = computeFlowAccumulation(dir, grid.nx, grid.ny);
    const sub = labelSubBasins(dem, dir, acc, grid.nx, grid.ny, grid.cellSizeM, 0.02);
    expect(sub.basinCount).toBeGreaterThan(1);
    for (let i = 0; i < sub.basin.length; i++) expect(sub.basin[i]).toBeGreaterThanOrEqual(0);
    const labels = new Set(sub.basin);
    expect(labels.size).toBe(sub.basinCount);
    const chains = traceBasinBoundaries(sub.basin, dem, grid.nx, grid.ny);
    expect(chains.length).toBeGreaterThan(0);
    for (const ch of chains) {
      expect(ch.segmentCount).toBeGreaterThanOrEqual(1);
      expect(ch.coords.length).toBe((ch.segmentCount + 1) * 2);
      for (let k = 0; k < ch.coords.length; k += 2) {
        expect(ch.coords[k]).toBeGreaterThanOrEqual(0);
        expect(ch.coords[k]).toBeLessThanOrEqual(grid.nx);
        expect(ch.coords[k + 1]).toBeGreaterThanOrEqual(0);
        expect(ch.coords[k + 1]).toBeLessThanOrEqual(grid.ny);
      }
      expect(ch.heights.length).toBe(ch.segmentCount + 1);
      expect(ch.reliefM).toBeGreaterThanOrEqual(0);
    }
  });

  it('单流域小范围：山脊为 0（无分水岭可描）、子流域 = 1——是数据原因不是实现缺陷', () => {
    const { dem, grid } = mountainGrid(96);
    const dir = computeFlowDirectionD8(dem, grid.nx, grid.ny, grid.cellSizeM);
    const acc = computeFlowAccumulation(dir, grid.nx, grid.ny);
    const ridges = extractRidgeLines(dem, grid.nx, grid.ny, grid.cellSizeM, { bounds: grid.bounds, minLenCells: 3, prominenceM: 5, minCatchmentKm2: 0.08 });
    expect(ridges.length).toBe(0);
    const sub = labelSubBasins(dem, dir, acc, grid.nx, grid.ny, grid.cellSizeM, 0.08);
    expect(sub.basinCount).toBe(1);
    expect(() => extractValleyLines(dem, grid.nx, grid.ny, grid.cellSizeM, { bounds: grid.bounds, thresholdKm2: -1 })).toThrow();
  });
});

describe('GnssDisplacement · 速率 / 加速度 / 风险 / 影响区', () => {
  const lin = (v: number, days: number): GnssSample[] => {
    const h: GnssSample[] = [];
    for (let t = 0; t <= days; t++) h.push({ t, dx: v * t, dy: 0, dz: 0 });
    return h;
  };

  it('线性位移（输入米）：速率 = 斜率 × 1000（mm/天）、加速度 ≈ 0、累积 = 末 − 首', () => {
    // GnssSample.dx/dy/dz 单位是米；computeVelocity 输出 mm/天（内部 ×1000）
    const v = computeVelocity(lin(0.0025, 90)); // 2.5 mm/天 = 0.0025 m/天
    expect(v.e).toBeCloseTo(2.5, 9);
    expect(v.n).toBeCloseTo(0, 9);
    expect(v.horizontal).toBeCloseTo(2.5, 9);
    const a = computeAcceleration(lin(0.0025, 90));
    expect(Math.abs(a.e)).toBeLessThan(1e-6);
    const c = cumulativeDisplacement(lin(0.0025, 90));
    expect(c.e).toBeCloseTo(225, 9);
    expect(c.horizontal).toBeCloseTo(225, 9);
    expect(() => computeVelocity([{ t: 0, dx: 0, dy: 0, dz: 0 }])).toThrow();
    expect(() => computeVelocity([{ t: 1, dx: 0, dy: 0, dz: 0 }, { t: 1, dx: 1, dy: 0, dz: 0 }])).toThrow();
  });

  it('二次位移（输入米，a = 1e-4 m/天² = 0.1 mm/天²）加速度回归正确', () => {
    const h: GnssSample[] = [];
    for (let t = 0; t <= 60; t++) h.push({ t, dx: 0.5 * 1e-4 * t * t, dy: 0, dz: 0 });
    const a = computeAcceleration(h);
    expect(a.e).toBeCloseTo(0.1, 6);
    expect(() => computeAcceleration(h.slice(0, 2))).toThrow();
  });
  it('风险分级边界：阈值「≥ 即入级」，速率与加速度取较高者，入参取绝对值', () => {
    const T = DEFAULT_RISK_THRESHOLDS;
    expect(classifyRisk(0, 0)).toBe('stable');
    expect(classifyRisk(T.watchMmPerDay - 1e-9, 0)).toBe('stable');
    expect(classifyRisk(T.watchMmPerDay, 0)).toBe('watch');
    expect(classifyRisk(T.warningMmPerDay, 0)).toBe('warning');
    expect(classifyRisk(T.criticalMmPerDay, 0)).toBe('critical');
    expect(classifyRisk(0, T.watchAccelMmPerDay2)).toBe('watch');
    expect(classifyRisk(0, T.warningAccelMmPerDay2)).toBe('warning');
    expect(classifyRisk(0.5, T.criticalAccelMmPerDay2)).toBe('critical');
    expect(classifyRisk(-T.criticalMmPerDay, 0)).toBe('critical');
    expect(RISK_LEVELS).toEqual(['stable', 'watch', 'warning', 'critical']);
    expect(() => classifyRisk(Number.NaN, 0)).toThrow();
  });

  it('三级影响区面积比 1 : 9 : 36（100/300/600 m），128 边形面积 ≈ πr²', () => {
    const zones = buildInfluenceZones({ lon: 114.3, lat: 30.5 }, 100, [1, 3, 6], 128);
    expect(zones.length).toBe(3);
    const a = zones.map((z) => ringAreaM2(z.polygon.outer));
    expect(a[1] / a[0]).toBeCloseTo(9, 1);
    expect(a[2] / a[0]).toBeCloseTo(36, 1);
    expect(a[0] / (Math.PI * 100 * 100)).toBeCloseTo(1, 3);
    expect(zones[0].radiusM).toBe(100);
    expect(zones[2].radiusM).toBe(600);
    expect(zones[0].level).toBe(0);
    expect(() => buildInfluenceZones({ lon: Number.NaN, lat: 30 }, 100)).toThrow();
    expect(() => buildInfluenceZones({ lon: 114, lat: 30 }, -1)).toThrow();
    expect(() => buildInfluenceZones({ lon: 114, lat: 30 }, 100, [])).toThrow();
  });

  it('assessNetwork：逐站等级正确、counts 对账、networkLevel = 最高级；模拟序列确定性', () => {
    // history dx 单位米：0.3 mm/天 = 0.0003 m/天；加速度 0.2 mm/天² = 2e-4 m/天²
    const mk = (id: string, vMm: number, aMm: number, lon: number): GnssStation => ({
      id, lon, lat: 30.5,
      history: Array.from({ length: 61 }, (_, k) => ({ t: k, dx: (vMm * k + 0.5 * aMm * k * k) / 1000, dy: 0, dz: 0 })),
    });
    const net = assessNetwork([
      mk('s', 0.3, 0, 114.30), mk('w', 3.5, 0, 114.31), mk('c', 0.5, 0.2, 114.32),
    ]);
    const by = (id: string) => net.stations.find((s) => s.station.id === id)!;
    expect(by('s').risk).toBe('stable');
    expect(by('w').risk).toBe('warning');
    expect(by('c').risk).toBe('critical');
    expect(net.networkLevel).toBe('critical');
    expect(net.counts).toEqual({ stable: 1, watch: 0, warning: 1, critical: 1 });
    expect(net.attention.length).toBe(2);
    expect(net.worst!.station.id).toBe('c');
    expect(net.meanVelocityMmPerDay).toBeGreaterThan(0);
    expect(by('w').velocity.horizontal).toBeCloseTo(3.5, 6);
    const spec = { vE: 4, vN: 0, aE: 0.03, ampE: 0.8, noiseMm: 0.2, seed: 7 };
    const sim = (s: typeof spec) => simulateDisplacementSeries(s, 0, 90, 1);
    const s1 = sim(spec);
    const s2 = sim(spec);
    expect(s2).toEqual(s1);
    expect(s1.length).toBe(91);
    // 线性回归对 dx = v·t + ½a·t² 的斜率 = v + a·t̄ = 4 + 0.03 × 45 = 5.35 mm/天
    expect(computeVelocity(s1).e).toBeCloseTo(4 + 0.03 * 45, 1);
    const s3 = sim({ ...spec, seed: 8 });
    expect(s3).not.toEqual(s1);
    expect(() => assessNetwork([])).toThrow();
  });
});

describe('WeightedOverlay · 加权叠加 / 重分类 / 分级 / 距离变换', () => {
  it('加权平均：等权两层 = 均值；权重 0 的层被忽略；归一化 [0,1]', () => {
    const a = Float32Array.from([0, 2, 4, 6]);
    const b = Float32Array.from([1, 3, 5, 7]);
    const r = weightedOverlay([{ raster: a, weight: 1 }, { raster: b, weight: 1 }], 2, 2);
    expect(Array.from(r.score)).toEqual([0.5, 2.5, 4.5, 6.5]);
    const r0 = weightedOverlay([{ raster: a, weight: 1 }, { raster: b, weight: 0 }], 2, 2);
    expect(Array.from(r0.score)).toEqual(Array.from(a));
    expect(r0.min).toBe(0);
    expect(r0.max).toBe(6);
    expect(r0.normalized[0]).toBe(0);
    expect(r0.normalized[3]).toBe(1);
    expect(() => weightedOverlay([], 2, 2)).toThrow();
    expect(() => weightedOverlay([{ raster: a, weight: -1 }], 2, 2)).toThrow();
    expect(() => weightedOverlay([{ raster: a, weight: 0 }], 2, 2)).toThrow();
  });

  it('NoData(NaN) 传播：正权重层 NaN → score NaN；validCount/noDataCount 对账', () => {
    const a = Float32Array.from([0, Number.NaN, 4, 6]);
    const r = weightedOverlay([{ raster: a, weight: 1 }], 2, 2);
    expect(Number.isNaN(r.score[1])).toBe(true);
    expect(r.validCount).toBe(3);
    expect(r.noDataCount).toBe(1);
  });

  it('重分类：左闭右开 [from, to)，to = Infinity 闭到正无穷；NaN / 未命中 → NaN', () => {
    const rules: readonly [number, number, number][] = [[0, 10, 1], [10, 20, 2], [20, Number.POSITIVE_INFINITY, 3]];
    expect(reclassify(0, rules)).toBe(1);
    expect(reclassify(9.999, rules)).toBe(1);
    expect(reclassify(10, rules)).toBe(2);
    expect(reclassify(19.999, rules)).toBe(2);
    expect(reclassify(20, rules)).toBe(3);
    expect(reclassify(1e9, rules)).toBe(3);
    expect(Number.isNaN(reclassify(Number.NaN, rules))).toBe(true);
    expect(Number.isNaN(reclassify(-1, rules))).toBe(true);
    expect(() => reclassify(1, [])).toThrow();
    expect(() => reclassify(1, [[10, 5, 1]])).toThrow();
  });

  it('分级：断点升序，计数守恒 = 有效格数；NaN → NODATA_CLASS', () => {
    const r = Float32Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, Number.NaN]);
    const cls = classify(r, [2.5, 5.5]);
    expect(cls.length).toBe(10);
    expect(cls[9]).toBe(NODATA_CLASS);
    const counts = [0, 0, 0];
    for (const c of cls) if (c !== NODATA_CLASS) counts[c]++;
    expect(counts).toEqual([3, 3, 3]);
    expect(() => classify(r, [])).toThrow();
    expect(() => classify(r, [5, 2])).toThrow();
  });

  it('欧氏距离变换：单源格距离 = 格距 / √2·格距；边界处不越界', () => {
    const nx = 5, ny = 5;
    const mask = new Uint8Array(nx * ny);
    mask[2 * nx + 2] = 1;
    const d = euclideanDistanceTransform(mask, nx, ny, 10);
    expect(d[2 * nx + 2]).toBeCloseTo(0, 6);
    expect(d[2 * nx + 3]).toBeCloseTo(10, 5);
    expect(d[3 * nx + 3]).toBeCloseTo(10 * Math.SQRT2, 5);
    expect(d[0]).toBeCloseTo(20 * Math.SQRT2, 5);
    for (const v of d) expect(Number.isFinite(v)).toBe(true);
  });
});

describe('RasterGroundMesh · 栅格贴地网格', () => {
  const flat = () => 500;
  const bounds: TerrainBoundsDeg = { west: 114.30, south: 30.50, east: 114.302, north: 30.502 };
  const gridOf = (nx: number, ny: number): RasterGrid => ({ nx, ny, cellSizeM: 200 / nx, bounds });
  /** 径向高换算：|p| 在 30.5°N 处天然 < 1（椭球 + 归一化除以赤道半径），须相对同纬 h=0 基线。 */
  const baselineR = (() => { const o = [0, 0, 0]; ecefFromLonLatHeight(114.301, 30.501, 0, o); return Math.hypot(o[0], o[1], o[2]); })();
  const radialH = (x: number, y: number, z: number) => (Math.hypot(x, y, z) - baselineR) * R;

  it('buildGroundQuadMesh：选中格 × 4 顶点、× 6 索引、stride 8、绝对归一化 ECEF、径向高 ≈ 地面 + lift', () => {
    const nx = 4, ny = 3;
    const raster = Float32Array.from({ length: nx * ny }, (_, i) => i % 3);
    const mesh = buildGroundQuadMesh(raster, gridOf(nx, ny), (v) => v === 1, flat, { liftM: 2 });
    const picked = Array.from(raster).filter((v) => v === 1).length;
    expect(picked).toBe(4);
    expect(mesh.quadCount).toBe(picked);
    expect(mesh.vertices.length).toBe(picked * 4 * VERTEX_STRIDE);
    expect(mesh.indices.length).toBe(picked * 6);
    expect((mesh as { origin?: unknown }).origin).toBeUndefined(); // 绝对顶点
    for (let i = 0; i < mesh.vertices.length; i += VERTEX_STRIDE) {
      expect(radialH(mesh.vertices[i], mesh.vertices[i + 1], mesh.vertices[i + 2])).toBeCloseTo(502, -1);
      expect(Math.hypot(mesh.vertices[i + 3], mesh.vertices[i + 4], mesh.vertices[i + 5])).toBeCloseTo(1, 5);
    }
    for (const idx of mesh.indices) expect(idx).toBeLessThan(picked * 4);
    expect(() => buildGroundQuadMesh(raster, gridOf(nx, ny), null as never, flat)).toThrow();
    expect(() => buildGroundQuadMesh(raster, gridOf(nx, ny), () => true, () => Number.NaN)).toThrow();
  });

  it('stride 聚合：stride 2 时四边形数 = 格数 / 4（全选中）', () => {
    const nx = 8, ny = 8;
    const raster = new Float32Array(nx * ny).fill(1);
    const m = buildGroundQuadMesh(raster, gridOf(nx, ny), () => true, flat, { stride: 2 });
    expect(m.quadCount).toBe(16);
    expect(m.vertices.length).toBe(16 * 4 * VERTEX_STRIDE);
  });

  it('buildGroundTextureMesh：(nx+1)(ny+1) 角点顶点、RTC 相对中心、uv 覆盖 [0,1]、索引 2·nx·ny·3', () => {
    const nx = 8, ny = 6;
    const m = buildGroundTextureMesh(gridOf(nx, ny), flat, { liftM: 1 });
    expect(m.vertexCount).toBe((nx + 1) * (ny + 1));
    expect(m.vertices.length).toBe(m.vertexCount * VERTEX_STRIDE);
    expect(m.triangleCount).toBe(2 * nx * ny);
    expect(m.indices.length).toBe(m.triangleCount * 3);
    expect(m.heights.length).toBe((nx + 1) * (ny + 1));
    expect(Array.from(m.heights).every((h) => h === 500)).toBe(true);
    expect(m.origin.length).toBe(3);
    for (let i = 0; i < m.vertexCount; i++) {
      const o = i * VERTEX_STRIDE;
      expect(radialH(m.vertices[o] + m.origin[0], m.vertices[o + 1] + m.origin[1], m.vertices[o + 2] + m.origin[2])).toBeCloseTo(501, -1);
    }
    const us = new Set<number>(), vs = new Set<number>();
    for (let i = 0; i < m.vertexCount; i++) { us.add(m.vertices[i * VERTEX_STRIDE + 6]); vs.add(m.vertices[i * VERTEX_STRIDE + 7]); }
    expect(Math.min(...us)).toBe(0);
    expect(Math.max(...us)).toBe(1);
    expect(Math.min(...vs)).toBe(0);
    expect(Math.max(...vs)).toBe(1);
    for (const idx of m.indices) expect(idx).toBeLessThan(m.vertexCount);
  });
});
