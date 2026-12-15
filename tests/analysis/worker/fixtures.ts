/** fixtures.ts —— 测试共用夹具：小格网、合成 DEM 与 13 种 kind 的合法 payload。 */

import {
  computeFlowAccumulation,
  computeFlowDirectionD8,
  fillDepressions,
} from '../../../src/analysis/HydroAnalysis';
import type { RasterGrid } from '../../../src/analysis/HydroAnalysis';
import type { LonLat } from '../../../src/analysis/BufferAnalysis';
import type { AnalysisJobKind, AnalysisPayload } from '../../../src/analysis/worker/analysisProtocol';

export const NX = 8;
export const NY = 8;

export const GRID: RasterGrid = {
  nx: NX,
  ny: NY,
  cellSizeM: 100,
  bounds: { west: 110, south: 30, east: 110.08, north: 30.08 },
};

/** 合成 DEM：斜坡 + 中央洼地 + 角落 NaN（NoData）。 */
export function makeDem(nx = NX, ny = NY): Float32Array {
  const dem = new Float32Array(nx * ny);
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      let h = 100 + x * 2 + y * 2;
      if (x === 3 && y === 3) h = 100;
      if (x === 0 && y === 0) h = Number.NaN;
      dem[y * nx + x] = h;
    }
  }
  return dem;
}

export const RING: LonLat[] = [
  [110.02, 30.02],
  [110.05, 30.02],
  [110.05, 30.05],
  [110.02, 30.05],
];

/** 13 种 kind 的合法 payload（每次调用都用新缓冲，避免 transfer 用例污染其它用例）。 */
export function makePayloads(): { [K in AnalysisJobKind]: AnalysisPayload<K> } {
  const dem = makeDem();
  const dir = computeFlowDirectionD8(dem, NX, NY, 100);
  const filled = fillDepressions(dem, NX, NY).filled;
  const acc = computeFlowAccumulation(dir, NX, NY);
  const ringB = RING.map(([lon, lat]) => [lon + 0.02, lat] as LonLat);
  return {
    'hydro.fillDepressions': { dem, nx: NX, ny: NY },
    'hydro.flowDirectionD8': { dem, nx: NX, ny: NY, cellSizeM: 100 },
    'hydro.flowAccumulation': { dir, nx: NX, ny: NY },
    'hydro.watershed': { dir, nx: NX, ny: NY, outletIdx: NX * NY - 1 },
    'hydro.slope': { dem, nx: NX, ny: NY, cellSizeM: 100 },
    'hydro.twi': { acc, filled, nx: NX, ny: NY, cellSizeM: 100 },
    'hydro.streams': { acc, grid: GRID, thresholdKm2: 0.001 },
    'hydro.vectorize': { mask: dir, nx: NX, ny: NY },
    'buffer.point': { centerLonLat: [110.03, 30.03], radiusM: 500, segments: 16 },
    'buffer.line': { lineLonLat: [[110.01, 30.01], [110.06, 30.06]], radiusM: 200, cellSizeM: 50 },
    'buffer.polygon': { polyLonLat: RING, distanceM: 100, cellSizeM: 50 },
    'buffer.dissolve': { inputs: [RING, ringB], cellSizeM: 50 },
    'buffer.union': { a: RING, b: ringB, cellSizeM: 50 },
  };
}

