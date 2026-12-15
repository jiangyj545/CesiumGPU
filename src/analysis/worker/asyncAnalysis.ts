/**
 * asyncAnalysis.ts —— 空间分析异步便捷层（任务 C · 分析 Worker 宿主化）。
 * 每个同步分析函数对应一个 `xxxAsync`（签名对齐 + 末尾 opts），内部拼 payload → pool.run()。
 */

import { AnalysisWorkerPool, getSharedAnalysisPool } from './analysisWorkerPool';
import type {
  AnalysisRunOptions,
} from './analysisWorkerPool';
import type {
  AnalysisPayload,
} from './analysisProtocol';
import type {
  FillResult,
  FillDepressionsOptions,
  SlopeResult,
  RasterGrid,
  VectorizeOptions,
  StreamOptions,
} from '../HydroAnalysis';
import type {
  LonLat,
  BufferPolygon,
  BufferOptions,
  BufferLineOptions,
  BufferRingInput,
} from '../BufferAnalysis';

/** 取便捷函数要用的池：显式 pool 参数优先，否则共享单例。 */
function poolOf(opts?: AnalysisRunOptions): AnalysisWorkerPool {
  const pool = opts?.pool;
  if (pool !== undefined && !(pool instanceof AnalysisWorkerPool)) {
    throw new TypeError('pool 参数必须是 AnalysisWorkerPool 实例');
  }
  return pool ?? getSharedAnalysisPool();
}

/** 异步版 fillDepressions：Priority-Flood 填洼。 */
export function fillDepressionsAsync(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  o?: FillDepressionsOptions & AnalysisRunOptions,
): Promise<FillResult> {
  const payload: AnalysisPayload<'hydro.fillDepressions'> = { dem, nx, ny, maxFillDepthM: o?.maxFillDepthM };
  return poolOf(o).run('hydro.fillDepressions', payload, o);
}

/** 异步版 computeFlowDirectionD8：填洼 + D8 流向编码。 */
export function computeFlowDirectionD8Async(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
  o?: AnalysisRunOptions,
): Promise<Uint8Array> {
  return poolOf(o).run('hydro.flowDirectionD8', { dem, nx, ny, cellSizeM }, o);
}

/** 异步版 computeFlowAccumulation：D8 汇流累积。 */
export function computeFlowAccumulationAsync(
  dir: ArrayLike<number>,
  nx: number,
  ny: number,
  o?: AnalysisRunOptions,
): Promise<Float64Array> {
  return poolOf(o).run('hydro.flowAccumulation', { dir, nx, ny }, o);
}

/** 异步版 computeWatershed：出口格上游集水区。 */
export function computeWatershedAsync(
  dir: ArrayLike<number>,
  nx: number,
  ny: number,
  outletIdx: number,
  o?: AnalysisRunOptions,
): Promise<Uint8Array> {
  return poolOf(o).run('hydro.watershed', { dir, nx, ny, outletIdx }, o);
}

/** 异步版 computeSlope：中心差分坡度。 */
export function computeSlopeAsync(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
  o?: AnalysisRunOptions,
): Promise<SlopeResult> {
  return poolOf(o).run('hydro.slope', { dem, nx, ny, cellSizeM }, o);
}

/** 异步版 computeTopographicWetnessIndex：地形湿度指数。 */
export function computeTopographicWetnessIndexAsync(
  acc: ArrayLike<number>,
  filled: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
  o?: AnalysisRunOptions,
): Promise<Float32Array> {
  return poolOf(o).run('hydro.twi', { acc, filled, nx, ny, cellSizeM }, o);
}

/** 异步版 extractStreams：汇流阈值提取河道折线。 */
export function extractStreamsAsync(
  acc: ArrayLike<number>,
  grid: RasterGrid,
  thresholdKm2: number,
  o?: StreamOptions & AnalysisRunOptions,
): Promise<LonLat[][]> {
  return poolOf(o).run(
    'hydro.streams',
    { acc, grid, thresholdKm2, minLenCells: o?.minLenCells, dir: o?.dir, dem: o?.dem },
    o,
  );
}

/** 异步版 vectorizeMask：掩膜 → 格下标折线链。 */
export function vectorizeMaskAsync(
  mask: ArrayLike<number>,
  nx: number,
  ny: number,
  o?: VectorizeOptions & AnalysisRunOptions,
): Promise<Int32Array[]> {
  return poolOf(o).run('hydro.vectorize', { mask, nx, ny, minLenCells: o?.minLenCells }, o);
}

/** 异步版 bufferPoint：点缓冲（解析圆）。 */
export function bufferPointAsync(
  centerLonLat: readonly [number, number],
  radiusM: number,
  segments?: number,
  o?: AnalysisRunOptions,
): Promise<BufferPolygon> {
  return poolOf(o).run('buffer.point', { centerLonLat, radiusM, segments }, o);
}

/** 异步版 bufferLine：折线缓冲。 */
export function bufferLineAsync(
  lineLonLat: readonly (readonly [number, number])[],
  radiusM: number,
  o?: BufferLineOptions & AnalysisRunOptions,
): Promise<BufferPolygon> {
  return poolOf(o).run(
    'buffer.line',
    { lineLonLat, radiusM, cap: o?.cap, cellSizeM: o?.cellSizeM, maxCells: o?.maxCells, segments: o?.segments },
    o,
  );
}

/** 异步版 bufferPolygon：多边形缓冲（正外扩 / 负内缩）。 */
export function bufferPolygonAsync(
  polyLonLat: readonly (readonly [number, number])[],
  distanceM: number,
  o?: BufferOptions & AnalysisRunOptions,
): Promise<BufferPolygon> {
  return poolOf(o).run(
    'buffer.polygon',
    { polyLonLat, distanceM, cellSizeM: o?.cellSizeM, maxCells: o?.maxCells },
    o,
  );
}

/** 异步版 dissolveBuffers：多环并集融合。 */
export function dissolveBuffersAsync(
  inputs: readonly BufferRingInput[],
  o?: BufferOptions & AnalysisRunOptions,
): Promise<BufferPolygon[]> {
  return poolOf(o).run(
    'buffer.dissolve',
    { inputs, cellSizeM: o?.cellSizeM, maxCells: o?.maxCells },
    o,
  );
}

/** 异步版 unionBuffered：两环并集。 */
export function unionBufferedAsync(
  a: BufferRingInput,
  b: BufferRingInput,
  o?: BufferOptions & AnalysisRunOptions,
): Promise<BufferPolygon[]> {
  return poolOf(o).run(
    'buffer.union',
    { a, b, cellSizeM: o?.cellSizeM, maxCells: o?.maxCells },
    o,
  );
}

export {
  AnalysisWorkerPool,
  configureAnalysisWorkerUrl,
  getAnalysisWorkerUrlOverride,
  getSharedAnalysisPool,
  disposeSharedAnalysisPool,
} from './analysisWorkerPool';
export type {
  AnalysisPoolStats,
  AnalysisRunOptions,
  AnalysisWorkerFactory,
  AnalysisWorkerLike,
  AnalysisWorkerPoolOptions,
} from './analysisWorkerPool';
export { AnalysisProtocolError, ANALYSIS_JOB_KINDS } from './analysisProtocol';
export type {
  AnalysisErrorCode,
  AnalysisJobKind,
  AnalysisPayload,
  AnalysisResult,
} from './analysisProtocol';






