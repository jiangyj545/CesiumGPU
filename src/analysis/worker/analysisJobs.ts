/**
 * analysisJobs.ts —— 分析作业注册表：`kind → 同步实现的零改动薄包装`。
 *
 * worker 与主线程 inline 降级共用 `runAnalysisJob`（代码路径相同 → 结果逐位相同）。
 * 算法源码（HydroAnalysis / BufferAnalysis）一行未改：这里只是把 payload 解包后转调
 * 同步函数；校验分两层——协议形状在 analysisProtocol.validateRequest，数值语义
 * （半径 > 0、outletIdx 范围、thresholdKm2 ≥ 0 等）仍由同步实现自己校验并抛错，
 * worker 入口会把它序列化为结构化错误带回主线程。
 */

import {
  computeFlowAccumulation,
  computeFlowDirectionD8,
  computeSlope,
  computeTopographicWetnessIndex,
  computeWatershed,
  extractStreams,
  fillDepressions,
  vectorizeMask,
} from '../HydroAnalysis';
import {
  bufferLine,
  bufferPoint,
  bufferPolygon,
  dissolveBuffers,
  unionBuffered,
} from '../BufferAnalysis';
import {
  AnalysisProtocolError,
  ANALYSIS_JOB_KINDS,
  validateRequest,
} from './analysisProtocol';
import type {
  AnalysisJobKind,
  BufferDissolvePayload,
  BufferLinePayload,
  BufferPointPayload,
  BufferPolygonPayload,
  BufferUnionPayload,
  HydroAccumulationPayload,
  HydroD8Payload,
  HydroFillPayload,
  HydroSlopePayload,
  HydroStreamsPayload,
  HydroTwiPayload,
  HydroVectorizePayload,
  HydroWatershedPayload,
} from './analysisProtocol';

/** 作业执行上下文：进度回调（只在真实分块边界触发）与协作取消查询。 */
export interface AnalysisJobContext {
  /** 进度（0–1 与阶段名）；不可分块作业只发 0（start）与 1（done）。 */
  reportProgress: (fraction: number, stage: string) => void;
  /** 协作取消：作业在分块边界轮询；首批作业不可分块 → 只有 runAnalysisJob 的起始边界轮询。 */
  isCancelled: () => boolean;
}

/** kind → 执行函数（payload 已过 validateRequest；数值语义错误由同步实现抛出）。 */
const ANALYSIS_JOBS: Record<AnalysisJobKind, (payload: unknown) => unknown> = {
  'hydro.fillDepressions': (payload) => {
    const p = payload as HydroFillPayload;
    return fillDepressions(p.dem, p.nx, p.ny, { maxFillDepthM: p.maxFillDepthM });
  },
  'hydro.flowDirectionD8': (payload) => {
    const p = payload as HydroD8Payload;
    return computeFlowDirectionD8(p.dem, p.nx, p.ny, p.cellSizeM);
  },
  'hydro.flowAccumulation': (payload) => {
    const p = payload as HydroAccumulationPayload;
    return computeFlowAccumulation(p.dir, p.nx, p.ny);
  },
  'hydro.watershed': (payload) => {
    const p = payload as HydroWatershedPayload;
    return computeWatershed(p.dir, p.nx, p.ny, p.outletIdx);
  },
  'hydro.slope': (payload) => {
    const p = payload as HydroSlopePayload;
    return computeSlope(p.dem, p.nx, p.ny, p.cellSizeM);
  },
  'hydro.twi': (payload) => {
    const p = payload as HydroTwiPayload;
    return computeTopographicWetnessIndex(p.acc, p.filled, p.nx, p.ny, p.cellSizeM);
  },
  'hydro.streams': (payload) => {
    const p = payload as HydroStreamsPayload;
    return extractStreams(p.acc, p.grid, p.thresholdKm2, {
      minLenCells: p.minLenCells,
      dir: p.dir,
      dem: p.dem,
    });
  },
  'hydro.vectorize': (payload) => {
    const p = payload as HydroVectorizePayload;
    return vectorizeMask(p.mask, p.nx, p.ny, { minLenCells: p.minLenCells });
  },
  'buffer.point': (payload) => {
    const p = payload as BufferPointPayload;
    return bufferPoint(p.centerLonLat, p.radiusM, p.segments ?? 32);
  },
  'buffer.line': (payload) => {
    const p = payload as BufferLinePayload;
    return bufferLine(p.lineLonLat, p.radiusM, {
      cap: p.cap,
      cellSizeM: p.cellSizeM,
      maxCells: p.maxCells,
      segments: p.segments,
    });
  },
  'buffer.polygon': (payload) => {
    const p = payload as BufferPolygonPayload;
    return bufferPolygon(p.polyLonLat, p.distanceM, { cellSizeM: p.cellSizeM, maxCells: p.maxCells });
  },
  'buffer.dissolve': (payload) => {
    const p = payload as BufferDissolvePayload;
    return dissolveBuffers(p.inputs, { cellSizeM: p.cellSizeM, maxCells: p.maxCells });
  },
  'buffer.union': (payload) => {
    const p = payload as BufferUnionPayload;
    return unionBuffered(p.a, p.b, { cellSizeM: p.cellSizeM, maxCells: p.maxCells });
  },
};

/** 类型守卫：kind 是否在协议里注册（主线程 fail-fast 与 worker 侧都用）。 */
export function isKnownAnalysisKind(kind: unknown): kind is AnalysisJobKind {
  return typeof kind === 'string' && (ANALYSIS_JOB_KINDS as readonly string[]).includes(kind);
}

/**
 * 运行一个分析作业：请求体检 → 进度 0 → 起始边界轮询取消 → 同步执行 → 进度 1 → 返回。
 * worker 入口与主线程 inline 降级走同一条路径，保证结果逐位一致。
 */
export function runAnalysisJob(kind: AnalysisJobKind, payload: unknown, ctx: AnalysisJobContext): unknown {
  if (!isKnownAnalysisKind(kind)) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `未知作业类型: ${String(kind)}`);
  }
  validateRequest(kind, payload);
  ctx.reportProgress(0, 'start');
  if (ctx.isCancelled()) {
    throw new AnalysisProtocolError('ABORTED', `作业 ${kind} 在开始前已被取消`);
  }
  const result = ANALYSIS_JOBS[kind](payload);
  ctx.reportProgress(1, 'done');
  return result;
}
