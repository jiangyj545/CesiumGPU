/**
 * analysisProtocol.ts —— 空间分析 Worker 宿主的消息协议与运行时校验（任务 C · 分析 Worker 宿主化 M1+M2）。
 *
 * 大白话：主线程把「算什么 + 输入数据」打包成一条消息发给后台线程，后台线程算完把「结果」
 * 打包送回来。本文件定义包裹的统一格式（协议版本号、每种作业的输入 / 输出形状、错误怎么
 * 表示、以及两边各自要做的运行时体检）。
 *
 * 专业术语：
 * - **协议版本**（`ANALYSIS_PROTOCOL`）：每条消息都带 `protocol: 1`，不一致即
 *   `PROTOCOL_UNSUPPORTED`——避免旧 worker 收到新消息后按错误形状解析（静默错位）。
 * - **结构化错误**（structured error）：Error 对象本身不可跨线程克隆，worker 侧序列化为
 *   `{ name, message, stack?, code? }`，主线程按 `name` 重建（RangeError/TypeError/Error）
 *   并保留 `code`，不丢类型信息。
 * - **运行时校验**：`validateRequest`（worker 收到请求先体检，非法直接回错误、不算崩溃）与
 *   `validateResult`（主线程收到结果再体检，不合格 reject `RESULT_INVALID`，绝不把半成品
 *   交回调用方）。均为元数据级 O(1)（TypedArray 构造器 + 长度 = nx·ny + 标量有限性 +
 *   bounds 顺序），不扫描栅格内容；buffer / 折线类输出规模小，逐点校验有限数。
 * - **传输**：输入缺省不 transfer（structured clone 拷贝，调用方缓冲不被 detach）；
 *   `transferInputs: true` 时把 payload 里的 TypedArray 缓冲移交（调用方此后不可再读）。
 *   worker 产出的结果 TypedArray 一律 transfer（worker 自己产的缓冲，零拷贝回主线程）。
 */

/** 协议版本号：主线程与 Worker 端消息都带该值，不一致即 PROTOCOL_UNSUPPORTED。 */
export const ANALYSIS_PROTOCOL = 1;

/** 首批迁移的作业类型：HydroAnalysis 8 个 + BufferAnalysis 5 个（worker 内是对同步实现的零改动薄包装）。 */
export type AnalysisJobKind =
  | 'hydro.fillDepressions'
  | 'hydro.flowDirectionD8'
  | 'hydro.flowAccumulation'
  | 'hydro.watershed'
  | 'hydro.slope'
  | 'hydro.twi'
  | 'hydro.streams'
  | 'hydro.vectorize'
  | 'buffer.point'
  | 'buffer.line'
  | 'buffer.polygon'
  | 'buffer.dissolve'
  | 'buffer.union';

/** 全部合法作业类型（主线程 fail-fast 与 worker 握手都用它）。 */
export const ANALYSIS_JOB_KINDS: readonly AnalysisJobKind[] = [  'hydro.fillDepressions',
  'hydro.flowDirectionD8',
  'hydro.flowAccumulation',
  'hydro.watershed',
  'hydro.slope',
  'hydro.twi',
  'hydro.streams',
  'hydro.vectorize',
  'buffer.point',
  'buffer.line',
  'buffer.polygon',
  'buffer.dissolve',
  'buffer.union',
];

/** 各 kind 的栅格字段名（主线程派发前把 number[] 输入转 Float64Array：双精度无损、空洞变 NaN）。 */
export const ANALYSIS_RASTER_FIELDS: Record<AnalysisJobKind, readonly string[]> = {
  'hydro.fillDepressions': ['dem'],
  'hydro.flowDirectionD8': ['dem'],
  'hydro.flowAccumulation': ['dir'],
  'hydro.watershed': ['dir'],
  'hydro.slope': ['dem'],
  'hydro.twi': ['acc', 'filled'],
  'hydro.streams': ['acc', 'dir', 'dem'],
  'hydro.vectorize': ['mask'],
  'buffer.point': [],
  'buffer.line': [],
  'buffer.polygon': [],
  'buffer.dissolve': [],
  'buffer.union': [],
};

/** 结构化错误码（`err.code`）。 */
export type AnalysisErrorCode =
  | 'PROTOCOL_UNSUPPORTED'
  | 'QUEUE_FULL'
  | 'ABORTED'
  | 'TIMEOUT'
  | 'DISPOSED'
  | 'RESULT_INVALID'
  | 'WORKER_CRASHED';

/** 带错误码的协议错误（Worker 与主线程共用；跨线程只传 name/message/code/stack）。 */
export class AnalysisProtocolError extends Error {
  readonly code: AnalysisErrorCode;

  constructor(code: AnalysisErrorCode, message: string) {
    super(message);
    this.name = 'AnalysisProtocolError';
    this.code = code;
  }
}

// ── 消息形态（主 → Worker）──────────────────────────────────────────────────

/** 作业请求：worker 先 validateRequest，不合法直接回 error（不算崩溃、不降级）。 */
export interface AnalysisRequestMessage {
  protocol: number;
  id: number;
  kind: AnalysisJobKind;
  payload: unknown;
}

/** 协作取消：只在作业于分块边界检查 isCancelled 时才能被观察到；首批作业不可分块 → 100 ms 未响应由池硬杀。 */
export interface AnalysisCancelMessage {
  protocol: number;
  id: number;
  type: 'cancel';
}

/** 主 → Worker 消息联合。 */
export type AnalysisMainToWorkerMessage = AnalysisRequestMessage | AnalysisCancelMessage;

// ── 消息形态（Worker → 主）──────────────────────────────────────────────────

/** 启动握手：脚本加载成功即发；主线程 `readyTimeoutMs`（缺省 5 s）内没收到 → 判加载失败切 inline。 */
export interface AnalysisReadyMessage {
  protocol: number;
  type: 'ready';
  kinds: readonly string[];
}

/** 进度：只在真实分块边界触发（首批作业不可分块 → 只发 0 与 1，不造假进度）；分块作业节流 ≥ 50 ms。 */
export interface AnalysisProgressMessage {
  protocol: number;
  id: number;
  type: 'progress';
  fraction: number;
  stage: string;
}

/** 结果：主线程收到后先 validateResult，不合法 reject RESULT_INVALID。 */
export interface AnalysisResultMessage {
  protocol: number;
  id: number;
  type: 'result';
  result: unknown;
}

/** Error 跨线程形状（Error 本体不可克隆）。 */
export interface AnalysisErrorShape {
  name: string;
  message: string;
  stack?: string;
  code?: AnalysisErrorCode;
}

/** 结构化错误：主线程按 name 重建（RangeError/TypeError/AnalysisProtocolError/Error）并保留 code。 */
export interface AnalysisErrorMessage {
  protocol: number;
  id: number;
  type: 'error';
  error: AnalysisErrorShape;
}

/** Worker → 主消息联合。 */
export type AnalysisWorkerToMainMessage =
  | AnalysisReadyMessage
  | AnalysisProgressMessage
  | AnalysisResultMessage
  | AnalysisErrorMessage;

// ── 各作业的 payload / result 类型映射 ─────────────────────────────────────
// 输入栅格字段类型为 ArrayLike<number>：调用方传 number[] 时主线程先转 Float64Array
// （双精度无损、空洞变 NaN，与同步路径「非有限数即 NoData」等价），TypedArray 原样。

import type { FillResult, RasterGrid, SlopeResult } from '../HydroAnalysis';
import type { BufferPolygon, BufferRingInput, LonLat } from '../BufferAnalysis';

/** `hydro.fillDepressions` → `fillDepressions(dem, nx, ny, { maxFillDepthM })`。 */
export interface HydroFillPayload {
  dem: ArrayLike<number>;
  nx: number;
  ny: number;
  maxFillDepthM?: number;
}

/** `hydro.flowDirectionD8` → `computeFlowDirectionD8(dem, nx, ny, cellSizeM)`（含填洼 + 平底解析）。 */
export interface HydroD8Payload {
  dem: ArrayLike<number>;
  nx: number;
  ny: number;
  cellSizeM: number;
}

/** `hydro.flowAccumulation` → `computeFlowAccumulation(dir, nx, ny)`。 */
export interface HydroAccumulationPayload {
  dir: ArrayLike<number>;
  nx: number;
  ny: number;
}

/** `hydro.watershed` → `computeWatershed(dir, nx, ny, outletIdx)`。 */
export interface HydroWatershedPayload {
  dir: ArrayLike<number>;
  nx: number;
  ny: number;
  outletIdx: number;
}

/** `hydro.slope` → `computeSlope(dem, nx, ny, cellSizeM)`。 */
export interface HydroSlopePayload {
  dem: ArrayLike<number>;
  nx: number;
  ny: number;
  cellSizeM: number;
}

/** `hydro.twi` → `computeTopographicWetnessIndex(acc, filled, nx, ny, cellSizeM)`。 */
export interface HydroTwiPayload {
  acc: ArrayLike<number>;
  filled: ArrayLike<number>;
  nx: number;
  ny: number;
  cellSizeM: number;
}

/** `hydro.streams` → `extractStreams(acc, grid, thresholdKm2, { minLenCells, dir, dem })`（选项展平）。 */
export interface HydroStreamsPayload {
  acc: ArrayLike<number>;
  grid: RasterGrid;
  thresholdKm2: number;
  minLenCells?: number;
  dir?: ArrayLike<number>;
  dem?: ArrayLike<number>;
}

/** `hydro.vectorize` → `vectorizeMask(mask, nx, ny, { minLenCells })`。 */
export interface HydroVectorizePayload {
  mask: ArrayLike<number>;
  nx: number;
  ny: number;
  minLenCells?: number;
}

/** `buffer.point` → `bufferPoint(centerLonLat, radiusM, segments)`。 */
export interface BufferPointPayload {
  centerLonLat: readonly [number, number];
  radiusM: number;
  segments?: number;
}

/** `buffer.line` → `bufferLine(lineLonLat, radiusM, { cap, cellSizeM, maxCells, segments })`（选项展平）。 */
export interface BufferLinePayload {
  lineLonLat: readonly (readonly [number, number])[];
  radiusM: number;
  cap?: 'round' | 'flat';
  cellSizeM?: number;
  maxCells?: number;
  segments?: number;
}

/** `buffer.polygon` → `bufferPolygon(polyLonLat, distanceM, { cellSizeM, maxCells })`。 */
export interface BufferPolygonPayload {
  polyLonLat: readonly (readonly [number, number])[];
  distanceM: number;
  cellSizeM?: number;
  maxCells?: number;
}

/** `buffer.dissolve` → `dissolveBuffers(inputs, { cellSizeM, maxCells })`。 */
export interface BufferDissolvePayload {
  inputs: readonly BufferRingInput[];
  cellSizeM?: number;
  maxCells?: number;
}

/** `buffer.union` → `unionBuffered(a, b, { cellSizeM, maxCells })`。 */
export interface BufferUnionPayload {
  a: BufferRingInput;
  b: BufferRingInput;
  cellSizeM?: number;
  maxCells?: number;
}

/** kind → payload 映射。 */
export interface AnalysisPayloadMap {
  'hydro.fillDepressions': HydroFillPayload;
  'hydro.flowDirectionD8': HydroD8Payload;
  'hydro.flowAccumulation': HydroAccumulationPayload;
  'hydro.watershed': HydroWatershedPayload;
  'hydro.slope': HydroSlopePayload;
  'hydro.twi': HydroTwiPayload;
  'hydro.streams': HydroStreamsPayload;
  'hydro.vectorize': HydroVectorizePayload;
  'buffer.point': BufferPointPayload;
  'buffer.line': BufferLinePayload;
  'buffer.polygon': BufferPolygonPayload;
  'buffer.dissolve': BufferDissolvePayload;
  'buffer.union': BufferUnionPayload;
}

/** kind → result 映射（与同步函数返回类型一一对应）。 */
export interface AnalysisResultMap {
  'hydro.fillDepressions': FillResult;
  'hydro.flowDirectionD8': Uint8Array;
  'hydro.flowAccumulation': Float64Array;
  'hydro.watershed': Uint8Array;
  'hydro.slope': SlopeResult;
  'hydro.twi': Float32Array;
  'hydro.streams': LonLat[][];
  'hydro.vectorize': Int32Array[];
  'buffer.point': BufferPolygon;
  'buffer.line': BufferPolygon;
  'buffer.polygon': BufferPolygon;
  'buffer.dissolve': BufferPolygon[];
  'buffer.union': BufferPolygon[];
}

/** 取某 kind 的输入类型。 */
export type AnalysisPayload<K extends AnalysisJobKind> = AnalysisPayloadMap[K];
/** 取某 kind 的输出类型。 */
export type AnalysisResult<K extends AnalysisJobKind> = AnalysisResultMap[K];

// ── validateRequest（worker 收到请求先体检）─────────────────────────────────

/** 数值 TypedArray 判定（DataView 是 view 但无 length，排除）。 */
function isNumericTypedArray(v: unknown): boolean {
  return ArrayBuffer.isView(v) && typeof (v as { length?: unknown }).length === 'number';
}

/** 校验 nx / ny（≥ 2 的整数），返回格数。 */
function requireGridDims(nx: unknown, ny: unknown, kind: string): number {
  if (!Number.isInteger(nx) || (nx as number) < 2 || !Number.isInteger(ny) || (ny as number) < 2) {
    throw new AnalysisProtocolError(
      'PROTOCOL_UNSUPPORTED',
      `${kind}: nx / ny 须为 ≥ 2 的整数，收到 ${String(nx)} × ${String(ny)}`,
    );
  }
  return (nx as number) * (ny as number);
}

/** 栅格字段体检：必须存在、是 TypedArray 或 number[]、长度 ≥ nx·ny。元数据级，不扫内容。 */
function requireRasterField(p: Record<string, unknown>, field: string, n: number, kind: string): void {
  const v = p[field];
  if (!isNumericTypedArray(v) && !Array.isArray(v)) {
    const got = v === null ? 'null' : typeof v;
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: ${field} 必须是 TypedArray 或 number[]（长度 ≥ ${n}），收到 ${got}`);
  }
  const len = (v as ArrayLike<unknown>).length;
  if (len < n) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: ${field} 长度 ${len} < nx·ny = ${n}`);
  }
}

/** 标量有限数体检。 */
function requireFiniteNumber(v: unknown, field: string, kind: string): void {
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: ${field} 须为有限数，收到 ${String(v)}`);
  }
}

/** RasterGrid 体检：nx/ny ≥ 2 整数、cellSizeM 有限 > 0、bounds 有限且 west<east、south<north。返回格数。 */
function requireRasterGrid(v: unknown, kind: string): number {
  if (typeof v !== 'object' || v === null) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: grid 必须是 RasterGrid 对象`);
  }
  const g = v as Record<string, unknown>;
  const n = requireGridDims(g.nx, g.ny, kind);
  if (typeof g.cellSizeM !== 'number' || !Number.isFinite(g.cellSizeM) || g.cellSizeM <= 0) {
    throw new AnalysisProtocolError(
      'PROTOCOL_UNSUPPORTED',
      `${kind}: grid.cellSizeM 须为 > 0 的有限数，收到 ${String(g.cellSizeM)}`,
    );
  }
  const b = g.bounds as Record<string, unknown> | null | undefined;
  const dims = b !== null && typeof b === 'object' ? [b.west, b.south, b.east, b.north] : [];
  if (!dims.every((x) => typeof x === 'number' && Number.isFinite(x))) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: grid.bounds 须为有限数 {west,south,east,north}`);
  }
  if (dims.length !== 4 || (dims[0] as number) >= (dims[2] as number) || (dims[1] as number) >= (dims[3] as number)) {    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: grid.bounds 须 west < east 且 south < north`);
  }
  return n;
}

/** 单个 [lon, lat] 点体检（有限数二元组）。 */
function isLonLatPair(v: unknown): boolean {
  return (
    Array.isArray(v) &&
    v.length === 2 &&
    typeof v[0] === 'number' &&
    typeof v[1] === 'number' &&
    Number.isFinite(v[0]) &&
    Number.isFinite(v[1])
  );
}

/** 点环体检：数组且每个元素是有限 [lon, lat] 二元组。 */
function requireRing(v: unknown, what: string, kind: string): void {
  if (!Array.isArray(v) || !(v as unknown[]).every(isLonLatPair)) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: ${what} 必须是 [lon, lat] 数组`);
  }
}

/** 并集 / 融合输入体检：单个外环，或 { outer, holes? } 带洞部件。 */
function requireRingInput(v: unknown, what: string, kind: string): void {
  if (Array.isArray(v)) {
    requireRing(v, what, kind);
    return;
  }
  if (typeof v !== 'object' || v === null || !Array.isArray((v as { outer?: unknown }).outer)) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: ${what} 必须是 BufferPolygon 或 [lon, lat][] 环`);
  }
  requireRing((v as { outer: unknown }).outer, `${what}.outer`, kind);
  const holes = (v as { holes?: unknown }).holes;
  if (holes !== undefined) {
    if (!Array.isArray(holes)) throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: ${what}.holes 必须是环数组`);
    for (let i = 0; i < holes.length; i++) requireRing(holes[i], `${what}.holes[${i}]`, kind);
  }
}

/** 请求体检：不合法抛 AnalysisProtocolError('PROTOCOL_UNSUPPORTED')（结构化错误且带 code）。 */
export function validateRequest(kind: AnalysisJobKind, payload: unknown): void {
  if (typeof payload !== 'object' || payload === null) {
    throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: payload 必须是对象`);
  }
  const p = payload as Record<string, unknown>;
  switch (kind) {
    case 'hydro.fillDepressions': {
      const n = requireGridDims(p.nx, p.ny, kind);
      requireRasterField(p, 'dem', n, kind);
      return;
    }
    case 'hydro.flowDirectionD8':
    case 'hydro.slope': {
      const n = requireGridDims(p.nx, p.ny, kind);
      requireRasterField(p, 'dem', n, kind);
      requireFiniteNumber(p.cellSizeM, 'cellSizeM', kind);
      return;
    }
    case 'hydro.flowAccumulation': {
      const n = requireGridDims(p.nx, p.ny, kind);
      requireRasterField(p, 'dir', n, kind);
      return;
    }
    case 'hydro.watershed': {
      const n = requireGridDims(p.nx, p.ny, kind);
      requireRasterField(p, 'dir', n, kind);
      requireFiniteNumber(p.outletIdx, 'outletIdx', kind);
      return;
    }
    case 'hydro.twi': {
      const n = requireGridDims(p.nx, p.ny, kind);
      requireRasterField(p, 'acc', n, kind);
      requireRasterField(p, 'filled', n, kind);
      requireFiniteNumber(p.cellSizeM, 'cellSizeM', kind);
      return;
    }
    case 'hydro.streams': {
      const n = requireRasterGrid(p.grid, kind);
      requireRasterField(p, 'acc', n, kind);
      requireFiniteNumber(p.thresholdKm2, 'thresholdKm2', kind);
      if (p.dir !== undefined) requireRasterField(p, 'dir', n, kind);
      if (p.dem !== undefined) requireRasterField(p, 'dem', n, kind);
      return;
    }
    case 'hydro.vectorize': {
      const n = requireGridDims(p.nx, p.ny, kind);
      requireRasterField(p, 'mask', n, kind);
      return;
    }
    case 'buffer.point': {
      if (!isLonLatPair(p.centerLonLat)) {
        throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: centerLonLat 必须是有限 [lon, lat]`);
      }
      requireFiniteNumber(p.radiusM, 'radiusM', kind);
      return;
    }
    case 'buffer.line': {
      requireRing(p.lineLonLat, 'lineLonLat', kind);
      requireFiniteNumber(p.radiusM, 'radiusM', kind);
      if (p.cap !== undefined && p.cap !== 'round' && p.cap !== 'flat') {
        throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: cap 须为 'round' | 'flat'`);
      }
      return;
    }
    case 'buffer.polygon': {
      requireRing(p.polyLonLat, 'polyLonLat', kind);
      requireFiniteNumber(p.distanceM, 'distanceM', kind);
      return;
    }
    case 'buffer.dissolve': {
      if (!Array.isArray(p.inputs)) throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `${kind}: inputs 必须是数组`);
      for (let i = 0; i < p.inputs.length; i++) requireRingInput(p.inputs[i], `inputs[${i}]`, kind);
      return;
    }
    case 'buffer.union': {
      requireRingInput(p.a, 'a', kind);
      requireRingInput(p.b, 'b', kind);
      return;
    }
    default: {
      const unknownKind: never = kind;
      throw new AnalysisProtocolError('PROTOCOL_UNSUPPORTED', `未知作业类型: ${String(unknownKind)}`);
    }
  }
}

// ── validateResult（主线程收到结果再体检）──────────────────────────────────

/** 栅格结果长度校验：TypedArray 构造器 + 长度 = nx·ny（O(1) 元数据级）。 */
function requireResultRaster(
  v: unknown,
  ctor: Float32ArrayConstructor | Float64ArrayConstructor | Uint8ArrayConstructor,
  n: number,
  what: string,
): void {
  if (!(v instanceof ctor) || v.length !== n) {
    throw new AnalysisProtocolError(
      'RESULT_INVALID',
      `${what} 须为 ${ctor.name} 且长度 = nx·ny = ${n}，收到 ${v === null || v === undefined ? String(v) : `${(v as { constructor?: { name?: string } }).constructor?.name ?? typeof v}(${(v as ArrayLike<unknown>).length})`}`,
    );
  }
}

/** 有限标量校验。 */
function requireResultScalar(obj: Record<string, unknown>, field: string, what: string): void {
  const v = obj[field];
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new AnalysisProtocolError('RESULT_INVALID', `${what}.${field} 须为有限数，收到 ${String(v)}`);
  }
}

/** 非负整数标量校验。 */
function requireResultCount(obj: Record<string, unknown>, field: string, what: string): void {
  const v = obj[field];
  if (!Number.isInteger(v) || (v as number) < 0) {
    throw new AnalysisProtocolError('RESULT_INVALID', `${what}.${field} 须为 ≥ 0 的整数，收到 ${String(v)}`);
  }
}

/** BufferPolygon 形状校验（顶点逐点扫有限数——buffer 输出规模小；parts 只查一层防循环）。 */
function requireResultPolygon(v: unknown, what: string): void {
  if (typeof v !== 'object' || v === null) {
    throw new AnalysisProtocolError('RESULT_INVALID', `${what} 必须是 BufferPolygon 对象`);
  }
  const poly = v as Record<string, unknown>;
  if (!Array.isArray(poly.outer) || !poly.outer.every(isLonLatPair)) {
    throw new AnalysisProtocolError('RESULT_INVALID', `${what}.outer 必须是 [lon, lat] 数组`);
  }
  if (!Array.isArray(poly.holes)) {
    throw new AnalysisProtocolError('RESULT_INVALID', `${what}.holes 必须是环数组`);
  }
  for (const hole of poly.holes as unknown[]) {
    if (!Array.isArray(hole) || !hole.every(isLonLatPair)) {
      throw new AnalysisProtocolError('RESULT_INVALID', `${what}.holes 必须是 [lon, lat] 数组的数组`);
    }
  }
  requireResultScalar(poly, 'areaM2', what);
  const parts = poly.parts;
  if (parts !== undefined) {
    if (!Array.isArray(parts)) throw new AnalysisProtocolError('RESULT_INVALID', `${what}.parts 必须是数组`);
    for (const part of parts as unknown[]) {
      if (typeof part !== 'object' || part === null || !Array.isArray((part as { outer?: unknown }).outer)) {
        throw new AnalysisProtocolError('RESULT_INVALID', `${what}.parts 项必须是 BufferPolygon`);
      }
    }
  }
}

/** 结果体检：不合法抛 AnalysisProtocolError('RESULT_INVALID')。payload 用于推 nx·ny。 */
export function validateResult(kind: AnalysisJobKind, result: unknown, payload: unknown): void {
  const p = (typeof payload === 'object' && payload !== null ? payload : {}) as Record<string, unknown>;
  const gridDims = typeof p.nx === 'number' && typeof p.ny === 'number'
    ? p.nx * p.ny
    : typeof (p.grid as { nx?: unknown; ny?: unknown } | undefined)?.nx === 'number' &&
        typeof (p.grid as { nx?: unknown; ny?: unknown }).ny === 'number'
      ? (p.grid as { nx: number; ny: number }).nx * (p.grid as { nx: number; ny: number }).ny
      : 0;
  switch (kind) {
    case 'hydro.fillDepressions': {
      if (typeof result !== 'object' || result === null) {
        throw new AnalysisProtocolError('RESULT_INVALID', 'hydro.fillDepressions: result 必须是对象');
      }
      const r = result as Record<string, unknown>;
      requireResultRaster(r.filled, Float32Array, gridDims, 'hydro.fillDepressions.filled');
      requireResultRaster(r.fillDepth, Float32Array, gridDims, 'hydro.fillDepressions.fillDepth');
      requireResultRaster(r.filledMask, Uint8Array, gridDims, 'hydro.fillDepressions.filledMask');
      requireResultCount(r, 'filledCellCount', 'hydro.fillDepressions');
      requireResultScalar(r, 'maxFillM', 'hydro.fillDepressions');
      requireResultCount(r, 'depressionCount', 'hydro.fillDepressions');
      requireResultCount(r, 'keptDepressionCount', 'hydro.fillDepressions');
      return;
    }
    case 'hydro.flowDirectionD8':
      requireResultRaster(result, Uint8Array, gridDims, 'hydro.flowDirectionD8');
      return;
    case 'hydro.flowAccumulation':
      requireResultRaster(result, Float64Array, gridDims, 'hydro.flowAccumulation');
      return;
    case 'hydro.watershed':
      requireResultRaster(result, Uint8Array, gridDims, 'hydro.watershed');
      return;
    case 'hydro.slope': {
      if (typeof result !== 'object' || result === null) {
        throw new AnalysisProtocolError('RESULT_INVALID', 'hydro.slope: result 必须是对象');
      }
      const r = result as Record<string, unknown>;
      requireResultRaster(r.tanBeta, Float32Array, gridDims, 'hydro.slope.tanBeta');
      requireResultRaster(r.slopeDeg, Float32Array, gridDims, 'hydro.slope.slopeDeg');
      return;
    }
    case 'hydro.twi':
      requireResultRaster(result, Float32Array, gridDims, 'hydro.twi');
      return;
    case 'hydro.streams': {
      if (!Array.isArray(result) || !result.every((chain) => Array.isArray(chain) && (chain as unknown[]).every(isLonLatPair))) {
        throw new AnalysisProtocolError('RESULT_INVALID', 'hydro.streams: result 须为 [lon, lat][][]（有限数点对）');
    }
      return;
    }
    case 'hydro.vectorize': {
      if (!Array.isArray(result) || !result.every((chain) => chain instanceof Int32Array)) {
        throw new AnalysisProtocolError('RESULT_INVALID', 'hydro.vectorize: result 须为 Int32Array 链数组');
      }
      return;
    }
    case 'buffer.point':
    case 'buffer.line':
    case 'buffer.polygon':
      requireResultPolygon(result, kind);
      return;
    case 'buffer.dissolve':
    case 'buffer.union': {
      if (!Array.isArray(result) || !result.every((part) => typeof part === 'object' && part !== null)) {
        throw new AnalysisProtocolError('RESULT_INVALID', `${kind}: result 须为 BufferPolygon 数组`);
      }
      for (const part of result as unknown[]) requireResultPolygon(part, kind);
      return;
    }
    default: {
      const unknownKind: never = kind;
      throw new AnalysisProtocolError('RESULT_INVALID', `未知作业类型: ${String(unknownKind)}`);
    }
  }
}

// ── 字节估算 / 传输收集 / 错误序列化 ───────────────────────────────────────

/** 深度优先估算 payload 字节量（TypedArray/ArrayBuffer 取 byteLength，数组/字符串按元素数折算）。 */
export function estimatePayloadBytes(payload: unknown, maxDepth = 8): number {
  if (payload === null || payload === undefined) return 0;
  if (typeof payload === 'number' || typeof payload === 'boolean') return 8;
  if (typeof payload === 'string') return payload.length * 2;
  if (ArrayBuffer.isView(payload)) return (payload as ArrayBufferView).byteLength;
  if (payload instanceof ArrayBuffer) return payload.byteLength;
  if (maxDepth <= 0) return 0;
  if (Array.isArray(payload)) {
    let sum = 24;
    for (const item of payload) sum += estimatePayloadBytes(item, maxDepth - 1);
    return sum;
  }
  if (typeof payload === 'object') {
    let sum = 48;
    for (const value of Object.values(payload as Record<string, unknown>)) {
      sum += estimatePayloadBytes(value, maxDepth - 1);
    }
    return sum;
  }
  return 0;
}

/** 深度优先收集 payload / result 里的全部 TypedArray 底层缓冲（Set 去重，防双重 transfer 抛错）。 */
export function collectDeepBuffers(v: unknown, out: Set<ArrayBuffer> = new Set(), depth = 6): Set<ArrayBuffer> {
  if (v === null || v === undefined || depth <= 0) return out;
  if (ArrayBuffer.isView(v)) {
    const buffer = (v as ArrayBufferView).buffer;
    if (buffer) out.add(buffer as ArrayBuffer);
    return out;
  }
  if (v instanceof ArrayBuffer) {
    out.add(v);
    return out;
  }
  if (Array.isArray(v)) {
    for (const item of v) collectDeepBuffers(item, out, depth - 1);
    return out;
  }
  if (typeof v === 'object') {
    for (const value of Object.values(v as Record<string, unknown>)) {
      collectDeepBuffers(value, out, depth - 1);
    }
  }
  return out;
}

/**
 * C-5：transferInputs:true 的传输预处理（原地改写 payload 顶层字段）。
 * 整块视图（byteOffset===0 且 byteLength===buffer.byteLength）→ 直接移交底层缓冲；
 * 子视图 → 先 slice() 拷贝成独立整块缓冲再移交拷贝（调用方原缓冲与兄弟视图不被 detach）；
 * SharedArrayBuffer 上的视图 → 不进 transfer 列表（走 structured clone 拷贝）。
 */
export function prepareRequestTransfers(payload: unknown): Transferable[] {
  const out = new Set<ArrayBuffer>();
  if (payload === null || typeof payload !== 'object' || ArrayBuffer.isView(payload)) return [];
  const rec = payload as Record<string, unknown>;
  for (const key of Object.keys(rec)) {
    const value = rec[key];
    if (!ArrayBuffer.isView(value)) continue;
    const view = value as ArrayBufferView;
    const buf = view.buffer as ArrayBuffer;
    if (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) continue;
    if (view.byteOffset === 0 && view.byteLength === buf.byteLength) {
      out.add(buf);
      continue;
    }
    const sliceFn = (value as { slice?: unknown }).slice;
    if (typeof sliceFn !== 'function') continue;
    const copy = (sliceFn as () => unknown).call(value);
    if (
      ArrayBuffer.isView(copy) &&
      copy.byteOffset === 0 &&
      copy.byteLength === (copy.buffer as ArrayBuffer).byteLength
    ) {
      rec[key] = copy;
      out.add((copy as ArrayBufferView).buffer as ArrayBuffer);
    }
  }
  return [...out];
}

/** Worker → 主结果 transfer 收集（结果 TypedArray 一律零拷贝回传）。 */
export function collectResultTransfers(result: unknown): Transferable[] {
  return [...collectDeepBuffers(result)];
}

/** worker 侧：Error → 跨线程序列化形状（保留 name/message/stack/code）。 */
export function serializeError(err: unknown): AnalysisErrorShape {
  if (err instanceof Error) {
    const code = (err as { code?: unknown }).code;
    return {
      name: err.name,
      message: err.message,
      stack: typeof err.stack === 'string' ? err.stack : undefined,
      code: typeof code === 'string' ? (code as AnalysisErrorCode) : undefined,
    };
  }
  return { name: 'Error', message: String(err) };
}

/** 主线程侧：按 name 重建 Error（RangeError/TypeError/AnalysisProtocolError 等）并保留 code。 */
export function rebuildError(shape: AnalysisErrorShape): Error {
  const name = typeof shape.name === 'string' && shape.name.length > 0 ? shape.name : 'Error';
  let err: Error;
  if (name === 'RangeError') err = new RangeError(shape.message);
  else if (name === 'TypeError') err = new TypeError(shape.message);
  else if (name === 'AnalysisProtocolError') {
    err = new AnalysisProtocolError(shape.code ?? 'PROTOCOL_UNSUPPORTED', shape.message);
  } else {
    err = new Error(shape.message);
    err.name = name;
  }
  if (!(err instanceof AnalysisProtocolError)) err.name = name;
  if (shape.code !== undefined) (err as { code?: AnalysisErrorCode }).code = shape.code;
  return err;
}
