/**
 * sensorEncodeCore.ts —— Worker 与同进程降级共用的单帧编码核心。
 */

import { bytesToBase64, encodePngDataUrl } from './pngEncoder';
import type { PngFilterType } from './pngEncoder';
import { decodeNormalReadback, f32ToBase64, linearizeDepthBuffer } from './readbackCodec';

export interface RgbEncodeInput {
  buffer: ArrayBuffer;
  bytesPerRow: number;
  pixelFormat?: 'rgba' | 'bgra';
  filter?: PngFilterType;
  /** 'auto'（缺省）：Worker 内紧凑 RGBA 优先复用 OffscreenCanvas.convertToBlob（Chrome C++ 快速 libpng）；'deflate'：强制走纯 JS+CompressionStream 编码器。 */
  codec?: 'auto' | 'deflate';
}

/** Worker 线程内复用的 OffscreenCanvas（单 Worker 串行处理任务，零跨帧竞争）。 */
let cachedEncodeCanvas: OffscreenCanvas | null = null;
let cachedEncodeCtx: OffscreenCanvasRenderingContext2D | null = null;

async function encodeRgbDataUrlFast(
  input: RgbEncodeInput,
  width: number,
  height: number,
): Promise<string> {
  const pixelFormat = input.pixelFormat ?? 'rgba';
  const useOffscreen =
    (input.codec ?? 'auto') === 'auto' &&
    pixelFormat === 'rgba' &&
    input.bytesPerRow === width * 4 &&
    typeof OffscreenCanvas !== 'undefined' &&
    typeof ImageData !== 'undefined';

  if (useOffscreen) {
    if (!cachedEncodeCanvas || cachedEncodeCanvas.width !== width || cachedEncodeCanvas.height !== height) {
      cachedEncodeCanvas = new OffscreenCanvas(width, height);
      cachedEncodeCtx = cachedEncodeCanvas.getContext('2d');
    }
    if (cachedEncodeCtx) {
      const clamped = new Uint8ClampedArray(input.buffer, 0, width * height * 4);
      cachedEncodeCtx.putImageData(new ImageData(clamped, width, height), 0, 0);
      const blob = await cachedEncodeCanvas.convertToBlob({ type: 'image/png' });
      const pngBytes = new Uint8Array(await blob.arrayBuffer());
      return `data:image/png;base64,${bytesToBase64(pngBytes)}`;
    }
  }

  return encodePngDataUrl(new Uint8Array(input.buffer), width, height, {
    bytesPerRow: input.bytesPerRow,
    pixelFormat,
    filter: input.filter ?? 0,
  });
}

export interface DepthEncodeInput {
  buffer: ArrayBuffer;
  bytesPerRow: number;
  nearNorm: number;
  farNorm: number;
  wantUri: boolean;
}

export interface NormalEncodeInput {
  buffer: ArrayBuffer;
  bytesPerRow: number;
  wantUri: boolean;
}

export interface EncodeJobPayload {
  width: number;
  height: number;
  rgb?: RgbEncodeInput;
  depth?: DepthEncodeInput;
  normal?: NormalEncodeInput;
  rightRgb?: RgbEncodeInput;
  rightDepth?: DepthEncodeInput;
}

export interface EncodeJobResult {
  rgbDataUrl?: string;
  depth?: Float32Array;
  depthUri?: string;
  normal?: Float32Array;
  normalUri?: string;
  rightRgbDataUrl?: string;
  rightDepth?: Float32Array;
  rightDepthUri?: string;
  timing: {
    rgbEncode: number;
    depthLinearize: number;
    normalDecode: number;
    base64: number;
    workerTotal: number;
  };
}

export interface EncodeWorkerMessage {
  id: number;
  job: EncodeJobPayload;
}

export type EncodeWorkerResponse =
  | { id: number; ok: true; result: EncodeJobResult }
  | { id: number; ok: false; error: string };

/** 收集任务中可零拷贝转移（transferable）的底层 ArrayBuffer。 */
export function collectJobTransfers(job: EncodeJobPayload): Transferable[] {
  const list: Transferable[] = [];
  if (job.rgb) list.push(job.rgb.buffer);
  if (job.depth) list.push(job.depth.buffer);
  if (job.normal) list.push(job.normal.buffer);
  if (job.rightRgb) list.push(job.rightRgb.buffer);
  if (job.rightDepth) list.push(job.rightDepth.buffer);
  return list;
}

/**
 * 执行一帧的全部编码/解码工作（PNG + depth 线性化 + normal f16 解码 + base64）。
 * 在 Worker 线程中与 Node 降级模式中走完全同一份实现。
 */
export async function processEncodeJob(
  job: EncodeJobPayload,
): Promise<{ result: EncodeJobResult; transfers: Transferable[] }> {
  const tAll0 = performance.now();
  let rgbEncodeMs = 0;
  let depthLinearizeMs = 0;
  let normalDecodeMs = 0;
  let base64Ms = 0;

  const transfers: Transferable[] = [];
  const result: EncodeJobResult = {
    timing: {
      rgbEncode: 0,
      depthLinearize: 0,
      normalDecode: 0,
      base64: 0,
      workerTotal: 0,
    },
  };

  // 1) 主目 RGB PNG 编码（+ dataURL base64）
  if (job.rgb) {
    const t0 = performance.now();
    result.rgbDataUrl = await encodeRgbDataUrlFast(job.rgb, job.width, job.height);
    rgbEncodeMs += performance.now() - t0;
  }

  // 2) 右目 RGB PNG 编码（双目开启时）
  if (job.rightRgb) {
    const t0 = performance.now();
    result.rightRgbDataUrl = await encodeRgbDataUrlFast(job.rightRgb, job.width, job.height);
    rgbEncodeMs += performance.now() - t0;
  }

  // 3) 主目深度：stride 剥离 + 线性化 + base64
  if (job.depth) {
    const tLin0 = performance.now();
    const depth = linearizeDepthBuffer(
      new Uint8Array(job.depth.buffer),
      job.width,
      job.height,
      job.depth.bytesPerRow,
      job.depth.nearNorm,
      job.depth.farNorm,
    );
    depthLinearizeMs += performance.now() - tLin0;
    result.depth = depth;
    transfers.push(depth.buffer);

    if (job.depth.wantUri) {
      const tB640 = performance.now();
      result.depthUri = `inline:f32-base64;${f32ToBase64(depth)}`;
      base64Ms += performance.now() - tB640;
    }
  }

  // 4) 右目深度（双目 mode='full' 时）
  if (job.rightDepth) {
    const tLin0 = performance.now();
    const rightDepth = linearizeDepthBuffer(
      new Uint8Array(job.rightDepth.buffer),
      job.width,
      job.height,
      job.rightDepth.bytesPerRow,
      job.rightDepth.nearNorm,
      job.rightDepth.farNorm,
    );
    depthLinearizeMs += performance.now() - tLin0;
    result.rightDepth = rightDepth;
    transfers.push(rightDepth.buffer);

    if (job.rightDepth.wantUri) {
      const tB640 = performance.now();
      result.rightDepthUri = `inline:f32-base64;${f32ToBase64(rightDepth)}`;
      base64Ms += performance.now() - tB640;
    }
  }

  // 5) 主目法向（F74 ?normal=1 开启时）：f16→f32 解码 + base64
  if (job.normal) {
    const tNrm0 = performance.now();
    const normal = decodeNormalReadback(
      new Uint8Array(job.normal.buffer),
      job.width,
      job.height,
      job.normal.bytesPerRow,
    );
    normalDecodeMs += performance.now() - tNrm0;
    result.normal = normal;
    transfers.push(normal.buffer);

    if (job.normal.wantUri) {
      const tB640 = performance.now();
      result.normalUri = `inline:f32xyz-base64;${f32ToBase64(normal)}`;
      base64Ms += performance.now() - tB640;
    }
  }

  result.timing = {
    rgbEncode: rgbEncodeMs,
    depthLinearize: depthLinearizeMs,
    normalDecode: normalDecodeMs,
    base64: base64Ms,
    workerTotal: performance.now() - tAll0,
  };

  return { result, transfers };
}
