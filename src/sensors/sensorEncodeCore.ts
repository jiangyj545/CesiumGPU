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
  /**
   * P2-17 运动模糊：同一 w×h 的其余子样本（与 buffer 同 bytesPerRow，按**时间升序**、
   * 最旧在前；buffer = 名义样本、最新）。非空时先与 buffer 逐像素等权平均成单帧
   * （{@link averageRgbaFrames}）再编码；缺省不出现该键 = 原样编码 buffer。
   */
  motionBlurSamples?: ArrayBuffer[];
}

/**
 * P2-17 运动模糊逐像素平均（口径 = dataset-tools/motion-blur.mjs `averageFrames`）：
 * bufs 为同一 w×h 的 RGBA 帧（行距 bytesPerRow ≥ w·4，行尾填充字节不参与），按传入
 * 顺序（调用方保证时间升序）等权 1/n，f64 累加 `acc += (1/n)·v`，`Math.round` 落 u8
 * （正值域 half-up）。四通道同法（不透明主画布 alpha 恒 255 → 平均后仍 255）。
 * 同样的输入逐位确定：无跨帧状态、无随机、求和次序固定。返回紧凑 RGBA（bytesPerRow = w·4）。
 *
 * 耗时（2026-12-06 本轮实测；微基准脚本在仓外，未进仓库）：1568×710 下 n=4 在 Node 里
 * 约 18 ms、在 90 页无头 Chrome 的编码 Worker 内约 46 ms/帧——每帧缓冲都要完整读一遍，
 * 循环受内存带宽限制（实测 2 的幂改整数累加只快约 1.3~1.7×，不值得多养一条路径）。
 * 想再快只能 GPU 侧累积后单次读回。
 */
export function averageRgbaFrames(
  bufs: ReadonlyArray<ArrayBuffer>,
  width: number,
  height: number,
  bytesPerRow: number,
): ArrayBuffer {
  const n = bufs.length;
  if (n === 0) throw new Error('averageRgbaFrames: 空 bufs');
  const rowBytes = width * 4;
  if (!(width > 0 && height > 0) || !(bytesPerRow >= rowBytes)) {
    throw new Error(`averageRgbaFrames: 尺寸非法 w=${width} h=${height} bytesPerRow=${bytesPerRow}`);
  }
  // 末行不必带行尾填充（getImageData 读回即紧凑 w·4）
  const need = bytesPerRow * (height - 1) + rowBytes;
  const views = bufs.map((b, k) => {
    if (b.byteLength < need) {
      throw new Error(`averageRgbaFrames: 第 ${k} 帧长度 ${b.byteLength} < 需要 ${need}（w=${width} h=${height} bytesPerRow=${bytesPerRow}）`);
    }
    return new Uint8Array(b);
  });
  const out = new Uint8ClampedArray(width * height * 4);
  const acc = new Float64Array(rowBytes);
  const wt = 1 / n;
  for (let y = 0; y < height; y++) {
    const rowOff = y * bytesPerRow;
    acc.fill(0);
    for (let k = 0; k < n; k++) {
      const row = views[k]!.subarray(rowOff, rowOff + rowBytes);
      for (let i = 0; i < rowBytes; i++) acc[i] += wt * row[i]!;
    }
    const dst = y * rowBytes;
    for (let i = 0; i < rowBytes; i++) out[dst + i] = Math.round(acc[i]!);
  }
  return out.buffer;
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
    /** P2-17：RGB 子样本逐像素平均耗时（ms）；未开启运动模糊恒 0。 */
    rgbAccumulate: number;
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
  if (job.rgb) {
    list.push(job.rgb.buffer);
    if (job.rgb.motionBlurSamples) list.push(...job.rgb.motionBlurSamples);
  }
  if (job.depth) list.push(job.depth.buffer);
  if (job.normal) list.push(job.normal.buffer);
  if (job.rightRgb) {
    list.push(job.rightRgb.buffer);
    if (job.rightRgb.motionBlurSamples) list.push(...job.rightRgb.motionBlurSamples);
  }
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
  let rgbAccumMs = 0;
  let depthLinearizeMs = 0;
  let normalDecodeMs = 0;
  let base64Ms = 0;

  const transfers: Transferable[] = [];
  const result: EncodeJobResult = {
    timing: {
      rgbEncode: 0,
      rgbAccumulate: 0,
      depthLinearize: 0,
      normalDecode: 0,
      base64: 0,
      workerTotal: 0,
    },
  };

  // 0) P2-17 运动模糊：名义样本（最新）+ 其余子样本（motionBlurSamples，时间升序）
  //    逐像素平均成单帧，再走下方常规编码；原缓冲随后照常 transfer 后丢弃。
  //    左目 / 右目同法；未带子样本的输入对象原样透传（缺省路径逐位不变）。
  const mergeBlur = (input: RgbEncodeInput | undefined): RgbEncodeInput | undefined => {
    if (!input || !input.motionBlurSamples || input.motionBlurSamples.length === 0) return input;
    const t0 = performance.now();
    const merged = averageRgbaFrames(
      [...input.motionBlurSamples, input.buffer], job.width, job.height, input.bytesPerRow);
    rgbAccumMs += performance.now() - t0;
    return { ...input, buffer: merged, motionBlurSamples: undefined };
  };
  const rgb = mergeBlur(job.rgb);
  const rightRgb = mergeBlur(job.rightRgb);

  // 1) 主目 RGB PNG 编码（+ dataURL base64）
  if (rgb) {
    const t0 = performance.now();
    result.rgbDataUrl = await encodeRgbDataUrlFast(rgb, job.width, job.height);
    rgbEncodeMs += performance.now() - t0;
  }

  // 2) 右目 RGB PNG 编码（双目开启时）
  if (rightRgb) {
    const t0 = performance.now();
    result.rightRgbDataUrl = await encodeRgbDataUrlFast(rightRgb, job.width, job.height);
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
    rgbAccumulate: rgbAccumMs,
    depthLinearize: depthLinearizeMs,
    normalDecode: normalDecodeMs,
    base64: base64Ms,
    workerTotal: performance.now() - tAll0,
  };

  return { result, transfers };
}
