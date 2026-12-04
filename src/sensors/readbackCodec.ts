/**
 * readbackCodec.ts —— 深度/法向 GPU 读回解码与 base64 编码纯模块（Node / Worker / 主线程同源）。
 *
 * 所有函数无 DOM/WebGPU 依赖，可在 Worker 后台线程和 Node Vitest 中直接调用。
 */

import { EARTH_SCALE } from '../media/GimbalMath';
import { bytesToBase64 } from './pngEncoder';

/**
 * 深度线性化：归一化 [0,1] 深度 → 归一化视空间深度 → 米。
 * 纯函数（单测锚点）：d=0 → nearM，d=1 → farM，中间单调。
 */
export function linearizeDepthMeters(
  d: number,
  nearNorm: number,
  farNorm: number,
  earthScaleM: number = EARTH_SCALE,
): number {
  const n = nearNorm;
  const f = farNorm;
  const denom = f - d * (f - n);
  return ((f * n) / denom) * earthScaleM;
}

/**
 * 一步完成 depth32float GPU 读回缓冲（256B 行 stride）剥离 + 米制线性化。
 * 输出与原 `destrideBytes + linearizeDepthMeters` 逐元素 bit-exact 一致。
 */
export function linearizeDepthBuffer(
  raw: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
  nearNorm: number,
  farNorm: number,
  earthScaleM: number = EARTH_SCALE,
): Float32Array {
  const out = new Float32Array(width * height);
  const n = nearNorm;
  const f = farNorm;
  const fnScale = f * n;
  const fMinusN = f - n;

  // 若缓冲起始地址和 bytesPerRow 均 4 字节对齐，直接建立 Float32Array 视图零拷贝读取
  if ((raw.byteOffset & 3) === 0 && (bytesPerRow & 3) === 0) {
    const f32 = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength >> 2);
    const strideF32 = bytesPerRow >> 2;
    for (let y = 0; y < height; y++) {
      const srcRow = y * strideF32;
      const dstRow = y * width;
      for (let x = 0; x < width; x++) {
        const d = f32[srcRow + x]!;
        // 保持与 linearizeDepthMeters 完全一致的浮点运算顺序
        const denom = f - d * fMinusN;
        out[dstRow + x] = (fnScale / denom) * earthScaleM;
      }
    }
    return out;
  }

  // 非 4 字节对齐兜底：经 DataView 按小端读取 f32
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  for (let y = 0; y < height; y++) {
    const srcRow = y * bytesPerRow;
    const dstRow = y * width;
    for (let x = 0; x < width; x++) {
      const d = view.getFloat32(srcRow + x * 4, true);
      const denom = f - d * fMinusN;
      out[dstRow + x] = (fnScale / denom) * earthScaleM;
    }
  }
  return out;
}

/**
 * IEEE 754 binary16 位型 → JS number（F74 法向读回解码用）。
 * sign×2^(exp-15)×(1+m/1024)；exp=0 子正规 ±2^-14·m/1024（含 ±0）；
 * exp=31 → ±Inf（m=0）/NaN（m≠0）。纯函数（单测锚点）。
 */
export function f16ToF32(bits: number): number {
  const s = (bits >> 15) & 1;
  const exp = (bits >> 10) & 0x1f;
  const man = bits & 0x3ff;
  if (exp === 0) return (s ? -1 : 1) * man * 2 ** -24;
  if (exp === 0x1f) return man === 0 ? (s ? -1 : 1) * Infinity : NaN;
  return (s ? -1 : 1) * (1024 + man) * 2 ** (exp - 25);
}

/** 全 65536 种 f16 位型 → f32 预计算查表（256KB；与 f16ToF32 逐位一致，提速 ~10×）。 */
const F16_TO_F32_LUT = (() => {
  const lut = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) {
    lut[i] = f16ToF32(i);
  }
  return lut;
})();

/**
 * G-Buffer normal 附件读回字节（rgba16float，256B 行 stride）→ xyz f32 平面。
 * 每像素 4×f16：xyz 进输出（行主序、左上原点，length = w*h*3），a 通道丢弃。
 */
export function decodeNormalReadback(
  raw: Uint8Array,
  w: number,
  h: number,
  bytesPerRow: number,
): Float32Array {
  const out = new Float32Array(w * h * 3);
  if ((raw.byteOffset & 1) === 0 && (bytesPerRow & 1) === 0) {
    const raw16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength >> 1);
    const stride16 = bytesPerRow >> 1;
    for (let y = 0; y < h; y++) {
      const rowBase = y * stride16;
      const dstRow = y * w * 3;
      for (let x = 0; x < w; x++) {
        const p = rowBase + x * 4;
        const di = dstRow + x * 3;
        out[di] = F16_TO_F32_LUT[raw16[p]!]!;
        out[di + 1] = F16_TO_F32_LUT[raw16[p + 1]!]!;
        out[di + 2] = F16_TO_F32_LUT[raw16[p + 2]!]!;
      }
    }
    return out;
  }

  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  for (let y = 0; y < h; y++) {
    const rowBase = y * bytesPerRow;
    const dstRow = y * w * 3;
    for (let x = 0; x < w; x++) {
      const p = rowBase + x * 8;
      const di = dstRow + x * 3;
      out[di] = F16_TO_F32_LUT[view.getUint16(p, true)]!;
      out[di + 1] = F16_TO_F32_LUT[view.getUint16(p + 2, true)]!;
      out[di + 2] = F16_TO_F32_LUT[view.getUint16(p + 4, true)]!;
    }
  }
  return out;
}

/** Float32Array → base64（高性能查表法，与旧 f32ToBase64 逐字符一致）。 */
export function f32ToBase64(arr: Float32Array): string {
  return bytesToBase64(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
}
