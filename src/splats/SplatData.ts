// SplatData：3DGS 解码后数据布局与纯函数（波 1A 公共底座，Task 3/4/5/9/13 消费）。
// statics 每 16 f32 交错一个高斯：pos.xyz, opacity, scale.xyz, 0, rot.xyzw（已归一）, rgb, 0；
// sh 为 f16 打包的 u32 字流（SPLAT_SH_WORDS 下标 = 阶数，直流项除外）。

/** 排序与分批上传的分块粒度（每块高斯数）。 */
export const SPLAT_CHUNK = 1 << 18;
/** statics 每高斯 f32 数。 */
export const SPLAT_STATIC_FLOATS = 16;
/** 下标 = 阶数：每高斯球谐 u32 字数（直流项除外，含对齐空位）。 */
export const SPLAT_SH_WORDS: readonly number[] = [0, 8, 12, 24, 36];

export type SplatShDegree = 0 | 1 | 2 | 3 | 4;

/** 解码后的全部高斯数据。 */
export interface SplatData {
  count: number;
  maxShDegree: SplatShDegree;
  statics: Float32Array;
  sh: Uint32Array;
  center: readonly [number, number, number];
  boundsRadius: number;
  coordinateSystem: string | null;
  source: { format: 'ply' | 'spz'; version?: number };
}

export interface SplatDecodeOptions {
  maxShDegree?: SplatShDegree;
  onProgress?: (done: number, total: number) => void;
}

/** f32 与 u32 位视图共用的暂存缓冲（单线程读改写，无并发问题）。 */
const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/**
 * f32 → f16 位转换，IEEE 754 binary16，舍入到最近偶数（RTNE）。
 * 溢出归 ±无穷，下溢归 ±0，NaN 归静默 NaN 0x7e00（保留符号）。
 */
export function f32ToF16Bits(x: number): number {
  f32Scratch[0] = x;
  const bits = u32Scratch[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x7fffff;
  if (exp === 0xff) {
    return sign | (mant !== 0 ? 0x7e00 : 0x7c00);
  }
  const e = exp - 112; // half 偏置 15（= 127 − 112）
  if (e >= 0x1f) {
    return sign | 0x7c00; // 溢出 → ±无穷
  }
  if (e > 0) {
    // 规格数：尾数舍入到 10 位，进位溢入指数
    let m = mant >>> 13;
    const rest = mant & 0x1fff;
    if (rest > 0x1000 || (rest === 0x1000 && (m & 1) === 1)) {
      m++;
      if (m === 0x400) {
        m = 0;
        return e + 1 >= 0x1f ? sign | 0x7c00 : sign | ((e + 1) << 10);
      }
    }
    return sign | (e << 10) | m;
  }
  if (e < -10) {
    return sign; // 下溢 → ±0
  }
  // 半精度非规格数：右移 (14 − e) 位后舍入到最近偶数
  const s = 14 - e;
  const sig = (mant | 0x800000) >>> s;
  const rest = (mant | 0x800000) & ((1 << s) - 1);
  const tie = 1 << (s - 1);
  const m = rest > tie || (rest === tie && (sig & 1) === 1) ? sig + 1 : sig;
  return sign | m; // m 最大 0x400，自然溢入指数位 = 最小规格数
}

/**
 * f16 位 → f32 数值。非规格数重归一化；无穷 / NaN 原样映射。
 */
export function f16BitsToF32(bits: number): number {
  const sign = (bits & 0x8000) << 16;
  const exp = (bits >>> 10) & 0x1f;
  const mant = bits & 0x3ff;
  if (exp === 0) {
    if (mant === 0) {
      u32Scratch[0] = sign;
      return f32Scratch[0];
    }
    // 非规格数：值 = mant × 2^-24，找最高位 p 重归一化
    let p = 9;
    while ((mant & (1 << p)) === 0) p--;
    const frac = (mant - (1 << p)) << (23 - p);
    u32Scratch[0] = sign | ((p + 103) << 23) | frac;
    return f32Scratch[0];
  }
  if (exp === 0x1f) {
    u32Scratch[0] = sign | 0x7f800000 | (mant << 13);
    return f32Scratch[0];
  }
  u32Scratch[0] = sign | ((exp + 112) << 23) | (mant << 13);
  return f32Scratch[0];
}

/** 每高斯球谐系数逐个转 f16 打进 u32（低 16 位在前）；stride 内空位与未写半字清零。 */
export function packShF16(dst: Uint32Array, splat: number, degree: SplatShDegree, coeffs: ArrayLike<number>): void {
  const stride = SPLAT_SH_WORDS[degree];
  const base = splat * stride;
  const n = Math.min(coeffs.length, stride * 2);
  for (let w = 0; w < stride; w++) {
    const lo = w * 2 < n ? f32ToF16Bits(coeffs[w * 2]) : 0;
    const hi = w * 2 + 1 < n ? f32ToF16Bits(coeffs[w * 2 + 1]) : 0;
    dst[base + w] = ((hi << 16) | lo) >>> 0;
  }
}

/** packShF16 的逆：按 out.length 取前缀系数（低 16 位在前）。 */
export function unpackShF16(src: Uint32Array, splat: number, degree: SplatShDegree, out: Float32Array): void {
  const stride = SPLAT_SH_WORDS[degree];
  const base = splat * stride;
  const n = Math.min(out.length, stride * 2);
  for (let i = 0; i < n; i++) {
    const word = src[base + (i >>> 1)];
    out[i] = f16BitsToF32((i & 1) === 0 ? word & 0xffff : word >>> 16);
  }
}

/** 解析器输出的原始高斯数组（每高斯定长排布，支持数组与类型化数组）。 */
export interface SplatRawInput {
  positions: ArrayLike<number>; // 3/高斯
  scales: ArrayLike<number>; // 3/高斯
  rotations: ArrayLike<number>; // 4/高斯，x,y,z,w，未归一
  rgb: ArrayLike<number>; // 3/高斯
  opacity: ArrayLike<number>; // 1/高斯
  shDegree: SplatShDegree;
  shRest: ArrayLike<number> | null; // 3×(K−1)/高斯，系数优先；阶 0 传 null
}

/**
 * 由解析器原始数组构建 SplatData：f64 算包围盒中心与半径，
 * 位置减中心后落 f32，四元数归一（零四元数 → (0,0,0,1)），sh 打包 f16。
 */
export function buildSplatData(
  count: number,
  raw: SplatRawInput,
  meta: { coordinateSystem: string | null; source: SplatData['source'] },
): SplatData {
  // I1 / Ruling R15：声明了球谐阶数却没给 shRest 是自相矛盾输入——静默产出「maxShDegree>0
  // 但 sh 全空」的数据只会把真正的报错拖到渲染端，这里在入口直接拒绝。
  if (raw.shDegree > 0 && raw.shRest === null) {
    throw new Error('buildSplatData：声明了球谐阶数（shDegree > 0）却没给 shRest 系数');
  }
  const statics = new Float32Array(count * SPLAT_STATIC_FLOATS);

  // 包围盒中心：各轴 (min + max) / 2，全程 f64
  let minX = 0, minY = 0, minZ = 0, maxX = 0, maxY = 0, maxZ = 0;
  if (count > 0) {
    minX = minY = minZ = Infinity;
    maxX = maxY = maxZ = -Infinity;
    for (let i = 0; i < count; i++) {
      const x = raw.positions[i * 3];
      const y = raw.positions[i * 3 + 1];
      const z = raw.positions[i * 3 + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const cz = (minZ + maxZ) / 2;
  let r2Max = 0;
  for (let i = 0; i < count; i++) {
    const dx = raw.positions[i * 3] - cx;
    const dy = raw.positions[i * 3 + 1] - cy;
    const dz = raw.positions[i * 3 + 2] - cz;
    const r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > r2Max) r2Max = r2;
  }

  for (let s = 0; s < count; s++) {
    const o = s * SPLAT_STATIC_FLOATS;
    statics[o] = raw.positions[s * 3] - cx;
    statics[o + 1] = raw.positions[s * 3 + 1] - cy;
    statics[o + 2] = raw.positions[s * 3 + 2] - cz;
    statics[o + 3] = raw.opacity[s];
    statics[o + 4] = raw.scales[s * 3];
    statics[o + 5] = raw.scales[s * 3 + 1];
    statics[o + 6] = raw.scales[s * 3 + 2];
    // [o+7] 恒 0
    const qx = raw.rotations[s * 4];
    const qy = raw.rotations[s * 4 + 1];
    const qz = raw.rotations[s * 4 + 2];
    const qw = raw.rotations[s * 4 + 3];
    const qlen = Math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    let nx = 0, ny = 0, nz = 0, nw = 1;
    if (qlen > 0) {
      nx = qx / qlen;
      ny = qy / qlen;
      nz = qz / qlen;
      nw = qw / qlen;
    }
    statics[o + 8] = nx;
    statics[o + 9] = ny;
    statics[o + 10] = nz;
    statics[o + 11] = nw;
    statics[o + 12] = raw.rgb[s * 3];
    statics[o + 13] = raw.rgb[s * 3 + 1];
    statics[o + 14] = raw.rgb[s * 3 + 2];
    // [o+15] 恒 0
  }

  let sh = new Uint32Array(0);
  if (raw.shDegree > 0 && raw.shRest !== null) {
    const perSplat = 3 * ((raw.shDegree + 1) * (raw.shDegree + 1) - 1);
    sh = new Uint32Array(count * SPLAT_SH_WORDS[raw.shDegree]);
    const scratch = new Float32Array(perSplat);
    for (let s = 0; s < count; s++) {
      const src = s * perSplat;
      for (let i = 0; i < perSplat; i++) scratch[i] = raw.shRest[src + i];
      packShF16(sh, s, raw.shDegree, scratch);
    }
  }

  return {
    count,
    maxShDegree: raw.shDegree,
    statics,
    sh,
    center: [cx, cy, cz],
    boundsRadius: Math.sqrt(r2Max),
    coordinateSystem: meta.coordinateSystem,
    source: meta.source,
  };
}
