// 移植自 sparkjsdev/radix `src/core/sort.ts`，MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.
/**
 * 3D 高斯泼溅排序键：把「到相机的距离」压成一个整数键，键升序（小键在前）即从远到近
 * （back-to-front）绘制顺序，供半透明高斯的正确混合。
 *
 * 键的构造沿用 Radix：f 为距离的 IEEE 754 位模式；q 随距离单调不减；键 = (2^bits − 1) ^ q
 * 再钳到最大有效键。距离越大 → q 越大 → 键越小，因此按键升序排即从远到近。无效键（全 1）
 * 独占最高一个 8 位数字位，保证它排在所有有效键之后。
 */

/** 排序键位宽（与 Radix SortKeyBits 一致）。 */
export type SplatSortBits = 16 | 24 | 32;

const FLOAT_BITS_INFINITY = 0x7f800000;

/** 16 位键覆盖的最低 float 位模式（距离 2^-32）。 */
const KEY16_LO = 95 << 23;
/** 16 位键覆盖的最高 float 位模式（略低于距离 2^32）。 */
const KEY16_HI = (159 << 23) - 1;

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** 返回最大有效键：0xff · 2^(bits−8) − 1（最高 8 位数字位留给无效键）。 */
const validMax = (bits: SplatSortBits): number => 0xff * 2 ** (bits - 8) - 1;

/**
 * 无效键（全 1）：非有限（NaN / ±Inf）、负距离，以及调用方裁掉的泼溅都用它，
 * 排到队尾最后画（裁剪语义由调用方决定）。
 *
 * 照 Radix：负数的 float 位模式带符号位，≥ 0x7f800000，与 NaN / +Inf 一同落在无效判定内。
 */
export function splatInvalidKey(bits: SplatSortBits): number {
  return 2 ** bits - 1;
}

/**
 * 计算距离的排序键。
 *
 * @param distance 到相机的距离。非有限值与负数（位模式 ≥ 0x7f800000）给无效键。
 * @param bits 键位宽 16 / 24 / 32。
 */
export function splatSortKey(distance: number, bits: SplatSortBits): number {
  const mask = splatInvalidKey(bits);
  f32[0] = distance;
  const f = u32[0];
  if (!(f < FLOAT_BITS_INFINITY)) {
    return mask;
  }

  const q =
    bits === 32
      ? f
      : bits === 24
        ? f >>> 7
        : (Math.min(Math.max(f, KEY16_LO), KEY16_HI) - KEY16_LO) >>> 13;
  // q 随距离不减，故键升序 = 从远到近；无效键独占最高 8 位数字位。
  return Math.min((mask ^ q) >>> 0, validMax(bits));
}
