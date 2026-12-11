// 移植自 sparkjsdev/radix（`src/render/projection.tsl.ts`、`src/core/encoding.ts`），MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.
/**
 * 投影字编解码：投影阶段把每个高斯的「画在哪、多深、多大、什么颜色」压成 4 个 32 位字
 * （16 字节）交给绘制阶段。本模块是这些字段的 JS 参考实现（对照答案）——投影参考实现
 * （Task 9）与真机探针都是拿它当对照答案核对 GPU 输出。导出名与签名须与简报 Interfaces 一字不差。
 */
/** NDC 定点范围 [-2, 2]。 */
const NDC_RANGE = 2;
/** log2 尺度量化区间 [LOG_SCALE_MIN, LOG_SCALE_MAX]（照 Radix projection.tsl.ts:61-62）。 */
const LOG_SCALE_MIN = -4;
const LOG_SCALE_MAX = 12;
/**
 * 20 位深度键的下限：float32 位模式 0x38800000 = 2^-14。
 * 20 位 = 5 位指数 + 15 位尾数，覆盖 [2^-14, 2^18) 的正浮点值（-viewZ，正 = 相机前方）。
 */
const DEPTH_LO = 113 << 23;
/** 12 位 log 尺度码域 1..4095；0 号码永不写出（零字可标记剔除的界）。 */
const LOG12_TOP = 2 ** 12 - 2;

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** float → uint32 位模式（floatBitsToUint）。 */
function floatBitsToUint(v: number): number {
  f32[0] = v;
  return u32[0];
}

/** uint32 位模式 → float（uintBitsToFloat）。 */
function uintBitsToFloat(bits: number): number {
  u32[0] = bits;
  return f32[0];
}

/**
 * NDC 定点 16 位：[-2, 2] → [0, 65535]，1 LSB ≈ 6.1e-5；中点 0 → 32768，越界钳位。
 */
export function encodeFixed16(v: number): number {
  const s = ((v + NDC_RANGE) / (2 * NDC_RANGE)) * 65535 + 0.5;
  return Math.min(Math.max(Math.floor(s), 0), 65535);
}

/** encodeFixed16 的逆：code/65535 × 4 − 2。 */
export function decodeFixed16(code: number): number {
  return (code / 65535) * (2 * NDC_RANGE) - NDC_RANGE;
}

/** NDC 打包成一个字：低 16 位 x、高 16 位 y；>>> 0 归一化成 uint32（y 码 ≥ 0x8000 时
 * `<< 16` 会置符号位把字顶成负 int32，GPU / 参考是 uint 语义）。 */
export function encodeNdc(x: number, y: number): number {
  return (encodeFixed16(x) | (encodeFixed16(y) << 16)) >>> 0;
}

/** encodeNdc 的逆。 */
export function decodeNdc(word: number): [number, number] {
  return [decodeFixed16(word & 0xffff), decodeFixed16(word >>> 16)];
}

/**
 * 视深度压 20 位（0..0xfffff）：取 −viewZ 的 float32 位模式，钳到 [DEPTH_LO, 145<<23−1)
 * （即 [2^-14, 2^18)），减下限加半 ULP 偏置 128 后截掉低 8 位（四舍五入）。
 * 负 viewZ（相机前方）→ 正键；viewZ 为正（相机后方）或超上限时钳位饱和。
 */
export function encodeDepth20(viewZ: number): number {
  const f = Math.min(Math.max(floatBitsToUint(-viewZ), DEPTH_LO), (145 << 23) - 1);
  return Math.min((f - DEPTH_LO + 128) >>> 8, 0xfffff);
}

/**
 * encodeDepth20 的逆：低 20 位左移回位模式加下限还原 float32。返回**正的**视深度（米）
 * ——Radix 的 TSL 版会再取负还原 viewZ，本参考实现按简报契约返回正深度。
 */
export function decodeDepth20(code: number): number {
  return uintBitsToFloat((code << 8) + DEPTH_LO);
}

/**
 * 2D 包络角 12 位：[0, π) 周期映射（π 与 0 同码——椭圆朝向在 π 与 0 相同），四舍五入取整。
 */
export function encodeAngle12(angle: number): number {
  return Math.floor(((angle / Math.PI) * 4096 + 0.5)) & 0xfff;
}

/** encodeAngle12 的逆：code/4096 × π。 */
export function decodeAngle12(code: number): number {
  return (code / 4096) * Math.PI;
}

/**
 * 尺度 log2 量化 12 位：log2(scale) 钳到 [-4, 12]，归一化到 0..4094 四舍五入，再 +1 → 码域
 * 1..4095。0 号码永不写出，零字可标记剔除；outward 语义（界外扩）暂不需要，照默认 inward。
 */
export function encodeLogScale12(scale: number): number {
  const normalized =
    ((Math.min(Math.max(Math.log2(Math.max(scale, 1e-20)), LOG_SCALE_MIN), LOG_SCALE_MAX) -
      LOG_SCALE_MIN) /
      (LOG_SCALE_MAX - LOG_SCALE_MIN)) *
    LOG12_TOP;
  return Math.min(Math.max(Math.floor(normalized + 0.5), 0), LOG12_TOP) + 1;
}

/** encodeLogScale12 的逆：2^((code−1)/4094 × 16 − 4)。 */
export function decodeLogScale12(code: number): number {
  return 2 ** (((code - 1) / LOG12_TOP) * (LOG_SCALE_MAX - LOG_SCALE_MIN) + LOG_SCALE_MIN);
}

/**
 * 不透明度压字节：opacity × 128 四舍五入、钳 [0, 255] 后至少 1（128 = 1.0；0 号码留给剔除）。
 */
export function encodeOpacity8(opacity: number): number {
  return Math.max(Math.floor(Math.min(Math.max(opacity * 128, 0), 255) + 0.5), 1);
}

/** encodeOpacity8 的逆：code/128。 */
export function decodeOpacity8(code: number): number {
  return code / 128;
}

/**
 * 共享指数 RGB：8 位幅值 ×3 + 各 1 位符号 ×3 + 5 位共享指数，共 32 位。
 * 指数 base = clamp(ceil(log2(maxAbs)) + 15, 0, 31)（零向量给 base 15）；
 * 幅值 = round(|v| × 255 × 2^(15−base)) 钳 255（|v|×(255·2^-e) 是精确积，GPU 同式）。
 */
export function encodeExtRgb(r: number, g: number, b: number): number {
  const maxAbs = Math.max(Math.abs(r), Math.abs(g), Math.abs(b));
  const base = Math.max(0, Math.min(31, (maxAbs > 0 ? Math.ceil(Math.log2(maxAbs)) : 0) + 15));
  const scale = 255 * 2 ** (15 - base);
  const mr = Math.min(255, Math.round(Math.abs(r) * scale));
  const mg = Math.min(255, Math.round(Math.abs(g) * scale));
  const mb = Math.min(255, Math.round(Math.abs(b) * scale));
  const signs = (r < 0 ? 1 : 0) | (g < 0 ? 2 : 0) | (b < 0 ? 4 : 0);
  return (mr | (mg << 8) | (mb << 16) | (((base << 3) | signs) << 24)) >>> 0;
}

/**
 * encodeExtRgb 的逆。unit = 2^(指数−15)/255；字节 × unit × 符号（符号位 24/25/26 分别对应
 * r/g/b 的负号）。
 */
export function decodeExtRgb(word: number): [number, number, number] {
  const unit = 2 ** (((word >>> 27) & 0x1f) - 15) / 255;
  return [
    (word & 0xff) * unit * (word & 0x1000000 ? -1 : 1),
    ((word >>> 8) & 0xff) * unit * (word & 0x2000000 ? -1 : 1),
    ((word >>> 16) & 0xff) * unit * (word & 0x4000000 ? -1 : 1),
  ];
}

/**
 * 投影输出的一组 4 个 32 位字（每高斯 16 字节）。字段到字的布局由投影参考实现（Task 9）
 * 按 Radix 投影词布局定义，本模块只定义容器类型。
 */
export interface SplatWords {
  w0: number;
  w1: number;
  w2: number;
  w3: number;
}
