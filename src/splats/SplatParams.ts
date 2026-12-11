// SplatParams：3DGS 可调参数、缺省参数与常量（波 1B Task 8）。
// 消费方：Task 9 投影参考实现（params 逐字段读取）、波 2 SplatPass（写 SplatFrameParams uniform）。
// 数值出处：Radix `src/render/splatParams.ts:101-123`（本仓参考副本在 .omc/tmp/radix）。
// 缺省参数值摘自 sparkjsdev/radix `src/render/splatParams.ts`，MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.

/**
 * 3DGS 单帧可调参数（CPU 侧单一来源）。写入 SplatFrameParams uniform 时按契约拼 vec4：
 * params = (blurAmount, maxStdDev, minAlpha, falloff)，
 * params2 = (clipXY, minPixelRadius, maxPixelRadius, invEarthScale)。
 */
export interface SplatParams {
  /** 屏幕空间滤波的高斯模糊量（深度拟合的膨胀项）。 */
  blurAmount: number;
  /** σ 上限：单高斯的标准差上限（屏幕空间恒定上界 = 2√2 σ）。 */
  maxStdDev: number;
  /** 透明度下限：α 低于 0.5/255 即不可见。 */
  minAlpha: number;
  /** 边缘衰减指数（1 = 不衰减）。 */
  falloff: number;
  /** NDC 裁剪扩幅（1.4 = 扩 40%，防止零截断的假剔除）。 */
  clipXY: number;
  /** 最小像素半径（0 = 不设下限）。 */
  minPixelRadius: number;
  /** 最大像素半径：按字面封顶（0 即封零；R27-③。缺省 512 px 防近处糊屏）。 */
  maxPixelRadius: number;
  /** 基数排序键位宽：16 / 24 / 32（24 = 3 趟 × 8 位/趟）。 */
  sortBits: number;
}

/** 缺省值照搬 Radix（出处见文件头）；sortBits = 24 是精度/成本折衷（3 趟 8 位/趟）。 */
export const SPLAT_DEFAULT_PARAMS: Readonly<SplatParams> = {
  blurAmount: 0.3,
  maxStdDev: Math.sqrt(8),
  minAlpha: 0.5 / 255,
  falloff: 1,
  clipXY: 1.4,
  minPixelRadius: 0,
  maxPixelRadius: 512,
  sortBits: 24,
};

/**
 * 每分块参数 uniform 的绑定步长：SplatChunkParams 128 B，uniform 动态偏移必须 256 对齐，
 * 所以步长取 256 B（组 3 的三个绑定都带动态偏移；裁定 R26 前为组 4）。
 */
export const SPLAT_CHUNK_PARAM_BYTES = 256;

/**
 * 每实例打包的高斯四边形数：drawArgs = [6144 = 1024 × 6 索引, ceil(N / 1024) 实例, 0, 0, 0]
 * （计划 §绑定契约 write_draw_args 行）。
 */
export const SPLAT_QUADS_PER_INSTANCE = 1024;

/**
 * 基数排序块大小：compact / radix 派发 = ceil(N / 2048) 个工作组，blockHistograms = 256 × 块数。
 */
export const SPLAT_SORT_BLOCK = 2048;
