import { Cartesian3 } from './Cartesian3';
import { Cartographic } from './Cartographic';

/**
 * 「贴着地表」判定与贴地线段地面弦长上限的唯一事实来源（2026-11-27 从
 * `src/scene/groundDepthBias.ts` 原样下沉到数学层）。
 *
 * 为什么放在 `src/math/`：`PolylineGeometry` 沿地表加密时要判定「一段的两端是否
 * 都贴地」，而几何模块不 import `src/scene/`（见其 `sampleHeight` 选项的注释——
 * 用回调保持分层干净）；`src/math/` 是最底层，谁都可以 import。`src/scene/
 * groundDepthBias.ts` 再从这里 re-export，既有 import 方（`EntityVisualizer` /
 * `Model` / 各 spec）一行都不用改。本文件只依赖 `src/math/` 内部——数学层不向上层
 * import，赤道半径取 `Cartesian3.EARTH_RADIUS`（与 `Measure.EARTH_SCALE` 同为
 * 6378137.0，搬过来前后数值逐位相同）。
 *
 * 大白话：一个点算不算「在地面上」，看它离 WGS84 椭球面多高（大地高）；贴着地面
 * 画的线每段最长能拉多长，看一段直弦的中点会比地面低多少（弦高）——低得太多，
 * 线就沉到影像下面、被深度测试吃掉。
 *
 * 术语：
 * - 归一化 ECEF：赤道半径 = 1，1 单位 = 6378137 米；
 * - 大地高（geodetic height）：沿椭球法线到 WGS84 椭球面的距离，米；
 * - 弦高（sag）：一段长 L 的直线弦的中点离球面的距离 ≈ L² / (8R)。
 */

/**
 * 「贴着地表」的大地高上限（米）：|大地高| 不超过它的点算在地表上。非贴地的
 * 线 / 面输出顶点在输入位置上（半径 = 1 + height 的单位球面），中纬度的大地高
 * 约 +5~7 km（约 3.9° 纬度以内才落到 100 m 内）——100 m 远低于这个量级。
 */
export const GROUND_HEIGHT_LIMIT_METRES = 100;

/**
 * 贴地线段的地面弧长上限（米）：直线弦的中点比球面低 L² / (8R)，5 公里 → 0.49 m，
 * 低于地表图元深度偏置的 δ_min（1.5 m，含两侧顶点 f32 量化 ≤ 0.99 m）；
 * 7.1 公里的弦就已低近 1 m。贴地 / 近地折线按它加密后，整条线才都落在偏置盖得住的范围内。
 */
export const GROUND_CHORD_MAX_LENGTH_METRES = 5000;

/**
 * 归一化 ECEF 点相对 WGS84 椭球面的大地高（米）。`Cartographic.fromCartesian` 吃
 * 米制 ECEF、吐归一化高度（1 单位 = 赤道半径），所以进出各乘 / 除一次赤道半径。
 * 非有限坐标的结果同样非有限（在 {@link isNearGround} 里落成「不在地表」）。
 */
export function geodeticHeightMetres(x: number, y: number, z: number, result?: Cartographic): number {
  const scale = Cartesian3.EARTH_RADIUS; // = Measure.EARTH_SCALE（数学层不 import analysis）
  return Cartographic.fromCartesian(new Cartesian3(x * scale, y * scale, z * scale), result).height * scale;
}

/**
 * 归一化 ECEF 点是否贴着地表：|大地高| ≤ {@link GROUND_HEIGHT_LIMIT_METRES}。
 * 非有限坐标（退化几何）一律判「不是」——宁可不偏置。`result` 可传入复用的
 * Cartographic，批量抽查时不反复分配。
 */
export function isNearGround(position: Cartesian3, result?: Cartographic): boolean {
  return Math.abs(geodeticHeightMetres(position.x, position.y, position.z, result)) <= GROUND_HEIGHT_LIMIT_METRES;
}
