/**
 * ForestInstances - 森林实例布点 + 剔除格排序 + 记录打包（纯 CPU，不碰 GPU）。
 *
 * 大白话：在一块以某个经纬度为锚点、东西南北各 `halfSizeM` 米的方形地里「种树」——先铺一张
 * 稍密一点的抖动网格（每格最多一株、格内随机偏移），再用一张缓慢起伏的噪声图把约四分之一的
 * 地方挖成林间空地；每棵树的位置、朝向、大小、色调种子压成 20 个字节，并按 128 m 一格
 * 从近到远排好，渲染时整格整格地剔除 / 绘制。
 *
 * 专业版：
 * - 布点 = 抖动网格（候选密度 1.5×，格内均匀抖动 0.9）× 二维 value noise（值噪声，格点哈希
 *   做 smoothstep 双线性插值，波长 460 m；< 0.35 留空）。候选格按「乘法置换」的伪随机顺序遍历
 *   （`cell = (a·t) mod N`，a 与 N 互素），凑满 `count` 即停——多出的候选是散布全区的随机抽稀，
 *   而不是在区域北缘留一条空带；万一噪声挖得太狠不够数，换种子再铺更密的一轮（最多 6 轮）；
 * - 全部随机数走种子 LCG（`createLcg`），同种子逐字节相同；`heightAt` 只对最终入选的每株调用
 *   一次（次数 = count）；
 * - 位置 = `enuToEcefNormalized(lon0, lat0, e, n, h) − 锚点`（归一化 ECEF 相对偏移，f32 足够：
 *   10 km ≈ 1.6e-3，1 ulp ≈ 1 mm）；
 * - 记录 20 B：`f32×3 posRel` | `u32 yawScale`（低 16 位 yaw = 值·2π/65536，高 16 位
 *   scale = 值·4/65535，量化步长 6e-5）| `u32 data`（低 8 位 variant，8–15 / 16–23 位 = 地表法线的
 *   八面体编码 x / z（锚点 ENU：x 东、z 北，单位向量映射到 [−1, 1] 再量化成 8 位），高 8 位色调种子）；
 *   地表法线供远景「树冠受光随坡向调明暗」（`ForestMarchShader` 解码），缺省 = 天向（平地）；
 * - 剔除格：`cellSizeM` 一格，计数排序后记录按格连续；`cells[i] = { first, count, center, radiusM, nearM }`，
 *   `center` = 格内记录质心的绝对归一化 ECEF（f64），`radiusM` = 质心到最远记录的距离 + `treeRadiusM`
 *   （树冠外扩，页面按树包围球 × 最大 scale 给）；
 * - 远景 LOD 环带：`scaleRange` 把同一份替身放大、`innerSizeM` 挖掉里面那圈，再用 `mergeForestData` 与近景
 *   合成一片——几公里外一棵树只有几个像素，放大后的林冠在屏幕上与近景一样密；
 * - 地表法线（`normalAt`）量化成八面体 2 × 8 位存进记录，着色器据此让树冠受光随坡向调明暗；
 * - 第 7 轮：`clearingJitter`（空地毛边：留空圆有效半径只向外随 13 m 噪声在 1.0r~1.30r 起伏，圆内仍保证留空）与 `annuli` + `annulusThreshold`
 *   （只在圆环带里布点、17 m 噪声成丛，且跳过毛边留空圆内部）——给空地边缘一圈成丛的矮灌木 / 幼树（配 `scaleRange` 0.26~0.68）。
 * - 第 8 轮：`scaleRamp`（径向尺度渐变：尺度随取整坐标 c 从 from 线性增到 —— 方形内孔时 c = max(|e|,|n|)，否则为半径 ——
 *   再乘 [0.86, 1.14] 抖动；候选接受概率 (from/base)² → 局部密度 ∝ 1/scale²，冠幅与株距同比例放大，林冠保持闭合）。
 *   远景环从近景量级尺度起步 → 和近景之间没有尺度台阶（消掉空中机位里近景方区的直线 / 直角接缝）。
 *   性能：毛边噪声只对落在「毛边最大半径」内的候选算、留空圆 / 圆环带先做包围盒粗筛、候选下标增量步进
 *   （同种子输出不变）；幼林段只需覆盖环带自身的小方区（页面用 SHRUB_HALF_M = 860），布点 4.8 s → ~0.2 s。
 */

import {
  EARTH_SEMI_MAJOR_M,
  createLcg,
  enuBasis,
  type EnuFrame,
  type Vec3,
} from './VegetationPlacement';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { FOREST_VARIANT_WEIGHTS, TREE_VARIANT_COUNT } from './ProceduralTree';

/** 每条实例记录字节数：posRel f32 + yawScale u32 + data u32。 */
export const FOREST_RECORD_BYTES = 20;
/** 近景实例缓冲容量（条）：相机周围 `nearMeshM + nearMeshBandM` 圆内的株数上限，超出部分按变体等比截断、留在替身带。 */
export const FOREST_NEAR_CAPACITY = 1024;
/** 适用近景真网格的最大尺度：远景 LOD 环的巨型替身（scale > 1.6）始终走替身（与 WGSL `SHADOW_MAX_SCALE` 同值）。 */
export const FOREST_NEAR_MAX_SCALE = 1.6;
/** 近景分段的变体槽数（= 树变体数；记录里更大的 variant 位夹到最后一槽）。 */
export const FOREST_NEAR_VARIANTS = TREE_VARIANT_COUNT;
/** 缺省剔除格边长（米）。 */
export const DEFAULT_FOREST_CELL_M = 128;
/** 缺省剔除格包围球的树冠外扩（米）。 */
export const DEFAULT_FOREST_TREE_RADIUS_M = 16;
/** 密度噪声阈值：低于它的位置留空（林间空地）。 */
export const DEFAULT_FOREST_DENSITY_THRESHOLD = 0.35;
/** 密度噪声波长（米）。 */
const DENSITY_WAVELENGTH_M = 460;
/** 尺度范围缺省值：0.65~1.5（第 6 轮从 0.7~1.45 再拉宽：树高 / 树龄差更大，山坡与空中更读得出单株、破「花椰菜同形」）。 */
export const FOREST_SCALE_MIN = 0.65;
export const FOREST_SCALE_MAX = 1.5;
/** 尺度可表示上限（16 位定点 `值·4/65535`）：远景 LOD 环用它放大成「巨型替身」。 */
export const FOREST_SCALE_LIMIT = 4;
/** 尺度缺省分布对应的跨度（偏小 / 偏大尾段与钟形宽度都按实际跨度 / 它等比缩放）。 */
const SCALE_BASE_SPAN = FOREST_SCALE_MAX - FOREST_SCALE_MIN;
/** scale 的 16 位定点：值·65535 / 4（与 WGSL `place()` 的 `f32(高 16 位)·4/65535` 成对）。 */
const SCALE_QUANTUM = 4 / 65535;

const DEG = Math.PI / 180;
const TWO_PI = Math.PI * 2;
const M_PER_DEG_LAT = 111132.95;
const M_PER_DEG_LON_EQ = 111319.49;
/** 候选网格相对目标株数的密度倍数（噪声会否掉约 1/4 的候选）。 */
const CANDIDATE_FACTOR = 1.5;
/** 径向尺度渐变时的尺度抖动区间（乘在渐变 base 上）。 */
const RAMP_JITTER: readonly [number, number] = [0.86, 1.14];
const MAX_ATTEMPTS = 6;

/** 布点选项（前四项必填）。 */
export interface ForestInstanceOptions {
  /** 锚点经度（度）。 */
  lon0: number;
  /** 锚点纬度（度）。 */
  lat0: number;
  /** 区域半边长（米，> 0）：区域 = 锚点 ± halfSizeM（东 / 北方向）。 */
  halfSizeM: number;
  /** 株数（≥ 0 的整数，结果恰好这么多）。 */
  count: number;
  /** 地面高程（米）：`(lonDeg, latDeg) => 米`，必须是确定性的纯函数。 */
  heightAt: (lonDeg: number, latDeg: number) => number;
  /** 随机种子（整数，缺省 1）。 */
  seed?: number;
  /** 剔除格边长（米，> 0，缺省 128）。 */
  cellSizeM?: number;
  /** 剔除格包围球的树冠外扩（米，≥ 0，缺省 16）。 */
  treeRadiusM?: number;
  /** 密度噪声阈值（0–1，缺省 0.35；0 = 不留空地）。 */
  densityThreshold?: number;
  /** 尺度范围 `[min, max]`（0 < min ≤ max ≤ `FOREST_SCALE_LIMIT`；缺省 `[0.7, 1.35]`）：远景 LOD 环放大成巨型替身。 */
  scaleRange?: readonly [number, number];
  /** 内孔半边长（米，0 ≤ 值 < halfSizeM；缺省 0）：`|e|`、`|n|` 都小于它的位置不种树 → 在方形环带里布点。 */
  innerSizeM?: number;
  /** 候选网格初始密度倍数（> 0，缺省 1.5）：设大些可让环带（内孔 / 留空会否掉候选）一轮凑满。 */
  candidateFactor?: number;
  /** 明确留空的圆（相对锚点的东 / 北米数 + 半径，米）：例如机位脚下的林间小空地。 */
  clearings?: readonly ForestClearing[];
  /** 地表法线（度 → 锚点 ENU 单位向量 `[x 东, y 天, z 北]`；缺省 = 平地天向）。只对入选的每株调用一次。 */
  normalAt?: (lonDeg: number, latDeg: number) => Vec3;
  /** 树种构成（与 `FOREST_VARIANT_WEIGHTS` 同长、非负、和 > 0；缺省 60/25/15）：远景环可偏针叶（深色）以破同形。 */
  variantWeights?: readonly number[];
  /**
   * 空地毛边（第 7 轮，0~0.3，缺省 0 = 整齐圆）：留空圆的**有效半径** = `radiusM·(1 + 1.5·j·noise(e, n, 13 m))`
   * （j = 0.2 时 1.0r~1.30r）→ 只向外被 13 m 尺度噪声咬出毛边，圆内（原点留空区）仍保证无树（多个圆叠成的空地内部不长树）；
   * 把眼平看空地的「笔直林墙基线」打散。
   */
  clearingJitter?: number;
  /**
   * 圆环带布点（第 7 轮）：候选只落在任一圆环 `rMin ≤ dist ≤ rMax` 内（相对锚点 ENU 米）——给空地边缘的矮灌木 / 幼树用
   * （配 `scaleRange` 0.3~0.5 复用现有变体）。可与 `clearingJitter` / `clearings` 叠加：落在（毛边后的）留空圆内的候选
   * 一律剔除 → 几个圆叠成的空地外缘环带互相咬进对方圆内的那部分不长灌木，空地中心仍是干净的亮斑。
   */
  annuli?: readonly ForestAnnulus[];
  /** 圆环带内的成丛阈值（0~1，缺省 0.4）：17 m 尺度值噪声低于它的位置不种 → 灌木一丛一丛而不是一圈密篱。 */
  annulusThreshold?: number;
  /**
   * 径向尺度渐变（第 8 轮，远景 LOD 环用）：尺度随 `c` 从 `fromM` 处的 `from` 线性增到 `toM` 处的 `to`，
   * `c = max(|e|, |n|)`（内孔是方形环带时，即到内孔边缘的切比雪夫距离）或 `hypot(e, n)`（无方形内孔时，径向距离）；
   * 实际尺度再乘 [0.86, 1.14] 的随机抖动。候选接受概率 `(from / base)²` → 局部密度按 1/scale² 递减，
   * 冠幅放大多少、株距就放大多少，林冠保持闭合；内孔边缘处 `base = from` 与近景同量级 → 近景 ↔ 远景没有尺度台阶。
   * 给出本项时忽略 `scaleRange`。
   */
  scaleRamp?: ForestScaleRamp;
}

/** 径向尺度渐变（米 / 倍数）：见 `ForestInstanceOptions.scaleRamp`。 */
export interface ForestScaleRamp {
  fromM: number;
  toM: number;
  from: number;
  to: number;
}

/** 圆环带：中心（相对锚点的东 / 北米数）+ 内 / 外半径（米）。 */
export interface ForestAnnulus {
  eM: number;
  nM: number;
  rMin: number;
  rMax: number;
}

/** 明确留空的圆：中心（相对锚点的东 / 北米数）+ 半径（米）。 */
export interface ForestClearing {
  eM: number;
  nM: number;
  radiusM: number;
}

/** 剔除格：一段连续的记录 + 包围球。 */
export interface ForestCell {
  /** 本格第一条记录的下标。 */
  first: number;
  /** 本格记录数（> 0）。 */
  count: number;
  /** 格内记录质心的绝对归一化 ECEF（f64）。 */
  center: Vec3;
  /** 包围球半径（米）：质心到最远记录的距离 + treeRadiusM。 */
  radiusM: number;
  /** 相机到本格包围球的最近距离（米；渲染 pass 每帧写）。 */
  nearM: number;
}

/** 森林锚点：实例位置相对它存储。 */
export interface ForestAnchor {
  lon0: number;
  lat0: number;
  halfSizeM: number;
  /** 锚点（椭球面 h = 0）的绝对归一化 ECEF（f64）。 */
  center: Vec3;
  /** 锚点的 ENU 基（东 / 北 / 天，归一化 ECEF 方向）。 */
  enu: EnuFrame;
}

/** 布点结果：记录缓冲 + 剔除格表 + 锚点。 */
export interface ForestData {
  /** 株数（= 记录数）。 */
  readonly count: number;
  /** `count × 20 B` 的记录（按剔除格从左下到右上的格序连续排列）。 */
  readonly records: ArrayBuffer;
  /** 非空剔除格（按 `first` 升序，首尾相接覆盖全部记录）。 */
  readonly cells: readonly ForestCell[];
  readonly anchor: ForestAnchor;
  readonly cellSizeM: number;
  readonly treeRadiusM: number;
  readonly seed: number;
}

/** 解包后的一条记录（只读视图，数值已还原）。 */
export interface ForestRecordView {
  /** 相对锚点的归一化 ECEF 偏移。 */
  posRel: Vec3;
  /** 朝向（弧度，绕天向）。 */
  yaw: number;
  /** 尺度倍率。 */
  scale: number;
  /** 变体序号（低 8 位）。 */
  variant: number;
  /** 色调种子（8 位，0–255）。 */
  seed: number;
  /** 地表法线（锚点 ENU 单位向量 `[x 东, y 天, z 北]`；记录里是八面体 8 位 × 2 量化）。 */
  terrainNormal: Vec3;
}

/** 整数格点哈希 → [0, 1)（乘法 - 移位混合，无分配）。 */
function latticeHash(ix: number, iy: number, seed: number): number {
  let h = Math.imul(ix | 0, 0x27d4eb2d) ^ Math.imul(iy | 0, 0x165667b1) ^ Math.imul(seed | 0, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/** 二维 value noise（值噪声）：格点哈希 + smoothstep 双线性插值，输出 [0, 1]；`waveM` = 波长（米）。 */
function valueNoiseM(e: number, n: number, waveM: number, seed: number): number {
  const fx = e / waveM;
  const fy = n / waveM;
  const ix = Math.floor(fx);
  const iy = Math.floor(fy);
  const tx = fx - ix;
  const ty = fy - iy;
  const sx = tx * tx * (3 - 2 * tx);
  const sy = ty * ty * (3 - 2 * ty);
  const a = latticeHash(ix, iy, seed);
  const b = latticeHash(ix + 1, iy, seed);
  const c = latticeHash(ix, iy + 1, seed);
  const d = latticeHash(ix + 1, iy + 1, seed);
  const top = a + (b - a) * sx;
  const bot = c + (d - c) * sx;
  return top + (bot - top) * sy;
}

/** 密度噪声（波长 460 m；缺省阈值 0.35 下把约四分之一的地方挖成林间空地）。 */
function valueNoise(e: number, n: number, seed: number): number {
  return valueNoiseM(e, n, DENSITY_WAVELENGTH_M, seed);
}

/** 欧几里得最大公约数（乘法置换的互素校验）。 */
function gcd(a: number, b: number): number {
  let x = a;
  let y = b;
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

/**
 * 尺度分布：5% 偏小（min ~ min+0.08k）、5% 偏大（max−0.10k ~ max），其余 90% 走 3 个均匀数之和的
 * 钟形分布（宽度固定 0.31；中心 = 范围中点 − 0.25：第 6 轮范围 0.65~1.5 下钟形落在 0.82~1.13、均值 ≈ 0.99，
 * 约 89% 的个体落在 0.85~1.1）。k = 实际跨度 / 缺省跨度（只用于两端尾段）。
 */
function sampleScale(rng: () => number, min: number, max: number): number {
  const k = (max - min) / SCALE_BASE_SPAN;
  const r = rng();
  let s: number;
  if (r < 0.05) s = min + 0.08 * k * rng();
  else if (r < 0.10) s = (max - 0.10 * k) + 0.10 * k * rng();
  else s = (0.5 * (min + max) - 0.25) + 0.31 * ((rng() + rng() + rng()) / 3);
  return Math.min(max, Math.max(min, s));
}

/**
 * 上半球单位向量 → 八面体两个字节（与 WGSL `terrainNormal` 的解码成对）：ENU 分量 (x 东, y 天, z 北)，
 * `e = x / (|x| + y + |z|)`、`n = z / (|x| + y + |z|)`——上半球里 `|e| + |n| ≤ 1`，解码端
 * `y = 1 − |e| − |n|` 后单位化即还原；再量化成 `round((v·0.5 + 0.5)·255)`（角分辨率约 0.5°）。
 */
function encodeNormalOct(normal: Vec3, out: Uint8Array): void {
  const len = Math.hypot(normal[0], normal[1], normal[2]);
  if (!(len > 1e-9) || !Number.isFinite(len)) { out[0] = 128; out[1] = 128; return; } // 零向量 / 非有限 → 退化平地
  const inv = 1 / len;
  const nx = normal[0] * inv;
  const ny = Math.max(normal[1] * inv, 0);
  const nz = normal[2] * inv;
  const denom = Math.abs(nx) + ny + Math.abs(nz);
  const q = (v: number): number => Math.min(255, Math.max(0, Math.round((Math.min(1, Math.max(-1, v)) * 0.5 + 0.5) * 255)));
  out[0] = q(nx / denom);
  out[1] = q(nz / denom);
}

/**
 * 变体抽样：按 `weights` 累加分布取区间（缺省 `FOREST_VARIANT_WEIGHTS`：阔叶 60% / 高窄阔叶 25% / 云杉 15%）。
 */
function sampleVariant(rng: () => number, weights: readonly number[]): number {
  const r = rng();
  let acc = 0;
  for (let v = 0; v < weights.length; v++) {
    acc += weights[v];
    if (r < acc) return v;
  }
  return weights.length - 1;
}

/**
 * 校验树种构成（非空数组、与 `FOREST_VARIANT_WEIGHTS` 同长、每项有限且 ≥ 0、和 > 0）并归一化。
 *
 * @returns 归一化后的权重（和为 1；未给时即 `FOREST_VARIANT_WEIGHTS` 的拷贝）
 * @throws TypeError / RangeError 入参非法
 */
function resolveVariantWeights(weights: readonly number[] | undefined): number[] {
  if (weights === undefined) return [...FOREST_VARIANT_WEIGHTS];
  if (!Array.isArray(weights)) throw new TypeError('variantWeights 须为与 FOREST_VARIANT_WEIGHTS 同长的数值数组');
  if (weights.length !== FOREST_VARIANT_WEIGHTS.length) {
    throw new RangeError(`variantWeights 须与 FOREST_VARIANT_WEIGHTS 同长（${FOREST_VARIANT_WEIGHTS.length}），收到 ${weights.length}`);
  }
  let sum = 0;
  for (const w of weights) {
    if (!Number.isFinite(w) || w < 0) throw new RangeError(`variantWeights 每项须为 ≥ 0 的有限数，收到 ${w}`);
    sum += w;
  }
  if (!(sum > 0)) throw new RangeError('variantWeights 之和须 > 0');
  // 和已在 1 附近（1e-12）就原样保留字面量（缺省 60/25/15 与旧行为逐位一致）；否则按比例归一
  return Math.abs(sum - 1) <= 1e-12 ? [...weights] : weights.map((w) => w / sum);
}

/**
 * 生成森林实例（确定性；结果恰好 `count` 条记录）。
 *
 * @throws RangeError / TypeError 入参非法、`heightAt` 返回非有限数、或密度阈值过高凑不满株数
 */
export function buildForestInstances(options: ForestInstanceOptions): ForestData {
  if (!options || typeof options !== 'object') throw new TypeError('buildForestInstances: 缺少 options');
  const { lon0, lat0, halfSizeM, count, heightAt } = options;
  if (!Number.isFinite(lon0) || lon0 < -180 || lon0 > 180) {
    throw new RangeError(`buildForestInstances: lon0 须为 [-180, 180] 内的有限数，收到 ${lon0}`);
  }
  if (!Number.isFinite(lat0) || lat0 < -90 || lat0 > 90) {
    throw new RangeError(`buildForestInstances: lat0 须为 [-90, 90] 内的有限数，收到 ${lat0}`);
  }
  if (!(halfSizeM > 0) || !Number.isFinite(halfSizeM)) {
    throw new RangeError(`buildForestInstances: halfSizeM 须为正有限数，收到 ${halfSizeM}`);
  }
  if (!Number.isInteger(count) || count < 0) {
    throw new RangeError(`buildForestInstances: count 须为 ≥ 0 的整数，收到 ${count}`);
  }
  if (typeof heightAt !== 'function') throw new TypeError('buildForestInstances: 缺少 heightAt(lonDeg, latDeg)');
  const seed = options.seed ?? 1;
  if (!Number.isInteger(seed)) throw new RangeError(`buildForestInstances: seed 须为整数，收到 ${seed}`);
  const cellSizeM = options.cellSizeM ?? DEFAULT_FOREST_CELL_M;
  if (!(cellSizeM > 0) || !Number.isFinite(cellSizeM)) {
    throw new RangeError(`buildForestInstances: cellSizeM 须为正有限数，收到 ${cellSizeM}`);
  }
  const treeRadiusM = options.treeRadiusM ?? DEFAULT_FOREST_TREE_RADIUS_M;
  if (!(treeRadiusM >= 0) || !Number.isFinite(treeRadiusM)) {
    throw new RangeError(`buildForestInstances: treeRadiusM 须为 ≥ 0 的有限数，收到 ${treeRadiusM}`);
  }
  const densityThreshold = options.densityThreshold ?? DEFAULT_FOREST_DENSITY_THRESHOLD;
  if (!(densityThreshold >= 0 && densityThreshold <= 1)) {
    throw new RangeError(`buildForestInstances: densityThreshold 须在 [0, 1]，收到 ${densityThreshold}`);
  }
  const [scaleMin, scaleMax] = options.scaleRange ?? [FOREST_SCALE_MIN, FOREST_SCALE_MAX];
  if (!(scaleMin > 0) || !(scaleMax >= scaleMin) || !(scaleMax <= FOREST_SCALE_LIMIT)) {
    throw new RangeError(
      `buildForestInstances: scaleRange 须满足 0 < min ≤ max ≤ ${FOREST_SCALE_LIMIT}，收到 [${scaleMin}, ${scaleMax}]`,
    );
  }
  const innerSizeM = options.innerSizeM ?? 0;
  if (!(innerSizeM >= 0) || !(innerSizeM < halfSizeM)) {
    throw new RangeError(`buildForestInstances: innerSizeM 须在 [0, halfSizeM)，收到 ${innerSizeM}`);
  }
  const candidateFactor = options.candidateFactor ?? CANDIDATE_FACTOR;
  if (!(candidateFactor > 0) || !Number.isFinite(candidateFactor)) {
    throw new RangeError(`buildForestInstances: candidateFactor 须为正有限数，收到 ${candidateFactor}`);
  }
  const clearings = options.clearings ?? [];
  for (const c of clearings) {
    if (!c || !Number.isFinite(c.eM) || !Number.isFinite(c.nM) || !(c.radiusM > 0) || !Number.isFinite(c.radiusM)) {
      throw new RangeError('buildForestInstances: clearings 每项须为 { eM, nM, radiusM > 0 } 的有限数');
    }
  }
  const normalAt = options.normalAt;
  if (normalAt !== undefined && typeof normalAt !== 'function') {
    throw new TypeError('buildForestInstances: normalAt 须为函数 (lonDeg, latDeg) => [east, up, north]');
  }
  const variantWeights = resolveVariantWeights(options.variantWeights);
  // 第 7 轮：空地毛边 + 圆环带（林缘矮灌木 / 幼树）。先全部校验，再进入布点循环
  const clearingJitter = options.clearingJitter ?? 0;
  if (!(clearingJitter >= 0 && clearingJitter <= 0.3) || !Number.isFinite(clearingJitter)) {
    throw new RangeError(`buildForestInstances: clearingJitter 须在 [0, 0.3]，收到 ${clearingJitter}`);
  }
  const annuli = options.annuli ?? [];
  for (const ring of annuli) {
    if (!ring || !Number.isFinite(ring.eM) || !Number.isFinite(ring.nM)
      || !(ring.rMin >= 0) || !Number.isFinite(ring.rMin) || !(ring.rMax > ring.rMin) || !Number.isFinite(ring.rMax)) {
      throw new RangeError('buildForestInstances: annuli 每项须为 { eM, nM, rMin ≥ 0, rMax > rMin } 的有限数');
    }
  }
  const annulusThreshold = options.annulusThreshold ?? 0.4;
  if (!(annulusThreshold >= 0 && annulusThreshold < 1) || !Number.isFinite(annulusThreshold)) {
    throw new RangeError(`buildForestInstances: annulusThreshold 须在 [0, 1)，收到 ${annulusThreshold}`);
  }
  // 第 8 轮：径向尺度渐变（远景 LOD 环：从内孔边缘的 near 级尺度随半径渐增到放大倍数 × to，密度按 1/scale² 递减）
  const rampOpt = options.scaleRamp;
  let ramp: { fromM: number; invSpan: number; from: number; to: number } | null = null;
  if (rampOpt !== undefined) {
    const { fromM, toM, from, to } = rampOpt;
    if (![fromM, toM, from, to].every((v) => typeof v === 'number' && Number.isFinite(v))
      || !(fromM >= 0) || !(toM > fromM) || !(from > 0) || !(to >= from) || !(to <= FOREST_SCALE_LIMIT)) {
      throw new RangeError(`buildForestInstances: scaleRamp 须为 { fromM ≥ 0, toM > fromM, 0 < from ≤ to ≤ ${FOREST_SCALE_LIMIT} } 的有限数`);
    }
    ramp = { fromM, invSpan: 1 / (toM - fromM), from, to };
  }

  const enu = enuBasis(lon0, lat0);
  const anchorCenter: Vec3 = [0, 0, 0];
  ecefFromLonLatHeight(lon0, lat0, 0, anchorCenter);
  const anchor: ForestAnchor = { lon0, lat0, halfSizeM, center: anchorCenter, enu };
  if (count === 0) {
    return { count: 0, records: new ArrayBuffer(0), cells: [], anchor, cellSizeM, treeRadiusM, seed };
  }

  const invR = 1 / EARTH_SEMI_MAJOR_M;
  // 米 ↔ 度：与 VegetationPlacement 同一换算（锚点纬度处每度经度长度按 cos 缩）
  const mPerDegLon = M_PER_DEG_LON_EQ * Math.cos(lat0 * DEG);
  const [ex, ey, ez] = enu.east;
  const [nx, ny, nz] = enu.north;
  const [ux, uy, uz] = enu.up;
  const [ax, ay, az] = anchorCenter;
  const side = 2 * halfSizeM;

  // ── 1. 布点：按候选遍历顺序写入暂存记录，凑满 count 即停 ──────────────────────
  const records = new ArrayBuffer(count * FOREST_RECORD_BYTES);
  const f32 = new Float32Array(records);
  const u32 = new Uint32Array(records);
  const noiseSeed = (Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) | 0;
  const edgeSeed = (noiseSeed ^ 0x2545f491) | 0;     // 空地毛边噪声的种子（与密度噪声、圆环带噪声互不相同）
  const annulusSeed = (noiseSeed ^ 0x68e31da4) | 0;
  const edgeMax = 1 + 1.5 * clearingJitter;           // 毛边最大半径倍率（粗筛用）
  // 第 8 轮性能：留空圆 / 圆环带的包围盒粗筛（幼林环带只占 1.95 km 方区的 ~0.2%，此前 470 万候选都要逐个过 4 圆 × 2 轮的属性读取）
  let clE0 = Infinity, clE1 = -Infinity, clN0 = Infinity, clN1 = -Infinity;
  for (const c of clearings) {
    const rr = c.radiusM * edgeMax;
    if (c.eM - rr < clE0) clE0 = c.eM - rr;
    if (c.eM + rr > clE1) clE1 = c.eM + rr;
    if (c.nM - rr < clN0) clN0 = c.nM - rr;
    if (c.nM + rr > clN1) clN1 = c.nM + rr;
  }
  let anE0 = Infinity, anE1 = -Infinity, anN0 = Infinity, anN1 = -Infinity;
  for (const ring of annuli) {
    if (ring.eM - ring.rMax < anE0) anE0 = ring.eM - ring.rMax;
    if (ring.eM + ring.rMax > anE1) anE1 = ring.eM + ring.rMax;
    if (ring.nM - ring.rMax < anN0) anN0 = ring.nM - ring.rMax;
    if (ring.nM + ring.rMax > anN1) anN1 = ring.nM + ring.rMax;
  }
  let emitted = 0;
  let factor = candidateFactor;
  const oct = new Uint8Array([128, 128]); // 地表法线八面体两个字节（缺省 128,128 ≈ 天向）
  for (let attempt = 0; attempt < MAX_ATTEMPTS && emitted < count; attempt++) {
    emitted = 0;
    const nSide = Math.max(1, Math.round(Math.sqrt(count * factor)));
    const cellE = side / nSide;
    const total = nSide * nSide;
    // 乘法置换遍历（a 与 total 互素）：截断留下的空缺在全区均匀散布，而不是北缘一条空带
    let a = total > 1 ? (Math.floor(total * 0.6180339887) | 1) : 1;
    while (total > 1 && gcd(a, total) !== 1) a = (a + 2) % total || 1;
    const rng = createLcg((seed + attempt * 7919) >>> 0);
    // 第 8 轮性能：下标增量步进（ci += a，越界减一次 total）代替每个候选一次 (a·t) % total —— 与乘法置换逐值相同；
    // 在任何 continue 之前先步进，被剔除的候选不会漏加
    let ci = 0;
    for (let t = 0; t < total && emitted < count; t++) {
      const gi = ci % nSide;
      const gj = (ci - gi) / nSide;
      ci += a;
      if (ci >= total) ci -= total;
      // 格内均匀抖动 0.9（相对格边）
      const e = -halfSizeM + (gi + 0.5 + (rng() - 0.5) * 0.9) * cellE;
      const n = -halfSizeM + (gj + 0.5 + (rng() - 0.5) * 0.9) * cellE;
      // 内孔（方形环带布点）与明确留空的圆：在噪声与随机数消耗之前剔除 → 同样的种子结果确定
      if (innerSizeM > 0 && Math.abs(e) < innerSizeM && Math.abs(n) < innerSizeM) continue;
      if (clearings.length > 0 && e >= clE0 && e <= clE1 && n >= clN0 && n <= clN1) {
        let cleared = false;
        for (let q = 0; q < clearings.length; q++) {
          const c = clearings[q];
          const de = e - c.eM;
          const dn = n - c.nM;
          const d2 = de * de + dn * dn;
          // 第 8 轮性能：先按「毛边最大半径」粗筛（毛边只向外 → d ≥ r·(1+1.5j) 一定没被咬到）→ 绝大多数候选不再算毛边噪声。
          // 此前每个候选 × 每只圆都先算一次 valueNoiseM：5000 株幼林的 700 万候选要跑 4.8 s（首帧就绪 8.7 s 的根因）
          const rMax = c.radiusM * edgeMax;
          if (d2 >= rMax * rMax) continue;
          // 空地毛边（clearingJitter > 0）：有效半径只向外随 13 m 尺度噪声起伏：1.0r ~ 1.30r（j = 0.2）
          const edge = clearingJitter > 0 ? 1 + 1.5 * clearingJitter * valueNoiseM(e, n, 13, edgeSeed) : 1;
          const rr = c.radiusM * edge;
          if (d2 < rr * rr) { cleared = true; break; }
        }
        if (cleared) continue;
      }
      if (densityThreshold > 0 && valueNoise(e, n, noiseSeed) < densityThreshold) continue;
      // 圆环带：只落在任一圆环内，且 17 m 尺度噪声 ≥ 阈值（成丛）
      if (annuli.length > 0) {
        if (!(e >= anE0 && e <= anE1 && n >= anN0 && n <= anN1)) continue;   // 包围盒外（绝大多数候选）
        let inside = false;
        for (let q = 0; q < annuli.length; q++) {
          const ring = annuli[q];
          const de = e - ring.eM;
          const dn = n - ring.nM;
          const d2 = de * de + dn * dn;
          if (d2 >= ring.rMin * ring.rMin && d2 <= ring.rMax * ring.rMax) { inside = true; break; }
        }
        if (!inside) continue;
        if (annulusThreshold > 0 && valueNoiseM(e, n, 17, annulusSeed) < annulusThreshold) continue;
      }
      const yaw = rng() * TWO_PI;
      let scale: number;
      if (ramp) {
        // 径向尺度渐变：base 随坐标线性增；候选接受概率 (from/base)² → 密度 ∝ 1/scale²；尺度再乘 ±14% 抖动
        const coord = innerSizeM > 0 ? Math.max(Math.abs(e), Math.abs(n)) : Math.sqrt(e * e + n * n);
        const u = Math.min(1, Math.max(0, (coord - ramp.fromM) * ramp.invSpan));
        const base = ramp.from + (ramp.to - ramp.from) * u;
        if (rng() * base * base > ramp.from * ramp.from) continue;
        scale = Math.min(FOREST_SCALE_LIMIT, base * (RAMP_JITTER[0] + (RAMP_JITTER[1] - RAMP_JITTER[0]) * rng()));
      } else {
        scale = sampleScale(rng, scaleMin, scaleMax);
      }
      const variant = sampleVariant(rng, variantWeights);
      const tint = Math.floor(rng() * 256) & 0xff;
      const lon = lon0 + e / mPerDegLon;
      const lat = lat0 + n / M_PER_DEG_LAT;
      const h = heightAt(lon, lat);
      if (!Number.isFinite(h)) {
        throw new RangeError(`buildForestInstances: heightAt(${lon}, ${lat}) 返回非有限数 ${h}`);
      }
      if (normalAt) encodeNormalOct(normalAt(lon, lat), oct);
      const o5 = emitted * 5;
      // posRel = (东·e + 北·n + 天·h) / R（归一化 ECEF，相对锚点）
      f32[o5] = (ex * e + nx * n + ux * h) * invR;
      f32[o5 + 1] = (ey * e + ny * n + uy * h) * invR;
      f32[o5 + 2] = (ez * e + nz * n + uz * h) * invR;
      const yaw16 = Math.round((yaw / TWO_PI) * 65536) & 0xffff;
      const scale16 = Math.min(65535, Math.max(0, Math.round(scale / SCALE_QUANTUM)));
      u32[o5 + 3] = (yaw16 | (scale16 << 16)) >>> 0;
      // data：低 8 位 variant | 8–15 位 坡向八面体 x（东）| 16–23 位 z（北）| 高 8 位色调种子
      u32[o5 + 4] = (variant | (oct[0] << 8) | (oct[1] << 16) | (tint << 24)) >>> 0;
      emitted++;
    }
    factor *= 1.6;
  }
  if (emitted < count) {
    throw new RangeError(
      `buildForestInstances: 密度阈值过高或内孔 / 留空过大，${MAX_ATTEMPTS} 轮仍未凑满 ${count} 株（只得到 ${emitted} 株）`,
    );
  }

  // ── 2. 剔除格：格号 = (东, 北) 落在哪一格；计数排序后记录按格连续 ──────────────
  const cellsPerSide = Math.max(1, Math.ceil(side / cellSizeM));
  const nCells = cellsPerSide * cellsPerSide;
  const counts = new Uint32Array(nCells);
  const cellOf = new Uint32Array(count);
  // 每格记录的位置和（f64；÷ 株数 = 质心相对锚点的归一化偏移）
  const sumX = new Float64Array(nCells);
  const sumY = new Float64Array(nCells);
  const sumZ = new Float64Array(nCells);
  const invCell = 1 / cellSizeM;
  const lastCell = cellsPerSide - 1;
  for (let r = 0; r < count; r++) {
    const o = r * 5;
    const px = f32[o];
    const py = f32[o + 1];
    const pz = f32[o + 2];
    // 由 posRel 反算东 / 北米数（ENU 基与偏移点积 × R）→ 格号
    const eM = (px * ex + py * ey + pz * ez) * EARTH_SEMI_MAJOR_M;
    const nM = (px * nx + py * ny + pz * nz) * EARTH_SEMI_MAJOR_M;
    const ci = Math.min(lastCell, Math.max(0, Math.floor((eM + halfSizeM) * invCell)));
    const cj = Math.min(lastCell, Math.max(0, Math.floor((nM + halfSizeM) * invCell)));
    const cid = cj * cellsPerSide + ci;
    cellOf[r] = cid;
    counts[cid]++;
    sumX[cid] += px;
    sumY[cid] += py;
    sumZ[cid] += pz;
  }
  // 前缀和 → 每格起始下标；按格散布到输出缓冲（5 个 32 位字逐个搬）
  const starts = new Uint32Array(nCells + 1);
  for (let c = 0; c < nCells; c++) starts[c + 1] = starts[c] + counts[c];
  const cursor = starts.slice(0, nCells);
  const sorted = new Uint32Array(count * 5);
  for (let r = 0; r < count; r++) {
    const dst = cursor[cellOf[r]]++;
    const s5 = r * 5;
    const d5 = dst * 5;
    sorted[d5] = u32[s5];
    sorted[d5 + 1] = u32[s5 + 1];
    sorted[d5 + 2] = u32[s5 + 2];
    sorted[d5 + 3] = u32[s5 + 3];
    sorted[d5 + 4] = u32[s5 + 4];
  }

  // ── 3. 格表：质心（f64，绝对归一化 ECEF）+ 包围球（最远记录 + 树冠外扩）────────
  const outF32 = new Float32Array(sorted.buffer);
  const cells: ForestCell[] = [];
  for (let c = 0; c < nCells; c++) {
    const cnt = counts[c];
    if (cnt === 0) continue;
    const first = starts[c];
    const mx = sumX[c] / cnt;
    const my = sumY[c] / cnt;
    const mz = sumZ[c] / cnt;
    let maxD2 = 0;
    const end = first + cnt;
    for (let k = first; k < end; k++) {
      const o = k * 5;
      const dx = outF32[o] - mx;
      const dy = outF32[o + 1] - my;
      const dz = outF32[o + 2] - mz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > maxD2) maxD2 = d2;
    }
    cells.push({
      first,
      count: cnt,
      center: [ax + mx, ay + my, az + mz],
      radiusM: Math.sqrt(maxD2) * EARTH_SEMI_MAJOR_M + treeRadiusM,
      nearM: 0,
    });
  }
  return {
    count,
    records: sorted.buffer as ArrayBuffer,
    cells,
    anchor,
    cellSizeM,
    treeRadiusM,
    seed,
  };
}

/** 解包第 `index` 条记录（数值已还原；`out` 给定时就地写入）。 */
export function readForestRecord(data: ForestData, index: number, out?: ForestRecordView): ForestRecordView {
  if (!Number.isInteger(index) || index < 0 || index >= data.count) {
    throw new RangeError(`readForestRecord: index 须为 [0, ${data.count - 1}] 内的整数，收到 ${index}`);
  }
  const byteOffset = index * FOREST_RECORD_BYTES;
  const pos = new Float32Array(data.records, byteOffset, 3);
  const words = new Uint32Array(data.records, byteOffset, 5);
  const packed = words[3];
  const word = words[4];
  const view: ForestRecordView = out ?? { posRel: [0, 0, 0], yaw: 0, scale: 1, variant: 0, seed: 0, terrainNormal: [0, 1, 0] };
  view.posRel[0] = pos[0];
  view.posRel[1] = pos[1];
  view.posRel[2] = pos[2];
  view.yaw = (packed & 0xffff) * (TWO_PI / 65536);
  view.scale = (packed >>> 16) * SCALE_QUANTUM;
  view.variant = word & 0xff;
  view.seed = word >>> 24;
  // 坡向八面体解码（与 WGSL `fs_main` 同式）：e、n ∈ [−1, 1]，天向分量 = 1 − |e| − |n|，再单位化
  const te = ((word >> 8) & 0xff) * (2 / 255) - 1;
  const tn = ((word >> 16) & 0xff) * (2 / 255) - 1;
  const tu = Math.max(1 - Math.abs(te) - Math.abs(tn), 0);
  const invLen = 1 / Math.max(Math.hypot(te, tu, tn), 1e-9);
  view.terrainNormal[0] = te * invLen;
  view.terrainNormal[1] = tu * invLen;
  view.terrainNormal[2] = tn * invLen;
  return view;
}

/**
 * 把同一锚点上分几次布的点（例如近景 + 两圈远景 LOD 环带）合成一片森林：记录按参数顺序首尾相接，
 * 格表的 `first` 顺次偏移，锚点区域取最大的半边长、树冠外扩取最大值。
 *
 * @throws TypeError / RangeError 空数组、锚点（经纬度）或格边长不一致、成员记录字节数与株数不符
 */
export function mergeForestData(parts: readonly ForestData[]): ForestData {
  if (!Array.isArray(parts) || parts.length === 0) throw new TypeError('mergeForestData: parts 须为非空数组');
  const first = parts[0];
  for (const part of parts) {
    if (!part || !part.anchor || !part.cells) throw new TypeError('mergeForestData: 成员不是 ForestData');
    if (Math.abs(part.anchor.lon0 - first.anchor.lon0) > 1e-12 || Math.abs(part.anchor.lat0 - first.anchor.lat0) > 1e-12) {
      throw new RangeError('mergeForestData: 各成员必须共用同一锚点（lon0 / lat0）');
    }
    if (part.cellSizeM !== first.cellSizeM) {
      throw new RangeError(`mergeForestData: 格边长须一致，收到 ${first.cellSizeM} 与 ${part.cellSizeM}`);
    }
    if (part.records.byteLength !== part.count * FOREST_RECORD_BYTES) {
      throw new RangeError('mergeForestData: 成员记录字节数与株数不符');
    }
  }
  let count = 0;
  for (const part of parts) count += part.count;
  const records = new ArrayBuffer(count * FOREST_RECORD_BYTES);
  const bytes = new Uint8Array(records);
  const cells: ForestCell[] = [];
  let offset = 0;
  let offsetTrees = 0;
  for (const part of parts) {
    bytes.set(new Uint8Array(part.records), offset);
    offset += part.records.byteLength;
    for (const cell of part.cells) {
      cells.push({
        first: cell.first + offsetTrees,
        count: cell.count,
        center: cell.center,
        radiusM: cell.radiusM,
        nearM: 0,
      });
    }
    offsetTrees += part.count;
  }
  let halfSizeM = first.anchor.halfSizeM;
  let treeRadiusM = first.treeRadiusM;
  for (const part of parts) {
    halfSizeM = Math.max(halfSizeM, part.anchor.halfSizeM);
    treeRadiusM = Math.max(treeRadiusM, part.treeRadiusM);
  }
  return {
    count,
    records,
    cells,
    anchor: { ...first.anchor, halfSizeM },
    cellSizeM: first.cellSizeM,
    treeRadiusM,
    seed: first.seed,
  };
}

/**
 * 近景真网格带的候选实例（纯 CPU）：选出「相机为心、`radiusM` 为半径」的圆内（锚点 ENU 平面上的
 * 水平距离，米）且尺度 ≤ `FOREST_NEAR_MAX_SCALE` 的记录下标，按变体分段写入 `out`。
 *
 * 大白话：离相机几十米内的树改画真模型。每帧先在 CPU 上把这一小圈里的树找出来：只翻格表里
 * 可能沾到圆的那些格（格包围球 + 半径的粗筛），格内逐条解码东 / 北米数做精确圆判定；找出来的
 * 记录下标按树种（变体）分段放好，后面一段就是一次 `drawIndexed`。
 *
 * 专业版：
 * - `out` 布局：`[0, 返回数)` 是记录下标，`[段0 的 start, 段0 的 end)`、`[段1 …)` … 首尾相接；
 *   段内下标严格递增（格按 `first` 升序、格内按记录顺序遍历）；
 * - `segments`（可选，长度 ≥ `2·FOREST_NEAR_VARIANTS`）写入每段 `[start, end)`；没有命中时全部为 0；
 * - 容量：选中数超过 `out.length` 时按各变体计数等比缩减段容量（余数从大到小补齐），先到先得，
 *   返回实际写入数（≤ `out.length`）；
 * - 确定性：结果只取决于 `data` 与入参，不分配（除调用方给的数组外零临时数组）；
 * - 非有限相机坐标抛 `RangeError`；`radiusM ≤ 0` / 非有限 / 空森林 / `out.length === 0` → 返回 0。
 */
export function selectNearInstances(
  data: ForestData,
  camE: number,
  camN: number,
  radiusM: number,
  out: Uint32Array,
  segments?: Uint32Array,
): number {
  if (!data || !data.cells || !data.records) throw new TypeError('selectNearInstances: 缺少 data');
  if (!out) throw new TypeError('selectNearInstances: 缺少 out');
  if (!Number.isFinite(camE) || !Number.isFinite(camN)) {
    throw new RangeError(`selectNearInstances: 相机 EN 坐标须为有限数，收到 (${camE}, ${camN})`);
  }
  if (segments && segments.length < 2 * FOREST_NEAR_VARIANTS) {
    throw new RangeError(`selectNearInstances: segments 长度须 ≥ ${2 * FOREST_NEAR_VARIANTS}，收到 ${segments.length}`);
  }
  const V = FOREST_NEAR_VARIANTS;
  if (segments) segments.fill(0, 0, 2 * V);
  if (!(radiusM > 0) || !Number.isFinite(radiusM) || data.count === 0 || out.length === 0) return 0;

  const enu = data.anchor.enu;
  const ex = enu.east[0], ey = enu.east[1], ez = enu.east[2];
  const nx = enu.north[0], ny = enu.north[1], nz = enu.north[2];
  const [ax, ay, az] = data.anchor.center;
  const R = EARTH_SEMI_MAJOR_M;
  const f32 = new Float32Array(data.records);
  const u32 = new Uint32Array(data.records);
  const r2 = radiusM * radiusM;
  // 尺度上限的 16 位定点阈值（与 WGSL `f32(高 16 位)·4/65535 ≤ SHADOW_MAX_SCALE` 同一取整口径）
  const scale16Max = Math.floor(FOREST_NEAR_MAX_SCALE / SCALE_QUANTUM + 1e-9);
  const counts = new Uint32Array(V);

  // ① 计数：格粗筛（格心到相机的水平距离 ≤ radiusM + 格包围球半径）→ 格内逐条圆判定
  for (let c = 0; c < data.cells.length; c++) {
    const cell = data.cells[c];
    const ox = cell.center[0] - ax, oy = cell.center[1] - ay, oz = cell.center[2] - az;
    const ce = (ox * ex + oy * ey + oz * ez) * R - camE;
    const cn = (ox * nx + oy * ny + oz * nz) * R - camN;
    const reach = radiusM + cell.radiusM;
    if (ce * ce + cn * cn > reach * reach) continue;
    const end = cell.first + cell.count;
    for (let i = cell.first; i < end; i++) {
      const o = i * 5;
      if ((u32[o + 3] >>> 16) > scale16Max) continue;
      const de = (f32[o] * ex + f32[o + 1] * ey + f32[o + 2] * ez) * R - camE;
      if (de * de > r2) continue;
      const dn = (f32[o] * nx + f32[o + 1] * ny + f32[o + 2] * nz) * R - camN;
      if (de * de + dn * dn > r2) continue;
      const v = Math.min(V - 1, u32[o + 4] & 0xff);
      counts[v]++;
    }
  }
  let total = 0;
  for (let v = 0; v < V; v++) total += counts[v];
  if (total === 0) return 0;

  // ② 段容量：放得下就用全部计数；放不下按比例缩减（最大余数法补齐）
  const caps = new Uint32Array(V);
  if (total <= out.length) {
    for (let v = 0; v < V; v++) caps[v] = counts[v];
  } else {
    let assigned = 0;
    for (let v = 0; v < V; v++) {
      caps[v] = Math.floor((out.length * counts[v]) / total);
      assigned += caps[v];
    }
    // 余量按「小数部分从大到小」补（同余数按变体下标升序，保证确定性）
    while (assigned < out.length) {
      let best = -1;
      let bestFrac = -1;
      for (let v = 0; v < V; v++) {
        if (caps[v] >= counts[v]) continue;
        const frac = (out.length * counts[v]) / total - caps[v];
        if (frac > bestFrac) { bestFrac = frac; best = v; }
      }
      if (best < 0) break;
      caps[best]++;
      assigned++;
    }
  }
  const starts = new Uint32Array(V);
  let run = 0;
  for (let v = 0; v < V; v++) { starts[v] = run; run += caps[v]; }
  const cursor = new Uint32Array(V);

  // ③ 写入：同一次格 / 记录遍历顺序 → 段内下标递增
  for (let c = 0; c < data.cells.length; c++) {
    const cell = data.cells[c];
    const ox = cell.center[0] - ax, oy = cell.center[1] - ay, oz = cell.center[2] - az;
    const ce = (ox * ex + oy * ey + oz * ez) * R - camE;
    const cn = (ox * nx + oy * ny + oz * nz) * R - camN;
    const reach = radiusM + cell.radiusM;
    if (ce * ce + cn * cn > reach * reach) continue;
    const end = cell.first + cell.count;
    for (let i = cell.first; i < end; i++) {
      const o = i * 5;
      if ((u32[o + 3] >>> 16) > scale16Max) continue;
      const de = (f32[o] * ex + f32[o + 1] * ey + f32[o + 2] * ez) * R - camE;
      if (de * de > r2) continue;
      const dn = (f32[o] * nx + f32[o + 1] * ny + f32[o + 2] * nz) * R - camN;
      if (de * de + dn * dn > r2) continue;
      const v = Math.min(V - 1, u32[o + 4] & 0xff);
      if (cursor[v] >= caps[v]) continue;
      out[starts[v] + cursor[v]] = i;
      cursor[v]++;
    }
  }
  if (segments) {
    for (let v = 0; v < V; v++) {
      segments[v * 2] = cursor[v] > 0 ? starts[v] : 0;
      segments[v * 2 + 1] = cursor[v] > 0 ? starts[v] + cursor[v] : 0;
    }
  }
  let outCount = 0;
  for (let v = 0; v < V; v++) outCount += cursor[v];
  return outCount;   // ≤ Σ caps ≤ out.length
}
