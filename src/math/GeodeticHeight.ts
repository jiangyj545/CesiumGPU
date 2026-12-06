import { Cartesian3 } from './Cartesian3';
import { Cartographic } from './Cartographic';
import { Ellipsoid } from './Ellipsoid';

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

// ── 贴地图元按地形起伏自适应细分（2026-11-28）─────────────────────────────────
//
// 大白话：贴地的线 / 面是「在一些点上量地形高度、把点贴到地表、点与点之间连直线」。
// 固定间距的加密（折线每段 ≥ 32 份且每份 ≤ 5 公里、多边形按最长边）只管「每份多长」，
// 不管地形起伏：两个点之间若隔着一道山脊，直线就从山体内部穿过去，被地形埋掉
// （22 公里正俯视下，山地里的贴地线是一道明显的虚线）。自适应细分只在地形弯得
// 厉害的地方加点——看一段线 / 一个三角形「两端（角）贴地后连出来的直线 / 平面」
// 在中点（质心）处离真实地形多远（偏差），超过阈值就一分为二（四），递归到不
// 超过为止；平地上偏差恒为 0，一个点都不加。
//
// 术语：
// - 采样器：`sampleHeight(lon, lat) → 米`（经纬度为度）；
// - 中点 / 质心偏差：|真实地形高程 − 两端（角）高程的线性插值|，即直线 / 平面片
//   在该处的高度误差；
// - 预算：每条折线 / 每个多边形允许的采样点 / 三角形上限，用完即停（保留较粗结果）。
//
// 常量放这里（而不是各自的几何文件）与 `GROUND_CHORD_MAX_LENGTH_METRES` 同理：
// 几何模块与 `src/scene/` 的检查 / 页面探针都可能引用，数学层谁都能 import。

/**
 * 折线：一段在四分点 / 中点 / 四分之三点三处探针（第三轮起；原只测中点）任一的偏差
 * （米）超过它就把这一段一分为二。第三轮起 1.0 → 0.5：独立检查实测 P4 机位有一个点比
 * 渲染面低 0.7 米——所在段的中点偏差 1.07 米刚过 1.0 没细分；对凸 / 凹剖面和单峰地形，
 * 三处探针都在阈值内时整段弦离地形的最大误差约为阈值的 1.1–1.4 倍（≤ 0.7 米），落在
 * 地表图元深度偏置 δ_min（1.5 米，见 `src/scene/groundDepthBias.ts`）盖得住的范围内。
 * 采样器已是微秒级直查，收紧可承受。
 */
export const CLAMP_DEVIATION_METRES = 0.5;
/**
 * 折线：地面长度不超过它的段不再细分（米）。是细分的下限：长 L 的段中点偏差 ≈
 * 横跨这段的坡度变化 × L / 8（h″·L²/8），25 米的段要坡度变化 16% 才到 0.5 米阈值
 * ——继续切只是白白加顶点；也保证尖峰地形下递归会停。第三轮起 50 → 25：西陵峡陡坡
 * 上 35–60 米短段的弦中点偏差仍有 1–5 米（ArcGIS z12 格距约 130 米，一格内两个三角形
 * 不共面），下限收到 25 米才切得动。
 */
export const CLAMP_MIN_SEGMENT_METRES = 25;
/**
 * 折线：自适应细分的递归深度上限（相对均匀细分的子段计）。均匀子段 ≤ 5 公里，
 * 切 10 层后 ≤ 4.9 米，早于深度触顶就落到最小段长上——这里是安全阀。
 */
export const CLAMP_MAX_DEPTH = 10;
/**
 * 折线：每条折线的采样预算（次，含均匀细分）。每次采样 = 一次采样器调用；用完就
 * 停止细分、保留较粗的结果，点数与采样器调用都不会无限增长。
 */
export const CLAMP_MAX_SAMPLES = 16_384;
/**
 * 多边形：三角形的探针（第三轮起：质心 + 三条边中点共 4 处；原只测质心）任一的偏差
 * （米）超过它就一分为四。
 *
 * 第六轮（2026-12-06）起 3.0 → 1.0，**与地表图元的深度偏置挂钩**：贴地面与地形做深度测试
 * （`depthCompare: 'less'`）时，平面片比地形低的地方只有落后不超过偏置
 * （`GROUND_DEPTH_BIAS_MIN_METRES` = 1.5 米，`src/scene/groundDepthBias.ts`——本层不 import
 * `src/scene/`，数值关系写在这里）才赢得过；落后更多就是地形从面里「戳出来」的空洞。
 * 3 米的阈值意味着探针处就允许落后 3 米，再加上探针之间 / 探针没量到的地形网格顶点处
 * 更大的落后——实测（合成双峰山地 z12、4 公里斜视）面在近侧山坡上被戳出一排排洞，偏置
 * 开着也只盖住 90% 的投影面积。1.0 米给偏置留出 0.5 米：探针之间没量到的最大落后、
 * 面向 / 背向相机的坡向差、两侧顶点的 f32 量化（≤ 0.33 米）。同一数据改成 1.0 米后
 * 覆盖率 0.90 → 1.00（正俯视 0.92 → 1.00），三角形数 1447 → 5093、建几何 35 毫秒。
 *
 * 比折线的阈值（0.5 米）宽：面在屏幕上是一块颜色，亚米级的落后仍能盖住；且多边形的
 * 三角形数随面积增长，贴地面还会随地形流送反复重建，阈值不能太紧。边中点与切点同一
 * 位置、相邻三角形共享，经记忆化平均每个三角形只多约 1.5 次采样。
 */
export const CLAMP_TRIANGLE_DEVIATION_METRES = 1.0;
/**
 * 多边形：地面尺寸（最长边，米）不超过它的三角形不再细分。同 {@link CLAMP_MIN_SEGMENT_METRES}
 * 是细分下限。第六轮（2026-12-06）起 150 → 60：贴地多边形的顶点落在**被渲染的地形网格**
 * 上（`sampleRenderedHeight` 在网格三角形内重心插值），平面片的三个顶点若落在同一个地形
 * 三角形里，平面片与地形共面、深度偏置一定赢；跨过地形网格的边 / 顶点时才有落后，量级
 * ≈ 网格边两侧的坡度差 × 平面片边长 / 4。z12 地形网格的格距约 130 米（quantized-mesh
 * 65 点、合成地形 65 点都一样），150 米下限时平面片比地形三角形还大、几乎每片都跨好几
 * 条网格边：丘陵上落后几米（14 页实测像素覆盖率 76%）。取格距的一半（60 米），大多数
 * 平面片整个落在单个地形三角形里。代价是切得动的地方三角形数 ≈ (150 / 60)² ≈ 6 倍，
 * 由采样预算 / 墙钟时间上限兜底。
 */
export const CLAMP_MIN_TRIANGLE_METRES = 60;
/**
 * 多边形：**主预算**——每个多边形每次建几何期间采样器的调用上限（次，环顶点贴地、
 * 最长边细分的中点、质心偏差细分的质心与切点都算；同一点记忆化只采一次）。用完就
 * 停止细分、剩余三角形保持，不整轮重采。第三轮（2026-11-28）起取代「三角形数 ≤
 * 120000 否则阈值翻倍从头再来」：那种按三角形计的预算让 14 页 0.6°×0.4° 的面首建
 * 12 秒 / 9 万次采样、换机位后重建 480 秒。60000 次 × 微秒级采样 ≈ 几十毫秒。
 */
export const CLAMP_MAX_POLYGON_SAMPLES = 60_000;
/**
 * 多边形：叶三角形数的**硬上限**（安全阀，与采样预算并行生效）：质心偏差细分
 * 每轮开始前与红细分中都查。约为最长边细分安全阀（100 万）的 1/8：一个面 12 万个
 * 三角形，重建一次的采样与内存都可控。
 */
export const CLAMP_MAX_TRIANGLES = 120_000;
/**
 * 多边形：细分轮数的上限。第六轮起细分**按层推进**（每轮每个红叶子只切一刀，见
 * `PolygonGeometry._refineByClampDeviation`），轮数 ≈ 最深的那棵细分树的层数再加绿补切
 * 子三角形的补判轮数：贴地缺省 5 公里切到 60 米 6 轮、50 公里 10 轮，这里留了余量。
 * 触到即停（剩余叶子保持），是防死循环的安全阀：尺寸下限保证有限轮内收敛。
 */
export const CLAMP_TRIANGLE_MAX_ROUNDS = 16;
/**
 * 贴地自适应细分的**墙钟时间上限**（毫秒，折线与多边形共用，第四轮起）：进入细分时记
 * `performance.now()`，之后每做一次探针 / 红判定前检查已用时间，达到上限就按「不细分」
 * 处理（剩余段 / 叶子保持）。与采样预算并行、谁先到谁停：采样预算决定最坏采样次数，
 * 时间上限决定最坏耗时——与机器速度、采样器单次成本的解耦靠后者（第四轮复检：60 公里
 * 机位流送期多边形每次重建最大 414 毫秒 = 60000 次采样 × 7 微秒，上限要求 100 毫秒）。
 * 可用 `clampTimeBudgetMs` 选项覆盖；`Infinity` 关闭（测试用它保证确定性），`0` = 不做
 * 自适应细分。
 */
export const CLAMP_TIME_BUDGET_MS = 80;
/**
 * 时间上限的时钟检查间隔：每做这么多次探针 / 红判定才读一次 `performance.now()`
 * （读时钟本身约 0.1 微秒，但也不必每次读；64 次探针远小于 1 毫秒）。
 */
export const CLAMP_TIME_CHECK_INTERVAL = 64;

/**
 * 贴地点的「径向高」（米）：`Measure.clampToTerrain` 输出的点 = 椭球面点（参数
 * 纬度）× (1 + h / 赤道半径)，这里按同一式子从坐标反推 h——它正是采样器返回的
 * 高程。自适应细分要比较「两端（角）高程的平均」与「中点（质心）处的高程」，
 * 用本函数从贴地点取高程就不必把采样过的点再采一遍。
 *
 * 与 {@link geodeticHeightMetres} 的大地高不是一个口径（径向缩放 ≠ 沿法线抬升，
 * 且那边走 `Cartographic.fromCartesian` 的牛顿迭代）；贴地链路的对账要按这一口径。
 * 零向量 / 非有限坐标返回 NaN：细分判定里 `NaN > 阈值` 恒为假 = 不细分。
 * 本函数只依赖 `src/math/`：第一偏心率平方取 `Ellipsoid.WGS84` 的两半径之比
 * （6356752.3142 / 6378137.0，与 `Measure.POLAR_RATIO` 同式同值）。
 */
export function radialHeightMetres(x: number, y: number, z: number): number {
  const magnitude = Math.sqrt(x * x + y * y + z * z);
  if (!Number.isFinite(magnitude) || magnitude <= 1e-15) {
    return Number.NaN;
  }
  const radii = Ellipsoid.WGS84.radii;
  const ratio = radii.z / radii.x; // = Measure.POLAR_RATIO
  const e2 = 1 - ratio * ratio;
  // 参数纬度（与 clampToTerrain 同式：tanφ = z / ((1−e²)·hypot(x, y))，模长因子约掉）。
  const sinLat = Math.sin(Math.atan2(z / (1 - e2), Math.hypot(x, y)));
  const n = 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
  // 该纬度椭球面点的模长 |q| = N·√(cos²φ + (1−e²)²·sin²φ) = N·√(1 − e²(2 − e²)·sin²φ)。
  const surfaceRadius = n * Math.sqrt(1 - e2 * (2 - e2) * sinLat * sinLat);
  return (magnitude / surfaceRadius - 1) * Cartesian3.EARTH_RADIUS;
}
