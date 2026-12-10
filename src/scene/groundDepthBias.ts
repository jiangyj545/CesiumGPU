import { Measure } from '../analysis/Measure';

/**
 * 地表图元的顶点着色器深度偏置（没有任何几何位移）——常量、CPU 参考实现、
 * WGSL 源码的唯一事实来源。「贴着地表」判定（`GROUND_HEIGHT_LIMIT_METRES` /
 * `geodeticHeightMetres` / `isNearGround`）的定义与贴地线段的弦长上限
 * `GROUND_CHORD_MAX_LENGTH_METRES` 的唯一事实来源在 `src/math/GeodeticHeight.ts`
 * （几何模块也要用，而它不 import `src/scene/`）；本文件只 re-export 前三个，
 * import 方不用改。消费方：
 * - `Primitive`：开关经模型 UBO 的闲置槽 `data[39]`（= shader 里的
 *   `model.originLo.w`，此前恒 0）下发，不改 UBO 布局；
 * - `GBufferShader` / `TransparentShader` / `PickShader`：在产出裁剪坐标的
 *   最后一步调用 {@link GROUND_DEPTH_BIAS_WGSL} 里的 `groundDepthBiasClip`；
 * - `EntityVisualizer`：按 `isNearGround` 抽查几何顶点，判定线 / 面 / 轨迹
 *   是否贴着地表；
 * - `Model`：按 `isNearGround` 看模型原点，原点在地表附近就给全部子图元开
 *   （模型底面与地面共面，同样会被回到 0 的影像壳盖住）。
 *
 * 大白话：贴着地表画的线 / 面与影像处在同一层，深度测试（`depthCompare: 'less'`）
 * 分不出先后——线被吃掉或闪烁。抬高几何不行：固定米数在近处会悬浮、在远处又不够
 * 一个深度刻度。这里只在顶点着色器里把裁剪空间深度朝相机挪一点——屏幕位置一个
 * 像素都不动，深度测试一定赢。
 *
 * 术语与推导：
 * - 坐标：归一化 ECEF，赤道半径 = 1（1 单位 = `Measure.EARTH_SCALE` 米）；相机
 *   near / far 与视空间深度 z 同为归一化单位。
 * - 深度缓冲 `depth32float`、标准 Z（非 reverse-Z）、`depthCompare: 'less'`。
 *   WebGPU 的裁剪体积是 0 ≤ clip.z ≤ clip.w，帧缓冲深度就是 NDC z（没有
 *   [−1, 1] → [0, 1] 的重映射）：depth = clip.z / clip.w。
 * - 投影（`Matrix4.perspective`，列主序）：values[10] = far / (near − far)、
 *   values[11] = −1、values[14] = far·near / (near − far)。右手视空间里相机前方
 *   z_view < 0，所以 clip.w = −z_view = 视空间深度 z（正值）。代入得
 *     depth = A + B / z，A = far / (far − near)，B = −near·far / (far − near)，
 *   near → 0、far → 1；z 越小 depth 越小（越近）。
 * - 对 z 求导：|∂depth / ∂z| = |B| / z²。于是
 *     世界偏移 δ        ⇔ 深度偏移 δ · |B| / z²；
 *     一个深度刻度（ULP）⇔ 世界里 z² · ULP / |B|（随距离平方增长）。
 * - float32 的 ULP 在 [0.5, 1) 为 2⁻²⁴，是 [0, 1) 内最大的刻度：拿它做下限，
 *   近处（depth < 0.5，刻度更细）只会更保守。
 *
 * 偏置量（深度单位，下称 bias）取两项的较大值：
 *   bias = max(K · ULP, (δ_min / R) · |B| / z²)
 * - K 个量化步长：与 z 无关，盖住不同三角剖分之间的插值差；
 * - δ_min 项：盖住两侧顶点各自的 f32 量化噪声（|p| ≈ 1 时每轴 ≤ 0.19 m，三维
 *   ≤ 0.33 m；挂地形时影像瓦片模型矩阵缩放的舍入另加 ≤ 0.33 m）以及贴地折线每份
 *   子段的弦高（按 5 公里加密 → 0.49 m），取 δ_min = 1.5 m
 *   ——依据见 {@link GROUND_DEPTH_BIAS_MIN_METRES}。
 * 裁剪空间里减 bias × clip.w（depth = clip.z / clip.w）。
 *
 * WGSL 里的字面量由下面的 TS 常量插值生成（不手抄数字）：改这里，CPU 与 GPU 两侧
 * 同时生效；tests/scene/groundDepthBias.spec.ts 钉住两侧数值相等。
 */

/** 深度量化步长数 K：偏置至少 K 个 depth32float 在 [0.5, 1) 的刻度。 */
export const GROUND_DEPTH_BIAS_QUANTA = 4;
/**
 * δ_min（米）：偏置在世界里至少覆盖的距离。
 *
 * 依据（2026-11-27，三个图元着色器的世界坐标图元裁剪改走相机相对精度路径
 * viewRotProj × (worldPos − camHi − camLo) 之后）：「约 1 的大数相乘相消」的米级
 * 深度噪声不复存在，偏置要盖住的只剩三样——
 *   - 线 / 面一侧：顶点 f32 量化，|p| ≈ 1 时每轴 ≤ 0.19 m，三维 ≤ 0.33 m；
 *   - 影像 / 地形一侧：顶点 f32 量化 ≤ 0.33 m；挂地形时影像瓦片的模型矩阵还带一个
 *     ≈ 0.99995 的均匀缩放，乘法的 f32 舍入再 ≤ 0.33 m；
 *   - 线自己的形状：贴地 / 近地折线按 `GROUND_CHORD_MAX_LENGTH_METRES`（5 公里，
 *     `src/math/GeodeticHeight.ts`）加密后，每份子段的中点仍比地面低 L² / (8R) =
 *     0.49 m。
 * 最坏合计 0.99 + 0.49 = 1.48 m → 取 1.5 m。代价：「穿透」（比线更近的遮挡物压不住
 * 线）只发生在遮挡物比线更近 1.5 m 以内时。旧值 1.0 m 是不含弦高的估计：线仍按
 * 50 公里缺省加密时子段中点沉到地表下 17～49 m，偏置盖不住，整条线只在顶点两侧
 * 约 430 m 内可见；更早的 0.6 m 是裁剪还粗时的估计，真机 3 km / 30 km 正俯视时
 * 贴地线整条被影像吃掉。
 *
 * 反向约束（2026-12-06，贴地多边形）：`PolygonGeometry` 探针偏差细分的阈值
 * `CLAMP_TRIANGLE_DEVIATION_METRES`（1 m）必须低于本值——贴地面的平面片比地形低的
 * 部分只有落后不超过偏置才赢得过深度测试；3 m 的旧阈值让地形从面里戳出空洞
 * （真机像素覆盖率 0.76–0.90）。改本值时要同步复核那边（tests/geometry/
 * clampOverTerrainRefinement.spec.ts 钉住「阈值 + 0.5 m 余量 ≤ 偏置」）。
 */
export const GROUND_DEPTH_BIAS_MIN_METRES = 1.5;
/** depth32float 在 [0.5, 1) 的最小刻度（ULP）：2⁻²⁴，[0, 1) 内最大的刻度。 */
export const STD_DEPTH_ULP = 2 ** -24;

// 「贴着地表」判定（GROUND_HEIGHT_LIMIT_METRES / geodeticHeightMetres / isNearGround）
// 的定义与注释已原样搬到 src/math/GeodeticHeight.ts——几何模块也要用，而它不 import
// src/scene/。这里 re-export 保持本模块的对外接口不变（tests/geometry/
// polylineGroundDensify.spec.ts 钉住 re-export 的就是数学层的同一份）。
export { GROUND_HEIGHT_LIMIT_METRES, geodeticHeightMetres, isNearGround } from '../math/GeodeticHeight';

/**
 * CPU 参考实现：返回深度单位（[0, 1]）上的偏置量
 * `max(K·ULP, (δ_min / R) · |B| / z²)`，与 WGSL 侧 `groundDepthBiasClip` 逐式相同。
 * `near` / `far` / `viewDepth` 同单位（引擎里是归一化单位，1 单位 = 赤道半径）。
 * 以下情况返回 0（= 不偏置）：入参非有限、`viewDepth ≤ 0`（相机背后）、`near ≤ 0`
 * 或 `near ≥ far`（退化相机）、|B| 非有限、结果溢出（viewDepth² 下溢）。
 */
export function groundDepthBiasStd(near: number, far: number, viewDepth: number): number {
  if (!Number.isFinite(near) || !Number.isFinite(far) || !Number.isFinite(viewDepth)) return 0;
  if (!(viewDepth > 0) || !(near > 0) || !(far > near)) return 0;
  const b = (near * far) / (far - near);
  if (!Number.isFinite(b)) return 0;
  const bias = Math.max(
    GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP,
    (GROUND_DEPTH_BIAS_MIN_METRES / Measure.EARTH_SCALE) * b / (viewDepth * viewDepth),
  );
  // viewDepth 极小 → 平方下溢成 0 → 上式溢出：退化入参不产生无穷偏置（WGSL 侧同款守卫）。
  return Number.isFinite(bias) ? bias : 0;
}

/**
 * 正的有限 JS 数 → WGSL f32 字面量（保证带小数点或指数，不会落成抽象整数：
 * `4` → `4.0`，`2 ** -24` → `5.960464477539063e-8`）。写不出合法的十进制浮点
 * 字面量直接抛错——着色器里的数字必须与 TS 常量严格同步，不能静默退化。
 */
function wgslFloatLiteral(value: number, name: string): string {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`groundDepthBias: ${name} 必须是有限正数，遇到 ${value}`);
  }
  const text = Number.isInteger(value) ? `${value}.0` : String(value);
  if (!/^\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(text)) {
    throw new Error(`groundDepthBias: ${name} = ${value} 写不成 WGSL 十进制浮点字面量（${text}）`);
  }
  return text;
}

/**
 * 拼进三个图元着色器的 WGSL：模块级常量 + `groundDepthBiasStdWgsl` + `groundDepthBiasClip`。
 * 各着色器只 import 这一份，不要出现手写副本。
 *
 * 第③波第 3 轮末版把偏置量拆成按顶点求值的 `groundDepthBiasStdWgsl`（深度单位）：G-Buffer 顶点
 * 着色器用它把「本顶点实际施加的偏置量」原样带出去（屏幕线性插值的 varying，再编码进位置纹理
 * 的 w），光照端闭式精确反解——不再按名义偏置量反推。`groundDepthBiasClip` 与拆分前**逐分支
 * 等价**：旧的三个早退条件 ⇔ 偏置量为 0（`viewZ·viewZ` 下溢 → inf → `!(inf < f32 最大值)` → 0，同旧）。
 */
export const GROUND_DEPTH_BIAS_WGSL = /* wgsl */`// ── 地表图元深度偏置 ───────────────────────────────────────────────────────────
// 单一事实来源：src/scene/groundDepthBias.ts（下面的字面量由 TS 常量插值生成）。
// 把裁剪空间深度朝相机挪 max(K 个深度量化步长, δ_min 米)；不产生任何屏幕位移。
// CPU 参考实现：groundDepthBiasStd()。
const GROUND_DEPTH_BIAS_QUANTA: f32 = ${wgslFloatLiteral(GROUND_DEPTH_BIAS_QUANTA, 'GROUND_DEPTH_BIAS_QUANTA')};
const GROUND_DEPTH_BIAS_MIN_METRES: f32 = ${wgslFloatLiteral(GROUND_DEPTH_BIAS_MIN_METRES, 'GROUND_DEPTH_BIAS_MIN_METRES')};
const GROUND_DEPTH_BIAS_EARTH_SCALE: f32 = ${wgslFloatLiteral(Measure.EARTH_SCALE, 'Measure.EARTH_SCALE')};
const GROUND_DEPTH_BIAS_STD_DEPTH_ULP: f32 = ${wgslFloatLiteral(STD_DEPTH_ULP, 'STD_DEPTH_ULP')};

// 每顶点的深度偏置量（深度单位 [0, 1] 上的量）：viewZ = 裁剪 w = 视空间深度。退化入参返回 0。
// G-Buffer 顶点着色器另外把它原样带出去给阴影接收端（GBufferShader 的 groundBiasDelta）。
fn groundDepthBiasStdWgsl(viewZ: f32, near: f32, far: f32) -> f32 {
  if (!(viewZ > 0.0) || !(near > 0.0) || !(far > near)) { return 0.0; }   // 相机背后 / NaN / 退化相机
  let b = near * far / (far - near);
  let bias = max(GROUND_DEPTH_BIAS_QUANTA * GROUND_DEPTH_BIAS_STD_DEPTH_ULP,
                 (GROUND_DEPTH_BIAS_MIN_METRES / GROUND_DEPTH_BIAS_EARTH_SCALE) * b / (viewZ * viewZ));
  // viewZ·viewZ 下溢成 0 时上式溢出成 inf（far = +inf 时 b 成 NaN）——退化顶点不偏置，
  // 同 CPU 侧「结果非有限返回 0」。WGSL 没有 isFinite：与 f32 最大值比较，inf 与
  // NaN 都不满足「小于」。
  if (!(bias < 3.40282346638528859e38)) { return 0.0; }
  return bias;
}

// 在顶点着色器产出裁剪坐标的最后一步调用：enabled = model.originLo.w > 0.5。
// 返回值的 xy / w 原样（屏幕位置不动），只有 z 朝相机（变小）偏移；偏置量为 0
//（含退化入参）原样返回。
fn groundDepthBiasClip(clip: vec4<f32>, near: f32, far: f32, enabled: bool) -> vec4<f32> {
  if (!enabled) { return clip; }
  let bias = groundDepthBiasStdWgsl(clip.w, near, far);
  if (bias == 0.0) { return clip; }
  var c = clip;
  c.z = c.z - bias * clip.w;             // depth = clip.z / clip.w：深度偏 bias ⇔ clip.z 偏 bias·clip.w；z 变小 = 更近
  return c;
}
`;
