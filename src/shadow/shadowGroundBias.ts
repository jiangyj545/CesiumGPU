import { Measure } from '../analysis/Measure';
import {
  GROUND_DEPTH_BIAS_MIN_METRES,
  GROUND_DEPTH_BIAS_QUANTA,
  STD_DEPTH_ULP,
} from '../scene/groundDepthBias';

/**
 * shadowGroundBias — 阴影接收端对「地表深度偏置」图元的识别 + 解析补偿（第③波第 3 轮）。
 *
 * 大白话：贴着地面画的线 / 面、放在地面上的模型，画的时候深度被偷偷往相机方向挪了一点
 * （约 1.5 米），为的是深度测试一定赢得过影像 / 地形。阴影接收点现在是「场景深度 + 像素
 * 中心射线」重建的，用的是这份被挪过的深度——于是这些图元上的影子整体错位约 1.5 米。
 * 本模块按同一公式把那一点挪量算出来、加回去；「哪些像素被挪过」由 G-Buffer 直接写进位置
 * 纹理的 w 通道（标志位），不再靠比较距离来推断。
 *
 * 为什么不用「距离差阈值」（2026-12-10 真机检查的结论，证据在 `.omc/tmp/tier3/w3-check-final/`）：
 * 首版用「worldPos 给出的视深 − 深度重建的视深 > 0.75 m」推断偏置像素。真机上未偏置的正常像素
 * 有 2–7% 被打穿——光照 pass 的 `cameraPosition`（f32，@192）与深度链的 double-single 相机
 * （camHi / camLo）之间差 0.1–0.34 m，再叠 worldPos 纹理的量化；误判后补偿把接收点往远离相机
 * 方向推约 1.46 m，落进遮挡体体内，受光面出全黑小点（可见度 0.27–0.37）、地面自己是 caster 时
 * 成片全黑。噪声来源是相机两套表示 + 位置纹理量化，不是深度本身——任何「距离差阈值」都不可靠。
 *
 * 术语与做法：
 *  - 地表深度偏置（src/scene/groundDepthBias.ts）：
 *    G-Buffer 顶点着色器对开了开关的图元（开关 = 模型 UBO 的 `originLo.w > 0.5`）执行
 *    `c.z = c.z − bias·c.w`，bias = `max(K·ULP, (δ_min / R)·b / z²)`（深度单位），
 *    b = near·far / (far − near)，z = 视空间深度。落到片元深度上就是 depth − bias。
 *  - 标志位（{@link SHADOW_GROUND_BIAS_FLAG_WRITTEN}）：G-Buffer 的五个片元入口在位置纹理 w 里写
 *    0.75（偏置图元）/ 1.0（普通图元）。位置纹理是 rgba32float，w 此前恒为 1.0，全仓只有光照
 *    pass 的「背景」判定（`worldPos4.w < 0.5`）读它——0.75 仍 ≥ 0.5，语义不变；WeatherFx /
 *    VideoProjection 里按 0.5 判「有几何 / 无几何」的用法同理。
 *  - 识别（{@link isGroundBiasFlagged}）：worldPos 纹素 w < {@link SHADOW_GROUND_BIAS_FLAG_THRESHOLD}
 *    = 偏置像素。精确、零噪声；普通像素零额外采样。
 *  - 补偿（{@link shadowUndoGroundBias}）：深度挪 −bias 对应的视深增量 ≈ bias·x·z'/b（x = 视深估计，
 *    z' = 被偏置的视深）；偏置量本身随视深变，而 z' 比真视深短约 1.5 米，直接代公式会高估——所以
 *    迭代两步。
 *  - 残余兜底（{@link groundBiasResidualFallback}）：G-Buffer 是**顶点级**偏置、片元深度是屏幕线性
 *    插值，深度跨比大的三角形上两者有残差（可达偏置量的 (r−1)²/(r+1)²）；补偿后仍与 worldPos 的
 *    视深相差超过 {@link SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES} 就整段退回 worldPos 给出的视深
 *    （f32 量化噪声 ≤ 约 0.4 m，远小于偏置量本身）。
 *
 * WGSL 片段 {@link SHADOW_GROUND_BIAS_WGSL} 由 ShadowShader.ts 拼进接收模块 SHADOW_RECEIVER_MODULE；
 * LightingShader 的 LOOP_SHADOWED / LOOP_SHADOW_CLOUDED 只调用。常量与算式的唯一事实来源是
 * src/scene/groundDepthBias.ts（这里插值生成 WGSL 字面量，不手抄数字；不 import 整段
 * GROUND_DEPTH_BIAS_WGSL——那会带进 groundDepthBiasClip 等声明，与图元着色器撞名）。
 * 本模块不 import scene/Camera 等运行时类：shadowMath.ts 的零依赖约定不被破坏。
 */

/** G-Buffer 位置纹理 w 的标记值：开了地表深度偏置的图元（0.75 与 1.0 在 f32 里都精确）。 */
export const SHADOW_GROUND_BIAS_FLAG_WRITTEN = 0.75;

/**
 * 读取端的标志位判定阈值：`w < 本值` = 偏置像素。取 0.75 与 1.0 之间偏上（0.875）：背景像素
 * 的 w 是 0（纹理清空值），已在光照 pass 更早处按 `< 0.5` 剔除，不会走到这里。
 */
export const SHADOW_GROUND_BIAS_FLAG_THRESHOLD = 0.875;

/**
 * 残余兜底阈值（米）：补偿后的视深与 worldPos 给出的视深相差超过它 → 退回 worldPos 的视深。
 *
 * 取值依据：worldPos 纹理的 f32 量化噪声在 10 km 内 ≤ 约 0.4 m（|p| ∈ [0.5, 1) 时每分量舍入
 * ≤ 0.19 m，两个点相减的径向投影 + 顶点链算术）；正常补偿的残余在毫米级、大深度跨比三角形的
 * 残差可达偏置量的 (r−1)²/(r+1)²（r 为三角形两端的视深比；r = 2 时 11% ≈ 0.17 m、r = 5 时
 * 44% ≈ 0.66 m）——0.5 m 让正常补偿与常规残差留在解析解一侧，只有明显跑飞的才退回。
 */
export const SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES = 0.5;

/** f32 最大有限值：WGSL 没有 isFinite，用「小于它」排除 inf 与 NaN（与 groundDepthBiasClip 同款）。 */
const F32_MAX = 3.4028234663852886e38;   // 3.4028235e38 的 f64 表示；写全 17 位会触发 no-loss-of-precision

const fr = Math.fround;

/**
 * 正的有限 JS 数 → WGSL f32 字面量（保证带小数点或指数，不会落成抽象整数）。与
 * src/scene/groundDepthBias.ts 的 wgslFloatLiteral 等价（那个没有导出；这里不扩大引擎模块的
 * 导出面，就地保留一份）。
 */
function wgslFloatLiteral(value: number, name: string): string {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`shadowGroundBias: ${name} 必须是有限正数，遇到 ${value}`);
  }
  const text = Number.isInteger(value) ? `${value}.0` : String(value);
  if (!/^\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(text)) {
    throw new Error(`shadowGroundBias: ${name} = ${value} 写不成 WGSL 十进制浮点字面量（${text}）`);
  }
  return text;
}

/**
 * 拼进接收模块的 WGSL：四个常量（取值同 GROUND_DEPTH_BIAS_WGSL，名字小写——接收模块的文本守卫
 * 要求剥掉注释后没有全大写标识符）+ 残余兜底阈值 + cssmGroundBiasStd / cssmUndoGroundBias。
 * 常量名带 cssm 前缀以外的部分与 groundDepthBiasClip 里的算式逐式对应，改那边请同步看这里。
 * 标志位的写入在 GBufferShader（五个片元入口），读取在不同光照变体的循环里（LightingShader）。
 */
export const SHADOW_GROUND_BIAS_WGSL = /* wgsl */`
// ── 地表深度偏置的接收端补偿（第③波第 3 轮）──────────────────────────────────
// 单一事实来源：src/shadow/shadowGroundBias.ts（字面量由 TS 常量插值生成，不手抄数字）。
// G-Buffer 顶点着色器对开了地表深度偏置的图元（贴地面 / 原点近地的 Model / 贴地折线；开关 =
// model.originLo.w > 0.5）调用 groundDepthBiasClip，把裁剪 z 朝相机挪 max(K 个深度刻度,
// δ_min 米)，算式在 src/scene/groundDepthBias.ts；G-Buffer 的同五个片元入口同时在位置纹理 w 里
// 写标志位（0.75 = 偏置 / 1.0 = 普通）。光照 pass 的接收点是由这份被偏置过的深度重建的，这些
// 像素的接收点因此朝相机偏了约 1.5 米；调用方（LightingShader 的 LOOP_SHADOWED）按 w 认出这些
// 像素后，先按同一算式把偏置量加回视深，再对「顶点级偏置 vs 片元屏幕线性插值」的大深度跨比
// 残差做兜底（超过 cssmGroundBiasResidualLimit 就整段退回 worldPos 给出的视深，见调用方）。
// 普通像素零额外采样；背景像素的 w = 0，在光照 pass 更早处已剔除。
// CPU 镜像（逐步 f32 舍入、与调用方同序）：shadowGroundBiasStd / shadowUndoGroundBias /
// isGroundBiasFlagged / groundBiasResidualFallback。
const cssmGroundBiasQuanta: f32 = ${wgslFloatLiteral(GROUND_DEPTH_BIAS_QUANTA, 'GROUND_DEPTH_BIAS_QUANTA')};
const cssmGroundBiasMinMetres: f32 = ${wgslFloatLiteral(GROUND_DEPTH_BIAS_MIN_METRES, 'GROUND_DEPTH_BIAS_MIN_METRES')};
const cssmGroundBiasEarthScale: f32 = ${wgslFloatLiteral(Measure.EARTH_SCALE, 'Measure.EARTH_SCALE')};
const cssmGroundBiasDepthUlp: f32 = ${wgslFloatLiteral(STD_DEPTH_ULP, 'STD_DEPTH_ULP')};
// 残余兜底阈值（归一化单位）= SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES 米 / EARTH_SCALE。
const cssmGroundBiasResidualLimit: f32 = ${wgslFloatLiteral(SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES / Measure.EARTH_SCALE, 'SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES / Measure.EARTH_SCALE')};

// 偏置量（深度单位）= max(K·ULP, (δ_min / R) · b / 视深²)，b = near·far / (far − near)。
// 与 groundDepthBiasClip 里的算式逐式相同；退化入参（视深 ≤ 0 / near ≤ 0 / far ≤ near / b 或
// 结果非有限）返回 0 = 不偏置。WGSL 没有 isFinite：与 f32 最大值比较，inf 与 NaN 都不满足「小于」。
fn cssmGroundBiasStd(near: f32, far: f32, viewDepth: f32) -> f32 {
  if (!(viewDepth > 0.0)) { return 0.0; }               // 相机背后 / NaN
  if (!(near > 0.0) || !(far > near)) { return 0.0; }   // 退化相机
  let b = near * far / (far - near);
  if (!(b < 3.40282346638528859e38)) { return 0.0; }
  let bias = max(cssmGroundBiasQuanta * cssmGroundBiasDepthUlp,
                 (cssmGroundBiasMinMetres / cssmGroundBiasEarthScale) * b / (viewDepth * viewDepth));
  if (!(bias < 3.40282346638528859e38)) { return 0.0; }
  return bias;
}

// 把偏置量加回被偏置的视深 z'：深度挪 −bias 对应的视深增量 ≈ bias · z² / b（z = 真视深，未知）。
// 以 z' 为基准写成不动点迭代 x ← z' + bias(x) · x · z' / b，做两步（偏置量随视深变，而 z' 比真
// 视深短约 1.5 米，只做一步会差一截）：
//   d1 = z' + bias(z') · z' · z' / b；  返回 z' + bias(d1) · d1 · z' / b。
// 残差（相对真视深）：δ_min 项主导时一步约 δ² / z（60 m 处 3.7 cm）、两步约 δ³ / z²（60 m 处
// 0.9 mm）；4·ULP 项主导时偏置量 β 不随视深变，一步约 z·w²、两步约 z·w³（w = β·z / b，近地
// 相机 10 km 处 w ≈ 1.3e-3）。远小于任何级联的纹素。退化入参原样返回 z'。
fn cssmUndoGroundBias(near: f32, far: f32, viewDepthBiased: f32) -> f32 {
  if (!(viewDepthBiased > 0.0) || !(near > 0.0) || !(far > near)) { return viewDepthBiased; }
  let b = near * far / (far - near);
  if (!(b < 3.40282346638528859e38)) { return viewDepthBiased; }
  let d1 = viewDepthBiased + cssmGroundBiasStd(near, far, viewDepthBiased) * viewDepthBiased * viewDepthBiased / b;
  return viewDepthBiased + cssmGroundBiasStd(near, far, d1) * d1 * viewDepthBiased / b;
}
`;

/**
 * CPU 镜像 — cssmGroundBiasStd（逐步 f32 舍入、与 WGSL 同序；不假设乘加融合）：偏置量
 * （深度单位）= max(K·ULP, (δ_min / R)·b / 视深²)。near / far / viewDepth 同单位（引擎里是
 * 归一化单位）。退化入参返回 0：非有限、viewDepth ≤ 0、near ≤ 0、near ≥ far、b 或结果非有限。
 * 与引擎 {@link groundDepthBiasStd}（f64）逐点相对误差 ≤ 1e-6（tests/shadow/shadowGroundBias.spec）。
 */
export function shadowGroundBiasStd(near: number, far: number, viewDepth: number): number {
  const n = fr(near);
  const f = fr(far);
  const z = fr(viewDepth);
  if (!(z > 0)) return 0;
  if (!(n > 0) || !(f > n)) return 0;
  const b = fr(fr(n * f) / fr(f - n));
  if (!(b < F32_MAX)) return 0;
  // WGSL 的 max：e1 < e2 取 e2，否则取 e1（NaN 不参与比较——JS 的 Math.max 遇 NaN 给 NaN）。
  const kUlp = fr(fr(GROUND_DEPTH_BIAS_QUANTA) * fr(STD_DEPTH_ULP));
  const delta = fr(fr(fr(fr(GROUND_DEPTH_BIAS_MIN_METRES) / fr(Measure.EARTH_SCALE)) * b) / fr(z * z));
  const bias = fr(kUlp < delta ? delta : kUlp);
  if (!(bias < F32_MAX)) return 0;
  return bias;
}

/**
 * CPU 镜像 — cssmUndoGroundBias（逐步 f32 舍入、与 WGSL 同序）：把偏置量加回被偏置的视深。
 * 不动点迭代 x ← z' + bias(x)·x·z' / b 的两步：d1 = z' + bias(z')·z'·z' / b；返回
 * z' + bias(d1)·d1·z' / b。退化入参原样返回 viewDepthBiased。
 */
export function shadowUndoGroundBias(near: number, far: number, viewDepthBiased: number): number {
  const n = fr(near);
  const f = fr(far);
  const z = fr(viewDepthBiased);
  if (!(z > 0) || !(n > 0) || !(f > n)) return z;
  const b = fr(fr(n * f) / fr(f - n));
  if (!(b < F32_MAX)) return z;
  // WGSL：bias * x * viewDepthBiased / b，即 ((bias · x) · z') / b
  const lift = (bias: number, x: number): number => fr(fr(fr(bias * x) * z) / b);
  const d1 = fr(z + lift(shadowGroundBiasStd(n, f, z), z));
  return fr(z + lift(shadowGroundBiasStd(n, f, d1), d1));
}

/**
 * CPU 镜像 — LOOP_SHADOWED 里的标志位判定：worldPos 纹素的 w < {@link SHADOW_GROUND_BIAS_FLAG_THRESHOLD}
 * = 该像素来自开了地表深度偏置的图元（G-Buffer 写了 {@link SHADOW_GROUND_BIAS_FLAG_WRITTEN}）。
 * 按 WGSL 的 f32 比较求值。背景像素的 w 是 0，已在光照 pass 更早处剔除。
 */
export function isGroundBiasFlagged(w: number): boolean {
  return fr(w) < fr(SHADOW_GROUND_BIAS_FLAG_THRESHOLD);
}

/**
 * CPU 镜像 — LOOP_SHADOWED 里的残余兜底：返回 true = 退回 worldPos 给出的视深（补偿后的视深与
 * worldPos 视深相差超过 {@link SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES}），与 WGSL 的
 * `abs(fixed - viewDepthWp) > cssmGroundBiasResidualLimit` 同式、逐步 f32。两个入参都是**沿相机
 * 朝向的视深**（归一化单位；worldPos 一侧 = −dot(rotCam[2], worldPos − 相机位置)，rotCam[2] 是
 * 相机的 back 向量、右手系相机看向视空间 −z）。
 */
export function groundBiasResidualFallback(fixedViewDepth: number, worldPosViewDepth: number): boolean {
  const d = fr(fr(fixedViewDepth) - fr(worldPosViewDepth));
  return fr(Math.abs(d)) > fr(SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES / Measure.EARTH_SCALE);
}
