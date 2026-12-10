import { Measure } from '../analysis/Measure';
import {
  GROUND_DEPTH_BIAS_MIN_METRES,
  GROUND_DEPTH_BIAS_QUANTA,
  STD_DEPTH_ULP,
} from '../scene/groundDepthBias';

/**
 * shadowGroundBias — 阴影接收端对「地表深度偏置」图元的精确反解（第③波第 3 轮，末版 = 闭式精确）。
 *
 * 大白话：贴着地面画的线 / 面、放在地面上的模型，画的时候深度被偷偷往相机方向挪了一点
 * （约 1.5 米），为的是深度测试一定赢得过影像 / 地形。阴影接收点是「场景深度 + 像素中心射线」
 * 重建的，用的是这份被挪过的深度——于是这些图元上的影子整体错位约 1.5 米。现在的做法：G-Buffer
 * 把「本片元实际挪了多少」原样写进位置纹理的 w，光照端按公式把它精确减回去。
 *
 * 为什么前两版都不行（2026-12-10 三轮真机检查，证据在 `.omc/tmp/tier3/w3-check-final/`）：
 *  1. 「距离差阈值」推断哪些像素被挪过：光照 pass 的 `cameraPosition`（f32）与深度链的
 *     double-single 相机差 0.1–0.34 m，再叠位置纹理量化——正常像素 2–7% 被误判，补偿把接收点
 *     推进遮挡体，受光面出黑点。
 *  2. 「标志位 + 按名义偏置量反推 + 以 worldPos 为真值的兜底」：
 *     - worldPos 纹素是 f32 绝对坐标做**透视校正插值**，G-Buffer 回读证明 `|补偿 − worldPos 视深|`
 *       的分布（中位 0.56 / p90 0.95 / 最大 1.62 m）几乎全是这份插值的舍入噪声（解析补偿本身
 *       只差 0.9 mm）——拿它当真值、带阈值做兜底，硬切换出散点带、平滑混合也消不干净；
 *     - 大三角形（600 m 整块地面只有 2 个三角形）上偏置是**逐顶点**算的，屏幕线性插值到近处
 *       只剩约 0.17 m，按名义 1.46 m 加回去 = 系统性过补 1.29 m，本影出梳齿亮条。
 * 所以不再推断、不再兜底：G-Buffer 把片元**实际施加**的偏置量带出来，接收端闭式精确反解，
 * 不读 worldPos 的 xyz、没有任何阈值。
 *
 * 术语与做法：
 *  - 地表深度偏置（src/scene/groundDepthBias.ts）：G-Buffer 顶点着色器对开了开关的图元（开关 =
 *    模型 UBO 的 `originLo.w > 0.5`）按顶点求 δ_i = `groundDepthBiasStdWgsl(clip.w, near, far)`
 *    （深度单位），执行 `c.z = c.z − δ_i·c.w`，片元深度 = 屏幕线性插值的 depth − 屏幕线性插值的 δ。
 *  - 带出偏置量：顶点输出 `@location(3) @interpolate(linear) groundBiasDelta : f32`——必须是
 *    **屏幕线性**插值（`@interpolate(linear)`，不做透视校正）：片元深度正是 (z_i/w_i) 与 δ_i 各自
 *    屏幕线性插值之差，所以片元的实际偏置量就是 Σλ_i·δ_i。
 *  - 编码进位置纹理 w（{@link gbufGroundBiasW}）：δ ≤ 0（没偏置 / 开关开着但退化）→ 1.0；否则
 *    {@link SHADOW_GROUND_BIAS_W_BASE} + min(δ·{@link SHADOW_GROUND_BIAS_W_SCALE},
 *    {@link SHADOW_GROUND_BIAS_W_CLAMP}) ∈ (0.5, 0.87]。背景像素 w = 0。位置纹理是 rgba32float，
 *    0.5 + x 的 f32 刻度 2⁻²⁴；缩放取 8 时下限 4·ULP 恰好精确（见 {@link SHADOW_GROUND_BIAS_W_SCALE}）。
 *  - 判定：`w < {@link SHADOW_GROUND_BIAS_FLAG_MAX}` = 偏置像素（1.0 与 0 都不在内）。按 0.5 分
 *    「有几何 / 背景」的消费者（光照 pass 的 `worldPos4.w < 0.5`、WeatherFx 的 `wp.w > 0.5`、
 *    VideoProjection 的 `wp.w < 0.5`）不受影响：偏置像素的 w ≥ 0.5000019。
 *  - 反解（{@link shadowUndoGroundBiasExact}）：标准透视 depth = A − b/z，b = near·far/(far − near)；
 *    depth' = depth − δ ⇒ 1/z = 1/z' − δ/b，z = 1 / (1/z' − δ/b)。
 *
 * 已知边界（线性编码的量程）：δ·8 钳到 0.37，即 δ ≤ 0.04625 才能原样还原；超出（顶点视深小于约
 * 5.69·√b 米，b 为近平面对应的 b（米）：贴地相机约 7.9 m、海拔 60 m 机位约 14 m、300 m 机位约 31 m、
 * 1000 m 机位约 57 m）的偏置像素编码只留下钳位值——读端改走名义反解（见上一条），残差回到与常规区
 * 同量级（小偏置面实测 ≤ 约 0.4 m；不走这条时欠补 p50 约 1.1 m）。
 *
 * WGSL 片段 {@link SHADOW_GROUND_BIAS_WGSL} 同时拼进 G-Buffer 着色器（写端，用 gbufGroundBiasW）
 * 与接收模块 SHADOW_RECEIVER_MODULE（读端，用 cssmUndoGroundBias）；常量在这里插值、不手抄。
 * 本模块不 import scene/Camera 等运行时类：shadowMath.ts 的零依赖约定不被破坏。
 */

/** 位置纹理 w 的编码基准：偏置像素的 w = 本值 + min(δ·缩放, 钳位)。 */
export const SHADOW_GROUND_BIAS_W_BASE = 0.5;

/**
 * 编码缩放：δ·本值 落进 (0, 钳位]，所以可原样还原的 δ 上限 = 钳位 / 本值 = 0.04625。
 *
 * 取 8 而不是评审稿的 256——量程与分辨率二选一，按真机用例的量程取：
 *  - 偏置量 δ ∝ b / z²，近处很大：贴地相机（near 1.9 m）8 m 处 δ = 0.0449、60 m 处 8e-4、
 *    1.5 km 处 1.3e-6；海拔 60 m 的机位正下方（60 m）δ = 2.5e-3。K = 256 时可还原上限只有
 *    1.45e-3——视深小于约 44 m（贴地相机）/ 79 m（60 m 机位）的偏置像素全被钳位（欠补），
 *    大三角形用例（顶点视深 8 / 400 / 600 m）231 个片元里 190 个不精确。
 *  - K = 8：上限 0.04625 ≥ 0.0449（贴地相机 7.9 m 以外全覆盖；60 m 机位 14 m、300 m 机位 31 m、
 *    1000 m 机位 57 m 以外——饱和距离 ≈ 5.69·√b，b 为近平面对应的 b（米））；下限 4·ULP = 2.38e-7 × 8
 *    = 32 个 f32 刻度（[0.5, 1) 内刻度 2⁻²⁴），**恰好精确**——远场（4·ULP 项主导，位移 8–12 m）零量化误差；
 *  - 代价是量化误差：未饱和区内换算到位移最大约 22 mm（出现在 δ_min 项逼近 4·ULP 下限处——贴地
 *    相机约 3.4 km，δ 相对误差 1.5%；K = 256 时是 0.7 mm），其余距离几毫米以内——远小于所在级联的
 *    纹素（级联 1 约 1 m、级联 2 约 6.5 m）。
 *  - 钳位区（顶点视深小于约 5.69·√b）：编码把插值后的 δ 钳到 0.37，而实际施加的偏置**没被钳**
 *    ——读端识别出「w 是钳位值」（≥ {@link SHADOW_GROUND_BIAS_W_CLAMP_MAX}）后改走名义反解
 *    （`cssmUndoGroundBiasNominal`：按 z' 自己估偏置量、两步），小偏置面的残差回到常规区量级。
 */
export const SHADOW_GROUND_BIAS_W_SCALE = 8;

/** 编码钳位：w ≤ 基准 + 本值 = 0.87 < 判定上限 0.875。 */
export const SHADOW_GROUND_BIAS_W_CLAMP = 0.37;

/**
 * 编码钳位的上限值（= 基准 + 钳位，f32）：`w ≥ 本值` = 该片元的 δ 在编码时被钳过（w 恰为 0.87）。
 * 由既有常量算出、f32 舍入与写端一致；读端据此改走名义反解（实际施加的偏置没被钳）。
 */
export const SHADOW_GROUND_BIAS_W_CLAMP_MAX = Math.fround(SHADOW_GROUND_BIAS_W_BASE + SHADOW_GROUND_BIAS_W_CLAMP);

/** 判定上限：`w < 本值` = 偏置像素（普通 1.0、背景 0 都不在内；偏置像素最大 0.87）。 */
export const SHADOW_GROUND_BIAS_FLAG_MAX = 0.875;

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
 * 拼进 G-Buffer 着色器（写端）与接收模块 SHADOW_RECEIVER_MODULE（读端）的 WGSL：编码常量 +
 * gbufGroundBiasW + cssmUndoGroundBias。两个着色器各用其中一个函数（另一个未被调用，WGSL 允许）。
 * 常量名全小写驼峰——接收模块的文本守卫要求剥掉注释后没有全大写标识符。
 */
export const SHADOW_GROUND_BIAS_WGSL = /* wgsl */`
// ── 地表深度偏置量：编码进位置纹理 w / 闭式精确反解（第③波第 3 轮末版）──────────────
// 单一事实来源：src/shadow/shadowGroundBias.ts（字面量由 TS 常量插值生成，不手抄数字）。
// 写端（GBufferShader 的片元入口）：w = gbufGroundBiasW(δ)，δ = 本片元实际施加的偏置量（深度单位，
// 顶点级偏置量经 @interpolate(linear) 的 varying 屏幕线性插值）。没偏置 / 退化 → 1.0；背景 → 0。
// 读端（LightingShader 的 LOOP_SHADOWED）：w < cssmGroundBiasFlagMax 即偏置像素，z = 1 / (1 / z' − δ / b)。
// 小偏置面（顶点视深 < 约 5.69·√b）的 δ 在编码时被钳到 0.37、而实际施加的偏置没被钳：w 恰为钳位值
// 的像素改走名义反解（按 z' 自己估 δ、两步），残差回到常规区量级。不读 worldPos 的 xyz、没有阈值。
const cssmGroundBiasQuanta: f32 = ${wgslFloatLiteral(GROUND_DEPTH_BIAS_QUANTA, 'GROUND_DEPTH_BIAS_QUANTA')};
const cssmGroundBiasMinMetres: f32 = ${wgslFloatLiteral(GROUND_DEPTH_BIAS_MIN_METRES, 'GROUND_DEPTH_BIAS_MIN_METRES')};
const cssmGroundBiasEarthScale: f32 = ${wgslFloatLiteral(Measure.EARTH_SCALE, 'Measure.EARTH_SCALE')};
const cssmGroundBiasDepthUlp: f32 = ${wgslFloatLiteral(STD_DEPTH_ULP, 'STD_DEPTH_ULP')};
const cssmGroundBiasWBase: f32 = ${wgslFloatLiteral(SHADOW_GROUND_BIAS_W_BASE, 'SHADOW_GROUND_BIAS_W_BASE')};
const cssmGroundBiasWScale: f32 = ${wgslFloatLiteral(SHADOW_GROUND_BIAS_W_SCALE, 'SHADOW_GROUND_BIAS_W_SCALE')};
const cssmGroundBiasWClamp: f32 = ${wgslFloatLiteral(SHADOW_GROUND_BIAS_W_CLAMP, 'SHADOW_GROUND_BIAS_W_CLAMP')};
const cssmGroundBiasWClampMax: f32 = ${wgslFloatLiteral(SHADOW_GROUND_BIAS_W_CLAMP_MAX, 'SHADOW_GROUND_BIAS_W_CLAMP_MAX')};
const cssmGroundBiasFlagMax: f32 = ${wgslFloatLiteral(SHADOW_GROUND_BIAS_FLAG_MAX, 'SHADOW_GROUND_BIAS_FLAG_MAX')};

// δ ≤ 0 = 没偏置 → 1.0（与普通图元同）；否则 0.5 + min(δ·缩放, 钳位) ∈ (0.5, 0.87]。
fn gbufGroundBiasW(delta: f32) -> f32 {
  return select(1.0, cssmGroundBiasWBase + min(delta * cssmGroundBiasWScale, cssmGroundBiasWClamp), delta > 0.0);
}

// 名义偏置量（深度单位）= max(K·ULP, (δ_min / R) · b / 视深²)，b = near·far / (far − near)；与图元
// 着色器的 groundDepthBiasStdWgsl 同式（两个名字各自活在自己的模块里，不共享代码）。退化入参返回 0。
fn cssmGroundBiasStd(near: f32, far: f32, viewDepth: f32) -> f32 {
  if (!(viewDepth > 0.0) || !(near > 0.0) || !(far > near)) { return 0.0; }
  let b = near * far / (far - near);
  let bias = max(cssmGroundBiasQuanta * cssmGroundBiasDepthUlp,
                 (cssmGroundBiasMinMetres / cssmGroundBiasEarthScale) * b / (viewDepth * viewDepth));
  if (!(bias < 3.40282346638528859e38)) { return 0.0; }
  return bias;
}

// 名义两步反解（钳位像素用）：不动点 x ← z' + bias(x) · x · z' / b 的两步，力臂取已知的 z'。
// 钳位发生在**编码**段（片元先把插值后的 δ 钳到 0.37），实际施加的偏置没被钳——用名义公式估计它。
fn cssmUndoGroundBiasNominal(viewDepthBiased: f32, near: f32, far: f32) -> f32 {
  if (!(viewDepthBiased > 0.0) || !(near > 0.0) || !(far > near)) { return viewDepthBiased; }
  let b = near * far / (far - near);
  if (!(b < 3.40282346638528859e38)) { return viewDepthBiased; }
  let d1 = viewDepthBiased + cssmGroundBiasStd(near, far, viewDepthBiased) * viewDepthBiased * viewDepthBiased / b;
  return viewDepthBiased + cssmGroundBiasStd(near, far, d1) * d1 * viewDepthBiased / b;
}

// 把被偏置过的视深 z' 精确还原：depth = A − b / z，depth' = depth − δ ⇒ 1 / z = 1 / z' − δ / b，
// b = near·far / (far − near)。**编码被钳位的像素**（w 恰为钳位值，δ 还原不全）改走名义反解。
// 退化入参原样返回 z'：w 不在 (基准, 判定上限) 内（普通像素 1.0、背景 0、NaN）、退化相机、z' ≤ 0、
// 还原结果非正。
fn cssmUndoGroundBias(viewDepthBiased: f32, w: f32, near: f32, far: f32) -> f32 {
  if (!(w > cssmGroundBiasWBase) || !(w < cssmGroundBiasFlagMax) || !(near > 0.0) || !(far > near) || !(viewDepthBiased > 0.0)) { return viewDepthBiased; }
  if (w >= cssmGroundBiasWClampMax) { return cssmUndoGroundBiasNominal(viewDepthBiased, near, far); }
  let deltaOverB = (w - cssmGroundBiasWBase) / cssmGroundBiasWScale * (far - near) / (near * far);
  let inv = 1.0 / viewDepthBiased - deltaOverB;
  return select(viewDepthBiased, 1.0 / inv, inv > 0.0);
}
`;

/**
 * CPU 镜像 — gbufGroundBiasW（逐步 f32、与 WGSL 同序）：δ ≤ 0 → 1.0；否则 0.5 + min(δ·缩放, 钳位)。
 */
export function gbufGroundBiasW(delta: number): number {
  const d = fr(delta);
  if (!(d > 0)) return 1;
  const scaled = fr(fr(d) * fr(SHADOW_GROUND_BIAS_W_SCALE));
  return fr(fr(SHADOW_GROUND_BIAS_W_BASE) + fr(Math.min(scaled, fr(SHADOW_GROUND_BIAS_W_CLAMP))));
}

/**
 * CPU 镜像 — cssmUndoGroundBiasNominal（逐步 f32、与 WGSL 同序）：名义两步反解，给**编码被钳位**的
 * 像素用（钳位发生在编码段，实际施加的偏置没被钳）。不动点 x ← z' + bias(x)·x·z' / b 两步：
 * d1 = z' + bias(z')·z'·z' / b；返回 z' + bias(d1)·d1·z' / b。退化入参原样返回。
 */
export function shadowUndoGroundBiasNominal(viewDepthBiased: number, near: number, far: number): number {
  const z = fr(viewDepthBiased);
  const n = fr(near);
  const f = fr(far);
  if (!(z > 0) || !(n > 0) || !(f > n)) return z;
  const b = fr(fr(n * f) / fr(f - n));
  if (!(b < F32_MAX)) return z;
  const lift = (bias: number, x: number): number => fr(fr(fr(bias * x) * z) / b);
  const d1 = fr(z + lift(shadowGroundBiasStd(n, f, z), z));
  return fr(z + lift(shadowGroundBiasStd(n, f, d1), d1));
}

/**
 * CPU 镜像 — cssmUndoGroundBias（逐步 f32、与 WGSL 同序）：把被偏置过的视深 z' 精确还原。
 * `w` 是编码钳位值（≥ {@link SHADOW_GROUND_BIAS_W_CLAMP_MAX}，δ 还原不全）时走名义反解
 * （{@link shadowUndoGroundBiasNominal}），否则走闭式：`deltaOverB = ((w − 0.5) / 缩放 ·
 * (far − near)) / (near · far)`，`inv = 1/z' − deltaOverB`，`inv > 0` 时返回 `1 / inv`。
 * 退化入参原样返回 viewDepthBiased：w 不在 (0.5, 0.875) 内（普通像素 1.0、背景 0、NaN）、near ≤ 0、
 * far ≤ near、z' ≤ 0、还原结果非正（z' 被偏置到比 δ/b 的倒数还近）。
 */
export function shadowUndoGroundBiasExact(viewDepthBiased: number, w: number, near: number, far: number): number {
  const z = fr(viewDepthBiased);
  const w32 = fr(w);
  const n = fr(near);
  const f = fr(far);
  if (!(w32 > fr(SHADOW_GROUND_BIAS_W_BASE)) || !(w32 < fr(SHADOW_GROUND_BIAS_FLAG_MAX)) || !(n > 0) || !(f > n) || !(z > 0)) return z;
  // 编码被钳位：读到的 δ 只是钳位值，改走名义反解（按 z' 自己估偏置量）
  if (w32 >= fr(SHADOW_GROUND_BIAS_W_CLAMP_MAX)) return shadowUndoGroundBiasNominal(z, n, f);
  // WGSL：(w - base) / scale * (far - near) / (near * far)，即 (((w − base) / scale) · (far − near)) / (near · far)
  const deltaOverB = fr(fr(fr(fr(fr(w32 - fr(SHADOW_GROUND_BIAS_W_BASE)) / fr(SHADOW_GROUND_BIAS_W_SCALE)) * fr(f - n)) / fr(n * f)));
  const inv = fr(fr(1 / z) - deltaOverB);
  return inv > 0 ? fr(1 / inv) : z;
}

/**
 * CPU 参考 — 引擎顶点级偏置量（深度单位）= max(K·ULP, (δ_min / R)·b / 视深²)，逐步 f32、与 WGSL
 * {@link GROUND_DEPTH_BIAS_WGSL} 的 `groundDepthBiasStdWgsl` 同序（不假设乘加融合）。near / far /
 * viewDepth 同单位（引擎里是归一化单位）。退化入参返回 0。与引擎 {@link groundDepthBiasStd}
 * （f64）逐点相对误差 ≤ 1e-6（tests/shadow/shadowGroundBias.spec）。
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
