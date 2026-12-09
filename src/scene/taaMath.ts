/**
 * taaMath — TAA（时域抗锯齿）的纯数学参考实现（CPU、f64）。
 *
 * 为什么有这个模块：
 * - TAA 的抖动 / 重投影 / 邻域盒裁剪在 GPU（WGSL，`shaders/TAAShader.ts`）里跑，
 *   node 里执行不了 WGSL；本模块是与 WGSL **同式**的 CPU 版，供 vitest 对账，
 *   也供独立检查 agent 在真实抓帧之外做数值复算（设计文档第 ② 波 §5.1）。
 * - **零 import**：不依赖任何引擎模块（也不 import `renderer/CameraUniforms` 的
 *   `CameraJitter`——参数按结构类型书写，`CameraJitter` 自动兼容）。因此本文件可以
 *   单独拷走运行，测试也不必把 WebGPU 类型 / 场景依赖带进来。
 *
 * 颜色域（设计文档 §3.1 规则 A）：混合、裁剪、统计一律直接作用于 RT 原值，
 * 不做 gamma / sqrt 编码（enc / dec ≡ 恒等）。将来统一色彩管线（S6）时只改这一处。
 */

// ── 抖动（设计文档附录 B）───────────────────────────────────────────────────

/** 抖动相数：8 相 Halton(2,3)（与参考实现 `taa.ts:37` 的 8 相一致）。 */
export const TAA_JITTER_PHASES = 8;

/** 地球长半轴（米）：深度交叉点与 near（归一化单位）的换算共用（附录 A.3）。 */
const EARTH_SEMIMAJOR_M = 6378137;

/**
 * 基数 `base` 的 Halton 序列第 `index` 项（radical inverse），`index ≥ 1`、`base ≥ 2`。
 * 例：`halton(1, 2) = 0.5`、`halton(3, 2) = 0.75`、`halton(5, 3) = 7/9`。
 * `index < 1` → 0（调用方由 {@link TAA_JITTER_PHASES} 保证 index ≥ 1）。
 * 实现为「反向累加」：f 逐位除以基数，r 加上该位——与测试里的 Horner 式是两条独立算式。
 */
export function halton(index: number, base: number): number {
  let i = Math.floor(index);
  let f = 1;
  let r = 0;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

/**
 * 第 `phase` 相（0..7，任意整数按 8 循环）的抖动偏移（像素、y 向下），已乘 `spread`。
 * 公式与附录 B 表一致：`jx = (halton(i, 2) − 0.5)·spread`、`jy = (halton(i, 3) − 0.5)·spread`，
 * `i = phase % 8 + 1`。`spread = 0` → 精确的 `(0, 0)`（不让 jy 带出 −0：逐位断言与 UBO 载荷都区分 ±0）。
 */
export function taaJitter(phase: number, spread: number): { x: number; y: number } {
  if (spread === 0) return { x: 0, y: 0 };
  const p = ((Math.floor(phase) % TAA_JITTER_PHASES) + TAA_JITTER_PHASES) % TAA_JITTER_PHASES;
  const i = p + 1;
  return { x: (halton(i, 2) - 0.5) * spread, y: (halton(i, 3) - 0.5) * spread };
}

/**
 * 投影矩阵副本加裁剪空间平移（f64；不修改入参；返回 16 元素列主序 `number[]`）——TAA 抖动的唯一算式。
 *
 * 语义（附录 B）：抖动帧的像素 `(i, j)` 中心采的是**未抖动帧**上
 * `(i + 0.5 + x, j + 0.5 + y)` 那个点（单位像素、y 向下）。等价说法：世界点 X 在抖动帧
 * 的帧缓冲位置 = 未抖动位置 − `(jx, jy)` 像素。于是 `ndc' = ndc − (jxNdc, −jyNdc)`，即裁剪坐标
 *   `clip.x' = clip.x − jxNdc·clip.w`、`clip.y' = clip.y + jyNdc·clip.w`，
 * 列主序四条元素式：
 *   `P'[8] −= jxNdc·P[11]`、`P'[9] += jyNdc·P[11]`、
 *   `P'[12] −= jxNdc·P[15]`、`P'[13] += jyNdc·P[15]`，
 * `jxNdc = 2·x/viewportWidth`、`jyNdc = 2·y/viewportHeight`。本引擎 `P[11] = −1`、`P[15] = 0`
 * → 只有 `[8]` / `[9]` 会变；`[12]` / `[13]` 是通式，留给非标准投影。
 *
 * 关于 `[9]` 的符号（重要）：设计文档附录 B 的矩阵式把 `[9]` / `[13]` 写成了 `−=`，那与同一
 * 附录的语义（上段）、T1-4 的黄金性质（`fb_jitter(X) = fb_unjitter(X) − (jx, jy)`）以及 §5.4
 * WGSL 的 `ndcS = ndc + (jxNdc, −jyNdc)` **自相矛盾**；照抄 `−=` 会让抖动内容在 y 上偏 `2·jy`
 * 像素。本实现以语义为准（`+=`），`tests/scene/taaMath.spec.ts` 的 T1-4 逐相位钉死。
 *
 * 该轴抖动为 0 / 非有限 / 视口非正 → 该轴两个元素原样复制（±0 的比特模式也不动），
 * 因此「零抖动 ≡ 不抖动」是逐位恒等，`buildCameraRtcTail(camera, 零抖动)` 与不传抖动同码。
 *
 * 参数类型与 `renderer/CameraUniforms` 的 `CameraJitter` 结构一致（本模块不 import 引擎，
 * 靠结构类型自动兼容）。
 */
export function jitterProjection(
  proj: ArrayLike<number>,
  jitter: { x: number; y: number; viewportWidth: number; viewportHeight: number },
): number[] {
  const out = new Array<number>(16);
  for (let k = 0; k < 16; k++) out[k] = proj[k];
  const { x, y, viewportWidth, viewportHeight } = jitter;
  if (x !== 0 && Number.isFinite(x) && viewportWidth > 0) {
    const jxNdc = (2 * x) / viewportWidth;
    out[8] -= jxNdc * proj[11];
    out[12] -= jxNdc * proj[15];
  }
  if (y !== 0 && Number.isFinite(y) && viewportHeight > 0) {
    const jyNdc = (2 * y) / viewportHeight;
    out[9] += jyNdc * proj[11];
    out[13] += jyNdc * proj[15];
  }
  return out;
}

/**
 * 重投影两条路（worldPos 远 / 深度近）的交叉深度（归一化单位）：`D× = 6164·√near(m) / R`
 * （附录 A.3：worldPos 误差 `1097/D` px 与深度误差 `2.9e-5·D/near` px 的交点）。
 * `near` 也按归一化单位传入（本引擎 near 即以 R 为 1 的椭球单位）。
 */
export function taaDepthCross(nearNormalized: number): number {
  return (6164 * Math.sqrt(nearNormalized * EARTH_SEMIMAJOR_M)) / EARTH_SEMIMAJOR_M;
}

// ── 重投影（设计文档 §3.4 / §5.4）──────────────────────────────────────────

/** 列主序 4×4 × vec4（f64，矩阵元素取 f32 值当精确数）。 */
function mul4(m: ArrayLike<number>, v: readonly number[]): number[] {
  const out = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let c = 0; c < 4; c++) s += m[c * 4 + r] * v[c];
    out[r] = s;
  }
  return out;
}

/**
 * 与 `TaaParams` UBO（§5.3）同集合的重投影输入：矩阵按列主序 16 元素 f64 传入，
 * 其余与 WGSL 读到的 uniform 一一对应。相机相对链（`prevViewRotProj × (Rᵀ·v + ΔC, 1)`）
 * 全程不出现绝对世界坐标的 f32 大数相消（§3.4 的数值依据）。
 */
export interface TaaReprojectInput {
  /** 片元 `@builtin(position)`：像素中心坐标（y 向下；第一个像素中心 = 0.5）。 */
  pixelX: number;
  pixelY: number;
  /** G-Buffer 深度（WebGPU 0..1）；≥ 1 = 天空 / 被远平面裁掉（只按旋转重投影）。 */
  depth: number;
  /** G-Buffer worldPos 的 xyz（归一化 ECEF）；只在实际走远分支时读取——且只取它的视轴深度。 */
  worldPos: readonly [number, number, number];
  viewportWidth: number;
  viewportHeight: number;
  /** 本帧**未抖动**投影的 `(P[0], P[5], P[10], P[14])`。 */
  projParams: readonly [number, number, number, number];
  /** 上一帧的 `Proj_prev(未抖动) × R_prev`（f64 预乘，列主序）。 */
  prevViewRotProj: ArrayLike<number>;
  /** `R_cur` 的转置嵌入 4×4（列主序，第 4 行 / 列为 0,0,0,1）。 */
  curViewRotT: ArrayLike<number>;
  /** `(C_cur − C_prev)`：相机位移（归一化 ECEF，f64 相减后传 f32）。 */
  camDelta: readonly [number, number, number];
  /** 上一帧相机位置的 fround 高 / 低位（与 `buildCameraRtcTail` 的 double-single 同拆分）。 */
  prevCamHi: readonly [number, number, number];
  prevCamLo: readonly [number, number, number];
  /** 近 / 远分支的交叉深度（归一化单位，{@link taaDepthCross} 的返回）。 */
  depthCross: number;
}

/** {@link taaReprojectReference} 的返回：上一帧影像位置 + 是否在屏内 + 实际走的分支。 */
export interface TaaReprojectResult {
  /** 上一帧影像里的位置 `[u, v]`（0..1，左上原点、y 向下）。无效时按 WGSL 取 (0.5, 0.5)。 */
  uv: readonly [number, number];
  onScreen: boolean;
  path: 'sky' | 'near' | 'far';
}

/**
 * 三分支重投影的 CPU 参考（与 §5.4 `fs_main` 逐式相同；T1-7 的端到端黄金测试用它当参考答案）：
 *
 * 1. `dir` 用**像素中心**（不含抖动）：输出图像定义在未抖动网格上，历史取同一屏幕位置才对
 *    得上；加抖动会让历史偏移 ≤ 0.5 px（第 1 轮真机 42–70% 像素被裁）；
 * 2. 天空（depth ≥ 1）：只按旋转重投影（无穷远，平移不参与；`dir` 先经 `R_curᵀ` 转到世界相对方向）；
 * 3. 远（视轴深度 > depthCross）：worldPos 只提供**视轴深度**——
 *    `v = worldPos − prevCamHi − prevCamLo − camDelta`（= worldPos − C_cur，Sterbenz 先减高位、
 *    低位）在当前相机前向上的投影（世界前向 = −curViewRotT 第 3 列 = −view 第 3 行）；位置沿
 *    像素中心射线重建 `rel = R_curᵀ·(dir·D_axis) + ΔC`。G-Buffer 是抖动渲染的，直接投影
 *    worldPos 得到的是采样点 p + j 而不是像素中心（位移里混进本帧抖动）；
 * 4. 近：`rel = R_curᵀ·(dir·D) + ΔC`（D = 深度线性化）→ 上一帧裁剪坐标；
 * 5. `prevUv = (ndc.x·0.5 + 0.5, 0.5 − ndc.y·0.5)`；`w ≤ 0` 或出屏 → 历史无效。
 */
export function taaReprojectReference(input: TaaReprojectInput): TaaReprojectResult {
  const [p00, p11, pa, pb] = input.projParams;
  const ndcX = (input.pixelX / input.viewportWidth) * 2 - 1;
  const ndcY = 1 - (input.pixelY / input.viewportHeight) * 2;
  const dir = [ndcX / p00, ndcY / p11, -1];

  let prevClip: number[];
  let path: 'sky' | 'near' | 'far';
  if (input.depth >= 1) {
    path = 'sky';
    // 无穷远：平移不参与，但**当前视线必须先经 R_curᵀ 转成世界相对方向**，再由上一帧相机投影
    // （§3.4 与 §5.4 的字面伪代码漏了这一步：`prevViewRotProj × dir` 会把「当前视图空间的
    // 方向」当成世界向量，相机旋转时天空历史整体错位——T1-7a 的旋转机位用例钉住）。
    const len = Math.hypot(dir[0], dir[1], dir[2]);
    const worldDir = mul4(input.curViewRotT, [dir[0] / len, dir[1] / len, dir[2] / len, 0]);
    prevClip = mul4(input.prevViewRotProj, [worldDir[0], worldDir[1], worldDir[2], 0]);
  } else {
    const dist = pb / (input.depth + pa);
    if (dist > input.depthCross) {
      path = 'far';
      // v = worldPos − C_cur（Sterbenz：先减上一帧位置的高 / 低位，再减帧间位移）
      const vWorld = [
        input.worldPos[0] - input.prevCamHi[0] - input.prevCamLo[0] - input.camDelta[0],
        input.worldPos[1] - input.prevCamHi[1] - input.prevCamLo[1] - input.camDelta[1],
        input.worldPos[2] - input.prevCamHi[2] - input.prevCamLo[2] - input.camDelta[2],
      ];
      // 世界前向 = −(curViewRotT 第 3 列)：列主序下第 3 列是下标 8 / 9 / 10。
      const forwardCur = [-input.curViewRotT[8], -input.curViewRotT[9], -input.curViewRotT[10]];
      const distAxis = vWorld[0] * forwardCur[0] + vWorld[1] * forwardCur[1] + vWorld[2] * forwardCur[2];
      const rel = mul4(input.curViewRotT, [dir[0] * distAxis, dir[1] * distAxis, dir[2] * distAxis, 0]);
      rel[0] += input.camDelta[0];
      rel[1] += input.camDelta[1];
      rel[2] += input.camDelta[2];
      prevClip = mul4(input.prevViewRotProj, [rel[0], rel[1], rel[2], 1]);
    } else {
      path = 'near';
      const rel = mul4(input.curViewRotT, [dir[0] * dist, dir[1] * dist, dir[2] * dist, 0]);
      rel[0] += input.camDelta[0];
      rel[1] += input.camDelta[1];
      rel[2] += input.camDelta[2];
      prevClip = mul4(input.prevViewRotProj, [rel[0], rel[1], rel[2], 1]);
    }
  }

  const validW = prevClip[3] > 1e-12;
  const invW = validW ? 1 / prevClip[3] : 0;
  const u = prevClip[0] * invW * 0.5 + 0.5;
  const v = 0.5 - 0.5 * (prevClip[1] * invW);
  const onScreen = validW && u >= 0 && u <= 1 && v >= 0 && v <= 1;
  return { uv: [u, v], onScreen, path };
}

// ── 内容年龄上限（影像 / 地形瓦片到位后的历史权重恢复曲线）──────────────────────

/** 内容年龄上限的起点（帧）：内容变化当帧静止像素的历史权重上限（新内容按 1/10 每帧采纳）。 */
export const TAA_CONTENT_AGE_FLOOR = 9;
/** 内容年龄上限的逐帧增长比：9 × 1.1^36 ≈ 278 ≥ 255，即约 0.6 秒（60 fps）回到上限。 */
export const TAA_CONTENT_AGE_GROWTH = 1.1;

/**
 * 距上次内容变化 `framesSinceChange` 帧时的历史权重上限：
 * `min(historyMaxWeight, 9 × 1.1^f)`；f 非有限或 < 0 按 0。`historyMaxWeight` 由调用方
 * 夹取（`TaaController.packParams`），本函数不再夹。
 *
 * 它压不住「从零开始累积」的历史：对一切 f ≥ 0 有 9 × 1.1^f ≥ f + 1（f ≈ 1.61 处差最小，
 * 约 7.88，之后单调扩大），而 reset / 刚开启后第 n 帧的历史权重 ≤ n + 1——所以 TAA 开启后
 * 的收敛与没有这个上限时逐帧相同；它只约束「内容变了、历史却已经很长的像素」。
 */
export function taaContentAgeCap(framesSinceChange: number, historyMaxWeight: number): number {
  const f = Number.isFinite(framesSinceChange) && framesSinceChange > 0 ? framesSinceChange : 0;
  return Math.min(historyMaxWeight, TAA_CONTENT_AGE_FLOOR * Math.pow(TAA_CONTENT_AGE_GROWTH, f));
}

// ── 邻域盒裁剪 + 混合（设计文档 §5.4 第 3 段）────────────────────────────────

/**
 * 邻域盒半宽的绝对下限（= 1.5/255，与 WGSL 里的常量 0.00588235294 同值）：σ≈0 的平坦区里，
 * 历史与邻域均值之差只来自量化噪声（f16 历史 / 8 bit 纹理，色度通道的 σ 常常只有 0.2 级），
 * 只靠 1e-4 的下限会让这些像素间歇出盒、历史权重被反复削减而攒不长（2026-12-10 真机：
 * 粒子页 3.6–5.8% 像素 kept<20）。低于本下限的偏差不可见，不值得拒绝。
 * 它只用于**接受判定**（半宽 = max(盒宽系数·σ, 本值, 1%·|均值|)）；裁剪位置仍用紧盒
 * max(盒宽系数·σ, 1e-4)，被拒绝的历史压到 ≈ 邻域均值。
 */
export const TAA_BOX_MIN_HALF = 1.5 / 255;

/** 颜色 ↔ YCoCg（盒在 YCoCg 上比 RGB 更贴边；与 WGSL 同式）。 */
function toYCoCg(c: readonly number[]): number[] {
  return [
    0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2],
    0.5 * (c[0] - c[2]),
    -0.25 * c[0] + 0.5 * c[1] - 0.25 * c[2],
  ];
}
function toRGB(y: readonly number[]): number[] {
  return [y[0] + y[1] - y[2], y[0] + y[2], y[0] - y[1] - y[2]];
}

/**
 * WGSL `sanitize` 的 CPU 版：任一通道 NaN 或 `|c| ≥ 60000` → 整向量 0（HDR 场景 RT 的
 * inf / NaN 一旦进历史就永远洗不掉）；否则逐通道 clamp 到 `[0, 60000]`。
 */
function sanitize3(c: readonly number[]): number[] {
  if (!(c[0] === c[0] && c[1] === c[1] && c[2] === c[2])) return [0, 0, 0];
  if (!(Math.abs(c[0]) < 60000 && Math.abs(c[1]) < 60000 && Math.abs(c[2]) < 60000)) return [0, 0, 0];
  return [Math.min(Math.max(c[0], 0), 60000), Math.min(Math.max(c[1], 0), 60000), Math.min(Math.max(c[2], 0), 60000)];
}

/** {@link taaClipBlendReference} 的参数（与 `TaaSettings` 的同名字段同口径，TaaController 负责夹取）。 */
export interface TaaClipBlendSettings {
  /** 静止 / 运动像素的盒宽（σ 的倍数，缺省 3 / 1.5；按 `motionPx·4` 夹到 0..1 线性过渡）。 */
  boxStill: number;
  boxMove: number;
  /** 静止像素的历史累积上限（历史 alpha 的最大 kept + 1；缺省 255）。对应 WGSL `p.misc.z`。 */
  historyMaxWeight: number;
  /** 运动像素的历史累积上限（缺省 19，固定不放宽）。对应 WGSL `p.movingLimits.x`。 */
  movingMaxWeight: number;
  /**
   * 内容年龄上限（= 着色器 `p.movingLimits.y`，{@link taaContentAgeCap} 的返回；缺省不限制）。
   * 运动像素的实际下限不低于 `movingMaxWeight`（与着色器同式）。
   */
  contentCap?: number;
  /** 逐像素位移超过它（缺省 8 px）→ 历史整帧丢弃（与 WGSL `MOTION_RESET_PX` 一致）。 */
  motionResetPx: number;
  /** 历史可用 = 重投影在屏内且本帧不是 reset。false → 输出 = cur、权重 1（与 reset 同路径）。 */
  historyValid: boolean;
}

/**
 * 邻域盒裁剪 + 混合的 CPU 参考（与 §5.4 第 3 段逐式相同）：
 *
 * - 邻域统计取 `neighborhood` 里全部样本（3×3 = 9 或 cross = 5，形状由调用方给的数组决定），
 *   YCoCg 的均值 / 标准差**不加权**；
 * - 历史按「向均值裁剪」进盒（盒角不偏色），盒分两个口径：
 *   接受判定用 `out0 = |dY| / boxHalf`，`boxHalf = max(紧盒, 1.5/255, 1%·|均值|)`——绝对
 *   下限 {@link TAA_BOX_MIN_HALF} 挡住 σ≈0 的平坦区的量化噪声，`out0 > 1` = 被拒绝（削减
 *   kept）；裁剪位置另用紧盒 `extTight = max(盒宽系数·σ, 1e-4)`：判定出盒的历史裁到
 *   `mean + dY/max(out0Tight, 1)` ≈ 邻域均值（残色不可见），判定在盒内的历史原样参与混合；
 * - 历史权重三档（与 WGSL 第 3 段同式）：
 *   - 静止像素（`motionPx·4 ≤ 0.01`）上限 `historyMaxWeight`（缺省 255）；
 *   - 运动像素上限 `movingMaxWeight`（缺省 19，固定不放宽：运动中历史每帧被重投影
 *     重采样，稳态细节 ≈ 1/(W+1)）；
 *   - 新内容抑制（两条路径都生效）：裁剪后的历史贴在邻域样本 RGB 的某一侧极值
 *     （容差 `max(1%·(1 + |hist|), 10%·跨度)`），且入参 `cur`（= 着色器的中心样本
 *     `centerC`，不是含邻域泄漏的 gather 估计）的亮度与裁剪前历史的亮度差超过
 *     `max(0.02, 5%·历史Y)` → 上限退回 `min(上限, movingMaxWeight)`（新线 / 被揭露的
 *     背景按 1/(movingMaxWeight+1) 每帧显出，不再被长历史压住）；只在局部跨度
 *     （邻域 RGB 逐通道 max − min 的最大值）≥ 1/16 时启用，低对比纹理不抑制；
 *   - 内容年龄上限 `contentCap`（= 着色器 `p.movingLimits.y`，{@link taaContentAgeCap}
 *     的返回；缺省不限制）：再取 `min`，运动像素不低于 `movingMaxWeight`；
 *   `kept = min(histWeight, maxWeight) · clamp(2 − out0, 0.5, 1)`（裁得越狠越不可信）；
 *   逐像素位移 > `motionResetPx`（缺省 8 px）或历史不可用时 `kept = 0`（整帧丢弃）；
 * - `out = (cur + kept·histC) / (1 + kept)`，返回的 `weight` = 写进历史 alpha 的累积权重
 *   （`kept + 1`，下一帧作为 `histWeight` 读回）。
 */
export function taaClipBlendReference(
  cur: readonly number[],
  neighborhood: ReadonlyArray<readonly number[]>,
  hist: readonly number[],
  histWeight: number,
  motionPx: number,
  settings: TaaClipBlendSettings,
): { out: number[]; weight: number } {
  const n = Math.max(1, neighborhood.length);
  const m1 = [0, 0, 0];
  const m2 = [0, 0, 0];
  for (const sample of neighborhood) {
    const y = toYCoCg(sanitize3(sample));
    for (let k = 0; k < 3; k++) {
      m1[k] += y[k];
      m2[k] += y[k] * y[k];
    }
  }
  const mean = m1.map((v) => v / n);
  const sigma = m2.map((v, k) => Math.sqrt(Math.max(v / n - mean[k] * mean[k], 0)));

  // 盒分两个口径（与 WGSL 同式）：
  //  - 紧盒 extTight = max(盒宽系数·σ, 1e-4)：裁剪位置——出盒的历史被压到 ≈ 邻域均值，
  //    残色不可见（若裁到带下限的盒边，残色会留在「均值 + 1.5 级」上按长历史慢慢衰减）；
  //  - 接受判定 boxHalf = max(extTight, 绝对下限 {@link TAA_BOX_MIN_HALF}, 1%·|均值|)：
  //    σ≈0 的平坦区里历史与均值之差只来自量化噪声（f16 历史 / 8 bit 纹理），只靠 1e-4 会
  //    间歇出盒、权重被反复削减而攒不长；低于下限的偏差不可见，不值得拒绝。
  // 盒宽：静止 → boxStill、运动 ≥ 0.25 px → boxMove（4·motionPx 夹到 0..1 线性过渡）。
  const motion = Math.min(Math.max(motionPx * 4, 0), 1);
  const box = settings.boxStill + (settings.boxMove - settings.boxStill) * motion;
  const extTight = sigma.map((s) => Math.max(box * s, 1e-4));
  const boxHalf = extTight.map((e, k) => Math.max(e, TAA_BOX_MIN_HALF, 0.01 * Math.abs(mean[k])));

  const hy = toYCoCg(sanitize3(hist));
  const dY = hy.map((v, k) => v - mean[k]);
  // outside = 接受判定（削减 kept）；outsideTight = 裁剪位置。判定在盒内 → 历史原样参与混合；
  // 判定出盒 → 裁到紧盒边（≈ 邻域均值）。boxHalf ≥ extTight → outside ≤ outsideTight，公式安全。
  const ratio = dY.map((v, k) => Math.abs(v) / boxHalf[k]);
  const outside = Math.max(ratio[0], ratio[1], ratio[2]);
  const ratioTight = dY.map((v, k) => Math.abs(v) / extTight[k]);
  const outsideTight = Math.max(ratioTight[0], ratioTight[1], ratioTight[2]);
  const clippedY = outside > 1 ? mean.map((v, k) => v + dY[k] / Math.max(outsideTight, 1)) : hy;
  const histRGB = toRGB(clippedY);

  // 新内容抑制的判据（与 WGSL 第 3 段同式）：邻域样本（先过 sanitize3）的逐通道 RGB
  // min/max——历史是否贴在某一侧极值；极值侧的容差见下方 tol。
  const rgbMin = [Infinity, Infinity, Infinity];
  const rgbMax = [-Infinity, -Infinity, -Infinity];
  for (const sample of neighborhood) {
    const c = sanitize3(sample);
    for (let k = 0; k < 3; k++) {
      rgbMin[k] = Math.min(rgbMin[k], c[k]);
      rgbMax[k] = Math.max(rgbMax[k], c[k]);
    }
  }

  // 静止档判据：与 WGSL `motion = clamp(motionPx·4, 0, 1); motion <= 0.01` 等价——
  // 在 0.01 这个阈值处 clamp 尚未生效（只有 motionPx > 0.25 才会被夹到 1），两式一致。
  const still = motionPx * 4 <= 0.01;
  const movingMax = Math.max(settings.movingMaxWeight, 1);
  // 新内容抑制（与 WGSL 第 3 段同式）：历史（裁剪后）贴在邻域某一侧极值，且本像素中心
  // 样本 cur 的亮度明显偏离裁剪前的历史亮度（阈值 max(0.02, 5%·历史Y)；着色器用 centerC，
  // 不用含邻域泄漏的 gather 估计）→ 新出现的细特征 / 被揭露的背景：上限退回 movingMax。
  // 只在局部跨度 ≥ 1/16（≈16 级）时启用：低对比纹理里 1% 的绝对容差相当于跨度的三分之一，
  // 「贴极值」轻易命中，会把百分之几的静止像素长期钉在 movingMax（2026-12-10 真机）。
  // 极值容差 = max(1%·(1 + |hist|), 10%·跨度)：高对比新内容抑制到历史盖过跨度的 10% 为止。
  // 运动像素本来就在 movingMax，退回后不变；常量输入的亮度差为 0，不触发。
  const rangeC = Math.max(rgbMax[0] - rgbMin[0], rgbMax[1] - rgbMin[1], rgbMax[2] - rgbMin[2]);
  const tol = histRGB.map((h) => Math.max(0.01 * (1 + Math.abs(h)), 0.1 * rangeC));
  const atExtreme = [0, 1, 2].every((k) => histRGB[k] <= rgbMin[k] + tol[k])
    || [0, 1, 2].every((k) => histRGB[k] >= rgbMax[k] - tol[k]);
  const curDiffY = Math.abs(toYCoCg(sanitize3(cur))[0] - hy[0]);
  const suppress = rangeC >= 0.0625 && atExtreme && curDiffY > Math.max(0.02, 0.05 * hy[0]);
  const baseMax = still ? settings.historyMaxWeight : movingMax;
  // 内容年龄上限（= WGSL p.movingLimits.y，{@link taaContentAgeCap} 的返回；缺省不限制）：
  // 运动像素不低于 movingMax（相机运动时瓦片集合每帧都在变，不能把运动像素压到 9）。
  const contentCap = settings.contentCap === undefined
    ? Infinity
    : Math.max(settings.contentCap, still ? 0 : movingMax);
  const maxWeight = Math.min(suppress ? Math.min(baseMax, movingMax) : baseMax, Math.max(contentCap, 1));
  const keptRaw = settings.historyValid && motionPx <= settings.motionResetPx
    ? Math.min(histWeight, maxWeight)
    : 0;
  const kept = keptRaw * Math.min(Math.max(2 - outside, 0.5), 1);
  return {
    out: cur.map((v, k) => (v + kept * histRGB[k]) / (1 + kept)),
    weight: kept + 1,
  };
}

/**
 * 一帧的 3×3 样本给一个输出像素带来的平均权重（参考实现 `taa.ts:43-52` 同式；S5 时域升采样
 * 用它算历史的 `maxWeight`）。`ratio` = 输出像素 / 场景像素（本波恒 1）；核常数 5 与 WGSL 里
 * 写死的 `exp(-5.0·d²)` 一致；相数 8×8。
 */
export function taaMeanWeight(ratio: number): number {
  let sum = 0;
  const n = 8;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      for (let y = -1; y <= 1; y++) {
        for (let x = -1; x <= 1; x++) {
          const dx = (i + 0.5) / n - 0.5 + x;
          const dy = (j + 0.5) / n - 0.5 + y;
          sum += Math.exp(-5 * (dx * dx + dy * dy) * ratio);
        }
      }
    }
  }
  return sum / (n * n);
}
