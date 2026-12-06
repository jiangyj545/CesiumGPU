import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';
import type { Camera } from '../scene/Camera';

/**
 * SphFluid — 位置基流体（PBF）确定性 CPU 求解器 + 实例化公告板球渲染 pass（任务包 K，2026-12-06）。
 *
 * ## 算法出处（原创实现，只照公开论文公式手写，未复制任何第三方源码）
 * Position Based Fluids，M. Macklin & M. Müller，ACM TOG 32(4)，2013（SIGGRAPH 2013）。
 * 核函数取 Müller et al. 2003（"Particle-based fluid simulation for interactive
 * applications"）的三维 poly6 / spiky 核：
 *
 *   W_poly6(r, h)      = 315 / (64 π h⁹) · (h² − r²)³          （0 ≤ r ≤ h，∫_ℝ³ W = 1）
 *   ∇W_spiky(r, h)     = −45 / (π h⁶) · (h − r)² · r̂            （0 ≤ r ≤ h）
 *
 * 每步（论文 Algorithm 1）：
 *   1. v ← v + dt·g；y ← x + dt·v（预测位置；边界 = 水箱六面钳回，反弹系数 0）
 *   1b. **镜像边界粒子**（缺省开）：距任一箱壁 < h 的真实粒子在墙另一侧生成虚拟粒子（位置反射、速度法向
 *       取反），与真实粒子一起进网格、算密度 / 梯度 / λ / XSPH，但不被修正、不积分、不渲染
 *   2. 由 y 建**均匀网格哈希**（格长 = h，计数排序每步重建；镜像落在箱外一圈晕圈格里）与**邻居对表**
 *      （半邻域搜索，每对只存一次，r_ij < h）
 *   3. 迭代 `iterations` 次：
 *      a) 每个邻居对只求值一次，成对对称累加：ρ_i、ρ_j（poly6）与梯度统计
 *         `∇C_i = Σ_j ∇w̃_ij`、`Σ_k |∇_k C_i|² = |Σ_j ∇w̃_ij|² + Σ_j |∇w̃_ij|²`（spiky）
 *      b) `λ_i = −C_i / (Σ_k |∇_k C_i|² + ε)`，`C_i = ρ_i / ρ0 − 1`（**缺省单侧**：C_i < 0 时 λ_i = 0，
 *         自由面不被吸附——见 {@link SphFluidOptions.allowAttraction}）
 *      c) `Δp_i = (1/ρ0) Σ_j (λ_i + λ_j + s_corr_ij) ∇W_ij`，y ← y + Δp，再钳回边界；其中 s_corr 为论文
 *         §3.3.1 的人工压力（防结块短程排斥），单粒子每次迭代修正量限幅 maxCorrectionH·h
 *   4. v ← (y − x) / dt（速率限幅 `velocityClamp`）；**XSPH 粘度** `v_i ← v_i + c Σ_j (v_j − v_i) w̃_ij`；x ← y
 *
 * **归一化**：把质量折进核函数——`w̃ = W / S(h, Δ)`，S 为理想立方格子（间距 Δ，含自身）在半径 h 内的
 * poly6 之和 → 理想格子 Σ w̃ ≡ 1，即 ρ/ρ0 ≡ 1（内部粒子密度恒等于静止密度）；粒子质量 `m = ρ0 / S`。
 * `ε = epsilon / h²`（epsilon 无量纲），公式对长度缩放自洽。
 *
 * **确定性**：无随机数、固定遍历顺序、全部 Float64Array 运算（IEEE 754 双精度逐位可复现）；
 * 同输入同输出逐位相同。关掉镜像（`boundaryMirrors: false`）时轨迹与无镜像版本（K 包）逐位相同
 * （镜像槽位的累加乘 0 / 乘子 1.0 在 IEEE 下精确）。
 *
 * **性能布局**（8000 粒子 ≈ 8–10 万邻居对 / 步）：对表存格序槽位（邻居槽位相邻，求解全程在格序数组上做）；
 * 邻居搜索内层无分支（命中位推进游标）；Δp 的应用、箱壁钳回、障碍推出合为一遍且只扫真实粒子；
 * 镜像 × 镜像的对不进对表。实测（2026-12-06）交错累加器 / 按 i 分段寄存器缓存 / 每对分支判断镜像都**更慢**，
 * 故累加器保持每槽位一个 double 的独立数组（见 `.omc/handoffs/f-list-impl-m2.md`）。
 *
 * **渲染** {@link SphFluidPass}：自持 `IPass + TargetFormatAware`（经 `scene.effects.add` 挂载），
 * 每粒子一个屏幕对齐 quad（实例化），片元由 uv 还原球面法线做 Lambert + 高光、圆外 `discard`。
 * Effect 协议只给颜色目标、无深度附件 → pass **自备一张 `depth24plus` 深度纹理**作 render pass 的
 * `depthStencilAttachment`（随 `resize` 重建），粒子之间才有正确的遮挡；片元写 `frag_depth` 为
 * 球面深度（公告板平面朝相机前移 `n.z·radius`），相邻球的交线才像球而不是「贴片」。
 * 顶点存「相对场景中心的偏移（米）/ 地球半径」，VS 里加回中心（相机相对精度，照 `VegetationPlacement`
 * 的 `relCenter` 做法）。
 *
 * 已知限制：alpha 混合按实例顺序叠加（深度写入保证了遮挡关系，但半透明叠加顺序不排序）；障碍面没有镜像粒子
 * （障碍靠投影约束，贴障碍面的一层仍有少量密度亏缺）；镜像在每步开始时按预测位置生成、迭代期间不随真实粒子
 * 微动（与邻居对表同样冻结）。
 *
 * ```ts
 * const fluid = new SphFluid({ count: 4000 });
 * fluid.reset('damBreak');
 * fluid.stepSeconds(2);
 * const pass = new SphFluidPass(viewer.context, fluid, frame);
 * viewer.scene.effects.add(pass);
 * ```
 */

/** WGS84 半长轴（米）：归一化 ECEF 的单位换算（与 `Camera.EARTH_SCALE` 一致）。 */
export const SPH_EARTH_RADIUS_M = 6378137.0;

/** 三维向量（局部 ENU 米 或 归一化 ECEF，按上下文）。 */
export type Vec3 = [number, number, number];

/** 初始场景：`damBreak` 一侧水柱（缺省）、`doubleDam` 两侧水柱、`rest` 均匀满格静止水体。 */
export type SphScenario = 'damBreak' | 'doubleDam' | 'rest';

/** 轴对齐障碍盒（局部 ENU 米，相对水箱原点；粒子中心被推到盒外半个粒子间距处）。 */
export interface SphObstacle {
  min: Vec3;
  max: Vec3;
}

/** {@link SphFluid} 构造选项（全部可选，非法值抛 `RangeError` / `TypeError`）。 */
export interface SphFluidOptions {
  /** 粒子数（≥ 1 的整数）。缺省 4000。 */
  count?: number;
  /** 水箱尺寸 [x 东, y 北, z 天]（米，全部正有限数）。缺省 [24, 12, 10]。 */
  boxSize?: Vec3;
  /** 核半径 h（米，> 0）。缺省 = 静止间距 Δ / restRatio（按 count 与水柱体积自洽）。 */
  h?: number;
  /** 静止间距与核半径之比 Δ = restRatio·h（(0, 1)），只在未给 h 时用来推导 h。缺省 0.55。 */
  restRatio?: number;
  /** 静止密度 ρ0（kg/m³，> 0）。缺省 1000（水）。 */
  rho0?: number;
  /** 固定步长（秒，> 0）。缺省 1/60。 */
  dt?: number;
  /** 约束求解迭代次数（1–16 的整数）。缺省 3。 */
  iterations?: number;
  /** XSPH 粘度系数 c（0–1，0 = 无粘度）。缺省 0.1。 */
  viscosity?: number;
  /** 重力加速度（m/s²，局部 ENU）。缺省 [0, 0, -9.81]。 */
  gravity?: Vec3;
  /** 轴对齐障碍盒列表。缺省无。 */
  obstacles?: ReadonlyArray<SphObstacle>;
  /** 速率限幅（m/s，> 0）。缺省 0.5·h/dt（一步不超过半个核半径）。 */
  velocityClamp?: number;
  /** λ 正则化 epsilon（无量纲，> 0；ε = epsilon / h²）。缺省 1e-4。 */
  epsilon?: number;
  /**
   * 人工压力 k（≥ 0，0 = 关）：论文 §3.3.1 防结块项的短程变体 `s_corr = −k·h²·max(0, 1 − r/Δ)²`（r ≥ Δ 为 0，
   * 重合时最强），加在 (λ_i + λ_j) 上。论文原式 `(w̃(r)/w̃(Δ))⁴` 在静止格点上也非零（实测内部密度 −4%），
   * 这里改成只管重叠。缺省 0.5。
   */
  artificialPressure?: number;
  /** 每次迭代单粒子最大位置修正量（h 的倍数，> 0）。缺省 0.1。 */
  maxCorrectionH?: number;
  /**
   * 是否允许欠密度粒子相互吸引（论文原始的双侧约束）。缺省 false = 单侧：只在 ρ_i > ρ0 时
   * 推开、ρ_i < ρ0 不产生 λ。双侧约束下自由面粒子（ρ ≈ 0.55 ρ0）每步都被朝体内拉 →
   * 表面持续沸腾（本页水箱尺度下实测静止水体平均速率 7 m/s），故缺省关闭。
   */
  allowAttraction?: boolean;
  /**
   * 是否启用**镜像边界粒子**（缺省 true）：对距任一箱壁（x = 0 / sx、y = 0 / sy、z = 0；顶面开口不镜像）
   * < h 的真实粒子，在墙的另一侧生成虚拟粒子——位置关于墙面反射、速度法向分量取反（切向不变）；
   * 同时近多条墙的粒子生成 3 / 7 个镜像（棱 / 角）。镜像参与密度 / 梯度 / λ / XSPH 计算，但不被修正、
   * 不积分、不渲染（`count`、`positions`、`stats` 等对外视图仍只含真实粒子；`stats().boundaryMirrors`
   * / `boundaryMirrorCount` / `entryCount` 报告数量）。没有镜像时近壁一层粒子缺少半空间的邻居，密度只有
   * 0.8–0.95 ρ0（欠密度 → 单侧约束下 λ = 0 → 墙不回推，且贴壁处被压缩时才被箱壁钳回硬挡）；
   * 加镜像后静止水体近壁密度 ≈ ρ0。障碍面不做镜像（障碍靠投影约束）。
   */
  boundaryMirrors?: boolean;
}

/** {@link SphFluid.stats} 的返回。 */
export interface SphStats {
  /** 粒子数。 */
  count: number;
  /** 已推进步数。 */
  steps: number;
  /** 模拟时间（秒）。 */
  time: number;
  /** 上一步耗时（毫秒，`performance.now()`）。 */
  stepMs: number;
  /** 最大速率（m/s）。 */
  maxSpeed: number;
  /** 平均速率（m/s）。 */
  meanSpeed: number;
  /** 总动能（J）= ½ m Σ|v|²。 */
  kineticE: number;
  /** 平均密度（kg/m³）。 */
  meanRho: number;
  /** 最小密度（kg/m³）。 */
  minRho: number;
  /** 最大密度（kg/m³）。 */
  maxRho: number;
  /** 质心（米，局部 ENU，相对水箱原点）。 */
  com: Vec3;
  /** 上一步的邻居对数（含镜像粒子参与的对）。 */
  neighborPairs: number;
  /** 上一步（或 reset 时）的镜像边界粒子数（不含真实粒子；`boundaryMirrors: false` 时恒为 0）。 */
  boundaryMirrors: number;
}

// ── 核函数（纯函数） ──────────────────────────────────────────────────────────

/** poly6 归一化常数 315 / (64 π)。 */
const POLY6_K = 315 / (64 * Math.PI);
/** spiky 梯度常数 45 / π。 */
const SPIKY_GRAD_K = 45 / Math.PI;

/**
 * poly6 核 `W(r, h) = 315/(64 π h⁹) · (h² − r²)³`（未按静止密度归一，∫_ℝ³ W = 1；r ≥ h 为 0）。
 */
export function poly6Kernel(r: number, h: number): number {
  if (!Number.isFinite(r) || r < 0) throw new RangeError(`poly6Kernel: r 须为 ≥ 0 的有限数，收到 ${r}`);
  if (!Number.isFinite(h) || h <= 0) throw new RangeError(`poly6Kernel: h 须为正有限数，收到 ${h}`);
  if (r >= h) return 0;
  const t = h * h - r * r;
  return (POLY6_K / h ** 9) * t * t * t;
}

/**
 * spiky 核梯度模长 `|∇W(r, h)| = 45/(π h⁶) · (h − r)²`（方向沿连线；r ≥ h 为 0）。
 */
export function spikyGradientMagnitude(r: number, h: number): number {
  if (!Number.isFinite(r) || r < 0) throw new RangeError(`spikyGradientMagnitude: r 须为 ≥ 0 的有限数，收到 ${r}`);
  if (!Number.isFinite(h) || h <= 0) throw new RangeError(`spikyGradientMagnitude: h 须为正有限数，收到 ${h}`);
  if (r >= h) return 0;
  const s = h - r;
  return (SPIKY_GRAD_K / h ** 6) * s * s;
}

/**
 * 理想立方格子（间距 `spacing`，含自身 (0,0,0)）在半径 h 内的 poly6 之和 S —— 求解器用它把核函数
 * 归一化到「理想格子 Σ w̃ = 1」，即 `w̃ = W / S`、粒子质量 `m = ρ0 / S`。
 * 对 `spacing = 0.55 h`：h 内恰有 1 + 6 + 12 + 8 = 27 个格点，S ≈ 0.986（连续极限 1/Δ³ ≈ 1）。
 */
export function poly6LatticeSum(h: number, spacing: number): number {
  if (!Number.isFinite(h) || h <= 0) throw new RangeError(`poly6LatticeSum: h 须为正有限数，收到 ${h}`);
  if (!Number.isFinite(spacing) || spacing <= 0) {
    throw new RangeError(`poly6LatticeSum: spacing 须为正有限数，收到 ${spacing}`);
  }
  const L = Math.floor(h / spacing + 1e-9);
  const h2 = h * h;
  const s2 = spacing * spacing;
  let sum = 0;
  for (let a = -L; a <= L; a++) {
    for (let b = -L; b <= L; b++) {
      for (let c = -L; c <= L; c++) {
        const r2 = (a * a + b * b + c * c) * s2;
        if (r2 > h2) continue;
        sum += poly6Kernel(Math.sqrt(r2), h);
      }
    }
  }
  return sum;
}

// ── 格子填充（恰好 count 个粒子） ────────────────────────────────────────────

/** {@link latticeFill} 的结果。 */
export interface LatticeFill {
  /** 恰好 `count` 个粒子的位置（xyz 交错，米）。 */
  positions: Float64Array<ArrayBuffer>;
  /** 实际立方格子间距 Δ（米）。 */
  spacing: number;
  /** 三个方向的格数 [nx, ny, nz]（nx·ny·nz ≥ count，顶层按填充顺序截断）。 */
  dims: readonly [number, number, number];
}

/**
 * 在轴对齐盒 [min, max] 内以**各向同性**立方格子填入恰好 `count` 个粒子（粒子居中于格子：
 * x = min + (i + ½)Δ）。间距从等体积间距 `Δ0 = (V/count)^(1/3)` 起每 0.25% 收缩一档扫描到 0.8 Δ0，
 * 取「格点总数 ≥ count 且超出最少」的那一档（超出最少 → 顶层最满）；填充顺序 x 最快、然后 y、最后 z，
 * 所以截断只发生在最顶层。确定性（纯算术）。
 */
export function latticeFill(min: ArrayLike<number>, max: ArrayLike<number>, count: number): LatticeFill {
  if (!min || !max || min.length < 3 || max.length < 3) throw new TypeError('latticeFill: min / max 须各含 3 个分量');
  const w0 = max[0] - min[0];
  const w1 = max[1] - min[1];
  const w2 = max[2] - min[2];
  if (![w0, w1, w2].every((v) => Number.isFinite(v) && v > 0)) {
    throw new RangeError(`latticeFill: 须 min < max 且为有限数，收到 min=(${min[0]}, ${min[1]}, ${min[2]}) max=(${max[0]}, ${max[1]}, ${max[2]})`);
  }
  if (!Number.isInteger(count) || count < 1) {
    throw new RangeError(`latticeFill: count 须为 ≥ 1 的整数，收到 ${count}`);
  }
  const counts = (s: number): [number, number, number] => [
    Math.max(1, Math.floor(w0 / s + 1e-9)),
    Math.max(1, Math.floor(w1 / s + 1e-9)),
    Math.max(1, Math.floor(w2 / s + 1e-9)),
  ];
  const spacing0 = Math.cbrt((w0 * w1 * w2) / count);
  let bestS = 0;
  let bestDims: [number, number, number] | null = null;
  let bestExcess = Infinity;
  for (let k = 0; k <= 80; k++) {
    const s = spacing0 * (1 - 0.0025 * k);
    const d = counts(s);
    const n = d[0] * d[1] * d[2];
    if (n >= count && n - count < bestExcess) {
      bestS = s;
      bestDims = d;
      bestExcess = n - count;
    }
  }
  // 兜底（理论上到不了：0.8³ = 0.512 → 容量 ≥ 1.95 × count）：继续按 0.8 倍收缩直到装得下
  let spacing = bestS;
  let dims = bestDims;
  while (!dims) {
    spacing = spacing === 0 ? spacing0 * 0.8 : spacing * 0.8;
    const d = counts(spacing);
    if (d[0] * d[1] * d[2] >= count) dims = d;
  }
  const [nx, ny] = dims;
  const positions = new Float64Array(new ArrayBuffer(count * 3 * 8));
  let idx = 0;
  for (let iz = 0; iz < dims[2] && idx < count; iz++) {
    for (let iy = 0; iy < ny && idx < count; iy++) {
      for (let ix = 0; ix < nx && idx < count; ix++) {
        const o = idx * 3;
        positions[o] = min[0] + (ix + 0.5) * spacing;
        positions[o + 1] = min[1] + (iy + 0.5) * spacing;
        positions[o + 2] = min[2] + (iz + 0.5) * spacing;
        idx++;
      }
    }
  }
  return { positions, spacing, dims };
}

// ── 均匀网格（格长 = h，外圈 1 格晕圈） ───────────────────────────────────────

/** 网格尺寸：内部 g×g×g 格（覆盖 [0, size]），含 1 格晕圈的线性尺寸 s 与总格数 cells。 */
export interface GridDims {
  readonly gx: number;
  readonly gy: number;
  readonly gz: number;
  /** 含晕圈的 x / y / z 方向格数（= g + 2）。 */
  readonly sx: number;
  readonly sy: number;
  readonly sz: number;
  /** 含晕圈的总格数 sx·sy·sz。 */
  readonly cells: number;
}

/** 水箱 + 核半径 → 网格尺寸（每格边长 = h；箱外一圈晕圈让 27 邻域访问免边界判断）。 */
export function gridDims(box: ArrayLike<number>, h: number): GridDims {
  if (!box || box.length < 3) throw new TypeError('gridDims: box 须含 3 个分量');
  if (!Number.isFinite(h) || h <= 0) throw new RangeError(`gridDims: h 须为正有限数，收到 ${h}`);
  if (![box[0], box[1], box[2]].every((v) => Number.isFinite(v) && v > 0)) {
    throw new RangeError(`gridDims: box 须为正有限数，收到 (${box[0]}, ${box[1]}, ${box[2]})`);
  }
  const gx = Math.max(1, Math.ceil(box[0] / h - 1e-9));
  const gy = Math.max(1, Math.ceil(box[1] / h - 1e-9));
  const gz = Math.max(1, Math.ceil(box[2] / h - 1e-9));
  return { gx, gy, gz, sx: gx + 2, sy: gy + 2, sz: gz + 2, cells: (gx + 2) * (gy + 2) * (gz + 2) };
}

/**
 * 位置 → 含晕圈的线性格号（越界钳到边缘格；格长 h）。
 * 与 {@link decodeCellIndex} 互逆。
 */
export function cellIndexOf(x: number, y: number, z: number, h: number, dims: GridDims): number {
  const inv = 1 / h;
  const cx = Math.min(dims.gx - 1, Math.max(0, Math.floor(x * inv)));
  const cy = Math.min(dims.gy - 1, Math.max(0, Math.floor(y * inv)));
  const cz = Math.min(dims.gz - 1, Math.max(0, Math.floor(z * inv)));
  return ((cz + 1) * dims.sy + (cy + 1)) * dims.sx + (cx + 1);
}

/** 含晕圈的线性格号 → 内部格坐标 [cx, cy, cz]。 */
export function decodeCellIndex(index: number, dims: GridDims): [number, number, number] {
  if (!Number.isInteger(index) || index < 0 || index >= dims.cells) {
    throw new RangeError(`decodeCellIndex: index 须为 [0, ${dims.cells}) 内的整数，收到 ${index}`);
  }
  const cx = index % dims.sx - 1;
  const rest = (index - cx - 1) / dims.sx;
  const cy = rest % dims.sy - 1;
  const cz = (rest - cy - 1) / dims.sy - 1;
  return [cx, cy, cz];
}

/**
 * 半邻域格偏移 (dx, dy, dz) × 14：首项为自格 (0,0,0)（格内按槽位去重），其余为 14 个「前向」格
 * （dz = 0 的 4 个 + dz = 1 的 9 个）——任意两个相邻格对 (c, c') 只会从其中一个方向被扫到，
 * 邻居对恰好找到一次。
 */
export const HALF_NEIGHBOR_OFFSETS: ReadonlyArray<number> = [
  0, 0, 0,
  1, 0, 0, -1, 1, 0, 0, 1, 0, 1, 1, 0,
  -1, -1, 1, 0, -1, 1, 1, -1, 1, -1, 0, 1, 0, 0, 1, 1, 0, 1, -1, 1, 1, 0, 1, 1, 1, 1, 1,
];

/**
 * 均匀网格邻居搜索（计数排序）：每步 {@link build} 把粒子按格号排序，再对每个粒子扫半邻域，
 * 生成 r² < h² 的**邻居对表**（每对只存一次，存的是**格序槽位** 0..count-1，槽位 → 粒子号见
 * {@link sorted}）。对表容量 = maxParticles × pairsPerParticle，溢出时翻倍重建。
 *
 * 内层候选判定**无分支**：命中位 `r² < h²` 编译成条件传送，对表槽无条件写入、只按命中位推进游标
 * （未命中的写入会被下一个候选覆盖）；邻居数在对表建好后按**对**累计（每对 2 次而非每候选 2 次）。
 * 遍历顺序（槽位升序 → 自格 → 13 个前向格 → 格内槽位升序）固定，对表逐位确定。
 */
export class UniformNeighborGrid {
  readonly dims: GridDims;
  readonly h: number;
  /** 最近一次 {@link build} 的邻居对数。 */
  pairCount = 0;
  /** 邻居对的两个格序槽位（有效范围 [0, pairCount)；粒子号 = sorted[槽位]）。 */
  pairI: Uint32Array;
  pairJ: Uint32Array;
  /** 每个格序槽位的邻居数（最近一次 build）。 */
  readonly neighborCount: Uint16Array;
  /** 最近一次 build 的排序：槽位 → 粒子号（有效范围 [0, count)）。 */
  readonly sorted: Int32Array;
  /** 最近一次 build 的格序位置副本（xyz 交错，槽位序；有效范围 [0, 3·count)）。 */
  readonly sortedPos: Float64Array;
  /** 每个格序槽位是否为真实粒子（1）或幽灵粒子（0）（最近一次 build；有效范围 [0, count)）。 */
  readonly slotReal: Uint8Array;

  private _capacity: number;
  private readonly _maxParticles: number;
  private readonly _h2: number;
  private readonly _cellStart: Int32Array;
  private readonly _cursor: Int32Array;
  private readonly _cellOf: Int32Array;
  /** 14 个半邻域格的线性偏移（下标 0 = 自格，1..13 = 前向格），只依赖 dims。 */
  private readonly _cellOff: Int32Array;

  constructor(dims: GridDims, h: number, maxParticles: number, pairsPerParticle = 32) {
    if (!Number.isFinite(h) || h <= 0) throw new RangeError(`UniformNeighborGrid: h 须为正有限数，收到 ${h}`);
    if (!Number.isInteger(maxParticles) || maxParticles < 1) {
      throw new RangeError(`UniformNeighborGrid: maxParticles 须为 ≥ 1 的整数，收到 ${maxParticles}`);
    }
    if (!Number.isInteger(pairsPerParticle) || pairsPerParticle < 1) {
      throw new RangeError(`UniformNeighborGrid: pairsPerParticle 须为 ≥ 1 的整数，收到 ${pairsPerParticle}`);
    }
    this.dims = dims;
    this.h = h;
    this._h2 = h * h;
    this._maxParticles = maxParticles;
    this._capacity = maxParticles * pairsPerParticle;
    this.pairI = new Uint32Array(new ArrayBuffer(this._capacity * 4));
    this.pairJ = new Uint32Array(new ArrayBuffer(this._capacity * 4));
    this.neighborCount = new Uint16Array(new ArrayBuffer(maxParticles * 2));
    this.sorted = new Int32Array(new ArrayBuffer(maxParticles * 4));
    this.sortedPos = new Float64Array(new ArrayBuffer(maxParticles * 3 * 8));
    this.slotReal = new Uint8Array(new ArrayBuffer(maxParticles));
    this._cellStart = new Int32Array(new ArrayBuffer((dims.cells + 1) * 4));
    this._cursor = new Int32Array(new ArrayBuffer(dims.cells * 4));
    this._cellOf = new Int32Array(new ArrayBuffer(maxParticles * 4));
    this._cellOff = new Int32Array(new ArrayBuffer(14 * 4));
    const offs = HALF_NEIGHBOR_OFFSETS;
    for (let q = 0; q < 14; q++) {
      this._cellOff[q] = (offs[q * 3 + 2] * dims.sy + offs[q * 3 + 1]) * dims.sx + offs[q * 3];
    }
  }

  /** 当前对表容量（可容纳的邻居对数）。 */
  get capacity(): number {
    return this._capacity;
  }

  /**
   * 按位置重建排序与对表；返回邻居对数。
   * 序号 < `clampUntil` 的条目（真实粒子）越界时钳到箱内边缘格 [0, g−1]；序号 ≥ `clampUntil` 的条目
   * （幽灵 / 镜像粒子，位于箱外晕圈格）越界时钳到含晕圈的范围 [−1, g]，这样箱外 h 以内的幽灵粒子
   * 落在晕圈格里、能被箱内粒子扫到，而晕圈之外的坐标不会越出数组。
   * **两个端点都是幽灵的对不进对表**（它们只影响幽灵自身的统计，而幽灵的统计按对称性取自其源粒子）；
   * 没有幽灵时对表与不带 `clampUntil` 的调用逐位相同。对表溢出时容量翻倍后**整体重建**（不静默截断）。
   */
  build(positions: ArrayLike<number>, count: number, clampUntil = count): number {
    if (!Number.isInteger(count) || count < 0 || count > this._maxParticles) {
      throw new RangeError(`UniformNeighborGrid.build: count 须为 [0, ${this._maxParticles}] 内的整数，收到 ${count}`);
    }
    if (!Number.isInteger(clampUntil) || clampUntil < 0 || clampUntil > count) {
      throw new RangeError(`UniformNeighborGrid.build: clampUntil 须为 [0, count] 内的整数，收到 ${clampUntil}`);
    }
    if (positions.length < count * 3) {
      throw new RangeError(`UniformNeighborGrid.build: positions 至少 ${count * 3} 个分量，收到 ${positions.length}`);
    }
    const dims = this.dims;
    const inv = 1 / this.h;
    const cellStart = this._cellStart;
    const sorted = this.sorted;
    const sortedPos = this.sortedPos;
    const cellOf = this._cellOf;
    const slotReal = this.slotReal;
    cellStart.fill(0);
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      const fx = Math.floor(positions[o] * inv);
      const fy = Math.floor(positions[o + 1] * inv);
      const fz = Math.floor(positions[o + 2] * inv);
      const ghost = i >= clampUntil;
      const lo = ghost ? -1 : 0;
      const cx = Math.min(ghost ? dims.gx : dims.gx - 1, Math.max(lo, fx));
      const cy = Math.min(ghost ? dims.gy : dims.gy - 1, Math.max(lo, fy));
      const cz = Math.min(ghost ? dims.gz : dims.gz - 1, Math.max(lo, fz));
      cellOf[i] = ((cz + 1) * dims.sy + (cy + 1)) * dims.sx + (cx + 1);
      cellStart[cellOf[i] + 1] += 1;
    }
    for (let k = 1; k <= dims.cells; k++) cellStart[k] += cellStart[k - 1];
    this._cursor.set(cellStart.subarray(0, dims.cells));
    const cursor = this._cursor;
    // 按格序排好的位置副本：邻居搜索时顺序读（原数组按粒子号，运动后索引与空间不再对应 → 缓存失效）
    for (let i = 0; i < count; i++) {
      const dst = cursor[cellOf[i]]++;
      sorted[dst] = i;
      slotReal[dst] = i < clampUntil ? 1 : 0;
      const o = i * 3;
      const d = dst * 3;
      sortedPos[d] = positions[o];
      sortedPos[d + 1] = positions[o + 1];
      sortedPos[d + 2] = positions[o + 2];
    }

    const pairI = this.pairI;
    const pairJ = this.pairJ;
    const cap = this._capacity;
    const h2 = this._h2;
    const cellOff = this._cellOff;
    let np = 0;
    let overflow = false;
    // 半邻域：只扫自格（槽位更大的那一半）+ 13 个「前向格」（对称邻居对只从一个方向找到），候选数减半；
    // 晕圈保证 ±1 偏移的线性索引恒在 [0, cells) 内（幽灵粒子在晕圈格时越出数组的偏移读出 undefined → 跳过）。
    // 内层无分支：命中位 = 距离命中 且（本槽位是真实粒子 或 候选是真实粒子）——两个幽灵的对被丢弃。
    search: for (let s = 0; s < count; s++) {
      if (np >= cap) { overflow = true; break search; }
      const so = s * 3;
      const xi = sortedPos[so];
      const yi = sortedPos[so + 1];
      const zi = sortedPos[so + 2];
      const base = cellOf[sorted[s]];
      const realS = slotReal[s];
      const selfEnd = cellStart[base + 1];
      for (let k = s + 1; k < selfEnd; k++) {
        const kj = k * 3;
        const ddx = xi - sortedPos[kj];
        const ddy = yi - sortedPos[kj + 1];
        const ddz = zi - sortedPos[kj + 2];
        const hit = (ddx * ddx + ddy * ddy + ddz * ddz < h2 ? 1 : 0) & (realS | slotReal[k]);
        pairI[np] = s;
        pairJ[np] = k;
        np += hit;
      }
      for (let q = 1; q < 14; q++) {
        const c2 = base + cellOff[q];
        const start = cellStart[c2];
        const end = cellStart[c2 + 1];
        if (start === undefined || end === undefined) continue;
        for (let k = start; k < end; k++) {
          const kj = k * 3;
          const ddx = xi - sortedPos[kj];
          const ddy = yi - sortedPos[kj + 1];
          const ddz = zi - sortedPos[kj + 2];
          const hit = (ddx * ddx + ddy * ddy + ddz * ddz < h2 ? 1 : 0) & (realS | slotReal[k]);
          pairI[np] = s;
          pairJ[np] = k;
          np += hit;
        }
      }
    }
    if (overflow) {
      this._capacity *= 2;
      this.pairI = new Uint32Array(new ArrayBuffer(this._capacity * 4));
      this.pairJ = new Uint32Array(new ArrayBuffer(this._capacity * 4));
      return this.build(positions, count, clampUntil);
    }
    // 邻居数：按对累计（每对两次，而非每候选两次）
    const neighborCount = this.neighborCount;
    neighborCount.fill(0, 0, count);
    for (let k = 0; k < np; k++) {
      neighborCount[pairI[k]] += 1;
      neighborCount[pairJ[k]] += 1;
    }
    this.pairCount = np;
    return np;
  }
}

// ── 求解器 ───────────────────────────────────────────────────────────────────

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
}

function isVec3(v: unknown): v is Vec3 {
  return Array.isArray(v) && v.length === 3 && v.every((c) => typeof c === 'number' && Number.isFinite(c));
}

function f64(n: number): Float64Array {
  return new Float64Array(new ArrayBuffer(n * 8));
}

/**
 * 位置基流体（PBF）确定性 CPU 求解器。全部状态为 typed array（Float64 内部、Float32 镜像对外）。
 *
 * **条目（entry）** = 真实粒子 + 镜像边界粒子：真实粒子序号 0..count−1（对外视图只用这一段），
 * 镜像粒子序号 count..entryCount−1（见 {@link SphFluidOptions.boundaryMirrors}）。每步把全部条目按格号
 * 排序成槽位（slot），密度 / 梯度 / λ / Δp / XSPH 全部在槽位序上做；镜像粒子参与这些计算但不被修正、
 * 不积分、不渲染。两个镜像之间的邻居对不进对表；镜像的 λ 直接取其源粒子的 λ（反射对称性：
 * ρ(镜像) ≡ ρ(源)、梯度统计相同，格点上严格成立，一般位形只差核半径边缘的微小项）。
 */
export class SphFluid {
  /** 粒子数（构造后不变）。 */
  readonly count: number;

  private readonly _box: Vec3;
  private readonly _hOption: number | undefined;
  private readonly _restRatio: number;
  private readonly _rho0: number;
  private readonly _dt: number;
  private _iterations: number;
  private _viscosity: number;
  private readonly _gravity: Vec3;
  private readonly _obstacles: SphObstacle[];
  private readonly _vclampOption: number | undefined;
  private readonly _epsilon: number;
  private readonly _sc: number;
  private readonly _maxCorrectionH: number;
  private readonly _attract: boolean;
  private readonly _mirrorsOn: boolean;

  private _h = 1;
  private _restSpacing = 1;
  private _margin = 0.5;
  private _vclamp = Infinity;
  private _eps = 0;
  private _kPoly = 0;
  private _kSpiky = 0;
  private _selfW = 0;
  private _mass = 0;
  /** 人工压力系数 k·h²（乘 max(0, 1 − r/Δ)² 即 s_corr）。 */
  private _scK = 0;
  private _invRestSpacing = 1;
  private _maxDp = Infinity;
  private _scenario: SphScenario = 'damBreak';

  /** 条目上限：每个真实粒子最多 7 个镜像（三条轴同时近壁），条目 = 真实 + 镜像。 */
  private readonly _maxEntries: number;
  /** 最近一步（或 reset 时）的条目总数 = count + 镜像数。 */
  private _nTot: number;
  /** 最近一步（或 reset 时）的镜像粒子数。 */
  private _mirrorCount = 0;

  // 粒子序数组（真实粒子）
  private readonly _pos: Float64Array;
  private readonly _vel: Float64Array;
  private readonly _rho: Float64Array;
  private readonly _pos32: Float32Array;
  private readonly _vel32: Float32Array;
  // 条目序数组（真实在前 [0, count)，镜像在后 [count, entryCount)）；`_mirrorVel` 只用 [count, entryCount) 段
  private readonly _pred: Float64Array;
  private readonly _mirrorVel: Float64Array;

  // 格序工作数组（下标 = UniformNeighborGrid 的槽位）：邻居在槽位上相邻，对表遍历的读写局部性好
  private readonly _sPred: Float64Array;
  private readonly _sVel: Float64Array;
  // 累加器（每槽位一个 double，各自独立数组——交错进一条缓存行的布局实测在只读写其中一两个的 pass 里更慢）
  private readonly _sRho: Float64Array;
  private readonly _sGX: Float64Array;
  private readonly _sGY: Float64Array;
  private readonly _sGZ: Float64Array;
  private readonly _sG2: Float64Array;
  private readonly _sLambda: Float64Array;
  /** Δp（xyz 交错，槽位序）。 */
  private readonly _sDp: Float64Array;
  /** 条目 → 槽位（真实与镜像都有；每步 gather 时刷新）。 */
  private readonly _slotOf: Int32Array;
  /** 槽位累加乘子：真实 1 / 镜像 0（镜像槽位的累加无分支地乘 0；乘 1.0 精确）。 */
  private readonly _slotMul: Float64Array;
  /**
   * 镜像条目 → 源真实条目。镜像坐标 = `_mirrorOff + _mirrorSign · 源坐标`（逐轴）：未反射的轴
   * off = 0、sign = +1；关于低侧墙反射 off = 0、sign = −1；关于高侧墙反射 off = 2·S、sign = −1。
   * 速度只乘 sign。
   */
  private readonly _mirrorSrc: Int32Array;
  private readonly _mirrorSign: Int8Array;
  private readonly _mirrorOff: Float64Array;

  private _grid: UniformNeighborGrid | null = null;
  /** 对表：每对的 ∇_i w̃_ij 分量与 r_ij（各自独立数组；r = −1 表示迭代中已超出核半径）。 */
  private _pairGX: Float64Array = new Float64Array(0);
  private _pairGY: Float64Array = new Float64Array(0);
  private _pairGZ: Float64Array = new Float64Array(0);
  private _pairR: Float64Array = new Float64Array(0);

  private _time = 0;
  private _steps = 0;
  private _stepMs = 0;
  private _pairs = 0;

  constructor(options?: SphFluidOptions) {
    const o = options ?? {};
    const count = o.count ?? 4000;
    if (!Number.isInteger(count) || count < 1) {
      throw new RangeError(`SphFluid: count 须为 ≥ 1 的整数，收到 ${count}`);
    }
    const box = o.boxSize ?? [24, 12, 10];
    if (!isVec3(box) || !box.every((c) => c > 0)) {
      throw new RangeError(`SphFluid: boxSize 须为三个正有限数，收到 ${JSON.stringify(o.boxSize)}`);
    }
    if (o.h !== undefined && (!Number.isFinite(o.h) || o.h <= 0)) {
      throw new RangeError(`SphFluid: h 须为正有限数，收到 ${o.h}`);
    }
    const restRatio = o.restRatio ?? 0.55;
    if (!(restRatio > 0 && restRatio < 1)) {
      throw new RangeError(`SphFluid: restRatio 须在 (0, 1)，收到 ${restRatio}`);
    }
    const rho0 = o.rho0 ?? 1000;
    if (!Number.isFinite(rho0) || rho0 <= 0) throw new RangeError(`SphFluid: rho0 须为正有限数，收到 ${rho0}`);
    const dt = o.dt ?? 1 / 60;
    if (!Number.isFinite(dt) || dt <= 0) throw new RangeError(`SphFluid: dt 须为正有限数，收到 ${dt}`);
    const iterations = o.iterations ?? 3;
    if (!Number.isInteger(iterations) || iterations < 1 || iterations > 16) {
      throw new RangeError(`SphFluid: iterations 须为 1–16 的整数，收到 ${iterations}`);
    }
    const viscosity = o.viscosity ?? 0.1;
    if (!(viscosity >= 0 && viscosity <= 1)) {
      throw new RangeError(`SphFluid: viscosity 须在 [0, 1]，收到 ${viscosity}`);
    }
    const gravity = o.gravity ?? [0, 0, -9.81];
    if (!isVec3(gravity)) throw new RangeError(`SphFluid: gravity 须为三个有限数，收到 ${JSON.stringify(o.gravity)}`);
    const obstacles: SphObstacle[] = [];
    for (const ob of o.obstacles ?? []) {
      if (!ob || !isVec3(ob.min) || !isVec3(ob.max)) {
        throw new RangeError(`SphFluid: obstacles 每项须含 min / max 三个有限数，收到 ${JSON.stringify(ob)}`);
      }
      for (let a = 0; a < 3; a++) {
        if (!(ob.max[a] > ob.min[a])) {
          throw new RangeError(`SphFluid: obstacles 须 min < max，收到 ${JSON.stringify(ob)}`);
        }
      }
      obstacles.push({ min: [ob.min[0], ob.min[1], ob.min[2]], max: [ob.max[0], ob.max[1], ob.max[2]] });
    }
    if (o.velocityClamp !== undefined && (!Number.isFinite(o.velocityClamp) || o.velocityClamp <= 0)) {
      throw new RangeError(`SphFluid: velocityClamp 须为正有限数，收到 ${o.velocityClamp}`);
    }
    const epsilon = o.epsilon ?? 1e-4;
    if (!Number.isFinite(epsilon) || epsilon <= 0) {
      throw new RangeError(`SphFluid: epsilon 须为正有限数，收到 ${epsilon}`);
    }
    const artificialPressure = o.artificialPressure ?? 0.5;
    if (!Number.isFinite(artificialPressure) || artificialPressure < 0) {
      throw new RangeError(`SphFluid: artificialPressure 须为 ≥ 0 的有限数，收到 ${artificialPressure}`);
    }
    const maxCorrectionH = o.maxCorrectionH ?? 0.1;
    if (!Number.isFinite(maxCorrectionH) || maxCorrectionH <= 0) {
      throw new RangeError(`SphFluid: maxCorrectionH 须为正有限数，收到 ${maxCorrectionH}`);
    }
    const allowAttraction = o.allowAttraction ?? false;
    if (typeof allowAttraction !== 'boolean') throw new TypeError('SphFluid: allowAttraction 须为布尔值');
    const boundaryMirrors = o.boundaryMirrors ?? true;
    if (typeof boundaryMirrors !== 'boolean') throw new TypeError('SphFluid: boundaryMirrors 须为布尔值');
    // 校验全部通过后才写状态
    this.count = count;
    this._box = [box[0], box[1], box[2]];
    this._hOption = o.h;
    this._restRatio = restRatio;
    this._rho0 = rho0;
    this._dt = dt;
    this._iterations = iterations;
    this._viscosity = viscosity;
    this._gravity = [gravity[0], gravity[1], gravity[2]];
    this._obstacles = obstacles;
    this._vclampOption = o.velocityClamp;
    this._epsilon = epsilon;
    this._sc = artificialPressure;
    this._maxCorrectionH = maxCorrectionH;
    this._attract = allowAttraction;
    this._mirrorsOn = boundaryMirrors;
    const maxEntries = 8 * count;
    this._maxEntries = maxEntries;
    this._nTot = count;
    const n3 = count * 3;
    const m3 = maxEntries * 3;
    const n1 = (): Float64Array => f64(maxEntries);
    this._pos = f64(n3);
    this._vel = f64(n3);
    this._rho = f64(count);
    this._pred = f64(m3);
    this._mirrorVel = f64(m3);
    this._sPred = f64(m3);
    this._sVel = f64(m3);
    this._sRho = n1();
    this._sGX = n1();
    this._sGY = n1();
    this._sGZ = n1();
    this._sG2 = n1();
    this._sLambda = n1();
    this._sDp = f64(m3);
    this._slotOf = new Int32Array(new ArrayBuffer(maxEntries * 4));
    this._slotMul = f64(maxEntries);
    this._mirrorSrc = new Int32Array(new ArrayBuffer(maxEntries * 4));
    this._mirrorSign = new Int8Array(new ArrayBuffer(m3));
    this._mirrorOff = f64(m3);
    this._pos32 = new Float32Array(new ArrayBuffer(n3 * 4));
    this._vel32 = new Float32Array(new ArrayBuffer(n3 * 4));
    this.reset('damBreak');
  }

  // ── 参数（只读视图） ───────────────────────────────────────────────────────

  /** 水箱尺寸 [x, y, z]（米）。 */
  get boxSize(): Readonly<Vec3> {
    return this._box;
  }

  /** 核半径 h（米；reset 时按静止间距推导，除非构造时显式给了 h）。 */
  get h(): number {
    return this._h;
  }

  /** 静止格子间距 Δ（米）。 */
  get restSpacing(): number {
    return this._restSpacing;
  }

  /** 静止密度 ρ0（kg/m³）。 */
  get rho0(): number {
    return this._rho0;
  }

  /** 单粒子质量 m = ρ0 / S（kg）。 */
  get particleMass(): number {
    return this._mass;
  }

  /** 固定步长（秒）。 */
  get dt(): number {
    return this._dt;
  }

  /** 约束求解迭代次数。 */
  get iterations(): number {
    return this._iterations;
  }

  set iterations(n: number) {
    if (!Number.isInteger(n) || n < 1 || n > 16) throw new RangeError(`SphFluid.iterations 须为 1–16 的整数，收到 ${n}`);
    this._iterations = n;
  }

  /** XSPH 粘度系数 c。 */
  get viscosity(): number {
    return this._viscosity;
  }

  set viscosity(c: number) {
    if (!(c >= 0 && c <= 1)) throw new RangeError(`SphFluid.viscosity 须在 [0, 1]，收到 ${c}`);
    this._viscosity = c;
  }

  /** 重力加速度（m/s²，局部 ENU）。 */
  get gravity(): Readonly<Vec3> {
    return this._gravity;
  }

  /** 设置重力（m/s²，局部 ENU；非法值抛错不改状态）。 */
  setGravity(g: Vec3): void {
    if (!isVec3(g)) throw new RangeError(`SphFluid.setGravity: 须为三个有限数，收到 ${JSON.stringify(g)}`);
    this._gravity[0] = g[0];
    this._gravity[1] = g[1];
    this._gravity[2] = g[2];
  }

  /** 速率限幅（m/s）。 */
  get velocityClamp(): number {
    return this._vclamp;
  }

  /** 当前场景。 */
  get scenario(): SphScenario {
    return this._scenario;
  }

  /** 是否启用镜像边界粒子（构造选项 `boundaryMirrors`）。 */
  get boundaryMirrors(): boolean {
    return this._mirrorsOn;
  }

  /** 最近一步（或 reset 时）的镜像边界粒子数（不含真实粒子）。 */
  get boundaryMirrorCount(): number {
    return this._mirrorCount;
  }

  /** 最近一步（或 reset 时）参与密度 / 梯度计算的条目总数 = count + 镜像数。 */
  get entryCount(): number {
    return this._nTot;
  }

  /** 模拟时间（秒）。 */
  get time(): number {
    return this._time;
  }

  /** 已推进步数。 */
  get steps(): number {
    return this._steps;
  }

  /** 上一步耗时（毫秒）。 */
  get stepMs(): number {
    return this._stepMs;
  }

  // ── 状态（只读视图，活引用） ───────────────────────────────────────────────

  /** 粒子位置（xyz 交错，米，局部 ENU）——Float32 镜像，每步末刷新；只读使用。 */
  get positions(): Float32Array {
    return this._pos32;
  }

  /** 粒子速度（m/s，xyz 交错）——Float32 镜像，每步末刷新；只读使用。 */
  get velocities(): Float32Array {
    return this._vel32;
  }

  /** 粒子位置（双精度内部数组，活引用；只读使用）。 */
  get positions64(): Float64Array {
    return this._pos;
  }

  /** 粒子速度（双精度内部数组，活引用；只读使用）。 */
  get velocities64(): Float64Array {
    return this._vel;
  }

  /** 上一步末态密度（kg/m³，每粒子一个；reset 后也有效）。 */
  get densities(): Float64Array {
    return this._rho;
  }

  /**
   * 上一步（或 reset 时）的邻居对表。排序含镜像条目：`sorted[槽位] ≥ count` 的槽位是镜像粒子
   * （`slotReal[槽位] = 0`；其位置在 `sortedPos` 里）。两个镜像之间的对不在对表里。
   */
  get grid(): UniformNeighborGrid | null {
    return this._grid;
  }

  /** 邻居对数量（最近一次 build；含真实粒子与镜像之间的对，不含镜像之间的对）。 */
  get neighborPairCount(): number {
    return this._pairs;
  }

  // ── 场景 ───────────────────────────────────────────────────────────────────

  /**
   * 重置为初始场景（零初速、时间归零）：
   * - `damBreak`：低 x 侧水柱 [0, sx/3] × [0, sy] × [0, 0.7 sz]（缺省箱 = 8 × 12 × 7 m）；
   * - `doubleDam`：两端各 [0, sx/6] 宽的水柱（前 ⌈n/2⌉ 个在低 x 侧）；
   * - `rest`：整个箱底均匀满格（[0, sx] × [0, sy] × [0, 0.7 sz]）。
   * 粒子数恒等于 `count`；静止间距 Δ 由 count 与水体体积自洽，h = Δ / restRatio（未显式给 h 时）。
   */
  reset(scenario: SphScenario = 'damBreak'): void {
    if (scenario !== 'damBreak' && scenario !== 'doubleDam' && scenario !== 'rest') {
      throw new RangeError(`SphFluid.reset: 未知场景 ${JSON.stringify(scenario)}（可选 damBreak / doubleDam / rest）`);
    }
    const n = this.count;
    const [sx, sy, sz] = this._box;
    const colH = 0.7 * sz;
    const pos = this._pos;
    let spacing: number;
    if (scenario === 'damBreak') {
      const fill = latticeFill([0, 0, 0], [sx / 3, sy, colH], n);
      pos.set(fill.positions);
      spacing = fill.spacing;
    } else if (scenario === 'doubleDam') {
      const nA = Math.ceil(n / 2);
      const nB = n - nA;
      const w = sx / 6;
      const fillA = latticeFill([0, 0, 0], [w, sy, colH], nA);
      pos.set(fillA.positions, 0);
      if (nB > 0) pos.set(latticeFill([sx - w, 0, 0], [sx, sy, colH], nB).positions, nA * 3);
      spacing = fillA.spacing;
    } else {
      const fill = latticeFill([0, 0, 0], [sx, sy, colH], n);
      pos.set(fill.positions);
      spacing = fill.spacing;
    }
    this._scenario = scenario;
    this._restSpacing = spacing;
    const h = this._hOption ?? spacing / this._restRatio;
    this._h = h;
    this._margin = 0.5 * spacing;
    this._vclamp = this._vclampOption ?? 0.5 * h / this._dt;
    this._eps = this._epsilon / (h * h);
    const lattice = poly6LatticeSum(h, spacing);
    const kPolyRaw = POLY6_K / h ** 9;
    const kSpikyRaw = SPIKY_GRAD_K / h ** 6;
    this._kPoly = kPolyRaw / lattice;
    this._kSpiky = kSpikyRaw / lattice;
    this._selfW = kPolyRaw * h ** 6 / lattice;
    this._mass = this._rho0 / lattice;
    // 人工压力 s_corr = −k·h²·max(0, 1 − r/Δ)²：只在 r < Δ（重叠）时生效
    this._scK = this._sc * h * h;
    this._invRestSpacing = 1 / spacing;
    this._maxDp = this._maxCorrectionH * h;

    // 对表初始容量 = 8·count × 4 = 32·count（与无镜像时相同），溢出翻倍
    const grid = new UniformNeighborGrid(gridDims(this._box, h), h, this._maxEntries, 4);
    this._grid = grid;
    this._pairGX = f64(grid.capacity);
    this._pairGY = f64(grid.capacity);
    this._pairGZ = f64(grid.capacity);
    this._pairR = f64(grid.capacity);

    this._vel.fill(0);
    this._pred.set(pos);
    this._time = 0;
    this._steps = 0;
    this._stepMs = 0;
    // t = 0 的密度快照（镜像 + 邻居 + 密度 pass，不动粒子；速度全零 → 粘度项为 0）
    this._buildMirrors();
    const pairs = grid.build(this._pred, this._nTot, n);
    this._pairs = pairs;
    this._gatherPred();
    this._gatherVel();
    this._measureAndViscosity(pairs);
    this._scatterRho();
    this._syncMirrors();
  }

  // ── 推进 ───────────────────────────────────────────────────────────────────

  /**
   * 推进一步（缺省用构造时的固定步长；显式 dt 须为正有限数）。返回推进后的 {@link stats}。
   */
  step(dt: number = this._dt): SphStats {
    if (!Number.isFinite(dt) || dt <= 0) throw new RangeError(`SphFluid.step: dt 须为正有限数，收到 ${dt}`);
    const t0 = nowMs();
    const n = this.count;
    const grid = this._grid;
    if (!grid) throw new Error('SphFluid.step: 状态未初始化（构造时已 reset，不应到达此处）');
    const pos = this._pos;
    const pred = this._pred;
    const vel = this._vel;
    const gx = this._gravity[0];
    const gy = this._gravity[1];
    const gz = this._gravity[2];
    const m = this._margin;
    const bx = this._box[0] - m;
    const by = this._box[1] - m;
    const bz = this._box[2] - m;
    const end = n * 3;
    // 1. 外力 + 预测 + 边界钳回（真实粒子，粒子序）
    for (let o = 0; o < end; o += 3) {
      const vx = vel[o] + gx * dt;
      const vy = vel[o + 1] + gy * dt;
      const vz = vel[o + 2] + gz * dt;
      vel[o] = vx;
      vel[o + 1] = vy;
      vel[o + 2] = vz;
      const px = pos[o] + vx * dt;
      const py = pos[o + 1] + vy * dt;
      const pz = pos[o + 2] + vz * dt;
      pred[o] = px < m ? m : px > bx ? bx : px;
      pred[o + 1] = py < m ? m : py > by ? by : py;
      pred[o + 2] = pz < m ? m : pz > bz ? bz : pz;
    }
    // 2. 镜像边界粒子（位置 = 预测位置关于近壁的反射、速度法向取反）→ 邻居（对表扩容时成对数组跟着扩）+ 转格序
    this._buildMirrors();
    const nTot = this._nTot;
    const pairs = grid.build(pred, nTot, n);
    this._syncPairArrays();
    this._gatherPred();
    // 3. 约束迭代（格序；镜像粒子参与密度 / 梯度 / λ，但不被修正，每次迭代后跟随源粒子重新反射）
    for (let it = 0; it < this._iterations; it++) {
      this._passGradient(pairs);
      this._solveLambda();
      this._applyDeltaP(pairs);
      this._syncMirrorPred();
    }
    // 4. 速度 = 位移 / dt（限幅，真实粒子，粒子序；直接读格序预测位置并就地提交为新位置）
    const invDt = 1 / dt;
    const vmax = this._vclamp;
    const vmax2 = vmax * vmax;
    const sPred = this._sPred;
    const slotOf = this._slotOf;
    for (let e = 0; e < n; e++) {
      const o = e * 3;
      const so = slotOf[e] * 3;
      const px = sPred[so];
      const py = sPred[so + 1];
      const pz = sPred[so + 2];
      let vx = (px - pos[o]) * invDt;
      let vy = (py - pos[o + 1]) * invDt;
      let vz = (pz - pos[o + 2]) * invDt;
      const s2 = vx * vx + vy * vy + vz * vz;
      if (s2 > vmax2) {
        const k = vmax / Math.sqrt(s2);
        vx *= k;
        vy *= k;
        vz *= k;
      }
      vel[o] = vx;
      vel[o + 1] = vy;
      vel[o + 2] = vz;
      pos[o] = px;
      pos[o + 1] = py;
      pos[o + 2] = pz;
    }
    // 5. 末态密度 + XSPH 粘度（同一遍对表，格序；镜像速度按新速度刷新后参与）
    this._refreshMirrorVelocities();
    this._gatherVel();
    this._measureAndViscosity(pairs);
    this._scatterVel();
    this._scatterRho();
    this._syncMirrors();
    this._time += dt;
    this._steps++;
    this._pairs = pairs;
    this._stepMs = nowMs() - t0;
    return this.stats();
  }

  /**
   * 以固定步长 `dt` 推进 `Math.round(seconds / dt)` 步（确定性；秒数须为 ≥ 0 的有限数）。
   * 返回最后的 {@link stats}。
   */
  stepSeconds(seconds: number): SphStats {
    if (!Number.isFinite(seconds) || seconds < 0) {
      throw new RangeError(`SphFluid.stepSeconds: seconds 须为 ≥ 0 的有限数，收到 ${seconds}`);
    }
    const nSteps = Math.round(seconds / this._dt);
    let s = this.stats();
    for (let k = 0; k < nSteps; k++) s = this.step();
    return s;
  }

  /** 当前统计（不推进）。 */
  stats(): SphStats {
    const n = this.count;
    const vel = this._vel;
    const pos = this._pos;
    let maxSpeed = 0;
    let sumSpeed = 0;
    let sumE = 0;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (let o = 0; o < n * 3; o += 3) {
      const v2 = vel[o] * vel[o] + vel[o + 1] * vel[o + 1] + vel[o + 2] * vel[o + 2];
      const v = Math.sqrt(v2);
      if (v > maxSpeed) maxSpeed = v;
      sumSpeed += v;
      sumE += v2;
      cx += pos[o];
      cy += pos[o + 1];
      cz += pos[o + 2];
    }
    const rho = this._rho;
    let rMin = Infinity;
    let rMax = -Infinity;
    let rSum = 0;
    for (let i = 0; i < n; i++) {
      const r = rho[i];
      if (r < rMin) rMin = r;
      if (r > rMax) rMax = r;
      rSum += r;
    }
    const inv = n > 0 ? 1 / n : 0;
    const com: Vec3 = [cx * inv, cy * inv, cz * inv];
    return {
      count: n,
      steps: this._steps,
      time: this._time,
      stepMs: this._stepMs,
      maxSpeed,
      meanSpeed: sumSpeed * inv,
      kineticE: 0.5 * this._mass * sumE,
      meanRho: rSum * inv,
      minRho: n > 0 ? rMin : 0,
      maxRho: n > 0 ? rMax : 0,
      com,
      neighborPairs: this._pairs,
      boundaryMirrors: this._mirrorCount,
    };
  }

  /**
   * 全部粒子离开箱壁 / 障碍面的最大穿透量（米，箱内为 0）——用于测试断言「粒子全在箱内」。
   */
  maxBoundaryViolation(): number {
    const n = this.count;
    const pos = this._pos;
    const [sx, sy, sz] = this._box;
    let worst = 0;
    for (let o = 0; o < n * 3; o += 3) {
      const x = pos[o];
      const y = pos[o + 1];
      const z = pos[o + 2];
      const v = Math.max(-x, -y, -z, x - sx, y - sy, z - sz);
      if (v > worst) worst = v;
      for (const ob of this._obstacles) {
        // 在障碍盒（未外扩）内部才算穿透
        if (x > ob.min[0] && x < ob.max[0] && y > ob.min[1] && y < ob.max[1] && z > ob.min[2] && z < ob.max[2]) {
          const p = Math.min(x - ob.min[0], ob.max[0] - x, y - ob.min[1], ob.max[1] - y, z - ob.min[2], ob.max[2] - z);
          if (p > worst) worst = p;
        }
      }
    }
    return worst;
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  private _syncMirrors(): void {
    this._pos32.set(this._pos);
    this._vel32.set(this._vel);
  }

  /** 对表容量变化（溢出翻倍）时按新容量重建成对数组。 */
  private _syncPairArrays(): void {
    const cap = this._grid!.capacity;
    if (this._pairR.length === cap) return;
    this._pairGX = f64(cap);
    this._pairGY = f64(cap);
    this._pairGZ = f64(cap);
    this._pairR = f64(cap);
  }

  // 粒子序 ↔ 格序（槽位 s 对应条目 sorted[s]；邻居在槽位上相邻，求解全程在格序上做）

  private _gatherPred(): void {
    const sorted = this._grid!.sorted;
    const src = this._pred;
    const dst = this._sPred;
    const slotOf = this._slotOf;
    const mul = this._slotMul;
    const n = this.count;
    const nTot = this._nTot;
    for (let s = 0; s < nTot; s++) {
      const e = sorted[s];
      const o = e * 3;
      const d = s * 3;
      dst[d] = src[o];
      dst[d + 1] = src[o + 1];
      dst[d + 2] = src[o + 2];
      slotOf[e] = s;
      mul[s] = e < n ? 1 : 0;
    }
  }

  private _gatherVel(): void {
    const sorted = this._grid!.sorted;
    const vel = this._vel;
    const mvel = this._mirrorVel;
    const dst = this._sVel;
    const n = this.count;
    const nTot = this._nTot;
    for (let s = 0; s < nTot; s++) {
      const e = sorted[s];
      const o = e * 3;
      const d = s * 3;
      const v = e < n ? vel : mvel;
      dst[d] = v[o];
      dst[d + 1] = v[o + 1];
      dst[d + 2] = v[o + 2];
    }
  }

  private _scatterVel(): void {
    const sorted = this._grid!.sorted;
    const src = this._sVel;
    const dst = this._vel;
    const n = this.count;
    const nTot = this._nTot;
    for (let s = 0; s < nTot; s++) {
      const e = sorted[s];
      if (e >= n) continue;
      const o = e * 3;
      const d = s * 3;
      dst[o] = src[d];
      dst[o + 1] = src[d + 1];
      dst[o + 2] = src[d + 2];
    }
  }

  /** 格序密度比 → 粒子序 kg/m³（对外 `densities` 视图，只写真实粒子）。 */
  private _scatterRho(): void {
    const sorted = this._grid!.sorted;
    const src = this._sRho;
    const dst = this._rho;
    const rho0 = this._rho0;
    const n = this.count;
    const nTot = this._nTot;
    for (let s = 0; s < nTot; s++) {
      const e = sorted[s];
      if (e < n) dst[e] = src[s] * rho0;
    }
  }

  /**
   * 镜像边界粒子：对距任一箱壁（x = 0 / sx、y = 0 / sy、z = 0；顶面开口不镜像）< h 的真实粒子，在墙的
   * 另一侧生成虚拟粒子——位置关于该墙面反射、速度法向分量取反（切向不变）；同时近多条墙的粒子按各轴
   * 反射选项的笛卡尔积生成 3 / 7 个镜像（棱 / 角）。镜像只参与密度 / 梯度 / λ / XSPH 计算，不被修正、
   * 不积分、不渲染。生成顺序：真实粒子序号升序 → x 轴反射选项 → y → z（确定）。
   * 某轴两侧墙面同时 < h（箱宽 < 2h）时只取较近的一面。障碍面不做镜像（障碍靠投影约束）。
   * 每个镜像记住「源条目 + 逐轴 (off, sign)」，约束迭代期间由 {@link _syncMirrorPred} 跟随源粒子重新反射。
   */
  private _buildMirrors(): void {
    const n = this.count;
    const pred = this._pred;
    const vel = this._vel;
    const mvel = this._mirrorVel;
    const src = this._mirrorSrc;
    const sign = this._mirrorSign;
    const off = this._mirrorOff;
    let m = n;
    if (this._mirrorsOn) {
      const [sx, sy] = this._box;
      const h = this._h;
      const maxEntries = this._maxEntries;
      for (let e = 0; e < n; e++) {
        const o = e * 3;
        const x = pred[o];
        const y = pred[o + 1];
        const z = pred[o + 2];
        // 每轴反射选项：0 不反射、−1 关于低侧墙、+1 关于高侧墙（z 只有底面）
        const rx = x < h && x + x <= sx ? -1 : x > sx - h ? 1 : 0;
        const ry = y < h && y + y <= sy ? -1 : y > sy - h ? 1 : 0;
        const rz = z < h ? -1 : 0;
        if (rx === 0 && ry === 0 && rz === 0) continue;
        const nx = rx === 0 ? 1 : 2;
        const ny = ry === 0 ? 1 : 2;
        const nz = rz === 0 ? 1 : 2;
        const vx = vel[o];
        const vy = vel[o + 1];
        const vz = vel[o + 2];
        for (let a = 0; a < nx; a++) {
          const mx = a === 1;
          const ox = mx ? (rx < 0 ? 0 : 2 * sx) : 0;
          const sX = mx ? -1 : 1;
          for (let b = 0; b < ny; b++) {
            const my = b === 1;
            const oy = my ? (ry < 0 ? 0 : 2 * sy) : 0;
            const sY = my ? -1 : 1;
            for (let c = 0; c < nz; c++) {
              const mz = c === 1;
              if (!mx && !my && !mz) continue;
              if (m >= maxEntries) {
                throw new Error('SphFluid: 镜像粒子超过条目上限（每个真实粒子最多 7 个镜像，不应到达此处）');
              }
              const om = m * 3;
              const sZ = mz ? -1 : 1;
              pred[om] = ox + sX * x;
              pred[om + 1] = oy + sY * y;
              pred[om + 2] = mz ? -z : z;
              mvel[om] = sX * vx;
              mvel[om + 1] = sY * vy;
              mvel[om + 2] = sZ * vz;
              sign[om] = sX;
              sign[om + 1] = sY;
              sign[om + 2] = sZ;
              off[om] = ox;
              off[om + 1] = oy;
              off[om + 2] = 0;
              src[m] = e;
              m++;
            }
          }
        }
      }
    }
    this._nTot = m;
    this._mirrorCount = m - n;
  }

  /**
   * 约束迭代期间让镜像跟随源粒子：格序预测位置 `_sPred[镜像槽位] = off + sign · _sPred[源槽位]`。
   * 镜像若在迭代中冻结，源粒子被推离墙面后镜像的 λ 仍是上一迭代的值（作用 ≠ 反作用），
   * 壁面粒子会逐步过冲、奇偶步交替振荡（实测 rest 场景 3 s 壁面平均速率 0.5–0.9 m/s）；
   * 跟随后 ρ(镜像) ≡ ρ(源)、λ 相等，镜像对源粒子的力严格对称。
   */
  private _syncMirrorPred(): void {
    const n = this.count;
    const nTot = this._nTot;
    if (nTot === n) return;
    const p = this._sPred;
    const slotOf = this._slotOf;
    const src = this._mirrorSrc;
    const sign = this._mirrorSign;
    const off = this._mirrorOff;
    for (let e = n; e < nTot; e++) {
      const o = e * 3;
      const s = slotOf[e] * 3;
      const t = slotOf[src[e]] * 3;
      p[s] = off[o] + sign[o] * p[t];
      p[s + 1] = off[o + 1] + sign[o + 1] * p[t + 1];
      p[s + 2] = sign[o + 2] * p[t + 2];
    }
  }

  /** 速度更新后按源粒子的新速度刷新镜像速度（法向仍取反）。 */
  private _refreshMirrorVelocities(): void {
    const n = this.count;
    const nTot = this._nTot;
    if (nTot === n) return;
    const vel = this._vel;
    const mvel = this._mirrorVel;
    const src = this._mirrorSrc;
    const sign = this._mirrorSign;
    for (let e = n; e < nTot; e++) {
      const o = e * 3;
      const s = src[e] * 3;
      mvel[o] = sign[o] * vel[s];
      mvel[o + 1] = sign[o + 1] * vel[s + 1];
      mvel[o + 2] = sign[o + 2] * vel[s + 2];
    }
  }

  /**
   * 每个邻居对一次求值：密度 + spiky 梯度统计（成对对称累加）；把 ∇_i w̃_ij 与 r_ij 存进对表
   * （r_ij = −1 表示已超出核半径）。镜像槽位的累加乘 0（`_slotMul`，无分支；乘 1.0 精确，关镜像时逐位同原路径）：
   * 镜像的 λ 取源粒子的，自己的累加值不被使用。
   */
  private _passGradient(pairs: number): void {
    const rho = this._sRho;
    const gX = this._sGX;
    const gY = this._sGY;
    const gZ = this._sGZ;
    const g2 = this._sG2;
    // only the first nTot slots are used: partial fills (the arrays are sized to the 8n entry cap)
    const nTot = this._nTot;
    rho.fill(this._selfW, 0, nTot);
    gX.fill(0, 0, nTot);
    gY.fill(0, 0, nTot);
    gZ.fill(0, 0, nTot);
    g2.fill(0, 0, nTot);
    if (pairs === 0) return;
    const grid = this._grid!;
    const p = this._sPred;
    const pI = grid.pairI;
    const pJ = grid.pairJ;
    const pgx = this._pairGX;
    const pgy = this._pairGY;
    const pgz = this._pairGZ;
    const pr = this._pairR;
    const mul = this._slotMul;
    const h = this._h;
    const h2 = h * h;
    const kP = this._kPoly;
    const kS = this._kSpiky;
    const coincident = kS * h * h;   // 重合粒子的梯度模长 kS·(h−0)²，方向取 ±x（确定且对称）
    for (let k = 0; k < pairs; k++) {
      const i = pI[k];
      const j = pJ[k];
      const oi = i * 3;
      const oj = j * 3;
      const dx = p[oi] - p[oj];
      const dy = p[oi + 1] - p[oj + 1];
      const dz = p[oi + 2] - p[oj + 2];
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= h2) {
        pgx[k] = 0;
        pgy[k] = 0;
        pgz[k] = 0;
        pr[k] = -1;
        continue;
      }
      const t = h2 - r2;
      const w = kP * t * t * t;
      let ax: number;
      let ay: number;
      let az: number;
      let q: number;
      let r: number;
      if (r2 < 1e-18) {
        r = 0;
        ax = -coincident;
        ay = 0;
        az = 0;
        q = coincident * coincident;
      } else {
        r = Math.sqrt(r2);
        const s = h - r;
        const gmag = kS * s * s / r;
        ax = -gmag * dx;
        ay = -gmag * dy;
        az = -gmag * dz;
        q = gmag * gmag * r2;
      }
      pr[k] = r;
      pgx[k] = ax;
      pgy[k] = ay;
      pgz[k] = az;
      // 乘子：真实槽位 1、镜像槽位 0（乘 1.0 精确 → 关镜像时与原路径逐位相同；镜像槽位不被累加）
      const mi = mul[i];
      const mj = mul[j];
      rho[i] += w * mi;
      rho[j] += w * mj;
      gX[i] += ax * mi;
      gY[i] += ay * mi;
      gZ[i] += az * mi;
      gX[j] -= ax * mj;
      gY[j] -= ay * mj;
      gZ[j] -= az * mj;
      g2[i] += q * mi;
      g2[j] += q * mj;
    }
  }

  /**
   * λ_i = −C_i / (Σ_k|∇_k C_i|² + ε)，Σ_k|∇_k C_i|² = |Σ_j ∇w̃_ij|² + Σ_j |∇w̃_ij|²；
   * c = 1 − ρ_i/ρ0 = −C_i：c < 0（超密度）→ λ < 0 推开；单侧约束下 c > 0（欠密度）λ = 0，自由面不受吸附。
   * 只对真实槽位求解；镜像槽位的 λ 取其源粒子的 λ（反射对称：ρ 与梯度统计相同）。
   */
  private _solveLambda(): void {
    const rho = this._sRho;
    const gX = this._sGX;
    const gY = this._sGY;
    const gZ = this._sGZ;
    const g2 = this._sG2;
    const lam = this._sLambda;
    const eps = this._eps;
    const attract = this._attract;
    const n = this.count;
    const nTot = this._nTot;
    for (let i = 0; i < nTot; i++) {
      const c = 1 - rho[i];
      lam[i] = c < 0 || attract ? c / (gX[i] * gX[i] + gY[i] * gY[i] + gZ[i] * gZ[i] + g2[i] + eps) : 0;
    }
    if (nTot === n) return;
    const slotOf = this._slotOf;
    const src = this._mirrorSrc;
    for (let e = n; e < nTot; e++) lam[slotOf[e]] = lam[slotOf[src[e]]];
  }

  /**
   * Δp_i = Σ_j (λ_i + λ_j + s_corr_ij)·∇_i w̃_ij（对表里的梯度直接乘系数和），
   * s_corr = −k·h²·max(0, 1 − r/Δ)² 为论文人工压力的短程变体（防结块）；
   * 单粒子每次迭代的修正量限幅 `maxCorrectionH·h`（牛顿步没有步长搜索，表面粒子会被一步拉太远）。
   * 镜像槽位的 Δp 累加乘 0（无分支）；应用 + 箱壁钳回 + 障碍推出合为一遍，**只对真实粒子**。
   */
  private _applyDeltaP(pairs: number): void {
    const dp = this._sDp;
    dp.fill(0, 0, this._nTot * 3);
    if (pairs > 0) {
      const grid = this._grid!;
      const lam = this._sLambda;
      const pI = grid.pairI;
      const pJ = grid.pairJ;
      const pgx = this._pairGX;
      const pgy = this._pairGY;
      const pgz = this._pairGZ;
      const pr = this._pairR;
      const mul = this._slotMul;
      const scK = this._scK;
      const invDelta = this._invRestSpacing;
      for (let k = 0; k < pairs; k++) {
        const r = pr[k];
        if (r < 0) continue;
        const i = pI[k];
        const j = pJ[k];
        let s = lam[i] + lam[j];
        if (scK > 0) {
          const t = 1 - r * invDelta;
          if (t > 0) s -= scK * t * t;
        }
        const mi = mul[i];
        const mj = mul[j];
        const ax = pgx[k] * s * mi;
        const ay = pgy[k] * s * mi;
        const az = pgz[k] * s * mi;
        const bx = pgx[k] * s * mj;
        const by = pgy[k] * s * mj;
        const bz = pgz[k] * s * mj;
        const oi = i * 3;
        const oj = j * 3;
        dp[oi] += ax;
        dp[oi + 1] += ay;
        dp[oi + 2] += az;
        dp[oj] -= bx;
        dp[oj + 1] -= by;
        dp[oj + 2] -= bz;
      }
    }
    const p = this._sPred;
    const slotOf = this._slotOf;
    const n = this.count;
    const m = this._margin;
    const bx = this._box[0] - m;
    const by = this._box[1] - m;
    const bz = this._box[2] - m;
    const maxDp = this._maxDp;
    const maxDp2 = maxDp * maxDp;
    for (let e = 0; e < n; e++) {
      const o = slotOf[e] * 3;
      let x = dp[o];
      let y = dp[o + 1];
      let z = dp[o + 2];
      const len2 = x * x + y * y + z * z;
      if (len2 > maxDp2) {
        const k = maxDp / Math.sqrt(len2);
        x *= k;
        y *= k;
        z *= k;
      }
      const px = p[o] + x;
      const py = p[o + 1] + y;
      const pz = p[o + 2] + z;
      p[o] = px < m ? m : px > bx ? bx : px;
      p[o + 1] = py < m ? m : py > by ? by : py;
      p[o + 2] = pz < m ? m : pz > bz ? bz : pz;
    }
    this._projectObstacles();
  }

  /** 障碍盒：进入外扩 margin 的粒子沿穿透最浅的轴推出（法向速度随位置推导归零）。只作用于真实粒子。 */
  private _projectObstacles(): void {
    const obs = this._obstacles;
    if (obs.length === 0) return;
    const p = this._sPred;
    const slotOf = this._slotOf;
    const n = this.count;
    const m = this._margin;
    for (let e = 0; e < n; e++) {
      const o = slotOf[e] * 3;
      const x = p[o];
      const y = p[o + 1];
      const z = p[o + 2];
      for (let k = 0; k < obs.length; k++) {
        const ob = obs[k];
        const lox = ob.min[0] - m;
        const loy = ob.min[1] - m;
        const loz = ob.min[2] - m;
        const hix = ob.max[0] + m;
        const hiy = ob.max[1] + m;
        const hiz = ob.max[2] + m;
        if (x <= lox || x >= hix || y <= loy || y >= hiy || z <= loz || z >= hiz) continue;
        const p0 = x - lox;
        const p1 = hix - x;
        const p2 = y - loy;
        const p3 = hiy - y;
        const p4 = z - loz;
        const p5 = hiz - z;
        let pen = p0;
        let axis = 0;
        if (p1 < pen) { pen = p1; axis = 1; }
        if (p2 < pen) { pen = p2; axis = 2; }
        if (p3 < pen) { pen = p3; axis = 3; }
        if (p4 < pen) { pen = p4; axis = 4; }
        if (p5 < pen) { pen = p5; axis = 5; }
        if (axis === 0) p[o] = lox;
        else if (axis === 1) p[o] = hix;
        else if (axis === 2) p[o + 1] = loy;
        else if (axis === 3) p[o + 1] = hiy;
        else if (axis === 4) p[o + 2] = loz;
        else p[o + 2] = hiz;
      }
    }
  }

  /**
   * 末态密度 + XSPH 粘度（一遍对表，无 sqrt）：ρ_i += w̃(r_ij)（poly6）；
   * v_i ← v_i + c Σ_j (v_j − v_i) w̃_ij（成对对称、就地更新）。镜像粒子的速度 = 源粒子速度的法向取反，
   * 所以自己的镜像给出 (0, −2v_n) 的粘度项 → 近壁法向速度被耗散、切向不变（自由滑移）。
   * 镜像槽位的写入乘 0（无分支）→ 镜像速度在整遍里保持纯反射值。reset 时速度全零 → 粘度项恒为 0。
   */
  private _measureAndViscosity(pairs: number): void {
    const rho = this._sRho;
    rho.fill(this._selfW, 0, this._nTot);
    if (pairs === 0) return;
    const grid = this._grid!;
    const p = this._sPred;
    const vel = this._sVel;
    const pI = grid.pairI;
    const pJ = grid.pairJ;
    const mul = this._slotMul;
    const h2 = this._h * this._h;
    const kP = this._kPoly;
    const c = this._viscosity;
    for (let k = 0; k < pairs; k++) {
      const i = pI[k];
      const j = pJ[k];
      const mi = mul[i];
      const mj = mul[j];
      const oi = i * 3;
      const oj = j * 3;
      const dx = p[oi] - p[oj];
      const dy = p[oi + 1] - p[oj + 1];
      const dz = p[oi + 2] - p[oj + 2];
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= h2) continue;
      const t = h2 - r2;
      const w = kP * t * t * t;
      rho[i] += w * mi;
      rho[j] += w * mj;
      if (c === 0) continue;
      const cw = c * w;
      const vx = vel[oj] - vel[oi];
      const vy = vel[oj + 1] - vel[oi + 1];
      const vz = vel[oj + 2] - vel[oi + 2];
      vel[oi] += cw * vx * mi;
      vel[oi + 1] += cw * vy * mi;
      vel[oi + 2] += cw * vz * mi;
      vel[oj] -= cw * vx * mj;
      vel[oj + 1] -= cw * vy * mj;
      vel[oj + 2] -= cw * vz * mj;
    }
  }
}


// ── 场景放置：局部 ENU（米）→ 归一化 ECEF ────────────────────────────────────

/**
 * 局部 ENU 参考系（归一化 ECEF）：`origin` = 水箱原点，`east / north / up` = 单位基向量。
 * 由 `engine.Transforms.eastNorthUpToFixedFrame` 的矩阵取列得到（见 {@link sphFrameFromMatrix}）。
 */
export interface SphFrame {
  origin: Vec3;
  east: Vec3;
  north: Vec3;
  up: Vec3;
}

/**
 * 从 4×4 列主序 ENU→ECEF 矩阵（列 0 东、列 1 北、列 2 天、列 3 原点）提取参考系；
 * `origin` 用调用方给的 f64 值（矩阵里是 f32，原点会量化到 0.2–0.4 m）。
 */
export function sphFrameFromMatrix(origin: Vec3, m: { values: ArrayLike<number> }): SphFrame {
  if (!isVec3(origin)) throw new RangeError(`sphFrameFromMatrix: origin 须为三个有限数，收到 ${JSON.stringify(origin)}`);
  if (!m || !m.values || m.values.length < 16) throw new TypeError('sphFrameFromMatrix: 矩阵须含 16 个元素');
  const v = m.values;
  const basis = (c: number): Vec3 => {
    const x = v[c * 4];
    const y = v[c * 4 + 1];
    const z = v[c * 4 + 2];
    if (![x, y, z].every(Number.isFinite)) throw new RangeError(`sphFrameFromMatrix: 矩阵列 ${c} 含非有限数`);
    const len = Math.hypot(x, y, z) || 1;
    return [x / len, y / len, z / len];
  };
  return { origin: [origin[0], origin[1], origin[2]], east: basis(0), north: basis(1), up: basis(2) };
}

/** 局部 ENU 坐标（米，相对 frame.origin）→ 归一化 ECEF。 */
export function sphLocalToEcef(frame: SphFrame, x: number, y: number, z: number, out: Vec3 = [0, 0, 0]): Vec3 {
  if (![x, y, z].every(Number.isFinite)) throw new RangeError(`sphLocalToEcef: 局部坐标须为有限数，收到 (${x}, ${y}, ${z})`);
  const k = 1 / SPH_EARTH_RADIUS_M;
  const o = frame.origin;
  const e = frame.east;
  const n = frame.north;
  const u = frame.up;
  out[0] = o[0] + (e[0] * x + n[0] * y + u[0] * z) * k;
  out[1] = o[1] + (e[1] * x + n[1] * y + u[1] * z) * k;
  out[2] = o[2] + (e[2] * x + n[2] * y + u[2] * z) * k;
  return out;
}

// ── 渲染 pass ───────────────────────────────────────────────────────────────

/** 公告板 quad 的 6 个角点 (x, y) ∈ {−1, 1}²：三角形 (0,1,2) 与 (3,4,5)。 */
export const SPH_QUAD_CORNERS: ReadonlyArray<readonly [number, number]> = [
  [-1, -1], [1, -1], [1, 1],
  [-1, -1], [1, 1], [-1, 1],
];
/** 每实例字节数（offset xyz + speed，各 float32）。 */
export const SPH_INSTANCE_BYTES = 16;
/** UBO 字节数：viewProj(64) + 12 个 vec4。 */
export const SPH_PASS_UNIFORM_BYTES = 256;
/** 自备深度纹理格式。 */
export const SPH_DEPTH_FORMAT: GPUTextureFormat = 'depth24plus';

/**
 * 公告板球 WGSL。uniform 全 vec4 / mat4x4（两种 vec2 对齐规则下布局一致）。
 *
 * 布局（见 {@link SPH_PASS_UNIFORM_BYTES}）：
 *   viewProj @0（平移列已换成 VP·(camPos,1)）| relCenter @64（xyz 原点−相机，w 粒子半径·归一化）
 *   viewport @80（w, h, 2/w, 2/h）| params @96（projScale, 投影[2][2], opacity, 未用）
 *   basisE @112 | basisN @128 | basisU @144（ENU 基，归一化 ECEF 单位向量）
 *   camRight @160 | camUp @176（相机 right / up，ECEF）| lightDir @192（xyz 指向光源，w = shininess）
 *   colorSlow @208（rgb, a = ambient）| colorFast @224（rgb, a = 高光强度）| shading @240（x = diffuse, y = alpha）
 *
 * 相机相对精度：实例偏移是「相对水箱原点的米 / 地球半径」，VS 里 `relCenter + 基·偏移` 得到相对相机的
 * 小量，再乘平移列已修正的 viewProj'；绝对 ECEF 只用来取相机 right/up 与光照方向（只要方向精度）。
 */
export const SPH_FLUID_WGSL = /* wgsl */`
// SphFluid：实例化公告板球；自备深度附件 → 粒子间遮挡正确；片元写球面深度（frag_depth）
struct SphUniforms {
  viewProj  : mat4x4<f32>,
  relCenter : vec4<f32>,
  viewport  : vec4<f32>,
  params    : vec4<f32>,
  basisE    : vec4<f32>,
  basisN    : vec4<f32>,
  basisU    : vec4<f32>,
  camRight  : vec4<f32>,
  camUp     : vec4<f32>,
  lightDir  : vec4<f32>,
  colorSlow : vec4<f32>,
  colorFast : vec4<f32>,
  shading   : vec4<f32>,
}

@group(0) @binding(0) var<uniform> sph : SphUniforms;

struct QuadVertex {
  @location(0) corner : vec2<f32>,
}

struct SphInstance {
  @location(1) offset : vec3<f32>,   // 相对水箱原点的偏移（米 / 地球半径）
  @location(2) speed : f32,          // |v| / speedRef，钳到 [0, 1]
}

struct SphVsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv : vec2<f32>,
  @location(1) viewDir : vec3<f32>,
  @location(2) speed : f32,
  @location(3) clipInfo : vec2<f32>, // x = 球心 clip.z / clip.w，y = 投影[2][2]·半径 / clip.w
}

struct SphFsOut {
  @builtin(frag_depth) depth : f32,
  @location(0) color : vec4<f32>,
}

@vertex
fn vs_main(q : QuadVertex, inst : SphInstance) -> SphVsOut {
  var out : SphVsOut;
  let rel = sph.relCenter.xyz
          + sph.basisE.xyz * inst.offset.x
          + sph.basisN.xyz * inst.offset.y
          + sph.basisU.xyz * inst.offset.z;
  let clip = sph.viewProj * vec4<f32>(rel, 1.0);
  if (clip.w <= 0.0) {
    // 相机背后：整块 quad 挪出裁剪体
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.viewDir = vec3<f32>(0.0, 0.0, 1.0);
    out.speed = 0.0;
    out.clipInfo = vec2<f32>(0.0);
    return out;
  }
  let dist = max(length(rel), 1e-9);
  let sizePx = sph.relCenter.w * sph.params.x / dist;
  out.pos = vec4<f32>(clip.xy + q.corner * sizePx * sph.viewport.zw * clip.w, clip.z, clip.w);
  out.uv = q.corner;
  out.viewDir = -rel / dist;
  out.speed = inst.speed;
  out.clipInfo = vec2<f32>(clip.z / clip.w, sph.params.y * sph.relCenter.w / clip.w);
  return out;
}

@fragment
fn fs_main(in : SphVsOut) -> SphFsOut {
  let r2 = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  // 屏幕空间球面法线（z 朝相机）
  let n = vec3<f32>(in.uv, sqrt(max(0.0, 1.0 - r2)));
  // 球面深度：表面点比公告板平面朝相机前移 n.z·radius → clip.z 前移 投影[2][2]·n.z·radius
  var out : SphFsOut;
  out.depth = in.clipInfo.x + in.clipInfo.y * n.z;
  // 还原到 ECEF 做光照（right / up 取相机基，viewDir 取球心方向）
  let nWorld = normalize(sph.camRight.xyz * n.x + sph.camUp.xyz * n.y + in.viewDir * n.z);
  let l = sph.lightDir.xyz;
  let ndl = max(dot(nWorld, l), 0.0);
  let hv = normalize(l + in.viewDir);
  let spec = pow(max(dot(nWorld, hv), 1e-4), sph.lightDir.w) * sph.colorFast.a * (0.2 + 0.8 * ndl);
  let base = mix(sph.colorSlow.rgb, sph.colorFast.rgb, smoothstep(0.0, 1.0, in.speed));
  let lit = base * (sph.colorSlow.a + sph.shading.x * ndl) + vec3<f32>(spec);
  out.color = vec4<f32>(lit, sph.shading.y * sph.params.z);
  return out;
}
`;

/** {@link SphFluidPass} 构造选项。 */
export interface SphFluidPassOptions {
  /** 公告板球半径（米，> 0）。缺省 0.6 × 流体静止间距 Δ（相邻球略有重叠，成片）。 */
  radiusM?: number;
  /** 慢速色（线性 RGB，各 0–1）。缺省 [0.08, 0.38, 0.85]。 */
  color?: Vec3;
  /** 高速色（线性 RGB）。缺省 [0.80, 0.95, 1.0]。 */
  fastColor?: Vec3;
  /** 整体不透明度倍率（0–1）。缺省 1。 */
  opacity?: number;
  /** 每粒子 alpha（0–1）。缺省 0.78。 */
  alpha?: number;
  /** 速度着色参考速率（m/s，> 0）：|v| = speedRef 时全用高速色。缺省 6。 */
  speedRef?: number;
  /** 光照方向（局部 ENU，指向光源；构造时归一化）。缺省 [0.45, -0.35, 0.82]。 */
  lightDir?: Vec3;
  /** 环境光（≥ 0）。缺省 0.30。 */
  ambient?: number;
  /** 漫反射系数（≥ 0）。缺省 0.80。 */
  diffuse?: number;
  /** 高光强度（≥ 0）。缺省 0.55。 */
  specular?: number;
  /** Blinn-Phong 高光指数（> 0）。缺省 48。 */
  shininess?: number;
}

function finiteOr(v: number | undefined, fallback: number): number {
  return v !== undefined && Number.isFinite(v) ? v : fallback;
}

function unit(v: Vec3, name: string): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!(len > 1e-12)) throw new RangeError(`SphFluidPass: ${name} 须为非零有限向量，收到 ${JSON.stringify(v)}`);
  return [v[0] / len, v[1] / len, v[2] / len];
}

/**
 * 实例化公告板球渲染 pass（`IPass + TargetFormatAware`，经 `scene.effects.add` 挂载）。
 *
 * - 实例 buffer 每帧 `queue.writeBuffer`（每粒子 16 B：偏移 xyz 米/地球半径 + 归一化速率）；
 * - 自备 `depth24plus` 深度纹理作 `depthStencilAttachment`（尺寸随 `resize`；首帧取 drawingBuffer 尺寸）；
 * - `execute` 需要 `updateCamera` 注入相机（Scene 每帧自动调）。
 */
export class SphFluidPass implements IPass, TargetFormatAware {
  readonly label = 'SphFluidPass';
  show = true;

  private readonly _context: Context | null;
  private _camera: Camera | null = null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _fluid: SphFluid | null;
  private readonly _frame: SphFrame;
  private _radiusM: number;
  private readonly _color: Vec3;
  private readonly _fastColor: Vec3;
  private readonly _opacity: number;
  private readonly _alpha: number;
  private readonly _speedRef: number;
  private _lightEnu: Vec3;
  private _lightEcef: Vec3;
  private readonly _ambient: number;
  private readonly _diffuse: number;
  private readonly _specular: number;
  private readonly _shininess: number;

  private _quadBuffer: GPUBuffer | null = null;
  private _instanceBuffer: GPUBuffer | null = null;
  private _instanceCapacity = 0;
  private _instanceData = new Float32Array(0);
  private _uniformBuffer: GPUBuffer | null = null;
  private readonly _uniformData = new Float32Array(new ArrayBuffer(SPH_PASS_UNIFORM_BYTES));
  private _bgl: GPUBindGroupLayout | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _depthTexture: GPUTexture | null = null;
  private _depthView: GPUTextureView | null = null;
  private _depthW = 0;
  private _depthH = 0;
  private _destroyed = false;

  constructor(context: Context | null, fluid: SphFluid | null, frame: SphFrame, options?: SphFluidPassOptions) {
    this._context = context;
    if (context?.preferredFormat) this._targetFormat = context.preferredFormat;
    this._fluid = fluid;
    this._frame = frame;
    const o = options ?? {};
    if (o.radiusM !== undefined && (!Number.isFinite(o.radiusM) || o.radiusM <= 0)) {
      throw new RangeError(`SphFluidPass: radiusM 须为正有限数，收到 ${o.radiusM}`);
    }
    this._radiusM = finiteOr(o.radiusM, 0);
    const color = o.color ?? [0.08, 0.38, 0.85];
    const fast = o.fastColor ?? [0.80, 0.95, 1.0];
    if (!isVec3(color) || !color.every((c) => c >= 0 && c <= 1)) {
      throw new RangeError(`SphFluidPass: color 须为三个 [0, 1] 内的数，收到 ${JSON.stringify(o.color)}`);
    }
    if (!isVec3(fast) || !fast.every((c) => c >= 0 && c <= 1)) {
      throw new RangeError(`SphFluidPass: fastColor 须为三个 [0, 1] 内的数，收到 ${JSON.stringify(o.fastColor)}`);
    }
    this._color = [color[0], color[1], color[2]];
    this._fastColor = [fast[0], fast[1], fast[2]];
    this._opacity = finiteOr(o.opacity, 1);
    this._alpha = finiteOr(o.alpha, 0.78);
    this._speedRef = finiteOr(o.speedRef, 6);
    this._lightEnu = unit(o.lightDir ?? [0.45, -0.35, 0.82], 'lightDir');
    this._lightEcef = this._enuToEcefUnit(this._lightEnu);
    this._ambient = finiteOr(o.ambient, 0.30);
    this._diffuse = finiteOr(o.diffuse, 0.80);
    this._specular = finiteOr(o.specular, 0.55);
    this._shininess = finiteOr(o.shininess, 48);
    this._validate();
  }

  private _validate(): void {
    const bad = (name: string, v: number, min: number, max: number): void => {
      if (!Number.isFinite(v) || v < min || v > max) {
        throw new RangeError(`SphFluidPass: ${name} 须在 [${min}, ${max}]，收到 ${v}`);
      }
    };
    bad('opacity', this._opacity, 0, 1);
    bad('alpha', this._alpha, 0, 1);
    bad('speedRef', this._speedRef, 1e-6, 1e6);
    bad('ambient', this._ambient, 0, 4);
    bad('diffuse', this._diffuse, 0, 4);
    bad('specular', this._specular, 0, 4);
    bad('shininess', this._shininess, 1e-3, 4096);
  }

  private _enuToEcefUnit(enu: Vec3): Vec3 {
    const f = this._frame;
    return unit([
      f.east[0] * enu[0] + f.north[0] * enu[1] + f.up[0] * enu[2],
      f.east[1] * enu[0] + f.north[1] * enu[1] + f.up[1] * enu[2],
      f.east[2] * enu[0] + f.north[2] * enu[1] + f.up[2] * enu[2],
    ], 'lightDir(ECEF)');
  }

  /** 当前流体（null = 不画）。 */
  get fluid(): SphFluid | null {
    return this._fluid;
  }

  /** 当前参考系。 */
  get frame(): Readonly<SphFrame> {
    return this._frame;
  }

  /** 实际球半径（米）：显式 radiusM，否则 0.6 × 流体静止间距。 */
  get radiusM(): number {
    if (this._radiusM > 0) return this._radiusM;
    const fluid = this._fluid;
    return fluid ? 0.6 * fluid.restSpacing : 0;
  }

  /** 设置球半径（米，> 0；0 = 回到自动 0.6 × 静止间距；非法值抛错不改状态）。 */
  set radiusM(v: number) {
    if (!Number.isFinite(v) || v < 0) throw new RangeError(`SphFluidPass.radiusM 须为 ≥ 0 的有限数，收到 ${v}`);
    this._radiusM = v;
  }

  /** 自备深度纹理尺寸 [w, h]（未建时 [0, 0]）。 */
  get depthSize(): Readonly<[number, number]> {
    return [this._depthW, this._depthH];
  }

  /** 当前实例容量（粒子数）。 */
  get instanceCapacity(): number {
    return this._instanceCapacity;
  }

  /** 光照方向（局部 ENU 单位向量）。 */
  get lightDir(): Readonly<Vec3> {
    return this._lightEnu;
  }

  /** 设置光照方向（局部 ENU，指向光源；零向量抛错不改状态）。 */
  setLightDir(enu: Vec3): void {
    this._lightEnu = unit(enu, 'lightDir');
    this._lightEcef = this._enuToEcefUnit(this._lightEnu);
  }

  /** 更换流体（粒子数变化时重建实例 buffer；null = 不画）。 */
  setFluid(fluid: SphFluid | null): void {
    this._fluid = fluid;
    if (this._destroyed) return;
    const need = fluid ? fluid.count : 0;
    if (need > this._instanceCapacity) {
      this._instanceBuffer?.destroy();
      this._instanceBuffer = null;
    }
  }

  /** IPass 可选协议：Scene 在 execute 前注入相机。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** TargetFormatAware：目标格式变更 → 只重建管线。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  /** 画布尺寸变化 → 深度纹理重建（下一帧 execute 时按新尺寸创建）。 */
  resize(width: number, height: number): void {
    if (this._destroyed) return;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
      throw new RangeError(`SphFluidPass.resize: 尺寸须为 ≥ 1 的整数，收到 ${width} × ${height}`);
    }
    if (width === this._depthW && height === this._depthH) return;
    this._depthW = width;
    this._depthH = height;
    this._releaseDepth();
  }

  /** 幂等初始化（quad / 实例 buffer / UBO / BGL / bind group / 管线 / 深度纹理）。 */
  prepare(): void {
    if (this._destroyed) return;
    this._prepare();
    this._ensureDepth();
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || !this.show) return;
    const fluid = this._fluid;
    if (!fluid || fluid.count === 0) return;
    this._prepare();
    const ctx = this._context;
    const pipeline = this._pipeline;
    const bindGroup = this._bindGroup;
    const quad = this._quadBuffer;
    const instances = this._instanceBuffer;
    const uniforms = this._uniformBuffer;
    const camera = this._camera;
    if (!ctx || !pipeline || !bindGroup || !quad || !instances || !uniforms || !camera) return;
    const depthView = this._ensureDepth();
    if (!depthView) return;
    const device = ctx.device;
    const n = fluid.count;

    // 实例：偏移（米 / 地球半径）+ 归一化速率
    const data = this._instanceData;
    const p = fluid.positions64;
    const v = fluid.velocities64;
    const invR = 1 / SPH_EARTH_RADIUS_M;
    const invSpeed = 1 / this._speedRef;
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      const io = i * 3;
      data[o] = p[io] * invR;
      data[o + 1] = p[io + 1] * invR;
      data[o + 2] = p[io + 2] * invR;
      const s = Math.hypot(v[io], v[io + 1], v[io + 2]) * invSpeed;
      data[o + 3] = s > 1 ? 1 : s;
    }
    device.queue.writeBuffer(instances, 0, data, 0, n * 4);

    // UBO
    const d = this._uniformData;
    const m = camera.viewProjectionMatrix.values;
    const cp = camera.position;
    for (let i = 0; i < 12; i++) d[i] = m[i];
    for (let i = 0; i < 4; i++) {
      d[i + 12] = m[i] * cp.x + m[i + 4] * cp.y + m[i + 8] * cp.z + m[i + 12];
    }
    const f = this._frame;
    const radiusNorm = this.radiusM * invR;
    d[16] = f.origin[0] - cp.x;                // relCenter @64
    d[17] = f.origin[1] - cp.y;
    d[18] = f.origin[2] - cp.z;
    d[19] = radiusNorm;
    const w = Math.max(1, ctx.drawingBufferWidth || this._depthW || 1);
    const h = Math.max(1, ctx.drawingBufferHeight || this._depthH || 1);
    d[20] = w;                                 // viewport @80
    d[21] = h;
    d[22] = 2 / w;
    d[23] = 2 / h;
    const fovy = camera.frustum?.fovy;
    const projScale = (h * 0.5) / Math.tan((Number.isFinite(fovy) ? fovy : Math.PI / 2) * 0.5);
    const proj = camera.projectionMatrix?.values;
    d[24] = projScale;                         // params @96
    d[25] = proj && Number.isFinite(proj[10]) ? proj[10] : 0;
    d[26] = this._opacity;
    d[27] = 0;
    d.set(f.east, 28);                         // basisE @112
    d[31] = 0;
    d.set(f.north, 32);                        // basisN @128
    d[35] = 0;
    d.set(f.up, 36);                           // basisU @144
    d[39] = 0;
    const right = camera.right;
    const up = camera.up;
    d[40] = right ? right.x : 1;               // camRight @160
    d[41] = right ? right.y : 0;
    d[42] = right ? right.z : 0;
    d[43] = 0;
    d[44] = up ? up.x : 0;                     // camUp @176
    d[45] = up ? up.y : 1;
    d[46] = up ? up.z : 0;
    d[47] = 0;
    d.set(this._lightEcef, 48);                // lightDir @192
    d[51] = this._shininess;
    d.set(this._color, 52);                    // colorSlow @208
    d[55] = this._ambient;
    d.set(this._fastColor, 56);                // colorFast @224
    d[59] = this._specular;
    d[60] = this._diffuse;                     // shading @240
    d[61] = this._alpha;
    d[62] = 0;
    d[63] = 0;
    device.queue.writeBuffer(uniforms, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target,        // 叠加在已合成的场景之上
        loadOp: 'load',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthView,      // 自备深度：粒子之间遮挡正确
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, quad);
    pass.setVertexBuffer(1, instances);
    pass.draw(6, n);
    pass.end();
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._quadBuffer?.destroy();
    this._instanceBuffer?.destroy();
    this._uniformBuffer?.destroy();
    this._quadBuffer = null;
    this._instanceBuffer = null;
    this._uniformBuffer = null;
    this._instanceCapacity = 0;
    this._bgl = null;
    this._bindGroup = null;
    this._pipeline = null;
    this._releaseDepth();
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  private _releaseDepth(): void {
    this._depthTexture?.destroy();
    this._depthTexture = null;
    this._depthView = null;
  }

  /** 确保 depth24plus 纹理与目标同尺寸（首帧未 resize 时取 drawingBuffer 尺寸）；返回视图。 */
  private _ensureDepth(): GPUTextureView | null {
    const ctx = this._context;
    if (!ctx) return null;
    if (this._depthTexture && this._depthView) return this._depthView;
    let w = this._depthW;
    let h = this._depthH;
    if (w < 1 || h < 1) {
      w = Math.max(1, Math.floor(ctx.drawingBufferWidth || 1));
      h = Math.max(1, Math.floor(ctx.drawingBufferHeight || 1));
      this._depthW = w;
      this._depthH = h;
    }
    const tex = ctx.device.createTexture({
      label: 'SphFluidPass.Depth',
      size: [w, h, 1],
      format: SPH_DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this._depthTexture = tex;
    this._depthView = tex.createView({ label: 'SphFluidPass.DepthView' });
    return this._depthView;
  }

  private _prepare(): void {
    const ctx = this._context;
    if (!ctx) return;
    const device = ctx.device;
    if (!this._quadBuffer) {
      const corners = new Float32Array(new ArrayBuffer(SPH_QUAD_CORNERS.length * 2 * 4));
      SPH_QUAD_CORNERS.forEach(([x, y], i) => { corners[i * 2] = x; corners[i * 2 + 1] = y; });
      this._quadBuffer = device.createBuffer({
        label: 'SphFluidPass.Quad',
        size: corners.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._quadBuffer, 0, corners);
    }
    const need = this._fluid ? this._fluid.count : 0;
    if (!this._instanceBuffer && need > 0) {
      this._instanceCapacity = need;
      this._instanceData = new Float32Array(new ArrayBuffer(need * 4 * 4));
      this._instanceBuffer = device.createBuffer({
        label: 'SphFluidPass.Instances',
        size: need * SPH_INSTANCE_BYTES,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'SphFluidPass.Uniforms',
        size: SPH_PASS_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'SphFluidPass.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ],
      });
    }
    if (!this._bindGroup && this._bgl && this._uniformBuffer) {
      this._bindGroup = device.createBindGroup({
        label: 'SphFluidPass.BindGroup',
        layout: this._bgl,
        entries: [{ binding: 0, resource: { buffer: this._uniformBuffer } }],
      });
    }
    if (!this._pipeline && this._bgl) {
      const module = device.createShaderModule({ code: SPH_FLUID_WGSL, label: 'SphFluidPass.Module' });
      this._pipeline = device.createRenderPipeline({
        label: 'SphFluidPass.Pipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: {
          module,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 8,
              attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
            },
            {
              arrayStride: SPH_INSTANCE_BYTES,
              stepMode: 'instance',
              attributes: [
                { shaderLocation: 1, offset: 0, format: 'float32x3' },
                { shaderLocation: 2, offset: 12, format: 'float32' },
              ],
            },
          ],
        },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{
            format: this._targetFormat,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: SPH_DEPTH_FORMAT,
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });
    }
  }
}

export default SphFluid;
