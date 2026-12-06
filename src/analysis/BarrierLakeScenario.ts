/**
 * BarrierLakeScenario — 堰塞湖简化模型：楔形库容（水位—面积—库容）、水位上涨曲线、
 * 溃口出流过程线与溃坝调洪。确定性纯函数，无 GPU / DOM 依赖；入参非法即抛错且不改任何状态。
 *
 * 量纲：长度 m、时间 s、流量 m³/s、面积 m²、体积 m³；水位一律用「高程（m）」表示。
 *
 * ## 物理模型与出处
 *
 * 1. **楔形库容**（{@link triangularWedgeStorage}）：河谷断面为梯形（河底宽 w₀、两岸边坡系数
 *    z = 水平/竖直），库区河床沿谷向上游以纵坡 S₀ 抬升；水位 D（相对坝址河床）时回水末端在
 *    x = D/S₀，断面 x 处水深 d = D − S₀·x。于是
 *    - 水面面积 A(D) = ∫₀^{D/S₀} (w₀ + 2·z·d) dx = (w₀·D + z·D²)/S₀
 *    - 库容     V(D) = ∫₀^{D/S₀} (w₀·d + z·d²) dx = (w₀·D²/2 + z·D³/3)/S₀ = ∫₀^D A(h) dh
 *    - 回水长度 L(D) = D/S₀
 *    这就是水文上「水位—面积—库容曲线」的解析形式（dV/dh = A）。w₀ = 0 时退化为纯 V 形河谷的
 *    三角楔体：A ∝ D²、V = A·D/3（与棱锥 / 圆锥体积 = 底面积 × 高 / 3 同构）。库区长度按模型默认
 *    无限长（只由回水决定），不含侧向支谷。
 * 2. **水位上涨**（{@link riseCurve}）：质量守恒 dV/dt = Q_in(t)，无出流（坝体不透水）。
 *    逐段梯形积分：V_{k+1} = V_k + ½·(Q(t_k) + Q(t_{k+1}))·Δt —— 过程线为分段线性，区间内无折点时
 *    为精确解。可用 `maxLevelM` 封顶（库满/开始漫顶）：记下首次到达时刻，超出体积记为「溢流」。
 * 3. **溃口出流**（{@link breachOutflow}）：宽顶堰自由出流
 *        Q = C·b(t)·H^{3/2}，H = max(0, 水位 − 溃口底高程)，C = 1.705 m^{1/2}/s
 *    C 取理想流体理论值 (2/3)^{3/2}·√g ≈ 1.705（宽顶堰：Chow, *Open-Channel Hydraulics*, 1959，
 *    第 12 章「Broad-crested weir」；Henderson, *Open Channel Flow*, 1966，式 (6-13) 同形式，
 *    实测 C 在 1.44–1.70 之间，这里取上缘理论值）。量纲：m^{1/2}/s × m × m^{3/2} = m³/s ✓。
 *    b(t) 为溃口宽度：从 `initialWidthM` 线线性增长到 `breachWidthM`（历时 `formationTimeS`，
 *    溃口冲刷发展的最简假定，与 NRCS 简化溃坝分析里的「线性扩展」同类）。
 *    **不考虑**下游淹没（自由出流）与溃口底高程随时间的下切。
 * 4. **溃坝调洪**（{@link routeBreach}）：dV/dt = Q_in(t) − Q_out(V, t)，Q_out 由上一条按
 *    「库容 → 水位」反算后代入；定步长四阶 Runge–Kutta。水库水量平衡
 *    V(t) = V₀ + ∫Q_in dt − ∫Q_out dt 由记录的流量序列直接可验。
 *
 * @example
 * ```ts
 * const storage = triangularWedgeStorage({ bedLevelM: 229, bedSlope: 0.158, bottomWidthM: 60, sideSlopeHPerV: 2.47 });
 * const rise = riseCurve(80, storage, 0, 6 * 3600, 30, { initialLevelM: 231, maxLevelM: 269 });
 * const routed = routeBreach(80, storage, { crestLevelM: 249, finalWidthM: 15, formationTimeS: 1200 }, 269, 3600);
 * const q8 = fitHydrographBreakpoints(routed.tS, routed.outflowM3s, 8);
 * ```
 */
import { hydrographValue } from './DebrisFlowErosion';

/** 流量过程线：常数（m³/s）或分段线性 `[时间 s, 流量 m³/s]` 折点（时间非降；两端之外取端值）。 */
export type Hydrograph = number | ReadonlyArray<readonly [number, number]>;

/** 过程线折点（与 GPU 泥石流 uniform 的容量一致）。 */
export type HydrographPoints = Array<[number, number]>;

/** 宽顶堰流量系数（m^{1/2}/s）：(2/3)^{3/2}·√g，理想流体理论值。 */
export const BROAD_CRESTED_WEIR_COEFFICIENT = 1.705;

/** 重力加速度（m/s²），仅用于注释里的系数来源换算。 */
export const STANDARD_GRAVITY = 9.80665;

/** 单条曲线最多采样点数（防误传把内存写爆）。 */
const MAX_POINTS = 2_000_000;

function finiteNumber(name: string, v: number, min: number, max: number, minInclusive = true): number {
  if (typeof v !== 'number') throw new TypeError(`BarrierLake: ${name} 须为数字，收到 ${typeof v}`);
  if (!Number.isFinite(v)) throw new RangeError(`BarrierLake: ${name} 须为有限数，收到 ${v}`);
  const below = minInclusive ? v < min : v <= min;
  if (below || v > max) throw new RangeError(`BarrierLake: ${name} 须在 [${min}, ${max}]${minInclusive ? '' : '（不含下界）'}，收到 ${v}`);
  return v;
}

/** 校验过程线；非法抛错。返回原值。 */
export function validateHydrograph(name: string, q: Hydrograph): Hydrograph {
  if (typeof q === 'number') {
    finiteNumber(name, q, 0, 1e9);
    return q;
  }
  if (!Array.isArray(q) || q.length === 0) {
    throw new TypeError(`BarrierLake: ${name} 须为数字或非空的 [t 秒, q m³/s] 数组`);
  }
  let prevT = -Infinity;
  q.forEach((pt, i) => {
    if (!Array.isArray(pt) || pt.length !== 2) throw new TypeError(`BarrierLake: ${name}[${i}] 须为 [t 秒, q m³/s]`);
    const t = finiteNumber(`${name}[${i}][0]`, pt[0], 0, 1e9);
    finiteNumber(`${name}[${i}][1]`, pt[1], 0, 1e9);
    if (t < prevT) throw new RangeError(`BarrierLake: ${name} 的时间须非降，第 ${i} 项 ${t} < ${prevT}`);
    prevT = t;
  });
  return q;
}

function hydrographAt(q: Hydrograph, t: number): number {
  return hydrographValue(q, t);
}

// ── 楔形库容 ───────────────────────────────────────────────────────────────────

/** {@link triangularWedgeStorage} 的几何参数（全部必填）。 */
export interface WedgeStorageParams {
  /** 坝址处河床高程 h₀（m，水位基准）。 */
  bedLevelM: number;
  /** 库区河床纵坡 S₀（m/m，> 0）：河床沿谷向上游抬升，楔形体据此向上游收窄。 */
  bedSlope: number;
  /** 坝址断面河底宽 w₀（m，≥ 0；0 = 纯 V 形河谷的三角楔体）。 */
  bottomWidthM: number;
  /** 两岸边坡系数 z（水平 / 竖直，> 0）：即「1 V : z H」。 */
  sideSlopeHPerV: number;
}

/** 等水位间隔的水位—面积—库容—回水长度表。 */
export interface WedgeStorageTable {
  levelM: Float64Array<ArrayBuffer>;
  areaM2: Float64Array<ArrayBuffer>;
  storageM3: Float64Array<ArrayBuffer>;
  lengthM: Float64Array<ArrayBuffer>;
  stepM: number;
}

/** 楔形库容曲线（水位 → 面积 / 库容 / 回水长度，及库容 → 水位）。 */
export interface WedgeStorage {
  readonly params: Readonly<WedgeStorageParams>;
  /** 水面面积 A(level)（m²）。level 低于河床时为 0。 */
  areaAtLevel(levelM: number): number;
  /** 库容 V(level)（m³，相对河床起算）。level 低于河床时为 0。 */
  storageAtLevel(levelM: number): number;
  /** 库容 → 水位（{@link storageAtLevel} 的反函数；V < 0 抛错）。 */
  levelForStorage(volumeM3: number): number;
  /** 回水长度 L(level)（m）：水面与河床交点到坝址的距离。 */
  lengthAtLevel(levelM: number): number;
  /** 等水位间隔表（供面板 / 校验）。 */
  table(maxLevelM: number, stepM: number): WedgeStorageTable;
}

/**
 * 构造楔形库容曲线（公式见文件头）。非法参数抛 RangeError / TypeError。
 */
export function triangularWedgeStorage(params: WedgeStorageParams): WedgeStorage {
  if (!params || typeof params !== 'object') throw new TypeError('BarrierLake: params 不能为空');
  const bedLevelM = finiteNumber('params.bedLevelM', params.bedLevelM, -1e4, 1e5);
  const bedSlope = finiteNumber('params.bedSlope', params.bedSlope, 1e-6, 10, false);
  const bottomWidthM = finiteNumber('params.bottomWidthM', params.bottomWidthM, 0, 1e5);
  const sideSlopeHPerV = finiteNumber('params.sideSlopeHPerV', params.sideSlopeHPerV, 1e-6, 1e4, false);
  const frozen: Readonly<WedgeStorageParams> = Object.freeze({ bedLevelM, bedSlope, bottomWidthM, sideSlopeHPerV });

  const area = (d: number): number => (bottomWidthM * d + sideSlopeHPerV * d * d) / bedSlope;
  const storage = (d: number): number => (bottomWidthM * d * d * 0.5 + sideSlopeHPerV * d * d * d / 3) / bedSlope;

  const depthOf = (name: string, levelM: number): number => {
    finiteNumber(name, levelM, -1e4, 1e6);
    return Math.max(0, levelM - bedLevelM);
  };

  return Object.freeze({
    params: frozen,
    areaAtLevel(levelM: number): number {
      return area(depthOf('levelM', levelM));
    },
    storageAtLevel(levelM: number): number {
      return storage(depthOf('levelM', levelM));
    },
    lengthAtLevel(levelM: number): number {
      return depthOf('levelM', levelM) / bedSlope;
    },
    levelForStorage(volumeM3: number): number {
      finiteNumber('volumeM3', volumeM3, 0, 1e15);
      if (volumeM3 === 0) return bedLevelM;
      // 解 z·D³/3 + w₀·D²/2 = S₀·V（D > 0）。左端单调递增且凸 → 牛顿法从纯 V 形解
      //（略偏大，因 w₀ 项使同体积水位更低）出发必收敛；步长过跳则二分。
      const target = bedSlope * volumeM3;
      const z3 = sideSlopeHPerV / 3;
      const w2 = bottomWidthM * 0.5;
      let d = Math.cbrt(volumeM3 * 3 * bedSlope / sideSlopeHPerV);
      let lo = 0;
      let hi = Number.POSITIVE_INFINITY;
      for (let i = 0; i < 200; i++) {
        const f = z3 * d * d * d + w2 * d * d - target;
        if (f > 0) hi = d; else lo = d;
        if (Math.abs(f) <= 1e-15 * target) break;
        const fp = 3 * z3 * d * d + 2 * w2 * d;
        let next = fp > 0 ? d - f / fp : Number.NaN;
        if (!(next > 0) || (f > 0 && next < lo * 0.5) || (f < 0 && next > hi)) {
          // 牛顿步越界或方向错 → 二分
          next = Number.isFinite(hi) ? 0.5 * (lo + hi) : d * 2;
        }
        const done = Math.abs(next - d) <= 1e-13 * Math.max(1, d);
        d = next;
        if (done) break;
      }
      return bedLevelM + d;
    },
    table(maxLevelM: number, stepM: number): WedgeStorageTable {
      finiteNumber('maxLevelM', maxLevelM, bedLevelM, 1e6);
      finiteNumber('stepM', stepM, 1e-6, 1e5, false);
      const n = Math.max(1, Math.ceil((maxLevelM - bedLevelM) / stepM) + 1);
      if (n > MAX_POINTS) throw new RangeError(`BarrierLake: table 点数 ${n} 超过上限 ${MAX_POINTS}（stepM 太小）`);
      const levelM = new Float64Array(new ArrayBuffer(n * 8));
      const areaM2 = new Float64Array(new ArrayBuffer(n * 8));
      const storageM3 = new Float64Array(new ArrayBuffer(n * 8));
      const lengthM = new Float64Array(new ArrayBuffer(n * 8));
      for (let i = 0; i < n; i++) {
        const d = Math.min(i * stepM, maxLevelM - bedLevelM);
        levelM[i] = bedLevelM + d;
        areaM2[i] = area(d);
        storageM3[i] = storage(d);
        lengthM[i] = d / bedSlope;
      }
      return { levelM, areaM2, storageM3, lengthM, stepM };
    },
  });
}

// ── 水位上涨曲线 ───────────────────────────────────────────────────────────────

/** {@link riseCurve} 选项。 */
export interface RiseCurveOptions {
  /** 初始水位（m，须 ≥ 河床高程）。缺省 = 河床高程（空库）。 */
  initialLevelM?: number;
  /** 封顶水位（m，须 > 初始水位）：库满 / 漫顶高程，到达后水位不再上涨。缺省不封顶。 */
  maxLevelM?: number;
}

/** 时间序列共用的等长数组组。 */
export interface TimeSeries {
  /** 时间（s，从 t0 起）。 */
  tS: Float64Array<ArrayBuffer>;
  /** 名义步长（s）；末点不足一步时为短步（tS[k+1] − tS[k] 为实际步长）。 */
  stepS: number;
}

/** {@link riseCurve} 结果。 */
export interface RiseCurve extends TimeSeries {
  levelM: Float64Array<ArrayBuffer>;
  storageM3: Float64Array<ArrayBuffer>;
  areaM2: Float64Array<ArrayBuffer>;
  inflowM3s: Float64Array<ArrayBuffer>;
  initialLevelM: number;
  maxLevelM: number | null;
  /** 首次到达 `maxLevelM` 的时刻（s，相对 t0）；未给定或未达到 = null。 */
  timeToMaxLevelS: number | null;
  /** 到达封顶水位后多出的「溢流」体积（m³；未封顶 = 0）。 */
  spilledVolumeM3: number;
}

/** 采样时刻：t0, t0 + step, …, t1（末点不足一步用短步）。 */
function sampleTimes(t0: number, t1: number, stepS: number, nameT0: string, nameT1: string, nameStep: string): Float64Array<ArrayBuffer> {
  const a = finiteNumber(nameT0, t0, -1e9, 1e9);
  const b = finiteNumber(nameT1, t1, -1e9, 1e9);
  const s = finiteNumber(nameStep, stepS, 1e-9, 1e9, false);
  if (b <= a) throw new RangeError(`BarrierLake: ${nameT1} 须大于 ${nameT0}，收到 ${b} ≤ ${a}`);
  const n = Math.ceil((b - a) / s - 1e-12) + 1;
  if (n > MAX_POINTS) throw new RangeError(`BarrierLake: 采样点数 ${n} 超过上限 ${MAX_POINTS}（步长太小或时段太长）`);
  const t = new Float64Array(new ArrayBuffer(n * 8));
  for (let i = 0; i < n; i++) t[i] = i === n - 1 ? b : a + i * s;
  // 保证严格递增（浮点下 a + i·s 极端情况可能与前一点重合）
  for (let i = 1; i < n; i++) if (!(t[i] > t[i - 1])) t[i] = t[i - 1] + 1e-9;
  return t;
}

/**
 * 水位上涨曲线：dV/dt = Q_in(t)（无出流），梯形积分；`options.maxLevelM` 封顶。
 * @param inflow 入流过程线（常数或分段线性）
 * @param storage 库容曲线
 * @param t0 起始时刻（s）
 * @param t1 结束时刻（s，> t0）
 * @param stepS 步长（s，> 0）
 */
export function riseCurve(
  inflow: Hydrograph,
  storage: WedgeStorage,
  t0: number,
  t1: number,
  stepS: number,
  options?: RiseCurveOptions,
): RiseCurve {
  validateHydrograph('inflow', inflow);
  if (!storage || typeof storage.levelForStorage !== 'function') throw new TypeError('BarrierLake: storage 须为 triangularWedgeStorage 的返回值');
  const t = sampleTimes(t0, t1, stepS, 't0', 't1', 'stepS');
  const bed = storage.params.bedLevelM;
  const initialLevelM = finiteNumber('options.initialLevelM', options?.initialLevelM ?? bed, bed, 1e6);
  const maxLevelRaw = options?.maxLevelM;
  const maxLevelM = maxLevelRaw === undefined || maxLevelRaw === null ? null : finiteNumber('options.maxLevelM', maxLevelRaw, initialLevelM, 1e6, false);
  const vMax = maxLevelM === null ? Number.POSITIVE_INFINITY : storage.storageAtLevel(maxLevelM);
  const n = t.length;
  const levelM = new Float64Array(new ArrayBuffer(n * 8));
  const storageM3 = new Float64Array(new ArrayBuffer(n * 8));
  const areaM2 = new Float64Array(new ArrayBuffer(n * 8));
  const inflowM3s = new Float64Array(new ArrayBuffer(n * 8));
  let v = storage.storageAtLevel(initialLevelM);
  let timeToMax: number | null = null;
  let spilled = 0;
  for (let k = 0; k < n; k++) {
    const q = hydrographAt(inflow, t[k]);
    inflowM3s[k] = q;
    if (k > 0) {
      const dt = t[k] - t[k - 1];
      const vNext = v + 0.5 * (inflowM3s[k - 1] + q) * dt;
      if (vNext > vMax) {
        if (timeToMax === null && vNext > v) {
          timeToMax = t[k - 1] - t[0] + dt * (vMax - v) / (vNext - v);
        }
        spilled += vNext - vMax;
        v = vMax;
      } else {
        v = vNext;
      }
    }
    storageM3[k] = v;
    levelM[k] = v >= vMax && maxLevelM !== null ? maxLevelM : storage.levelForStorage(v);
    areaM2[k] = storage.areaAtLevel(levelM[k]);
  }
  return { tS: t, stepS, levelM, storageM3, areaM2, inflowM3s, initialLevelM, maxLevelM, timeToMaxLevelS: timeToMax, spilledVolumeM3: spilled };
}

// ── 溃口出流 ───────────────────────────────────────────────────────────────────

/** 溃口发展选项（全部可选）。 */
export interface BreachGrowthOptions {
  /** 溃口宽度线性增长到终宽的历时（s，≥ 0）。0 / 缺省 = 瞬时达到终宽。 */
  formationTimeS?: number;
  /** 初始溃口宽（m，≥ 0，≤ 终宽）。缺省 0。 */
  initialWidthM?: number;
  /** 宽顶堰流量系数（m^{1/2}/s，> 0）。缺省 {@link BROAD_CRESTED_WEIR_COEFFICIENT}。 */
  coefficient?: number;
}

/** 溃口参数（{@link routeBreach} 用）：溃口底高程与终宽必填，发展选项可选。 */
export interface BreachParams extends BreachGrowthOptions {
  /** 溃口底高程（m）。 */
  crestLevelM: number;
  /** 溃口终宽（m，> 0）。 */
  finalWidthM: number;
}

/** 补齐缺省后的溃口参数（{@link BreachRouting.breach}）。 */
export interface ResolvedBreachParams extends Required<BreachGrowthOptions> {
  crestLevelM: number;
  finalWidthM: number;
}

function resolveBreachOptions(options?: BreachGrowthOptions): Required<BreachGrowthOptions> {
  const o = options ?? {};
  return {
    formationTimeS: finiteNumber('options.formationTimeS', o.formationTimeS ?? 0, 0, 1e9),
    initialWidthM: finiteNumber('options.initialWidthM', o.initialWidthM ?? 0, 0, 1e6),
    coefficient: finiteNumber('options.coefficient', o.coefficient ?? BROAD_CRESTED_WEIR_COEFFICIENT, 1e-9, 10, false),
  };
}

/** 溃口宽度 b(t)（线性增长，t < 0 按 0 计）。 */
export function breachWidthAt(breachWidthM: number, tS: number, options?: BreachGrowthOptions): number {
  const width = finiteNumber('breachWidthM', breachWidthM, 0, 1e6);
  const t = finiteNumber('tS', tS, 0, 1e9);
  const o = resolveBreachOptions(options);
  if (o.initialWidthM > width) throw new RangeError(`BarrierLake: options.initialWidthM ${o.initialWidthM} 须 ≤ 溃口宽 ${width}`);
  if (o.formationTimeS <= 0) return width;
  const s = Math.min(1, t / o.formationTimeS);
  return o.initialWidthM + (width - o.initialWidthM) * s;
}

/**
 * 宽顶堰溃口出流 Q = C·b(t)·H^{3/2}（m³/s；H = max(0, 水位 − 溃口底高程)，b(t) 见 {@link breachWidthAt}）。
 * 自由出流，不计下游淹没。
 * @param levelM 湖水位（m）
 * @param breachCrestM 溃口底高程（m）
 * @param breachWidthM 溃口终宽（m）
 * @param tS 自溃口开始发展起的时间（s）
 */
export function breachOutflow(levelM: number, breachCrestM: number, breachWidthM: number, tS: number, options?: BreachGrowthOptions): number {
  const level = finiteNumber('levelM', levelM, -1e4, 1e6);
  finiteNumber('breachCrestM', breachCrestM, -1e4, 1e6);
  const head = level - breachCrestM;
  if (head <= 0) return 0;
  const o = resolveBreachOptions(options);
  return o.coefficient * breachWidthAt(breachWidthM, tS, o) * Math.pow(head, 1.5);
}

// ── 溃坝调洪 ───────────────────────────────────────────────────────────────────

/** {@link routeBreach} 结果：库水位 / 库容 / 出流过程线等。 */
export interface BreachRouting extends TimeSeries {
  levelM: Float64Array<ArrayBuffer>;
  storageM3: Float64Array<ArrayBuffer>;
  areaM2: Float64Array<ArrayBuffer>;
  inflowM3s: Float64Array<ArrayBuffer>;
  outflowM3s: Float64Array<ArrayBuffer>;
  breachWidthM: Float64Array<ArrayBuffer>;
  /** 起始水位（m）。 */
  initialLevelM: number;
  /** 溃口参数（已补缺省）。 */
  breach: Readonly<ResolvedBreachParams>;
  /** 出流峰值（m³/s）。 */
  peakOutflowM3s: number;
  /** 峰值出现时刻（s，相对 0）。 */
  timeToPeakS: number;
  /** 累计出流体积（m³，记录序列的梯形积分）。 */
  outflowVolumeM3: number;
  /** 累计入流体积（m³，记录序列的梯形积分）。 */
  inflowVolumeM3: number;
  /** 起始 / 结束库容（m³）。 */
  initialStorageM3: number;
  finalStorageM3: number;
  /** 水量平衡残差（m³）：V_end − V₀ − ∫Q_in + ∫Q_out（应为 0，供校验）。 */
  massBalanceResidualM3: number;
}

/**
 * 溃坝调洪：dV/dt = Q_in(t) − Q_breach(V, t)，定步长四阶 Runge–Kutta（时间从 0 起）。
 * @param inflow 入流过程线
 * @param storage 库容曲线
 * @param breach 溃口参数
 * @param initialLevelM 起始水位（m，通常 = 坝顶 / 漫顶高程）
 * @param durationS 模拟时长（s，> 0）
 * @param stepS 步长（s，> 0；缺省 2）
 */
export function routeBreach(
  inflow: Hydrograph,
  storage: WedgeStorage,
  breach: BreachParams,
  initialLevelM: number,
  durationS: number,
  stepS = 2,
): BreachRouting {
  validateHydrograph('inflow', inflow);
  if (!storage || typeof storage.levelForStorage !== 'function') throw new TypeError('BarrierLake: storage 须为 triangularWedgeStorage 的返回值');
  if (!breach || typeof breach !== 'object') throw new TypeError('BarrierLake: breach 不能为空');
  const crestLevelM = finiteNumber('breach.crestLevelM', breach.crestLevelM, -1e4, 1e6);
  const finalWidthM = finiteNumber('breach.finalWidthM', breach.finalWidthM, 1e-6, 1e6, false);
  const growth = resolveBreachOptions(breach);
  if (growth.initialWidthM > finalWidthM) throw new RangeError(`BarrierLake: breach.initialWidthM ${growth.initialWidthM} 须 ≤ finalWidthM ${finalWidthM}`);
  const frozen: Readonly<ResolvedBreachParams> = Object.freeze({ crestLevelM, finalWidthM, ...growth });
  const level0 = finiteNumber('initialLevelM', initialLevelM, storage.params.bedLevelM, 1e6);
  const duration = finiteNumber('durationS', durationS, 1e-9, 1e9, false);
  const t = sampleTimes(0, duration, stepS, 'durationS', 'durationS + 步长', 'stepS');
  const n = t.length;
  const levelM = new Float64Array(new ArrayBuffer(n * 8));
  const storageM3 = new Float64Array(new ArrayBuffer(n * 8));
  const areaM2 = new Float64Array(new ArrayBuffer(n * 8));
  const inflowM3s = new Float64Array(new ArrayBuffer(n * 8));
  const outflowM3s = new Float64Array(new ArrayBuffer(n * 8));
  const breachWidthM = new Float64Array(new ArrayBuffer(n * 8));
  const vFloor = Math.min(storage.storageAtLevel(crestLevelM), storage.storageAtLevel(level0));
  const dVdt = (v: number, time: number): number => {
    const level = storage.levelForStorage(Math.max(v, vFloor));
    return hydrographAt(inflow, time) - breachOutflow(level, crestLevelM, finalWidthM, time, growth);
  };
  let v = storage.storageAtLevel(level0);
  const v0 = v;
  let peak = 0;
  let tPeak = 0;
  for (let k = 0; k < n; k++) {
    const time = t[k];
    const level = storage.levelForStorage(v);
    const qOut = breachOutflow(level, crestLevelM, finalWidthM, time, growth);
    levelM[k] = level;
    storageM3[k] = v;
    areaM2[k] = storage.areaAtLevel(level);
    inflowM3s[k] = hydrographAt(inflow, time);
    outflowM3s[k] = qOut;
    breachWidthM[k] = breachWidthAt(finalWidthM, time, growth);
    if (qOut > peak) { peak = qOut; tPeak = time; }
    if (k === n - 1) break;
    const h = t[k + 1] - time;
    const k1 = dVdt(v, time);
    const k2 = dVdt(v + 0.5 * h * k1, time + 0.5 * h);
    const k3 = dVdt(v + 0.5 * h * k2, time + 0.5 * h);
    const k4 = dVdt(v + h * k3, time + h);
    v = v + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
    if (v < vFloor) v = vFloor; // 溃口底以上水量放完后出流为 0；大步长 RK 中间级的微小下冲钳回
  }
  let outVol = 0;
  let inVol = 0;
  for (let k = 1; k < n; k++) {
    const dt = t[k] - t[k - 1];
    outVol += 0.5 * (outflowM3s[k - 1] + outflowM3s[k]) * dt;
    inVol += 0.5 * (inflowM3s[k - 1] + inflowM3s[k]) * dt;
  }
  return {
    tS: t, stepS, levelM, storageM3, areaM2, inflowM3s, outflowM3s, breachWidthM,
    initialLevelM: level0, breach: frozen, peakOutflowM3s: peak, timeToPeakS: tPeak,
    outflowVolumeM3: outVol, inflowVolumeM3: inVol, initialStorageM3: v0, finalStorageM3: v,
    massBalanceResidualM3: v - v0 - inVol + outVol,
  };
}

// ── 过程线拟合（供 GPU uniform 的 ≤ N 折点） ───────────────────────────────────

/**
 * 从稠密过程线里选 ≤ `maxPoints` 个折点做分段线性拟合：固定保留首点、峰值点、末点，其余按
 * 「累计体积等分位」取点（拟合曲线下的面积近似原曲线）。时间保持升序；`maxPoints` ≥ 点数时原样返回。
 */
export function fitHydrographBreakpoints(tS: ArrayLike<number>, qM3s: ArrayLike<number>, maxPoints: number): HydrographPoints {
  if (!tS || !qM3s) throw new TypeError('BarrierLake: tS / qM3s 不能为空');
  if (tS.length !== qM3s.length || tS.length === 0) throw new RangeError(`BarrierLake: tS 与 qM3s 须等长且非空，收到 ${tS.length} / ${qM3s.length}`);
  if (!Number.isInteger(maxPoints) || maxPoints < 2) throw new RangeError(`BarrierLake: maxPoints 须为 ≥ 2 的整数，收到 ${maxPoints}`);
  const n = tS.length;
  const cum = new Float64Array(new ArrayBuffer((n + 1) * 8));
  let iPeak = 0;
  for (let i = 0; i < n; i++) {
    const t = finiteNumber(`tS[${i}]`, tS[i], 0, 1e12);
    const q = finiteNumber(`qM3s[${i}]`, qM3s[i], 0, 1e9);
    if (i > 0) {
      const dt = t - tS[i - 1];
      if (dt < 0) throw new RangeError(`BarrierLake: tS 须非降，第 ${i} 项 ${t} < ${tS[i - 1]}`);
      cum[i + 1] = cum[i] + 0.5 * (qM3s[i - 1] + q) * dt;
    }
    if (q > qM3s[iPeak]) iPeak = i;
  }
  const points: HydrographPoints = [];
  if (n <= maxPoints) {
    for (let i = 0; i < n; i++) points.push([tS[i], qM3s[i]]);
    return points;
  }
  const chosen = new Set<number>([0, iPeak, n - 1]);
  const total = cum[n];
  const slots = maxPoints - chosen.size;
  // 其余名额按体积等分位取（分位点落在哪个采样区间就取该区间的右端点）
  for (let m = 1; m <= slots; m++) {
    const target = (total * m) / (slots + 1);
    let i = 1;
    while (i < n - 1 && cum[i] < target) i++;
    chosen.add(Math.min(i, n - 2));
  }
  // 名额仍不满（分位撞车）→ 在最大时间间隔里插点
  while (chosen.size < maxPoints) {
    const sorted = Array.from(chosen).sort((a, b) => a - b);
    let bestGap = -1;
    let bestAt = -1;
    for (let k = 1; k < sorted.length; k++) {
      const gap = sorted[k] - sorted[k - 1];
      if (gap > bestGap) { bestGap = gap; bestAt = Math.floor((sorted[k] + sorted[k - 1]) / 2); }
    }
    if (bestAt <= 0 || chosen.has(bestAt)) break;
    chosen.add(bestAt);
  }
  for (const i of Array.from(chosen).sort((a, b) => a - b)) points.push([tS[i], qM3s[i]]);
  return points;
}

/** 分段线性过程线的积分（梯形；`points` 须时间非降）。 */
export function hydrographVolume(points: ReadonlyArray<readonly [number, number]>): number {
  if (!Array.isArray(points) || points.length === 0) throw new TypeError('BarrierLake: points 须为非空数组');
  let v = 0;
  for (let i = 1; i < points.length; i++) {
    const [t0, q0] = points[i - 1];
    const [t1, q1] = points[i];
    if (!(t1 >= t0)) throw new RangeError(`BarrierLake: points 的时间须非降，第 ${i} 项 ${t1} < ${t0}`);
    v += 0.5 * (q0 + q1) * (t1 - t0);
  }
  return v;
}

/** 时间序列线性插值取值（两端之外取端值）。 */
export function sampleSeries(tS: ArrayLike<number>, values: ArrayLike<number>, t: number): number {
  if (!tS || !values || tS.length === 0 || tS.length !== values.length) {
    throw new RangeError(`BarrierLake: tS / values 须等长且非空，收到 ${tS?.length} / ${values?.length}`);
  }
  const time = finiteNumber('t', t, -1e12, 1e12);
  const n = tS.length;
  if (time <= tS[0]) return values[0];
  if (time >= tS[n - 1]) return values[n - 1];
  // 二分找区间
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (tS[mid] <= time) lo = mid; else hi = mid;
  }
  const t0 = tS[lo];
  const t1 = tS[hi];
  const f = t1 > t0 ? (time - t0) / (t1 - t0) : 0;
  return values[lo] + (values[hi] - values[lo]) * f;
}

export default {
  BROAD_CRESTED_WEIR_COEFFICIENT,
  STANDARD_GRAVITY,
  triangularWedgeStorage,
  riseCurve,
  breachOutflow,
  breachWidthAt,
  routeBreach,
  fitHydrographBreakpoints,
  hydrographVolume,
  sampleSeries,
  validateHydrograph,
};
