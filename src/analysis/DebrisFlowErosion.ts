import {
  DEBRIS_FLOW_CFL_WGSL,
  DEBRIS_FLOW_FLUX_WGSL,
  DEBRIS_FLOW_MAX_HYDRO_POINTS,
  DEBRIS_FLOW_UNIFORM_BYTES,
  DEBRIS_FLOW_UNIFORM_VECS,
  DEBRIS_FLOW_UPDATE_WGSL,
} from '../shaders/DebrisFlowShader';
import type { Context } from '../renderer/Context';

/**
 * DebrisFlowErosion —— 二维深度平均浅水（局部惯性近似）+ 泥沙侵蚀/淤积的确定性 CPU 参考实现，
 * 以及逐式对应的 WebGPU compute 封装 {@link DebrisFlowGpu}。模型公式、量纲与出处见
 * `src/shaders/DebrisFlowShader.ts` 文件头；CPU 与 GPU 逐项一致（同一状态各跑 N 步，h / z 最大
 * 绝对差 ≤ 1e-3，见页面探针 `window.__debris.parity(n)` 与 spec）。
 *
 * 状态约定（与 GPU storage buffer 同布局，行 0 = 南，idx = y·nx + x，每格 4 个 f32）：
 *   flow = [h 流深 m, hu 东面单宽流量 m²/s, hv 北面单宽流量 m²/s, C 体积浓度]
 *   bed  = [z 床面高程 m, dz 累计侵蚀深度 m（正=侵蚀，负=淤积）, slopeTan 床面最陡下降坡降, wet 是否湿润]
 *
 * 单位：长度 m、时间 s；`hu/hv` 存在本格的 +x / +y 面上（正 = 向东 / 向北）。
 */

/** 源项：无 / 均匀降雨 / 上游溃口入流过程线。 */
export type DebrisFlowSource =
  | { kind: 'none' }
  /** 均匀降雨（mm/h），全域。 */
  | { kind: 'rain'; rateMmH: number }
  /**
   * 入流窗：行 `y`（格索引）上列区间 [x0, x1]（闭区间，格索引）的格加源；`qM2s` 为单宽流量（m²/s），
   * 常数或分段线性过程线 `[时间 s, 单宽流量 m²/s]`（两端之外取端值）。
   */
  | { kind: 'inflow'; x0: number; x1: number; y: number; qM2s: number | ReadonlyArray<readonly [number, number]> };

/** {@link createDebrisFlow} 的选项（全部可选，带缺省值；非法值抛 RangeError / TypeError）。 */
export interface DebrisFlowOptions {
  /** 步长上限（s）。缺省 0.5；实际步长再受 CFL 限制。 */
  dtMax?: number;
  /** CFL 系数（dt·(V + g·dt·S) = cfl·dx）。缺省 0.5，须 ∈ (0, 0.7]。 */
  cfl?: number;
  /** 重力加速度（m/s²）。缺省 9.81。 */
  gravity?: number;
  /** 通量 θ 加权（分子 θ·q^t + (1−θ)·q^{t−dt}）。缺省 0.7，须 ∈ [0.5, 1]。 */
  theta?: number;
  /** Manning 糙率 n（s/m^{1/3}）。缺省 0.05；0 = 无摩擦。 */
  manningN?: number;
  /** 干格阈值（m）。缺省 1e-3。 */
  hDry?: number;
  /** 泥沙体积浓度上限 Cmax。缺省 0.6，须 ∈ (0, 1]。 */
  cMax?: number;
  /** 平衡浓度式的 tanθ_w（水下内摩擦角正切，坡度低于它不侵蚀只淤积）。缺省 tan 5°。 */
  tanThetaW?: number;
  /** 平衡浓度式的 tanθ_d（C∞ 达到 1 的坡度正切）。缺省 tan 25°，须 > tanThetaW。 */
  tanThetaD?: number;
  /** 侵蚀系数 K（乘在松弛率上）。缺省 1，须 ≥ 0。 */
  erosionK?: number;
  /** 侵蚀 / 淤积特征长度 L（m）。缺省 400，须 > 0。 */
  erosionL?: number;
  /** 流速上限（m/s，限制单宽流量 |q| ≤ h_f·uMax）。缺省 15，须 > 0。 */
  maxVelocity?: number;
  /** 边界：`wall` 四周固壁 / `open` 四周零梯度开边界。缺省 `wall`。 */
  boundary?: 'wall' | 'open';
  /** 源项。缺省无。 */
  source?: DebrisFlowSource;
  /** 初始流深（m）：(ix, iy, z) => h，须 ≥ 0。缺省全干。 */
  initialDepthAt?: (ix: number, iy: number, z: number) => number;
  /** 初始体积浓度。缺省 0，须 ∈ [0, Cmax]。 */
  initialConcentration?: number;
}

/** 校验后的选项（全部必填）。 */
export interface DebrisFlowResolvedOptions extends Required<DebrisFlowOptions> {
  boundary: 'wall' | 'open';
}

/** CPU 参考状态。`flow`/`flowPrev`/`flowMid`/`bed`/`bedNext` 与 GPU 的五个 storage buffer 同布局。 */
export interface DebrisFlowState {
  readonly nx: number;
  readonly ny: number;
  readonly cellSizeM: number;
  /** 当前时刻 t 的 [h, hu, hv, C]，长度 4·nx·ny。CPU 参考用 f64 存状态（守恒量到 1e-12；GPU 为 f32）。 */
  flow: Float64Array<ArrayBuffer>;
  /** 上一时刻 t−dt 的同一布局（θ 项用）。 */
  flowPrev: Float64Array<ArrayBuffer>;
  /** 本步中间量 [h, qE, qN, C]。 */
  flowMid: Float64Array<ArrayBuffer>;
  /** 当前床面 [z, dz, slopeTan, wet]。 */
  bed: Float64Array<ArrayBuffer>;
  /** 床面写入目标（与 bed 轮转）。 */
  bedNext: Float64Array<ArrayBuffer>;
  /** 初始床面高程（n 个，供导出 / 对比；GPU 侧同值的静态 buffer 用来按 z = z0 − dz 重算 z）。 */
  bed0: Float64Array<ArrayBuffer>;
  options: DebrisFlowResolvedOptions;
  /** 模拟时间（s）。 */
  time: number;
  /** 已推进步数。 */
  step: number;
  /** 最近一步的实际步长（s），未步进 = 0。 */
  lastDt: number;
}

/** 一步的结果与诊断量。 */
export interface DebrisFlowStepInfo {
  step: number;
  /** 本步实际步长（s）。 */
  dt: number;
  /** 调用方请求的步长（s）；未请求 = null。 */
  dtRequested: number | null;
  /** 是否因 CFL 把请求步长压小。 */
  clamped: boolean;
  time: number;
  /** 最大流深（m）。 */
  maxDepth: number;
  /** 湿润格数（h ≥ hDry）。 */
  wetCells: number;
  /** 本步侵蚀体积（m³，Σ 正的 Δ(hC)·dx²）。 */
  erodedVolume: number;
  /** 本步淤积体积（m³，Σ 负的 Δ(hC)·dx² 的绝对值）。 */
  depositedVolume: number;
  /** 本步源项注入体积（m³）。 */
  inflowVolume: number;
  /** 本步经边界的净流入体积（m³，负 = 净流出）。 */
  boundaryVolume: number;
  /** CFL 诊断：dt·V/dx（V = max(|u|,|v|) + √(g·h) 的全场最大值，加速项前）。 */
  courant: number;
}

/** {@link readback} / {@link DebrisFlowGpu.readback} 的快照（各量按格平铺，长度 nx·ny）。 */
export interface DebrisFlowSnapshot {
  nx: number;
  ny: number;
  cellSizeM: number;
  h: Float32Array<ArrayBuffer>;
  hu: Float32Array<ArrayBuffer>;
  hv: Float32Array<ArrayBuffer>;
  c: Float32Array<ArrayBuffer>;
  z: Float32Array<ArrayBuffer>;
  dz: Float32Array<ArrayBuffer>;
  slopeTan: Float32Array<ArrayBuffer>;
  wet: Uint8Array<ArrayBuffer>;
  step: number;
  time: number;
  /** 最近一步的 dt（GPU 侧由 cs_cfl 写入；CPU 侧同 info.dt，未步进 = 0）。 */
  lastDt: number;
}

/** 缺省选项。 */
export const DEBRIS_FLOW_DEFAULTS: Readonly<DebrisFlowResolvedOptions> = Object.freeze<DebrisFlowResolvedOptions>({
  dtMax: 0.5,
  cfl: 0.5,
  gravity: 9.81,
  theta: 0.7,
  manningN: 0.05,
  hDry: 1e-3,
  cMax: 0.6,
  tanThetaW: Math.tan((5 * Math.PI) / 180),
  tanThetaD: Math.tan((25 * Math.PI) / 180),
  erosionK: 1,
  erosionL: 400,
  maxVelocity: 15,
  boundary: 'wall',
  source: { kind: 'none' },
  initialDepthAt: () => 0,
  initialConcentration: 0,
});

function finite(name: string, v: number, min: number, max: number, minInclusive = true, maxInclusive = true): number {
  if (typeof v !== 'number') throw new TypeError(`DebrisFlow: ${name} 须为数字，收到 ${typeof v}`);
  if (!Number.isFinite(v)) throw new RangeError(`DebrisFlow: ${name} 须为有限数，收到 ${v}`);
  if ((minInclusive ? v < min : v <= min) || (maxInclusive ? v > max : v >= max)) {
    throw new RangeError(`DebrisFlow: ${name} 须在 [${min}, ${max}] 内，收到 ${v}`);
  }
  return v;
}

function resolveOptions(options?: DebrisFlowOptions): DebrisFlowResolvedOptions {
  if (options !== undefined && (options === null || typeof options !== 'object')) {
    throw new TypeError('DebrisFlow: options 须为对象');
  }
  const o = options ?? {};
  const r: DebrisFlowResolvedOptions = {
    ...DEBRIS_FLOW_DEFAULTS,
    dtMax: finite('dtMax', o.dtMax ?? DEBRIS_FLOW_DEFAULTS.dtMax, 1e-3, 60),
    cfl: finite('cfl', o.cfl ?? DEBRIS_FLOW_DEFAULTS.cfl, 0, 0.7, false, true),
    gravity: finite('gravity', o.gravity ?? DEBRIS_FLOW_DEFAULTS.gravity, 0.1, 100),
    theta: finite('theta', o.theta ?? DEBRIS_FLOW_DEFAULTS.theta, 0.5, 1),
    manningN: finite('manningN', o.manningN ?? DEBRIS_FLOW_DEFAULTS.manningN, 0, 1),
    hDry: finite('hDry', o.hDry ?? DEBRIS_FLOW_DEFAULTS.hDry, 1e-6, 1),
    cMax: finite('cMax', o.cMax ?? DEBRIS_FLOW_DEFAULTS.cMax, 0, 1, false, true),
    tanThetaW: finite('tanThetaW', o.tanThetaW ?? DEBRIS_FLOW_DEFAULTS.tanThetaW, 0, 10),
    tanThetaD: finite('tanThetaD', o.tanThetaD ?? DEBRIS_FLOW_DEFAULTS.tanThetaD, 0, 50),
    erosionK: finite('erosionK', o.erosionK ?? DEBRIS_FLOW_DEFAULTS.erosionK, 0, 1e4),
    erosionL: finite('erosionL', o.erosionL ?? DEBRIS_FLOW_DEFAULTS.erosionL, 0.1, 1e5),
    maxVelocity: finite('maxVelocity', o.maxVelocity ?? DEBRIS_FLOW_DEFAULTS.maxVelocity, 0.1, 200),
    boundary: o.boundary ?? 'wall',
    source: o.source ?? { kind: 'none' },
    initialDepthAt: o.initialDepthAt ?? DEBRIS_FLOW_DEFAULTS.initialDepthAt,
    initialConcentration: finite('initialConcentration', o.initialConcentration ?? 0, 0, 1),
  };
  if (r.tanThetaD <= r.tanThetaW) throw new RangeError(`DebrisFlow: tanThetaD 须 > tanThetaW，收到 ${r.tanThetaD} ≤ ${r.tanThetaW}`);
  if (r.initialConcentration > r.cMax) throw new RangeError(`DebrisFlow: initialConcentration 须 ≤ cMax (${r.cMax})，收到 ${r.initialConcentration}`);
  if (r.boundary !== 'wall' && r.boundary !== 'open') throw new RangeError(`DebrisFlow: boundary 须为 'wall' | 'open'，收到 ${String(r.boundary)}`);
  if (typeof r.initialDepthAt !== 'function') throw new TypeError('DebrisFlow: initialDepthAt 须为函数');
  validateSource(r.source);
  return r;
}

/** 校验源项；非法则抛错（不改任何状态）。 */
export function validateSource(source: DebrisFlowSource): void {
  if (!source || typeof source !== 'object') throw new TypeError('DebrisFlow: source 须为对象');
  if (source.kind === 'none') return;
  if (source.kind === 'rain') {
    finite('source.rateMmH', source.rateMmH, 0, 1e4);
    return;
  }
  if (source.kind === 'inflow') {
    const x0 = finite('source.x0', source.x0, 0, 1e6);
    const x1 = finite('source.x1', source.x1, 0, 1e6);
    if (!Number.isInteger(x0) || !Number.isInteger(x1)) throw new RangeError('DebrisFlow: source.x0 / x1 须为整数格索引');
    if (x1 < x0) throw new RangeError(`DebrisFlow: source.x1 须 ≥ x0，收到 ${x1} < ${x0}`);
    const y = finite('source.y', source.y, 0, 1e6);
    if (!Number.isInteger(y)) throw new RangeError(`DebrisFlow: source.y 须为整数格索引，收到 ${y}`);
    const q = source.qM2s;
    if (typeof q === 'number') {
      finite('source.qM2s', q, 0, 1e6);
      return;
    }
    if (!Array.isArray(q) || q.length === 0) throw new TypeError('DebrisFlow: source.qM2s 须为数字或非空的 [t, q] 数组');
    if (q.length > DEBRIS_FLOW_MAX_HYDRO_POINTS) {
      throw new RangeError(`DebrisFlow: source.qM2s 最多 ${DEBRIS_FLOW_MAX_HYDRO_POINTS} 个折点（GPU uniform 容量），收到 ${q.length}`);
    }
    let prevT = -Infinity;
    q.forEach((pt, i) => {
      if (!Array.isArray(pt) || pt.length !== 2) throw new TypeError(`DebrisFlow: source.qM2s[${i}] 须为 [t 秒, q m²/s]`);
      const t = finite(`source.qM2s[${i}][0]`, pt[0], 0, 1e9);
      finite(`source.qM2s[${i}][1]`, pt[1], 0, 1e6);
      if (t < prevT) throw new RangeError(`DebrisFlow: source.qM2s 的时间须非降，第 ${i} 项 ${t} < ${prevT}`);
      prevT = t;
    });
    return;
  }
  throw new RangeError(`DebrisFlow: source.kind 须为 'none' | 'rain' | 'inflow'，收到 ${String((source as { kind: unknown }).kind)}`);
}

/** 过程线取值：分段线性，两端之外取端值（`[t, q]` 数组已校验）。 */
export function hydrographValue(q: number | ReadonlyArray<readonly [number, number]>, t: number): number {
  if (typeof q === 'number') return q;
  if (t <= q[0][0]) return q[0][1];
  for (let i = 1; i < q.length; i++) {
    if (t <= q[i][0]) {
      const [t0, q0] = q[i - 1];
      const [t1, q1] = q[i];
      return t1 > t0 ? q0 + ((q1 - q0) * (t - t0)) / (t1 - t0) : q1;
    }
  }
  return q[q.length - 1][1];
}

/** 源项在时刻 t 的深度率（m/s）：降雨 = rate/3.6e6；入流 = q/dx（过宽 dx 的面注入一个格）。 */
export function sourceDepthRate(source: DebrisFlowSource, t: number, dx: number): number {
  if (source.kind === 'rain') return source.rateMmH / 3.6e6;
  if (source.kind === 'inflow') return hydrographValue(source.qM2s, t) / dx;
  return 0;
}

/** 本步源强写入 uniform 的位置与量（供 GPU 与 CPU 共用）。 */
export function inflowWindow(source: DebrisFlowSource): { kind: number; x0: number; x1: number; y: number } {
  if (source.kind === 'rain') return { kind: 2, x0: 0, x1: 0, y: 0 };
  if (source.kind === 'inflow') return { kind: 1, x0: source.x0, x1: source.x1, y: source.y };
  return { kind: 0, x0: 0, x1: 0, y: 0 };
}

/** 床面最陡下降坡降 max(0, max 四邻 (z − z_邻)/dx)（与 WGSL cs_update 同式），写入 `out`（长度 n）。 */
export function computeSlopeTan(bed: ArrayLike<number>, nx: number, ny: number, dx: number, out: Float64Array): void {
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const i = y * nx + x;
      const z = bed[i * 4];
      const zW = x > 0 ? bed[(i - 1) * 4] : z;
      const zE = x < nx - 1 ? bed[(i + 1) * 4] : z;
      const zS = y > 0 ? bed[(i - nx) * 4] : z;
      const zN = y < ny - 1 ? bed[(i + nx) * 4] : z;
      out[i] = Math.max(0, (z - zW) / dx, (z - zE) / dx, (z - zS) / dx, (z - zN) / dx);
    }
  }
}

/**
 * 创建 CPU 参考状态：`dem` 为床面高程（m，行 0 = 南，长度 nx·ny），`cellSizeM` 为方格边长。
 * 入参非法（NaN / 负格距 / 长度不符 / 选项越界）→ RangeError / TypeError，不建任何状态。
 */
export function createDebrisFlow(
  dem: ArrayLike<number>,
  nx: number,
  ny: number,
  cellSizeM: number,
  options?: DebrisFlowOptions,
): DebrisFlowState {
  if (!dem || typeof dem !== 'object') throw new TypeError('createDebrisFlow: dem 不能为空');
  if (!Number.isInteger(nx) || !Number.isInteger(ny) || nx < 2 || ny < 2) {
    throw new RangeError(`createDebrisFlow: nx / ny 须为 ≥ 2 的整数，收到 ${nx} × ${ny}`);
  }
  if (typeof cellSizeM !== 'number' || !Number.isFinite(cellSizeM) || cellSizeM <= 0) {
    throw new RangeError(`createDebrisFlow: cellSizeM 须为 > 0 的有限数（米），收到 ${cellSizeM}`);
  }
  const n = nx * ny;
  if (dem.length < n) throw new RangeError(`createDebrisFlow: dem 至少 ${n} 个值，收到 ${dem.length}`);
  const o = resolveOptions(options);
  if (o.source.kind === 'inflow' && (o.source.x1 >= nx || o.source.y >= ny)) {
    throw new RangeError(`createDebrisFlow: 入流窗 [${o.source.x0}, ${o.source.x1}] × 行 ${o.source.y} 超出网格 ${nx} × ${ny}`);
  }
  const mk = (len: number): Float64Array<ArrayBuffer> => new Float64Array(new ArrayBuffer(len * 8));
  const flow = mk(n * 4);
  const flowPrev = mk(n * 4);
  const bed = mk(n * 4);
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const i = y * nx + x;
      const z = dem[i];
      if (typeof z !== 'number' || !Number.isFinite(z)) {
        throw new RangeError(`createDebrisFlow: dem[${i}] 须为有限数，收到 ${z}`);
      }
      const hRaw = o.initialDepthAt(x, y, z);
      if (typeof hRaw !== 'number' || !Number.isFinite(hRaw) || hRaw < 0) {
        throw new RangeError(`createDebrisFlow: initialDepthAt(${x}, ${y}) 须返回 ≥ 0 的有限数，收到 ${hRaw}`);
      }
      const h = Math.fround(hRaw);
      const c = h >= o.hDry ? o.initialConcentration : 0;
      flow[i * 4] = h; flow[i * 4 + 1] = 0; flow[i * 4 + 2] = 0; flow[i * 4 + 3] = c;
      bed[i * 4] = Math.fround(z); bed[i * 4 + 1] = 0; bed[i * 4 + 3] = h >= o.hDry ? 1 : 0;
    }
  }
  const slope = new Float64Array(n);
  computeSlopeTan(bed, nx, ny, cellSizeM, slope);
  for (let i = 0; i < n; i++) bed[i * 4 + 2] = slope[i];
  flowPrev.set(flow);
  return {
    nx, ny, cellSizeM,
    flow, flowPrev, flowMid: mk(n * 4), bed, bedNext: mk(n * 4),
    bed0: Float64Array.from({ length: n }, (_, i) => bed[i * 4]),
    options: o, time: 0, step: 0, lastDt: 0,
  };
}
/**
 * 推进一步（与 WGSL 三个 dispatch 逐式一致；中间量 f64、落盘 f32）。
 * `dtRequested` 给出时作为步长上限（再受 CFL 压小，见返回值 `clamped`）；缺省用 `options.dtMax`。
 */
export function stepDebrisFlow(state: DebrisFlowState, dtRequested?: number): DebrisFlowStepInfo {
  const o = state.options;
  const { nx, ny, cellSizeM: dx, flow, flowPrev, flowMid, bed, bedNext } = state;
  if (dtRequested !== undefined && (typeof dtRequested !== 'number' || !Number.isFinite(dtRequested) || dtRequested <= 0)) {
    throw new RangeError(`stepDebrisFlow: dt 须为 > 0 的有限数（秒），收到 ${dtRequested}`);
  }
  const n = nx * ny;
  const hDry = o.hDry;
  const g = o.gravity;
  const open = o.boundary === 'open';
  const win = inflowWindow(o.source);

  // ── 入口 1：CFL 归约（V = max(|u|,|v|) + √(g·h) 的全场最大值，S = 湿润格最大坡降）──
  // 载流深度下限：格面流量受「施主四分之一规则」约束 |q| ≤ h·dx/(4·dt)，上一部排空变薄的格残留着旧流量，
  // 直接用 q/h 会得到虚假的巨大速度把 dt 压到下限；用 hEff = max(h, 2·dt_prev·Σ|q|/dx) 还原「载得动该流量的深度」。
  const dtPrev = state.lastDt;
  const carry = (2 * dtPrev) / dx;
  let vMax = 0;
  let sMax = 0;
  for (let i = 0; i < n; i++) {
    const h = flow[i * 4];
    if (h < hDry) continue;
    const x = i % nx;
    const y = (i - x) / nx;
    const huW = x > 0 ? flow[(i - 1) * 4 + 1] : 0;
    const hvS = y > 0 ? flow[(i - nx) * 4 + 2] : 0;
    const huE = flow[i * 4 + 1];
    const hvN = flow[i * 4 + 2];
    const hU = Math.max(h, carry * (Math.abs(huW) + Math.abs(huE)));
    const hV = Math.max(h, carry * (Math.abs(hvS) + Math.abs(hvN)));
    const au = (Math.abs(huW + huE) * 0.5) / hU;
    const av = (Math.abs(hvS + hvN) * 0.5) / hV;
    const v = Math.max(au, av) + Math.sqrt(g * h);
    if (v > vMax) vMax = v;
    const s = bed[i * 4 + 2];
    if (s > sMax) sMax = s;
  }
  const cap = dtRequested ?? o.dtMax;
  let dt = cap;
  const cflDx = o.cfl * dx;
  const a = g * sMax;
  if (a > 1e-9) {
    dt = Math.min(dt, (-vMax + Math.sqrt(vMax * vMax + 4 * a * cflDx)) / (2 * a));
  } else if (vMax > 1e-9) {
    dt = Math.min(dt, cflDx / vMax);
  }
  if (dt < 1e-4) dt = 1e-4;
  const clamped = dt < cap;
  const srcRate = sourceDepthRate(o.source, state.time, dx);

  // ── 入口 2：单元面流量（Bates 2010 式 (11) + θ 加权）──
  const theta = o.theta;
  const n2 = o.manningN * o.manningN;
  const quarterDx = 0.25 * dx / dt;
  const faceFlux = (hL: number, zL: number, hR: number, zR: number, qt: number, qtm1: number): number => {
    if (hL < hDry && hR < hDry) return 0;
    const etaL = zL + hL;
    const etaR = zR + hR;
    const hf = Math.max(etaL, etaR) - Math.max(zL, zR);
    if (hf <= 0) return 0;
    const slope = (etaR - etaL) / dx;
    const fr = 1 + (g * dt * n2 * Math.abs(qt)) / Math.pow(hf, 4 / 3);
    const q = (theta * qt + (1 - theta) * qtm1 - g * hf * dt * slope) / fr;
    const hOut = q >= 0 ? hL : hR;
    const lim = Math.min(hf * o.maxVelocity, quarterDx * hOut);
    return Math.min(lim, Math.max(-lim, q));
  };
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const i4 = (y * nx + x) * 4;
      const h = flow[i4];
      const z = bed[i4];
      // 东 / 北侧域边界：固壁 = 0；开边界 = 透明边界（同一公式重算紧邻内侧面的流量，见 WGSL cs_flux 注释）
      let qE = 0;
      if (x < nx - 1) qE = faceFlux(h, z, flow[i4 + 4], bed[i4 + 4], flow[i4 + 1], flowPrev[i4 + 1]);
      else if (open) qE = faceFlux(flow[i4 - 4], bed[i4 - 4], h, z, flow[i4 - 3], flowPrev[i4 - 3]);
      let qN = 0;
      if (y < ny - 1) qN = faceFlux(h, z, flow[i4 + nx * 4], bed[i4 + nx * 4], flow[i4 + 2], flowPrev[i4 + 2]);
      else if (open) qN = faceFlux(flow[i4 - nx * 4], bed[i4 - nx * 4], h, z, flow[i4 - nx * 4 + 2], flowPrev[i4 - nx * 4 + 2]);
      flowMid[i4] = h; flowMid[i4 + 1] = qE; flowMid[i4 + 2] = qN; flowMid[i4 + 3] = flow[i4 + 3];
    }
  }

  // ── 入口 3：连续方程 / 泥沙上风输运 / 侵蚀淤积 / 床面更新 ──
  const tanW = o.tanThetaW;
  const tanSpan = o.tanThetaD - o.tanThetaW;
  const kScale = (o.erosionK * dt) / Math.max(0.1, o.erosionL);
  let maxDepth = 0;
  let wetCells = 0;
  let eroded = 0;
  let deposited = 0;
  let boundaryFlux = 0; // m³/s，正 = 净流入
  let srcCells = 0;
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const i = y * nx + x;
      const i4 = i * 4;
      const h = flowMid[i4];
      const qE = flowMid[i4 + 1];
      const qN = flowMid[i4 + 2];
      const c = flowMid[i4 + 3];
      const z = bed[i4];
      const qW = x > 0 ? flowMid[i4 - 3] : open ? qE : 0;
      const qS = y > 0 ? flowMid[i4 - nx * 4 + 2] : open ? qN : 0;
      const src = win.kind === 2 || (win.kind === 1 && x >= win.x0 && x <= win.x1 && y === win.y) ? srcRate : 0;
      if (src > 0) srcCells++;
      let hNew = h + dt * ((qW - qE) / dx + (qS - qN) / dx + src);
      if (hNew < 0) hNew = 0;

      const cE = x < nx - 1 ? flowMid[i4 + 7] : c;
      const cN = y < ny - 1 ? flowMid[i4 + nx * 4 + 3] : c;
      const cW = x > 0 ? flowMid[i4 - 1] : c;
      const cS = y > 0 ? flowMid[i4 - nx * 4 + 3] : c;
      const fsE = qE * (qE > 0 ? c : cE);
      const fsW = qW * (qW > 0 ? cW : c);
      const fsN = qN * (qN > 0 ? c : cN);
      const fsS = qS * (qS > 0 ? cS : c);
      let hcAdv = h * c + dt * ((fsW - fsE) / dx + (fsS - fsN) / dx);
      if (hcAdv < 0) hcAdv = 0;

      const zW = x > 0 ? bed[i4 - 4] : z;
      const zE = x < nx - 1 ? bed[i4 + 4] : z;
      const zS = y > 0 ? bed[i4 - nx * 4] : z;
      const zN = y < ny - 1 ? bed[i4 + nx * 4] : z;
      const slopeTan = Math.max(0, (z - zW) / dx, (z - zE) / dx, (z - zS) / dx, (z - zN) / dx);
      const cRaw = (slopeTan - tanW) / tanSpan;
      const cStar = Math.min(o.cMax, Math.max(0, cRaw));

      const hMid = Math.max(hNew, hDry);
      const u = (0.5 * (qW + qE)) / hMid;
      const v = (0.5 * (qS + qN)) / hMid;
      const k = hNew >= hDry ? Math.min(1, kScale * Math.sqrt(u * u + v * v)) : 0;
      const dHc = k * (cStar * hNew - hcAdv);
      const hcNew = hcAdv + dHc;
      const cNew = hNew > 0 ? hcNew / hNew : 0;

      flowPrev[i4] = hNew; flowPrev[i4 + 1] = qE; flowPrev[i4 + 2] = qN; flowPrev[i4 + 3] = cNew;
      bedNext[i4] = z - dHc; bedNext[i4 + 1] = bed[i4 + 1] + dHc; bedNext[i4 + 2] = slopeTan; bedNext[i4 + 3] = hNew >= hDry ? 1 : 0;
      if (hNew >= hDry) wetCells++;
      if (hNew > maxDepth) maxDepth = hNew;
      if (dHc > 0) eroded += dHc; else deposited -= dHc;
      if (x === 0) boundaryFlux += qW * dx;
      if (y === 0) boundaryFlux += qS * dx;
      if (x === nx - 1) boundaryFlux -= qE * dx;
      if (y === ny - 1) boundaryFlux -= qN * dx;
    }
  }
  state.flow = flowPrev;
  state.flowPrev = flow;
  state.bed = bedNext;
  state.bedNext = bed;
  state.time += dt;
  state.step += 1;
  state.lastDt = dt;
  const area = dx * dx;
  return {
    step: state.step,
    dt,
    dtRequested: dtRequested ?? null,
    clamped,
    time: state.time,
    maxDepth,
    wetCells,
    erodedVolume: eroded * area,
    depositedVolume: deposited * area,
    inflowVolume: srcRate * srcCells * area * dt,
    boundaryVolume: boundaryFlux * dt,
    courant: (dt * vMax) / dx,
  };
}

/** 推进 `steps` 步（`dt` 透传给每一步），返回每步的诊断信息。`steps` 须为 ≥ 0 的整数。 */
export function runDebrisFlow(state: DebrisFlowState, steps: number, dt?: number): DebrisFlowStepInfo[] {
  if (!Number.isInteger(steps) || steps < 0) throw new RangeError(`runDebrisFlow: steps 须为 ≥ 0 的整数，收到 ${steps}`);
  const out: DebrisFlowStepInfo[] = [];
  for (let i = 0; i < steps; i++) out.push(stepDebrisFlow(state, dt));
  return out;
}

/** 从状态提取各量平铺的快照（拷贝；GPU 侧 `DebrisFlowGpu.readback` 返回同一结构）。 */
export function readback(state: DebrisFlowState): DebrisFlowSnapshot {
  const n = state.nx * state.ny;
  const mk = (len: number): Float32Array<ArrayBuffer> => new Float32Array(new ArrayBuffer(len * 4));
  const h = mk(n), hu = mk(n), hv = mk(n), c = mk(n), z = mk(n), dz = mk(n), slope = mk(n);
  const wet = new Uint8Array(new ArrayBuffer(n));
  for (let i = 0; i < n; i++) {
    h[i] = state.flow[i * 4]; hu[i] = state.flow[i * 4 + 1]; hv[i] = state.flow[i * 4 + 2]; c[i] = state.flow[i * 4 + 3];
    z[i] = state.bed[i * 4]; dz[i] = state.bed[i * 4 + 1]; slope[i] = state.bed[i * 4 + 2]; wet[i] = state.bed[i * 4 + 3] >= 0.5 ? 1 : 0;
  }
  return {
    nx: state.nx, ny: state.ny, cellSizeM: state.cellSizeM,
    h, hu, hv, c, z, dz, slopeTan: slope, wet, step: state.step, time: state.time, lastDt: state.lastDt,
  };
}

/** 累计诊断量（由快照的 dz / h / wet 汇总）。 */
export interface DebrisFlowSummary {
  maxDepth: number;
  wetCells: number;
  /** 累计侵蚀体积（m³）。 */
  erodedVolume: number;
  /** 累计淤积体积（m³）。 */
  depositedVolume: number;
  /** 床面净变化体积（m³，= −(侵蚀 − 淤积)）。 */
  netBedVolume: number;
  meanConcentration: number;
}

/** 汇总快照：最大流深、湿润格数、累计侵蚀 / 淤积体积（Σ max(±dz)·dx²）、湿润格平均浓度。 */
export function summarizeDebrisFlow(snap: DebrisFlowSnapshot): DebrisFlowSummary {
  const area = snap.cellSizeM * snap.cellSizeM;
  let maxDepth = 0, wetCells = 0, ero = 0, dep = 0, cSum = 0;
  for (let i = 0; i < snap.h.length; i++) {
    if (snap.dz[i] > 0) ero += snap.dz[i]; else dep -= snap.dz[i];
    if (snap.wet[i]) {
      wetCells++;
      cSum += snap.c[i];
      if (snap.h[i] > maxDepth) maxDepth = snap.h[i];
    }
  }
  return {
    maxDepth, wetCells, erodedVolume: ero * area, depositedVolume: dep * area,
    netBedVolume: (dep - ero) * area, meanConcentration: wetCells ? cSum / wetCells : 0,
  };
}

/** GPU / CPU 一致性结果。 */
export interface DebrisFlowParity {
  steps: number;
  maxDiffH: number;
  maxDiffZ: number;
  maxDiffC: number;
  maxDepthA: number;
  maxDepthB: number;
}

/** 两个快照逐格比 h / z / C 的最大绝对差（尺寸不一致抛错）。 */
export function compareSnapshots(a: DebrisFlowSnapshot, b: DebrisFlowSnapshot, steps = 0): DebrisFlowParity {
  if (a.nx !== b.nx || a.ny !== b.ny || a.h.length !== b.h.length) {
    throw new RangeError(`compareSnapshots: 尺寸不一致 ${a.nx}×${a.ny} vs ${b.nx}×${b.ny}`);
  }
  let dH = 0, dZ = 0, dC = 0, mA = 0, mB = 0;
  for (let i = 0; i < a.h.length; i++) {
    dH = Math.max(dH, Math.abs(a.h[i] - b.h[i]));
    dZ = Math.max(dZ, Math.abs(a.z[i] - b.z[i]));
    dC = Math.max(dC, Math.abs(a.c[i] - b.c[i]));
    if (a.h[i] > mA) mA = a.h[i];
    if (b.h[i] > mB) mB = b.h[i];
  }
  return { steps, maxDiffH: dH, maxDiffZ: dZ, maxDiffC: dC, maxDepthA: mA, maxDepthB: mB };
}

/**
 * 打包 uniform（11 个 vec4 = 44 个 f32）：静态参数 + 本步可变量（步长上限、着色满量程）+ 过程线折点。
 * 布局与 `DebrisFlowParams` 逐项对应（p0..p10）。
 */
export function packDebrisFlowUniform(
  o: DebrisFlowResolvedOptions,
  nx: number,
  ny: number,
  dx: number,
  dtRequested: number,
  depthScale: number,
  out?: Float32Array<ArrayBuffer>,
): Float32Array<ArrayBuffer> {
  const u = out ?? new Float32Array(new ArrayBuffer(DEBRIS_FLOW_UNIFORM_VECS * 16));
  if (u.length < DEBRIS_FLOW_UNIFORM_VECS * 4) throw new RangeError('packDebrisFlowUniform: out 太小');
  const win = inflowWindow(o.source);
  let hydroN = 0;
  let constQ = 0;
  const pts = new Array<number>(DEBRIS_FLOW_MAX_HYDRO_POINTS * 2).fill(0);
  if (o.source.kind === 'inflow') {
    const q = o.source.qM2s;
    if (typeof q === 'number') {
      constQ = q;
    } else {
      hydroN = q.length;
      q.forEach((pt, i) => { pts[i * 2] = pt[0]; pts[i * 2 + 1] = pt[1]; });
    }
  }
  u.set([
    nx, ny, dx, dx,
    o.dtMax, o.gravity, o.theta, o.manningN,
    o.hDry, o.cMax, o.tanThetaW, o.tanThetaD,
    o.erosionK, o.erosionL, o.maxVelocity, o.cfl,
    o.boundary === 'open' ? 1 : 0, win.kind, hydroN, constQ,
    win.x0, win.x1, win.y, o.source.kind === 'rain' ? o.source.rateMmH / 3.6e6 : 0,
    depthScale, dtRequested, 0, 0,
  ]);
  u.set(pts, 28);
  return u;
}

/** 时间戳查询周期（ns → 实际单位），取不到适配器信息时按 ns 计（`timestampPeriod` 在部分 @webgpu/types 版本里未声明）。 */
function timestampPeriodNs(device: GPUDevice): number {
  const info = (device as GPUDevice & { adapterInfo?: { timestampPeriod?: number } }).adapterInfo;
  const period = info?.timestampPeriod;
  return period !== undefined && Number.isFinite(period) && period > 0 ? period : 1;
}

/**
 * WebGPU compute 封装（自持类，不实现 IPass）：`reset(state)` 上传 CPU 初态 → 每步 `step()` 编码一个
 * compute pass（CFL 归约 → 通量 → 更新 3 个 dispatch，每步一次 submit）→ `readback()` 经 staging buffer
 * `mapAsync` 取回 {h, hu, hv, C, z, dz, slopeTan, wet} 与 ctrl（dt / 时间 / 步数）。
 * 着色结果写进 `colorTexture`（rgba8unorm，TEXTURE_BINDING | STORAGE_BINDING，每格一纹素，行 0 = 南），
 * 供 `buildGroundTextureMesh` 的贴地网格用 nearest 采样。无 device（node / 无 WebGPU）时构造不抛，
 * `step` / `readback` 直接报未就绪。
 */
export class DebrisFlowGpu {
  private _context: Context | null;
  private _flow: [GPUBuffer, GPUBuffer] | null = null;
  private _mid: GPUBuffer | null = null;
  private _bed: [GPUBuffer, GPUBuffer] | null = null;
  private _ctrl: GPUBuffer | null = null;
  /** 初始床面 z0（每格 1 个 f32，静态）：更新入口按 z = z0 − dz 重算 z，微小侵蚀增量不被 f32 舍入吞掉。 */
  private _bed0: GPUBuffer | null = null;
  private _ubo: GPUBuffer | null = null;
  private _staging: GPUBuffer | null = null;
  private _colorTex: GPUTexture | null = null;
  private _pipeCfl: GPUComputePipeline | null = null;
  private _pipeFlux: GPUComputePipeline | null = null;
  private _pipeUpdate: GPUComputePipeline | null = null;
  private _bgCfl: [GPUBindGroup, GPUBindGroup] | null = null;
  private _bgFlux: [GPUBindGroup, GPUBindGroup] | null = null;
  private _bgUpdate: [GPUBindGroup, GPUBindGroup] | null = null;
  private _querySet: GPUQuerySet | null = null;
  private _tsResolve: GPUBuffer | null = null;
  private _tsStaging: GPUBuffer | null = null;
  private _ping = 0;
  private _steps = 0;
  private _pending: Promise<DebrisFlowSnapshot> | null = null;
  private _pendingTiming: Promise<number | null> | null = null;
  private _uniform = new Float32Array(DEBRIS_FLOW_UNIFORM_VECS * 4);
  private _lastEncodeMs = 0;
  private _periodNs = 1;
  /** 资源重建代数：在途回读遇到重建（缓冲已销毁）时据此拒绝，而不是去读已销毁的映射。 */
  private _generation = 0;

  /** 网格尺寸与格距（`reset` 后有效）。 */
  nx = 0;
  ny = 0;
  cellSizeM = 0;
  /** 当前选项（`reset` 时取自 CPU 状态）。 */
  options: DebrisFlowResolvedOptions = DEBRIS_FLOW_DEFAULTS;
  /** 着色流深满量程（m）。缺省 3。 */
  depthScale = 3;

  constructor(context: Context | null) {
    this._context = context;
  }

  /** 是否已 reset 且有 device / 资源。 */
  get ready(): boolean {
    return this._pipeUpdate !== null && this._bgUpdate !== null && this._ubo !== null;
  }

  /** 已 `step()` 的次数（自上次 reset 起）。 */
  get steps(): number {
    return this._steps;
  }

  /** 最近一步 CPU 侧编码 + 提交耗时（ms）。 */
  get lastEncodeMs(): number {
    return this._lastEncodeMs;
  }

  /** 是否支持 GPU 时间戳（`timestamp-query` 特性）。 */
  get timingSupported(): boolean {
    return this._querySet !== null;
  }

  /** 着色纹理（显示网格用 `Primitive.setTexture` 采样；本类拥有所有权）。 */
  get colorTexture(): GPUTexture | null {
    return this._colorTex;
  }

  get colorView(): GPUTextureView | null {
    return this._colorTex ? this._colorTex.createView({ label: 'DebrisFlowGpu.ColorView' }) : null;
  }

  /** 当前 flow 缓冲（storage，供调试 / 对账）。 */
  get currentFlowBuffer(): GPUBuffer | null {
    return this._flow ? this._flow[this._ping] : null;
  }

  /**
   * 用 CPU 状态重置 GPU：上传 flow / bed / ctrl，按网格尺寸（重）建资源与管线 / bind group。
   * 无 device 时只记录尺寸与选项（`ready` 保持 false）。
   */
  reset(state: DebrisFlowState): void {
    if (!state || !state.flow || !state.bed) throw new TypeError('DebrisFlowGpu.reset: state 不能为空');
    this.nx = state.nx;
    this.ny = state.ny;
    this.cellSizeM = state.cellSizeM;
    this.options = state.options;
    this._ping = 0;
    this._steps = 0;
    // 不清 _pending：在途回读的映射要等它自己结束，后续回读排在它后面（见 readback）
    this._uniform = packDebrisFlowUniform(state.options, state.nx, state.ny, state.cellSizeM, state.options.dtMax, this.depthScale);
    const device = this._context?.device;
    if (!device) return;
    const n = state.nx * state.ny;
    const flowBytes = n * 16;
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    if (!this._flow || this._flow[0].size !== flowBytes) {
      this._releaseResources();
    const mk = (label: string, size: number, usage: number): GPUBuffer => device.createBuffer({ label, size, usage });
      this._flow = [
        mk('DebrisFlowGpu.Flow0', flowBytes, storage),
        mk('DebrisFlowGpu.Flow1', flowBytes, storage),
      ];
      this._mid = mk('DebrisFlowGpu.Mid', flowBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      this._bed = [
        mk('DebrisFlowGpu.Bed0', flowBytes, storage),
        mk('DebrisFlowGpu.Bed1', flowBytes, storage),
      ];
      this._ctrl = mk('DebrisFlowGpu.Ctrl', 16, storage);
      this._bed0 = mk('DebrisFlowGpu.Bed0Static', n * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      this._ubo = mk('DebrisFlowGpu.Uniform', DEBRIS_FLOW_UNIFORM_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      this._staging = mk('DebrisFlowGpu.Staging', flowBytes * 2 + 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      this._colorTex = device.createTexture({
        label: 'DebrisFlowGpu.Color', size: { width: state.nx, height: state.ny },
        format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      if (device.features.has('timestamp-query')) {
        this._querySet = device.createQuerySet({ label: 'DebrisFlowGpu.QuerySet', type: 'timestamp', count: 2 });
        this._tsResolve = mk('DebrisFlowGpu.TimestampResolve', 32, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
        this._tsStaging = mk('DebrisFlowGpu.TimestampStaging', 32, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        this._periodNs = timestampPeriodNs(device);
      }
      this._buildPipelines(device);
    }
    const f = this._flow;
    const b = this._bed;
    if (!f || !b || !this._mid || !this._ctrl || !this._ubo || !this._bed0) return;
    // CPU 状态是 f64，上传前转 f32（与 GPU 的存储精度一致）
    const flowF32 = new Float32Array(state.flow);
    const bedF32 = new Float32Array(state.bed);
    device.queue.writeBuffer(f[0], 0, flowF32);
    device.queue.writeBuffer(f[1], 0, flowF32);
    device.queue.writeBuffer(this._mid, 0, flowF32);
    device.queue.writeBuffer(b[0], 0, bedF32);
    device.queue.writeBuffer(b[1], 0, bedF32);
    const bed0 = state.bed0.length === n ? state.bed0 : Float64Array.from({ length: n }, (_, i) => state.bed[i * 4]);
    device.queue.writeBuffer(this._bed0, 0, new Float32Array(bed0));
    device.queue.writeBuffer(this._ctrl, 0, new Float32Array([0, 0, 0, 0]));
    device.queue.writeBuffer(this._ubo, 0, this._uniform);
  }

  private _buildPipelines(device: GPUDevice): void {
    const f = this._flow;
    const b = this._bed;
    if (!f || !b || !this._mid || !this._ctrl || !this._ubo || !this._colorTex || !this._bed0) {
      throw new Error('DebrisFlowGpu: 资源未建全，无法建管线');
    }
    const visibility = GPUShaderStage.COMPUTE;
    const ro = { buffer: { type: 'read-only-storage' } as const };
    const rw = { buffer: { type: 'storage' } as const };
    const uni = { buffer: { type: 'uniform' } as const };
    const mkLayout = (label: string, entries: Array<Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'>>): GPUBindGroupLayout =>
      device.createBindGroupLayout({ label, entries: entries.map((e, i) => ({ binding: i, visibility, ...e })) });
    const cflBgl = mkLayout('DebrisFlowGpu.CflBGL', [uni, ro, ro, rw]);
    const fluxBgl = mkLayout('DebrisFlowGpu.FluxBGL', [uni, ro, ro, ro, ro, rw]);
    const updateBgl = mkLayout('DebrisFlowGpu.UpdateBGL', [
      uni, ro, ro, ro, rw, rw,
      { storageTexture: { format: 'rgba8unorm', access: 'write-only' } as const },
      ro,
    ]);
    const mkPipe = (label: string, code: string, entry: string, layout: GPUBindGroupLayout): GPUComputePipeline =>
      device.createComputePipeline({
        label,
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module: device.createShaderModule({ label: `${label}.Module`, code }), entryPoint: entry },
      });
    this._pipeCfl = mkPipe('DebrisFlowGpu.Cfl', DEBRIS_FLOW_CFL_WGSL, 'cs_cfl', cflBgl);
    this._pipeFlux = mkPipe('DebrisFlowGpu.Flux', DEBRIS_FLOW_FLUX_WGSL, 'cs_flux', fluxBgl);
    this._pipeUpdate = mkPipe('DebrisFlowGpu.Update', DEBRIS_FLOW_UPDATE_WGSL, 'cs_update', updateBgl);
    const texView = this._colorTex.createView({ label: 'DebrisFlowGpu.ColorStorageView' });
    const bed0Buf = this._bed0;
    const bg = (label: string, layout: GPUBindGroupLayout, resources: GPUBuffer[]): GPUBindGroup =>
      device.createBindGroup({ label, layout, entries: resources.map((r, i) => ({ binding: i, resource: { buffer: r } })) });
    const mkAll = (ping: number): [GPUBindGroup, GPUBindGroup, GPUBindGroup] => {
      const cur = f[ping];
      const prev = f[1 - ping];
      const bedCur = b[ping];
      const bedNext = b[1 - ping];
      const u = this._ubo!;
      const ctrl = this._ctrl!;
      const cfl = bg(`DebrisFlowGpu.CflBG${ping}`, cflBgl, [u, cur, bedCur, ctrl]);
      const flux = bg(`DebrisFlowGpu.FluxBG${ping}`, fluxBgl, [u, cur, prev, bedCur, ctrl, this._mid!]);
      const update = device.createBindGroup({
        label: `DebrisFlowGpu.UpdateBG${ping}`,
        layout: updateBgl,
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: this._mid! } },
          { binding: 2, resource: { buffer: bedCur } },
          { binding: 3, resource: { buffer: ctrl } },
          { binding: 4, resource: { buffer: prev } },
          { binding: 5, resource: { buffer: bedNext } },
          { binding: 6, resource: texView },
          { binding: 7, resource: { buffer: bed0Buf } },
        ],
      });
      return [cfl, flux, update];
    };
    this._bgCfl = [null as unknown as GPUBindGroup, null as unknown as GPUBindGroup];
    this._bgFlux = [null as unknown as GPUBindGroup, null as unknown as GPUBindGroup];
    this._bgUpdate = [null as unknown as GPUBindGroup, null as unknown as GPUBindGroup];
    for (const ping of [0, 1] as const) {
      const [c, fx, up] = mkAll(ping);
      this._bgCfl[ping] = c;
      this._bgFlux[ping] = fx;
      this._bgUpdate[ping] = up;
    }
  }
  /** 销毁全部 GPU 资源并把引用置空（尺寸变化重建前 / destroy 调用）。 */
  private _releaseResources(): void {
    this._generation += 1;
    for (const b of [this._flow?.[0], this._flow?.[1], this._mid, this._bed?.[0], this._bed?.[1], this._ctrl, this._bed0, this._ubo, this._staging, this._tsResolve, this._tsStaging]) {
      b?.destroy();
    }
    this._colorTex?.destroy();
    this._querySet?.destroy();
    this._querySet = null;
    this._tsResolve = null;
    this._tsStaging = null;
    this._colorTex = null;
    this._flow = null;
    this._mid = null;
    this._bed = null;
    this._ctrl = null;
    this._bed0 = null;
    this._ubo = null;
    this._staging = null;
    this._pipeCfl = null;
    this._pipeFlux = null;
    this._pipeUpdate = null;
    this._bgCfl = null;
    this._bgFlux = null;
    this._bgUpdate = null;
  }

  /** 改着色流深满量程（m），写进 uniform p6.x。非法值抛错不改状态。 */
  setDepthScale(depthScaleM: number): void {
    const v = depthScaleM;
    if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) throw new RangeError(`DebrisFlowGpu.setDepthScale: 须为 > 0 的有限数，收到 ${v}`);
    this.depthScale = v;
    this._uniform[24] = v;
    if (this.ready && this._ubo) this._context!.device.queue.writeBuffer(this._ubo, 96, this._uniform.subarray(24, 28));
  }

  /**
   * 推进一步：一个 compute pass、3 个 dispatch（CFL 归约 1 个工作组 / 通量 / 更新）、一次 submit。
   * `dt` 给出时作为本步步长上限（再受 GPU 侧 CFL 压小）。返回 false = 未就绪（无 device 或未 reset）。
   */
  step(dt?: number): boolean {
    if (!this.ready || !this._context) return false;
    if (dt !== undefined && (typeof dt !== 'number' || !Number.isFinite(dt) || dt <= 0)) {
      throw new RangeError(`DebrisFlowGpu.step: dt 须为 > 0 的有限数（秒），收到 ${dt}`);
    }
    const device = this._context.device;
    const ping = this._ping;
    this._uniform[25] = dt ?? this.options.dtMax;
    device.queue.writeBuffer(this._ubo!, 96, this._uniform.subarray(24, 28));
    const t0 = performance.now();
    const encoder = device.createCommandEncoder({ label: 'DebrisFlowGpu.Step' });
    const desc: GPUComputePassDescriptor = { label: 'DebrisFlowGpu.Step' };
    if (this._querySet) {
      desc.timestampWrites = { querySet: this._querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    }
    const pass = encoder.beginComputePass(desc);
    pass.setPipeline(this._pipeCfl!);
    pass.setBindGroup(0, this._bgCfl![ping]);
    pass.dispatchWorkgroups(1);
    const wgX = Math.ceil(this.nx / 8);
    const wgY = Math.ceil(this.ny / 8);
    pass.setPipeline(this._pipeFlux!);
    pass.setBindGroup(0, this._bgFlux![ping]);
    pass.dispatchWorkgroups(wgX, wgY);
    pass.setPipeline(this._pipeUpdate!);
    pass.setBindGroup(0, this._bgUpdate![ping]);
    pass.dispatchWorkgroups(wgX, wgY);
    pass.end();
    if (this._querySet && this._tsResolve) encoder.resolveQuerySet(this._querySet, 0, 2, this._tsResolve, 0);
    device.queue.submit([encoder.finish()]);
    this._lastEncodeMs = performance.now() - t0;
    this._ping = 1 - ping;
    this._steps += 1;
    return true;
  }

  /**
   * 回读当前状态（flow + bed + ctrl 拷进 staging buffer → `mapAsync`）。staging buffer 同一时刻只能有一个映射，
   * 所以多次调用按先后串行排队（每个调用各拷一次、各得一份反映调用时刻状态的快照）；前一个失败不阻塞后面的。
   * 未就绪时 reject。
   */
  readback(): Promise<DebrisFlowSnapshot> {
    if (!this.ready || !this._context || !this._flow || !this._bed || !this._staging || !this._ctrl) {
      return Promise.reject(new Error('DebrisFlowGpu.readback: 未就绪（无 device 或未 reset）'));
    }
    const device = this._context.device;
    const nx = this.nx;
    const ny = this.ny;
    const dx = this.cellSizeM;
    const staging = this._staging;
    const flow = this._flow;
    const bed = this._bed;
    const ctrl = this._ctrl;
    const copyAndMap = (): Promise<DebrisFlowSnapshot> => {
      const ping = this._ping;
      const flowBytes = nx * ny * 16;
      const encoder = device.createCommandEncoder({ label: 'DebrisFlowGpu.Readback' });
      encoder.copyBufferToBuffer(flow[ping], 0, staging, 0, flowBytes);
      encoder.copyBufferToBuffer(bed[ping], 0, staging, flowBytes, flowBytes);
      encoder.copyBufferToBuffer(ctrl, 0, staging, flowBytes * 2, 16);
      device.queue.submit([encoder.finish()]);
      const generation = this._generation;
      return staging.mapAsync(GPUMapMode.READ)
        .then(() => {
          if (generation !== this._generation) {
            throw new Error('DebrisFlowGpu.readback: 回读期间资源已重建（网格尺寸变化），本次回读作废');
          }
          const raw = new Float32Array(staging.getMappedRange().slice(0));
          staging.unmap();
          return parseDebrisFlowReadback(raw, nx, ny, dx);
        })
        .catch((err: unknown) => {
          // 资源已重建：映射被中止属预期（网格切换），统一成明确的错误而不是底层 AbortError
          if (generation !== this._generation) {
            throw new Error('DebrisFlowGpu.readback: 回读期间资源已重建（网格尺寸变化），本次回读作废');
          }
          throw err;
        });
    };
    const prev = this._pending;
    const p = (prev ? prev.catch(() => undefined as unknown as DebrisFlowSnapshot) : Promise.resolve(null))
      .then(copyAndMap)
      .finally(() => {
        if (this._pending === p) this._pending = null;
      });
    this._pending = p;
    return p;
  }

  /**
   * 读最近一步 compute pass 的 GPU 耗时（ms；需 `timestamp-query` 特性，否则 resolve null）。
   * 不支持 / 未就绪 → null / reject；并发调用共享同一个 Promise。
   */
  readTiming(): Promise<number | null> {
    if (!this.ready || !this._context) return Promise.reject(new Error('DebrisFlowGpu.readTiming: 未就绪'));
    if (!this._querySet || !this._tsResolve || !this._tsStaging) return Promise.resolve(null);
    if (this._pendingTiming) return this._pendingTiming;
    const device = this._context.device;
    const staging = this._tsStaging;
    const encoder = device.createCommandEncoder({ label: 'DebrisFlowGpu.ReadTiming' });
    encoder.copyBufferToBuffer(this._tsResolve, 0, staging, 0, 32);
    device.queue.submit([encoder.finish()]);
    const period = this._periodNs;
    const p = staging
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const q = new BigUint64Array(staging.getMappedRange().slice(0));
        staging.unmap();
        const ticks = q[1] > q[0] ? q[1] - q[0] : 0n;
        return (Number(ticks) * period) / 1e6;
      })
      .finally(() => {
        this._pendingTiming = null;
      });
    this._pendingTiming = p;
    return p;
  }

  /** 销毁全部 GPU 资源（幂等；之后 `reset` 可重建）。 */
  destroy(): void {
    this._releaseResources();
  }
}

/**
 * 解析 staging buffer 的回读字节（flow n×vec4 | bed n×vec4 | ctrl vec4）为快照。
 * ctrl = [dt, 本步起始时间, 步序号, V] → `time` = 步数 ≥ 1 ? 起始时间 + dt : 0。
 */
export function parseDebrisFlowReadback(raw: Float32Array, nx: number, ny: number, cellSizeM: number): DebrisFlowSnapshot {
  const n = nx * ny;
  if (raw.length < n * 8 + 4) throw new RangeError(`parseDebrisFlowReadback: 至少 ${n * 8 + 4} 个 f32，收到 ${raw.length}`);
  const mk = (len: number): Float32Array<ArrayBuffer> => new Float32Array(new ArrayBuffer(len * 4));
  const h = mk(n), hu = mk(n), hv = mk(n), c = mk(n), z = mk(n), dz = mk(n), slope = mk(n);
  const wet = new Uint8Array(new ArrayBuffer(n));
  for (let i = 0; i < n; i++) {
    h[i] = raw[i * 4]; hu[i] = raw[i * 4 + 1]; hv[i] = raw[i * 4 + 2]; c[i] = raw[i * 4 + 3];
    const b = (n + i) * 4;
    z[i] = raw[b]; dz[i] = raw[b + 1]; slope[i] = raw[b + 2]; wet[i] = raw[b + 3] >= 0.5 ? 1 : 0;
  }
  const k = n * 8;
  const step = Math.round(raw[k + 2]);
  return {
    nx, ny, cellSizeM, h, hu, hv, c, z, dz, slopeTan: slope, wet,
    step, time: step >= 1 ? raw[k + 1] + raw[k] : 0, lastDt: step >= 1 ? raw[k] : 0,
  };
}


// ── 示例用解析 DEM（123 页）：向南下倾的 V 形沟谷 + 沟口扇 ────────────────────────

/** 示例 DEM 句柄：高程函数 + 中心 / 半宽 / 经纬度范围。 */
export interface DebrisFlowValleyDem {
  /** 高程函数（度 → 米），确定性纯函数，可直接喂 `SyntheticTerrainProvider` 与模型栅格。 */
  heightAt: (lonDeg: number, latDeg: number) => number;
  centerLon: number;
  centerLat: number;
  /** 半宽（米）；范围是以中心为心、边长 2·halfSizeM 的正方形（模型格距 = 2·halfSizeM / nx）。 */
  halfSizeM: number;
  bounds: { west: number; south: number; east: number; north: number };
  /** 每度经度 / 纬度的米数（按中心纬度取常数，范围内误差 < 0.1%）。 */
  mPerDegLon: number;
  mPerDegLat: number;
  /** 沟口扇顶点对应的局部北向坐标 Y（米）。 */
  fanApexY: number;
}

/** 二维整数格点哈希 → [0, 1)（确定性）。 */
function hash2(ix: number, iy: number): number {
  const s = Math.sin(ix * 127.1 + iy * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

/** 平滑值噪声（smoothstep 双线性插值），输出约 [−1, 1]，`wavelengthM` 为一格的宽度（米）。 */
function valueNoiseM(xM: number, yM: number, wavelengthM: number, seed: number): number {
  const fx = xM / wavelengthM;
  const fy = yM / wavelengthM;
  const ix = Math.floor(fx);
  const iy = Math.floor(fy);
  const tx = fx - ix;
  const ty = fy - iy;
  const sx = tx * tx * (3 - 2 * tx);
  const sy = ty * ty * (3 - 2 * ty);
  const ox = seed * 1013;
  const oy = seed * 757;
  const n00 = hash2(ix + ox, iy + oy);
  const n10 = hash2(ix + 1 + ox, iy + oy);
  const n01 = hash2(ix + ox, iy + 1 + oy);
  const n11 = hash2(ix + 1 + ox, iy + 1 + oy);
  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return (nx0 + (nx1 - nx0) * sy) * 2 - 1;
}

const DEG = Math.PI / 180;
const TAN_CHANNEL_9DEG = Math.tan(9 * DEG);
const TAN_FLANK_22DEG = Math.tan(22 * DEG);
const TAN_FAN_7DEG = Math.tan(7 * DEG);
const TAN_LONGFAN_35DEG = Math.tan(3.5 * DEG);
/** 沟底平底半宽（m）：60 m 宽的沟底在 128 格（22.5 m）下约 2.7 格，水流不至于只占一列格。 */
const FLOOR_HALF_WIDTH_M = 30;

/**
 * 构造示例 DEM：局部坐标 X 东 / Y 北（米，原点 = 中心）。
 * - 沟道中心线蜿蜒 `Xc(Y) = 90·sin(Y/520) + 40·sin(Y/210 + 0.7)`；
 * - 纵剖面：扇顶（Y = −200 m，高 150 m）以北沟床坡 9°（北端 ~410 m），以南扇面坡 3.5°（南端 ~74 m）；
 * - 横断面：30 m 半宽平底沟底，其外直线坡升至脊顶 A（软钳位过渡）——沟道段坡 22°、A = 320 m（约 790 m 处到顶），
 *   扇段坡 7°、A = 240 m；两段在 Y ∈ [−400, 0] m 用 smoothstep 过渡；叠 ±3 m（波长 180 m）与 ±0.8 m（40 m）的值噪声。
 * 全域任意经纬度都有定义（相机飞出范围也有地形）。
 */
export function createValleyDem(centerLon = 114.305, centerLat = 30.5395, halfSizeM = 1440): DebrisFlowValleyDem {
  if (!Number.isFinite(centerLon) || !Number.isFinite(centerLat)) throw new RangeError('createValleyDem: 中心经纬度须为有限数');
  if (!Number.isFinite(halfSizeM) || halfSizeM <= 0) throw new RangeError(`createValleyDem: halfSizeM 须 > 0，收到 ${halfSizeM}`);
  const mPerDegLat = 110574;
  const mPerDegLon = 111320 * Math.cos(centerLat * DEG);
  const fanApexY = -200;
  const heightAt = (lonDeg: number, latDeg: number): number => {
    const X = (lonDeg - centerLon) * mPerDegLon;
    const Y = (latDeg - centerLat) * mPerDegLat;
    const xc = 90 * Math.sin(Y / 520) + 40 * Math.sin(Y / 210 + 0.7);
    const d = Math.abs(X - xc);
    const zc = Y >= fanApexY ? 150 + (Y - fanApexY) * TAN_CHANNEL_9DEG : 150 - (fanApexY - Y) * TAN_LONGFAN_35DEG;
    // 过渡系数 t：沟道段（Y ≥ 0）为 0、扇段（Y ≤ −400 m）为 1
    const t0 = Math.min(1, Math.max(0, -Y / 400));
    const t = t0 * t0 * (3 - 2 * t0);
    const amp = 320 + (240 - 320) * t;
    const slope = TAN_FLANK_22DEG + (TAN_FAN_7DEG - TAN_FLANK_22DEG) * t;
    // 直线坡升到脊顶：rise = A·(s − ln(1 + e^{12(s−1)})/12)，s = 坡度·(d − w0)/A；s < 0.8 时 rise ≈ A·s（坡度恒定），s > 1.2 时 ≈ A
    const s = (slope * Math.max(0, d - FLOOR_HALF_WIDTH_M)) / amp;
    const rise = amp * (s - Math.log1p(Math.exp((s - 1) * 12)) / 12 + Math.log1p(Math.exp(-12)) / 12);
    return zc + rise
      + 3.0 * valueNoiseM(X, Y, 180, 1) + 0.8 * valueNoiseM(X, Y, 40, 7);
  };
  const halfLat = halfSizeM / mPerDegLat;
  const halfLon = halfSizeM / mPerDegLon;
  return {
    heightAt, centerLon, centerLat, halfSizeM, mPerDegLon, mPerDegLat, fanApexY,
    bounds: { west: centerLon - halfLon, south: centerLat - halfLat, east: centerLon + halfLon, north: centerLat + halfLat },
  };
}

/** 按格心采样解析 DEM 为栅格（行 0 = 南，长度 nx·ny，f64）。 */
export function sampleDemRaster(dem: DebrisFlowValleyDem, nx: number, ny: number): Float64Array<ArrayBuffer> {
  const b = dem.bounds;
  const out = new Float64Array(new ArrayBuffer(nx * ny * 8));
  for (let iy = 0; iy < ny; iy++) {
    const lat = b.south + ((iy + 0.5) / ny) * (b.north - b.south);
    for (let ix = 0; ix < nx; ix++) {
      const lon = b.west + ((ix + 0.5) / nx) * (b.east - b.west);
      out[iy * nx + ix] = dem.heightAt(lon, lat);
    }
  }
  return out;
}

/** 场景类型：`breach` 上游溃口（源头湖 + 入流过程线）/ `rain` 均匀降雨。 */
export type DebrisFlowScenarioKind = 'breach' | 'rain';

/** {@link buildDebrisFlowScenario} 结果。 */
export interface DebrisFlowScenario {
  dem: DebrisFlowValleyDem;
  state: DebrisFlowState;
  /** 入流窗所在行的格索引（rain = −1）。 */
  inflowRow: number;
}

/**
 * 组装示例场景：`nx = ny`、格距 `2·halfSizeM / nx`，开边界；`breach` = 源头湖（Y > 1050 m 且 z < 湖水位 360 m 的格
 * 注水到湖面）+ 沟头 3 格宽入流过程线（峰值 12 m²/s，480 s 后归零）；`rain` = 全域 120 mm/h 降雨。
 * `overrides` 覆盖模型选项（如侵蚀系数 K）。
 */
export function buildDebrisFlowScenario(
  kind: DebrisFlowScenarioKind,
  nx: number,
  overrides?: DebrisFlowOptions,
  dem: DebrisFlowValleyDem = createValleyDem(),
): DebrisFlowScenario {
  if (kind !== 'breach' && kind !== 'rain') throw new RangeError(`buildDebrisFlowScenario: kind 须为 'breach' | 'rain'，收到 ${String(kind)}`);
  if (!Number.isInteger(nx) || nx < 8) throw new RangeError(`buildDebrisFlowScenario: nx 须为 ≥ 8 的整数，收到 ${nx}`);
  const ny = nx;
  const dx = (2 * dem.halfSizeM) / nx;
  const raster = sampleDemRaster(dem, nx, ny);
  const b = dem.bounds;
  const lakeLevel = 150 + (1050 - dem.fanApexY) * TAN_CHANNEL_9DEG + 12;
  const localY = (iy: number): number => ((iy + 0.5) / ny) * (b.north - b.south) * dem.mPerDegLat - dem.halfSizeM;
  if (kind === 'rain') {
    const state = createDebrisFlow(raster, nx, ny, dx, {
      boundary: 'open', source: { kind: 'rain', rateMmH: 120 }, ...overrides,
    });
    return { dem, state, inflowRow: -1 };
  }
  const row = ny - 4;
  const yRow = localY(row);
  const xc = 90 * Math.sin(yRow / 520) + 40 * Math.sin(yRow / 210 + 0.7);
  const cx = Math.round((xc + dem.halfSizeM) / dx - 0.5);
  const state = createDebrisFlow(raster, nx, ny, dx, {
    boundary: 'open',
    source: { kind: 'inflow', x0: cx - 1, x1: cx + 1, y: row, qM2s: [[0, 8], [30, 12], [120, 7], [300, 3], [480, 0]] },
    initialDepthAt: (_ix, iy, z) => (localY(iy) > 1000 ? Math.max(0, lakeLevel - z) : 0),
    ...overrides,
  });
  return { dem, state, inflowRow: row };
}
