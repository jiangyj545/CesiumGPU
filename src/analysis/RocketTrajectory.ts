/**
 * RocketTrajectory — 火箭主动段 / 滑行段弹道（推力—重力—大气阻力，确定性纯函数，无 GPU / DOM 依赖）。
 *
 * ## 模型
 * 发射点切平面内的二维质点弹道：状态 y = [x 下游距离 m, h 高度 m, vₓ, vₕ, m 质量 kg]。
 * - **推力**：沿箭体轴。轴与竖直的夹角 φ(t) 由「程序转弯」给定：`startS` 前竖直（φ = 0），
 *   `startS`–`endS` 之间用 smoothstep s²(3−2s) 平滑转到 `endDeg`，之后保持。比冲 Isp → 有效排气
 *   速度 vₑ = Isp·g₀，质量流量 ṁ = T / vₑ（T 为推力）。关机时间缺省 = 燃料烧尽：
 *   t_burn = (m₀ − m_dry)/ṁ。
 * - **重力**：常量 g（缺省 9.80665 m/s²；不随高度变化——简化）。
 * - **阻力**：D = ½·ρ(h)·|v|²·C_dA，方向与速度相反；ρ(h) 用 ICAO 标准大气（ISA）分层模型
 *   （0–86 km 七层，各层温度线性 / 等温；86 km 以上按 7 km 标高指数外插，动压已可忽略）。
 *   马赫数 M = |v| / a(h)，a = √(γ·R·T)；动压 q = ½·ρ·|v|²。
 * - **积分**：定步长四阶 Runge–Kutta（缺省 0.05 s），从 t = 0 起确定性推进到所求时刻；末步取短步。
 *   台架上（h = 0 且 vₕ < 0，推重比不足）钳在地面不动。
 * - 不计地球自转、科氏力、离心项与曲率（{@link ascentPointOnSphere} 只在把切平面坐标放到
 *   球面上时按「弧长 × 地球曲率」映射）。
 *
 * ## 可复算的基准量（供独立手算 / spec）
 * - 无阻力竖直飞行的关机速度 = vₑ·ln(m₀/m_b) − g·t_b（齐奥尔科夫斯基公式 + 重力损失，精确解）；
 * - 无阻力滑行段比机械能 E = ½|v|² + g·h 守恒，最高点 = h_b + vₕ,b²/(2g)；
 * - 有阻力 / 有转弯时关机速度模长 = vₑ·ln(m₀/m_b) − 重力损失 − 阻力损失。
 *
 * @example
 * ```ts
 * const spec = { liftoffMassKg: 8000, dryMassKg: 2400, thrustN: 160e3, ispS: 270, cdA: 0.8,
 *   pitchProgram: { startS: 8, endS: 70, endDeg: 55 } };
 * const s = launchAscent(spec, 60);      // 60 s 时的状态
 * const a = ascentSummary(spec);         // 关机点 / 最高点 / 最大马赫 / 最大动压
 * ```
 */

export const STANDARD_GRAVITY = 9.80665;
export const EARTH_RADIUS_M = 6378137;
/** 空气气体常数（J/(kg·K)）。 */
const AIR_R = 287.05287;
/** 空气比热比。 */
const AIR_GAMMA = 1.4;

/** 程序转弯：竖直 → `endDeg`（自竖直起算，向下游方向）。 */
export interface PitchProgram {
  startS: number;
  endS: number;
  endDeg: number;
}

/** 火箭参数（质量 kg、推力 N、比冲 s、阻力系数 × 参考面积 m²）。 */
export interface RocketSpec {
  liftoffMassKg: number;
  /** 关机质量 / 干质量（kg）；未给 `burnTimeS` 时燃料 = liftoffMassKg − dryMassKg。 */
  dryMassKg: number;
  thrustN: number;
  ispS: number;
  /** 关机时间（s）。缺省 = 燃料烧尽时刻。 */
  burnTimeS?: number;
  /** 阻力系数 × 参考面积（m²，≥ 0）。缺省 0 = 无阻力。 */
  cdA?: number;
  /** 程序转弯；缺省 / null = 全程竖直。 */
  pitchProgram?: PitchProgram | null;
  /** 重力加速度（m/s²）。缺省 9.80665。 */
  gravity?: number;
  /** 积分步长（s，> 0）。缺省 0.05。 */
  stepS?: number;
}

/** 校验后的参数（全部必填）+ 派生量。 */
export interface ResolvedRocketSpec {
  liftoffMassKg: number;
  dryMassKg: number;
  thrustN: number;
  ispS: number;
  burnTimeS: number;
  cdA: number;
  pitchProgram: Readonly<PitchProgram> | null;
  gravity: number;
  stepS: number;
  /** 质量流量 ṁ = T / (Isp·g₀)（kg/s）。 */
  massFlowKgS: number;
  /** 有效排气速度 vₑ = Isp·g₀（m/s）。 */
  exhaustVelocityMps: number;
  /** 关机质量（kg）。 */
  burnoutMassKg: number;
  /** 推重比 T / (m₀·g)。 */
  thrustToWeight: number;
}

export type FlightPhase = 'burn' | 'coast';

/** 某一时刻的飞行状态。 */
export interface AscentState {
  tS: number;
  /** 下游距离（m，沿发射方向的水平弧长）。 */
  downrangeM: number;
  altitudeM: number;
  /** 水平 / 竖直速度（m/s）。 */
  vxDOWNRANGEMps: number;
  vUpMps: number;
  speedMps: number;
  /** 弹道倾角（°，自水平面起算；速度为 0 时取 90 = 竖直）。 */
  flightPathAngleDeg: number;
  /** 箭体轴自竖直的夹角（°）。 */
  pitchDeg: number;
  massKg: number;
  thrustOn: boolean;
  phase: FlightPhase;
  airDensityKgM3: number;
  mach: number;
  dynamicPressurePa: number;
  dragN: number;
}

/** 标准大气某高度的热力学量。 */
export interface AtmosphereState {
  temperatureK: number;
  pressurePa: number;
  densityKgM3: number;
  soundSpeedMps: number;
}

/** {@link sampleTrajectory} 结果（等长时间序列，起点 0、末点 tEndS）。 */
export interface TrajectorySamples {
  tS: Float64Array<ArrayBuffer>;
  downrangeM: Float64Array<ArrayBuffer>;
  altitudeM: Float64Array<ArrayBuffer>;
  speedMps: Float64Array<ArrayBuffer>;
  mach: Float64Array<ArrayBuffer>;
  dynamicPressurePa: Float64Array<ArrayBuffer>;
  massKg: Float64Array<ArrayBuffer>;
  pitchDeg: Float64Array<ArrayBuffer>;
  thrustOn: Uint8Array<ArrayBuffer>;
}

/** {@link ascentSummary} 结果。 */
export interface AscentSummary {
  burnout: AscentState;
  apogee: AscentState & { apogeeReached: boolean };
  /** 关机点到最高点的滑行时长（s）。 */
  coastTimeS: number;
  maxMach: number;
  maxMachTimeS: number;
  maxDynamicPressurePa: number;
  maxDynamicPressureTimeS: number;
  /** 采样步长（s）。 */
  sampleStepS: number;
}

/** 最高点搜索的时间上限（s）：超过视为未回落（轨道级速度）。 */
export const APOGEE_SEARCH_MAX_S = 20_000;

function finite(name: string, v: number, min: number, max: number, minInclusive = true): number {
  if (typeof v !== 'number') throw new TypeError(`RocketTrajectory: ${name} 须为数字，收到 ${typeof v}`);
  if (!Number.isFinite(v)) throw new RangeError(`RocketTrajectory: ${name} 须为有限数，收到 ${v}`);
  const below = minInclusive ? v < min : v <= min;
  if (below || v > max) throw new RangeError(`RocketTrajectory: ${name} 须在 [${min}, ${max}]${minInclusive ? '' : '（不含下界）'}，收到 ${v}`);
  return v;
}

/** 校验并补齐缺省，算派生量。非法抛错。 */
export function resolveRocketSpec(spec: RocketSpec): ResolvedRocketSpec {
  if (!spec || typeof spec !== 'object') throw new TypeError('RocketTrajectory: spec 不能为空');
  const m0 = finite('spec.liftoffMassKg', spec.liftoffMassKg, 1e-6, 1e9, false);
  const md = finite('spec.dryMassKg', spec.dryMassKg, 0, 1e9);
  if (md >= m0) throw new RangeError(`RocketTrajectory: spec.dryMassKg ${md} 须小于 liftoffMassKg ${m0}`);
  const thrust = finite('spec.thrustN', spec.thrustN, 1e-6, 1e12, false);
  const isp = finite('spec.ispS', spec.ispS, 1e-6, 1e5, false);
  const cdA = finite('spec.cdA', spec.cdA ?? 0, 0, 1e6);
  const gravity = finite('spec.gravity', spec.gravity ?? STANDARD_GRAVITY, 1e-9, 1e3, false);
  const stepS = finite('spec.stepS', spec.stepS ?? 0.05, 1e-6, 60, false);
  const ve = isp * STANDARD_GRAVITY;
  const mdot = thrust / ve;
  let burnTimeS: number;
  if (spec.burnTimeS !== undefined && spec.burnTimeS !== null) {
    burnTimeS = finite('spec.burnTimeS', spec.burnTimeS, 0, 1e7);
    if (mdot * burnTimeS > m0 - 1e-9) {
      throw new RangeError(`RocketTrajectory: 燃料 ${(m0 - md).toExponential(3)} kg 不够烧 ${burnTimeS} s（需 ${(mdot * burnTimeS).toExponential(3)} kg）`);
    }
  } else {
    burnTimeS = (m0 - md) / mdot;
  }
  let program: Readonly<PitchProgram> | null = null;
  if (spec.pitchProgram !== undefined && spec.pitchProgram !== null) {
    const p = spec.pitchProgram;
    if (typeof p !== 'object') throw new TypeError('RocketTrajectory: spec.pitchProgram 须为对象或 null');
    const startS = finite('spec.pitchProgram.startS', p.startS, 0, 1e7);
    const endS = finite('spec.pitchProgram.endS', p.endS, startS, 1e7, false);
    const endDeg = finite('spec.pitchProgram.endDeg', p.endDeg, 0, 90);
    program = Object.freeze({ startS, endS, endDeg });
  }
  return Object.freeze({
    liftoffMassKg: m0, dryMassKg: md, thrustN: thrust, ispS: isp, burnTimeS, cdA,
    pitchProgram: program, gravity, stepS,
    massFlowKgS: mdot, exhaustVelocityMps: ve,
    burnoutMassKg: m0 - mdot * burnTimeS,
    thrustToWeight: thrust / (m0 * gravity),
  });
}

// ── 标准大气 ───────────────────────────────────────────────────────────────────

/** ISA 分层：[底高 m, 底温 K, 温度梯度 K/m, 底压 Pa]。 */
const ISA_LAYERS: ReadonlyArray<readonly [number, number, number, number]> = [
  [0, 288.15, -0.0065, 101325],
  [11000, 216.65, 0, 22632.06],
  [20000, 216.65, 0.001, 5474.889],
  [32000, 228.65, 0.0028, 868.0187],
  [47000, 270.65, 0, 110.9063],
  [51000, 270.65, -0.0028, 66.93887],
  [71000, 214.65, -0.002, 3.956420],
];
/** 顶层高度（m）。 */
const ISA_TOP_M = 86000;
/** 顶层以上的指数外插标高（m）。 */
const ISA_EXTRAP_SCALE_M = 7000;

/**
 * ICAO 标准大气（几何高 ≈ 位势高，86 km 内误差 < 0.5%）：T / p / ρ / 声速。
 * 86 km 以上温度取顶层值、压强按 7 km 标高指数外插。
 */
export function standardAtmosphere(altitudeM: number): AtmosphereState {
  const h = finite('altitudeM', altitudeM, -5e3, 1e7);
  if (h < 0) {
    // 海平面以下按第一层向下外插（死海 / 发射井用）
    const T = 288.15 - 0.0065 * h;
    const p = 101325 * Math.pow(T / 288.15, -STANDARD_GRAVITY / (AIR_R * -0.0065));
    return { temperatureK: T, pressurePa: p, densityKgM3: p / (AIR_R * T), soundSpeedMps: Math.sqrt(AIR_GAMMA * AIR_R * T) };
  }
  if (h >= ISA_TOP_M) {
    const top = standardAtmosphere(ISA_TOP_M - 1);
    const p = top.pressurePa * Math.exp(-(h - (ISA_TOP_M - 1)) / ISA_EXTRAP_SCALE_M);
    return { temperatureK: top.temperatureK, pressurePa: p, densityKgM3: p / (AIR_R * top.temperatureK), soundSpeedMps: top.soundSpeedMps };
  }
  for (let i = 0; i < ISA_LAYERS.length; i++) {
    const [h0, t0, lapse, p0] = ISA_LAYERS[i];
    const h1 = i + 1 < ISA_LAYERS.length ? ISA_LAYERS[i + 1][0] : ISA_TOP_M;
    if (h < h1 || i === ISA_LAYERS.length - 1) {
      const T = t0 + lapse * (h - h0);
      let p: number;
      if (lapse === 0) {
        p = p0 * Math.exp(-STANDARD_GRAVITY * (h - h0) / (AIR_R * t0));
      } else {
        p = p0 * Math.pow(T / t0, -STANDARD_GRAVITY / (AIR_R * lapse));
      }
      return { temperatureK: T, pressurePa: p, densityKgM3: p / (AIR_R * T), soundSpeedMps: Math.sqrt(AIR_GAMMA * AIR_R * T) };
    }
  }
  // 不可达：上面的循环最后一层必然返回
  throw new Error('RocketTrajectory: standardAtmosphere 未命中任何层');
}

/** 程序转弯角 φ(t)（°，自竖直起算）。 */
export function pitchAngleDeg(program: Readonly<PitchProgram> | null, tS: number): number {
  if (!program) return 0;
  if (tS <= program.startS) return 0;
  if (tS >= program.endS) return program.endDeg;
  const s = (tS - program.startS) / (program.endS - program.startS);
  return program.endDeg * s * s * (3 - 2 * s);
}

// ── 弹道积分 ───────────────────────────────────────────────────────────────────

/** 内部状态 [x, h, vx, vh, m]。 */
type Y = Float64Array<ArrayBuffer>;

/** RK4 临时量（模块级复用：同步、单线程，无重入）。 */
const K1 = new Float64Array(new ArrayBuffer(5 * 8));
const K2 = new Float64Array(new ArrayBuffer(5 * 8));
const K3 = new Float64Array(new ArrayBuffer(5 * 8));
const K4 = new Float64Array(new ArrayBuffer(5 * 8));
const YT = new Float64Array(new ArrayBuffer(5 * 8));

function thrustOnAt(spec: ResolvedRocketSpec, t: number, m: number): boolean {
  return t < spec.burnTimeS && m > spec.burnoutMassKg - 1e-12;
}

/** 导数 dy/dt 写入 `out`（分配无关）。`thrustOverride` 给出时覆盖该级的推力开关（关机时刻的左极限）。 */
function derivative(spec: ResolvedRocketSpec, t: number, y: Y, out: Y, thrustOverride?: boolean): void {
  const vx = y[2];
  const vh = y[3];
  const m = y[4];
  const thrustOn = thrustOverride ?? thrustOnAt(spec, t, m);
  const phi = (pitchAngleDeg(spec.pitchProgram, t) * Math.PI) / 180;
  let ax = 0;
  let ah = -spec.gravity;
  let dm = 0;
  if (thrustOn) {
    const a = spec.thrustN / m;
    ax += a * Math.sin(phi);
    ah += a * Math.cos(phi);
    dm = -spec.massFlowKgS;
  }
  const speed = Math.hypot(vx, vh);
  if (spec.cdA > 0 && speed > 0) {
    const rho = standardAtmosphere(y[1]).densityKgM3;
    const k = (0.5 * rho * speed * spec.cdA) / m; // 阻力加速度 = k · v
    ax -= k * vx;
    ah -= k * vh;
  }
  out[0] = vx;
  out[1] = vh;
  out[2] = ax;
  out[3] = ah;
  out[4] = dm;
}

function rk4Step(spec: ResolvedRocketSpec, t: number, y: Y, h: number, endThrustOn?: boolean): Y {
  derivative(spec, t, y, K1);
  for (let i = 0; i < 5; i++) YT[i] = y[i] + 0.5 * h * K1[i];
  derivative(spec, t + 0.5 * h, YT, K2);
  for (let i = 0; i < 5; i++) YT[i] = y[i] + 0.5 * h * K2[i];
  derivative(spec, t + 0.5 * h, YT, K3);
  for (let i = 0; i < 5; i++) YT[i] = y[i] + h * K3[i];
  // 末级按「步末推力开关」取值：步正好停在关机时刻时取左极限（推力仍开），下一步的 k1 取右极限
  derivative(spec, t + h, YT, K4, endThrustOn ?? thrustOnAt(spec, t + h, YT[4]));
  const out = new Float64Array(new ArrayBuffer(5 * 8));
  for (let i = 0; i < 5; i++) out[i] = y[i] + (h / 6) * (K1[i] + 2 * K2[i] + 2 * K3[i] + K4[i]);
  // 台架钳制：推重比不足时火箭留在地面（h < 0 且 vₕ < 0）
  if (out[1] < 0 && out[3] < 0) {
    out[1] = 0;
    out[3] = 0;
    if (out[0] < 0) { out[0] = 0; out[2] = 0; }
  }
  // 质量不会被积分器推过干质量
  if (out[4] < spec.burnoutMassKg) out[4] = spec.burnoutMassKg;
  return out;
}

function initialState(spec: ResolvedRocketSpec): Y {
  const y = new Float64Array(new ArrayBuffer(5 * 8));
  y[4] = spec.liftoffMassKg;
  return y;
}

/** 从 `t0` 的状态 `y` 推进到 `t1`（定步长 + 末短步）。返回 `[y1, t1]`。 */
function advance(spec: ResolvedRocketSpec, y: Y, t0: number, t1: number): Y {
  let t = t0;
  let cur = y;
  const step = spec.stepS;
  const tb = spec.burnTimeS;
  let guard = 0;
  while (t < t1) {
    // 网格点：t + step、终点、以及关机时刻（推力在这里不连续，RK4 必须在它两侧分开积分，
    // 否则跨越关机的那一步会按「推力在整个步内光滑变化」外推 → 关机速度偏差 ~1 m/s）
    let next = Math.min(t + step, t1);
    let endsAtBurnout = false;
    if (t < tb && next >= tb) { next = tb; endsAtBurnout = true; }
    const h = next - t;
    cur = rk4Step(spec, t, cur, h, endsAtBurnout ? true : undefined);
    t = next;
    if (++guard > 1e8) throw new RangeError('RocketTrajectory: 推进步数超过 1e8（时段太长或步长太小）');
  }
  return cur;
}

function toState(spec: ResolvedRocketSpec, t: number, y: Y): AscentState {
  const [x, h, vx, vh, m] = y;
  const speed = Math.hypot(vx, vh);
  const atm = standardAtmosphere(h);
  const thrustOn = t < spec.burnTimeS && m > spec.burnoutMassKg - 1e-12;
  const drag = spec.cdA > 0 && speed > 0 ? 0.5 * atm.densityKgM3 * speed * speed * spec.cdA : 0;
  const gamma = speed > 0 ? (Math.atan2(vh, vx) * 180) / Math.PI : 90;
  return {
    tS: t,
    downrangeM: x,
    altitudeM: h,
    vxDOWNRANGEMps: vx,
    vUpMps: vh,
    speedMps: speed,
    flightPathAngleDeg: gamma,
    pitchDeg: pitchAngleDeg(spec.pitchProgram, t),
    massKg: m,
    thrustOn,
    phase: thrustOn ? 'burn' : 'coast',
    airDensityKgM3: atm.densityKgM3,
    mach: speed / atm.soundSpeedMps,
    dynamicPressurePa: 0.5 * atm.densityKgM3 * speed * speed,
    dragN: drag,
  };
}

/**
 * 起飞后 `tS` 秒的飞行状态（自静止起飞，确定性：同一 spec 同一 t 结果逐位相同）。
 * @param spec 火箭参数
 * @param tS 时刻（s，≥ 0）
 */
export function launchAscent(spec: RocketSpec, tS: number): AscentState {
  const r = resolveRocketSpec(spec);
  const t = finite('tS', tS, 0, APOGEE_SEARCH_MAX_S * 5);
  if (t === 0) return toState(r, 0, initialState(r));
  // 按「整数步 + 末短步」推进：任何 t 都从同一网格出发，相邻 t 的结果只差末步
  return toState(r, t, advance(r, initialState(r), 0, t));
}

/** 关机点状态（= `launchAscent(spec, burnTimeS)`）。 */
export function burnoutState(spec: RocketSpec): AscentState {
  const r = resolveRocketSpec(spec);
  return toState(r, r.burnTimeS, advance(r, initialState(r), 0, r.burnTimeS));
}

/** `tS` 时刻的下游距离（m）。 */
export function downrange(spec: RocketSpec, tS: number): number {
  return launchAscent(spec, tS).downrangeM;
}

/**
 * 等时长采样轨迹（起点 0、末点 `tEndS`；增量推进，不重复积分）。
 */
export function sampleTrajectory(spec: RocketSpec, tEndS: number, stepS = 1): TrajectorySamples {
  const r = resolveRocketSpec(spec);
  const tEnd = finite('tEndS', tEndS, 0, APOGEE_SEARCH_MAX_S, false);
  const step = finite('stepS', stepS, 1e-6, 1e6, false);
  const n = Math.max(1, Math.ceil(tEnd / step - 1e-9)) + 1;
  if (n > 5_000_000) throw new RangeError(`RocketTrajectory: 采样点数 ${n} 超过上限（stepS 太小）`);
  const out: TrajectorySamples = {
    tS: new Float64Array(new ArrayBuffer(n * 8)),
    downrangeM: new Float64Array(new ArrayBuffer(n * 8)),
    altitudeM: new Float64Array(new ArrayBuffer(n * 8)),
    speedMps: new Float64Array(new ArrayBuffer(n * 8)),
    mach: new Float64Array(new ArrayBuffer(n * 8)),
    dynamicPressurePa: new Float64Array(new ArrayBuffer(n * 8)),
    massKg: new Float64Array(new ArrayBuffer(n * 8)),
    pitchDeg: new Float64Array(new ArrayBuffer(n * 8)),
    thrustOn: new Uint8Array(new ArrayBuffer(n)),
  };
  let y = initialState(r);
  let t = 0;
  for (let k = 0; k < n; k++) {
    const tk = k === n - 1 ? tEnd : k * step;
    if (k > 0) {
      y = advance(r, y, t, tk);
      t = tk;
    }
    const s = toState(r, tk, y);
    out.tS[k] = s.tS;
    out.downrangeM[k] = s.downrangeM;
    out.altitudeM[k] = s.altitudeM;
    out.speedMps[k] = s.speedMps;
    out.mach[k] = s.mach;
    out.dynamicPressurePa[k] = s.dynamicPressurePa;
    out.massKg[k] = s.massKg;
    out.pitchDeg[k] = s.pitchDeg;
    out.thrustOn[k] = s.thrustOn ? 1 : 0;
  }
  return out;
}

/**
 * 最高点（vₕ = 0 的时刻，二分求根）：先 1 s 粗步找到 vₕ 由正转负的区间，再二分到 |vₕ| < 1e-9 m/s。
 * 粗步超过 {@link APOGEE_SEARCH_MAX_S} 仍未回落 → 取该时刻（`apogeeReached = false`）。
 */
export function apogee(spec: RocketSpec): AscentState & { apogeeReached: boolean } {
  const r = resolveRocketSpec(spec);
  let y = initialState(r);
  let t = 0;
  let prevT = 0;
  let prevVup = 0;
  let reached = false;
  while (t < APOGEE_SEARCH_MAX_S) {
    prevT = t;
    prevVup = y[3];
    const next = Math.min(t + 1, APOGEE_SEARCH_MAX_S);
    y = advance(r, y, t, next);
    t = next;
    if (y[3] <= 0 && prevVup > 0) { reached = true; break; }
    if (y[3] <= 0 && prevVup <= 0 && t > r.burnTimeS + 2) break; // 从未起飞（推重比不足）
  }
  if (!reached) return { ...toState(r, t, y), apogeeReached: false };
  let lo = prevT;
  let hi = t;
  // lo 处 vₕ > 0，hi 处 vₕ ≤ 0
  let yLo = advance(r, initialState(r), 0, lo);
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    const yMid = advance(r, yLo, lo, mid);
    if (Math.abs(yMid[3]) < 1e-9 || mid === lo || mid === hi) {
      return { ...toState(r, mid, yMid), apogeeReached: true };
    }
    if (yMid[3] > 0) { lo = mid; yLo = yMid; } else { hi = mid; }
  }
  return { ...toState(r, lo, yLo), apogeeReached: true };
}

/**
 * 主动段 / 滑行段摘要：关机点、最高点、最大马赫（及时刻）、最大动压（及时刻）。采样步长 `sampleStepS`（缺省 0.5 s）。
 */
export function ascentSummary(spec: RocketSpec, sampleStepS = 0.5): AscentSummary {
  const ap = apogee(spec);
  const tEnd = ap.apogeeReached ? ap.tS + 60 : Math.min(ap.tS, 3600);
  const samples = sampleTrajectory(spec, tEnd, sampleStepS);
  let maxMach = 0;
  let maxMachT = 0;
  let maxQ = 0;
  let maxQT = 0;
  for (let k = 0; k < samples.tS.length; k++) {
    if (samples.mach[k] > maxMach) { maxMach = samples.mach[k]; maxMachT = samples.tS[k]; }
    if (samples.dynamicPressurePa[k] > maxQ) { maxQ = samples.dynamicPressurePa[k]; maxQT = samples.tS[k]; }
  }
  return {
    burnout: burnoutState(spec),
    apogee: ap,
    coastTimeS: ap.tS - resolveRocketSpec(spec).burnTimeS,
    maxMach,
    maxMachTimeS: maxMachT,
    maxDynamicPressurePa: maxQ,
    maxDynamicPressureTimeS: maxQT,
    sampleStepS,
  };
}

// ── 切平面 → 球面 ───────────────────────────────────────────────────────────────

/**
 * 把切平面弹道点 (下游弧长, 高度) 放到球面：以 `up`（发射点径向单位向量）与 `downrange`
 * （发射方向的水平单位向量）张成大圆，圆心角 θ = 弧长 / R，位置 = (R + h)·(up·cosθ + n·sinθ)，
 * n = downrange 去掉径向分量后归一化。于是 |位置| = R + h 精确成立，径向夹角 = θ 精确成立。
 * @returns ECEF 米制坐标 [x, y, z]
 */
export function ascentPointOnSphere(
  earthRadiusM: number,
  up: readonly [number, number, number],
  downrange: readonly [number, number, number],
  downrangeM: number,
  altitudeM: number,
): [number, number, number] {
  const R = finite('earthRadiusM', earthRadiusM, 1, 1e9, false);
  const s = finite('downrangeM', downrangeM, -Math.PI * R, Math.PI * R);
  const h = finite('altitudeM', altitudeM, -R, 1e9);
  const ul = Math.hypot(up[0], up[1], up[2]);
  if (!(ul > 0)) throw new RangeError('RocketTrajectory: up 不能为零向量');
  const ux = up[0] / ul, uy = up[1] / ul, uz = up[2] / ul;
  const dot = downrange[0] * ux + downrange[1] * uy + downrange[2] * uz;
  let nx = downrange[0] - dot * ux;
  let ny = downrange[1] - dot * uy;
  let nz = downrange[2] - dot * uz;
  const nl = Math.hypot(nx, ny, nz);
  if (!(nl > 1e-12)) throw new RangeError('RocketTrajectory: downrange 与 up 平行，无法确定大圆');
  nx /= nl; ny /= nl; nz /= nl;
  const theta = s / R;
  const c = Math.cos(theta);
  const sn = Math.sin(theta);
  const rad = R + h;
  return [rad * (ux * c + nx * sn), rad * (uy * c + ny * sn), rad * (uz * c + nz * sn)];
}

export default {
  STANDARD_GRAVITY,
  EARTH_RADIUS_M,
  APOGEE_SEARCH_MAX_S,
  resolveRocketSpec,
  standardAtmosphere,
  pitchAngleDeg,
  launchAscent,
  burnoutState,
  downrange,
  sampleTrajectory,
  apogee,
  ascentSummary,
  ascentPointOnSphere,
};
