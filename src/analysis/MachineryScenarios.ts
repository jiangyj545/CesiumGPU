/**
 * MachineryScenarios — 施工机械组合场景：在 {@link RigidBodyWorld}（局部 ENU 米制确定性刚体世界）
 * 之上叠加「运动学部件轨迹 + 专项约束 + 结构几何描述」，供 133 页「物理步进 → 图元同步」。
 *
 * 四个场景（工厂函数返回同一接口 {@link MachineryScenario}）：
 * - {@link createCraneLiftScenario} 塔吊吊装：吊点（小车沿起重臂往复 + 塔身回转）按轨迹运动，
 *   吊物是动力刚体，吊索用位置式距离约束（绳长不可伸长；绳松弛时不约束）——吊点加速时吊物摆振。
 * - {@link createExcavatorDigScenario} 挖掘机铲斗—土堆：土堆 = 预堆好的密堆积颗粒球，未扰动的颗粒是
 *   **静态**刚体（刚性障碍）；铲斗是运动学盒体，每步先把铲斗影响半径内的颗粒切成动态再步物理——被扰动
 *   的颗粒沿斗壁 / 堆面滑动、相互碰撞，停稳 0.4 s 后冻结回静态（散体近似，扰动只限铲斗附近）。
 *   颗粒间切向摩擦在 `world.step` 之前做：有支撑的颗粒预补偿重力的切向分量（静摩擦 + 休止角），
 *   其余接触做粘性衰减（底座只有地形摩擦、没有球-球摩擦）。
 * - {@link createTbmAdvanceScenario} 盾构前进 + 出渣：盾构沿 +x 掘进，刀盘前方底部按固定节拍生成渣土球，
 *   落到倾角 5 % 的传送带（用 `terrainHeightFn` 把带面建成带软侧壁的斜面）上向后输送，带端落下成堆；
 *   带面接触的渣土被「皮带拖拽」后处理拉向带速。渣土数封顶，超出回收最老的休眠渣土。
 * - {@link createVehicleConvoyScenario} 车队过桥：{@link BridgeLoadSolver} 解一阶模态挠度；车辆
 *   x 由求解器位置驱动（运动学），z 为动力（重力 + 以「挠曲后的桥面」为地形的接触），所以车身随
 *   桥面下沉；双向车道各 3 辆循环过桥。
 *
 * ## 约定
 * - 坐标系 = 局部 ENU 米制（x 东、y 北、z 上），与 `RigidBodyWorld` 一致；场地原点由页面选（武汉附近平地）。
 * - `step(dt)` 把 dt 切成 ≤ 1/60 s 的子步（确定性 + 稳定），每子步：运动学轨迹 → `world.step(h)` → 约束后处理。
 * - `parts()` 给出**当前**全部结构部件的位姿（含运动学部件），页面按 id 建一次图元、每帧写矩阵。
 * - 所有随机量走种子 PRNG（Mulberry32），同参数同输入 → 逐位相同。
 *
 * @example
 * ```ts
 * const sc = createCraneLiftScenario();
 * for (let i = 0; i < 300; i++) sc.step(1 / 60);
 * const parts = sc.parts();           // 结构部件（含当前位姿）
 * for (const b of sc.world.bodies) {} // 物理刚体（吊物）
 * ```
 */

import {
  BridgeLoadSolver,
  RigidBodyWorld,
  type LocalTerrainFn,
  type RigidBody,
} from '../physics/RigidBodyWorld';

/** 三维向量（局部 ENU，米）。 */
export type EnuVec3 = [number, number, number];
/** 局部基（行 = 部件局部 X / Y / Z 轴在 ENU 中的方向，单位正交）。 */
export type EnuBasis = [EnuVec3, EnuVec3, EnuVec3];

/** 结构部件（页面据 shape / center / size / basis 画图元）。 */
export interface MachineryPart {
  id: string;
  shape: 'box' | 'cylinder';
  /** 中心 [x,y,z]（米）。 */
  center: EnuVec3;
  /** box：全尺寸 [sx,sy,sz]；cylinder：[半径, 半径, 长度]（轴向 = 局部 Z）。 */
  size: EnuVec3;
  /** 局部基；缺省单位阵（局部 Z = 世界 z）。 */
  basis?: EnuBasis;
  /** RGB 0..1。 */
  color: EnuVec3;
  /** 半透明部件（驾驶室玻璃等）：页面走 `addTransparentPrimitive`。 */
  translucent?: boolean;
  alpha?: number;
}

/** 动态连线（吊索）：从 from 到 to 的细圆柱，半径 radiusM。 */
export interface MachineryLink {
  from: EnuVec3;
  to: EnuVec3;
  radiusM: number;
  color: EnuVec3;
}

export interface MachineryMetrics {
  [name: string]: number;
}

export interface MachineryScenario {
  readonly id: string;
  readonly label: string;
  /** 物理世界（`reset()` 会换成新实例——页面在 reset 后重新读 `world.bodies`）。 */
  readonly world: RigidBodyWorld;
  /** 场地范围 [xmin, ymin, xmax, ymax]（米）。 */
  readonly extent: [number, number, number, number];
  /** 场景内经过的时间（秒）。 */
  readonly timeSec: number;
  /** 推进 dt 秒（内部切子步）。非正 / 非有限数忽略。 */
  step(dt: number): void;
  /** 当前全部结构部件的位姿。 */
  parts(): MachineryPart[];
  /** 当前动态连线。 */
  links(): MachineryLink[];
  metrics(): MachineryMetrics;
  reset(): void;
}

// ── 小工具 ───────────────────────────────────────────────────────────────────

/** Mulberry32 种子 PRNG（与 RigidBodyWorld 同算法，跨机器逐位可复现）。 */
function mulberry32(seed: number): () => number {
  let a = (seed >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function smoothstep01(x: number): number {
  const s = Math.max(0, Math.min(1, x));
  return s * s * (3 - 2 * s);
}

function lerp3(a: EnuVec3, b: EnuVec3, s: number): EnuVec3 {
  return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
}

function sub3(a: EnuVec3, b: EnuVec3): EnuVec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function cross3(a: EnuVec3, b: EnuVec3): EnuVec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function norm3(a: EnuVec3): EnuVec3 {
  const len = Math.hypot(a[0], a[1], a[2]);
  if (!(len > 1e-12)) throw new RangeError('MachineryScenarios: 零向量不能归一化');
  return [a[0] / len, a[1] / len, a[2] / len];
}

function positiveOr(value: number | undefined, fallback: number, name: string): number {
  if (value === undefined) return fallback;
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(`MachineryScenarios: ${name} 必须是正的有限数`);
  }
  return value;
}

function nonNegOr(value: number | undefined, fallback: number, name: string): number {
  if (value === undefined) return fallback;
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError(`MachineryScenarios: ${name} 必须是非负有限数`);
  }
  return value;
}

function finiteOr(value: number | undefined, fallback: number, name: string): number {
  if (value === undefined) return fallback;
  if (!Number.isFinite(value)) {
    throw new RangeError(`MachineryScenarios: ${name} 必须是有限数`);
  }
  return value;
}

/** 以 `axis` 为局部 Z 的正交基（局部 X 取 axis × 参考向量的垂直方向）。 */
export function basisFromAxis(axis: EnuVec3): EnuBasis {
  const a = norm3(axis);
  const helper: EnuVec3 = Math.abs(a[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const u = norm3(cross3(helper, a));
  const v = cross3(a, u);
  return [u, v, a];
}

/** 绕 z 轴转 `theta`（塔身回转）。 */
export function basisRotZ(theta: number): EnuBasis {
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  return [
    [c, s, 0],
    [-s, c, 0],
    [0, 0, 1],
  ];
}

/** 绕 y 轴转 `theta`（铲斗翻转；局部 X 向 +z 方向卷）。 */
export function basisRotY(theta: number): EnuBasis {
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  return [
    [c, 0, -s],
    [0, 1, 0],
    [s, 0, c],
  ];
}

/** 两点之间的圆柱部件（轴向 = b − a）。 */
export function cylinderBetween(
  id: string, a: EnuVec3, b: EnuVec3, radiusM: number, color: EnuVec3,
): MachineryPart {
  const d = sub3(b, a);
  const len = Math.hypot(d[0], d[1], d[2]);
  if (!(len > 1e-9)) throw new RangeError(`MachineryScenarios: 部件 ${id} 的两端重合`);
  return {
    id,
    shape: 'cylinder',
    center: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2],
    size: [radiusM, radiusM, len],
    basis: basisFromAxis(d),
    color,
  };
}

function applyBasis(basis: EnuBasis | undefined, v: EnuVec3): EnuVec3 {
  if (!basis) return [v[0], v[1], v[2]];
  return [
    basis[0][0] * v[0] + basis[1][0] * v[1] + basis[2][0] * v[2],
    basis[0][1] * v[0] + basis[1][1] * v[1] + basis[2][1] * v[2],
    basis[0][2] * v[0] + basis[1][2] * v[1] + basis[2][2] * v[2],
  ];
}

/**
 * 平面两连杆（动臂—斗杆）逆运动学：肩 `a`、杆长 l1 / l2、末端目标 `t`（均为 x–z 平面坐标）。
 * 目标够得着时末端落在 t 上；够不着时沿肩→目标方向伸直并钳在 [|l1−l2|, l1+l2] 内。
 * 取「肘在上」解（动臂上抬姿态）。
 * @returns 肘点、末端、肩→目标距离与最大伸距之比（1 = 伸直）
 */
export function twoLinkIk(
  a: [number, number], l1: number, l2: number, t: [number, number],
): { elbow: [number, number]; end: [number, number]; reachRatio: number } {
  if (!(l1 > 0) || !(l2 > 0)) throw new RangeError('MachineryScenarios: 杆长必须是正数');
  const dx = t[0] - a[0];
  const dz = t[1] - a[1];
  const rawDist = Math.hypot(dx, dz);
  const maxReach = l1 + l2;
  const minReach = Math.abs(l1 - l2);
  const dist = Math.max(Math.min(rawDist, maxReach), minReach) || 1e-9;
  const phi = Math.atan2(dz, dx);
  const cosAlpha = Math.max(-1, Math.min(1, (dist * dist + l1 * l1 - l2 * l2) / (2 * dist * l1)));
  const alpha = Math.acos(cosAlpha);
  const elbow: [number, number] = [
    a[0] + l1 * Math.cos(phi + alpha),
    a[1] + l1 * Math.sin(phi + alpha),
  ];
  const end: [number, number] = [a[0] + dx * (dist / (rawDist || 1)), a[1] + dz * (dist / (rawDist || 1))];
  return { elbow, end, reachRatio: dist / maxReach };
}

/**
 * 位置式吊索约束：刚体到吊点距离不得超过绳长。超过 → 投影回球面并去掉向外的径向速度；
 * 切向速度按阻尼衰减（每秒比例）。绳松弛（距离 < 绳长）时不约束。
 * @returns 摆角（rad，吊索与竖直向下方向的夹角）
 */
export function applyRopeConstraint(
  body: RigidBody, pivot: EnuVec3, ropeLengthM: number, dampingPerSec: number, h: number,
): number {
  const dx = body.x - pivot[0];
  const dy = body.y - pivot[1];
  const dz = body.z - pivot[2];
  const dist = Math.hypot(dx, dy, dz);
  if (!(dist > 1e-9)) return 0;
  if (dist > ropeLengthM) {
    const k = ropeLengthM / dist;
    body.x = pivot[0] + dx * k;
    body.y = pivot[1] + dy * k;
    body.z = pivot[2] + dz * k;
    const nx = dx / dist;
    const ny = dy / dist;
    const nz = dz / dist;
    const radial = body.vx * nx + body.vy * ny + body.vz * nz;
    const tx = body.vx - radial * nx;
    const ty = body.vy - radial * ny;
    const tz = body.vz - radial * nz;
    const keep = Math.max(0, 1 - dampingPerSec * h);
    const keptRadial = radial > 0 ? 0 : radial;
    body.vx = keptRadial * nx + tx * keep;
    body.vy = keptRadial * ny + ty * keep;
    body.vz = keptRadial * nz + tz * keep;
  }
  return Math.atan2(Math.hypot(dx, dy), -dz);
}

// ── 基类 ─────────────────────────────────────────────────────────────────────

const SUBSTEP_SEC = 1 / 60;

abstract class ScenarioBase implements MachineryScenario {
  abstract readonly id: string;
  abstract readonly label: string;
  abstract readonly extent: [number, number, number, number];

  private _world: RigidBodyWorld = new RigidBodyWorld();
  private _timeSec = 0;

  get world(): RigidBodyWorld {
    return this._world;
  }

  get timeSec(): number {
    return this._timeSec;
  }

  reset(): void {
    this._timeSec = 0;
    this.build();
  }

  step(dt: number): void {
    if (!Number.isFinite(dt) || dt <= 0) return;
    const n = Math.max(1, Math.ceil(dt / SUBSTEP_SEC));
    const h = dt / n;
    for (let i = 0; i < n; i++) {
      this._timeSec += h;
      this.substep(h);
    }
  }

  /** 子类在 build 里必须先调 `setWorld`。 */
  protected setWorld(world: RigidBodyWorld): void {
    this._world = world;
  }

  protected abstract build(): void;
  protected abstract substep(h: number): void;
  abstract parts(): MachineryPart[];
  abstract links(): MachineryLink[];
  abstract metrics(): MachineryMetrics;
}

// ── 1. 塔吊吊装 ─────────────────────────────────────────────────────────────

export interface CraneLiftOptions {
  /** 塔身顶面高（米）。缺省 41。 */
  mastTopM?: number;
  /** 起重臂长（米，+x 方向）。缺省 30。 */
  jibLengthM?: number;
  /** 平衡臂长（米，−x 方向）。缺省 10。 */
  counterJibLengthM?: number;
  /** 主吊索长（米）。缺省 12。 */
  ropeLengthM?: number;
  /** 副吊索长（臂端副钩，米）。缺省 16。 */
  auxRopeLengthM?: number;
  /** 主吊物质量（kg）。缺省 1500。 */
  loadMassKg?: number;
  /** 小车行程 [最小, 最大]（沿臂方向，米）。缺省 [6, 18]。 */
  trolleyTravelM?: [number, number];
  /** 小车往复周期（秒）。缺省 20。 */
  trolleyPeriodSec?: number;
  /** 塔身回转幅度（rad）。缺省 0.6（±34°）。 */
  slewAmplitudeRad?: number;
  /** 回转周期（秒）。缺省 45。 */
  slewPeriodSec?: number;
  /** 吊索摆动阻尼（1/s）。缺省 0.05。 */
  ropeDampingPerSec?: number;
}

interface CraneResolved {
  mastTop: number;
  jibLen: number;
  counterLen: number;
  ropeLen: number;
  auxRopeLen: number;
  loadMass: number;
  travelMin: number;
  travelMax: number;
  trolleyPeriod: number;
  slewAmp: number;
  slewPeriod: number;
  damping: number;
}

function resolveCrane(o: CraneLiftOptions): CraneResolved {
  const travelMin = positiveOr(o.trolleyTravelM?.[0], 6, 'trolleyTravelM[0]');
  const travelMax = positiveOr(o.trolleyTravelM?.[1], 18, 'trolleyTravelM[1]');
  if (travelMax < travelMin) throw new RangeError('MachineryScenarios: trolleyTravelM 不能递减（相等 = 小车不动）');
  const jibLen = positiveOr(o.jibLengthM, 30, 'jibLengthM');
  if (travelMax > jibLen - 1) throw new RangeError('MachineryScenarios: 小车行程超出起重臂');
  return {
    mastTop: positiveOr(o.mastTopM, 41, 'mastTopM'),
    jibLen,
    counterLen: positiveOr(o.counterJibLengthM, 10, 'counterJibLengthM'),
    ropeLen: positiveOr(o.ropeLengthM, 12, 'ropeLengthM'),
    auxRopeLen: positiveOr(o.auxRopeLengthM, 16, 'auxRopeLengthM'),
    loadMass: positiveOr(o.loadMassKg, 1500, 'loadMassKg'),
    travelMin,
    travelMax,
    trolleyPeriod: positiveOr(o.trolleyPeriodSec, 20, 'trolleyPeriodSec'),
    slewAmp: nonNegOr(o.slewAmplitudeRad, 0.6, 'slewAmplitudeRad'),
    slewPeriod: positiveOr(o.slewPeriodSec, 45, 'slewPeriodSec'),
    damping: nonNegOr(o.ropeDampingPerSec, 0.05, 'ropeDampingPerSec'),
  };
}

const YELLOW: EnuVec3 = [0.96, 0.76, 0.14];
const STEEL: EnuVec3 = [0.62, 0.66, 0.72];
const DARK: EnuVec3 = [0.2, 0.22, 0.25];
const CONCRETE: EnuVec3 = [0.72, 0.7, 0.66];
const LOAD_ORANGE: EnuVec3 = [0.95, 0.45, 0.12];

export class CraneLiftScenario extends ScenarioBase {
  readonly id = 'crane';
  readonly label = '塔吊吊装';
  readonly extent: [number, number, number, number] = [-14, -14, 22, 14];

  private readonly o: CraneResolved;
  private _trolleyX = 0;
  private _slew = 0;
  private _main: RigidBody | null = null;
  private _aux: RigidBody | null = null;
  private _swingMain = 0;
  private _swingAux = 0;

  constructor(options: CraneLiftOptions = {}) {
    super();
    this.o = resolveCrane(options);
    this.build();
  }

  /** 小车位置（沿臂，米）与回转角（rad）——纯时间函数，页面 / spec 可独立复算。 */
  kinematicsAt(tSec: number): { trolleyX: number; slew: number } {
    const { travelMin, travelMax, trolleyPeriod, slewAmp, slewPeriod } = this.o;
    const amp = (travelMax - travelMin) * 0.5;
    return {
      trolleyX: travelMin + amp * (1 - Math.cos((2 * Math.PI * tSec) / trolleyPeriod)),
      slew: slewAmp * Math.sin((2 * Math.PI * tSec) / slewPeriod),
    };
  }

  protected build(): void {
    this.setWorld(new RigidBodyWorld({ gravity: 9.81, airDrag: 0, terrainHeightFn: () => 0 }));
    this._trolleyX = 0;
    this._slew = 0;
    this._swingMain = 0;
    this._swingAux = 0;
    const k = this.kinematicsAt(0);
    this._trolleyX = k.trolleyX;
    this._slew = k.slew;
    const mainPivot = this.mainPivot();
    const auxPivot = this.auxPivot();
    this._main = this.world.addBody({
      id: 'load-main', shape: 'box',
      x: mainPivot[0], y: mainPivot[1], z: mainPivot[2] - this.o.ropeLen,
      mass: this.o.loadMass, radius: 1.25, halfExtents: [1.0, 0.75, MAIN_LOAD_HALF_H],
      restitution: 0.2, friction: 0.5, tag: 'load',
    });
    this._aux = this.world.addBody({
      id: 'load-aux', shape: 'box',
      x: auxPivot[0], y: auxPivot[1], z: auxPivot[2] - this.o.auxRopeLen,
      mass: this.o.loadMass * 0.4, radius: 0.95, halfExtents: [AUX_LOAD_HALF, AUX_LOAD_HALF, AUX_LOAD_HALF],
      restitution: 0.2, friction: 0.5, tag: 'load',
    });
  }

  /** 主吊点（小车下方）：臂上 `trolleyX` 处，随塔身回转。 */
  mainPivot(): EnuVec3 {
    return applyBasis(basisRotZ(this._slew), [this._trolleyX, 0, this.o.mastTop - 0.6]);
  }

  /** 副吊点（臂端副钩）。 */
  auxPivot(): EnuVec3 {
    return applyBasis(basisRotZ(this._slew), [this.o.jibLen - 2, 0, this.o.mastTop - 0.6]);
  }

  protected substep(h: number): void {
    const k = this.kinematicsAt(this.timeSec);
    this._trolleyX = k.trolleyX;
    this._slew = k.slew;
    this.world.step(h);
    if (this._main) this._swingMain = applyRopeConstraint(this._main, this.mainPivot(), this.o.ropeLen, this.o.damping, h);
    if (this._aux) this._swingAux = applyRopeConstraint(this._aux, this.auxPivot(), this.o.auxRopeLen, this.o.damping, h);
  }

  parts(): MachineryPart[] {
    const o = this.o;
    const slewBasis = basisRotZ(this._slew);
    const jibZ = o.mastTop + 1.6;
    const apexTop: EnuVec3 = [0, 0, o.mastTop + 5.8];
    const jibTip: EnuVec3 = applyBasis(slewBasis, [o.jibLen - 1, 0, jibZ + 0.7]);
    const counterTip: EnuVec3 = applyBasis(slewBasis, [-o.counterLen + 0.6, 0, jibZ + 0.7]);
    const parts: MachineryPart[] = [
      { id: 'crane-base', shape: 'box', center: [0, 0, 0.5], size: [4, 4, 1], color: CONCRETE },
      { id: 'crane-mast', shape: 'box', center: [0, 0, (o.mastTop + 1) / 2], size: [2, 2, o.mastTop - 1], color: YELLOW },
      { id: 'crane-slew-platform', shape: 'box', center: [0, 0, o.mastTop + 0.4], size: [3, 3, 0.8], color: DARK },
      { id: 'crane-apex', shape: 'box', center: [0, 0, o.mastTop + 2.9], size: [1.2, 1.2, 5.8], color: YELLOW },
      {
        id: 'crane-jib', shape: 'box',
        center: applyBasis(slewBasis, [o.jibLen / 2, 0, jibZ]), size: [o.jibLen, 1.2, 1.4],
        basis: slewBasis, color: YELLOW,
      },
      {
        id: 'crane-counter-jib', shape: 'box',
        center: applyBasis(slewBasis, [-o.counterLen / 2, 0, jibZ]), size: [o.counterLen, 1.2, 1.4],
        basis: slewBasis, color: YELLOW,
      },
      {
        id: 'crane-counterweight', shape: 'box',
        center: applyBasis(slewBasis, [-o.counterLen + 1.1, 0, jibZ - 0.9]), size: [2, 2.2, 1.6],
        basis: slewBasis, color: CONCRETE,
      },
      cylinderBetween('crane-tie-front', apexTop, jibTip, 0.08, STEEL),
      cylinderBetween('crane-tie-back', apexTop, counterTip, 0.08, STEEL),
      {
        id: 'crane-trolley', shape: 'box',
        center: applyBasis(slewBasis, [this._trolleyX, 0, o.mastTop - 0.2]), size: [1.6, 1.6, 0.8],
        basis: slewBasis, color: DARK,
      },
      { id: 'crane-operator-cab', shape: 'box', center: [1.9, 0.9, o.mastTop - 1.0], size: [1.6, 1.6, 2.0], color: [0.3, 0.55, 0.8], translucent: true, alpha: 0.7 },
    ];
    return parts;
  }

  links(): MachineryLink[] {
    const links: MachineryLink[] = [];
    if (this._main) {
      const p = this.mainPivot();
      const m = this._main;
      links.push({ from: [p[0], p[1], p[2] - 0.3], to: [m.x, m.y, m.z + MAIN_LOAD_HALF_H], radiusM: 0.07, color: DARK });
    }
    if (this._aux) {
      const p = this.auxPivot();
      const a = this._aux;
      links.push({ from: [p[0], p[1], p[2] - 0.3], to: [a.x, a.y, a.z + AUX_LOAD_HALF], radiusM: 0.06, color: DARK });
    }
    return links;
  }

  metrics(): MachineryMetrics {
    const m = this._main;
    const a = this._aux;
    const speed = m ? Math.hypot(m.vx, m.vy, m.vz) : 0;
    const g = this.world.gravity;
    const tension = m ? m.mass * (g * Math.cos(this._swingMain) + (speed * speed) / this.o.ropeLen) : 0;
    return {
      trolleyX: this._trolleyX,
      slewDeg: (this._slew * 180) / Math.PI,
      swingMainDeg: (this._swingMain * 180) / Math.PI,
      swingAuxDeg: (this._swingAux * 180) / Math.PI,
      loadHeightM: m ? m.z - MAIN_LOAD_HALF_H : 0,
      auxHeightM: a ? a.z - AUX_LOAD_HALF : 0,
      ropeTensionN: tension,
      naturalPeriodSec: 2 * Math.PI * Math.sqrt(this.o.ropeLen / g),
    };
  }
}

/** 主吊物半高 / 副吊物半边（米）。 */
const MAIN_LOAD_HALF_H = 0.6;
const AUX_LOAD_HALF = 0.5;

/** 塔吊吊装场景。 */
export function createCraneLiftScenario(options: CraneLiftOptions = {}): CraneLiftScenario {
  return new CraneLiftScenario(options);
}

// ── 2. 挖掘机铲斗—土堆 ──────────────────────────────────────────────────────

export interface ExcavatorDigOptions {
  /** 土堆底半径（米）。缺省 6.5。 */
  pileRadiusM?: number;
  /** 土堆高（米）。缺省 3.4（底角 27.7° < 休止角 40°，土堆自身稳定）。 */
  pileHeightM?: number;
  /** 颗粒半径（米）。缺省 0.5。 */
  grainRadiusM?: number;
  /** 颗粒半径抖动幅度（米，±）。缺省 0.015（大了会让初始密堆积重叠）。 */
  grainRadiusJitterM?: number;
  /** 土堆中心 x（米）。缺省 9。 */
  pileCenterX?: number;
  /** 颗粒间滑动摩擦系数（1/s，切向速度指数衰减率）。缺省 6。 */
  grainFrictionPerSec?: number;
  /** 休止角（度）：支撑接触法线与竖直夹角小于它的颗粒被静摩擦撑住，更大的坡面滑动。
   *  缺省 40（密堆积的接触法线与竖直夹角 = 35.26°，须大于它初始土堆才撑得住）。 */
  reposeAngleDeg?: number;
  /** 铲斗作业周期（秒）。缺省 22。 */
  bucketPeriodSec?: number;
  /** 是否作业（false = 铲斗停在起点、不唤醒颗粒）。缺省 true。 */
  digEnabled?: boolean;
  /** 种子。缺省 2026。 */
  seed?: number;
}

interface ExcavatorResolved {
  pileR: number;
  pileH: number;
  grainR: number;
  grainJitter: number;
  pileCx: number;
  friction: number;
  reposeRad: number;
  period: number;
  dig: boolean;
  seed: number;
}

function resolveExcavator(o: ExcavatorDigOptions): ExcavatorResolved {
  const grainR = positiveOr(o.grainRadiusM, 0.5, 'grainRadiusM');
  const jitter = o.grainRadiusJitterM ?? 0.015;
  if (!Number.isFinite(jitter) || jitter < 0 || jitter >= grainR * 0.5) {
    throw new RangeError('MachineryScenarios: grainRadiusJitterM 必须落在 [0, 颗粒半径/2)');
  }
  const period = positiveOr(o.bucketPeriodSec, 22, 'bucketPeriodSec');
  return {
    pileR: positiveOr(o.pileRadiusM, 6.5, 'pileRadiusM'),
    pileH: positiveOr(o.pileHeightM, 3.4, 'pileHeightM'),
    grainR,
    grainJitter: jitter,
    pileCx: finiteOr(o.pileCenterX, 9, 'pileCenterX'),
    friction: nonNegOr(o.grainFrictionPerSec, 6, 'grainFrictionPerSec'),
    reposeRad: (nonNegOr(o.reposeAngleDeg, 40, 'reposeAngleDeg') * Math.PI) / 180,
    period,
    dig: o.digEnabled ?? true,
    seed: o.seed ?? 2026,
  };
}

/** 铲斗路径关键点（x, z；y 恒 0）：S 起点 → A 切入 → B 收斗 → C 提升点。 */
const BUCKET_S: EnuVec3 = [1.5, 0, 4.2];
const BUCKET_A: EnuVec3 = [4.6, 0, 1.3];
const BUCKET_B: EnuVec3 = [9.8, 0, 0.95];
const BUCKET_C: EnuVec3 = [10.4, 0, 4.0];
/** 铲斗半尺寸与包围半径。 */
export const BUCKET_HALF: EnuVec3 = [1.1, 1.0, 0.7];
export const BUCKET_RADIUS = 1.3;
/** 动臂肩点、杆长（米）。 */
export const EXCAVATOR_SHOULDER: [number, number] = [0.5, 3.2];
export const EXCAVATOR_BOOM_LEN = 6.2;
export const EXCAVATOR_STICK_LEN = 4.6;

/** 铲斗位姿（中心 + 翻转角 rad）——周期 `period` 的分段平滑闭合路径。 */
export function bucketPose(tSec: number, period: number): { center: EnuVec3; curl: number; phase: string } {
  const u = (((tSec % period) + period) % period) / period;
  if (u < 0.12) {
    return { center: lerp3(BUCKET_S, BUCKET_A, smoothstep01(u / 0.12)), curl: 0, phase: 'approach' };
  }
  if (u < 0.42) {
    const s = (u - 0.12) / 0.3;
    return {
      center: [BUCKET_A[0] + (BUCKET_B[0] - BUCKET_A[0]) * s, 0, BUCKET_B[2] + (BUCKET_A[2] - BUCKET_B[2]) * (1 - s) * (1 - s)],
      curl: 0.25 * s,
      phase: 'dig',
    };
  }
  if (u < 0.62) {
    const s = smoothstep01((u - 0.42) / 0.2);
    return { center: lerp3(BUCKET_B, BUCKET_C, s), curl: 0.25 + 1.5 * s, phase: 'curl' };
  }
  if (u < 0.78) {
    return { center: [BUCKET_C[0], BUCKET_C[1], BUCKET_C[2]], curl: 1.75, phase: 'hold' };
  }
  const s = smoothstep01((u - 0.78) / 0.22);
  return { center: lerp3(BUCKET_C, BUCKET_S, s), curl: 1.75 * (1 - s), phase: 'return' };
}

export class ExcavatorDigScenario extends ScenarioBase {
  readonly id = 'excavator';
  readonly label = '挖掘机铲斗—土堆';
  readonly extent: [number, number, number, number] = [-5, -8, 17, 8];

  private readonly o: ExcavatorResolved;
  private _bucket: RigidBody | null = null;
  private _initial: Float64Array = new Float64Array(0);
  /** 每个刚体当前是否有接触（1/0，摩擦遍算出，供冻结回静态的判定）。 */
  private _supported: Uint8Array = new Uint8Array(0);
  /** 每个刚体「低速且有接触」的持续时间（秒）。 */
  private _still: Float32Array = new Float32Array(0);
  private _cycles = 0;
  private _phase = 'approach';

  constructor(options: ExcavatorDigOptions = {}) {
    super();
    this.o = resolveExcavator(options);
    this.build();
  }

  protected build(): void {
    this.setWorld(new RigidBodyWorld({ gravity: 9.81, airDrag: 0.01, terrainHeightFn: () => 0 }));
    const o = this.o;
    const rand = mulberry32(o.seed);
    const { pileR, pileH, grainR: r0, grainJitter, pileCx } = o;
    // 面心密堆积：偶数层 = 三角格 A 位（行距 s·√3/2，相邻行错开 s/2），奇数层 = A 层「上三角」坑位 B 位
    // （行 j 为偶数时重心 x = (i+1/2)s、奇数时 x = i·s；y = y_j + 行距/3——B 位自身也是三角格）；
    // 层间距 s·√(2/3)——每个球坐在下层三个球的坑里，三维距离 = s。s 取 2.08·r0 > 最大半径和
    //（2·(r0+抖动)），初始无重叠（初始重叠会在唤醒瞬间把整堆推开）。
    const spacing = 2.08 * r0;
    const rowGap = (spacing * Math.sqrt(3)) / 2;
    const layerGap = spacing * Math.sqrt(2 / 3);
    const maxRho0 = pileR * (1 - r0 / pileH) - r0 * 0.9;
    const rows = Math.max(1, Math.ceil((2 * maxRho0) / rowGap) + 2);
    const initial: number[] = [];
    const add = (x: number, y: number, z: number, maxRho: number): void => {
      if (Math.hypot(x, y) + r0 * 0.5 > maxRho) return;
      const r = r0 + (rand() - 0.5) * 2 * grainJitter;
      const px = pileCx + x + (rand() - 0.5) * 0.02;
      const py = y + (rand() - 0.5) * 0.02;
      const pz = z + (r - r0);
      this.world.addBody({
        id: `grain-${this.world.bodies.length}`, shape: 'sphere',
        x: px, y: py, z: pz, mass: 1100 * (4 / 3) * Math.PI * r * r * r, radius: r,
        restitution: 0.05, friction: 0.7, isStatic: true, tag: 'grain',
      });
      initial.push(px, py, pz);
    };
    for (let k = 0; ; k++) {
      const z = r0 + k * layerGap;
      if (z > pileH) break;
      const maxRho = pileR * (1 - z / pileH) - r0 * 0.9;
      if (maxRho <= 0) break;
      for (let j = 0; j < rows; j++) {
        const yA = -maxRho0 + (j + 0.5) * rowGap;
        const oddRow = j % 2 === 1;
        let xOff: number;
        let y: number;
        if (k % 2 === 0) {
          xOff = (oddRow ? 1 : 0) * spacing * 0.5;
          y = yA;
        } else {
          // 一律取「上三角」坑位（底边在行 j、顶点在行 j+1）：行 j 为偶数时重心 x = (i+1/2)s，奇数时 x = i·s
          xOff = oddRow ? 0 : spacing * 0.5;
          y = yA + rowGap / 3;
        }
        for (let i = Math.ceil((-maxRho - xOff) / spacing); i * spacing + xOff <= maxRho + 1e-9; i++) {
          add(i * spacing + xOff, y, z, maxRho);
        }
      }
    }
    this._initial = Float64Array.from(initial);
    this._bucket = this.world.addBody({
      id: 'bucket', shape: 'box', x: BUCKET_S[0], y: BUCKET_S[1], z: BUCKET_S[2],
      mass: 1, radius: BUCKET_RADIUS, halfExtents: [BUCKET_HALF[0], BUCKET_HALF[1], BUCKET_HALF[2]],
      restitution: 0.1, friction: 0.5, isStatic: true, tag: 'bucket',
    });
    this._supported = new Uint8Array(this.world.bodies.length);
    this._still = new Float32Array(this.world.bodies.length);
    this._cycles = 0;
    this._phase = 'approach';
  }

  protected substep(h: number): void {
    const bucket = this._bucket;
    if (!bucket) return;
    const pose = this.o.dig ? bucketPose(this.timeSec, this.o.period) : bucketPose(0, this.o.period);
    if (this.o.dig && pose.phase === 'approach' && this._phase !== 'approach') this._cycles++;
    this._phase = pose.phase;
    bucket.x = pose.center[0];
    bucket.y = pose.center[1];
    bucket.z = pose.center[2];
    bucket.sleeping = false;

    // 唤醒铲斗影响半径内的颗粒：静态 → 动态。未扰动的颗粒保持**静态**（底座里休眠刚体并不刚硬——
    // 配对解算照样推动它、冲量还会把它唤醒，扰动会顺着土堆传开；静态刚体才是刚性障碍）。
    if (this.o.dig) {
      const wakeR = BUCKET_RADIUS + 0.6;
      const bodies = this.world.bodies;
      for (let i = 0; i < bodies.length; i++) {
        const b = bodies[i];
        if (!b.isStatic || b.tag !== 'grain') continue;
        const dx = b.x - bucket.x;
        const dy = b.y - bucket.y;
        const dz = b.z - bucket.z;
        if (dx * dx + dy * dy + dz * dz < (wakeR + b.radius) * (wakeR + b.radius)) {
          b.isStatic = false;
          b.sleeping = false;
          this._still[i] = 0;
        }
      }
    }

    this.applyGrainFriction(h);       // 先做摩擦（预补偿这一步的重力切向分量）
    this.world.step(h);
    this.resettle(h);                 // 被扰动后重新停稳的颗粒冻结回静态
  }

  /** 被扰动的颗粒：速度 < 0.06 m/s 且与别的颗粒 / 铲斗有接触，持续 0.4 s → 冻结回静态（土堆停稳后不再流散）。 */
  private resettle(h: number): void {
    const bodies = this.world.bodies;
    for (let i = 0; i < bodies.length; i++) {
      const a = bodies[i];
      if (a.tag !== 'grain' || a.isStatic) continue;
      if (a.sleeping) {                 // 底座只在平地上低速时判休眠 → 直接冻结
        a.isStatic = true;
        a.sleeping = false;
        continue;
      }
      const speed = Math.hypot(a.vx, a.vy, a.vz);
      if (speed < 0.06 && this._supported[i] === 1) {
        this._still[i] += h;
        if (this._still[i] >= 0.4) {
          a.vx = 0;
          a.vy = 0;
          a.vz = 0;
          a.isStatic = true;
          a.sleeping = false;
        }
      } else {
        this._still[i] = 0;
      }
    }
  }

  /**
   * 颗粒间切向摩擦（代替底座缺少的球-球摩擦），每个醒着的颗粒 `a` 对它与其它颗粒 / 铲斗的接触：
   * - **静摩擦**：`a` 被若干「支撑接触」（法线与竖直夹角 < 休止角 `reposeRad`）撑住时，取这些法线的
   *   合方向 N 作一个约束，把相对支撑体的切向速度设为 −G_t（G = 重力这一步的速度增量，G_t = 它在
   *   N 的切平面上的分量）——`world.step` 随后加上重力，切向速度正好为 0，颗粒不会沿坡面蠕动
   *   （只事后清零会留下每步一次重力踢动的漂移）。结果记入 `_supported`（供回休眠判定）。
   * - **滑动摩擦**：非支撑接触上的相对切向速度按 `keep = 1 − friction·h` 衰减；不被撑住的颗粒所有
   *   接触都只做滑动衰减。
   * 修正量只加在 `a` 自己身上（对方休眠 / 静态时速度不变；对方也醒着时它自己那一轮对称处理）。
   */
  private applyGrainFriction(h: number): void {
    const bodies = this.world.bodies;
    const keep = Math.max(0, 1 - this.o.friction * h);
    const cosRepose = Math.cos(this.o.reposeRad);
    const gz = -this.world.gravity * h;                // 这一步重力的速度增量 (0,0,gz)
    const n = bodies.length;
    for (let i = 0; i < n; i++) {
      const a = bodies[i];
      if (a.tag !== 'grain' || a.sleeping || a.isStatic) continue;
      // 第一遍：找支撑接触，合法线方向 + 支撑体平均速度
      let sNx = 0;
      let sNy = 0;
      let sNz = 0;
      let supCount = 0;
      let supVx = 0;
      let supVy = 0;
      let supVz = 0;
      let anyContact = false;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = bodies[j];
        if (b.tag !== 'grain' && b.tag !== 'bucket') continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const minDist = a.radius + b.radius + 0.02;
        const distSq = dx * dx + dy * dy + dz * dz;
        if (distSq >= minDist * minDist || distSq <= 1e-12) continue;
        anyContact = true;
        const dist = Math.sqrt(distSq);
        if (-dz / dist >= cosRepose) {
          sNx += dx / dist;
          sNy += dy / dist;
          sNz += dz / dist;
          supCount++;
          if (!b.sleeping && !b.isStatic) {
            supVx += b.vx;
            supVy += b.vy;
            supVz += b.vz;
          }
        }
      }
      this._supported[i] = anyContact ? 1 : 0;
      if (supCount > 0) {
        // 合法线 N（指向支撑体）方向的一个约束
        const len = Math.hypot(sNx, sNy, sNz);
        const nx = sNx / len;
        const ny = sNy / len;
        const nz = sNz / len;
        const rvx = a.vx - supVx / supCount;
        const rvy = a.vy - supVy / supCount;
        const rvz = a.vz - supVz / supCount;
        const rn = rvx * nx + rvy * ny + rvz * nz;
        const gn = gz * nz;
        // 目标：相对切向速度 = −G_t；G_t = G − (G·N)N
        a.vx += -(-gn * nx) - (rvx - rn * nx);
        a.vy += -(-gn * ny) - (rvy - rn * ny);
        a.vz += -(gz - gn * nz) - (rvz - rn * nz);
      }
      // 第二遍：非支撑接触做滑动衰减
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = bodies[j];
        if (b.tag !== 'grain' && b.tag !== 'bucket') continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const minDist = a.radius + b.radius + 0.02;
        const distSq = dx * dx + dy * dy + dz * dz;
        if (distSq >= minDist * minDist || distSq <= 1e-12) continue;
        const dist = Math.sqrt(distSq);
        const nx = dx / dist;
        const ny = dy / dist;
        const nz = dz / dist;
        if (supCount > 0 && -nz >= cosRepose) continue;      // 支撑接触已按静摩擦处理
        const rvx = a.vx - b.vx;
        const rvy = a.vy - b.vy;
        const rvz = a.vz - b.vz;
        const rn = rvx * nx + rvy * ny + rvz * nz;
        a.vx -= (rvx - rn * nx) * (1 - keep);
        a.vy -= (rvy - rn * ny) * (1 - keep);
        a.vz -= (rvz - rn * nz) * (1 - keep);
      }
    }
  }

  /** 当前铲斗位姿（供页面与探针）。 */
  bucketPose(): { center: EnuVec3; curl: number; phase: string } {
    return this.o.dig ? bucketPose(this.timeSec, this.o.period) : bucketPose(0, this.o.period);
  }

  parts(): MachineryPart[] {
    const pose = this.bucketPose();
    const [sx, sz] = EXCAVATOR_SHOULDER;
    const target: [number, number] = [pose.center[0], pose.center[2] + 1.2];
    const ik = twoLinkIk([sx, sz], EXCAVATOR_BOOM_LEN, EXCAVATOR_STICK_LEN, target);
    const elbow: EnuVec3 = [ik.elbow[0], 0, ik.elbow[1]];
    const end: EnuVec3 = [ik.end[0], 0, ik.end[1]];
    const stickTip: EnuVec3 = [pose.center[0], 0, pose.center[2] + 1.2];
    const curlBasis = basisRotY(pose.curl);
    const parts: MachineryPart[] = [
      { id: 'exc-track-l', shape: 'box', center: [-1, 1.35, 0.55], size: [5.6, 1.0, 1.1], color: DARK },
      { id: 'exc-track-r', shape: 'box', center: [-1, -1.35, 0.55], size: [5.6, 1.0, 1.1], color: DARK },
      { id: 'exc-house', shape: 'box', center: [-1.6, 0, 2.35], size: [3.6, 2.9, 2.3], color: YELLOW },
      { id: 'exc-cab', shape: 'box', center: [0.1, 1.0, 3.0], size: [1.2, 1.1, 1.6], color: [0.3, 0.55, 0.8], translucent: true, alpha: 0.7 },
      cylinderBetween('exc-boom', [sx, 0, sz], elbow, 0.28, YELLOW),
      cylinderBetween('exc-stick', elbow, end, 0.22, YELLOW),
    ];
    // 目标够得着时斗杆末端就是铲斗铰点；够不着（伸直）时补一段连杆到铲斗
    if (Math.hypot(end[0] - stickTip[0], end[2] - stickTip[2]) > 0.05) {
      parts.push(cylinderBetween('exc-bucket-link', end, stickTip, 0.12, STEEL));
    }
    parts.push({
      id: 'exc-bucket', shape: 'box', center: [pose.center[0], pose.center[1], pose.center[2]],
      size: [BUCKET_HALF[0] * 2, BUCKET_HALF[1] * 2, BUCKET_HALF[2] * 2], basis: curlBasis, color: STEEL,
    });
    return parts;
  }

  links(): MachineryLink[] {
    return [];
  }

  metrics(): MachineryMetrics {
    let awake = 0;
    let displaced = 0;
    let heightSum = 0;
    let grainCount = 0;
    const bodies = this.world.bodies;
    for (let i = 0; i < bodies.length; i++) {
      const b = bodies[i];
      if (b.tag !== 'grain') continue;
      grainCount++;
      if (!b.isStatic) awake++;
      heightSum += b.z;
      const ix = this._initial[i * 3];
      const iy = this._initial[i * 3 + 1];
      const iz = this._initial[i * 3 + 2];
      if (Math.hypot(b.x - ix, b.y - iy, b.z - iz) > 0.25) displaced++;
    }
    const pose = this.bucketPose();
    return {
      grainCount,
      awakeGrains: awake,
      displacedGrains: displaced,
      pileMeanHeightM: grainCount ? heightSum / grainCount : 0,
      bucketCycles: this._cycles,
      bucketX: pose.center[0],
      bucketZ: pose.center[2],
      bucketCurlDeg: (pose.curl * 180) / Math.PI,
    };
  }
}

/** 挖掘机铲斗—土堆场景。 */
export function createExcavatorDigScenario(options: ExcavatorDigOptions = {}): ExcavatorDigScenario {
  return new ExcavatorDigScenario(options);
}

// ── 3. 盾构前进 + 出渣 ──────────────────────────────────────────────────────

export interface TbmAdvanceOptions {
  /** 掘进速度（m/s）。缺省 0.35。 */
  advanceSpeedMps?: number;
  /** 掘进行程起点 / 终点 x（米）。缺省 −10 / 10。 */
  startX?: number;
  endX?: number;
  /** 到达终点后的停机时间（秒），之后回到起点开始下一程。缺省 6。 */
  pauseSec?: number;
  /** 渣土生成节拍（秒）。缺省 0.22。 */
  spawnIntervalSec?: number;
  /** 渣土总数上限（超出回收最老的休眠渣土）。缺省 140。 */
  maxMuck?: number;
  /** 传送带速度（m/s，向 −x）。缺省 1.6。 */
  beltSpeedMps?: number;
  /** 刀盘转速（圈/秒）。缺省 0.9。 */
  cutterheadRps?: number;
  /** 种子。缺省 777。 */
  seed?: number;
}

interface TbmResolved {
  speed: number;
  x0: number;
  x1: number;
  pause: number;
  interval: number;
  maxMuck: number;
  beltSpeed: number;
  cutterRps: number;
  seed: number;
}

function resolveTbm(o: TbmAdvanceOptions): TbmResolved {
  const x0 = o.startX ?? -10;
  const x1 = o.endX ?? 10;
  if (!Number.isFinite(x0) || !Number.isFinite(x1) || x1 <= x0) {
    throw new RangeError('MachineryScenarios: endX 必须大于 startX');
  }
  return {
    speed: positiveOr(o.advanceSpeedMps, 0.35, 'advanceSpeedMps'),
    x0,
    x1,
    pause: nonNegOr(o.pauseSec, 6, 'pauseSec'),
    interval: positiveOr(o.spawnIntervalSec, 0.22, 'spawnIntervalSec'),
    maxMuck: Math.floor(positiveOr(o.maxMuck, 140, 'maxMuck')),
    beltSpeed: positiveOr(o.beltSpeedMps, 1.6, 'beltSpeedMps'),
    cutterRps: positiveOr(o.cutterheadRps, 0.9, 'cutterheadRps'),
    seed: o.seed ?? 777,
  };
}

/** 传送带几何（米）：x 从 BELT_FRONT_X（低）到 BELT_BACK_X（高）。 */
export const BELT_FRONT_X = 14;
export const BELT_BACK_X = -16;
export const BELT_FRONT_Z = 0.7;
export const BELT_BACK_Z = 2.2;
export const BELT_HALF_WIDTH = 0.8;

/** 带面高程（仅带长范围，不看 y）。 */
export function beltHeight(x: number): number {
  const s = (BELT_FRONT_X - x) / (BELT_FRONT_X - BELT_BACK_X);
  return BELT_FRONT_Z + (BELT_BACK_Z - BELT_FRONT_Z) * s;
}

/**
 * 传送带地形：带长范围内、|y| ≤ 半宽的带面，带外平地；侧边 0.5 m 内线性过渡到地面（= 软侧壁，
 * 渣土撞上被弹回带面——底座用 0.5 m 差分求法线，直接写成台阶会让法线失真）。
 */
export const BELT_TERRAIN: LocalTerrainFn = (x: number, y: number): number => {
  if (x < BELT_BACK_X - 0.3 || x > BELT_FRONT_X) return 0;
  const edge = Math.max(0, Math.min(1, (BELT_HALF_WIDTH + 0.5 - Math.abs(y)) / 0.5));
  return beltHeight(x) * edge;
};

/** 盾构位形：x 位置与是否在掘进（到达终点后停机 `pause` 秒再回起点）。 */
export function tbmStateAt(tSec: number, o: { speed: number; x0: number; x1: number; pause: number }): { x: number; advancing: boolean; drives: number } {
  const travel = o.x1 - o.x0;
  const driveDur = travel / o.speed;
  const cycle = driveDur + o.pause;
  const drives = Math.floor(tSec / cycle);
  const u = tSec - drives * cycle;
  if (u < driveDur) return { x: o.x0 + o.speed * u, advancing: true, drives };
  return { x: o.x1, advancing: false, drives };
}

export class TbmAdvanceScenario extends ScenarioBase {
  readonly id = 'tbm';
  readonly label = '盾构掘进 + 皮带出渣';
  readonly extent: [number, number, number, number] = [-26, -6, 16, 6];

  private readonly o: TbmResolved;
  private _rand: () => number = mulberry32(1);
  private _spawnAcc = 0;
  private _spawned = 0;
  private _delivered = 0;
  private _recycled = 0;

  constructor(options: TbmAdvanceOptions = {}) {
    super();
    this.o = resolveTbm(options);
    this.build();
  }

  protected build(): void {
    this.setWorld(new RigidBodyWorld({ gravity: 9.81, airDrag: 0.01, terrainHeightFn: BELT_TERRAIN }));
    this._rand = mulberry32(this.o.seed);
    this._spawnAcc = 0;
    this._spawned = 0;
    this._delivered = 0;
    this._recycled = 0;
  }

  state(): { x: number; advancing: boolean; drives: number } {
    return tbmStateAt(this.timeSec, this.o);
  }

  protected substep(h: number): void {
    const st = this.state();
    if (st.advancing) {
      this._spawnAcc += h;
      while (this._spawnAcc >= this.o.interval) {
        this._spawnAcc -= this.o.interval;
        this.spawnMuck(st.x);
      }
    }
    this.world.step(h);
    this.applyBeltDrag(h);
    this.countDelivered();
  }

  private spawnMuck(shieldX: number): void {
    const bodies = this.world.bodies;
    if (bodies.length >= this.o.maxMuck) {
      // 回收最老的休眠渣土（带上的或已送到渣土堆里的都算；都在动则暂不生成）
      let idx = -1;
      for (let i = 0; i < bodies.length; i++) {
        const b = bodies[i];
        if ((b.tag === 'muck' || b.tag === 'muck-delivered') && b.sleeping) { idx = i; break; }
      }
      if (idx < 0) return;
      bodies.splice(idx, 1);
      this._recycled++;
    }
    const r = 0.2 + this._rand() * 0.12;
    const y = (this._rand() - 0.5) * 1.0;
    this.world.addBody({
      id: `muck-${this._spawned++}`, shape: 'sphere',
      x: shieldX + 1.6 + (this._rand() - 0.5) * 0.4, y, z: 1.9 + this._rand() * 0.3,
      vx: -1.2 - this._rand() * 0.6, vy: (this._rand() - 0.5) * 0.6, vz: -0.3,
      mass: 1800 * (4 / 3) * Math.PI * r * r * r, radius: r,
      restitution: 0.2, friction: 0.5, tag: 'muck',
    });
  }

  /**
   * 皮带拖拽：带面接触的渣土**不打滑**——纵向速度直接设为带速（−x）。底座的地形摩擦每个接触步都会
   * 把切向速度砍掉 45 %（friction 0.5），按比例「拉向带速」的弱拖拽抵不过它（实测只在 0.4 m/s 爬行），
   * 所以下一步积分前直接钉在带速上；偏离带中线的被导回。
   */
  private applyBeltDrag(h: number): void {
    const kc = Math.min(1, 6 * h);
    for (const b of this.world.bodies) {
      if (b.tag !== 'muck' || b.sleeping) continue;
      if (b.x < BELT_BACK_X - 0.5 || b.x > BELT_FRONT_X || Math.abs(b.y) > BELT_HALF_WIDTH + 0.5) continue;
      const top = beltHeight(b.x);
      if (b.z - b.radius > top + 0.08) continue;           // 在带面上方飞着
      b.vx = -this.o.beltSpeed;
      if (Math.abs(b.y) > 0.55) b.vy += (0 - b.vy) * kc;
    }
  }

  private countDelivered(): void {
    for (const b of this.world.bodies) {
      if (b.tag !== 'muck') continue;
      if (b.x < BELT_BACK_X - 0.5) {
        b.tag = 'muck-delivered';
        this._delivered++;
      }
    }
  }

  parts(): MachineryPart[] {
    const st = this.state();
    const x = st.x;
    const zc = 2.6;
    const axisX: EnuBasis = [
      [0, 1, 0],
      [0, 0, 1],
      [1, 0, 0],
    ];
    const headX = x + 2.5 + 0.175;
    const parts: MachineryPart[] = [
      { id: 'tbm-shield', shape: 'cylinder', center: [x, 0, zc], size: [2.2, 2.2, 5], basis: axisX, color: STEEL },
      { id: 'tbm-cutterhead', shape: 'cylinder', center: [headX, 0, zc], size: [2.35, 2.35, 0.35], basis: axisX, color: DARK },
      { id: 'tbm-cradle-l', shape: 'box', center: [x, 1.75, 0.35], size: [6, 1.0, 0.7], color: CONCRETE },
      { id: 'tbm-cradle-r', shape: 'box', center: [x, -1.75, 0.35], size: [6, 1.0, 0.7], color: CONCRETE },
      { id: 'tbm-gantry', shape: 'box', center: [x - 3.6, 0, 5.1], size: [0.8, 5.2, 0.5], color: YELLOW },
      { id: 'tbm-gantry-leg-l', shape: 'box', center: [x - 3.6, 2.4, 2.6], size: [0.5, 0.5, 5.2], color: YELLOW },
      { id: 'tbm-gantry-leg-r', shape: 'box', center: [x - 3.6, -2.4, 2.6], size: [0.5, 0.5, 5.2], color: YELLOW },
    ];
    const spin = 2 * Math.PI * this.o.cutterRps * this.timeSec;
    for (let k = 0; k < 4; k++) {
      const a = spin + (k * Math.PI) / 4;
      parts.push({
        id: `tbm-spoke-${k}`, shape: 'cylinder',
        center: [headX + 0.35, 0, zc], size: [0.14, 0.14, 4.4],
        basis: [
          [0, 0, 1],
          [Math.cos(a), -Math.sin(a), 0],
          [Math.sin(a), Math.cos(a), 0],
        ],
        color: LOAD_ORANGE,
      });
    }
    // 传送带：沿带面的长薄盒（局部 Z = 带面法向）
    const dx = BELT_BACK_X - BELT_FRONT_X;
    const dz = BELT_BACK_Z - BELT_FRONT_Z;
    const len = Math.hypot(dx, dz);
    const ux = dx / len;
    const uz = dz / len;
    const beltBasis: EnuBasis = [
      [ux, 0, uz],
      [0, 1, 0],
      [-uz, 0, ux],
    ];
    parts.push({
      id: 'tbm-belt', shape: 'box',
      center: [(BELT_FRONT_X + BELT_BACK_X) / 2, 0, (BELT_FRONT_Z + BELT_BACK_Z) / 2 - 0.09],
      size: [len, BELT_HALF_WIDTH * 2 + 0.3, 0.18], basis: beltBasis, color: DARK,
    });
    for (let i = 0; i < 6; i++) {
      const lx = BELT_FRONT_X - 2.5 - i * 5.4;
      parts.push({ id: `tbm-belt-leg-${i}`, shape: 'box', center: [lx, 0, beltHeight(lx) / 2 - 0.09], size: [0.25, 1.4, Math.max(0.2, beltHeight(lx) - 0.18)], color: STEEL });
    }
    parts.push({ id: 'tbm-muck-bin', shape: 'box', center: [BELT_BACK_X - 3.2, 0, 0.25], size: [5, 4.4, 0.5], color: CONCRETE });
    return parts;
  }

  links(): MachineryLink[] {
    return [];
  }

  metrics(): MachineryMetrics {
    const st = this.state();
    let onBelt = 0;
    let inPile = 0;
    for (const b of this.world.bodies) {
      if (b.tag === 'muck' && b.x >= BELT_BACK_X - 0.5 && b.x <= BELT_FRONT_X && b.z - b.radius <= beltHeight(b.x) + 0.08) onBelt++;
      else if (b.tag !== 'muck') inPile++;
    }
    return {
      tbmX: st.x,
      advancing: st.advancing ? 1 : 0,
      drives: st.drives,
      muckCount: this.world.bodies.length,
      muckOnBelt: onBelt,
      muckDelivered: this._delivered,
      muckInPile: inPile,
      muckSpawned: this._spawned,
      muckRecycled: this._recycled,
      cutterheadTurns: this.o.cutterRps * this.timeSec,
    };
  }
}

/** 盾构掘进 + 皮带出渣场景。 */
export function createTbmAdvanceScenario(options: TbmAdvanceOptions = {}): TbmAdvanceScenario {
  return new TbmAdvanceScenario(options);
}

// ── 4. 车队过桥 ─────────────────────────────────────────────────────────────

export interface VehicleConvoyOptions {
  /** 桥跨长（米）。缺省 120。 */
  spanLengthM?: number;
  /** 每个方向车辆数。缺省 3。 */
  vehiclesPerDirection?: number;
  /** 车间距（米）。缺省 22。 */
  spacingM?: number;
  /** 车速（m/s）。缺省 12。 */
  speedMps?: number;
  /** 单车质量（kg）。缺省 30000。 */
  massKg?: number;
  /** 桥面高（米）。缺省 6。 */
  deckHeightM?: number;
  /** 引桥水平长度（米，每侧）。缺省 80。 */
  approachM?: number;
}

interface ConvoyResolved {
  span: number;
  perDir: number;
  spacing: number;
  speed: number;
  mass: number;
  deckH: number;
  approach: number;
}

function resolveConvoy(o: VehicleConvoyOptions): ConvoyResolved {
  return {
    span: positiveOr(o.spanLengthM, 120, 'spanLengthM'),
    perDir: Math.max(1, Math.floor(o.vehiclesPerDirection ?? 3)),
    spacing: positiveOr(o.spacingM, 22, 'spacingM'),
    speed: positiveOr(o.speedMps, 12, 'speedMps'),
    mass: positiveOr(o.massKg, 30000, 'massKg'),
    deckH: positiveOr(o.deckHeightM, 6, 'deckHeightM'),
    approach: positiveOr(o.approachM, 80, 'approachM'),
  };
}

/** 车辆尺寸半长 / 半宽 / 半高（米）与包围半径。 */
export const TRUCK_HALF: EnuVec3 = [4, 1.25, 1.6];
export const TRUCK_RADIUS = 4.3;
export const DECK_NODE_COUNT = 41;

export class VehicleConvoyScenario extends ScenarioBase {
  readonly id = 'convoy';
  readonly label = '车队过桥（一阶模态挠度）';
  private readonly _extent: [number, number, number, number] = [-145, -10, 145, 10];
  private readonly _loop: [number, number] = [-85, 205];

  private readonly o: ConvoyResolved;
  private _solver: BridgeLoadSolver = new BridgeLoadSolver();
  private _peakMm = 0;

  constructor(options: VehicleConvoyOptions = {}) {
    super();
    this.o = resolveConvoy(options);
    // 循环区间 = 两侧引桥再向外各加「车队长度」：车从区间一端驶出后回到另一端，初始队列整段在区间内
    const extra = (this.o.perDir - 1) * this.o.spacing + 5;
    this._loop[0] = -this.o.approach - extra;
    this._loop[1] = this.o.span + this.o.approach + extra;
    const reach = this.o.span / 2 + this.o.approach + extra + 12;
    this._extent[0] = -reach;
    this._extent[2] = reach;
    this.build();
  }

  get extent(): [number, number, number, number] {
    return this._extent;
  }

  /** 车队循环区间 [起, 止]（桥坐标 positionM，米）。 */
  get loopRangeM(): [number, number] {
    return [this._loop[0], this._loop[1]];
  }

  /** 桥梁挠度求解器（页面画桥面 / 探针读跨中挠度）。 */
  get solver(): BridgeLoadSolver {
    return this._solver;
  }

  protected build(): void {
    const o = this.o;
    this._solver = new BridgeLoadSolver({ spanLengthM: o.span, nodeCount: DECK_NODE_COUNT });
    this.setWorld(new RigidBodyWorld({ gravity: 9.81, airDrag: 0, terrainHeightFn: (x) => this.roadHeight(x) }));
    this._peakMm = 0;
    for (let i = 0; i < o.perDir; i++) {
      // 东行（+x，右侧车道 y = +2.2）：从西引桥进入；西行（−x，y = −2.2）：从东引桥进入
      this.addVehicle(`truck-e-${i}`, -o.approach - i * o.spacing, o.speed, 2.2);
      this.addVehicle(`truck-w-${i}`, o.span + o.approach + i * o.spacing, -o.speed, -2.2);
    }
  }

  private addVehicle(id: string, positionM: number, speed: number, laneY: number): RigidBody {
    this._solver.addVehicle({ id, positionM, speedMs: speed, massKg: this.o.mass });
    return this.world.addBody({
      id, shape: 'box',
      x: positionM - this.o.span / 2, y: laneY, z: this.roadHeight(positionM - this.o.span / 2) + TRUCK_HALF[2],
      vx: 0, vy: 0, vz: 0, mass: this.o.mass, radius: TRUCK_RADIUS,
      halfExtents: [TRUCK_HALF[0], TRUCK_HALF[1], TRUCK_HALF[2]],
      restitution: 0.05, friction: 0.9, tag: 'truck',
    });
  }

  /** 路面高程（x 米，桥坐标 = x + span/2）：桥面 = 桥高 + 挠度；引桥线性降到 0.3；其余路面 0.3。 */
  roadHeight(x: number): number {
    const o = this.o;
    const ax = Math.abs(x);
    const half = o.span / 2;
    if (ax <= half) return o.deckH + this.deflectionAt(x);
    if (ax <= half + o.approach) {
      const s = (ax - half) / o.approach;
      return o.deckH * (1 - s) + 0.3 * s;
    }
    return 0.3;
  }

  /** 挠度在 x 处的线性插值（米，向下为负）。 */
  deflectionAt(x: number): number {
    const o = this.o;
    const d = this._solver.deflectionsM;
    const frac = Math.max(0, Math.min(1, (x + o.span / 2) / o.span));
    const f = frac * (d.length - 1);
    const i = Math.min(d.length - 2, Math.floor(f));
    const t = f - i;
    return d[i] + (d[i + 1] - d[i]) * t;
  }

  protected substep(h: number): void {
    const o = this.o;
    this._solver.step(h);
    const loopLen = this._loop[1] - this._loop[0];
    const vehicles = this._solver.vehicles;
    const bodies = this.world.bodies;
    for (let i = 0; i < vehicles.length; i++) {
      const v = vehicles[i];
      if (v.positionM > this._loop[1]) v.positionM -= loopLen;
      if (v.positionM < this._loop[0]) v.positionM += loopLen;
      const b = bodies[i];
      if (!b || b.id !== v.id) continue;
      const prevX = b.x;
      b.x = v.positionM - o.span / 2;                 // 纵向：运动学（求解器位置）
      b.vx = 0;
      b.vy = 0;
      const dx = b.x - prevX;
      // 竖向：按路面坡度给前馈速度（回到循环起点的一步位移很大，不给前馈）
      b.vz = Math.abs(dx) <= o.speed * h * 4 ? (this.roadHeight(b.x) - this.roadHeight(prevX)) / h : 0;
      b.sleeping = false;                              // 运动学控制的车不能休眠（桥面在动）
    }
    this.world.step(h);                                // 竖向：动力（重力 + 路面接触）
    for (let i = 0; i < bodies.length; i++) bodies[i].sleeping = false;   // 平路上速度≈0 会被底座判休眠，undo（统计口径 = 全部活动）
    const mid = Math.abs(this._solver.midspanDeflectionM);
    if (mid > this._peakMm) this._peakMm = mid;
  }

  parts(): MachineryPart[] {
    const o = this.o;
    const d = this._solver.deflectionsM;
    const parts: MachineryPart[] = [];
    const half = o.span / 2;
    const segLen = o.span / (d.length - 1);
    for (let i = 0; i < d.length - 1; i++) {
      const x0 = -half + i * segLen;
      const x1 = x0 + segLen;
      const z0 = o.deckH + d[i];
      const z1 = o.deckH + d[i + 1];
      const len = Math.hypot(x1 - x0, z1 - z0);
      const ux = (x1 - x0) / len;
      const uz = (z1 - z0) / len;
      parts.push({
        id: `deck-${i}`, shape: 'box',
        center: [(x0 + x1) / 2, 0, (z0 + z1) / 2 - 0.25], size: [len + 0.02, 10, 0.5],
        basis: [
          [ux, 0, uz],
          [0, 1, 0],
          [-uz, 0, ux],
        ],
        color: [0.55, 0.57, 0.6],
      });
    }
    const rampLen = Math.hypot(o.approach, o.deckH - 0.3);
    for (const side of [-1, 1]) {
      const xIn = side * half;
      const xOut = side * (half + o.approach);
      const ux = (xOut - xIn) / rampLen;
      const uz = (0.3 - o.deckH) / rampLen;
      parts.push({
        id: `ramp-${side}`, shape: 'box',
        center: [(xIn + xOut) / 2, 0, (o.deckH + 0.3) / 2 - 0.3], size: [rampLen + 0.02, 10, 0.6],
        basis: [
          [ux, 0, uz],
          [0, 1, 0],
          [-uz, 0, ux],
        ],
        color: [0.42, 0.44, 0.47],
      });
      parts.push({ id: `abutment-${side}`, shape: 'box', center: [side * (half + 1.2), 0, o.deckH / 2], size: [2.4, 11, o.deckH], color: CONCRETE });
      const roadLen = this._extent[2] - (half + o.approach) + 0.5;
      const roadCx = side * (half + o.approach + roadLen / 2);
      parts.push({ id: `road-${side}`, shape: 'box', center: [roadCx, 0, 0.15], size: [roadLen, 10, 0.3], color: [0.3, 0.31, 0.33] });
      for (const rail of [-1, 1]) {
        parts.push({ id: `rail-${side}-${rail}`, shape: 'box', center: [roadCx, rail * 4.9, 0.75], size: [roadLen, 0.2, 0.8], color: STEEL });
        // 桥面护栏：每侧半跨一段（挠度只画在桥面板上，护栏按未挠曲高程画）
        parts.push({ id: `deck-rail-${side}-${rail}`, shape: 'box', center: [side * half / 2, rail * 4.9, o.deckH + 0.45], size: [half, 0.2, 0.9], color: STEEL });
      }
    }
    return parts;
  }

  links(): MachineryLink[] {
    return [];
  }

  metrics(): MachineryMetrics {
    const o = this.o;
    let onBridge = 0;
    for (const v of this._solver.vehicles) if (v.positionM >= 0 && v.positionM <= o.span) onBridge++;
    const mid = this._solver.midspanDeflectionM;
    return {
      midspanDeflectionMm: mid * 1000,
      peakDeflectionMm: this._peakMm * 1000,
      staticEstimateMm: (o.mass * this.world.gravity / (this._solver.modalMassKg * this._solver.omegaN * this._solver.omegaN)) * 1000,
      vehiclesOnBridge: onBridge,
      vehicleCount: this._solver.vehicles.length,
      naturalFreqHz: this._solver.omegaN / (2 * Math.PI),
    };
  }
}

/** 车队过桥场景。 */
export function createVehicleConvoyScenario(options: VehicleConvoyOptions = {}): VehicleConvoyScenario {
  return new VehicleConvoyScenario(options);
}

/** 四个场景工厂（页面按 id 切换）。 */
export const MACHINERY_SCENARIOS: Record<string, () => MachineryScenario> = {
  crane: () => createCraneLiftScenario(),
  excavator: () => createExcavatorDigScenario(),
  tbm: () => createTbmAdvanceScenario(),
  convoy: () => createVehicleConvoyScenario(),
};
