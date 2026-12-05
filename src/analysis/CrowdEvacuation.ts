import { createLcg } from '../effect/VegetationPlacement';

/**
 * CrowdEvacuation - 简化社会力人群撤离（任务包 H，2026-12-05）。纯 2D、局部 ENU 米制，
 * 确定性（只在初始化用种子 LCG，步进是固定顺序的纯算术）。
 *
 * 每个 `step()`：
 *
 * ```text
 * desired  = normalize(exit − p) · min(speed, maxSpeed)        // 最近出口
 * drive    = (desired − v) / relaxTime                          // 目标力（加速度）
 * repulsion= Σ_j (p − q_j) / |p − q_j|² · kAgent · (1 − d/R)     // 半径 R 内的人-人排斥
 * obstacle = Σ n_i · kObstacle · (1 − d/range)                  // 人-障碍（矩形最近点法向）
 * wall     = Σ n · kWall · (1 − d/wallRange)                    // 边界
 * v       += (drive + repulsion + obstacle + wall) · dt ;  |v| ≤ maxSpeed
 * p       += v · dt ;  硬投影（墙 / 障碍膨胀盒 / 人-人最小间距）
 * |p − exit| < exit.r → evacuated（移出计算）
 * ```
 *
 * 障碍面正对出口时补一分切向导流力（避免正好卡在面中心的死点）。全部撤离那一刻记录
 * `timeToClear`。
 *
 * ```ts
 * const agents = createAgents({ count: 300, seed: 3 }, bounds, obstacles);
 * const crowd = new CrowdEvacuation({ agents, exits, obstacles, bounds });
 * while (!crowd.cleared) crowd.step();
 * crowd.timeToClear;
 * ```
 */

export interface CrowdAgent {
  x: number;
  y: number;
  vx: number;
  vy: number;
  /** 期望速率（m/s）。 */
  speed: number;
  /** 已到达出口（不再参与计算 / 不再移动）。 */
  evacuated: boolean;
}

/** 出口：圆心 + 半径（米）；进入半径即撤离。 */
export interface CrowdExit {
  x: number;
  y: number;
  r: number;
}

/** 轴对齐矩形障碍：中心 + 半边长（米）。 */
export interface CrowdObstacle {
  x: number;
  y: number;
  hx: number;
  hy: number;
}

/** 广场边界（米，局部 ENU）。 */
export interface CrowdBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

/** 网格 + 抖动的初始化参数。 */
export interface CrowdAgentSeed {
  /** 人数（≥ 1）。 */
  count: number;
  /** 基准期望速率（m/s，> 0）。缺省 1.3。 */
  speed?: number;
  /** 速率抖动比例（0–1）：`speed · (1 ± jitter)`。缺省 0.25。 */
  speedJitter?: number;
  /** 网格间距（米）；缺省 `0.9·√(面积 / count)`，不够放时自动缩小。 */
  spacingM?: number;
  /** 种子。缺省 1。 */
  seed?: number;
}

function isInsideObstacle(x: number, y: number, o: CrowdObstacle, margin: number): boolean {
  return Math.abs(x - o.x) <= o.hx + margin && Math.abs(y - o.y) <= o.hy + margin;
}

function validateBounds(bounds: CrowdBounds, where: string): void {
  if (!bounds || ![bounds.minX, bounds.minY, bounds.maxX, bounds.maxY].every(Number.isFinite)) {
    throw new RangeError(`${where}: bounds 须为有限数，收到 ${JSON.stringify(bounds)}`);
  }
  if (bounds.minX >= bounds.maxX || bounds.minY >= bounds.maxY) {
    throw new RangeError(`${where}: bounds 须 min < max，收到 ${JSON.stringify(bounds)}`);
  }
}

/**
 * 网格 + 抖动初始化（确定性）：格心 ± 0.45·spacing 抖动，落在障碍（膨胀 `agentRadius + 0.3`）
 * 或边界（内缩 agentRadius）内的格子跳过；有效格不够时 spacing × 0.8 重试，最多 8 次仍不够
 * 则抛错。
 */
export function createAgents(
  seed: CrowdAgentSeed,
  bounds: CrowdBounds,
  obstacles: ReadonlyArray<CrowdObstacle> = [],
  agentRadius = 0.3,
): CrowdAgent[] {
  if (!seed || !Number.isInteger(seed.count) || seed.count < 1) {
    throw new RangeError(`createAgents: count 须为 ≥ 1 的整数，收到 ${seed?.count}`);
  }
  validateBounds(bounds, 'createAgents');
  const base = seed.speed ?? 1.3;
  if (!(base > 0) || !Number.isFinite(base)) throw new RangeError(`createAgents: speed 须为正有限数，收到 ${base}`);
  const jitter = seed.speedJitter ?? 0.25;
  if (!(jitter >= 0 && jitter <= 1)) throw new RangeError(`createAgents: speedJitter 须在 [0, 1]，收到 ${jitter}`);
  if (!(agentRadius >= 0) || !Number.isFinite(agentRadius)) {
    throw new RangeError(`createAgents: agentRadius 须为 ≥ 0 的有限数，收到 ${agentRadius}`);
  }
  const seedValue = seed.seed ?? 1;
  if (!Number.isInteger(seedValue)) throw new RangeError(`createAgents: seed 须为整数，收到 ${seedValue}`);
  const W = bounds.maxX - bounds.minX;
  const H = bounds.maxY - bounds.minY;
  const rng = createLcg(seedValue);
  let spacing = seed.spacingM ?? Math.sqrt((W * H) / seed.count) * 0.9;
  if (!(spacing > 0) || !Number.isFinite(spacing)) {
    throw new RangeError(`createAgents: spacingM 须为正有限数，收到 ${spacing}`);
  }
  for (let attempt = 0; attempt < 8; attempt++) {
    const cols = Math.max(1, Math.ceil(W / spacing));
    const rows = Math.max(1, Math.ceil(H / spacing));
    const cells = cols * rows;
    const order = new Int32Array(cells);
    for (let c = 0; c < cells; c++) order[c] = c;
    for (let c = cells - 1; c > 0; c--) {
      const j = Math.floor(rng() * (c + 1));
      const t = order[c];
      order[c] = order[j];
      order[j] = t;
    }
    const agents: CrowdAgent[] = [];
    for (let k = 0; k < cells && agents.length < seed.count; k++) {
      const c = order[k];
      const cx = bounds.minX + (Math.floor(c / rows) + 0.5) * spacing;
      const cy = bounds.minY + ((c % rows) + 0.5) * spacing;
      const x = cx + (rng() - 0.5) * 0.9 * spacing;
      const y = cy + (rng() - 0.5) * 0.9 * spacing;
      if (x < bounds.minX + agentRadius || x > bounds.maxX - agentRadius) continue;
      if (y < bounds.minY + agentRadius || y > bounds.maxY - agentRadius) continue;
      if (obstacles.some((o) => isInsideObstacle(x, y, o, agentRadius + 0.3))) continue;
      agents.push({
        x, y, vx: 0, vy: 0,
        speed: base * (1 + jitter * (2 * rng() - 1)),
        evacuated: false,
      });
    }
    if (agents.length >= seed.count) return agents;
    spacing *= 0.8;
  }
  throw new RangeError(`createAgents: 边界内（避开障碍）放不下 ${seed.count} 个质点`);
}

export interface CrowdOptions {
  /** 初始质点（数组，或 `createAgents` 的种子参数——此时按本构造的 obstacles / bounds 生成）。 */
  agents: CrowdAgent[] | CrowdAgentSeed;
  exits: ReadonlyArray<CrowdExit>;
  obstacles?: ReadonlyArray<CrowdObstacle>;
  bounds: CrowdBounds;
  /** 步长（秒，> 0）。缺省 0.05。 */
  dt?: number;
  /** 速度上限（m/s，> 0）。缺省 2.5。 */
  maxSpeed?: number;
  /** 人半径（米，≥ 0）。缺省 0.3。 */
  agentRadius?: number;
  /** 人-人排斥增益（≥ 0）。缺省 3。 */
  kAgent?: number;
  /** 人-障碍排斥增益（≥ 0）。缺省 8。 */
  kObstacle?: number;
  /** 边界排斥增益（≥ 0）。缺省 6。 */
  kWall?: number;
  /** 目标速度松弛时间（秒，> 0）。缺省 0.4。 */
  relaxTime?: number;
  /** 人-人排斥半径（米，> 0）。缺省 2。 */
  neighborRadius?: number;
}

export interface CrowdStats {
  time: number;
  evacuatedCount: number;
  remaining: number;
  /** 本步后的最大速率（m/s）。 */
  maxSpeed: number;
  timeToClear: number | null;
}

const WALL_RANGE_M = 1.0;

export class CrowdEvacuation {
  readonly agents: CrowdAgent[];
  readonly exits: ReadonlyArray<CrowdExit>;
  readonly obstacles: ReadonlyArray<CrowdObstacle>;
  readonly bounds: CrowdBounds;
  dt: number;
  maxSpeed: number;
  agentRadius: number;
  kAgent: number;
  kObstacle: number;
  kWall: number;
  relaxTime: number;
  neighborRadius: number;

  /** 累计模拟时间（秒）。 */
  time = 0;
  /** 全部撤离的时刻（秒）；未清空为 null。 */
  timeToClear: number | null = null;

  private readonly _initial: Float64Array<ArrayBuffer>;
  private readonly _ax: Float64Array<ArrayBuffer>;
  private readonly _ay: Float64Array<ArrayBuffer>;
  private readonly _dx: Float64Array<ArrayBuffer>;
  private readonly _dy: Float64Array<ArrayBuffer>;
  private _evacuatedCount = 0;

  constructor(options: CrowdOptions) {
    if (!options) throw new TypeError('CrowdEvacuation: 缺少 options');
    const { bounds } = options;
    validateBounds(bounds, 'CrowdEvacuation');
    const agentRadius = options.agentRadius ?? 0.3;
    if (!(agentRadius >= 0) || !Number.isFinite(agentRadius)) {
      throw new RangeError(`CrowdEvacuation: agentRadius 须为 ≥ 0 的有限数，收到 ${agentRadius}`);
    }
    this.agentRadius = agentRadius;
    // 先验出口 / 障碍（再生成质点，质点要避开障碍）
    if (!Array.isArray(options.exits) || options.exits.length === 0) {
      throw new RangeError('CrowdEvacuation: exits 至少一个');
    }
    const obstacles = options.obstacles ?? [];
    for (const o of obstacles) {
      if (![o.x, o.y, o.hx, o.hy].every(Number.isFinite) || !(o.hx > 0) || !(o.hy > 0)) {
        throw new RangeError(`CrowdEvacuation: 障碍须为有限数且 hx / hy > 0，收到 ${JSON.stringify(o)}`);
      }
    }
    for (const e of options.exits) {
      if (![e.x, e.y, e.r].every(Number.isFinite) || !(e.r > 0)) {
        throw new RangeError(`CrowdEvacuation: 出口须为有限数且 r > 0，收到 ${JSON.stringify(e)}`);
      }
      if (e.x < bounds.minX || e.x > bounds.maxX || e.y < bounds.minY || e.y > bounds.maxY) {
        throw new RangeError(`CrowdEvacuation: 出口 (${e.x}, ${e.y}) 在边界外`);
      }
      const hit = obstacles.find((o) => isInsideObstacle(e.x, e.y, o, agentRadius));
      if (hit) {
        throw new RangeError(
          `CrowdEvacuation: 出口 (${e.x}, ${e.y}, r=${e.r}) 在障碍 [${hit.x - hit.hx}, ${hit.x + hit.hx}] × [${hit.y - hit.hy}, ${hit.y + hit.hy}] 内`,
        );
      }
    }
    this.exits = options.exits.map((e) => ({ x: e.x, y: e.y, r: e.r }));
    this.obstacles = obstacles.map((o) => ({ x: o.x, y: o.y, hx: o.hx, hy: o.hy }));
    this.bounds = { minX: bounds.minX, minY: bounds.minY, maxX: bounds.maxX, maxY: bounds.maxY };

    this.dt = options.dt ?? 0.05;
    if (!(this.dt > 0) || !Number.isFinite(this.dt)) throw new RangeError(`CrowdEvacuation: dt 须为正有限数，收到 ${this.dt}`);
    this.maxSpeed = options.maxSpeed ?? 2.5;
    if (!(this.maxSpeed > 0) || !Number.isFinite(this.maxSpeed)) {
      throw new RangeError(`CrowdEvacuation: maxSpeed 须为正有限数，收到 ${this.maxSpeed}`);
    }
    const nonNeg = (name: string, v: number | undefined, fallback: number): number => {
      const x = v ?? fallback;
      if (!(x >= 0) || !Number.isFinite(x)) throw new RangeError(`CrowdEvacuation: ${name} 须为 ≥ 0 的有限数，收到 ${x}`);
      return x;
    };
    this.kAgent = nonNeg('kAgent', options.kAgent, 3);
    this.kObstacle = nonNeg('kObstacle', options.kObstacle, 8);
    this.kWall = nonNeg('kWall', options.kWall, 6);
    this.relaxTime = options.relaxTime ?? 0.4;
    if (!(this.relaxTime > 0) || !Number.isFinite(this.relaxTime)) {
      throw new RangeError(`CrowdEvacuation: relaxTime 须为正有限数，收到 ${this.relaxTime}`);
    }
    this.neighborRadius = options.neighborRadius ?? 2;
    if (!(this.neighborRadius > 0) || !Number.isFinite(this.neighborRadius)) {
      throw new RangeError(`CrowdEvacuation: neighborRadius 须为正有限数，收到 ${this.neighborRadius}`);
    }

    if (Array.isArray(options.agents)) {
      const src = options.agents;
      if (src.length === 0) throw new RangeError('CrowdEvacuation: agents 不能为空');
      this.agents = src.map((a, i) => {
        if (!a || ![a.x, a.y, a.vx ?? 0, a.vy ?? 0, a.speed].every(Number.isFinite)) {
          throw new RangeError(`CrowdEvacuation: agents[${i}] 含非有限数`);
        }
        if (a.x < bounds.minX || a.x > bounds.maxX || a.y < bounds.minY || a.y > bounds.maxY) {
          throw new RangeError(`CrowdEvacuation: agents[${i}] (${a.x}, ${a.y}) 在边界外`);
        }
        if (obstacles.some((o) => isInsideObstacle(a.x, a.y, o, 0))) {
          throw new RangeError(`CrowdEvacuation: agents[${i}] (${a.x}, ${a.y}) 在障碍内`);
        }
        return { x: a.x, y: a.y, vx: a.vx ?? 0, vy: a.vy ?? 0, speed: a.speed, evacuated: !!a.evacuated };
      });
    } else {
      this.agents = createAgents({ ...options.agents }, bounds, obstacles, agentRadius);
    }
    const n = this.agents.length;
    this._initial = new Float64Array(new ArrayBuffer(n * 2 * 8));
    this._ax = new Float64Array(new ArrayBuffer(n * 8));
    this._ay = new Float64Array(new ArrayBuffer(n * 8));
    this._dx = new Float64Array(new ArrayBuffer(n * 8));
    this._dy = new Float64Array(new ArrayBuffer(n * 8));
    for (let i = 0; i < n; i++) {
      if (this.agents[i].evacuated) this._evacuatedCount++;
      this._initial[i * 2] = this.agents[i].x;
      this._initial[i * 2 + 1] = this.agents[i].y;
    }
    if (this._evacuatedCount === n) this.timeToClear = 0;
  }

  /** 已撤离人数。 */
  get evacuatedCount(): number {
    return this._evacuatedCount;
  }

  /** 未撤离人数。 */
  get remaining(): number {
    return this.agents.length - this._evacuatedCount;
  }

  /** 是否全部撤离。 */
  get cleared(): boolean {
    return this._evacuatedCount === this.agents.length;
  }

  /** 回到初始状态（位置 / 速度 / 撤离标记 / 时间）。 */
  reset(): void {
    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      a.x = this._initial[i * 2];
      a.y = this._initial[i * 2 + 1];
      a.vx = 0;
      a.vy = 0;
      a.evacuated = false;
    }
    this._evacuatedCount = 0;
    this.time = 0;
    this.timeToClear = null;
  }

  /** 当前快照。 */
  stats(): CrowdStats {
    let m = 0;
    for (const a of this.agents) {
      if (a.evacuated) continue;
      const s = Math.hypot(a.vx, a.vy);
      if (s > m) m = s;
    }
    return { time: this.time, evacuatedCount: this._evacuatedCount, remaining: this.remaining, maxSpeed: m, timeToClear: this.timeToClear };
  }

  /** 质点位置拷贝（x, y 交错，2·n；已撤离的保持原地）。 */
  agentPositions(out?: Float64Array<ArrayBuffer>): Float64Array<ArrayBuffer> {
    const n = this.agents.length * 2;
    const dst = out ?? new Float64Array(new ArrayBuffer(n * 8));
    if (dst.length < n) throw new RangeError(`CrowdEvacuation.agentPositions: out 长度须 ≥ ${n}，收到 ${dst.length}`);
    for (let i = 0; i < this.agents.length; i++) {
      dst[i * 2] = this.agents[i].x;
      dst[i * 2 + 1] = this.agents[i].y;
    }
    return dst;
  }

  /** 推进一步；已清空后调用是 no-op。 */
  step(): CrowdStats {
    if (this.cleared) return this.stats();
    const agents = this.agents;
    const n = agents.length;
    const dt = this.dt;
    const ax = this._ax;
    const ay = this._ay;
    const dxs = this._dx;
    const dys = this._dy;
    const exits = this.exits;
    const maxSpeed = this.maxSpeed;
    const drive = 1 / this.relaxTime;

    // 1. 目标力：最近出口
    for (let i = 0; i < n; i++) {
      const a = agents[i];
      if (a.evacuated) { ax[i] = 0; ay[i] = 0; continue; }
      let best = -1;
      let bestD2 = Infinity;
      for (let e = 0; e < exits.length; e++) {
        const ex = exits[e].x - a.x;
        const ey = exits[e].y - a.y;
        const d2 = ex * ex + ey * ey;
        if (d2 < bestD2) { bestD2 = d2; best = e; }
      }
      let ux = exits[best].x - a.x;
      let uy = exits[best].y - a.y;
      const d = Math.hypot(ux, uy);
      if (d > 1e-9) { ux /= d; uy /= d; } else { ux = 0; uy = 0; }
      dxs[i] = ux;
      dys[i] = uy;
      const want = Math.min(a.speed, maxSpeed);
      ax[i] = (ux * want - a.vx) * drive;
      ay[i] = (uy * want - a.vy) * drive;
    }

    // 2. 人-人排斥（对称，O(n²)）+ 最小间距硬分离
    const R = this.neighborRadius;
    const R2 = R * R;
    const dmin = 2 * this.agentRadius;
    for (let i = 0; i < n; i++) {
      const a = agents[i];
      if (a.evacuated) continue;
      for (let j = i + 1; j < n; j++) {
        const b = agents[j];
        if (b.evacuated) continue;
        let dx = a.x - b.x;
        let dy = a.y - b.y;
        let d2 = dx * dx + dy * dy;
        if (d2 >= R2) continue;
        let d = Math.sqrt(d2);
        if (d < 1e-9) { dx = 1; dy = 0; d = 1; d2 = 1; }
        const ux = dx / d;
        const uy = dy / d;
        if (d < dmin && dmin > 0) {
          const push = (dmin - d) * 0.5;
          a.x += ux * push;
          a.y += uy * push;
          b.x -= ux * push;
          b.y -= uy * push;
          d = dmin;
          d2 = dmin * dmin;
        }
        const f = (this.kAgent * (1 - d / R)) / d2;
        ax[i] += ux * f;
        ay[i] += uy * f;
        ax[j] -= ux * f;
        ay[j] -= uy * f;
      }
    }

    // 3. 障碍 + 边界
    const range = this.agentRadius + 0.8;
    const { minX, minY, maxX, maxY } = this.bounds;
    for (let i = 0; i < n; i++) {
      const a = agents[i];
      if (a.evacuated) continue;
      for (const o of this.obstacles) {
        const cx = Math.min(o.x + o.hx, Math.max(o.x - o.hx, a.x));
        const cy = Math.min(o.y + o.hy, Math.max(o.y - o.hy, a.y));
        const dx = a.x - cx;
        const dy = a.y - cy;
        let d = Math.hypot(dx, dy);
        if (d >= range) continue;
        let nx: number;
        let ny: number;
        if (d < 1e-9) {
          // 中心在盒内：最近的那个面
          const left = a.x - (o.x - o.hx), right = o.x + o.hx - a.x;
          const bottom = a.y - (o.y - o.hy), top = o.y + o.hy - a.y;
          const m = Math.min(left, right, bottom, top);
          if (m === left) { nx = -1; ny = 0; a.x = o.x - o.hx - this.agentRadius; }
          else if (m === right) { nx = 1; ny = 0; a.x = o.x + o.hx + this.agentRadius; }
          else if (m === bottom) { nx = 0; ny = -1; a.y = o.y - o.hy - this.agentRadius; }
          else { nx = 0; ny = 1; a.y = o.y + o.hy + this.agentRadius; }
          d = this.agentRadius;
        } else {
          nx = dx / d;
          ny = dy / d;
          if (d < this.agentRadius) {
            a.x = cx + nx * this.agentRadius;
            a.y = cy + ny * this.agentRadius;
            d = this.agentRadius;
          }
        }
        const push = this.kObstacle * (1 - d / range);
        ax[i] += nx * push;
        ay[i] += ny * push;
        // 切向导流：目标方向顶着障碍面 → 顺切向补一分力（取目标方向的切向分量一侧）
        const facing = dxs[i] * nx + dys[i] * ny;
        if (facing < -0.3) {
          let tx = -ny;
          let ty = nx;
          if (dxs[i] * tx + dys[i] * ty < 0) { tx = -tx; ty = -ty; }
          ax[i] += tx * this.kObstacle * 0.35 * (-facing);
          ay[i] += ty * this.kObstacle * 0.35 * (-facing);
        }
      }
      // 边界
      if (a.x - minX < WALL_RANGE_M) ax[i] += this.kWall * (1 - (a.x - minX) / WALL_RANGE_M);
      if (maxX - a.x < WALL_RANGE_M) ax[i] -= this.kWall * (1 - (maxX - a.x) / WALL_RANGE_M);
      if (a.y - minY < WALL_RANGE_M) ay[i] += this.kWall * (1 - (a.y - minY) / WALL_RANGE_M);
      if (maxY - a.y < WALL_RANGE_M) ay[i] -= this.kWall * (1 - (maxY - a.y) / WALL_RANGE_M);
    }

    // 4. 积分 + 限速 + 硬约束 + 出口判定
    for (let i = 0; i < n; i++) {
      const a = agents[i];
      if (a.evacuated) continue;
      a.vx += ax[i] * dt;
      a.vy += ay[i] * dt;
      const sp = Math.hypot(a.vx, a.vy);
      if (sp > maxSpeed && sp > 0) {
        a.vx *= maxSpeed / sp;
        a.vy *= maxSpeed / sp;
      }
      a.x += a.vx * dt;
      a.y += a.vy * dt;
      a.x = Math.min(maxX, Math.max(minX, a.x));
      a.y = Math.min(maxY, Math.max(minY, a.y));
      for (const o of this.obstacles) {
        if (isInsideObstacle(a.x, a.y, o, this.agentRadius)) {
          const left = a.x - (o.x - o.hx), right = o.x + o.hx - a.x;
          const bottom = a.y - (o.y - o.hy), top = o.y + o.hy - a.y;
          const m = Math.min(left, right, bottom, top);
          if (m === left) a.x = o.x - o.hx - this.agentRadius;
          else if (m === right) a.x = o.x + o.hx + this.agentRadius;
          else if (m === bottom) a.y = o.y - o.hy - this.agentRadius;
          else a.y = o.y + o.hy + this.agentRadius;
        }
      }
      for (const e of exits) {
        const ex = e.x - a.x;
        const ey = e.y - a.y;
        if (ex * ex + ey * ey <= e.r * e.r) {
          a.evacuated = true;
          a.vx = 0;
          a.vy = 0;
          this._evacuatedCount++;
          break;
        }
      }
    }
    this.time += dt;
    if (this.cleared && this.timeToClear === null) this.timeToClear = this.time;
    return this.stats();
  }

  /** 最多推 `maxSteps` 步直到清空；返回实际步数。 */
  run(maxSteps: number): number {
    if (!Number.isInteger(maxSteps) || maxSteps < 0) {
      throw new RangeError(`CrowdEvacuation.run: maxSteps 须为 ≥ 0 的整数，收到 ${maxSteps}`);
    }
    let steps = 0;
    while (steps < maxSteps && !this.cleared) {
      this.step();
      steps++;
    }
    return steps;
  }
}

export default CrowdEvacuation;
