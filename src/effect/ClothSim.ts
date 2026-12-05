import { EARTH_SEMI_MAJOR_M } from './VegetationPlacement';
import type { EnuFrame } from './VegetationPlacement';

/**
 * ClothSim - 质点-弹簧 verlet 布料（任务包 H，2026-12-05）。纯 CPU、确定性。
 *
 * 局部坐标为**米制 ENU**（x = 东、y = 北、z = 上），网格 `nx × ny` 个质点，
 * `index(i, j) = j·nx + i`，第 0 行（j = 0）是「顶行」。积分：
 *
 * ```text
 * x_{n+1} = x_n + (x_n − x_{n−1})·(1 − damping) + a·dt²
 * ```
 *
 * 约束迭代 `iterations` 次：结构（相邻横竖，静息长 s）、剪切（两条对角，s√2）、
 * 弯曲（隔一个，2s）；每次把两点各挪 `stiffness · ½ · (|d| − rest)`（一端钉住时
 * 另一端挪全量）。钉住质点位置恒等于初始位置。`applyWind` 给每点加
 * `dir·strength·(0.5 + 0.5·sin(time·2.3 + x·0.7 + y·1.3 + z·0.9))`（力 / 单位质量，
 * 即加速度，m/s²），力在每次 `step` 后清零。
 *
 * 两种初始姿态：`'vertical'`（x-z 平面内垂直挂起，缺省；顶行钉住即「横幅」）与
 * `'horizontal'`（x-y 平面内平铺，顶行钉住后受重力下垂）。
 *
 * 世界坐标换算见 `enuToEcefNormalized`（./VegetationPlacement）；几何见
 * {@link buildClothMesh}。
 *
 * ```ts
 * const cloth = new ClothSim({ nx: 24, ny: 16, spacingM: 0.25 });
 * cloth.applyWind([0, 1, 0], 8, t);
 * cloth.step(1 / 60);
 * const mesh = buildClothMesh(cloth.positions, cloth.nx, cloth.ny, frame);
 * prim.updateVertices(mesh.vertices);
 * ```
 */

export type ClothPose = 'vertical' | 'horizontal';

export interface ClothSimOptions {
  /** 每行质点数（≥ 2）。 */
  nx: number;
  /** 每列（行数）质点数（≥ 2）；第 0 行为顶行。 */
  ny: number;
  /** 相邻质点静息距离（米，> 0）。缺省 0.25。 */
  spacingM?: number;
  /** 重力加速度（m/s²，沿局部 −z）。缺省 9.81。 */
  gravity?: number;
  /** 速度阻尼（0 = 无，须 < 1）。缺省 0.015。 */
  damping?: number;
  /** 约束迭代次数（≥ 1）。缺省 5。 */
  iterations?: number;
  /** 约束刚度（0–1，1 = 每次迭代完全修正）。缺省 1。 */
  stiffness?: number;
  /** 钉住的行（j），null = 不钉。缺省 0（顶行）。 */
  pinnedRow?: number | null;
  /** 钉住的列（i），null = 不钉。缺省 null。 */
  pinnedColumn?: number | null;
  /** 初始姿态。缺省 'vertical'。 */
  initialPose?: ClothPose;
}

export class ClothSim {
  readonly nx: number;
  readonly ny: number;
  readonly spacingM: number;
  /** 重力加速度（m/s²）。 */
  gravity: number;
  /** 速度阻尼。 */
  damping: number;
  /** 约束迭代次数。 */
  iterations: number;
  /** 约束刚度。 */
  stiffness: number;

  /** 结构约束数。 */
  readonly structuralCount: number;
  /** 剪切约束数。 */
  readonly shearCount: number;
  /** 弯曲约束数。 */
  readonly bendCount: number;

  private readonly _initial: Float64Array<ArrayBuffer>;
  private readonly _pos: Float64Array<ArrayBuffer>;
  private readonly _prev: Float64Array<ArrayBuffer>;
  private readonly _force: Float64Array<ArrayBuffer>;
  private readonly _pinned: Uint8Array;
  private readonly _ca: Int32Array<ArrayBuffer>;
  private readonly _cb: Int32Array<ArrayBuffer>;
  private readonly _rest: Float64Array<ArrayBuffer>;
  private _time = 0;
  private _lastDt = 0;

  constructor(options: ClothSimOptions) {
    if (!options) throw new TypeError('ClothSim: 缺少 options');
    const { nx, ny } = options;
    if (!Number.isInteger(nx) || nx < 2) throw new RangeError(`ClothSim: nx 须为 ≥ 2 的整数，收到 ${nx}`);
    if (!Number.isInteger(ny) || ny < 2) throw new RangeError(`ClothSim: ny 须为 ≥ 2 的整数，收到 ${ny}`);
    this.nx = nx;
    this.ny = ny;
    this.spacingM = options.spacingM ?? 0.25;
    if (!(this.spacingM > 0) || !Number.isFinite(this.spacingM)) {
      throw new RangeError(`ClothSim: spacingM 须为正有限数，收到 ${this.spacingM}`);
    }
    this.gravity = options.gravity ?? 9.81;
    if (!Number.isFinite(this.gravity)) throw new RangeError(`ClothSim: gravity 须为有限数，收到 ${this.gravity}`);
    this.damping = options.damping ?? 0.015;
    if (!(this.damping >= 0) || this.damping >= 1 || !Number.isFinite(this.damping)) {
      throw new RangeError(`ClothSim: damping 须在 [0, 1)，收到 ${this.damping}`);
    }
    this.iterations = options.iterations ?? 5;
    if (!Number.isInteger(this.iterations) || this.iterations < 1) {
      throw new RangeError(`ClothSim: iterations 须为 ≥ 1 的整数，收到 ${this.iterations}`);
    }
    this.stiffness = options.stiffness ?? 1;
    if (!(this.stiffness > 0) || this.stiffness > 1 || !Number.isFinite(this.stiffness)) {
      throw new RangeError(`ClothSim: stiffness 须在 (0, 1]，收到 ${this.stiffness}`);
    }
    const pose = options.initialPose ?? 'vertical';
    if (pose !== 'vertical' && pose !== 'horizontal') {
      throw new RangeError(`ClothSim: initialPose 须为 'vertical' | 'horizontal'，收到 ${pose}`);
    }

    const n = nx * ny;
    this._initial = new Float64Array(new ArrayBuffer(n * 3 * 8));
    this._pos = new Float64Array(new ArrayBuffer(n * 3 * 8));
    this._prev = new Float64Array(new ArrayBuffer(n * 3 * 8));
    this._force = new Float64Array(new ArrayBuffer(n * 3 * 8));
    this._pinned = new Uint8Array(n);
    const s = this.spacingM;
    const x0 = -(nx - 1) / 2;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const o = (j * nx + i) * 3;
        this._initial[o] = (x0 + i) * s;
        if (pose === 'vertical') {
          this._initial[o + 1] = 0;
          this._initial[o + 2] = 0 - j * s;   // 0 − 0·s = +0（不用 −j·s，避免顶行出现 −0）
        } else {
          this._initial[o + 1] = j * s;
          this._initial[o + 2] = 0;
        }
      }
    }

    // 约束：结构 / 剪切 / 弯曲
    let ns = 0, nh = 0, nb = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        if (i + 1 < nx) ns++;
        if (j + 1 < ny) ns++;
        if (i + 1 < nx && j + 1 < ny) nh += 2;
        if (i + 2 < nx) nb++;
        if (j + 2 < ny) nb++;
      }
    }
    this.structuralCount = ns;
    this.shearCount = nh;
    this.bendCount = nb;
    const total = ns + nh + nb;
    this._ca = new Int32Array(new ArrayBuffer(total * 4));
    this._cb = new Int32Array(new ArrayBuffer(total * 4));
    this._rest = new Float64Array(new ArrayBuffer(total * 8));
    let c = 0;
    const diag = s * Math.SQRT2;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const a = j * nx + i;
        if (i + 1 < nx) { this._ca[c] = a; this._cb[c] = a + 1; this._rest[c] = s; c++; }
        if (j + 1 < ny) { this._ca[c] = a; this._cb[c] = a + nx; this._rest[c] = s; c++; }
      }
    }
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const a = j * nx + i;
        if (i + 1 < nx && j + 1 < ny) {
          this._ca[c] = a; this._cb[c] = a + nx + 1; this._rest[c] = diag; c++;
          this._ca[c] = a + 1; this._cb[c] = a + nx; this._rest[c] = diag; c++;
        }
      }
    }
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const a = j * nx + i;
        if (i + 2 < nx) { this._ca[c] = a; this._cb[c] = a + 2; this._rest[c] = 2 * s; c++; }
        if (j + 2 < ny) { this._ca[c] = a; this._cb[c] = a + 2 * nx; this._rest[c] = 2 * s; c++; }
      }
    }

    const pinnedRow = options.pinnedRow === undefined ? 0 : options.pinnedRow;
    if (pinnedRow !== null) {
      if (!Number.isInteger(pinnedRow) || pinnedRow < 0 || pinnedRow >= ny) {
        throw new RangeError(`ClothSim: pinnedRow 须为 [0, ${ny - 1}] 内的整数或 null，收到 ${pinnedRow}`);
      }
      this.pinRow(pinnedRow);
    }
    const pinnedColumn = options.pinnedColumn ?? null;
    if (pinnedColumn !== null) {
      if (!Number.isInteger(pinnedColumn) || pinnedColumn < 0 || pinnedColumn >= nx) {
        throw new RangeError(`ClothSim: pinnedColumn 须为 [0, ${nx - 1}] 内的整数或 null，收到 ${pinnedColumn}`);
      }
      this.pinColumn(pinnedColumn);
    }
    this.reset();
  }

  /** 质点数（nx·ny）。 */
  get particleCount(): number {
    return this.nx * this.ny;
  }

  /** 约束总数。 */
  get constraintCount(): number {
    return this._ca.length;
  }

  /** 累计模拟时间（秒）。 */
  get time(): number {
    return this._time;
  }

  /** 上一步的 dt（秒；未步进过为 0）。 */
  get lastDt(): number {
    return this._lastDt;
  }

  /** 当前位置（局部 ENU 米，xyz 交错；内部缓冲的只读视图，步进后原地变化）。 */
  get positions(): Readonly<Float64Array<ArrayBuffer>> {
    return this._pos;
  }

  /** 钉住标记（每质点 0 / 1，只读视图）。 */
  get pinned(): Readonly<Uint8Array> {
    return this._pinned;
  }

  isPinned(i: number, j: number): boolean {
    return this._pinned[this._index(i, j)] !== 0;
  }

  setPinned(i: number, j: number, on: boolean): void {
    this._pinned[this._index(i, j)] = on ? 1 : 0;
    if (on) {
      const o = this._index(i, j) * 3;
      this._pos[o] = this._initial[o];
      this._pos[o + 1] = this._initial[o + 1];
      this._pos[o + 2] = this._initial[o + 2];
      this._prev[o] = this._initial[o];
      this._prev[o + 1] = this._initial[o + 1];
      this._prev[o + 2] = this._initial[o + 2];
    }
  }

  /** 钉住整行（j）。 */
  pinRow(j: number): void {
    if (!Number.isInteger(j) || j < 0 || j >= this.ny) {
      throw new RangeError(`ClothSim.pinRow: j 须为 [0, ${this.ny - 1}] 内的整数，收到 ${j}`);
    }
    for (let i = 0; i < this.nx; i++) this.setPinned(i, j, true);
  }

  /** 钉住整列（i）。 */
  pinColumn(i: number): void {
    if (!Number.isInteger(i) || i < 0 || i >= this.nx) {
      throw new RangeError(`ClothSim.pinColumn: i 须为 [0, ${this.nx - 1}] 内的整数，收到 ${i}`);
    }
    for (let j = 0; j < this.ny; j++) this.setPinned(i, j, true);
  }

  /** 解除全部钉住。 */
  unpinAll(): void {
    this._pinned.fill(0);
  }

  /** 回到初始姿态（位置 / 上一步位置 / 力 / 时间全清）。 */
  reset(): void {
    this._pos.set(this._initial);
    this._prev.set(this._initial);
    this._force.fill(0);
    this._time = 0;
    this._lastDt = 0;
  }

  /**
   * 风力（累积，下一次 `step` 后清零）：每点加速度
   * `dir̂ · strength · (0.5 + 0.5·sin(time·2.3 + x·0.7 + y·1.3 + z·0.9))`。
   * @param dir       局部 ENU 方向（任意非零向量，内部归一化）
   * @param strength  加速度幅值（m/s²，有限数）
   * @param time      阵风相位时间（秒）
   */
  applyWind(dir: readonly [number, number, number], strength: number, time: number): void {
    if (!dir || dir.length !== 3 || !dir.every(Number.isFinite) || Math.hypot(dir[0], dir[1], dir[2]) < 1e-12) {
      throw new RangeError(`ClothSim.applyWind: dir 须为非零有限向量，收到 ${JSON.stringify(dir)}`);
    }
    if (!Number.isFinite(strength)) throw new RangeError(`ClothSim.applyWind: strength 须为有限数，收到 ${strength}`);
    if (!Number.isFinite(time)) throw new RangeError(`ClothSim.applyWind: time 须为有限数，收到 ${time}`);
    const l = Math.hypot(dir[0], dir[1], dir[2]);
    const dx = (dir[0] / l) * strength;
    const dy = (dir[1] / l) * strength;
    const dz = (dir[2] / l) * strength;
    const p = this._pos;
    const f = this._force;
    for (let k = 0; k < p.length; k += 3) {
      const gust = 0.5 + 0.5 * Math.sin(time * 2.3 + p[k] * 0.7 + p[k + 1] * 1.3 + p[k + 2] * 0.9);
      f[k] += dx * gust;
      f[k + 1] += dy * gust;
      f[k + 2] += dz * gust;
    }
  }

  /** 单点外力（累积，下一次 `step` 后清零）。 */
  applyForce(i: number, j: number, fx: number, fy: number, fz: number): void {
    if (![fx, fy, fz].every(Number.isFinite)) {
      throw new RangeError(`ClothSim.applyForce: 力须为有限数，收到 (${fx}, ${fy}, ${fz})`);
    }
    const o = this._index(i, j) * 3;
    this._force[o] += fx;
    this._force[o + 1] += fy;
    this._force[o + 2] += fz;
  }

  /** 推进一步（verlet + 约束迭代）；dt 须为正有限数。 */
  step(dt: number): void {
    if (!(dt > 0) || !Number.isFinite(dt)) {
      throw new RangeError(`ClothSim.step: dt 须为正有限数，收到 ${dt}`);
    }
    const pos = this._pos;
    const prev = this._prev;
    const force = this._force;
    const pinned = this._pinned;
    const dt2 = dt * dt;
    const keep = 1 - this.damping;
    const g = -this.gravity;
    for (let k = 0; k < pos.length; k += 3) {
      if (pinned[k / 3] !== 0) {
        prev[k] = pos[k];
        prev[k + 1] = pos[k + 1];
        prev[k + 2] = pos[k + 2];
        force[k] = 0; force[k + 1] = 0; force[k + 2] = 0;
        continue;
      }
      const x0 = pos[k], y0 = pos[k + 1], z0 = pos[k + 2];
      pos[k] = x0 + (x0 - prev[k]) * keep + force[k] * dt2;
      pos[k + 1] = y0 + (y0 - prev[k + 1]) * keep + force[k + 1] * dt2;
      pos[k + 2] = z0 + (z0 - prev[k + 2]) * keep + (g + force[k + 2]) * dt2;
      prev[k] = x0; prev[k + 1] = y0; prev[k + 2] = z0;
      force[k] = 0; force[k + 1] = 0; force[k + 2] = 0;
    }
    for (let it = 0; it < this.iterations; it++) this._solve();
    this._time += dt;
    this._lastDt = dt;
  }

  /** 当前位置拷贝（f32，xyz 交错，3·n）；给出 `out` 时写入其中（长度须 ≥ 3·n）。 */
  getPositions(out?: Float32Array<ArrayBuffer>): Float32Array<ArrayBuffer> {
    const n = this.particleCount * 3;
    const dst = out ?? new Float32Array(new ArrayBuffer(n * 4));
    if (dst.length < n) throw new RangeError(`ClothSim.getPositions: out 长度须 ≥ ${n}，收到 ${dst.length}`);
    for (let k = 0; k < n; k++) dst[k] = this._pos[k];
    return dst;
  }

  /** 质点速度（m/s；verlet 差分 `(pos − prev) / lastDt`，未步进过返回 0）。 */
  velocity(i: number, j: number, out: [number, number, number] = [0, 0, 0]): [number, number, number] {
    const o = this._index(i, j) * 3;
    const inv = this._lastDt > 0 ? 1 / this._lastDt : 0;
    out[0] = (this._pos[o] - this._prev[o]) * inv;
    out[1] = (this._pos[o + 1] - this._prev[o + 1]) * inv;
    out[2] = (this._pos[o + 2] - this._prev[o + 2]) * inv;
    return out;
  }

  /** 最大质点速率（m/s）。 */
  maxSpeed(): number {
    const inv = this._lastDt > 0 ? 1 / this._lastDt : 0;
    let m = 0;
    for (let k = 0; k < this._pos.length; k += 3) {
      const vx = (this._pos[k] - this._prev[k]) * inv;
      const vy = (this._pos[k + 1] - this._prev[k + 1]) * inv;
      const vz = (this._pos[k + 2] - this._prev[k + 2]) * inv;
      const s = vx * vx + vy * vy + vz * vz;
      if (s > m) m = s;
    }
    return Math.sqrt(m);
  }

  /** 平动动能（单位质量，J）：½ Σ |v|²，钉住质点不计。 */
  kineticEnergy(): number {
    const inv = this._lastDt > 0 ? 1 / this._lastDt : 0;
    let e = 0;
    for (let k = 0; k < this._pos.length; k += 3) {
      if (this._pinned[k / 3] !== 0) continue;
      const vx = (this._pos[k] - this._prev[k]) * inv;
      const vy = (this._pos[k + 1] - this._prev[k + 1]) * inv;
      const vz = (this._pos[k + 2] - this._prev[k + 2]) * inv;
      e += 0.5 * (vx * vx + vy * vy + vz * vz);
    }
    return e;
  }

  /** 重力势能（单位质量，J，以 z = 0 为零点）：Σ g·z。 */
  potentialEnergy(): number {
    let e = 0;
    for (let k = 2; k < this._pos.length; k += 3) e += this.gravity * this._pos[k];
    return e;
  }

  /** 总机械能 = 动能 + 势能。 */
  totalEnergy(): number {
    return this.kineticEnergy() + this.potentialEnergy();
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  private _index(i: number, j: number): number {
    if (!Number.isInteger(i) || i < 0 || i >= this.nx || !Number.isInteger(j) || j < 0 || j >= this.ny) {
      throw new RangeError(`ClothSim: 质点索引 (${i}, ${j}) 超出网格 ${this.nx}×${this.ny}`);
    }
    return j * this.nx + i;
  }

  private _solve(): void {
    const pos = this._pos;
    const pinned = this._pinned;
    const ca = this._ca;
    const cb = this._cb;
    const rest = this._rest;
    const k = 0.5 * this.stiffness;
    for (let c = 0; c < ca.length; c++) {
      const a = ca[c];
      const b = cb[c];
      const pa = pinned[a] !== 0;
      const pb = pinned[b] !== 0;
      if (pa && pb) continue;
      const a3 = a * 3;
      const b3 = b * 3;
      const dx = pos[b3] - pos[a3];
      const dy = pos[b3 + 1] - pos[a3 + 1];
      const dz = pos[b3 + 2] - pos[a3 + 2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (!(d > 1e-12)) continue;
      let diff = ((d - rest[c]) / d) * k;
      if (pa || pb) diff *= 2; // 一端钉住：另一端挪全量
      if (!pa) {
        pos[a3] += dx * diff;
        pos[a3 + 1] += dy * diff;
        pos[a3 + 2] += dz * diff;
      }
      if (!pb) {
        pos[b3] -= dx * diff;
        pos[b3 + 1] -= dy * diff;
        pos[b3 + 2] -= dz * diff;
      }
    }
  }
}

// ── 几何 ─────────────────────────────────────────────────────────────────────

/** 每顶点浮点数：pos3 + normal3 + uv2（引擎 `Primitive` 8 float 布局）。 */
export const CLOTH_FLOATS_PER_VERTEX = 8;

export interface ClothMeshOptions {
  /** 双面：复制一份顶点（法向取反、绕序反转），`Primitive` 的 cull back 下两面都可 Lit。缺省 true。 */
  doubleSided?: boolean;
  /**
   * 包围球余量（米，≥ 0）：追加 2 个不被索引的顶点到 ±(pad, pad, pad)，把 `Primitive`
   * 构造期算出的局部包围球撑大，风把布料吹出静止姿态包络时不会被视锥误剔除。缺省 0。
   */
  paddingM?: number;
}

export interface ClothMesh {
  /** 交错顶点（相对 pivot 的归一化 ECEF 偏移 + 法向 + uv），可直接 `Primitive.updateVertices`。 */
  vertices: Float32Array<ArrayBuffer>;
  /** 索引（双面时两份）。 */
  indices: Uint32Array<ArrayBuffer>;
  /** 质点数（nx·ny）。 */
  particleCount: number;
  /** 顶点缓冲顶点数（双面 + 余量顶点都算）。 */
  vertexCount: number;
  indexCount: number;
}

/**
 * 布料网格：`positions` = 局部 ENU 米（{@link ClothSim.getPositions} / `positions`），
 * 经 `frame`（pivot 处的 ENU 基）换成**相对 pivot 的归一化 ECEF 偏移**（f32，亚毫米），
 * 配 `Primitive({ origin: pivot })` 走引擎 RTC 精确路径。法向 = 相邻两切向叉积
 * （垂直姿态下指向 +y），uv = (i/(nx−1), 1 − j/(ny−1))。
 */
export function buildClothMesh(
  positions: ArrayLike<number>,
  nx: number,
  ny: number,
  frame: EnuFrame,
  options?: ClothMeshOptions,
): ClothMesh {
  if (!Number.isInteger(nx) || nx < 2 || !Number.isInteger(ny) || ny < 2) {
    throw new RangeError(`buildClothMesh: nx / ny 须为 ≥ 2 的整数，收到 ${nx}×${ny}`);
  }
  const n = nx * ny;
  if (!positions || positions.length < n * 3) {
    throw new RangeError(`buildClothMesh: positions 至少 ${n * 3} 个数，收到 ${positions ? positions.length : 0}`);
  }
  if (!frame || !frame.east || !frame.north || !frame.up) throw new TypeError('buildClothMesh: 缺少 ENU frame');
  for (let k = 0; k < n * 3; k++) {
    if (!Number.isFinite(positions[k])) throw new RangeError(`buildClothMesh: positions[${k}] 不是有限数`);
  }
  const doubleSided = options?.doubleSided ?? true;
  const paddingM = options?.paddingM ?? 0;
  if (!(paddingM >= 0) || !Number.isFinite(paddingM)) {
    throw new RangeError(`buildClothMesh: paddingM 须为 ≥ 0 的有限数，收到 ${paddingM}`);
  }
  const padCount = paddingM > 0 ? 2 : 0;
  const vertexCount = n * (doubleSided ? 2 : 1) + padCount;
  const cells = (nx - 1) * (ny - 1);
  const indexCount = cells * 6 * (doubleSided ? 2 : 1);
  const vertices = new Float32Array(new ArrayBuffer(vertexCount * CLOTH_FLOATS_PER_VERTEX * 4));
  const indices = new Uint32Array(new ArrayBuffer(indexCount * 4));
  const invR = 1 / EARTH_SEMI_MAJOR_M;

  const relX = (x: number, y: number, z: number): number => (frame.east[0] * x + frame.north[0] * y + frame.up[0] * z) * invR;
  const relY = (x: number, y: number, z: number): number => (frame.east[1] * x + frame.north[1] * y + frame.up[1] * z) * invR;
  const relZ = (x: number, y: number, z: number): number => (frame.east[2] * x + frame.north[2] * y + frame.up[2] * z) * invR;
  const px = (i: number, j: number): number => positions[(j * nx + i) * 3];
  const py = (i: number, j: number): number => positions[(j * nx + i) * 3 + 1];
  const pz = (i: number, j: number): number => positions[(j * nx + i) * 3 + 2];

  const writeParticle = (v: number, i: number, j: number, side: number): void => {
    // 切向：u 沿行（+x 方向）、v 沿列（+j）；法向 = u × v（垂直姿态下 = +y）
    const i0 = Math.max(0, i - 1), i1 = Math.min(nx - 1, i + 1);
    const j0 = Math.max(0, j - 1), j1 = Math.min(ny - 1, j + 1);
    const tux = px(i1, j) - px(i0, j), tuy = py(i1, j) - py(i0, j), tuz = pz(i1, j) - pz(i0, j);
    const tvx = px(i, j1) - px(i, j0), tvy = py(i, j1) - py(i, j0), tvz = pz(i, j1) - pz(i, j0);
    let nlx = tuy * tvz - tuz * tvy;
    let nly = tuz * tvx - tux * tvz;
    let nlz = tux * tvy - tuy * tvx;
    const nl = Math.hypot(nlx, nly, nlz);
    if (nl < 1e-12) { nlx = 0; nly = 0; nlz = 1; } else { nlx /= nl; nly /= nl; nlz /= nl; }
    if (side < 0) { nlx = -nlx; nly = -nly; nlz = -nlz; }
    const x = px(i, j), y = py(i, j), z = pz(i, j);
    const o = v * CLOTH_FLOATS_PER_VERTEX;
    vertices[o] = relX(x, y, z);
    vertices[o + 1] = relY(x, y, z);
    vertices[o + 2] = relZ(x, y, z);
    vertices[o + 3] = (frame.east[0] * nlx + frame.north[0] * nly + frame.up[0] * nlz);
    vertices[o + 4] = (frame.east[1] * nlx + frame.north[1] * nly + frame.up[1] * nlz);
    vertices[o + 5] = (frame.east[2] * nlx + frame.north[2] * nly + frame.up[2] * nlz);
    vertices[o + 6] = i / (nx - 1);
    vertices[o + 7] = 1 - j / (ny - 1);
  };

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) writeParticle(j * nx + i, i, j, 1);
  }
  if (doubleSided) {
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) writeParticle(n + j * nx + i, i, j, -1);
    }
  }
  // 余量顶点：±(pad, pad, pad) 米（ENU）→ 相对偏移；法向取 up；不被索引
  for (let s = 0; s < padCount; s++) {
    const sign = s === 0 ? -1 : 1;
    const o = (n * (doubleSided ? 2 : 1) + s) * CLOTH_FLOATS_PER_VERTEX;
    vertices[o] = relX(sign * paddingM, sign * paddingM, sign * paddingM);
    vertices[o + 1] = relY(sign * paddingM, sign * paddingM, sign * paddingM);
    vertices[o + 2] = relZ(sign * paddingM, sign * paddingM, sign * paddingM);
    vertices[o + 3] = frame.up[0];
    vertices[o + 4] = frame.up[1];
    vertices[o + 5] = frame.up[2];
    vertices[o + 6] = 0;
    vertices[o + 7] = 0;
  }

  // 索引：正面 (a, b, c) (b, d, c) 几何法向 = u × v；背面偏移 n 并反转绕序
  let t = 0;
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;
      indices[t++] = a; indices[t++] = b; indices[t++] = c;
      indices[t++] = b; indices[t++] = d; indices[t++] = c;
      if (doubleSided) {
        indices[t++] = n + a; indices[t++] = n + c; indices[t++] = n + b;
        indices[t++] = n + b; indices[t++] = n + c; indices[t++] = n + d;
      }
    }
  }
  return { vertices, indices, particleCount: n, vertexCount, indexCount };
}

export default ClothSim;
