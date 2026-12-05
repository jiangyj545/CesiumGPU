import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';

/**
 * FireSpreadCA - 元胞自动机林火蔓延（任务包 D，2026-12-05，Rothermel 简化版）。
 *
 * 网格：`index = iy · nx + ix`，ix 向东递增、**iy 向北递增（第 0 行 = 南边）**；
 * 每格 `state ∈ {0 intact, 1 burning, 2 burned}`、`fuel ∈ {0 不燃, 1 草, 2 灌木, 3 林}`、
 * `dem`（米，可选）。
 *
 * 蔓延速率（{@link rothermelSpreadRate}，m/min，对「接收格」的燃料算）：
 *
 *   R0  = 燃料基础速率：0 / 草 3 / 灌木 6 / 林 9
 *   φw  = C · (windSpeed / 8 m/s) · cos(Δθ)       Δθ = 风吹向 与 传播方向的夹角（顺风正、逆风负）
 *   φs  = K · tan(slope)                           沿传播方向 (dem[接收格] − dem[燃烧格]) / 距离（上坡正）
 *   R   = R0 · (1 + φw) · (1 + φs) · (1 − moisture)   （下限 0）
 *
 * 每步 `step(dt)`：对每个有燃烧邻居的可燃格 N，取 8 邻域里最大的「加热进度」
 * `heat = (t − t_B) · R / dist`（`t_B` = 燃烧邻居 B 的点燃时刻；对角邻居 dist = √2 · cellSize，
 * 保证各向同性）——即按 `R · dt / dist` 的速率自 B 点燃起累积、多个邻居取最大值：火线
 * 到达时间由最快路径决定，速度恒为 R，不随燃烧邻居个数变化。`heat ≥ 阈值` 即点燃
 * （阈值缺省 1）；`jitter > 0` 时每格阈值在 `[1 − jitter, 1 + jitter]` 内由种子 LCG
 * （Numerical Recipes 常数）抽一次，让火缘参差而均值不变——同输入同输出，确定性。
 * 燃烧 `burnDurationMin × 燃料倍率` 后变为 burned；邻居靠本格累积加热才能点燃，所以
 * 燃烧时长须 ≥ `cellSize / R` 才能维持蔓延。时间步长须满足 `R_max · dt` 任意（进度按
 * 时间连续累积，不受步长限制）。
 *
 * ```ts
 * const ca = new FireSpreadCA({ nx: 64, ny: 64, cellSizeM: 30, fuel, dem, windDirDeg: 90, windSpeedMs: 4, moisture: 0.2 });
 * ca.ignite(32, 32);
 * ca.run(60, 1);            // 60 分钟
 * const mesh = createFireMesh(ca, bounds, (lon, lat) => terrain.sampleHeight(lon, lat));
 * ```
 */

/** 格状态：未燃。 */
export const FIRE_INTACT = 0;
/** 格状态：燃烧中。 */
export const FIRE_BURNING = 1;
/** 格状态：已过火。 */
export const FIRE_BURNED = 2;

/** 燃料等级 → 基础蔓延速率 R0（m/min）：0 不燃 / 1 草 3 / 2 灌木 6 / 3 林 9。 */
export const FUEL_BASE_SPREAD_RATE: readonly number[] = [0, 3, 6, 9];
/** 燃料等级 → 燃烧时长倍率（相对 `burnDurationMin`）。 */
export const FUEL_BURN_DURATION_FACTOR: readonly number[] = [0, 0.75, 1, 1.5];
/** 风因子参考风速（m/s）：该风速下顺风 φw = C。 */
export const WIND_REFERENCE_SPEED_MS = 8;
/** 缺省风因子系数 C。 */
export const DEFAULT_WIND_COEFFICIENT = 1.0;
/** 缺省坡因子系数 K（φs = K · tan(slope)）。 */
export const DEFAULT_SLOPE_COEFFICIENT = 0.075;
/**
 * 缺省基准燃烧时长（分钟）。要能维持蔓延须满足 `燃烧时长 ≥ cellSize / R`（邻居靠
 * 本格的加热累积才能点燃）：草 3 m/min 时 24 × 0.75 = 18 min 够跨过 50 m 格。
 */
export const DEFAULT_BURN_DURATION_MIN = 24;

const DEG = Math.PI / 180;
const SQRT2 = Math.SQRT2;

/**
 * 8 邻域表：对 intact 格 N，`[dx, dy]` = 燃烧邻居 B 相对 N 的偏移；`isDiag` = 对角；
 * `spreadDirDeg` = 火 **从 B 传向 N** 的罗盘方位角（0 = 北，90 = 东，顺时针）。
 */
const NEIGHBORS: ReadonlyArray<readonly [number, number, boolean, number]> = [
  [1, 0, false, 270],    // B 在 N 正东 → 火向西传
  [1, 1, true, 225],     // B 在 N 东北 → 火向西南传
  [0, 1, false, 180],    // B 在 N 正北 → 火向南传
  [-1, 1, true, 135],    // B 在 N 西北 → 火向东南传
  [-1, 0, false, 90],    // B 在 N 正西 → 火向东传
  [-1, -1, true, 45],    // B 在 N 西南 → 火向东北传
  [0, -1, false, 0],     // B 在 N 正南 → 火向北传
  [1, -1, true, 315],    // B 在 N 东南 → 火向西北传
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** {@link rothermelSpreadRate} 的输入。角度均为罗盘方位角（度，0 = 北，90 = 东，顺时针）。 */
export interface RothermelRateInput {
  /** 接收格燃料等级 0–3（决定 R0）。 */
  fuel: number;
  /** 风速（m/s，≥ 0）。 */
  windSpeedMs: number;
  /** 风吹向（度）：0 = 北风往南吹…按「吹向」计，即 90 = 风往东吹。 */
  windToDirDeg: number;
  /** 传播方向（度）。 */
  spreadDirDeg: number;
  /** 沿传播方向的坡度 tan = 高差 / 水平距离（上坡正、下坡负）。 */
  slopeTan: number;
  /** 湿度 0–1。 */
  moisture: number;
  /** 风因子系数 C（缺省 1）。 */
  windCoefficient?: number;
  /** 坡因子系数 K（缺省 0.075）。 */
  slopeCoefficient?: number;
}

/**
 * Rothermel 简化蔓延速率（m/min）：
 * `R = R0 · (1 + φw) · (1 + φs) · (1 − moisture)`，下限 0。非有限数抛错。
 */
export function rothermelSpreadRate(inp: RothermelRateInput): number {
  const nums = [inp.windSpeedMs, inp.windToDirDeg, inp.spreadDirDeg, inp.slopeTan, inp.moisture];
  if (!nums.every(Number.isFinite)) {
    throw new RangeError(`rothermelSpreadRate: 入参须为有限数，收到 ${JSON.stringify(nums)}`);
  }
  const C = inp.windCoefficient ?? DEFAULT_WIND_COEFFICIENT;
  const K = inp.slopeCoefficient ?? DEFAULT_SLOPE_COEFFICIENT;
  if (!Number.isFinite(C) || !Number.isFinite(K)) {
    throw new RangeError(`rothermelSpreadRate: 系数须为有限数，收到 C=${C}, K=${K}`);
  }
  const R0 = FUEL_BASE_SPREAD_RATE[clamp(Math.floor(inp.fuel), 0, 3)];
  if (R0 === undefined || !Number.isFinite(inp.fuel)) {
    throw new RangeError(`rothermelSpreadRate: fuel 须为 0–3 的数，收到 ${inp.fuel}`);
  }
  const dTheta = (inp.spreadDirDeg - inp.windToDirDeg) * DEG;
  const phiW = C * (Math.max(0, inp.windSpeedMs) / WIND_REFERENCE_SPEED_MS) * Math.cos(dTheta);
  const phiS = K * inp.slopeTan;
  const R = R0 * (1 + phiW) * (1 + phiS) * (1 - clamp(inp.moisture, 0, 1));
  return Math.max(0, R);
}

/** 种子 LCG（Numerical Recipes 常数）：返回 [0, 1)。 */
function lcgNext(state: { s: number }): number {
  state.s = (Math.imul(state.s, 1664525) + 1013904223) >>> 0;
  return (state.s >>> 8) / 16777216;
}

/** {@link FireSpreadCA} 构造选项。 */
export interface FireSpreadCAOptions {
  /** 列数（ix 向东），整数 ≥ 2。 */
  nx: number;
  /** 行数（iy 向北，第 0 行 = 南边），整数 ≥ 2。 */
  ny: number;
  /** 格距（米，> 0）。 */
  cellSizeM: number;
  /** 燃料等级（nx·ny，0–3）。 */
  fuel: Uint8Array;
  /** 高程（米，nx·ny）；缺省平地。 */
  dem?: Float32Array;
  /** 风吹向（罗盘度，0 = 北，90 = 东）。缺省 0。 */
  windDirDeg?: number;
  /** 风速（m/s，≥ 0）。缺省 0。 */
  windSpeedMs?: number;
  /** 湿度 0–1。缺省 0。 */
  moisture?: number;
  /** 基准燃烧时长（分钟，> 0），按燃料倍率缩放。缺省 8。 */
  burnDurationMin?: number;
  /** LCG 种子（u32）。缺省 1。 */
  seed?: number;
  /** 点燃阈值扰动幅度 0–1（每格阈值 ∈ [1 − jitter, 1 + jitter]；0 = 阈值恒 1）。缺省 0。 */
  jitter?: number;
  /** 风因子系数 C。缺省 1。 */
  windCoefficient?: number;
  /** 坡因子系数 K。缺省 0.075。 */
  slopeCoefficient?: number;
}

/** `getState()`：三类格的二值掩膜（1 / 0），长度 nx·ny。 */
export interface FireCellState {
  burning: Uint8Array<ArrayBuffer>;
  burned: Uint8Array<ArrayBuffer>;
  intact: Uint8Array<ArrayBuffer>;
}

/** `getStats()`：格数 / 面积 / 蔓延速度。 */
export interface FireStats {
  /** 已推进的步数。 */
  stepCount: number;
  /** 已推进的模拟时长（分钟）。 */
  elapsedMin: number;
  burningCells: number;
  burnedCells: number;
  intactCells: number;
  /** 燃烧中面积（m²）。 */
  burningAreaM2: number;
  /** 过火面积（m²）= 燃烧中 + 已过火。 */
  burnedAreaM2: number;
  /** 平均蔓延速度（m/min）：过火面积的等效圆半径 ÷ 已推进时长。 */
  averageSpreadRateMPerMin: number;
  /** 过火格离最近初始着火点的最远距离（米）。 */
  maxSpreadDistanceM: number;
}

export class FireSpreadCA {
  readonly nx: number;
  readonly ny: number;
  readonly cellSizeM: number;
  /** 燃料等级（只读视图）。 */
  readonly fuel: Uint8Array;
  /** 高程（米；未给 dem 时为全 0）。 */
  readonly dem: Float32Array<ArrayBuffer>;
  /** 格状态（`FIRE_INTACT / FIRE_BURNING / FIRE_BURNED`，只读视图，每步就地更新）。 */
  readonly state: Uint8Array<ArrayBuffer>;
  /** 每格累积热量（≥ 1 即点燃；只读视图）。 */
  readonly heat: Float32Array<ArrayBuffer>;

  /** 风吹向（罗盘度）。 */
  windDirDeg: number;
  /** 风速（m/s）。 */
  windSpeedMs: number;
  /** 湿度 0–1。 */
  moisture: number;
  /** 基准燃烧时长（分钟）。 */
  burnDurationMin: number;
  /** 点燃阈值扰动幅度 0–1。 */
  jitter: number;
  /** LCG 种子。 */
  seed: number;
  windCoefficient: number;
  slopeCoefficient: number;

  private _remainingBurn: Float32Array<ArrayBuffer>;
  private _ignitionTime: Float32Array<ArrayBuffer>;
  /** 每格点燃阈值（1 ± jitter，reset 时按格序由 LCG 抽取）。 */
  private _threshold: Float32Array<ArrayBuffer>;
  /** 是否给了 dem（没给 = 平地，跳过坡度计算）。 */
  private _hasDem = false;
  private _seeds: number[] = [];
  private _rng = { s: 1 };
  private _stepCount = 0;
  private _elapsedMin = 0;

  constructor(options: FireSpreadCAOptions) {
    if (!options || typeof options !== 'object') throw new TypeError('FireSpreadCA: options 必须是对象');
    // Validate before mutate：全部入参先过一遍，再动任何状态
    const { nx, ny } = options;
    if (!Number.isInteger(nx) || nx < 2 || !Number.isInteger(ny) || ny < 2) {
      throw new RangeError(`FireSpreadCA: nx / ny 须为 ≥ 2 的整数，收到 ${nx} × ${ny}`);
    }
    if (!Number.isFinite(options.cellSizeM) || options.cellSizeM <= 0) {
      throw new RangeError(`FireSpreadCA: cellSizeM 须为正有限数，收到 ${options.cellSizeM}`);
    }
    const n = nx * ny;
    const fuel = options.fuel;
    if (!(fuel instanceof Uint8Array) || fuel.length !== n) {
      throw new RangeError(`FireSpreadCA: fuel 须为长度 ${n} 的 Uint8Array，收到 ${fuel?.length}`);
    }
    for (let i = 0; i < n; i++) {
      if (fuel[i] > 3) throw new RangeError(`FireSpreadCA: fuel[${i}] = ${fuel[i]} 超出 0–3`);
    }
    const dem = options.dem;
    if (dem !== undefined && (!(dem instanceof Float32Array) || dem.length !== n)) {
      throw new RangeError(`FireSpreadCA: dem 须为长度 ${n} 的 Float32Array，收到 ${dem?.length}`);
    }
    if (dem) {
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(dem[i])) throw new RangeError(`FireSpreadCA: dem[${i}] 不是有限数`);
      }
    }
    const burnDurationMin = options.burnDurationMin ?? DEFAULT_BURN_DURATION_MIN;
    if (!Number.isFinite(burnDurationMin) || burnDurationMin <= 0) {
      throw new RangeError(`FireSpreadCA: burnDurationMin 须为正有限数，收到 ${burnDurationMin}`);
    }
    const jitter = options.jitter ?? 0;
    if (!Number.isFinite(jitter) || jitter < 0 || jitter > 1) {
      throw new RangeError(`FireSpreadCA: jitter 须在 [0, 1]，收到 ${jitter}`);
    }
    const seed = options.seed ?? 1;
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
      throw new RangeError(`FireSpreadCA: seed 须为 u32 整数，收到 ${seed}`);
    }
    const windCoefficient = options.windCoefficient ?? DEFAULT_WIND_COEFFICIENT;
    const slopeCoefficient = options.slopeCoefficient ?? DEFAULT_SLOPE_COEFFICIENT;
    if (!Number.isFinite(windCoefficient) || !Number.isFinite(slopeCoefficient)) {
      throw new RangeError(`FireSpreadCA: 系数须为有限数，收到 C=${windCoefficient}, K=${slopeCoefficient}`);
    }
    const dir = options.windDirDeg ?? 0;
    const speed = options.windSpeedMs ?? 0;
    const moist = options.moisture ?? 0;
    if (!Number.isFinite(dir) || !Number.isFinite(speed) || !Number.isFinite(moist)) {
      throw new RangeError(`FireSpreadCA: 风向 / 风速 / 湿度须为有限数，收到 ${dir}, ${speed}, ${moist}`);
    }

    this.nx = nx;
    this.ny = ny;
    this.cellSizeM = options.cellSizeM;
    this.fuel = new Uint8Array(fuel);   // 拷贝：之后调用方改原数组不影响本 CA
    this.dem = dem ? new Float32Array(dem) : new Float32Array(new ArrayBuffer(n * 4));
    this._hasDem = dem !== undefined;
    this.state = new Uint8Array(new ArrayBuffer(n));
    this.heat = new Float32Array(new ArrayBuffer(n * 4));
    this._remainingBurn = new Float32Array(new ArrayBuffer(n * 4));
    this._ignitionTime = new Float32Array(new ArrayBuffer(n * 4));
    this._threshold = new Float32Array(new ArrayBuffer(n * 4));
    this.burnDurationMin = burnDurationMin;
    this.jitter = jitter;
    this.seed = seed;
    this.windCoefficient = windCoefficient;
    this.slopeCoefficient = slopeCoefficient;
    this.windDirDeg = 0;
    this.windSpeedMs = 0;
    this.moisture = 0;
    this.setWeather({ windDirDeg: dir, windSpeedMs: speed, moisture: moist });
    this.reset();
  }

  /** 格总数。 */
  get cellCount(): number {
    return this.nx * this.ny;
  }

  get stepCount(): number {
    return this._stepCount;
  }

  get elapsedMin(): number {
    return this._elapsedMin;
  }

  /** 初始着火格索引（`ignite` 直接点着的格，不含蔓延点燃的）。 */
  get seeds(): readonly number[] {
    return this._seeds;
  }

  /** 每格点燃时刻（分钟；−1 = 未点燃）。 */
  get ignitionTime(): Readonly<Float32Array<ArrayBuffer>> {
    return this._ignitionTime;
  }

  /**
   * 设置风 / 湿度（非法值抛错、不改状态）。风吹向为罗盘度（0 = 北，90 = 东），
   * 任意有限数归一到 [0, 360)；风速钳到 [0, 100]；湿度钳到 [0, 1]。
   */
  setWeather(weather: { windDirDeg?: number; windSpeedMs?: number; moisture?: number }): void {
    const dir = weather.windDirDeg ?? this.windDirDeg;
    const speed = weather.windSpeedMs ?? this.windSpeedMs;
    const moist = weather.moisture ?? this.moisture;
    if (!Number.isFinite(dir) || !Number.isFinite(speed) || !Number.isFinite(moist)) {
      throw new RangeError(`FireSpreadCA.setWeather: 须为有限数，收到 ${JSON.stringify(weather)}`);
    }
    this.windDirDeg = ((dir % 360) + 360) % 360;
    this.windSpeedMs = clamp(speed, 0, 100);
    this.moisture = clamp(moist, 0, 1);
  }

  /** 清空状态（全部 intact、热量 0、计时 0、随机数回到种子并重抽每格阈值）。 */
  reset(): void {
    this.state.fill(FIRE_INTACT);
    this.heat.fill(0);
    this._remainingBurn.fill(0);
    this._ignitionTime.fill(-1);
    this._seeds = [];
    this._rng.s = this.seed;
    this._stepCount = 0;
    this._elapsedMin = 0;
    const jitter = this.jitter;
    const threshold = this._threshold;
    for (let i = 0; i < threshold.length; i++) {
      threshold[i] = jitter > 0 ? 1 - jitter + 2 * jitter * lcgNext(this._rng) : 1;
    }
  }

  /** 直接着火格 (ix, iy)：可燃且 intact 才成功。 */
  ignite(ix: number, iy: number): boolean {
    if (!Number.isInteger(ix) || !Number.isInteger(iy) || ix < 0 || iy < 0 || ix >= this.nx || iy >= this.ny) {
      throw new RangeError(`FireSpreadCA.ignite: 格坐标越界，收到 (${ix}, ${iy})，网格 ${this.nx} × ${this.ny}`);
    }
    const idx = iy * this.nx + ix;
    return this._igniteIndex(idx, true);
  }

  /** 推进一步：热量累积 → 燃尽 → 点燃。返回推进后的统计。 */
  step(dtMin = 1): FireStats {
    if (!Number.isFinite(dtMin) || dtMin <= 0) {
      throw new RangeError(`FireSpreadCA.step: dtMin 须为正有限数，收到 ${dtMin}`);
    }
    const { nx, ny, state, heat, fuel, dem } = this;
    const cell = this.cellSizeM;
    const diag = cell * SQRT2;
    const hasDem = this._hasDem;
    const toIgnite: number[] = [];

    // 1) 加热进度：取燃烧邻居给出的最大值 heat = (t − t_B) · R / dist
    const now = this._elapsedMin;
    const igniteTime = this._ignitionTime;
    const threshold = this._threshold;
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const idx = iy * nx + ix;
        if (state[idx] !== FIRE_INTACT || fuel[idx] === 0) continue;
        let best = 0;
        for (let k = 0; k < 8; k++) {
          const [dx, dy, isDiag, spreadDir] = NEIGHBORS[k];
          const jx = ix + dx;
          const jy = iy + dy;
          if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
          const b = jy * nx + jx;
          if (state[b] !== FIRE_BURNING) continue;
          const distM = isDiag ? diag : cell;
          const slopeTan = hasDem ? (dem[idx] - dem[b]) / distM : 0;
          const rate = rothermelSpreadRate({
            fuel: fuel[idx], windSpeedMs: this.windSpeedMs, windToDirDeg: this.windDirDeg,
            spreadDirDeg: spreadDir, slopeTan, moisture: this.moisture,
            windCoefficient: this.windCoefficient, slopeCoefficient: this.slopeCoefficient,
          });
          const progress = (now - igniteTime[b]) * rate / distM;
          if (progress > best) best = progress;
        }
        if (best <= 0) continue;
        if (best > heat[idx]) heat[idx] = best;
        if (heat[idx] >= threshold[idx]) toIgnite.push(idx);
      }
    }

    // 2) 燃尽：本步燃烧中的格扣减剩余时长
    for (let i = 0; i < state.length; i++) {
      if (state[i] !== FIRE_BURNING) continue;
      this._remainingBurn[i] -= dtMin;
      if (this._remainingBurn[i] <= 0) state[i] = FIRE_BURNED;
    }

    // 3) 点燃
    for (const idx of toIgnite) this._igniteIndex(idx, false);

    this._stepCount += 1;
    this._elapsedMin += dtMin;
    return this.getStats();
  }

  /** 推进 n 步；火已熄灭（无燃烧格）时提前停止。返回最后一步的统计。 */
  run(nSteps: number, dtMin = 1): FireStats {
    if (!Number.isInteger(nSteps) || nSteps < 0) {
      throw new RangeError(`FireSpreadCA.run: nSteps 须为 ≥ 0 的整数，收到 ${nSteps}`);
    }
    let stats = this.getStats();
    for (let i = 0; i < nSteps; i++) {
      if (stats.burningCells === 0) break;
      stats = this.step(dtMin);
    }
    return stats;
  }

  /** 三类格的二值掩膜（新数组）。 */
  getState(): FireCellState {
    const n = this.cellCount;
    const burning = new Uint8Array(new ArrayBuffer(n));
    const burned = new Uint8Array(new ArrayBuffer(n));
    const intact = new Uint8Array(new ArrayBuffer(n));
    for (let i = 0; i < n; i++) {
      const s = this.state[i];
      if (s === FIRE_BURNING) burning[i] = 1;
      else if (s === FIRE_BURNED) burned[i] = 1;
      else intact[i] = 1;
    }
    return { burning, burned, intact };
  }

  /** 当前统计（格数守恒：burning + burned + intact = nx·ny）。 */
  getStats(): FireStats {
    let burning = 0;
    let burned = 0;
    const state = this.state;
    for (let i = 0; i < state.length; i++) {
      if (state[i] === FIRE_BURNING) burning++;
      else if (state[i] === FIRE_BURNED) burned++;
    }
    const cellArea = this.cellSizeM * this.cellSizeM;
    const burnedArea = (burning + burned) * cellArea;
    let maxDistCells = 0;
    const seeds = this._seeds;
    for (let i = 0; i < state.length && seeds.length > 0; i++) {
      if (state[i] === FIRE_INTACT) continue;
      const ix = i % this.nx;
      const iy = (i - ix) / this.nx;
      let nearest = Infinity;
      for (const s of seeds) {
        const sx = s % this.nx;
        const sy = (s - sx) / this.nx;
        const d = Math.hypot(ix - sx, iy - sy);
        if (d < nearest) nearest = d;
      }
      if (nearest > maxDistCells) maxDistCells = nearest;
    }
    return {
      stepCount: this._stepCount,
      elapsedMin: this._elapsedMin,
      burningCells: burning,
      burnedCells: burned,
      intactCells: this.cellCount - burning - burned,
      burningAreaM2: burning * cellArea,
      burnedAreaM2: burnedArea,
      averageSpreadRateMPerMin: this._elapsedMin > 0 && burnedArea > 0
        ? Math.sqrt(burnedArea / Math.PI) / this._elapsedMin
        : 0,
      maxSpreadDistanceM: maxDistCells * this.cellSizeM,
    };
  }

  /** 点燃格 idx（记入种子的只有直接 `ignite` 的）。 */
  private _igniteIndex(idx: number, isSeed: boolean): boolean {
    if (this.state[idx] !== FIRE_INTACT || this.fuel[idx] === 0) return false;
    this.state[idx] = FIRE_BURNING;
    this._remainingBurn[idx] = this.burnDurationMin * (FUEL_BURN_DURATION_FACTOR[this.fuel[idx]] ?? 1);
    this._ignitionTime[idx] = this._elapsedMin;
    if (isSeed) this._seeds.push(idx);
    return true;
  }
}

// ── 贴地面网格 ───────────────────────────────────────────────────────────────

/** 经纬度矩形（度），须 west < east、south < north。 */
export interface FireMeshBounds {
  west: number;
  south: number;
  east: number;
  north: number;
}

/** 网格来源：`FireSpreadCA` 实例或任意带 `nx / ny / state / fuel` 的对象。 */
export interface FireGridSource {
  readonly nx: number;
  readonly ny: number;
  readonly state: ArrayLike<number>;
  readonly fuel: ArrayLike<number>;
}

export interface FireMeshOptions {
  /** 网格抬离地表的高度（米），防与地形面共面闪烁。缺省 2。 */
  liftM?: number;
}

/** 贴地面四边形网格：交错顶点 [pos3(相对 origin), nrm3, uv2] 可直接喂 `Primitive`。 */
export interface FireMesh {
  /** RTC 中心（范围中心、高程 0 的归一化 ECEF），配合 `Primitive.origin`。 */
  origin: [number, number, number];
  /** 交错顶点（8 float / 顶点），uv.x = 调色板槽中心。 */
  vertices: Float32Array<ArrayBuffer>;
  /** 绝对位置（归一化 ECEF，已含抬升），3 / 顶点。 */
  positions: Float32Array<ArrayBuffer>;
  /** 法线（径向朝上），3 / 顶点。 */
  normals: Float32Array<ArrayBuffer>;
  /** 每顶点 rgba（线性 0–1），4 / 顶点。 */
  colors: Float32Array<ArrayBuffer>;
  indices: Uint32Array<ArrayBuffer>;
  /** 调色板（rgba8，`paletteSize` 槽）；用最近邻采样器绑定到 `Primitive.setTexture`。 */
  palette: Uint8Array<ArrayBuffer>;
  paletteSize: number;
  cellCount: number;
  vertexCount: number;
  triangleCount: number;
}

/** 调色板槽：0 不燃 / 1 草 / 2 灌木 / 3 林（intact）/ 4 燃烧 / 5 过火（线性 RGBA）。 */
export const FIRE_PALETTE: ReadonlyArray<readonly [number, number, number, number]> = [
  [0.78, 0.72, 0.58, 1.0],   // 不燃：土黄
  [0.58, 0.82, 0.36, 1.0],   // 草：浅绿
  [0.30, 0.62, 0.25, 1.0],   // 灌木：中绿
  [0.14, 0.45, 0.18, 1.0],   // 林：深绿
  [1.00, 0.42, 0.08, 1.0],   // 燃烧：红橙
  [0.22, 0.20, 0.19, 1.0],   // 过火：深灰
];
export const FIRE_PALETTE_SIZE = FIRE_PALETTE.length;

/** 调色板 → rgba8 字节（`paletteSize × 4`），供 `queue.writeTexture` 上传 6×1 调色板纹理。 */
export function firePaletteRgba8(): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(FIRE_PALETTE_SIZE * 4));
  FIRE_PALETTE.forEach((rgba, i) => {
    bytes[i * 4] = Math.round(rgba[0] * 255);
    bytes[i * 4 + 1] = Math.round(rgba[1] * 255);
    bytes[i * 4 + 2] = Math.round(rgba[2] * 255);
    bytes[i * 4 + 3] = Math.round(rgba[3] * 255);
  });
  return bytes;
}

/** 格状态 + 燃料 → 调色板槽（0–5）。 */
export function firePaletteSlot(state: number, fuel: number): number {
  if (state === FIRE_BURNING) return 4;
  if (state === FIRE_BURNED) return 5;
  return clamp(Math.floor(fuel), 0, 3);
}

/**
 * 生成贴地面四边形网格：每格 4 顶点（西南、东南、东北、西北）+ 2 三角，顶点位置 =
 * `ecefFromLonLatHeight(lon, lat, heightAt(lon, lat) + liftM)` 相对 RTC 中心的偏移，
 * 法线取径向朝上，绕序朝上（与 `ExtrudedGeometry` 顶面同约定）。着色走调色板纹理
 * （uv.x = 槽中心），调用方用 `unlit: true` 图元 + 最近邻采样器原色输出。
 */
export function createFireMesh(
  source: FireGridSource,
  bounds: FireMeshBounds,
  heightAt: (lon: number, lat: number) => number,
  options?: FireMeshOptions,
): FireMesh {
  const { nx, ny, state, fuel } = source;
  if (!Number.isInteger(nx) || nx < 1 || !Number.isInteger(ny) || ny < 1) {
    throw new RangeError(`createFireMesh: nx / ny 须为 ≥ 1 的整数，收到 ${nx} × ${ny}`);
  }
  const n = nx * ny;
  if (state.length < n || fuel.length < n) {
    throw new RangeError(`createFireMesh: state / fuel 至少 ${n} 个，收到 ${state.length} / ${fuel.length}`);
  }
  if (typeof heightAt !== 'function') throw new TypeError('createFireMesh: heightAt 必须是函数');
  const { west, south, east, north } = bounds;
  if (![west, south, east, north].every(Number.isFinite)) {
    throw new RangeError(`createFireMesh: bounds 须为有限数，收到 ${JSON.stringify(bounds)}`);
  }
  if (west >= east || south >= north) {
    throw new RangeError(`createFireMesh: bounds 须 west < east 且 south < north，收到 ${JSON.stringify(bounds)}`);
  }
  if (west < -180 || east > 180 || south < -90 || north > 90) {
    throw new RangeError(`createFireMesh: bounds 超出经纬度范围，收到 ${JSON.stringify(bounds)}`);
  }
  const liftM = options?.liftM ?? 2;
  if (!Number.isFinite(liftM)) throw new RangeError(`createFireMesh: liftM 须为有限数，收到 ${liftM}`);

  const dLon = (east - west) / nx;
  const dLat = (north - south) / ny;
  const origin: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight((west + east) / 2, (south + north) / 2, 0, origin);

  const vertexCount = n * 4;
  const vertices = new Float32Array(new ArrayBuffer(vertexCount * 8 * 4));
  const positions = new Float32Array(new ArrayBuffer(vertexCount * 3 * 4));
  const normals = new Float32Array(new ArrayBuffer(vertexCount * 3 * 4));
  const colors = new Float32Array(new ArrayBuffer(vertexCount * 4 * 4));
  const indices = new Uint32Array(new ArrayBuffer(n * 6 * 4));
  const p: [number, number, number] = [0, 0, 0];
  const invPalette = 1 / FIRE_PALETTE_SIZE;

  for (let iy = 0; iy < ny; iy++) {
    const lat0 = south + iy * dLat;
    const lat1 = lat0 + dLat;
    for (let ix = 0; ix < nx; ix++) {
      const cell = iy * nx + ix;
      const lon0 = west + ix * dLon;
      const lon1 = lon0 + dLon;
      const slot = firePaletteSlot(state[cell], fuel[cell]);
      const rgba = FIRE_PALETTE[slot];
      const base = cell * 4;
      // 顶点顺序：西南、东南、东北、西北（ENU 下逆时针 → 法向朝上）
      const corners: Array<[number, number]> = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1]];
      for (let v = 0; v < 4; v++) {
        const [lon, lat] = corners[v];
        const h = heightAt(lon, lat);
        if (!Number.isFinite(h)) {
          throw new RangeError(`createFireMesh: heightAt(${lon}, ${lat}) 返回非有限数 ${h}`);
        }
        ecefFromLonLatHeight(lon, lat, h + liftM, p);
        const vi = (base + v);
        const i3 = vi * 3;
        const i8 = vi * 8;
        positions[i3] = p[0];
        positions[i3 + 1] = p[1];
        positions[i3 + 2] = p[2];
        const len = Math.hypot(p[0], p[1], p[2]) || 1;
        normals[i3] = p[0] / len;
        normals[i3 + 1] = p[1] / len;
        normals[i3 + 2] = p[2] / len;
        vertices[i8] = p[0] - origin[0];
        vertices[i8 + 1] = p[1] - origin[1];
        vertices[i8 + 2] = p[2] - origin[2];
        vertices[i8 + 3] = normals[i3];
        vertices[i8 + 4] = normals[i3 + 1];
        vertices[i8 + 5] = normals[i3 + 2];
        vertices[i8 + 6] = (slot + 0.5) * invPalette;
        vertices[i8 + 7] = 0.5;
        const i4 = vi * 4;
        colors[i4] = rgba[0];
        colors[i4 + 1] = rgba[1];
        colors[i4 + 2] = rgba[2];
        colors[i4 + 3] = rgba[3];
      }
      const ii = cell * 6;
      indices[ii] = base;
      indices[ii + 1] = base + 1;
      indices[ii + 2] = base + 2;
      indices[ii + 3] = base;
      indices[ii + 4] = base + 2;
      indices[ii + 5] = base + 3;
    }
  }

  const palette = firePaletteRgba8();

  return {
    origin,
    vertices,
    positions,
    normals,
    colors,
    indices,
    palette,
    paletteSize: FIRE_PALETTE_SIZE,
    cellCount: n,
    vertexCount,
    triangleCount: n * 2,
  };
}

export default FireSpreadCA;
