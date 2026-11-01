import type { Context } from '../renderer/Context';
import { Primitive } from '../scene/Primitive';
import { Color } from '../math/Color';
import { GeometryPipeline } from './GeometryPipeline';
import { WindFieldBuilder, windEnuToLonLatAlt, windPlaceLonLatAlt } from './WindFieldBuilder';
import type { WindFieldData, WindFieldArrow } from './WindFieldBuilder';

/**
 * WindParticles - 风场动态粒子流 v1（wind-field/v1，CPU 平流 + 合批渲染）。
 *
 * ## 分工（调研少年啦1997 B2 二期残留）
 *
 * - **纯函数层**（无 GPU，全部可单测）：`mulberry32` 确定性随机流、
 *   `createWindSampler` 最近格点采样器、`spawnEnu`/`initParticles`
 *   种子与重生、`advectParticle` 欧拉一步平流、`stepParticles` 群体步进。
 * - **渲染薄壳**（`WindParticles` 类）：吃 `WindFieldBuilder`（同一
 *   wind-field/v1 数据入口 + 同一坐标变换/速度范围/色表）——平流在
 *   ENU 米制格点空间进行，每帧经 `windEnuToLonLatAlt` + `windPlaceLonLatAlt`
 *   （WindFieldBuilder 同款导出，单一事实源）映射回引擎世界系。
 *
 * ## 渲染载体（引擎无 GPU instanced draw，对齐既有约定）
 *
 * 每粒子 = 一条**水平丝带 quad**（头尾连线显形风向，4 顶点 6 索引，
 * `unlit` 基色管线上色）。按当前速度分桶进 8 档色（`WindFieldBuilder.
 * speedToBucket`/`bucketColor` 同源，视觉语言与静态箭头统一），每档一个
 * Primitive 合批单 draw。VBO **固定容量**（= particleCount quads/档），
 * 未用槽写退化 quad（四顶点重合，零片元）——indexCount 恒定，每帧仅
 * `Primitive.updateVertices`（queue.writeBuffer 原位）刷新，buffer/bind
 * group 不重建。空间预算：8 档 × 2000 quads × 128 B ≈ 2 MB 顶点 + 384 KB
 * 索引；每帧 CPU 侧 2000 次采样 + 烘焙，预算 60fps@中端 GPU。
 *
 * ## 生命周期（确定性可测）
 *
 * 随机种子（mulberry32，`seed` 参数）于场域内 spawn → 按局部风速欧拉
 * 平流 → 出域或 `maxAgeS` 超龄即原位重生（同一 rng 流按粒子序消费，
 * 同 seed 同轨迹）。初始群体年龄错峰（避免同步重生闪烁）。
 *
 * 注意：返回的 Primitive 必须经 `scene.addPrimitive(p)` 入场（同
 * `WindFieldBuilder` 约定，直接 `scene.primitives.add` 会缺 bind group
 * 被静默跳过）。
 */

// ── 纯函数层：确定性随机 ─────────────────────────────────────────────────

/**
 * mulberry32 确定性 PRNG：32 位种子 → [0,1) 均匀流。同 seed 同序列，
 * 供种子/重生确定性测试与复现。
 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ── 纯函数层：场域与采样 ─────────────────────────────────────────────────

/** 场域包络（ENU 米制，取 arrows 的 enu 极值）。 */
export interface WindBounds {
  minE: number; maxE: number;
  minN: number; maxN: number;
  minU: number; maxU: number;
}

/** 单点采样结果：ENU 风矢量 [u,v,w] + 速率（m/s）。 */
export interface WindSample {
  u: number; v: number; w: number; speed: number;
}

/** 最近格点采样器（纯数据，无 GPU）。越界查询 clamp 到场域边缘。 */
export interface WindSampler {
  bounds: WindBounds;
  /** 最近格点的风矢量（空场恒返回零矢量）。 */
  sampleAt(e: number, n: number, u: number): WindSample;
}

/** 单轴格距：唯一坐标排序后最小正差；退化回 range/N 或 1 m。 */
function minPositiveSpacing(values: number[], range: number): number {
  const uniq = Array.from(new Set(values.filter(Number.isFinite))).sort((a, b) => a - b);
  let m = Infinity;
  for (let i = 1; i < uniq.length; i++) {
    const d = uniq[i]! - uniq[i - 1]!;
    if (d > 1e-9 && d < m) m = d;
  }
  if (Number.isFinite(m)) return m;
  return range > 1e-9 ? range / 16 : 1;
}

/**
 * 由 wind-field/v1 JSON 构建最近格点采样器：enu 极值定场域，格距优先取
 * `grid.dx_m/dy_m`（u 轴由唯一高度差现算），否则全由数据推导；arrows 按
 * 格距装箱，查询探 3×3×3 邻域取最近（空则全表兜底，保证有返回）。
 */
export function createWindSampler(field: WindFieldData): WindSampler {
  const arrows: WindFieldArrow[] = Array.isArray(field.arrows) ? field.arrows : [];
  const es: number[] = [], ns: number[] = [], us: number[] = [];
  for (const a of arrows) {
    const enu = a.enu;
    if (!enu || enu.length < 3 || !enu.every(Number.isFinite)) continue;
    es.push(enu[0]!); ns.push(enu[1]!); us.push(enu[2]!);
  }
  const empty = es.length === 0;
  const bounds: WindBounds = empty
    ? { minE: 0, maxE: 0, minN: 0, maxN: 0, minU: 0, maxU: 0 }
    : {
      minE: Math.min(...es), maxE: Math.max(...es),
      minN: Math.min(...ns), maxN: Math.max(...ns),
      minU: Math.min(...us), maxU: Math.max(...us),
    };
  if (empty) return { bounds, sampleAt: () => ({ u: 0, v: 0, w: 0, speed: 0 }) };

  const dx = (field.grid?.dx_m !== undefined && Number.isFinite(field.grid.dx_m) && field.grid.dx_m! > 0)
    ? field.grid.dx_m! : minPositiveSpacing(es, bounds.maxE - bounds.minE);
  const dy = (field.grid?.dy_m !== undefined && Number.isFinite(field.grid.dy_m) && field.grid.dy_m! > 0)
    ? field.grid.dy_m! : minPositiveSpacing(ns, bounds.maxN - bounds.minN);
  const du = minPositiveSpacing(us, bounds.maxU - bounds.minU);

  // 装箱：格序号 = round((x - min) / h)。
  const nx = Math.floor((bounds.maxE - bounds.minE) / dx) + 1;
  const ny = Math.floor((bounds.maxN - bounds.minN) / dy) + 1;
  const nu = Math.floor((bounds.maxU - bounds.minU) / du) + 1;
  const cells = new Map<number, WindFieldArrow[]>();
  for (const a of arrows) {
    const enu = a.enu;
    if (!enu || enu.length < 3 || !enu.every(Number.isFinite)) continue;
    const ix = Math.max(0, Math.min(nx - 1, Math.round((enu[0]! - bounds.minE) / dx)));
    const iy = Math.max(0, Math.min(ny - 1, Math.round((enu[1]! - bounds.minN) / dy)));
    const iz = Math.max(0, Math.min(nu - 1, Math.round((enu[2]! - bounds.minU) / du)));
    const key = ix + nx * (iy + ny * iz);
    const cell = cells.get(key);
    if (cell) cell.push(a); else cells.set(key, [a]);
  }

  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

  const sampleAt = (e: number, n: number, u: number): WindSample => {
    const cx = clamp(Math.round((clamp(e, bounds.minE, bounds.maxE) - bounds.minE) / dx), 0, nx - 1);
    const cy = clamp(Math.round((clamp(n, bounds.minN, bounds.maxN) - bounds.minN) / dy), 0, ny - 1);
    const cz = clamp(Math.round((clamp(u, bounds.minU, bounds.maxU) - bounds.minU) / du), 0, nu - 1);
    let best: WindFieldArrow | undefined;
    let bestD2 = Infinity;
    for (let dz = -1; dz <= 1; dz++) {
      for (let dyy = -1; dyy <= 1; dyy++) {
        for (let dxx = -1; dxx <= 1; dxx++) {
          const x = cx + dxx, y = cy + dyy, z = cz + dz;
          if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nu) continue;
          const cell = cells.get(x + nx * (y + ny * z));
          if (!cell) continue;
          for (const a of cell) {
            const enu = a.enu!;
            const de = enu[0]! - e, dn = enu[1]! - n, duu = enu[2]! - u;
            const d2 = de * de + dn * dn + duu * duu;
            if (d2 < bestD2) { bestD2 = d2; best = a; }
          }
        }
      }
    }
    if (!best) {   // 稀疏场兜底：全表最近（保证有返回）
      for (const a of arrows) {
        const enu = a.enu;
        if (!enu || enu.length < 3) continue;
        const de = enu[0]! - e, dn = enu[1]! - n, duu = enu[2]! - u;
        const d2 = de * de + dn * dn + duu * duu;
        if (d2 < bestD2) { bestD2 = d2; best = a; }
      }
    }
    if (!best) return { u: 0, v: 0, w: 0, speed: 0 };
    const vec = best.vec;
    const u1 = vec?.[0] ?? 0, v1 = vec?.[1] ?? 0, w1 = vec?.[2] ?? 0;
    const speed = Number.isFinite(best.speed) ? best.speed : Math.hypot(u1, v1, w1);
    return { u: u1, v: v1, w: w1, speed };
  };

  return { bounds, sampleAt };
}

// ── 纯函数层：粒子生命周期 ───────────────────────────────────────────────

/** 单粒子状态（ENU 米制位置相对 origin + 年龄秒）。 */
export interface WindParticleState {
  e: number; n: number; u: number;
  ageS: number;
}

/** 场域内随机 spawn（消费 rng 恰 3 次：e、n、u）。 */
export function spawnEnu(rng: () => number, bounds: WindBounds): [number, number, number] {
  return [
    bounds.minE + (bounds.maxE - bounds.minE) * rng(),
    bounds.minN + (bounds.maxN - bounds.minN) * rng(),
    bounds.minU + (bounds.maxU - bounds.minU) * rng(),
  ];
}

/**
 * 初始群体：位置场域内均布，年龄错峰（age = rng × maxAge，避免同步重生
 * 闪烁）。每粒消费 rng 恰 4 次（e、n、u、age）——同 seed 同群体。
 */
export function initParticles(
  count: number, rng: () => number, bounds: WindBounds, maxAgeS: number,
): WindParticleState[] {
  const out: WindParticleState[] = [];
  for (let i = 0; i < count; i++) {
    const [e, n, u] = spawnEnu(rng, bounds);
    out.push({ e, n, u, ageS: maxAgeS > 0 ? rng() * maxAgeS : 0 });
  }
  return out;
}

/**
 * 一步欧拉平流（纯函数）：p + wind(p)·dt。采样器对越界查询 clamp 到
 * 场域边缘——出域检测由 `stepParticles` 负责，本函数不截断位置。
 * 空场（零矢量）位置不动。
 */
export function advectParticle(
  pos: [number, number, number], dtS: number, sampler: WindSampler,
): [number, number, number] {
  if (!(dtS > 0)) return [pos[0], pos[1], pos[2]];
  const s = sampler.sampleAt(pos[0], pos[1], pos[2]);
  return [pos[0] + s.u * dtS, pos[1] + s.v * dtS, pos[2] + s.w * dtS];
}

/** `stepParticles` 选项与统计。 */
export interface StepParticlesOptions {
  sampler: WindSampler;
  rng: () => number;
  /** 超龄秒数（>0），到龄重生。 */
  maxAgeS: number;
}

export interface StepParticlesResult {
  /** 本帧发生重生的粒子数。 */
  respawned: number;
}

const inBounds = (v: number, lo: number, hi: number) => v >= lo && v <= hi;

/**
 * 群体步进（就地更新）：逐粒 `advectParticle` → 年限 +dt；出域（任一轴
 * 越出 bounds）或超龄（ageS > maxAgeS）即 spawnEnu(rng) 重生、age 归零。
 * rng 只在重生时按粒子序消费——同 seed 同 dt 序列同轨迹。
 * dt ≤ 0 时整体 no-op（返回 0 重生）。
 */
export function stepParticles(
  particles: WindParticleState[], dtS: number, opts: StepParticlesOptions,
): StepParticlesResult {
  let respawned = 0;
  if (!(dtS > 0)) return { respawned };
  const { sampler, rng, maxAgeS } = opts;
  const b = sampler.bounds;
  for (const p of particles) {
    const [e, n, u] = advectParticle([p.e, p.n, p.u], dtS, sampler);
    p.e = e; p.n = n; p.u = u;
    p.ageS += dtS;
    const outside = !inBounds(e, b.minE, b.maxE) || !inBounds(n, b.minN, b.maxN)
      || !inBounds(u, b.minU, b.maxU);
    if (outside || p.ageS > maxAgeS) {
      const [e2, n2, u2] = spawnEnu(rng, b);
      p.e = e2; p.n = n2; p.u = u2;
      p.ageS = 0;
      respawned++;
    }
  }
  return { respawned };
}

// ── 渲染薄壳 ─────────────────────────────────────────────────────────────

export interface WindParticlesOptions {
  /** 粒子数（默认 2000，性能预算 60fps@中端 GPU）。 */
  particleCount?: number;
  /** 确定性随机种子（默认 42）——同 seed 同轨迹。 */
  seed?: number;
  /** 粒子超龄秒数（默认 30）。 */
  maxAgeS?: number;
  /** 拖尾最短长度（米，默认 8，同静态箭头）。 */
  trailLenMinM?: number;
  /** 拖尾最长长度（米，默认 45，speed_max 线性映射到此）。 */
  trailLenMaxM?: number;
  /** 丝带全宽（米，默认 12）。 */
  ribbonWidthM?: number;
}

/** 每速度档的纯烘焙结果（无 GPU，可直接测试）。 */
export interface WindParticleBucketGeometry {
  /** 速度档序号（同 WindFieldBuilder 档语义）。 */
  bucket: number;
  /** 档单色 [r,g,b]（WindFieldBuilder.bucketColor 同源）。 */
  color: [number, number, number];
  /** 本帧实际写入的非退化 quad 数。 */
  quadCount: number;
  /** 固定容量顶点缓冲（容量 = particleCount quads，未用槽为退化 quad）。 */
  vertices: Float32Array<ArrayBuffer>;
}

/** 单粒子烘焙中间量：当前采样 + 分桶 + 世界系丝带角点。 */
interface BakeTarget {
  bucket: number;
  base: [number, number, number];   // 头部世界坐标（归一化 ECEF，RTC 时相对中心）
  f: [number, number, number];      // 水平风向（世界系单位向量）
  r: [number, number, number];      // 丝带横向（世界系单位向量）
  lenM: number;                     // 头尾长度（米）
}

const stride = GeometryPipeline.VERTEX_STRIDE;
const QUAD_VERTS = 4;
const QUAD_FLOATS = QUAD_VERTS * stride;

/**
 * WindParticles - 风场动态粒子流渲染薄壳。
 *
 * 纯逻辑（`step`/`bakeBuckets`/`getParticles`）与 GPU（`build`/`tick`）
 * 分离：单测走纯路径（构造器只读 builder 元数据 + field arrows，无 GPU）。
 */
export class WindParticles {
  static readonly DEFAULT_PARTICLE_COUNT = 2000;
  static readonly DEFAULT_SEED = 42;
  static readonly DEFAULT_MAX_AGE_S = 30;
  static readonly DEFAULT_TRAIL_LEN_MIN_M = 8;
  static readonly DEFAULT_TRAIL_LEN_MAX_M = 45;
  static readonly DEFAULT_RIBBON_WIDTH_M = 12;

  private readonly _wind: WindFieldBuilder;
  private readonly _sampler: WindSampler;
  private readonly _particles: WindParticleState[];
  private readonly _rng: () => number;
  private readonly _maxAgeS: number;
  private readonly _lenMin: number;
  private readonly _lenMax: number;
  private readonly _halfW: number;
  private readonly _capacity: number;

  /** 每档固定容量顶点缓冲 + 索引（build 前纯数据已就绪，可测）。 */
  private readonly _bucketVerts: Float32Array<ArrayBuffer>[] = [];
  private readonly _bucketIndices: Uint32Array[] = [];
  private readonly _bucketQuads: number[] = [];
  /** 上一帧各档已写字节数（updateVertices 缩减时整段覆写防陈旧 quad）。 */
  private readonly _bucketWrittenB: number[] = [];
  private _prims: Primitive[] | null = null;

  private _respawnTotal = 0;
  private _simTimeS = 0;

  /**
   * @param wind   放置与视觉语言单一事实源（origin/flattened/RTC/speed 范围/
   *               档色全部取自它——与静态箭头场严格同源）
   * @param field  原始 wind-field/v1 JSON（采样器数据入口）
   * @param options 粒子数/种子/寿命/拖尾长度/丝带宽
   */
  constructor(wind: WindFieldBuilder, field: WindFieldData, options: WindParticlesOptions = {}) {
    this._wind = wind;
    this._sampler = createWindSampler(field);
    this._maxAgeS = Math.max(0, options.maxAgeS ?? WindParticles.DEFAULT_MAX_AGE_S);
    this._lenMin = options.trailLenMinM ?? WindParticles.DEFAULT_TRAIL_LEN_MIN_M;
    this._lenMax = Math.max(this._lenMin, options.trailLenMaxM ?? WindParticles.DEFAULT_TRAIL_LEN_MAX_M);
    this._halfW = Math.max(0, (options.ribbonWidthM ?? WindParticles.DEFAULT_RIBBON_WIDTH_M) / 2);
    this._capacity = Math.max(1, Math.floor(options.particleCount ?? WindParticles.DEFAULT_PARTICLE_COUNT));
    this._rng = mulberry32(options.seed ?? WindParticles.DEFAULT_SEED);
    this._particles = initParticles(this._capacity, this._rng, this._sampler.bounds, this._maxAgeS);

    const nb = wind.bucketCount;
    for (let b = 0; b < nb; b++) {
      this._bucketVerts.push(new Float32Array(this._capacity * QUAD_FLOATS));
      const indices = new Uint32Array(this._capacity * 6);
      for (let q = 0; q < this._capacity; q++) {
        const v = q * QUAD_VERTS, i = q * 6;
        indices[i] = v; indices[i + 1] = v + 1; indices[i + 2] = v + 2;
        indices[i + 3] = v; indices[i + 4] = v + 2; indices[i + 5] = v + 3;
      }
      this._bucketIndices.push(indices);
      this._bucketQuads.push(0);
      this._bucketWrittenB.push(0);
    }
  }

  /** 粒子总数（= 每档 VBO 容量）。 */
  get particleCount(): number { return this._capacity; }

  /** 累计重生次数（生命周期翻新率，性能/调参观察用）。 */
  get respawnCount(): number { return this._respawnTotal; }

  /** 累计模拟时间（秒，step 正累加）。 */
  get simTimeS(): number { return this._simTimeS; }

  /** 当前粒子状态只读视图（确定性测试用）。 */
  getParticles(): readonly WindParticleState[] { return this._particles; }

  /** 推进一步模拟（秒）。dt ≤ 0 no-op。 */
  step(dtS: number): void {
    if (!(dtS > 0)) return;
    const { respawned } = stepParticles(this._particles, dtS, {
      sampler: this._sampler,
      rng: this._rng,
      maxAgeS: this._maxAgeS,
    });
    this._respawnTotal += respawned;
    this._simTimeS += dtS;
  }

  /**
   * 纯烘焙（无 GPU）：把全部粒子按当前速度分桶，写出每档固定容量顶点
   * 缓冲（位置/法线/uv 交错 8 float/顶点，未用槽退化）。返回数组按档序，
   * 与 `build` 产出的 Primitive 一一对应。
   */
  bakeBuckets(): WindParticleBucketGeometry[] {
    const wind = this._wind;
    const { lon: originLon, lat: originLat, altM: originAlt } = wind.origin;
    const flattened = wind.flattened;
    const rtc = wind.rtcOrigin;
    const nb = wind.bucketCount;
    const sMin = wind.speedMin, sMax = wind.speedMax;
    const R = WindFieldBuilder.EARTH_A;
    // 压扁语义对齐 WindFieldBuilder：页面 flattened 时顶点走压扁映射
    // （FLATTEN_RHO 缩放只影响米→归一化偏移比例，RTC/绝对两路径一致）。
    const rho = flattened ? WindFieldBuilder.FLATTEN_RHO : 1;
    const kScale = rho / R;

    // 第一遍：采样 + 分桶 + 世界系姿态。
    const targets: (BakeTarget | null)[] = new Array(this._particles.length).fill(null);
    const cursors = new Array<number>(nb).fill(0);
    for (let i = 0; i < this._particles.length; i++) {
      const p = this._particles[i]!;
      const s = this._sampler.sampleAt(p.e, p.n, p.u);
      const bucket = WindFieldBuilder.speedToBucket(s.speed, sMin, sMax, nb);
      const { latDeg, lonDeg } = windEnuToLonLatAlt(originLon, originLat, originAlt, p.e, p.n, p.u);

      // 格点 ENU 框架（同 WindFieldBuilder._bakeArrow 的正交基构造）。
      const lonR = lonDeg * Math.PI / 180, latR = latDeg * Math.PI / 180;
      const cLo = Math.cos(lonR), sLo = Math.sin(lonR);
      const cLa = Math.cos(latR), sLa = Math.sin(latR);
      const east: [number, number, number]  = [-sLo, cLo, 0];
      const north: [number, number, number] = [-sLa * cLo, -sLa * sLo, cLa];
      const up: [number, number, number]    = [cLa * cLo, cLa * sLo, sLa];
      const worldBase = windPlaceLonLatAlt(lonDeg, latDeg, originAlt + p.u, flattened);
      const base: [number, number, number] = rtc
        ? [worldBase[0] - rtc[0], worldBase[1] - rtc[1], worldBase[2] - rtc[2]]
        : worldBase;

      const vh = Math.hypot(s.u, s.v);
      const t: BakeTarget = {
        bucket, base,
        f: [0, 0, 0], r: [0, 0, 0], lenM: 0,   // 零水平风：原地退化 quad
      };
      if (vh > WindFieldBuilder.SPEED_EPS) {
        t.f = [
          (east[0] * s.u + north[0] * s.v) / vh,
          (east[1] * s.u + north[1] * s.v) / vh,
          (east[2] * s.u + north[2] * s.v) / vh,
        ];
        t.r = [
          t.f[1] * up[2] - t.f[2] * up[1],
          t.f[2] * up[0] - t.f[0] * up[2],
          t.f[0] * up[1] - t.f[1] * up[0],
        ];
        t.lenM = WindFieldBuilder.speedToLengthM(s.speed, sMax, this._lenMin, this._lenMax);
      }
      targets[i] = t;
    }

    // 第二遍：按档写顶点（角点 = 头 ±r·halfW / 尾(头+f·len) ±r·halfW）。
    const out: WindParticleBucketGeometry[] = [];
    for (let b = 0; b < nb; b++) {
      out.push({
        bucket: b,
        color: WindFieldBuilder.bucketColor(b),
        quadCount: 0,
        vertices: this._bucketVerts[b]!,
      });
    }
    for (const t of targets) {
      if (!t) continue;
      const b = t.bucket;
      const verts = this._bucketVerts[b]!;
      const q = cursors[b]!;
      if (q >= this._capacity) continue;   // 容量守恒（正常 = capacity 不触发）
      cursors[b] = q + 1;
      const vOff = q * QUAD_FLOATS;
      const kM = t.lenM * kScale;
      const tailX = t.base[0] + t.f[0] * kM;
      const tailY = t.base[1] + t.f[1] * kM;
      const tailZ = t.base[2] + t.f[2] * kM;
      const w = t.lenM > 0 ? this._halfW * kScale : 0;
      // 4 角点：head-r / head+r / tail+r / tail-r。
      const c0x = t.base[0] - t.r[0] * w, c0y = t.base[1] - t.r[1] * w, c0z = t.base[2] - t.r[2] * w;
      const c1x = t.base[0] + t.r[0] * w, c1y = t.base[1] + t.r[1] * w, c1z = t.base[2] + t.r[2] * w;
      const c2x = tailX + t.r[0] * w, c2y = tailY + t.r[1] * w, c2z = tailZ + t.r[2] * w;
      const c3x = tailX - t.r[0] * w, c3y = tailY - t.r[1] * w, c3z = tailZ - t.r[2] * w;
      // 法线 = f×r 的正交补（≈ ENU up；unlit 路径不着色，取值只保布局）。
      let nx = t.f[1] * t.r[2] - t.f[2] * t.r[1];
      let ny = t.f[2] * t.r[0] - t.f[0] * t.r[2];
      let nz = t.f[0] * t.r[1] - t.f[1] * t.r[0];
      const nl = Math.hypot(nx, ny, nz);
      if (nl > 1e-12) { nx /= nl; ny /= nl; nz /= nl; } else { nx = 0; ny = 0; nz = 1; }
      const corners: [number, number, number][] = [
        [c0x, c0y, c0z], [c1x, c1y, c1z], [c2x, c2y, c2z], [c3x, c3y, c3z],
      ];
      for (let v = 0; v < QUAD_VERTS; v++) {
        const c = corners[v]!;
        const d = vOff + v * stride;
        verts[d] = c[0]; verts[d + 1] = c[1]; verts[d + 2] = c[2];
        verts[d + 3] = nx; verts[d + 4] = ny; verts[d + 5] = nz;
        verts[d + 6] = 0; verts[d + 7] = 0;   // uv
      }
    }
    for (let b = 0; b < nb; b++) {
      const qc = cursors[b]!;
      this._bucketQuads[b] = qc;
      out[b]!.quadCount = qc;
    }
    return out;
  }

  /**
   * 构建 `Primitive` 列表（每速度档一个，unlit 单色合批 draw）。构建前
   * 先做一次烘焙（初始群体已布满场域 → boundingSphere 覆盖全域，后续
   * 平流/重生不越界）。
   * @param context WebGPU 上下文（`viewer.context`）
   */
  build(context: Context): Primitive[] {
    const baked = this.bakeBuckets();
    const rtc = this._wind.rtcOrigin;
    const out: Primitive[] = [];
    for (const b of baked) {
      const [r, g, bl] = b.color;
      const prim = new Primitive(context, {
        vertices: b.vertices,
        indices: this._bucketIndices[b.bucket]!,
        color: new Color(r, g, bl, 1),
        unlit: true,
        ...(rtc ? { origin: rtc } : {}),
      });
      out.push(prim);
      this._bucketWrittenB[b.bucket] = b.vertices.byteLength;
    }
    this._prims = out;
    return out;
  }

  /**
   * 推进 + 烘焙 + 上传一帧（渲染循环入口）：
   * `step(dt)` → `bakeBuckets()` → 逐档 `Primitive.updateVertices`。
   * 未 `build` 前调用抛错（粒子系统尚未入场）。
   * @param dtS     帧间隔秒（页面侧建议 clamp ≤ 0.05 防切页跳变）
   * @param context WebGPU 上下文（`viewer.context`）
   */
  tick(dtS: number, context: Context): void {
    if (!this._prims) {
      throw new Error('WindParticles: 先 build(context) 再 tick()');
    }
    this.step(dtS);
    const baked = this.bakeBuckets();
    for (const b of baked) {
      const prim = this._prims[b.bucket];
      if (!prim) continue;   // 空档（build 时 capacity>0 恒不发生，守卫）
      const bytes = b.quadCount * QUAD_FLOATS * 4;
      const prev = this._bucketWrittenB[b.bucket]!;
      if (bytes >= prev) {
        // 增长/持平：只传本帧用到的前段（尾部从未写过或已是退化）。
        if (bytes > 0) prim.updateVertices(b.vertices.subarray(0, b.quadCount * QUAD_FLOATS));
      } else {
        // 缩减：整段覆写，尾部旧 quad 随之归退化，防陈旧残影。
        prim.updateVertices(b.vertices);
      }
      this._bucketWrittenB[b.bucket] = bytes;
    }
    void context;   // 与 build 对称保留（上传经 Primitive.updateVertices 落盘）
  }
}
