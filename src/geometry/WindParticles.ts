import type { Context } from '../renderer/Context';
import { Primitive } from '../scene/Primitive';
import { Color } from '../math/Color';
import { GeometryPipeline } from './GeometryPipeline';
import { WindFieldBuilder, windEnuToLonLatAlt, windPlaceLonLatAlt } from './WindFieldBuilder';
import type { WindFieldData, WindFieldArrow } from './WindFieldBuilder';

/**
 * WindParticles - 风场动态粒子流 v2（wind-field/v1，CPU 平流 + 真历史轨迹
 * 多段丝带 + 合批渲染）。
 *
 * ## 视觉设计（对标 hexapod wind-gl / windy.com 的流动感）
 *
 * **真历史轨迹替代单段指示杆（2026-11-03 用户效果反馈「彩色短木棍」）**：
 * v1 每粒只有 1 段 quad（无历史），宽 20 m 比多数粒子的长度还大、且无
 * 速度放大（4.8 m/s @800 m ≈ 5.6 px/s 爬行）——观感即静止色块。v2：
 * - **真轨迹丝带**：每粒 16 点历史环形缓冲（距最近记录点 >5 m 才记新点，
 *   丝带长度 ∝ 风速——快风长丝带、慢风短尾的正确物理表达），串成 15 段
 *   quad，宽度锥形（头 1.0× → 尾 0.5×）。稳态丝带 ≈80 m 封顶
 *   （16 点 × 5 m 采样距），`speedFactor` 3.5 放大平流速度补足流动感。
 * - **uv 渐变渐隐**：uv.x 沿丝带头(0)→尾(1)，每档一张 64×1 渐变纹理
 *   （档色 × speedBrightness 0.75+0.5t × 亮度曲线 gradientBrightness：
 *   头 10% 段 1.25 提亮模拟头部亮点 → 中段 1.0→0.85 → 尾 0.10 渐隐）。
 *   引擎顶点格式无逐顶点色、unlit 的 albedo 是纯纹理采样
 *   （GBufferShader fs_unlit），纹理即唯一可用的沿丝带渐变通道。
 * - **分层**：页面侧静态箭头 `arrowDim` 暗化（101 页 0.35），粒子=流动
 *   亮丝带、箭头=安静暗底参考。
 *
 * **translucent 不可用（定因，2026-11 浏览器实测帧差为零）**：本引擎
 * `Scene.addPrimitive` 对 translucent 图元**静默拒收**——opaque pass 提前
 * return（Primitive.drawOpaque 的 `!show || _translucent` 守卫），transparent
 * pass（WBOIT）又只在 `Scene.addTransparentPrimitive` → `attachPrimitive`
 * 注册 bind group 后才画，`addPrimitive` 不转发（仅发一次 console.warn）。
 * 结果 = 两个 pass 都不画、零像素贡献。本类恒走不透明 opaque 路径。
 *
 * ## 分工（调研少年啦1997 B2 二期残留）
 *
 * - **纯函数层**（无 GPU，全部可单测）：`mulberry32` 确定性随机流、
 *   `createWindSampler` 最近格点采样器、`spawnEnu`/`initParticles`
 *   种子与重生、`advectParticle` 欧拉一步平流（可选 speedFactor）、
 *   `stepParticles` 群体步进、`gradientBrightness` 渐隐曲线。
 * - **渲染薄壳**（`WindParticles` 类）：吃 `WindFieldBuilder`（同一
 *   wind-field/v1 数据入口 + 同一坐标变换/速度范围/色表）——平流与历史
 *   都在 ENU 米制格点空间，每帧经 `windEnuToLonLatAlt` + `windPlaceLonLatAlt`
 *   （WindFieldBuilder 同款导出，单一事实源）映射回引擎世界系。
 *
 * ## 渲染载体（引擎无 GPU instanced draw，对齐既有约定）
 *
 * 每粒子 = **15 段 quad 链**（历史点串，段 k=0 头 → 14 尾；每段 4 顶点
 * 6 索引，段间不共享顶点）。按当前速度分桶进 8 档（`WindFieldBuilder.
 * speedToBucket`/`bucketColor` 同源，物理风速配色图例不失真），每档一个
 * Primitive 合批单 draw。VBO **固定容量**（= particleCount × 15 段/档），
 * 未攒齐/零位移段写退化 quad（四顶点重合，零片元）——indexCount 恒定，
 * 每帧仅 `Primitive.updateVertices`（queue.writeBuffer 原位）刷新，
 * buffer/bind group 不重建。空间预算：8 档 × 1200 粒 × 15 段 × 128 B
 * ≈ 18 MB 顶点池（驻留）+ 3.5 MB 索引；每帧上传只传各档已用前段
 * （≤2.3 MB/帧，~120 MB/s@60fps，远低于现代 GPU 堆内上传带宽）；CPU 侧
 * 1200 次采样 + 16 点/粒映射 ≈ 3 ms/帧，预算 60fps@中端 GPU。
 *
 * ## 生命周期（确定性可测）
 *
 * 随机种子（mulberry32，`seed` 参数）于场域内 spawn → 按局部风速×
 * speedFactor 欧拉平流 → 出域或 `maxAgeS` 超龄即原位重生（同一 rng 流按
 * 粒子序消费，同 seed 同轨迹），重生时历史点全部对齐出生点（丝带从头
 * 生长，天然无断尾伪影）。初始群体年龄错峰（避免同步重生闪烁）。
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
 * 一步欧拉平流（纯函数）：p + wind(p)·speedFactor·dt。采样器对越界查询
 * clamp 到场域边缘——出域检测由 `stepParticles` 负责，本函数不截断位置。
 * 空场（零矢量）位置不动。speedFactor 仅放大平流位移（视觉流动加速，
 * 默认 1 = 物理风速）。
 */
export function advectParticle(
  pos: [number, number, number], dtS: number, sampler: WindSampler,
  speedFactor = 1,
): [number, number, number] {
  if (!(dtS > 0)) return [pos[0], pos[1], pos[2]];
  const s = sampler.sampleAt(pos[0], pos[1], pos[2]);
  const f = speedFactor * dtS;
  return [pos[0] + s.u * f, pos[1] + s.v * f, pos[2] + s.w * f];
}

/** `stepParticles` 选项与统计。 */
export interface StepParticlesOptions {
  sampler: WindSampler;
  rng: () => number;
  /** 超龄秒数（>0），到龄重生。 */
  maxAgeS: number;
  /**
   * 平流速度放大系数（默认 1 = 物理风速）。>1 仅加速视觉流动；采样器
   * 返回的物理 speed（WindParticles 分档配色基准）不受影响，图例不失真。
   */
  speedFactor?: number;
}

export interface StepParticlesResult {
  /** 本帧发生重生的粒子数。 */
  respawned: number;
  /** 本帧重生粒子的下标列表（粒子序确定性，供轨迹历史重置）。 */
  respawnedList: number[];
}

const inBounds = (v: number, lo: number, hi: number) => v >= lo && v <= hi;

/**
 * 群体步进（就地更新）：逐粒 `advectParticle` → 年限 +dt；出域（任一轴
 * 越出 bounds）或超龄（ageS > maxAgeS）即 spawnEnu(rng) 重生、age 归零。
 * rng 只在重生时按粒子序消费——同 seed 同 dt 序列同轨迹。
 * dt ≤ 0 时整体 no-op（返回 0 重生、空列表）。
 */
export function stepParticles(
  particles: WindParticleState[], dtS: number, opts: StepParticlesOptions,
): StepParticlesResult {
  const respawnedList: number[] = [];
  if (!(dtS > 0)) return { respawned: 0, respawnedList };
  const { sampler, rng, maxAgeS } = opts;
  const speedFactor = Math.max(0, opts.speedFactor ?? 1);
  const b = sampler.bounds;
  for (let i = 0; i < particles.length; i++) {
    const p = particles[i]!;
    const [e, n, u] = advectParticle([p.e, p.n, p.u], dtS, sampler, speedFactor);
    p.e = e; p.n = n; p.u = u;
    p.ageS += dtS;
    const outside = !inBounds(e, b.minE, b.maxE) || !inBounds(n, b.minN, b.maxN)
      || !inBounds(u, b.minU, b.maxU);
    if (outside || p.ageS > maxAgeS) {
      const [e2, n2, u2] = spawnEnu(rng, b);
      p.e = e2; p.n = n2; p.u = u2;
      p.ageS = 0;
      respawnedList.push(i);
    }
  }
  return { respawned: respawnedList.length, respawnedList };
}

/**
 * 群体步进(SoA 版,Saltline 技巧 4):与 {@link stepParticles} 数学/rng
 * 消费序逐句同构——平行数组就地更新,Float64 存储保证与 AoS 版**逐位
 * 一致**(同 seed 同 dt 序列同轨迹;降 Float32 会引入舍入漂移,不做)。
 * GC 收益:1200 个小对象 → 4 个定长数组,零逐帧分配。
 */
export function stepParticlesSoA(
  pE: Float64Array, pN: Float64Array, pU: Float64Array, pAge: Float64Array,
  count: number, dtS: number, opts: StepParticlesOptions,
): StepParticlesResult {
  const respawnedList: number[] = [];
  if (!(dtS > 0)) return { respawned: 0, respawnedList };
  const { sampler, rng, maxAgeS } = opts;
  const speedFactor = Math.max(0, opts.speedFactor ?? 1);
  const b = sampler.bounds;
  for (let i = 0; i < count; i++) {
    const [e, n, u] = advectParticle([pE[i]!, pN[i]!, pU[i]!], dtS, sampler, speedFactor);
    pE[i] = e; pN[i] = n; pU[i] = u;
    pAge[i] = pAge[i]! + dtS;
    const outside = !inBounds(e, b.minE, b.maxE) || !inBounds(n, b.minN, b.maxN)
      || !inBounds(u, b.minU, b.maxU);
    if (outside || pAge[i]! > maxAgeS) {
      const [e2, n2, u2] = spawnEnu(rng, b);
      pE[i] = e2; pN[i] = n2; pU[i] = u2;
      pAge[i] = 0;
      respawnedList.push(i);
    }
  }
  return { respawned: respawnedList.length, respawnedList };
}

// ── 渲染薄壳 ─────────────────────────────────────────────────────────────

export interface WindParticlesOptions {
  /** 粒子数（默认 1200，多段丝带预算 60fps@中端 GPU）。 */
  particleCount?: number;
  /** 确定性随机种子（默认 42）——同 seed 同轨迹。 */
  seed?: number;
  /** 粒子超龄秒数（默认 30）。 */
  maxAgeS?: number;
  /**
   * 平流速度放大（默认 3.5）：仅加速视觉流动（v1 实测 4.8 m/s @800 m
   * ≈ 5.6 px/s 爬行）；分档配色仍用物理风速，图例不失真。丝带长度由
   * 真实历史轨迹决定，放大后丝带自然变长（速度视觉与长度视觉一致放大）。
   */
  speedFactor?: number;
  /** 丝带全宽（米，默认 6——真轨迹细丝，过宽会盖住静态箭头）。 */
  ribbonWidthM?: number;
  /**
   * 丝带宽度的屏幕恒定像素宽(设备像素;Saltline 技巧 5,源 :5814
   * uPix=2·tan(fov/2)/resY)。设置后世界半宽按每粒相机距离缩放:
   * half = pxW·dist·tan(fov/2)/viewportH,远端丝带投影宽度恒定;
   * 钳制 [0.2, 8]×ribbonWidthM/2 防极端距离爆宽/消失。
   * 未设(默认)= 世界恒宽(零回归)。需配合 setCameraProvider。
   */
  screenPxWidth?: number;
}

/** 屏幕恒宽的相机信息(setCameraProvider 注入)。 */
export interface WindCameraInfo {
  /** 相机位置(ECEF 米)。 */
  camECEF: ArrayLike<number>;
  /** 视口高度(设备像素)。 */
  viewportH: number;
  /** tan(垂直 fov / 2)。 */
  tanHalfFov: number;
}

/** 每速度档的纯烘焙结果（无 GPU，可直接测试）。 */
export interface WindParticleBucketGeometry {
  /** 速度档序号（同 WindFieldBuilder 档语义）。 */
  bucket: number;
  /** 档单色 [r,g,b]（WindFieldBuilder.bucketColor 同源）。 */
  color: [number, number, number];
  /**
   * 本档写入的 quad 段数 = 分档粒数 × TRAIL_SEGMENTS（布局恒定；未攒齐
   * 历史/零位移段为退化 quad，零片元，无需另计）。
   */
  quadCount: number;
  /** 固定容量顶点缓冲（容量 = particleCount × 15 段，未用槽为退化 quad）。 */
  vertices: Float32Array<ArrayBuffer>;
}

const stride = GeometryPipeline.VERTEX_STRIDE;
const QUAD_VERTS = 4;
const QUAD_FLOATS = QUAD_VERTS * stride;

/**
 * 丝带渐隐亮度曲线（纯函数，uv.x=0 头 → 1 尾）：头 10% 段恒 1.25（配
 * 档色提亮、>0.8 的档 clamp 到 1 白化——模拟 wind-gl 头部亮点），中段
 * 1.0 → 0.85 缓降，尾半段 0.85 → 0.10 渐隐（fadeOpacity 的纹理等价）。
 */
export function gradientBrightness(v: number): number {
  const x = Math.max(0, Math.min(1, v));
  if (x < 0.1) return 1.25;
  if (x < 0.5) return 1.0 + (0.85 - 1.0) * ((x - 0.1) / 0.4);
  return 0.85 + (0.10 - 0.85) * ((x - 0.5) / 0.5);
}

/**
 * WindParticles - 风场动态粒子流渲染薄壳。
 *
 * 纯逻辑（`step`/`bakeBuckets`/`getParticles`）与 GPU（`build`/`tick`）
 * 分离：单测走纯路径（构造器只读 builder 元数据 + field arrows，无 GPU）。
 */
export class WindParticles {
  static readonly DEFAULT_PARTICLE_COUNT = 1200;
  static readonly DEFAULT_SEED = 42;
  static readonly DEFAULT_MAX_AGE_S = 30;
  static readonly DEFAULT_SPEED_FACTOR = 3.5;
  static readonly DEFAULT_RIBBON_WIDTH_M = 6;
  /** 每粒历史点数（含最近记录点）= 段数 + 1（当前实时头点不入环）。 */
  static readonly TRAIL_POINTS = 16;
  static readonly TRAIL_SEGMENTS = 15;
  /**
   * 距最近记录点超过该距离（米）才记新点：丝带长度 ∝ 风速，稳态封顶
   * ≈ 15 段 × 5 m = 80 m（800 m 机位下 ~90 px 细长条）；低速丝带自然短。
   */
  static readonly TRAIL_SAMPLE_DIST_M = 5;

  private readonly _wind: WindFieldBuilder;
  private readonly _sampler: WindSampler;
  /** 粒子状态 SoA 平行数组(位置 ENU 米 + 年龄秒;Float64 与 AoS 版逐位一致)。 */
  private readonly _pE: Float64Array;
  private readonly _pN: Float64Array;
  private readonly _pU: Float64Array;
  private readonly _pAge: Float64Array;
  private readonly _rng: () => number;
  private readonly _maxAgeS: number;
  private readonly _speedFactor: number;
  private readonly _halfW: number;
  /** 屏幕恒宽像素宽(null=世界恒宽)。 */
  private readonly _screenPxWidth: number | null;
  /** 相机信息提供者(setCameraProvider 注入;屏幕恒宽依赖)。 */
  private _camProvider: (() => WindCameraInfo | null) | null = null;
  /** NaN 防御告警只发一次。 */
  private _warnedBadCam = false;
  private readonly _capacity: number;
  /** 真历史轨迹环形缓冲（ENU 米制 [e,n,u] × TRAIL_POINTS/粒）。 */
  private readonly _history: Float32Array;
  /** 每粒环形缓冲头指针（= 最近记录点下标）。 */
  private readonly _histHead: Int32Array;
  /** bake 临时：每粒 16 点世界系坐标（复用缓冲，稳态零分配）。 */
  private readonly _ptW: Float64Array;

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
   * @param options 粒子数/种子/寿命/速度放大/丝带宽
   */
  constructor(wind: WindFieldBuilder, field: WindFieldData, options: WindParticlesOptions = {}) {
    this._wind = wind;
    this._sampler = createWindSampler(field);
    this._maxAgeS = Math.max(0, options.maxAgeS ?? WindParticles.DEFAULT_MAX_AGE_S);
    this._speedFactor = Math.max(0, options.speedFactor ?? WindParticles.DEFAULT_SPEED_FACTOR);
    this._halfW = Math.max(0, (options.ribbonWidthM ?? WindParticles.DEFAULT_RIBBON_WIDTH_M) / 2);
    this._screenPxWidth = options.screenPxWidth ?? null;
    this._capacity = Math.max(1, Math.floor(options.particleCount ?? WindParticles.DEFAULT_PARTICLE_COUNT));
    this._rng = mulberry32(options.seed ?? WindParticles.DEFAULT_SEED);
    {
      // 初始群体经 AoS 参考实现生成后摊入 SoA(初始化一次性分配,无逐帧 GC)。
      const init = initParticles(this._capacity, this._rng, this._sampler.bounds, this._maxAgeS);
      const pE = new Float64Array(this._capacity);
      const pN = new Float64Array(this._capacity);
      const pU = new Float64Array(this._capacity);
      const pAge = new Float64Array(this._capacity);
      for (let i = 0; i < this._capacity; i++) {
        pE[i] = init[i]!.e; pN[i] = init[i]!.n; pU[i] = init[i]!.u; pAge[i] = init[i]!.ageS;
      }
      this._pE = pE; this._pN = pN; this._pU = pU; this._pAge = pAge;
    }
    // 历史点初始全部对齐出生点（丝带零长，随平流从头生长）。
    this._history = new Float32Array(this._capacity * WindParticles.TRAIL_POINTS * 3);
    this._histHead = new Int32Array(this._capacity);
    this._ptW = new Float64Array(WindParticles.TRAIL_POINTS * 3);
    for (let i = 0; i < this._capacity; i++) this._resetHistory(i);

    const nb = wind.bucketCount;
    const segVerts = WindParticles.TRAIL_SEGMENTS * QUAD_VERTS;   // 60 顶点/粒
    const segIdx = WindParticles.TRAIL_SEGMENTS * 6;              // 90 索引/粒
    for (let b = 0; b < nb; b++) {
      this._bucketVerts.push(new Float32Array(this._capacity * segVerts * stride));
      const indices = new Uint32Array(this._capacity * segIdx);
      for (let q = 0; q < this._capacity; q++) {
        for (let s = 0; s < WindParticles.TRAIL_SEGMENTS; s++) {
          const v = q * segVerts + s * QUAD_VERTS;
          const i = (q * WindParticles.TRAIL_SEGMENTS + s) * 6;
          indices[i] = v; indices[i + 1] = v + 1; indices[i + 2] = v + 2;
          indices[i + 3] = v; indices[i + 4] = v + 2; indices[i + 5] = v + 3;
        }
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

  /** 当前粒子状态只读视图(确定性测试用;SoA 摊回 AoS,调试用非热路径)。 */
  getParticles(): readonly WindParticleState[] {
    const out: WindParticleState[] = [];
    for (let i = 0; i < this._capacity; i++) {
      out.push({ e: this._pE[i]!, n: this._pN[i]!, u: this._pU[i]!, ageS: this._pAge[i]! });
    }
    return out;
  }

  /** 推进一步模拟（秒）。dt ≤ 0 no-op。 */
  step(dtS: number): void {
    if (!(dtS > 0)) return;
    const { respawned, respawnedList } = stepParticlesSoA(this._pE, this._pN, this._pU, this._pAge, this._capacity, dtS, {
      sampler: this._sampler,
      rng: this._rng,
      maxAgeS: this._maxAgeS,
      speedFactor: this._speedFactor,
    });
    for (const i of respawnedList) this._resetHistory(i);
    this._sampleTrail();
    this._respawnTotal += respawned;
    this._simTimeS += dtS;
  }

  /** 重生重置：历史点全部对齐出生点（丝带从头生长，无断尾伪影）。 */
  private _resetHistory(i: number): void {
    const e = this._pE[i]!, n = this._pN[i]!, u = this._pU[i]!;
    const o3 = i * WindParticles.TRAIL_POINTS * 3;
    for (let k = 0; k < WindParticles.TRAIL_POINTS; k++) {
      const q = o3 + k * 3;
      this._history[q] = e; this._history[q + 1] = n; this._history[q + 2] = u;
    }
    this._histHead[i] = 0;
  }

  /** 距离采样：当前位置距最近记录点超阈值才记新点（丝带长度 ∝ 风速）。 */
  private _sampleTrail(): void {
    const NPT = WindParticles.TRAIL_POINTS;
    const d2Max = WindParticles.TRAIL_SAMPLE_DIST_M * WindParticles.TRAIL_SAMPLE_DIST_M;
    for (let i = 0; i < this._capacity; i++) {
      const e = this._pE[i]!, n = this._pN[i]!, u = this._pU[i]!;
      const head = this._histHead[i]!;
      const o3 = (i * NPT + head) * 3;
      const de = e - this._history[o3]!, dn = n - this._history[o3 + 1]!;
      if (de * de + dn * dn > d2Max) {
        const nHead = (head + 1) % NPT;
        const q = (i * NPT + nHead) * 3;
        this._history[q] = e; this._history[q + 1] = n; this._history[q + 2] = u;
        this._histHead[i] = nHead;
      }
    }
  }

  /** ENU 米制点 → 世界系（归一化 ECEF，RTC 时减中心），写 out[o..o+2]。 */
  private _mapEnu(e: number, n: number, u: number, out: Float64Array, o: number): void {
    const { lon: olon, lat: olat, altM: oalt } = this._wind.origin;
    const { latDeg, lonDeg } = windEnuToLonLatAlt(olon, olat, oalt, e, n, u);
    const w = windPlaceLonLatAlt(lonDeg, latDeg, oalt + u, this._wind.flattened);
    const rtc = this._wind.rtcOrigin;
    if (rtc) {
      out[o] = w[0] - rtc[0]; out[o + 1] = w[1] - rtc[1]; out[o + 2] = w[2] - rtc[2];
    } else {
      out[o] = w[0]; out[o + 1] = w[1]; out[o + 2] = w[2];
    }
  }

  /**
   * 纯烘焙（无 GPU）：把全部粒子按当前速度分桶，逐粒把 16 点历史串成
   * 15 段 quad 写进每档固定容量顶点缓冲（位置/法线/uv 交错 8 float/顶点；
   * 未攒齐历史/零位移段为退化 quad，零片元）。uv.x 沿丝带头(0)→尾(1)，
   * 供每档渐变纹理按 x 采样。返回数组按档序，与 `build` 一一对应。
   */
  bakeBuckets(): WindParticleBucketGeometry[] {
    const wind = this._wind;
    const { lon: originLon, lat: originLat, altM: originAlt } = wind.origin;
    const nb = wind.bucketCount;
    const sMin = wind.speedMin;
    const sMax = wind.speedMax;
    const R = WindFieldBuilder.EARTH_A;
    // FLATTEN_RHO 已废弃放置语义（TRUE 椭球见 windPlaceLonLatAlt 教训注释）
    // ——仅剩米→归一化偏移的 y/z 微缩（45 m 弦几何变形 <15 cm，不可见）。
    const rho = wind.flattened ? WindFieldBuilder.FLATTEN_RHO : 1;
    const kScale = rho / R;
    const NPT = WindParticles.TRAIL_POINTS;
    const SEG = WindParticles.TRAIL_SEGMENTS;
    const segVerts = SEG * QUAD_VERTS;

    const cursors = new Array<number>(nb).fill(0);
    const out: WindParticleBucketGeometry[] = [];
    for (let b = 0; b < nb; b++) {
      out.push({
        bucket: b,
        color: WindFieldBuilder.bucketColor(b),
        quadCount: 0,
        vertices: this._bucketVerts[b]!,
      });
    }

    const hist = this._history;
    const pw = this._ptW;   // 16 点世界系暂存（点 k → pw[k*3..]）
    for (let i = 0; i < this._capacity; i++) {
      const pEi = this._pE[i]!, pNi = this._pN[i]!, pUi = this._pU[i]!;
      const s = this._sampler.sampleAt(pEi, pNi, pUi);
      const bucket = WindFieldBuilder.speedToBucket(s.speed, sMin, sMax, nb);
      const q = cursors[bucket]!;
      if (q >= this._capacity) continue;   // 容量守恒（正常 = capacity 不触发）
      cursors[bucket] = q + 1;

      // 历史点 ENU 读取：k=0 当前实时头点，k=1..15 环形缓冲渐旧序。
      const hOff = i * NPT;
      const head = this._histHead[i]!;
      const enuAt = (k: number): [number, number, number] => {
        if (k === 0) return [pEi, pNi, pUi];
        const rIdx = ((head - (k - 1)) % NPT + NPT) % NPT;
        const o3 = (hOff + rIdx) * 3;
        return [hist[o3]!, hist[o3 + 1]!, hist[o3 + 2]!];
      };
      // 16 点一次映射到世界系（相邻段共享端点，每粒 16 次映射非 30 次）。
      for (let k = 0; k < NPT; k++) {
        const [e, n, u] = enuAt(k);
        this._mapEnu(e, n, u, pw, k * 3);
      }

      // 屏幕恒宽(Saltline 技巧 5):世界半宽=pxW·dist·tan(fov/2)/viewportH。
      // 仅 option+provider 齐备时启用;距离按头点算(5m 弦内距离差可忽略)。
      let wBase = this._halfW;
      if (this._screenPxWidth !== null && this._camProvider) {
        const cam = this._camProvider();
        if (cam && cam.viewportH > 0 && cam.tanHalfFov > 0) {
          const dx = pw[0]! - cam.camECEF[0]!;
          const dy = pw[1]! - cam.camECEF[1]!;
          const dz = pw[2]! - cam.camECEF[2]!;
          const dist = Math.hypot(dx, dy, dz);
          const half = (this._screenPxWidth * cam.tanHalfFov * dist) / cam.viewportH;
          if (Number.isFinite(half)) {
            wBase = Math.min(8 * this._halfW, Math.max(0.2 * this._halfW, half));
          } else if (!this._warnedBadCam) {
            // camECEF 数据异常(如误传 Cartesian3 实例:无下标器→NaN)——
            // 回退世界恒宽并告警一次。静默吞掉会让丝带整体 NaN 消失,
            // 且 WebGPU 丢弃 NaN 三角形零报错,极难排查(check-p4 实证)。
            this._warnedBadCam = true;
            console.error('WindParticles: setCameraProvider 返回了含 NaN 的相机信息,half 计算不可用——本帧起回退世界恒宽。请检查 camECEF 是否为数组(误传 Cartesian3 实例无下标器)。');
          }
        }
      }

      // 头点 ENU 框架（同 WindFieldBuilder._bakeArrow 的正交基构造）——
      // 5 m 弦内各点框架差异可忽略，全丝带共用。
      const { latDeg, lonDeg } = windEnuToLonLatAlt(originLon, originLat, originAlt, pEi, pNi, pUi);
      const lonR = lonDeg * Math.PI / 180, latR = latDeg * Math.PI / 180;
      const cLo = Math.cos(lonR), sLo = Math.sin(lonR);
      const cLa = Math.cos(latR), sLa = Math.sin(latR);
      const east: [number, number, number]  = [-sLo, cLo, 0];
      const north: [number, number, number] = [-sLa * cLo, -sLa * sLo, cLa];
      const up: [number, number, number]    = [cLa * cLo, cLa * sLo, sLa];

      // 逐段写 quad（段 k：点 k（头侧/新）→ 点 k+1（尾侧/旧））。
      const verts = this._bucketVerts[bucket]!;
      for (let k = 0; k < SEG; k++) {
        const [ae, an] = enuAt(k);
        const [be, bn] = enuAt(k + 1);
        const de = be - ae, dn = bn - an;
        const vh = Math.hypot(de, dn);
        // 锥形宽度：段中心参数 (k+0.5)/SEG，头 1.0× → 尾 0.5× halfW。
        const w = vh > WindFieldBuilder.SPEED_EPS
          ? wBase * (1 - 0.5 * (k + 0.5) / SEG) * kScale
          : 0;   // 零位移段退化（四顶点两两重合，零片元）
        // 段方向（世界系）= east×de + north×dn 归一（ENU 米制差精确，
        // 避免归一化 ECEF 大数相减丢精度）；r = f×up 丝带横向。
        const f: [number, number, number] = vh > 1e-12 ? [
          (east[0] * de + north[0] * dn) / vh,
          (east[1] * de + north[1] * dn) / vh,
          (east[2] * de + north[2] * dn) / vh,
        ] : [0, 0, 0];
        const r: [number, number, number] = [
          f[1] * up[2] - f[2] * up[1],
          f[2] * up[0] - f[0] * up[2],
          f[0] * up[1] - f[1] * up[0],
        ];
        // 法线 = r×f 的正交补（≈ up；unlit 路径不着色，取值只保布局）。
        let nx = r[1] * f[2] - r[2] * f[1];
        let ny = r[2] * f[0] - r[0] * f[2];
        let nz = r[0] * f[1] - r[1] * f[0];
        const nl = Math.hypot(nx, ny, nz);
        if (nl > 1e-12) { nx /= nl; ny /= nl; nz /= nl; } else { nx = 0; ny = 0; nz = 1; }

        const vOff = (q * segVerts + k * QUAD_VERTS) * stride;
        const u0 = k / SEG, u1 = (k + 1) / SEG;   // uv.x 沿丝带头→尾线性
        const A = k * 3, B = (k + 1) * 3;
        for (let v = 0; v < QUAD_VERTS; v++) {
          const src = v < 2 ? A : B;              // 角点所在端点
          const sgn = v === 0 || v === 3 ? -1 : 1; // A-r / A+r / B+r / B-r
          const uu = v < 2 ? u0 : u1;
          const d = vOff + v * stride;
          verts[d]     = pw[src]!     + r[0] * w * sgn;
          verts[d + 1] = pw[src + 1]! + r[1] * w * sgn;
          verts[d + 2] = pw[src + 2]! + r[2] * w * sgn;
          verts[d + 3] = nx; verts[d + 4] = ny; verts[d + 5] = nz;
          verts[d + 6] = uu; verts[d + 7] = 0;   // uv：y 恒 0（64×1 纹理按 x 采样）
        }
      }
    }
    for (let b = 0; b < nb; b++) {
      const qc = cursors[b]! * SEG;
      this._bucketQuads[b] = qc;
      out[b]!.quadCount = qc;
    }
    return out;
  }

  /**
   * 注入相机信息提供者(屏幕恒宽模式必需;每帧 bake 时调用)。
   * 返回 null 时该帧回退世界恒宽。
   */
  setCameraProvider(p: (() => WindCameraInfo | null) | null): void {
    this._camProvider = p;
  }

  /**
   * 构建 `Primitive` 列表（每速度档一个，unlit 合批 draw）。构建前先做
   * 一次烘焙（初始群体已布满场域 → boundingSphere 覆盖全域，后续平流/
   * 重生不越界）。走**不透明** opaque 路径（translucent 经 addPrimitive
   * 会被静默拒收零像素，见类注释定因）；每档热替换 64×1 渐变纹理——
   * unlit 的 albedo 是纯纹理采样（fs_unlit），「头亮尾暗」渐隐由此落地。
   * 档级提亮（speedBrightness = 0.75 + 0.5t）乘进纹理颜色。
   * @param context WebGPU 上下文（`viewer.context`）
   */
  build(context: Context): Primitive[] {
    const baked = this.bakeBuckets();
    const rtc = this._wind.rtcOrigin;
    const nb = this._wind.bucketCount;
    const device = context.device;
    const out: Primitive[] = [];
    for (const b of baked) {
      const [r, g, bl] = b.color;
      // 档级提亮：t = 档序号/档数-1（单档恒 0），0.75 + 0.5t clamp 到 1。
      const t = nb > 1 ? Math.max(0, Math.min(1, b.bucket / (nb - 1))) : 0;
      const br = 0.75 + 0.5 * t;
      const prim = new Primitive(context, {
        vertices: b.vertices,
        indices: this._bucketIndices[b.bucket]!,
        color: new Color(
          Math.min(1, r * br), Math.min(1, g * br), Math.min(1, bl * br), 1,
        ),
        unlit: true,
        ...(rtc ? { origin: rtc } : {}),
      });
      // 每档 64×1 渐变纹理（uv.x = 沿丝带头 0 → 尾 1）：档色 × 提亮 ×
      // gradientBrightness 曲线（头部亮点 + 尾部渐隐）。取宽 64 高 1 是
      // 因为 writeTexture 的 bytesPerRow 须 256 对齐（64 px × 4 B = 256 B
      // 恰好一行；1×64 竖排则 bytesPerRow=4 违规）。占位 1×1 纹理由
      // setTexture 热替换（本方法在 addPrimitive 前调用，bind group 随
      // 后续 buildOpaqueBindGroup 直接用新纹理）。
      const px = new Uint8Array(64 * 4);
      for (let x = 0; x < 64; x++) {
        const lum = gradientBrightness(x / 63);
        px[x * 4]     = Math.round(Math.min(1, r * br * lum) * 255);
        px[x * 4 + 1] = Math.round(Math.min(1, g * br * lum) * 255);
        px[x * 4 + 2] = Math.round(Math.min(1, bl * br * lum) * 255);
        px[x * 4 + 3] = 255;
      }
      const tex = device.createTexture({
        label: `WindParticles.Gradient.B${b.bucket}`,
        size: { width: 64, height: 1 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      device.queue.writeTexture(
        { texture: tex },
        px,
        { bytesPerRow: 256 },
        { width: 64, height: 1 },
      );
      prim.setTexture(tex);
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
