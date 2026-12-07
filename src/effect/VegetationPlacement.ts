import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';
import type { Camera } from '../scene/Camera';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { pointInPolygon2D } from '../analysis/TerrainModification';
import type { LonLatCoord } from '../analysis/TerrainModification';

/**
 * VegetationPlacement - 植被布点 + 交叉面片几何 + 风摆渲染（任务包 H，2026-12-05）。
 *
 * 三件事，全部确定性：
 *
 * 1. {@link placeVegetation}：经纬度矩形内按「簇」布点——簇心走 Bridson 泊松盘
 *    （最小间距 `clusterRadiusM`），簇内按高斯散布（`clusterSpreadM`），另有
 *    `uniformFraction` 的点走独立的泊松盘作背景；`exclusionPolys` 内不落点
 *    （`pointInPolygon2D`）。随机数全部来自种子 LCG（{@link createLcg}）。
 * 2. {@link buildCrossQuads}：每株两片正交 quad（8 顶点 / 12 索引），根部落到
 *    `heightAt` 地表，顶点交错 `pos3 + params4 + color4`（44 B）：
 *    `params = (uv.x, uv.y(0 根 → 1 尖), phase, swayAmp)`，`color = (物种根/尖色, 不透明度)`。
 *    `pos` 是**相对网格中心**（`mesh.center`，f64）的归一化 ECEF 偏移（f32 亚毫米）——
 *    绝对 f32 在 |p|≈1 处量化 0.2–0.4 m，风摆（米级）会被吃成 1–2 个 ULP 的台阶。
 * 3. {@link WindSwayPass}：`IPass + TargetFormatAware`，自持 VBO / IBO / 管线 / UBO
 *    （`viewProj' + windDir + params + colors + relCenter + centerAbs` 全 vec4，144 B），经
 *    `scene.effects.add` 挂载，Scene 每帧 `updateCamera` 注入相机。每帧把 viewProj 的平移列
 *    换成相机自身的裁剪坐标 `VP·(camPos, 1)`（CPU f64）、把 `center − camPos`（CPU f64）
 *    放进 UBO，着色器里投影全程算相机相对小量：`clip = viewProj' · (relCenter + pos + 摆动, 1)`。
 *    摆动沿风向 + 少量径向起伏：`sin(time·speed + phase + world.x·900) · swayAmp · uv.y · strength`
 *    （根部不动）——径向 `up = normalize(centerAbs + pos)` 与阵风空间相位都取**绝对**位置
 *    （方向 / 相位只需 f32 精度），不随相机移动而变。
 *
 * Effect 协议只给颜色目标、无深度附件：{@link WindSwayPass.setDepthSource} 接上
 * `viewer.scene.gbufferPass` 后片元读 GBuffer 深度（`textureLoad`）做手工遮挡——
 * 山脊 / 建筑后面的植株被剔除；没接来源则不做深度测试（全画）。
 *
 * 已知限制：alpha 混合无排序（无深度写入，植株之间不互相遮挡）；up 用地心径向
 * `normalize(rel)`（与着色器一致，30°N 处与大地法向差 ~0.17°）。
 *
 * ```ts
 * const plants = placeVegetation({ bounds, count: 50_000, seed: 7, clusterRadiusM: 60 });
 * const mesh = buildCrossQuads(plants, heightAt, { heightM: 6 });
 * const sway = new WindSwayPass(viewer.context, mesh);
 * sway.setDepthSource(viewer.scene.gbufferPass);
 * viewer.scene.effects.add(sway);
 * ```
 */

/** WGS84 半长轴（米）= `Camera.EARTH_SCALE`；归一化 ECEF 的单位换算。 */
export const EARTH_SEMI_MAJOR_M = 6378137.0;
/** 每度纬度平均长度（米）。 */
const M_PER_DEG_LAT = 111132.95;
/** 赤道处每度经度长度（米）。 */
const M_PER_DEG_LON_EQ = 111319.49;
const DEG = Math.PI / 180;
const TWO_PI = Math.PI * 2;

/** 三维向量（ECEF 或局部 ENU，按上下文）。 */
export type Vec3 = [number, number, number];

/**
 * 确定性 LCG（Numerical Recipes 常数，与示例页 `makeLcg` 同式）：
 * 返回 [0, 1) 浮点；同种子同序列。
 */
export function createLcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s >>> 8) / 16777216;
  };
}

/** 以 (lon, lat) 为原点的局部 ENU 单位正交基（归一化 ECEF 方向向量）。 */
export interface EnuFrame {
  lonDeg: number;
  latDeg: number;
  /** 东。 */
  east: Vec3;
  /** 北。 */
  north: Vec3;
  /** 大地法向（上）。 */
  up: Vec3;
}

/** 大地 ENU 基：east = (−sinλ, cosλ, 0)、north = (−sinφcosλ, −sinφsinλ, cosφ)、up = (cosφcosλ, cosφsinλ, sinφ)。 */
export function enuBasis(lonDeg: number, latDeg: number, out?: EnuFrame): EnuFrame {
  if (!Number.isFinite(lonDeg) || !Number.isFinite(latDeg)) {
    throw new RangeError(`enuBasis: 经纬度须为有限数，收到 (${lonDeg}, ${latDeg})`);
  }
  const lon = lonDeg * DEG;
  const lat = latDeg * DEG;
  const cl = Math.cos(lat);
  const sl = Math.sin(lat);
  const co = Math.cos(lon);
  const so = Math.sin(lon);
  const frame: EnuFrame = out ?? { lonDeg: 0, latDeg: 0, east: [0, 0, 0], north: [0, 0, 0], up: [0, 0, 0] };
  frame.lonDeg = lonDeg;
  frame.latDeg = latDeg;
  frame.east[0] = -so;        frame.east[1] = co;         frame.east[2] = 0;
  frame.north[0] = -sl * co;  frame.north[1] = -sl * so;  frame.north[2] = cl;
  frame.up[0] = cl * co;      frame.up[1] = cl * so;      frame.up[2] = sl;
  return frame;
}

/**
 * 局部 ENU（米，相对 (centerLon, centerLat) 的椭球面原点，`u` = 椭球高）→ 归一化 ECEF：
 * `ecefFromLonLatHeight(center, 0) + (east·e + north·n + up·u) / a`。f64 精度 ~1e-9 m。
 */
export function enuToEcefNormalized(
  centerLonDeg: number,
  centerLatDeg: number,
  e: number,
  n: number,
  u: number,
  out: Vec3 = [0, 0, 0],
): Vec3 {
  if (![e, n, u].every(Number.isFinite)) {
    throw new RangeError(`enuToEcefNormalized: 局部坐标须为有限数，收到 (${e}, ${n}, ${u})`);
  }
  ecefFromLonLatHeight(centerLonDeg, centerLatDeg, 0, out);
  const f = enuBasis(centerLonDeg, centerLatDeg);
  const k = 1 / EARTH_SEMI_MAJOR_M;
  out[0] += (f.east[0] * e + f.north[0] * n + f.up[0] * u) * k;
  out[1] += (f.east[1] * e + f.north[1] * n + f.up[1] * u) * k;
  out[2] += (f.east[2] * e + f.north[2] * n + f.up[2] * u) * k;
  return out;
}

// ── 1. 布点 ───────────────────────────────────────────────────────────────────

/** 经纬度矩形（度）。 */
export interface VegetationBounds {
  west: number;
  east: number;
  south: number;
  north: number;
}

/** 一株植被：位置 + 尺寸倍率 + 朝向（弧度，第一片 quad 的轴向自东逆时针）+ 物种序号 + 所属簇心序号（背景点 = −1）。 */
export interface VegetationPlant {
  lon: number;
  lat: number;
  scale: number;
  rotation: number;
  species: number;
  cluster: number;
}

export interface PlaceVegetationOptions {
  /** 布点范围（度），须 west < east、south < north。 */
  bounds: VegetationBounds;
  /** 株数（≥ 0 的整数）。 */
  count: number;
  /** 随机种子。缺省 1。 */
  seed?: number;
  /** 簇心泊松盘最小间距（米，> 0）。缺省 60。 */
  clusterRadiusM?: number;
  /** 簇内高斯散布标准差（米，≥ 0）。缺省 0.45 × clusterRadiusM。 */
  clusterSpreadM?: number;
  /** 背景泊松盘点占比（0–1）。缺省 0.15。 */
  uniformFraction?: number;
  /** 排除多边形（度）：内部不落点。 */
  exclusionPolys?: ReadonlyArray<readonly LonLatCoord[]>;
  /** 物种数（≥ 1），`species` 在 [0, speciesCount) 均匀抽取。缺省 3。 */
  speciesCount?: number;
}

function validateBounds(bounds: VegetationBounds): void {
  const { west, south, east, north } = bounds;
  if (![west, south, east, north].every(Number.isFinite)) {
    throw new RangeError(`placeVegetation: bounds 须为有限数，收到 ${JSON.stringify(bounds)}`);
  }
  if (west >= east || south >= north) {
    throw new RangeError(`placeVegetation: bounds 须 west < east 且 south < north，收到 ${JSON.stringify(bounds)}`);
  }
  if (west < -180 || east > 180 || south < -90 || north > 90) {
    throw new RangeError(`placeVegetation: bounds 超出经纬度范围，收到 ${JSON.stringify(bounds)}`);
  }
}

/**
 * Bridson (2007) 快速泊松盘采样：`[0, widthM] × [0, heightM]` 内两两间距 ≥ `radiusM`
 * 的点集（x, y 交错，米）。背景网格格距 r/√2，每个活跃点最多试 30 个候选。
 * 点数上限 2e6（防极端参数跑飞）。
 */
export function poissonDiskPoints(
  widthM: number,
  heightM: number,
  radiusM: number,
  rng: () => number,
  maxPoints = 2_000_000,
): Float64Array<ArrayBuffer> {
  if (!(widthM > 0) || !(heightM > 0) || !Number.isFinite(widthM) || !Number.isFinite(heightM)) {
    throw new RangeError(`poissonDiskPoints: 尺寸须为正有限数，收到 ${widthM} × ${heightM}`);
  }
  if (!(radiusM > 0) || !Number.isFinite(radiusM)) {
    throw new RangeError(`poissonDiskPoints: radiusM 须为正有限数，收到 ${radiusM}`);
  }
  const cell = radiusM * Math.SQRT1_2;
  const gw = Math.max(1, Math.ceil(widthM / cell));
  const gh = Math.max(1, Math.ceil(heightM / cell));
  const grid = new Int32Array(gw * gh).fill(-1);
  const xs: number[] = [];
  const ys: number[] = [];
  const active: number[] = [];
  const r2 = radiusM * radiusM;

  const cellIndex = (x: number, y: number): number => {
    const cx = Math.min(gw - 1, Math.max(0, Math.floor(x / cell)));
    const cy = Math.min(gh - 1, Math.max(0, Math.floor(y / cell)));
    return cy * gw + cx;
  };
  const fits = (x: number, y: number): boolean => {
    if (x < 0 || y < 0 || x >= widthM || y >= heightM) return false;
    const cx = Math.floor(x / cell);
    const cy = Math.floor(y / cell);
    for (let j = Math.max(0, cy - 2); j <= Math.min(gh - 1, cy + 2); j++) {
      for (let i = Math.max(0, cx - 2); i <= Math.min(gw - 1, cx + 2); i++) {
        const idx = grid[j * gw + i];
        if (idx < 0) continue;
        const dx = xs[idx] - x;
        const dy = ys[idx] - y;
        if (dx * dx + dy * dy < r2) return false;
      }
    }
    return true;
  };
  const add = (x: number, y: number): void => {
    const idx = xs.length;
    xs.push(x);
    ys.push(y);
    grid[cellIndex(x, y)] = idx;
    active.push(idx);
  };

  add(rng() * widthM, rng() * heightM);
  while (active.length > 0 && xs.length < maxPoints) {
    const ai = Math.floor(rng() * active.length);
    const idx = active[ai];
    let found = false;
    for (let k = 0; k < 30; k++) {
      const ang = rng() * TWO_PI;
      const rad = radiusM * (1 + rng());
      const x = xs[idx] + Math.cos(ang) * rad;
      const y = ys[idx] + Math.sin(ang) * rad;
      if (fits(x, y)) {
        add(x, y);
        found = true;
        break;
      }
    }
    if (!found) {
      active[ai] = active[active.length - 1];
      active.pop();
    }
  }
  const out = new Float64Array(new ArrayBuffer(xs.length * 2 * 8));
  for (let i = 0; i < xs.length; i++) {
    out[i * 2] = xs[i];
    out[i * 2 + 1] = ys[i];
  }
  return out;
}

/**
 * 簇采样布点：返回恰好 `count` 株（范围外 / 排除区内不落点）。
 * `cluster` = 所属簇心序号，背景点为 −1；`scale` ∈ [0.7, 1.3)、`rotation` ∈ [0, 2π)、
 * `species` 均匀分布。同种子同输出。
 */
export function placeVegetation(options: PlaceVegetationOptions): VegetationPlant[] {
  if (!options || !options.bounds) throw new TypeError('placeVegetation: 缺少 options.bounds');
  const { bounds, count } = options;
  validateBounds(bounds);
  if (!Number.isInteger(count) || count < 0) {
    throw new RangeError(`placeVegetation: count 须为 ≥ 0 的整数，收到 ${count}`);
  }
  const seed = options.seed ?? 1;
  if (!Number.isInteger(seed)) throw new RangeError(`placeVegetation: seed 须为整数，收到 ${seed}`);
  const clusterRadiusM = options.clusterRadiusM ?? 60;
  if (!(clusterRadiusM > 0) || !Number.isFinite(clusterRadiusM)) {
    throw new RangeError(`placeVegetation: clusterRadiusM 须为正有限数，收到 ${clusterRadiusM}`);
  }
  const spread = options.clusterSpreadM ?? clusterRadiusM * 0.45;
  if (!(spread >= 0) || !Number.isFinite(spread)) {
    throw new RangeError(`placeVegetation: clusterSpreadM 须为 ≥ 0 的有限数，收到 ${spread}`);
  }
  const uniformFraction = options.uniformFraction ?? 0.15;
  if (!(uniformFraction >= 0 && uniformFraction <= 1)) {
    throw new RangeError(`placeVegetation: uniformFraction 须在 [0, 1]，收到 ${uniformFraction}`);
  }
  const speciesCount = options.speciesCount ?? 3;
  if (!Number.isInteger(speciesCount) || speciesCount < 1) {
    throw new RangeError(`placeVegetation: speciesCount 须为 ≥ 1 的整数，收到 ${speciesCount}`);
  }
  const polys = options.exclusionPolys ?? [];
  const plants: VegetationPlant[] = [];
  if (count === 0) return plants;

  const latCenter = (bounds.south + bounds.north) / 2;
  const mPerDegLat = M_PER_DEG_LAT;
  const mPerDegLon = M_PER_DEG_LON_EQ * Math.cos(latCenter * DEG);
  const widthM = (bounds.east - bounds.west) * mPerDegLon;
  const heightM = (bounds.north - bounds.south) * mPerDegLat;
  const toLon = (x: number): number => bounds.west + x / mPerDegLon;
  const toLat = (y: number): number => bounds.south + y / mPerDegLat;
  const excluded = (x: number, y: number): boolean => {
    const lon = toLon(x);
    const lat = toLat(y);
    for (const poly of polys) {
      if (pointInPolygon2D(lon, lat, poly)) return true;
    }
    return false;
  };

  const rng = createLcg(seed);
  const nUniform = Math.round(count * uniformFraction);
  const nCluster = count - nUniform;

  // 簇心（泊松盘）→ 只留排除区外的
  let centersBuf: Float64Array<ArrayBuffer> | null = null;
  const safeCenters: number[] = [];
  if (nCluster > 0) {
    centersBuf = poissonDiskPoints(widthM, heightM, clusterRadiusM, rng);
    for (let c = 0; c < centersBuf.length / 2; c++) {
      if (!excluded(centersBuf[c * 2], centersBuf[c * 2 + 1])) safeCenters.push(c);
    }
    if (safeCenters.length === 0) {
      throw new RangeError('placeVegetation: 排除区覆盖了整个范围，没有可用的簇心');
    }
  }

  // 背景泊松盘：半径按「点数 ≈ 0.7 / r²」反推，只留排除区外的
  let bgBuf: Float64Array<ArrayBuffer> | null = null;
  let bgJitter = 0;
  const safeBg: number[] = [];
  if (nUniform > 0) {
    const rU = Math.max(1, Math.sqrt(0.7 * (widthM * heightM) / nUniform));
    bgBuf = poissonDiskPoints(widthM, heightM, rU, rng);
    bgJitter = rU * 0.3;
    for (let b = 0; b < bgBuf.length / 2; b++) {
      if (!excluded(bgBuf[b * 2], bgBuf[b * 2 + 1])) safeBg.push(b);
    }
  }

  // 标签（1 = 簇点，0 = 背景）Fisher–Yates 洗牌 → 两类交错、数量精确
  const labels = new Uint8Array(count);
  for (let i = 0; i < nCluster; i++) labels[i] = 1;
  for (let i = count - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = labels[i];
    labels[i] = labels[j];
    labels[j] = t;
  }

  let bgCursor = 0;
  for (let i = 0; i < count; i++) {
    let x = 0;
    let y = 0;
    let cluster = -1;
    if (labels[i] === 1 && centersBuf && safeCenters.length > 0) {
      cluster = safeCenters[Math.floor(rng() * safeCenters.length)];
      const cx = centersBuf[cluster * 2];
      const cy = centersBuf[cluster * 2 + 1];
      x = cx;
      y = cy;
      for (let attempt = 0; attempt < 16; attempt++) {
        // Box–Muller 高斯散布
        const u1 = Math.max(1e-12, rng());
        const u2 = rng();
        const rad = spread * Math.sqrt(-2 * Math.log(u1));
        const gx = cx + rad * Math.cos(TWO_PI * u2);
        const gy = cy + rad * Math.sin(TWO_PI * u2);
        if (gx < 0 || gy < 0 || gx >= widthM || gy >= heightM) continue;
        if (excluded(gx, gy)) continue;
        x = gx;
        y = gy;
        break;
      }
    } else if (labels[i] === 1) {
      throw new RangeError('placeVegetation: 排除区覆盖了整个范围，没有可用的簇心');
    } else {
      // 背景：循环取背景泊松盘点 + 抖动；都不行则退回安全簇心
      if (bgBuf && safeBg.length > 0) {
        const bi = safeBg[bgCursor % safeBg.length];
        bgCursor++;
        x = bgBuf[bi * 2];
        y = bgBuf[bi * 2 + 1];
        for (let attempt = 0; attempt < 8; attempt++) {
          const jx = x + (rng() - 0.5) * 2 * bgJitter;
          const jy = y + (rng() - 0.5) * 2 * bgJitter;
          if (jx < 0 || jy < 0 || jx >= widthM || jy >= heightM) continue;
          if (excluded(jx, jy)) continue;
          x = jx;
          y = jy;
          break;
        }
      } else if (centersBuf && safeCenters.length > 0) {
        cluster = safeCenters[Math.floor(rng() * safeCenters.length)];
        x = centersBuf[cluster * 2];
        y = centersBuf[cluster * 2 + 1];
        cluster = -1;
      } else {
        throw new RangeError('placeVegetation: 排除区覆盖了整个范围，背景点无处可放');
      }
    }
    plants.push({
      lon: toLon(x),
      lat: toLat(y),
      scale: 0.7 + 0.6 * rng(),
      rotation: rng() * TWO_PI,
      species: Math.min(speciesCount - 1, Math.floor(rng() * speciesCount)),
      cluster,
    });
  }
  return plants;
}

// ── 2. 交叉面片几何 ───────────────────────────────────────────────────────────

/** 每顶点浮点数：pos3 + params4 + color4。 */
export const VEG_FLOATS_PER_VERTEX = 11;
/** 每顶点字节数。 */
export const VEG_VERTEX_BYTES = VEG_FLOATS_PER_VERTEX * 4;
/** 每株顶点数（两片 quad × 4）。 */
export const VEG_VERTICES_PER_PLANT = 8;
/** 每株索引数（两片 quad × 2 三角 × 3）。 */
export const VEG_INDICES_PER_PLANT = 12;

/** 物种外观：根 / 尖色（线性 RGB）+ 相对基准尺寸的倍率。 */
export interface VegSpecies {
  base: Vec3;
  tip: Vec3;
  heightScale: number;
  widthScale: number;
}

/** 缺省三物种：乔木 / 灌木 / 草。 */
export const DEFAULT_VEG_PALETTE: readonly VegSpecies[] = [
  { base: [0.07, 0.30, 0.10], tip: [0.20, 0.56, 0.18], heightScale: 1.0, widthScale: 0.75 },
  { base: [0.20, 0.40, 0.12], tip: [0.46, 0.68, 0.25], heightScale: 0.5, widthScale: 1.0 },
  { base: [0.34, 0.42, 0.10], tip: [0.74, 0.74, 0.28], heightScale: 0.22, widthScale: 0.9 },
];

export interface BuildCrossQuadsOptions {
  /** 基准株高（米，> 0；物种 heightScale / 植株 scale 再乘上去）。缺省 6。 */
  heightM?: number;
  /** 基准 quad 宽度（米，> 0）。缺省 0.8 × heightM。 */
  widthM?: number;
  /** 物物种表（按 species 索引，越界取最后一个）。缺省 {@link DEFAULT_VEG_PALETTE}。 */
  palette?: ReadonlyArray<VegSpecies>;
  /** 根部离地抬高（米，≥ 0；避免根部与地表深度打架）。缺省 0.15。 */
  liftM?: number;
  /** 风强 1 时尖端摆幅（米，≥ 0；再乘物种 heightScale × 植株 scale）。缺省 0.12 × heightM。 */
  swayM?: number;
  /** 每株不透明度（0–1）。缺省 1。 */
  alpha?: number;
  /** 相位随机种子。缺省 1。 */
  seed?: number;
}

/** 交叉面片网格：交错顶点 + 索引，可直接喂给 {@link WindSwayPass}。 */
export interface CrossQuadsMesh {
  /**
   * `count × 8` 顶点，每顶点 11 float：`pos3 | params4(u, v, phase, swayAmp) | color4(rgb, a)`。
   * `pos` = 相对 {@link center} 的归一化 ECEF 偏移（f32，亚毫米）。
   */
  vertices: Float32Array<ArrayBuffer>;
  /** `count × 12` 个 uint32。 */
  indices: Uint32Array<ArrayBuffer>;
  /** 植株数。 */
  plantCount: number;
  /** 顶点数（= plantCount × 8）。 */
  vertexCount: number;
  /** 全部根部的质心（绝对归一化 ECEF，f64）——顶点相对它存储。 */
  center: Vec3;
}

/**
 * 每株两片正交 quad：轴向 = 地心径向 `up = normalize(root)`，两片分别沿
 * `rotation` 与 `rotation + 90°` 的水平方向，各宽 `widthM·widthScale·scale`、高
 * `heightM·heightScale·scale`。根 / 尖顶点颜色 = 物种 base / tip（片元里按 uv.y 插值
 * 即 base→tip 混合）。顶点位置 = 相对根部质心 `mesh.center` 的归一化 ECEF 偏移（f64
 * 相减后存 f32，量化亚毫米），{@link WindSwayPass} 据此走相机相对路径。非法入参抛错。
 */
export function buildCrossQuads(
  plants: ReadonlyArray<VegetationPlant>,
  heightAt: (lon: number, lat: number) => number,
  options?: BuildCrossQuadsOptions,
): CrossQuadsMesh {
  if (!Array.isArray(plants)) throw new TypeError('buildCrossQuads: plants 须为数组');
  if (typeof heightAt !== 'function') throw new TypeError('buildCrossQuads: 缺少 heightAt(lon, lat)');
  const heightM = options?.heightM ?? 6;
  if (!(heightM > 0) || !Number.isFinite(heightM)) {
    throw new RangeError(`buildCrossQuads: heightM 须为正有限数，收到 ${heightM}`);
  }
  const widthM = options?.widthM ?? heightM * 0.8;
  if (!(widthM > 0) || !Number.isFinite(widthM)) {
    throw new RangeError(`buildCrossQuads: widthM 须为正有限数，收到 ${widthM}`);
  }
  const liftM = options?.liftM ?? 0.15;
  if (!(liftM >= 0) || !Number.isFinite(liftM)) {
    throw new RangeError(`buildCrossQuads: liftM 须为 ≥ 0 的有限数，收到 ${liftM}`);
  }
  const swayM = options?.swayM ?? heightM * 0.12;
  if (!(swayM >= 0) || !Number.isFinite(swayM)) {
    throw new RangeError(`buildCrossQuads: swayM 须为 ≥ 0 的有限数，收到 ${swayM}`);
  }
  const alpha = options?.alpha ?? 1;
  if (!(alpha >= 0 && alpha <= 1)) {
    throw new RangeError(`buildCrossQuads: alpha 须在 [0, 1]，收到 ${alpha}`);
  }
  const palette = options?.palette ?? DEFAULT_VEG_PALETTE;
  if (palette.length === 0) throw new RangeError('buildCrossQuads: palette 不能为空');
  const seed = options?.seed ?? 1;
  if (!Number.isInteger(seed)) throw new RangeError(`buildCrossQuads: seed 须为整数，收到 ${seed}`);

  const count = plants.length;
  const vertices = new Float32Array(new ArrayBuffer(count * VEG_VERTICES_PER_PLANT * VEG_VERTEX_BYTES));
  const indices = new Uint32Array(new ArrayBuffer(count * VEG_INDICES_PER_PLANT * 4));
  const rng = createLcg(seed);
  const invR = 1 / EARTH_SEMI_MAJOR_M;
  const root: Vec3 = [0, 0, 0];
  const center: Vec3 = [0, 0, 0];
  // 第一遍：根部绝对位置（f64）+ 质心——heightAt 只在这里调一次
  const roots = new Float64Array(new ArrayBuffer(Math.max(1, count) * 3 * 8));
  for (let k = 0; k < count; k++) {
    const plant = plants[k];
    if (!plant || !Number.isFinite(plant.lon) || !Number.isFinite(plant.lat)) {
      throw new RangeError(`buildCrossQuads: plants[${k}] 经纬度非法`);
    }
    const ground = heightAt(plant.lon, plant.lat);
    if (!Number.isFinite(ground)) {
      throw new RangeError(`buildCrossQuads: heightAt(${plant.lon}, ${plant.lat}) 返回非有限数 ${ground}`);
    }
    ecefFromLonLatHeight(plant.lon, plant.lat, ground + liftM, root);
    roots[k * 3] = root[0];
    roots[k * 3 + 1] = root[1];
    roots[k * 3 + 2] = root[2];
    center[0] += root[0];
    center[1] += root[1];
    center[2] += root[2];
  }
  if (count > 0) {
    center[0] /= count;
    center[1] /= count;
    center[2] /= count;
  } else {
    ecefFromLonLatHeight(0, 0, 0, center);
  }

  // 第二遍：相对质心写顶点
  for (let k = 0; k < count; k++) {
    const plant = plants[k];
    const scale = plant.scale ?? 1;
    if (!(scale > 0) || !Number.isFinite(scale)) {
      throw new RangeError(`buildCrossQuads: plants[${k}].scale 须为正有限数，收到 ${scale}`);
    }
    const spIndex = Number.isInteger(plant.species) ? Math.min(palette.length - 1, Math.max(0, plant.species)) : 0;
    const sp = palette[spIndex];
    if (!sp || !sp.base || !sp.tip) throw new RangeError(`buildCrossQuads: palette[${spIndex}] 缺少 base / tip`);
    const rotation = Number.isFinite(plant.rotation) ? plant.rotation : 0;
    const hh = heightM * sp.heightScale * scale;
    const hw = 0.5 * widthM * sp.widthScale * scale;
    const swayAmp = (swayM * sp.heightScale * scale) * invR;
    const phase = rng() * TWO_PI;

    const rx = roots[k * 3], ry = roots[k * 3 + 1], rz = roots[k * 3 + 2];
    // 地心径向 up（与着色器 normalize(rel) 一致）；east = ẑ × up，极点退化时取 x 轴
    const rl = Math.hypot(rx, ry, rz) || 1;
    const ux = rx / rl, uy = ry / rl, uz = rz / rl;
    let ex = -uy, ey = ux; const ez = 0;
    const el = Math.hypot(ex, ey);
    if (el < 1e-9) { ex = 1; ey = 0; }
    else { ex /= el; ey /= el; }
    const nx = uy * ez - uz * ey, ny = uz * ex - ux * ez, nz = ux * ey - uy * ex;

    const cr = Math.cos(rotation), sr = Math.sin(rotation);
    // 两片 quad 的水平轴向
    const d1: Vec3 = [ex * cr + nx * sr, ey * cr + ny * sr, ez * cr + nz * sr];
    const d2: Vec3 = [nx * cr - ex * sr, ny * cr - ey * sr, nz * cr - ez * sr];
    const wN = hw * invR;
    const hN = hh * invR;
    const vBase = k * VEG_VERTICES_PER_PLANT;
    for (let q = 0; q < 2; q++) {
      const d = q === 0 ? d1 : d2;
      for (let c = 0; c < 4; c++) {
        const u = c & 1;          // 0 / 1
        const v = c >> 1;         // 0 根 / 1 尖
        const sx = (u === 0 ? -wN : wN);
        const sz = v * hN;
        const o = (vBase + q * 4 + c) * VEG_FLOATS_PER_VERTEX;
        vertices[o] = (rx - center[0]) + d[0] * sx + ux * sz;
        vertices[o + 1] = (ry - center[1]) + d[1] * sx + uy * sz;
        vertices[o + 2] = (rz - center[2]) + d[2] * sx + uz * sz;
        vertices[o + 3] = u;
        vertices[o + 4] = v;
        vertices[o + 5] = phase;
        vertices[o + 6] = swayAmp;
        const col = v === 0 ? sp.base : sp.tip;
        vertices[o + 7] = col[0];
        vertices[o + 8] = col[1];
        vertices[o + 9] = col[2];
        vertices[o + 10] = alpha;
      }
      const ib = (k * VEG_INDICES_PER_PLANT) + q * 6;
      const b = vBase + q * 4;
      indices[ib] = b; indices[ib + 1] = b + 1; indices[ib + 2] = b + 2;
      indices[ib + 3] = b + 2; indices[ib + 4] = b + 1; indices[ib + 5] = b + 3;
    }
  }
  return { vertices, indices, plantCount: count, vertexCount: count * VEG_VERTICES_PER_PLANT, center };
}

// ── 3. 风摆渲染 pass ──────────────────────────────────────────────────────────

/**
 * UBO 字节数：viewProj'(64) + windDir(16) + params(16) + colors(16) + relCenter(16) + centerAbs(16)。
 */
export const WIND_SWAY_UNIFORM_BYTES = 144;

/**
 * 风摆 WGSL。uniform 全 vec4 / mat4x4（两种 vec2 对齐规则下布局一致）。
 * 绑定：@0 uniform、@1 深度纹理（`texture_depth_2d`，`textureLoad` 手工遮挡）。
 *
 * 相机相对路径：`viewProj` 的平移列在 CPU 侧换成相机自身的裁剪坐标 `VP·(camPos, 1)`，
 * `relCenter = center − camPos`（都是 f64 算完再 f32）；着色器里
 * `clip = viewProj · (relCenter + pos + 摆动, 1)`——全程小量级运算，f32 不丢精度。
 * `centerAbs`（网格中心的绝对归一化 ECEF）只用于还原绝对位置 `centerAbs + pos`，供
 * 地心径向 up 与阵风空间相位使用——这两者只要方向 / f32 精度，且不得随相机移动而变
 * （若用相机相对量 `rel` 代替：up 会变成「相机 → 植株」方向，阵风相位会随飞行漂移）。
 */
export const WIND_SWAY_WGSL = /* wgsl */`
// WindSway：交叉面片植被，根部不动、尖端沿风向摆动；GBuffer 深度手工遮挡；相机相对坐标（relCenter + 相对顶点）
struct WindSwayUniforms {
  viewProj   : mat4x4<f32>,   // @0   camera.viewProjectionMatrix（列主序），平移列已换成 VP·(camPos, 1)
  windDir    : vec4<f32>,     // @64  xyz = 水平风向单位向量（ECEF），w = 风强（摆幅倍率）
  params     : vec4<f32>,     // @80  x = time, y = 角速度, z = 深度偏置(NDC), w = 是否深度测试
  colors     : vec4<f32>,     // @96  x = 根部 alpha, y = 尖部 alpha, z = 侧缘软化, w = 整体不透明度
  relCenter  : vec4<f32>,     // @112 网格中心相对相机的归一化 ECEF 偏移（xyz；w 未用）
  centerAbs  : vec4<f32>,     // @128 网格中心的绝对归一化 ECEF（xyz；w 未用）——只给 up 方向 / 阵风相位用
}

@group(0) @binding(0) var<uniform> sway : WindSwayUniforms;
@group(0) @binding(1) var depthTex : texture_depth_2d;

struct VegVertex {
  @location(0) pos    : vec3<f32>,   // 相对 mesh.center 的归一化 ECEF 偏移
  @location(1) params : vec4<f32>,   // u, v(0 根 → 1 尖), phase, swayAmp（归一化）
  @location(2) color  : vec4<f32>,   // rgb = 物种根/尖色，a = 植株不透明度
}

struct VegVsOut {
  @builtin(position) pos   : vec4<f32>,
  @location(0)       uv    : vec2<f32>,
  @location(1)       color : vec4<f32>,
}

@vertex
fn vs_main(v : VegVertex) -> VegVsOut {
  // 绝对位置（只给方向 / 相位用，f32 足够；不拿去投影——绝对量级下 f32 会量化掉风摆的米级位移）
  let worldPos = sway.centerAbs.xyz + v.pos;
  // 相机相对坐标（小量级，f32 精确）——投影走这条
  let rel = sway.relCenter.xyz + v.pos;
  // 地心径向 up（与 CPU 侧 buildCrossQuads 的 normalize(root) 同向）
  let up = normalize(worldPos);
  // 风摆：根部 (v = 0) 不动，尖端 (v = 1) 幅度最大；沿风向 + 少量径向起伏 + 高频颤动
  // 阵风的空间相位取绝对 world.x（随相机移动不漂移）
  let wave = sin(sway.params.x * sway.params.y + v.params.z + worldPos.x * 900.0);
  let flutter = 0.35 * sin(sway.params.x * 4.3 + v.params.z * 1.7);
  let amp = v.params.w * v.params.y * sway.windDir.w;
  let p = rel + (sway.windDir.xyz + up * 0.35) * (wave + flutter) * amp;
  var out : VegVsOut;
  out.pos = sway.viewProj * vec4<f32>(p, 1.0);
  out.uv = v.params.xy;
  out.color = v.color;
  return out;
}

@fragment
fn fs_main(in : VegVsOut) -> @location(0) vec4<f32> {
  if (sway.params.w > 0.5) {
    // Effect 协议无深度附件：读 GBuffer 深度做手工遮挡（山脊 / 建筑后面的植株剔除）
    let sceneZ = textureLoad(depthTex, vec2<i32>(in.pos.xy), 0);
    if (in.pos.z > sceneZ + sway.params.z) { discard; }
  }
  let side = 1.0 - abs(in.uv.x - 0.5) * 2.0;
  let edge = smoothstep(0.0, max(sway.colors.z, 1e-4), side);
  let alpha = in.color.a * mix(sway.colors.x, sway.colors.y, in.uv.y) * edge * sway.colors.w;
  if (alpha < 0.004) { discard; }
  return vec4<f32>(in.color.rgb, alpha);
}
`;

/** 可提供 GBuffer 深度视图的最小结构（`GBufferPass` 满足它）。 */
export interface DepthTextureSource {
  readonly textures: {
    readonly depthView: GPUTextureView | null;
  };
}

export interface WindSwayOptions {
  /** 风向（ECEF 水平单位向量，构造时归一化）。缺省正东 [1, 0, 0]。 */
  windDir?: Vec3;
  /** 风强（摆幅倍率，≥ 0）。缺省 1。 */
  windStrength?: number;
  /** 摆动角速度（rad/s，> 0）。缺省 1.7。 */
  windSpeed?: number;
  /** 根部 alpha（0–1）。缺省 0.95。 */
  rootAlpha?: number;
  /** 尖部 alpha（0–1）。缺省 0.3。 */
  tipAlpha?: number;
  /** 侧缘软化宽度（0–1，0 = 硬边）。缺省 0.35。 */
  sideSoftness?: number;
  /** 整体不透明度（0–1）。缺省 1。 */
  opacity?: number;
  /** 深度偏置（NDC，≥ 0；吸收 f32 深度量化 + RTC 路径差异）。缺省 2e-7（≈ 3 ULP @ z→1）。 */
  depthBiasNdc?: number;
  /** 是否做深度测试（有来源时）。缺省 true。 */
  depthTest?: boolean;
}

function finiteOr(v: number | undefined, fallback: number): number {
  return v !== undefined && Number.isFinite(v) ? v : fallback;
}

export class WindSwayPass implements IPass, TargetFormatAware {
  readonly label = 'WindSwayPass';
  show = true;

  /** 风向（ECEF 水平单位向量）。 */
  windDir: Vec3;
  /** 风强（摆幅倍率）。 */
  windStrength: number;
  /** 摆动角速度（rad/s）。 */
  windSpeed: number;
  /** 根部 alpha。 */
  rootAlpha: number;
  /** 尖部 alpha。 */
  tipAlpha: number;
  /** 侧缘软化宽度。 */
  sideSoftness: number;
  /** 整体不透明度。 */
  opacity: number;
  /** 深度偏置（NDC）。 */
  depthBiasNdc: number;
  /** 是否做深度测试（需先 {@link setDepthSource}）。 */
  depthTest: boolean;

  private readonly _context: Context | null;
  private _camera: Camera | null = null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private readonly _mesh: CrossQuadsMesh;
  private _plantCount: number;
  private _depthSource: DepthTextureSource | null = null;

  private _vertexBuffer: GPUBuffer | null = null;
  private _indexBuffer: GPUBuffer | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _uniformData = new Float32Array(new ArrayBuffer(WIND_SWAY_UNIFORM_BYTES));
  private _placeholderDepth: GPUTexture | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _placeholderBindGroup: GPUBindGroup | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  /** 带真实深度视图的 bind group 缓存（只被 _syncBindGroup 写；占位组走 _placeholderBindGroup，互不覆盖）。 */
  private _depthBindGroup: GPUBindGroup | null = null;
  private _lastDepthView: GPUTextureView | null = null;
  private _destroyed = false;

  constructor(context: Context | null, mesh: CrossQuadsMesh, options?: WindSwayOptions) {
    this._context = context;
    if (context?.preferredFormat) this._targetFormat = context.preferredFormat;
    if (!mesh || !mesh.vertices || !mesh.indices) throw new TypeError('WindSwayPass: 缺少网格');
    this._mesh = mesh;
    this._plantCount = mesh.plantCount;
    const dir = options?.windDir ?? [1, 0, 0];
    if (dir.length !== 3 || !dir.every(Number.isFinite) || Math.hypot(dir[0], dir[1], dir[2]) < 1e-12) {
      throw new RangeError(`WindSwayPass: windDir 须为非零有限向量，收到 ${JSON.stringify(dir)}`);
    }
    this.windDir = normalizedCopy(dir);
    this.windStrength = finiteOr(options?.windStrength, 1);
    this.windSpeed = finiteOr(options?.windSpeed, 1.7);
    this.rootAlpha = finiteOr(options?.rootAlpha, 0.95);
    this.tipAlpha = finiteOr(options?.tipAlpha, 0.3);
    this.sideSoftness = finiteOr(options?.sideSoftness, 0.35);
    this.opacity = finiteOr(options?.opacity, 1);
    this.depthBiasNdc = finiteOr(options?.depthBiasNdc, 2e-7);
    this.depthTest = options?.depthTest ?? true;
    this._validate();
  }

  private _validate(): void {
    const bad = (name: string, v: number, min: number, max: number): void => {
      if (!Number.isFinite(v) || v < min || v > max) {
        throw new RangeError(`WindSwayPass: ${name} 须在 [${min}, ${max}]，收到 ${v}`);
      }
    };
    bad('windStrength', this.windStrength, 0, 64);
    bad('windSpeed', this.windSpeed, 1e-3, 64);
    bad('rootAlpha', this.rootAlpha, 0, 1);
    bad('tipAlpha', this.tipAlpha, 0, 1);
    bad('sideSoftness', this.sideSoftness, 0, 1);
    bad('opacity', this.opacity, 0, 1);
    bad('depthBiasNdc', this.depthBiasNdc, 0, 1e-3);
  }

  /** 网格总株数。 */
  get plantCount(): number {
    return this._mesh.plantCount;
  }

  /** 当前绘制的株数（0 – 总数）。 */
  get drawnPlantCount(): number {
    return this._plantCount;
  }

  /** 顶点缓冲字节数。 */
  get vertexBytes(): number {
    return this._mesh.vertices.byteLength;
  }

  /** 网格（只读引用）。 */
  get mesh(): Readonly<CrossQuadsMesh> {
    return this._mesh;
  }

  /** 设置绘制的株数（取网格前 n 株；非法值抛错不改状态）。 */
  setPlantCount(n: number): void {
    if (!Number.isInteger(n) || n < 0 || n > this._mesh.plantCount) {
      throw new RangeError(`WindSwayPass.setPlantCount: n 须为 [0, ${this._mesh.plantCount}] 内的整数，收到 ${n}`);
    }
    this._plantCount = n;
  }

  /** 风向（ECEF 水平单位向量；零向量抛错不改状态）。 */
  setWindDir(dir: Vec3): void {
    if (!dir || dir.length !== 3 || !dir.every(Number.isFinite) || Math.hypot(dir[0], dir[1], dir[2]) < 1e-12) {
      throw new RangeError(`WindSwayPass.setWindDir: 须为非零有限向量，收到 ${JSON.stringify(dir)}`);
    }
    this.windDir = normalizedCopy(dir);
  }

  /** 按罗盘方位设风向（0 = 北、90 = 东，顺时针）：`north·cos + east·sin` 在 (lon, lat) 处的 ECEF 向量。 */
  setWindAzimuth(lonDeg: number, latDeg: number, azimuthDeg: number): void {
    if (!Number.isFinite(azimuthDeg)) throw new RangeError(`WindSwayPass.setWindAzimuth: 方位须为有限数，收到 ${azimuthDeg}`);
    const f = enuBasis(lonDeg, latDeg);
    const a = azimuthDeg * DEG;
    const c = Math.cos(a);
    const s = Math.sin(a);
    this.windDir = normalizedCopy([
      f.north[0] * c + f.east[0] * s,
      f.north[1] * c + f.east[1] * s,
      f.north[2] * c + f.east[2] * s,
    ]);
  }

  /**
   * 深度来源（通常是 `viewer.scene.gbufferPass`）：惰性每帧取 `textures.depthView`，
   * 视图身份变化（resize 重建 GBuffer）才重建 bind group；`null` = 摘除（不做深度测试）。
   */
  setDepthSource(source: DepthTextureSource | null): void {
    this._depthSource = source;
  }

  /** 当前是否接了可用的深度视图。 */
  get hasDepthSource(): boolean {
    return this._resolveDepthView() !== null;
  }

  /** IPass 可选协议：Scene 在 execute 前注入相机（viewProj 每帧重传）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** TargetFormatAware：目标格式变更 → 只重建管线。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  /** 幂等初始化（VBO / IBO / UBO / 占位 / BGL / bind group / 管线）。 */
  prepare(): void {
    if (this._destroyed) return;
    this._prepare();
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed || !this.show || this._plantCount === 0) return;
    this._prepare();
    const ctx = this._context;
    const pipeline = this._pipeline;
    const vertexBuffer = this._vertexBuffer;
    const indexBuffer = this._indexBuffer;
    const uniformBuffer = this._uniformBuffer;
    if (!ctx || !pipeline || !vertexBuffer || !indexBuffer || !uniformBuffer) return;
    // 无相机 = 无投影矩阵，画出来没有意义
    if (!this._camera) return;

    const depthView = this.depthTest ? this._resolveDepthView() : null;
    // 每帧二选一：真实深度组（按视图身份缓存）或 1×1 占位组。占位组**不能**写进 _depthBindGroup
    // 的缓存槽——否则 depthTest 关→开（视图身份不变）时 _syncBindGroup 会直接复用占位组，
    // 着色器拿占位深度做 textureLoad 比对 → 片元全 discard、植被静默消失（2026-12-05 独立检查实证）。
    const depthGroup = depthView ? this._syncBindGroup(ctx.device, depthView) : null;
    this._bindGroup = depthGroup ?? this._placeholderBindGroup;

    const d = this._uniformData;
    // viewProj' @0：前三列照抄；平移列换成相机自身的裁剪坐标 VP·(camPos, 1)（f64 算），
    // 着色器对 (relCenter + pos) 用 w = 1 乘它 = VP·(world, 1)，但全程小量级。
    const m = this._camera.viewProjectionMatrix.values;
    const cp = this._camera.position;
    for (let i = 0; i < 12; i++) d[i] = m[i];
    for (let i = 0; i < 4; i++) {
      d[i + 12] = m[i] * cp.x + m[i + 4] * cp.y + m[i + 8] * cp.z + m[i + 12];
    }
    d[16] = this.windDir[0];                               // windDir @64
    d[17] = this.windDir[1];
    d[18] = this.windDir[2];
    d[19] = this.windStrength;
    d[20] = Number.isFinite(time) ? time : 0;              // params @80
    d[21] = this.windSpeed;
    d[22] = this.depthBiasNdc;
    d[23] = depthView ? 1 : 0;
    d[24] = this.rootAlpha;                                // colors @96
    d[25] = this.tipAlpha;
    d[26] = this.sideSoftness;
    d[27] = this.opacity;
    const c = this._mesh.center;                           // relCenter @112（f64 相减再 f32）
    d[28] = c[0] - cp.x;
    d[29] = c[1] - cp.y;
    d[30] = c[2] - cp.z;
    d[31] = 0;
    d[32] = c[0];                                          // centerAbs @128（绝对，f32）
    d[33] = c[1];
    d[34] = c[2];
    d[35] = 0;
    ctx.device.queue.writeBuffer(uniformBuffer, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target,        // 叠加在已合成的场景之上
        loadOp: 'load',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    pass.drawIndexed(this._plantCount * VEG_INDICES_PER_PLANT);
    pass.end();
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._vertexBuffer?.destroy();
    this._indexBuffer?.destroy();
    this._uniformBuffer?.destroy();
    this._placeholderDepth?.destroy();
    this._vertexBuffer = null;
    this._indexBuffer = null;
    this._uniformBuffer = null;
    this._placeholderDepth = null;
    this._bgl = null;
    this._bindGroup = null;
    this._depthBindGroup = null;
    this._placeholderBindGroup = null;
    this._pipeline = null;
    this._lastDepthView = null;
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  private _resolveDepthView(): GPUTextureView | null {
    const src = this._depthSource;
    if (!src) return null;
    const t = src.textures;
    const view = t ? t.depthView : null;
    return view ?? null;
  }

  private _syncBindGroup(device: GPUDevice, depthView: GPUTextureView): GPUBindGroup | null {
    if (!this._bgl || !this._uniformBuffer) return null;
    if (this._depthBindGroup && depthView === this._lastDepthView) return this._depthBindGroup;
    this._depthBindGroup = device.createBindGroup({
      label: 'WindSwayPass.BindGroup',
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: depthView },
      ],
    });
    this._lastDepthView = depthView;
    return this._depthBindGroup;
  }

  private _prepare(): void {
    const ctx = this._context;
    if (!ctx) return;
    const device = ctx.device;
    if (!this._vertexBuffer) {
      const vb = device.createBuffer({
        label: 'WindSwayPass.Vertices',
        size: this._mesh.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(vb, 0, this._mesh.vertices);
      this._vertexBuffer = vb;
    }
    if (!this._indexBuffer) {
      const ib = device.createBuffer({
        label: 'WindSwayPass.Indices',
        size: this._mesh.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(ib, 0, this._mesh.indices);
      this._indexBuffer = ib;
    }
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'WindSwayPass.Uniforms',
        size: WIND_SWAY_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._placeholderDepth) {
      // 深度绑定（sampleType 'depth'）只接受深度格式；占位只在无来源时挂着、从不被采样
      this._placeholderDepth = device.createTexture({
        label: 'WindSwayPass.PlaceholderDepth',
        size: [1, 1, 1],
        format: 'depth32float',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
    }
    if (!this._bgl) {
      const FRAG = GPUShaderStage.FRAGMENT;
      this._bgl = device.createBindGroupLayout({
        label: 'WindSwayPass.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | FRAG, buffer: { type: 'uniform' } },
          { binding: 1, visibility: FRAG, texture: { sampleType: 'depth' } },
        ],
      });
    }
    if (!this._placeholderBindGroup && this._bgl && this._uniformBuffer && this._placeholderDepth) {
      this._placeholderBindGroup = device.createBindGroup({
        label: 'WindSwayPass.PlaceholderBindGroup',
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: this._uniformBuffer } },
          { binding: 1, resource: this._placeholderDepth.createView({ label: 'WindSwayPass.PlaceholderDepthView' }) },
        ],
      });
    }
    if (!this._pipeline && this._bgl) {
      const module = device.createShaderModule({ code: WIND_SWAY_WGSL, label: 'WindSwayPass.Module' });
      this._pipeline = device.createRenderPipeline({
        label: 'WindSwayPass.Pipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: {
          module,
          entryPoint: 'vs_main',
          buffers: [{
            arrayStride: VEG_VERTEX_BYTES,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },   // pos
              { shaderLocation: 1, offset: 12, format: 'float32x4' },  // params
              { shaderLocation: 2, offset: 28, format: 'float32x4' },  // color
            ],
          }],
        },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{
            format: this._targetFormat,
            // alpha 混合（着色器输出非预乘）
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    }
  }
}

function normalizedCopy(v: Vec3): Vec3 {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

export default WindSwayPass;
