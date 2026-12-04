/**
 * SyntheticTerrainProvider —— 完全离线的合成地形源。
 *
 * 由一个确定性的高程函数 `(lonDeg, latDeg) => 米` 按需生成每块瓦片的
 * {@link TerrainMeshData}：无网络、无解码、无状态，同一条目两次请求的结果逐字节相同
 * （适合单测与「不依赖外网地形服务」的示例）。切片方案固定为 Web Mercator
 * （slippy XYZ，北起），与影像瓦片 1:1 对齐、走 TerrainLayer 的多纹理披覆主路径。
 *
 * 网格布局与 LERC / Terrarium 的规则网格一致（地表复用
 * `triangulateHeightGrid`）：顶点 `index = r·grid + c`，r 为行（0 行 = 北边）、c 为列，
 * 带 `heightGrid` 供 TerrainLayer 的采样快路径直查所在格。裙边（缺省开）沿用
 * quantized-mesh 解码器的布局：贴边地表顶点各配一个沿径向下压的副本，追加在地表
 * 顶点之后，`skirtVertexStart` 指向第一个裙边顶点。
 *
 * 内置高程场：{@link syntheticMountainDem}（双峰山地，缺省）、{@link syntheticValleyDem}
 * （蜿蜒河谷）、{@link syntheticPlateauDem}（梯田台地）。三者都定义在全球任意
 * 经纬度上——相机飞到哪里都有地形。
 */

import {
  MIN_SKIRT_DEPTH,
  webmercatorTileBounds,
  type TerrainMeshData,
  type TerrainProvider,
} from './TerrainProvider';
import { triangulateHeightGrid } from './TerrariumProvider';

/** 合成高程函数：经纬度（度）→ 高程（米）。必须是确定性的纯函数。 */
export type SyntheticDemFunction = (lonDeg: number, latDeg: number) => number;

/** {@link SyntheticTerrainProvider} 的构造选项（全部可选）。 */
export interface SyntheticTerrainProviderOptions {
  /** 高程函数。缺省 {@link syntheticMountainDem}。 */
  heightFunction?: SyntheticDemFunction;
  /**
   * 每瓦格网边长的顶点数，整数 ∈ [2, 513]。缺省 65（与 quantized-mesh 的 65×65
   * 格网、TerrainLayer 的缺省 texel 尺寸一致）。同时作为 `tileSampleCount`。
   */
  gridSize?: number;
  /** 最高层级，整数 ∈ [0, 22]。缺省 16（z16 瓦片约 0.6 km 宽，65 格点 ≈ 9.5 m 格距）。 */
  maximumLevel?: number;
  /** 是否生成裙边（防止 LOD 边界露缝的竖直墙）。缺省 `true`。 */
  skirts?: boolean;
}

/** WGS84 长半轴（米），与 `TerrainProvider.ecefFromLonLatHeight` 同值。 */
const WGS84_SEMI_MAJOR_M = 6378137.0;

const DEFAULT_GRID_SIZE = 65;
const DEFAULT_MAXIMUM_LEVEL = 16;
const MAX_GRID_SIZE = 513;
const MAX_LEVEL = 22;

// ── 高程场 ───────────────────────────────────────────────────────────────────

/** 二维整数格点的确定性哈希 → [0, 1)（同一进程内逐位可复现）。 */
function hash2(ix: number, iy: number): number {
  const s = Math.sin(ix * 127.1 + iy * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

/**
 * 平滑值噪声：格点上的哈希值做 smoothstep 双线性插值，C¹ 连续，输出约 [−1, 1]。
 * `wavelengthDeg` 是一个噪声格的宽度（度），`seed` 选取不同的哈希格点偏移。
 */
function valueNoise(lonDeg: number, latDeg: number, wavelengthDeg: number, seed: number): number {
  const fx = lonDeg / wavelengthDeg;
  const fy = latDeg / wavelengthDeg;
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

/** 各向异性高斯山包：`amp · exp(−(Δlon²/σlon² + Δlat²/σlat²)/2)`，中心处取 `amp`。 */
function bump(
  lonDeg: number,
  latDeg: number,
  lon0: number,
  lat0: number,
  amp: number,
  sigmaLon: number,
  sigmaLat: number
): number {
  const dx = (lonDeg - lon0) / sigmaLon;
  const dy = (latDeg - lat0) / sigmaLat;
  return amp * Math.exp(-(dx * dx + dy * dy) / 2);
}

/** smoothstep 阶跃：`x ≤ 0` → 0，`x ≥ 1` → 1，中间平滑。 */
function smoothstep01(x: number): number {
  const t = Math.min(1, Math.max(0, x));
  return t * t * (3 - 2 * t);
}

/**
 * 双峰山地（示例 105 的演示场，中心约 114.31°E / 30.55°N，武汉市区东南一带）：
 * 远景是三层波长的缓丘（任何经纬度都有定义），其上叠两座高斯山峰与一处鞍部隆起。
 * 高程约 50–1000 m。
 */
export function syntheticMountainDem(lonDeg: number, latDeg: number): number {
  let h = 200
    + 90 * valueNoise(lonDeg, latDeg, 0.35, 1)
    + 45 * valueNoise(lonDeg, latDeg, 0.09, 2)
    + 18 * valueNoise(lonDeg, latDeg, 0.022, 3);
  // 西峰（落在示例开挖区的西北臂里，开挖时会削峰成坑）
  h += bump(lonDeg, latDeg, 114.302, 30.558, 640, 0.0165, 0.0145);
  // 东峰
  h += bump(lonDeg, latDeg, 114.333, 30.540, 470, 0.0190, 0.0165);
  // 两峰之间的鞍部隆起
  h += bump(lonDeg, latDeg, 114.316, 30.537, 150, 0.0240, 0.0200);
  return h;
}

/**
 * 蜿蜒河谷：一条沿经度方向正弦摆动的 V 形谷（谷底约 150 m），两侧山坡升到
 * 约 700 m，叠细碎起伏。适合等高线与坡向演示。
 */
export function syntheticValleyDem(lonDeg: number, latDeg: number): number {
  const centreLat = 30.54 + 0.012 * Math.sin(((lonDeg - 114.31) * Math.PI * 2) / 0.08);
  const dist = Math.abs(latDeg - centreLat);
  let h = 150 + 550 * smoothstep01(dist / 0.03);
  h += 40 * valueNoise(lonDeg, latDeg, 0.05, 4);
  h += 12 * valueNoise(lonDeg, latDeg, 0.012, 5);
  return h;
}

/**
 * 梯田台地：把有界的缓坡起伏按 60 m 一档取整，得到一圈圈平顶台地与陡坎（全球
 * 60–660 m）——等高线在每级坎上密集成束，压平 / 开挖的边缘与台地边缘平行时对比清楚。
 */
export function syntheticPlateauDem(lonDeg: number, latDeg: number): number {
  const raw = 330
    + 170 * Math.sin((latDeg - 30.5) * 60)
    + 90 * Math.sin((lonDeg - 114.31) * 80)
    + 50 * valueNoise(lonDeg, latDeg, 0.06, 6)
    + 20 * valueNoise(lonDeg, latDeg, 0.015, 7);
  return 60 * Math.max(1, Math.floor(raw / 60));
}

// ── 瓦片生成 ─────────────────────────────────────────────────────────────────

/**
 * 由高程函数生成一块 Web Mercator 瓦片的地形网格（纯函数、确定性）。
 *
 * 地表部分直接交给 {@link triangulateHeightGrid}（顶点 / 三角形排布、`heightGrid`
 * 与 LERC / Terrarium 一致）；`withSkirts` 为真时追加裙边：贴边的地表顶点各配一个
 * 沿地心径向下压 `max(400, 最高 − 最低)` 米的副本（与 quantized-mesh 解码器同布局、
 * 同裙深规则、同三角形绕序——裙墙面朝瓦片内侧，从瓦片一侧看得到）。
 * 高程函数返回非有限值的顶点按 0 m 处理（不让 NaN 进位置缓冲）。
 *
 * @param heightFunction 高程函数（度 → 米）
 * @param z 层级；`x` 列；`y` 行（XYZ，北起）
 * @param gridSize 格网边长顶点数（≥ 2）
 * @param withSkirts 是否生成裙边
 */
export function buildSyntheticTile(
  heightFunction: SyntheticDemFunction,
  z: number,
  x: number,
  y: number,
  gridSize: number,
  withSkirts: boolean
): TerrainMeshData {
  if (typeof heightFunction !== 'function') {
    throw new TypeError('buildSyntheticTile: heightFunction 必须是函数');
  }
  if (!Number.isInteger(z) || z < 0 || z > MAX_LEVEL) {
    throw new RangeError(`buildSyntheticTile: z 必须是 [0, ${MAX_LEVEL}] 内的整数，收到 ${z}`);
  }
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= 2 ** z || y >= 2 ** z) {
    throw new RangeError(`buildSyntheticTile: 瓦片坐标越界 (z=${z}, x=${x}, y=${y})`);
  }
  const g = gridSize;
  if (!Number.isInteger(g) || g < 2 || g > MAX_GRID_SIZE) {
    throw new RangeError(`buildSyntheticTile: gridSize 必须是 [2, ${MAX_GRID_SIZE}] 内的整数，收到 ${g}`);
  }
  const bounds = webmercatorTileBounds(z, x, y);
  const heights = new Float32Array(g * g);
  for (let r = 0; r < g; r++) {
    // 行 0 = 北边（与 triangulateHeightGrid / 影像 UV 约定一致）
    const lat = bounds.north + (bounds.south - bounds.north) * (r / (g - 1));
    for (let c = 0; c < g; c++) {
      const lon = bounds.west + (bounds.east - bounds.west) * (c / (g - 1));
      const h = heightFunction(lon, lat);
      heights[r * g + c] = Number.isFinite(h) ? h : 0;
    }
  }
  const base = triangulateHeightGrid(heights, g, z, x, y);
  if (!withSkirts) return base;

  // 贴边地表顶点各配一个裙边副本，按地表下标升序追加（解码器同款）；
  // skirtOf[v] = 副本的绝对下标，-1 = 该顶点不贴边。
  const rimCount = g * g;
  const skirtOf = new Int32Array(rimCount).fill(-1);
  let edgeCount = 0;
  for (let v = 0; v < rimCount; v++) {
    const r = Math.floor(v / g);
    const c = v % g;
    if (r === 0 || r === g - 1 || c === 0 || c === g - 1) skirtOf[v] = rimCount + edgeCount++;
  }
  const positions = new Float32Array((rimCount + edgeCount) * 3);
  positions.set(base.positions, 0);
  const skirtDepth = Math.max(MIN_SKIRT_DEPTH, base.maxHeight - base.minHeight);
  const skirtScale = 1.0 - skirtDepth / WGS84_SEMI_MAJOR_M;
  for (let v = 0; v < rimCount; v++) {
    const s = skirtOf[v];
    if (s < 0) continue;
    const o = s * 3;
    const p = v * 3;
    positions[o] = base.positions[p] * skirtScale;
    positions[o + 1] = base.positions[p + 1] * skirtScale;
    positions[o + 2] = base.positions[p + 2] * skirtScale;
  }

  // 裙边三角形：四条边各按「另一坐标升序」串起相邻的贴边顶点（西 / 东边南 → 北，
  // 南 / 北边西 → 东），每对 (a, b) 出两个三角形 (a, sa, b) (b, sa, sb)。
  const skirtTriangles: number[] = [];
  const emitSkirtQuad = (a: number, b: number): void => {
    const sa = skirtOf[a];
    const sb = skirtOf[b];
    skirtTriangles.push(a, sa, b, b, sa, sb);
  };
  for (let r = g - 1; r >= 1; r--) {
    emitSkirtQuad(r * g, (r - 1) * g);                    // west
    emitSkirtQuad(r * g + g - 1, (r - 1) * g + g - 1);    // east
  }
  const south = (g - 1) * g;
  for (let c = 0; c + 1 < g; c++) {
    emitSkirtQuad(south + c, south + c + 1);              // south
    emitSkirtQuad(c, c + 1);                              // north
  }

  const indices = new Uint32Array(base.indices.length + skirtTriangles.length);
  indices.set(base.indices, 0);
  indices.set(skirtTriangles, base.indices.length);

  return {
    positions,
    indices,
    minHeight: base.minHeight,
    maxHeight: base.maxHeight,
    center: base.center,
    skirtVertexStart: rimCount,
    heightGrid: base.heightGrid,
  };
}

// ── Provider ─────────────────────────────────────────────────────────────────

/**
 * 离线合成地形 provider：实现完整 {@link TerrainProvider} 接口，`requestTileGeometry`
 * 同步生成后以已解决的 Promise 返回；`null` 只在越界 / 超层 / 已销毁时出现。
 */
export class SyntheticTerrainProvider implements TerrainProvider {
  readonly ready = true;
  readonly tilingScheme = 'webmercator' as const;
  readonly maximumLevel: number;
  /** 每瓦一维采样数（= 格网边长顶点数），SSE 公式的 texel 尺寸分母。 */
  readonly tileSampleCount: number;
  /** 本 provider 使用的高程函数（只读，供示例页 / 测试直接取原始高程）。 */
  readonly heightFunction: SyntheticDemFunction;
  /** 是否生成裙边。 */
  readonly skirts: boolean;

  private _destroyed = false;

  constructor(options: SyntheticTerrainProviderOptions = {}) {
    if (options === null || typeof options !== 'object') {
      throw new TypeError('SyntheticTerrainProvider: options 必须是对象');
    }
    const fn = options.heightFunction ?? syntheticMountainDem;
    if (typeof fn !== 'function') {
      throw new TypeError('SyntheticTerrainProvider: heightFunction 必须是函数');
    }
    const gridSize = options.gridSize ?? DEFAULT_GRID_SIZE;
    if (!Number.isInteger(gridSize) || gridSize < 2 || gridSize > MAX_GRID_SIZE) {
      throw new RangeError(
        `SyntheticTerrainProvider: gridSize 必须是 [2, ${MAX_GRID_SIZE}] 内的整数，收到 ${gridSize}`
      );
    }
    const maximumLevel = options.maximumLevel ?? DEFAULT_MAXIMUM_LEVEL;
    if (!Number.isInteger(maximumLevel) || maximumLevel < 0 || maximumLevel > MAX_LEVEL) {
      throw new RangeError(
        `SyntheticTerrainProvider: maximumLevel 必须是 [0, ${MAX_LEVEL}] 内的整数，收到 ${maximumLevel}`
      );
    }
    this.heightFunction = fn;
    this.tileSampleCount = gridSize;
    this.maximumLevel = maximumLevel;
    this.skirts = options.skirts ?? true;
  }

  /** 每瓦格网边长顶点数（= `tileSampleCount`）。 */
  get gridSize(): number {
    return this.tileSampleCount;
  }

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    if (this._destroyed) return false;
    if (!Number.isInteger(z) || z < 0 || z > this.maximumLevel) return false;
    if (!Number.isInteger(x) || !Number.isInteger(y)) return false;
    const n = 2 ** z;
    return x >= 0 && x < n && y >= 0 && y < n;
  }

  requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    if (!this.getTileDataAvailable(z, x, y)) return Promise.resolve(null);
    const mesh = buildSyntheticTile(this.heightFunction, z, x, y, this.tileSampleCount, this.skirts);
    return Promise.resolve(mesh);
  }

  /** 标记销毁：之后的请求一律 `null`。无网络 / 无需释放的资源，幂等。 */
  destroy(): void {
    this._destroyed = true;
  }
}
