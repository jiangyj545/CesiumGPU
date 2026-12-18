/**
 * TerrainProvider - Source of terrain (DEM) tiles.
 *
 * Parallel system to the imagery pipeline: terrain tiles decode into
 * triangulated meshes (normalised ECEF positions) instead of textures.
 * Wave2's TerrainLayer / sampleHeight consume this interface.
 *
 * Radius convention (matches EllipsoidGeometry / the base globe):
 * ECEF positions are normalised (equatorial semi-axis = 1); heights in
 * meters are folded in by multiplying the unit direction with
 * `1 + height / 6378137` (WGS84 semi-major axis).
 */

/** Tiling scheme of a terrain source. */
export type TerrainTilingScheme = 'geographic' | 'webmercator';

/**
 * Water mask of a quantized-mesh tile (spec extension `watermask`, id = 2).
 *
 * Spec (CesiumGS/quantized-mesh 1.0, "Water Mask"):
 *  - 1 byte for an all-land (0) or all-water (255) tile;
 *  - 256 × 256 = 65536 bytes for a mixed tile. Each byte is 0 = land,
 *    255 = water; intermediate values are allowed for coastline
 *    anti-aliasing. Values run **north-to-south, west-to-east**: the first
 *    byte is the north-west corner (row 0 = north edge).
 */
export interface WaterMask {
  /** `all-land` / `all-water` from a 1-byte mask; `bitmap` from the 256×256 grid. */
  kind: 'all-land' | 'all-water' | 'bitmap';
  /**
   * Only for `kind === 'bitmap'`: 256×256 row-major bytes, row 0 = north edge,
   * column 0 = west edge; 0 = land, 255 = water (≥ 128 treated as water by
   * {@link sampleWaterMask}).
   */
  pixels?: Uint8Array;
}

/**
 * Triangulated terrain mesh for one tile.
 *
 * Positions are normalised ECEF (unit ellipsoid scaled radially by height);
 * `center` is the tile centre in full-scale ECEF meters (error metrics /
 * bounding spheres).
 */
export interface TerrainMeshData {
  /** Normalised ECEF positions (x, y, z per vertex), |pos| ≈ 1 + h/6378137. */
  positions: Float32Array;
  /** Triangle indices. */
  indices: Uint16Array | Uint32Array;
  /** Minimum tile height (meters). */
  minHeight: number;
  /** Maximum tile height (meters). */
  maxHeight: number;
  /** Tile centre, ECEF meters (for error/bounding-sphere computation). */
  center: [number, number, number];
  /**
   * 逐顶点单位法线（ECEF，x/y/z 每顶点 3 个 float，与 `positions` 等长）。
   * 来自 quantized-mesh `octvertexnormals` 扩展（id = 1）；裙边副本顶点保持 0
   * （几何端走「零长度 → 径向」回退）。无扩展的瓦片不设此字段。
   */
  normals?: Float32Array;
  /**
   * 水面掩膜（quantized-mesh `watermask` 扩展，id = 2）；无扩展的瓦片不设此字段。
   * 采样用 {@link sampleWaterMask}。
   */
  waterMask?: WaterMask;
  /**
   * Index of the first skirt (edge-wall) vertex; `undefined` = mesh without
   * skirts. Vertices at or above this index are tile-rim duplicates pushed
   * radially downward — CPU sampling skips triangles touching them (their
   * interpolated heights are skirt artefacts, hundreds of metres below the
   * real terrain).
   */
  skirtVertexStart?: number;
  /**
   * 规则高程格网的行列数（2026-11-28，`triangulateHeightGrid` 产出的网格——LERC 与
   * Terrarium 都走它）：顶点 `index = r·cols + c`，r 为行（0 行 = 北边）、c 为列，
   * 格 (r, c) 的两个三角形在索引表 `(r·(cols−1) + c)·6` 起。有了它
   * `TerrainLayer._sampleMeshHeight` 由 (lon, lat) 直接算出所在格、只测它及 8 邻格的
   * 三角形，不再对整块网格（LERC 257×257 = 13 万个三角形）线性扫描。
   * 不规则 TIN（量化网格）没有格网信息，不设此字段、仍走线性扫描。
   */
  heightGrid?: { rows: number; cols: number };
}

/**
 * TerrainProvider - abstract tile-geometry source.
 *
 * `requestTileGeometry` resolving `null` means "no data for this tile";
 * the caller falls back to the parent tile.
 */
export interface TerrainProvider {
  /** Whether the provider is ready to serve tiles (metadata loaded). */
  readonly ready: boolean;
  /** Highest level for which this provider can serve tiles. */
  readonly maximumLevel: number;
  /** Tiling scheme. geographic = EPSG:4326 TMS-style (z0 = 2×1 tiles). */
  readonly tilingScheme: TerrainTilingScheme;

  /** Fetch and decode one tile. Resolves `null` when no data is available. */
  requestTileGeometry(
    z: number,
    x: number,
    y: number
  ): Promise<TerrainMeshData | null>;

  /** Cheap availability probe (no network). */
  getTileDataAvailable(z: number, x: number, y: number): boolean;

  /**
   * 第十二案第三轮（可选）：provider 是否处于限流冷却期。供 TerrainLayer
   * 发射轮整体跳过（`if (provider.isRateLimited?.()) return`）——替代
   * 「逐 key 冷却 null → 标失败 → 重发射」的 null 洪水（实测冷却期 5826 次
   * null 解析、恢复仅涓流）。声明为可选方法：无冷却态的桩 provider 零改动。
   */
  isRateLimited?(): boolean;

  /**
   * 可选：本 provider 生效的请求吞吐（并发/突发/补充率）。TerrainLayer 层侧
   * 并发缺省取 `Math.max(10, requestLimits.maxConcurrentRequests)`；未声明
   * 的桩 provider 保持原缺省 10，零改动。
   */
  readonly requestLimits?: TerrainRequestLimits;

  /**
   * 可选：每瓦片一维采样数（格网边长顶点数）。SSE 公式的「texel 尺寸」
   * 分母：缺省 65（quantized-mesh 的 65×65 格网）；257 格网（ArcGIS LERC）
   * 按 65 算会把几何误差高估约 4 倍、多细分约 2 级。实现者按解码格网的
   * 实际宽度声明；不实现则按 65，行为不变。
   */
  readonly tileSampleCount?: number;

  /**
   * 第十二案第五轮（可选）：纯数据覆盖判定（不含 maximumLevel/TTL/失败态）。
   * 供 TerrainLayer 的 _selectTiles 在 SSE 细分前做**选择级子树剪枝**：
   * available[] 范围按层级嵌套（z6 湖北盒 ⊂ z5 盒），节点无数据 ⇒ 全部后代
   * 无数据，剪枝安全。与 {@link getTileDataAvailable} 刻意区分：后者混合
   * 瞬态失败窗（TTL），若用于选择剪枝会把瞬态失败的子树剪掉——地形塌 5s
   * 后又弹回。三值语义：undefined = provider 无覆盖数据（不剪，零回归）。
   */
  isTileInCoverage?(z: number, x: number, y: number): boolean;

  /** Release resources and abort in-flight requests. Idempotent. */
  destroy(): void;
}

/** Options shared by all HTTP-backed terrain providers. */
export interface HttpTerrainProviderOptions extends TerrainThroughputOptions {
  /**
   * URL template. Supported placeholders: `{z}`, `{x}`, `{y}` and the
   * optional `{s}` subdomain (rotated from `subdomains`).
   */
  url: string;
  /** Tiling scheme of the service. */
  tilingScheme: TerrainTilingScheme;
  /** Highest available level. */
  maximumLevel: number;
  /**
   * Extra HTTP headers sent with every tile request (P1-F auth parity with
   * Cesium's `new Resource({ url, headers })`, e.g. Authorization Bearer).
   */
  headers?: Record<string, string>;
  /** Subdomains for `{s}` rotation. Default: `[]` (no rotation). */
  subdomains?: readonly string[];
}

/**
 * 请求吞吐三参数（并发 / 令牌桶容量 / 补充率）的透传子集。
 * {@link HttpTerrainProviderOptions} 与各具体 provider 的选项接口按需
 * extends 它——调用方可显式覆写任一参数，显式选项永远优先。
 */
export interface TerrainThroughputOptions {
  /** provider 内部并发信号量宽度（同时在飞的 HTTP 请求上限）。 */
  maxConcurrentRequests?: number;
  /** 第十二案：客户端令牌桶容量（突发深度）。默认按数据源类别：公网源 48、本地 7777 源 120。 */
  requestBurstCapacity?: number;
  /** 第十二案：客户端令牌补充速率/秒。默认按数据源类别：公网源 12/秒、本地 7777 源 3/秒。 */
  requestRefillPerSec?: number;
}

/**
 * 每个数据源类别的默认请求吞吐（并发 / 令牌桶容量 / 补充率）的形状。
 * {@link HttpTerrainProviderBase.defaultRequestLimits} 的返回类型。
 */
export interface TerrainRequestLimits {
  maxConcurrentRequests: number;
  requestBurstCapacity: number;
  requestRefillPerSec: number;
}

/**
 * 公网源默认请求吞吐（并发 12 / 突发 48 / 补充 12/秒）。依据：ArcGIS 高程
 * 服务等公网 CDN 没有客户端可镜像的共享服务端令牌桶（120/3.0 的镜像形状
 * 来自 7777 单进程 Node 服务的 ~5 req/s 共享桶），CesiumJS 对同类公网源
 * 默认每服务器 18 并发、无令牌桶；这里取略保守的 12 并发，48 突发 +
 * 12/s 补充只防瞬时洪峰，不把长会话持续速率压到并发管道上限之下。
 */
export const TERRAIN_PUBLIC_REQUEST_LIMITS: TerrainRequestLimits = {
  maxConcurrentRequests: 12,
  requestBurstCapacity: 48,
  requestRefillPerSec: 12.0,
};

/** WGS84 polar / equatorial semi-axis ratio (mirrors EllipsoidGeometry). */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;
/** WGS84 semi-major axis (meters); meters → normalised scale factor. */
const WGS84_SEMI_MAJOR = 6378137.0;

/**
 * 案十一（2026-11-01）：失败地形瓦片的退避重试窗口（ms）。HttpTerrainProviderBase
 * 与 TerrainLayer 共用同一数值——两层任一永久标死都会让重试失效（provider 把
 * 失败折叠成 null，layer 的重试要经 getTileDataAvailable 放行才发得出去）。
 * 取 5s 而非 imagery 的 30s：地形块更粗更少、重试成本低，而视角切换后的地形
 * 恢复延迟直接可见（复现视角 15s 内应恢复山体）。命名风格对齐 ImageryLayer
 * 的 FAILED_TILE_RETRY_MS。
 */
export const TERRAIN_FAILED_RETRY_MS = 5_000;

/**
 * 第十二案（2026-11-08）：429 自持风暴——远机位 selected 301 块 z6-z8 全需请求，
 * provider 4-slot × LAN 延迟 ≈130-260 req/s 突发 → 7777 服务端限流 429；429 被当
 * 普通失败标 key 级失败 → TerrainLayer 发射门读 getTileDataAvailable=false 静默
 * 否决 → 全 key 齐失败 + 平退避无抖动 → 每 5s 齐发重试波 → 再 429（自持）。
 * 参照 ImageryLayer FAILED_TILE_RETRY_MS=30s 的既有结论「429 is not tile does
 * not exist」——429 必须可重试且不等于无数据。
 *
 * 四件套（本文件 + TerrainLayer 共同实施）：
 * 1. 429/503 不写 key 级失败（不污染 getTileDataAvailable），改触发 provider 级
 *    全局冷却（Retry-After 优先，无头指数退避 + 抖动），冷却状态经
 *    isRateLimited() 上浮到 TerrainLayer 发射轮（整体跳过）；
 * 2. HTTP 404 = 真无数据，长退避（{@link TERRAIN_NO_DATA_RETRY_MS}）；
 * 3. 客户端令牌桶（第三轮：突发 120 + 补充 3.0/s，共享桶保守份额），
 *    突发吃桶、长会话被补充率封顶；
 * 4. key 级 TTL 写入统一走 {@link terrainFailedExpiry}（含 ±25% 抖动），消除
 *    同时刻齐失败的「重试波」相位对齐。
 */

/**
 * 第十二案：HTTP 404 = 该瓦片真无数据（不是瞬态失败），退避窗口（ms）取
 * 常规失败的 12 倍（60s）——真无数据块在视角不变时反复重试毫无收益。
 * 实际过期时刻再乘 (0.75~1.25) 抖动（见 {@link terrainFailedExpiry}）。
 */
export const TERRAIN_NO_DATA_RETRY_MS = 60_000;

/**
 * 第十二案第三轮：429/503 触发的 provider 级全局冷却基数（ms）。无 Retry-After
 * （跨域且服务端未发 Access-Control-Expose-Headers 时恒 null，走无头回退）时
 * 的指数退避起点。取 15s：服务端限流窗口 ≈60s，连击指数 15/30/60/80s——无头
 * 冷却必须超过服务端窗口才能让桶回满再突发（第二轮 3s 基数被连击推到 100s+
 * 且桶从未回满）。优先级低于 Retry-After 头（同源部署/服务端补 Expose-Headers
 * 时自动受益）。
 */
export const TERRAIN_RATE_LIMIT_COOLDOWN_BASE_MS = 15_000;

/** 第十二案第三轮：无 Retry-After 时的指数回退冷却上限（ms，第 4 连击起封顶）。 */
export const TERRAIN_RATE_LIMIT_COOLDOWN_MAX_MS = 80_000;

/**
 * 第十二案第三轮：客户端令牌桶——服务端限流桶是共享的（近机位 153 请求仍现
 * 429，「镜像服务端形状」前提不成立），取保守份额：突发 120 + 补充 3.0/s
 * （375 块近景 ≈ 120 突发 + 3/s 涓流，桶深红利只取 40%）。设计目标从「永不
 * 429」转向「429 → 可预测恢复」。
 */
export const TERRAIN_REQUEST_BURST_CAPACITY = 120;
export const TERRAIN_REQUEST_REFILL_PER_SEC = 3.0;

/**
 * 第十二案：失败 TTL 的单一来源——写入值为「过期时刻」而非「失败时刻」，
 * = now + baseMs × (0.75 ~ 1.25)。±25% 抖动打散重试相位：平退避下同刻失败
 * 的 key 群会在同一时刻齐发重试（实测每 5s 一波），这正是自持风暴的燃料。
 * HttpTerrainProviderBase 与 TerrainLayer 的失败缓存都必须经此写入。
 */
export function terrainFailedExpiry(baseMs: number): number {
  return performance.now() + baseMs * (0.75 + 0.5 * Math.random());
}
/**
 * Skirt depth floor (meters) for near-flat tiles.
 *
 * 2026-10-30 raised 50 → 400: terrain coverage is bounded by the dataset,
 * and the flat imagery shell sinks 300 m BELOW the ellipsoid (IMAGERY_LIFT,
 * Globe.ts) for depth arbitration. At a coverage boundary (e.g. the edge of
 * the 7777 Hubei set) a 50 m skirt left a ~267 m vertical gutter between
 * the terrain skirt bottom and the imagery shell — a glancing-angle black
 * band. 400 m keeps skirt material below the sunk imagery shell everywhere
 * (100 m spare), the same order as CesiumJS's min(4×geometricError, 1000 m).
 * The sink is terrain-attached state only (2026-11-26: with no provider the
 * imagery shell sits ON the ellipsoid, see Globe.imageryShellRadiusScale), so
 * the spare holds exactly whenever terrain skirts are drawn.
 */
export const MIN_SKIRT_DEPTH = 400.0;

/**
 * Longitude bounds (degrees) of a geographic (EPSG:4326 TMS-style) tile.
 * At level z there are 2^(z+1) columns and 2^z rows (z0 = 2×1).
 */
export function geographicTileBounds(
  z: number,
  x: number,
  y: number
): { west: number; south: number; east: number; north: number } {
  const cols = 2 ** (z + 1);
  const rows = 2 ** z;
  const west  = (x / cols) * 360.0 - 180.0;
  const east  = ((x + 1) / cols) * 360.0 - 180.0;
  // TMS south-up: y is counted from the south pole (see decoder notes).
  const south = (y / rows) * 180.0 - 90.0;
  const north = ((y + 1) / rows) * 180.0 - 90.0;
  return { west, south, east, north };
}

/**
 * Longitude/latitude bounds (degrees) of a Web Mercator (slippy XYZ,
 * north-up) tile, matching the imagery TileKey formulas.
 */
export function webmercatorTileBounds(
  z: number,
  x: number,
  y: number
): { west: number; south: number; east: number; north: number } {
  const cols = 2 ** z;
  const west = (x / cols) * 360.0 - 180.0;
  const east = ((x + 1) / cols) * 360.0 - 180.0;
  // Inverse Web Mercator: lat = atan(sinh(π(1 - 2y/n))), radians → degrees.
  const north = (Math.atan(Math.sinh(Math.PI * (1.0 - (2.0 * y) / cols))) *
    180.0) / Math.PI;
  const south = (Math.atan(Math.sinh(Math.PI * (1.0 - (2.0 * (y + 1)) / cols))) *
    180.0) / Math.PI;
  return { west, south, east, north };
}

/** 水面位图边长（规范：256 × 256 字节）。 */
const WATER_MASK_BITMAP_SIZE = 256;
/** 位图 / 单字节掩膜判水阈值：≥ 128 视为水（0 = 陆、255 = 水，中间值抗锯齿）。 */
const WATER_MASK_WATER_THRESHOLD = 128;

/**
 * 采样一块地形的水面掩膜（quantized-mesh `watermask` 扩展）。
 *
 * 经纬度 → 瓦片内归一化坐标：经度按 west→east 线性映射到列（col 0 = 西），
 * 纬度按 north→south 映射到行（**row 0 = 北**，规范：掩膜值从北到南、从西到东，
 * 首字节 = 西北角）。256×256 位图按像素中心/纹素语义取 `floor(f * 256)` 并钳到
 * 255；越出瓦片范围的经纬度钳到最近边缘（不返回 null）。
 *
 * @param mesh 解码后的地形网格（`mesh.waterMask` 缺省 → 返回 `null`）
 * @param z 瓦片 z（geographic / EPSG:4326 TMS south-up 瓦片坐标；本函数按
 *   `geographicTileBounds` 换算经纬度范围；webmercator 瓦片不适用）
 * @param x 瓦片 x
 * @param y 瓦片 y
 * @param lon 经度（度）
 * @param lat 纬度（度）
 * @returns `true` = 水，`false` = 陆，`null` = 该瓦片没有水面掩膜（或位图缺失/不完整）
 */
export function sampleWaterMask(
  mesh: TerrainMeshData,
  z: number,
  x: number,
  y: number,
  lon: number,
  lat: number
): boolean | null {
  const mask = mesh.waterMask;
  if (mask === undefined) return null;
  if (mask.kind === 'all-land') return false;
  if (mask.kind === 'all-water') return true;
  const pixels = mask.pixels;
  if (
    pixels === undefined ||
    pixels.length < WATER_MASK_BITMAP_SIZE * WATER_MASK_BITMAP_SIZE
  ) {
    return null;
  }
  const b = geographicTileBounds(z, x, y);
  const spanLon = b.east - b.west;
  const spanLat = b.north - b.south;
  let fx = spanLon > 0 ? (lon - b.west) / spanLon : 0;
  // 规范行序 north-to-south：lat = north → 行 0；lat = south → 最后一行。
  let fy = spanLat > 0 ? (b.north - lat) / spanLat : 0;
  if (fx < 0) fx = 0;
  else if (fx > 1) fx = 1;
  if (fy < 0) fy = 0;
  else if (fy > 1) fy = 1;
  const col = Math.min(WATER_MASK_BITMAP_SIZE - 1, Math.floor(fx * WATER_MASK_BITMAP_SIZE));
  const row = Math.min(WATER_MASK_BITMAP_SIZE - 1, Math.floor(fy * WATER_MASK_BITMAP_SIZE));
  return (
    pixels[row * WATER_MASK_BITMAP_SIZE + col] >= WATER_MASK_WATER_THRESHOLD
  );
}

/**
 * Normalised-ECEF position for lon/lat (degrees) at a height in meters —
 * TRUE WGS84 ellipsoid parameterisation, bit-identical to
 * `EllipsoidGeometry.createRegion` / `Cartesian3.fromDegrees ÷ a`
 * (x = n·cosφcosλ, y = n·cosφsinλ, z = n(1−e²)·sinφ; height scales radially).
 *
 * 2026-10-22: the legacy squash convention `[nx, ny·ρ, nz·ρ]` diverged from
 * the imagery geometry (moved to the true-ellipsoid system on 2026-10-18) by
 * 21–25 km TANGENTIALLY at mid-latitudes — terrain meshes sat permanently
 * depth-inside the imagery shell, so terrain relief was invisible wherever
 * imagery was drawn. Both systems share nearly the same radial envelope
 * (Δ≈64 m at 32°N), which is why ocean/cloud effects never looked wrong.
 */
export function ecefFromLonLatHeight(
  lon: number,
  lat: number,
  heightMeters: number,
  out: [number, number, number]
): void {
  const rad = Math.PI / 180.0;
  const cosLat = Math.cos(lat * rad);
  const sinLat = Math.sin(lat * rad);
  const nx = cosLat * Math.cos(lon * rad);
  const ny = cosLat * Math.sin(lon * rad);
  const nz = sinLat;
  const e2 = 1.0 - WGS84_POLAR_RATIO * WGS84_POLAR_RATIO;
  const nLat = 1.0 / Math.sqrt(1.0 - e2 * sinLat * sinLat);
  const scale = 1.0 + heightMeters / WGS84_SEMI_MAJOR;
  out[0] = nLat * nx * scale;
  out[1] = nLat * ny * scale;
  out[2] = nLat * (1.0 - e2) * nz * scale;
}

/** Full-scale ECEF meters of the ellipsoid surface point at lon/lat (degrees). */
export function ecefMetersFromLonLat(
  lon: number,
  lat: number
): [number, number, number] {
  const rad = Math.PI / 180.0;
  const cosLat = Math.cos(lat * rad);
  return [
    cosLat * Math.cos(lon * rad) * WGS84_SEMI_MAJOR,
    cosLat * Math.sin(lon * rad) * WGS84_SEMI_MAJOR,
    Math.sin(lat * rad) * 6356752.3142,
  ];
}

/**
 * HttpTerrainProviderBase - shared plumbing for HTTP terrain services:
 * URL templating, per-session failure cache (a failed tile is never
 * re-requested), bounded concurrency（默认按数据源类别，见
 * {@link defaultRequestLimits}）and cooperative destroy
 * (abort in-flight fetches, drain the queue).
 */
export abstract class HttpTerrainProviderBase implements TerrainProvider {
  readonly url: string;
  readonly tilingScheme: TerrainTilingScheme;
  readonly maximumLevel: number;
  readonly subdomains: readonly string[];
  /** Auth headers attached to every tile request (see options.headers). */
  readonly headers: Record<string, string> | undefined;

  /**
   * provider 内部并发信号量宽度（同时在飞的 HTTP 请求上限）。默认按数据源
   * 类别（{@link defaultRequestLimits}），显式选项永远优先。
   */
  private readonly _maxConcurrent: number;
  /**
   * 案十一（2026-11-01）：失败键 → 失败时间戳（ms），TTL 退避后可重试。
   * 此前是永久 Set——瞬态失败（429 限流/超时/连接中断）被会话级标死，
   * 且 `requestTileGeometry` 把失败折叠成 `null` 返回，上游 TerrainLayer
   * 即便自己退避到期也会被 {@link getTileDataAvailable} 挡死，重试永远
   * 发不出去（curl 反证：被标死块服务端全 200）。对齐 ImageryLayer
   * FAILED_TILE_RETRY_MS 语义。代价：真无数据块每窗口重试一次（与
   * imagery 同款权衡）。
   *
   * 第十二案（2026-11-08）：存储值语义改为「过期时刻」（performance.now()
   * 之上的 TTL 截止点），经 {@link terrainFailedExpiry} 写入——±25% 抖动
   * 打散重试相位，消除「同刻失败→同刻齐发重试波→再限流」的自持循环。
   */
  private readonly _failedTiles = new Map<string, number>();

  /**
   * 第十二案：客户端令牌桶——镜像服务端「深桶 + 慢补充」限流形状。桶空时
   * 请求在同步段预约最近的令牌时刻并 await（先预约后等待，JS 单线程保证
   * 并发请求拿到互不重叠的时刻）。补充速率 {@link TERRAIN_REQUEST_REFILL_PER_SEC}
   * 即长会话可持续速率（实测服务端 ≈5/s），容量对应服务端突发深度。
   */
  private readonly _burstCapacity: number;
  private readonly _refillPerSec: number;
  private _tokens: number;
  private _lastRefillTime: number;

  /**
   * 第十二案：429/503 触发的 provider 级冷却截止时刻（ms 时间戳）。
   * 冷却期内 requestTileGeometry 静默返回 null（不发 HTTP、不写 key 级
   * 失败——限流不是无数据，不能污染 getTileDataAvailable）。
   */
  private _cooldownUntil = 0;

  /** 第十二案：连续限流计数（冷却指数退避的指数：第 n 次连续 429 → 2^(n-1)）。 */
  private _cooldownStrikes = 0;

  private readonly _abortController = new AbortController();
  private _activeRequests = 0;
  private _pendingQueue: Array<() => void> = [];
  private _destroyed = false;

  constructor(options: HttpTerrainProviderOptions) {
    this.url          = options.url;
    this.tilingScheme = options.tilingScheme;
    this.maximumLevel = options.maximumLevel;
    this.subdomains   = options.subdomains ?? [];
    this.headers      = options.headers;
    // 吞吐参数默认按数据源类别（defaultRequestLimits）；显式选项永远优先。
    const limits = this.defaultRequestLimits();
    this._maxConcurrent = options.maxConcurrentRequests ?? limits.maxConcurrentRequests;
    this._burstCapacity = options.requestBurstCapacity ?? limits.requestBurstCapacity;
    this._refillPerSec  = options.requestRefillPerSec ?? limits.requestRefillPerSec;
    this._tokens        = this._burstCapacity;
    this._lastRefillTime = performance.now();
  }

  /**
   * 本 provider 的默认请求吞吐（并发/桶容量/补充率），在基类构造期调用
   * （原型链已就绪，super() 期间即分派到子类覆写）。子类公网源覆写放宽、
   * 本地 7777 源保持镜像服务端限流形状（第十二案结论，不能退）。
   * 显式选项永远优先于这里的默认值（构造函数里 options.x ?? limits.x）。
   */
  protected defaultRequestLimits(): TerrainRequestLimits {
    return {
      maxConcurrentRequests: 4,
      requestBurstCapacity: TERRAIN_REQUEST_BURST_CAPACITY,
      requestRefillPerSec: TERRAIN_REQUEST_REFILL_PER_SEC,
    };
  }

  /** 本 provider 生效的吞吐参数——诊断与测试探测口。 */
  get requestLimits(): TerrainRequestLimits {
    return {
      maxConcurrentRequests: this._maxConcurrent,
      requestBurstCapacity: this._burstCapacity,
      requestRefillPerSec: this._refillPerSec,
    };
  }

  /** HTTP template services need no metadata negotiation — ready at once. */
  get ready(): boolean {
    return true;
  }

  /** True once {@link TerrainProvider.destroy} has been called. */
  get destroyed(): boolean {
    return this._destroyed;
  }

  /** Substitute `{z}/{x}/{y}` (and optional `{s}`) into the URL template. */
  resolveUrl(z: number, x: number, y: number): string {
    let url = this.url
      .replace('{z}', String(z))
      .replace('{x}', String(x))
      .replace('{y}', String(y));
    if (this.subdomains.length > 0 && url.includes('{s}')) {
      url = url.replace(
        '{s}',
        this.subdomains[(x + y + z) % this.subdomains.length]
      );
    }
    return url;
  }

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    return z <= this.maximumLevel && !this._isFailedTile(`${z}/${x}/${y}`);
  }

  /**
   * 第十二案第三轮：限流冷却态上浮——冷却期内为 true，TerrainLayer 发射轮
   * 首行据此整轮跳过（零标记、零 null、零重发射），ensureRegion 的 fetchOne
   * 同语义静默跳过。方法形态（非 getter）以匹配接口的可选方法签名与
   * `provider.isRateLimited?.()` 调用点。
   */
  isRateLimited(): boolean {
    return performance.now() < this._cooldownUntil;
  }

  /**
   * A key counts as failed only before its stored expiry (case 11 retry
   * window; case 12 stores the expiry directly with ±25% jitter — see
   * {@link terrainFailedExpiry} and _failedTiles).
   */
  private _isFailedTile(key: string): boolean {
    const expiry = this._failedTiles.get(key);
    if (expiry === undefined) return false;
    if (performance.now() > expiry) {
      this._failedTiles.delete(key);
      return false;
    }
    return true;
  }

  async requestTileGeometry(
    z: number,
    x: number,
    y: number
  ): Promise<TerrainMeshData | null> {
    if (this._destroyed || z > this.maximumLevel) return null;
    const key = `${z}/${x}/${y}`;
    // 失败退避窗内的同瓦片不重试（TTL 过期后自动放行，见 _failedTiles）。
    if (this._isFailedTile(key)) return null;

    // 第十二案·冷却闸（进 slot 前）：限流冷却期内静默返回 null——不发
    // HTTP、不写 key 级失败。429≠无数据（ImageryLayer 既有结论），写
    // _failedTiles 会让 TerrainLayer 的发送门在窗口内静默否决该 key，
    // 且全 key 同刻失败 + 无抖动平退避会形成周期齐发重试波（自持风暴）。
    if (performance.now() < this._cooldownUntil) return null;

    await this._acquireSlot();
    if (this._destroyed) {
      this._releaseSlot();
      return null;
    }

    // 第十二案·令牌桶闸（进 slot 后、fetch 前）：同步段先补充/消费令牌并
    // 预约发送时刻，再 await 到预约时刻（先预约后等待，JS 单线程保证并发
    // 请求拿到互不重叠的时刻——「先读旧值→睡→再写」会让同批微任务全部
    // 读到旧桶值而零间隔齐发，实测相邻 fetch 间隔 0.2ms）。桶空时等待负
    // 令牌按补充率回正的时长；突发最多消耗桶容量（镜像服务端深桶），长
    // 会话持续速率被补充率封顶（≈4.5 req/s，镜像服务端 ~5/s 窗口预算）。
    // destroy 时立即返回 null（放行 slot）。
    const nowMs = performance.now();
    this._tokens = Math.min(
      this._burstCapacity,
      this._tokens +
        ((nowMs - this._lastRefillTime) / 1000) * this._refillPerSec
    );
    this._lastRefillTime = nowMs;
    this._tokens -= 1;
    const waitMs =
      this._tokens < 0
        ? (-this._tokens / this._refillPerSec) * 1000
        : 0;
    if (waitMs > 0) {
      await new Promise<void>((resolve) => setTimeout(resolve, waitMs));
      if (this._destroyed) {
        this._releaseSlot();
        return null;
      }
    }

    try {
      const response = await fetch(this.resolveUrl(z, x, y), {
        mode: 'cors',
        signal: this._abortController.signal,
        headers: this.headers,
      });
      if (!response.ok) {
        // 第十二案：429/503 = 服务端限流 → 全局冷却，优先采信服务端
        // Retry-After（烧桶实验：302 请求 @78/s → 429 + Retry-After: 56，
        // 响应体 retry_after 字段同源）；无头时回退指数退避 base×2^(n-1)。
        // 第三轮补注：跨域且服务端未发 Access-Control-Expose-Headers 时
        // headers.get('Retry-After') 恒 null（CORS 只暴露 safelist 头），
        // 恒走无头回退——无头冷却基数须超过服务端窗口。
        // 不写 key 级失败——限流不是无数据。冷却期内服务端桶自行补充，
        // 冷却结束恰好可再突发（Retry-After 即桶回满的契约时刻）。
        if (response.status === 429 || response.status === 503) {
          this._cooldownStrikes++;
          const retryAfterSec = Number(response.headers.get('Retry-After'));
          const cooldownMs =
            Number.isFinite(retryAfterSec) && retryAfterSec > 0
              ? retryAfterSec * 1000
              : Math.min(
                  TERRAIN_RATE_LIMIT_COOLDOWN_BASE_MS *
                    2 ** (this._cooldownStrikes - 1),
                  TERRAIN_RATE_LIMIT_COOLDOWN_MAX_MS
                );
          this._cooldownUntil =
            performance.now() + cooldownMs * (1.0 + 0.25 * Math.random());
          console.warn(
            `[${this.constructor.name}] tile ${key} HTTP ${response.status} ` +
              `→ rate-limit cooldown ${Math.round(cooldownMs)}ms ` +
              `(retryAfter=${retryAfterSec} strikes=${this._cooldownStrikes})`
          );
          return null;
        }
        console.warn(
          `[${this.constructor.name}] tile ${key} HTTP ${response.status}`
        );
        // 第十二案：404 = 真无数据 → 长退避；其余状态码 = 常规退避。
        // TTL 均含 ±25% 抖动（terrainFailedExpiry），打散重试相位。
        this._failedTiles.set(
          key,
          terrainFailedExpiry(
            response.status === 404
              ? TERRAIN_NO_DATA_RETRY_MS
              : TERRAIN_FAILED_RETRY_MS
          )
        );
        return null;
      }
      const mesh = await this.decodeTile(response, z, x, y);
      if (mesh === null) {
        this._failedTiles.set(key, terrainFailedExpiry(TERRAIN_FAILED_RETRY_MS));
      } else {
        this._failedTiles.delete(key); // 案十一：真实成功清账
        this._cooldownStrikes = 0; // 第十二案：任一 200 重置限流连击（衰减）
      }
      return mesh;
    } catch (error) {
      console.warn(`[${this.constructor.name}] tile ${key} failed`, error);
      this._failedTiles.set(
        key,
        terrainFailedExpiry(TERRAIN_FAILED_RETRY_MS)
      );
      return null;
    } finally {
      this._releaseSlot();
    }
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._abortController.abort();
    // Drain the queue: resumed callers observe _destroyed and bail out.
    const queue = this._pendingQueue;
    this._pendingQueue = [];
    for (const resume of queue) resume();
  }

  /** Decode a successful HTTP response into tile geometry. */
  protected abstract decodeTile(
    response: Response,
    z: number,
    x: number,
    y: number
  ): Promise<TerrainMeshData | null>;

  /** Semaphore acquire: caps in-flight requests at {@link _maxConcurrent}. */
  private _acquireSlot(): Promise<void> {
    if (this._activeRequests < this._maxConcurrent) {
      this._activeRequests++;
      return Promise.resolve();
    }
    return new Promise<void>((resume) => this._pendingQueue.push(resume));
  }

  /** Semaphore release: hand the slot to the next queued request, if any. */
  private _releaseSlot(): void {
    const resume = this._pendingQueue.shift();
    if (resume) {
      resume();
    } else if (this._activeRequests > 0) {
      this._activeRequests--;
    }
  }
}
