/**
 * ArcGisMapServerImageryProvider.ts - Esri ArcGIS Server MapServer 影像提供器。
 *
 * 大白话：ArcGIS 的地图服务有两种出图方式——「缓存瓦片」（服务器按固定金字塔切好的
 * 图片，直接按 行/列 取）和「动态出图」（每次按范围现算一张，export）。本 provider 读
 * 服务的 `?f=json` 自述：有 `tileInfo` 走瓦片模式，否则走 export 模式。
 *
 * 专业术语：
 * - **MapServer**：ArcGIS REST 的地图服务端点（`.../MapServer`），`?f=json` 返回服务元数据。
 * - **tileInfo / lods**：瓦片缓存信息；每级 LOD（Level of Detail）带 `level` 与 `resolution`。
 *   最粗一级的分辨率不一定与 TileKey 0 级对齐（有的服务比 TileKey 0 级更粗，或瓦片是 512px），
 *   `arcgisLevelOffset` 用 `log2(lods[0].resolution × cols / 40075016.68557849)` 算出偏移，
 *   再叠加 `lods[0].level` 得到引擎 TileKey 级到 ArcGIS 级的映射
 *   （`arcgisLevel = lods[0].level + tileKey.level + offset`）。
 * - **ArcGIS 行号**：行 0 在北（与 XYZ 同向，不翻转）；URL 为 `{base}/tile/{z}/{y}/{x}`。
 * - **export 模式**：`{base}/export?bbox=&bboxSR=3857&imageSR=3857&size=&format=&f=image`，
 *   bbox 用 Web Mercator 米制坐标（复用 WmsWmtsProvider 的投影函数）。
 * - **wkid**：Well-known ID，3857 = Web Mercator（EPSG），102100 = 同一坐标系的 ESRI 旧编号。
 *   只支持这两个；其它（如 4326）抛错。
 *
 * 纯函数（{@link parseArcGisMapServerInfo} / {@link arcgisLevelOffset}）node 可测；
 * `fromUrl` 走 fetch（可 mock）。
 */
import { TileKey } from './TileKey';
import { ImageryProvider, PLACEHOLDER_TILE } from './ImageryProvider';
import type { CanvasSurface } from './TopRowBlackFill';
import { lonToMercatorX, latToMercatorY } from './WmsWmtsProvider';
import { fetchTileBitmap } from './fetchTileBitmap';

/** ArcGIS Web Mercator 0 级分辨率（米/像素，球体半径 6378137，256px 瓦片）。 */
const ARCGIS_WEB_MERCATOR_RESOLUTION = 156543.03392804097;
/** Web Mercator 赤道周长（米）= 256 × ARCGIS_WEB_MERCATOR_RESOLUTION（2π·6378137）。 */
const WEB_MERCATOR_CIRCUMFERENCE = 256 * ARCGIS_WEB_MERCATOR_RESOLUTION;

// ============================================================
// 元数据解析（纯函数）
// ============================================================

/** 单级 LOD。 */
export interface ArcGisLod {
  /** ArcGIS 级号（不一定是 TileKey 级）。 */
  level: number;
  /** 该级分辨率（米/像素）。 */
  resolution: number;
}

/** 规范化后的 tileInfo。 */
export interface ArcGisTileInfo {
  /** 瓦片行数（像素高）。 */
  rows: number;
  /** 瓦片列数（像素宽）。 */
  cols: number;
  /** 金字塔原点 X（Web Mercator 米，通常 -20037508.342787）。 */
  originX: number;
  /** 金字塔原点 Y（Web Mercator 米，通常 20037508.342787）。 */
  originY: number;
  /** 按 level 升序的 LOD 列表。 */
  lods: ArcGisLod[];
}

/** 解析后的 MapServer 元数据。 */
export interface ArcGisMapServerInfo {
  /** 有瓦片缓存时非 null（瓦片模式），否则 null（export 模式）。 */
  tileInfo: ArcGisTileInfo | null;
  /** 规范化后的空间参考 wkid（3857 或 102100）。 */
  wkid: number;
}

/** 非数组对象判定。 */
function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/** 读取有限数字字段。 */
function readNumber(record: Record<string, unknown> | null, key: string): number | undefined {
  if (record === null) return undefined;
  const value = record[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

/** JSON 解析失败 / 非对象 / ArcGIS error 响应统一抛清晰错误。 */
function parseJsonOrThrow(json: unknown): Record<string, unknown> {
  let data: unknown = json;
  if (typeof json === 'string') {
    try {
      data = JSON.parse(json);
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      throw new Error(`parseArcGisMapServerInfo: invalid JSON (${reason})`);
    }
  }
  const root = asRecord(data);
  if (root === null) throw new Error('parseArcGisMapServerInfo: expected a JSON object');
  const errorRecord = asRecord(root.error);
  if (errorRecord !== null) {
    const code = readNumber(errorRecord, 'code');
    throw new Error(
      `parseArcGisMapServerInfo: ArcGIS error response${code === undefined ? '' : ` (code ${code})`}`
    );
  }
  return root;
}

/** 校验 wkid 只能是 Web Mercator。 */
function assertWebMercatorWkid(wkid: number, context: string): void {
  if (wkid !== 3857 && wkid !== 102100) {
    throw new Error(
      `parseArcGisMapServerInfo: unsupported spatial reference wkid ${wkid} in ${context} ` +
        '(only 3857 / 102100 Web Mercator is supported)'
    );
  }
}

/**
 * 解析 MapServer `?f=json` 元数据（纯函数，接受对象或 JSON 文本）。
 * 有 `tileInfo` 时校验 rows/cols/origin/lods/spatialReference；没有时校验顶层
 * `spatialReference`。wkid 非 3857/102100、缺字段、lods 为空均抛错。
 *
 * @param json 元数据对象或 JSON 文本
 */
export function parseArcGisMapServerInfo(json: unknown): ArcGisMapServerInfo {
  const root = parseJsonOrThrow(json);
  const tileInfoRaw = asRecord(root.tileInfo);
  if (tileInfoRaw === null) {
    const sr = asRecord(root.spatialReference);
    const wkid = readNumber(sr, 'latestWkid') ?? readNumber(sr, 'wkid');
    if (wkid === undefined) {
      throw new Error('parseArcGisMapServerInfo: spatialReference.wkid is required (no tileInfo: export mode)');
    }
    assertWebMercatorWkid(wkid, 'spatialReference');
    return { tileInfo: null, wkid };
  }

  const sr = asRecord(tileInfoRaw.spatialReference);
  const wkid = readNumber(sr, 'latestWkid') ?? readNumber(sr, 'wkid');
  if (wkid === undefined) {
    throw new Error('parseArcGisMapServerInfo: tileInfo.spatialReference.wkid is required');
  }
  assertWebMercatorWkid(wkid, 'tileInfo.spatialReference');

  const rows = readNumber(tileInfoRaw, 'rows');
  const cols = readNumber(tileInfoRaw, 'cols');
  if (rows === undefined || cols === undefined || rows <= 0 || cols <= 0) {
    throw new Error('parseArcGisMapServerInfo: tileInfo.rows / cols must be positive numbers');
  }
  const origin = asRecord(tileInfoRaw.origin);
  const originX = readNumber(origin, 'x');
  const originY = readNumber(origin, 'y');
  if (originX === undefined || originY === undefined) {
    throw new Error('parseArcGisMapServerInfo: tileInfo.origin.x / y must be numbers');
  }
  const lodsRaw = Array.isArray(tileInfoRaw.lods) ? tileInfoRaw.lods : [];
  if (lodsRaw.length === 0) {
    throw new Error('parseArcGisMapServerInfo: tileInfo.lods must not be empty');
  }
  const lods: ArcGisLod[] = [];
  for (const item of lodsRaw) {
    const record = asRecord(item);
    const level = readNumber(record, 'level');
    const resolution = readNumber(record, 'resolution');
    if (level === undefined || !Number.isInteger(level) || level < 0) {
      throw new Error('parseArcGisMapServerInfo: tileInfo.lods entry needs an integer level >= 0');
    }
    if (resolution === undefined || resolution <= 0) {
      throw new Error('parseArcGisMapServerInfo: tileInfo.lods entry needs a positive resolution');
    }
    lods.push({ level, resolution });
  }
  lods.sort((a, b) => a.level - b.level);

  return {
    tileInfo: { rows, cols, originX, originY, lods },
    wkid,
  };
}

/**
 * 把 ArcGIS LOD 级号映射到 TileKey 级的偏移（考虑瓦片像素宽 `tileCols`）：
 * `round(log2(lods[0].resolution × tileCols / 40075016.68557849))`，使用时
 * `arcgisLevel = lods[0].level + tileKey.level + offset`。
 * 例：256px 标准服务 lods[0].resolution = 156543（TileKey 0 级）→ offset 0；
 * 512px 服务 lods[0].resolution = 78271.5（同样覆盖全球一张瓦片）→ 乘 512 后也为 0；
 * 若 lods[0].resolution = 2×156543（256px，比 TileKey 0 级粗一级）→ offset 1，TileKey 0 级
 * 对应 ArcGIS 级 1。
 *
 * @param lods 任意顺序的 LOD 列表（取 level 最小者）
 * @param tileCols 瓦片像素宽（tileInfo.cols，缺省 256）
 * @throws lods 为空、resolution 非正或 tileCols 非正时抛错
 */
export function arcgisLevelOffset(lods: readonly ArcGisLod[], tileCols: number = 256): number {
  if (lods.length === 0) throw new Error('arcgisLevelOffset: lods must not be empty');
  if (!Number.isFinite(tileCols) || tileCols <= 0) {
    throw new Error('arcgisLevelOffset: tileCols must be a positive number');
  }
  let first = lods[0];
  for (const lod of lods) {
    if (lod.level < first.level) first = lod;
  }
  if (!Number.isFinite(first.resolution) || first.resolution <= 0) {
    throw new Error('arcgisLevelOffset: lods[0].resolution must be a positive number');
  }
  return Math.round(Math.log2((first.resolution * tileCols) / WEB_MERCATOR_CIRCUMFERENCE));
}

/** 自 0 起连续存在于 `baseLodLevel + level + offset` 的最大 TileKey 级；没有任何一级返回 -1。 */
function maximumTileKeyLevel(lods: readonly ArcGisLod[], offset: number, baseLodLevel: number): number {
  const levels = new Set(lods.map((lod) => lod.level));
  let maximum = -1;
  for (let level = 0; level <= 64; level += 1) {
    if (!levels.has(baseLodLevel + level + offset)) break;
    maximum = level;
  }
  return maximum;
}

/** ArcGIS export 的 format 参数：`image/png` → `png`、`image/jpeg` → `jpg`，其余原样。 */
function normalizeExportFormat(format: string): string {
  const lowered = format.trim().toLowerCase();
  if (lowered === 'image/png') return 'png';
  if (lowered === 'image/jpeg' || lowered === 'image/jpg') return 'jpg';
  return lowered.length > 0 ? lowered : 'png';
}

/** 把基址拆成「无尾部斜杠的路径 + 已有 query」。 */
function splitBaseUrl(baseUrl: string): { path: string; query: string } {
  const q = baseUrl.indexOf('?');
  if (q < 0) return { path: baseUrl.replace(/\/+$/, ''), query: '' };
  return {
    path: baseUrl.slice(0, q).replace(/\/+$/, ''),
    query: baseUrl.slice(q + 1).replace(/[?&]+$/, ''),
  };
}

// ============================================================
// Provider
// ============================================================

/** ArcGIS MapServer provider 构造参数（同步、显式参数）。 */
export interface ArcGisMapServerImageryProviderOptions {
  /** 服务基址（如 `https://server/arcgis/rest/services/World_Imagery/MapServer`）；可带 query（如 token）。 */
  baseUrl: string;
  /** 瓦片模式元数据（tileInfo）；缺省 / null = 动态 export 模式。 */
  tileInfo?: ArcGisTileInfo | null;
  /** 最高 TileKey 级；瓦片模式缺省由 lods 推导，export 模式缺省 18。 */
  maximumLevel?: number;
  /** 瓦片像素尺寸；瓦片模式缺省 tileInfo.cols，export 模式缺省 256。 */
  tileSize?: number;
  /** 每请求附带的 HTTP 头。 */
  headers?: Record<string, string>;
  /** export 模式 format 参数（缺省 `png`）；瓦片模式忽略。 */
  format?: string;
}

/** {@link ArcGisMapServerImageryProvider.fromUrl} 的选项。 */
export interface ArcGisMapServerFromUrlOptions {
  /** 元数据与瓦片请求共用的 HTTP 头。 */
  headers?: Record<string, string>;
  /** 覆写最高层级。 */
  maximumLevel?: number;
  /** 覆写瓦片尺寸。 */
  tileSize?: number;
  /** export 模式 format 参数（缺省 `png`）。 */
  format?: string;
}

/**
 * ArcGisMapServerImageryProvider - Esri ArcGIS Server MapServer 影像源。
 *
 * - 瓦片模式（`tileInfo` 存在）：`resolveUrl` = `{base}/tile/{level+offset}/{y}/{x}`
 *   （ArcGIS 行 0 在北，不翻转 y；`offset` 见 {@link arcgisLevelOffset}）；
 * - export 模式（无 `tileInfo`）：`resolveUrl` =
 *   `{base}/export?bbox=&bboxSR=3857&imageSR=3857&size=&format=&f=image`，bbox 由
 *   {@link TileKey} 矩形的 Web Mercator 米制边界得到。
 *
 * 取瓦片走 {@link fetchTileBitmap}（失败 resolve null 永不 reject）。
 */
export class ArcGisMapServerImageryProvider implements ImageryProvider {
  readonly url: string;
  readonly maximumLevel: number;
  readonly tileSize: number;
  readonly subdomains: readonly string[] = [];
  readonly headers: Record<string, string> | undefined;
  /** 当前工作模式：`tile` = 缓存瓦片，`export` = 动态出图。 */
  readonly mode: 'tile' | 'export';
  /** ArcGIS 级号 → TileKey 级的偏移（export 模式恒 0）。 */
  readonly levelOffset: number;
  /** 瓦片模式元数据；export 模式为 null。 */
  readonly tileInfo: ArcGisTileInfo | null;
  /** lods 里最小的 ArcGIS `level`（TileKey 0 级对应的 ArcGIS 基准级，再加 levelOffset）。 */
  private readonly baseLodLevel: number;
  private readonly basePath: string;
  private readonly baseQuery: string;
  private readonly format: string;

  constructor(options: ArcGisMapServerImageryProviderOptions) {
    const raw = options.baseUrl.trim();
    if (raw.length === 0) throw new Error('ArcGisMapServerImageryProvider: baseUrl is required');
    this.url = raw;
    const split = splitBaseUrl(raw);
    this.basePath = split.path;
    this.baseQuery = split.query;
    this.headers = options.headers;

    const tileInfo = options.tileInfo ?? null;
    this.baseLodLevel = 0;
    if (tileInfo !== null) {
      if (tileInfo.lods.length === 0) {
        throw new Error('ArcGisMapServerImageryProvider: tileInfo.lods must not be empty');
      }
      if (!Number.isFinite(tileInfo.cols) || tileInfo.cols <= 0) {
        throw new Error('ArcGisMapServerImageryProvider: tileInfo.cols must be a positive number');
      }
      this.mode = 'tile';
      this.tileInfo = tileInfo;
      this.levelOffset = arcgisLevelOffset(tileInfo.lods, tileInfo.cols);
      let first = tileInfo.lods[0];
      for (const lod of tileInfo.lods) {
        if (lod.level < first.level) first = lod;
      }
      this.baseLodLevel = first.level;
      const derivedMax = maximumTileKeyLevel(tileInfo.lods, this.levelOffset, this.baseLodLevel);
      if (derivedMax < 0) {
        throw new Error(
          'ArcGisMapServerImageryProvider: tileInfo.lods does not cover TileKey level 0 ' +
            `(needs ArcGIS level ${this.baseLodLevel + this.levelOffset})`
        );
      }
      this.maximumLevel = options.maximumLevel ?? derivedMax;
      this.tileSize = options.tileSize ?? tileInfo.cols;
      this.format = 'png';
    } else {
      this.mode = 'export';
      this.tileInfo = null;
      this.levelOffset = 0;
      this.maximumLevel = options.maximumLevel ?? 18;
      this.tileSize = options.tileSize ?? 256;
      this.format = normalizeExportFormat(options.format ?? 'png');
    }
  }

  /** 兼容 ImageryProvider 接口：构造函数 / fromUrl 返回前元数据已就绪。 */
  get ready(): boolean {
    return true;
  }

  /** 瓦片 -> ArcGIS 请求 URL（瓦片模式 `{base}/tile/{z}/{y}/{x}`；export 模式拼 bbox）。 */
  resolveUrl(key: TileKey): string {
    const querySuffix = this.baseQuery.length > 0 ? `?${this.baseQuery}` : '';
    if (this.mode === 'tile') {
      const arcgisLevel = this.baseLodLevel + key.level + this.levelOffset;
      return `${this.basePath}/tile/${arcgisLevel}/${key.y}/${key.x}${querySuffix}`;
    }
    const rect = key.rectangle();
    const west = (rect.west * 180) / Math.PI;
    const east = (rect.east * 180) / Math.PI;
    const south = (rect.south * 180) / Math.PI;
    const north = (rect.north * 180) / Math.PI;
    const bbox = [
      lonToMercatorX(west),
      latToMercatorY(south),
      lonToMercatorX(east),
      latToMercatorY(north),
    ].join(',');
    const size = this.tileSize;
    const extra = this.baseQuery.length > 0 ? `&${this.baseQuery}` : '';
    return (
      `${this.basePath}/export?bbox=${bbox}&bboxSR=3857&imageSR=3857` +
      `&size=${size},${size}&format=${this.format}&f=image${extra}`
    );
  }

  /** 取一块瓦片：失败 resolve null（永不 reject），错误告警一次。 */
  async requestTile(key: TileKey): Promise<ImageBitmap | CanvasSurface | null | typeof PLACEHOLDER_TILE> {
    return fetchTileBitmap(this.resolveUrl(key), this.headers, 'ArcGisMapServerImageryProvider', key.key);
  }

  /**
   * 从 MapServer `?f=json` 元数据构造：fetch → {@link parseArcGisMapServerInfo} →
   * 有 `tileInfo` 走瓦片模式，否则走 export 模式；返回 `ready === true` 的 provider。
   *
   * @param baseUrl MapServer 端点（不带 `f=json`；可带已有 query，如 token）
   * @param options headers / maximumLevel / tileSize / format 覆写
   */
  static async fromUrl(
    baseUrl: string,
    options: ArcGisMapServerFromUrlOptions = {}
  ): Promise<ArcGisMapServerImageryProvider> {
    const trimmed = baseUrl.trim();
    if (trimmed.length === 0) throw new Error('ArcGisMapServerImageryProvider: baseUrl is required');
    const clean = trimmed.replace(/[?&]+$/, '');
    const separator = clean.indexOf('?') >= 0 ? '&' : '?';
    const infoUrl = `${clean}${separator}f=json`;
    const response = await fetch(infoUrl, { mode: 'cors', headers: options.headers });
    if (!response.ok) {
      throw new Error(`ArcGisMapServerImageryProvider: metadata request failed (HTTP ${response.status})`);
    }
    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      throw new Error('ArcGisMapServerImageryProvider: metadata response is not valid JSON');
    }
    const info = parseArcGisMapServerInfo(payload);
    return new ArcGisMapServerImageryProvider({
      baseUrl: clean,
      tileInfo: info.tileInfo,
      maximumLevel: options.maximumLevel,
      tileSize: options.tileSize,
      headers: options.headers,
      format: options.format,
    });
  }
}

export default ArcGisMapServerImageryProvider;

