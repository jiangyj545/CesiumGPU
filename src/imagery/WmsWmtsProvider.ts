/**
 * WmsWmtsProvider.ts - OGC WMS 1.1.1/1.3.0 与 WMTS 1.0.0 影像提供器。
 *
 * URL 构造器是纯函数（buildWmsTileUrl / buildWmtsTileUrl，便于单测），Provider
 * 包装它们并复用 XyzImageryProvider 同款的取瓦片管线（fetch -> blob ->
 * createImageBitmap，任何失败 resolve null 永不 reject，调用方跳过并沿用父瓦片）。
 *
 * WMS 1.3.0 按 OGC 06-042 轴序规则：EPSG:4326 的 BBOX 是 lat,lon（CRS 轴序），
 * 1.1.1 的 BBOX 永远是 minx,miny,maxx,maxy（不随 CRS 轴序翻转）。
 * EPSG:3857（Web Mercator）BBOX 单位是米，两种版本同序。
 *
 * 另含国内主流底图 URL 模板预设 ChinaBasemapPresets（高德/腾讯底图走 GCJ-02
 * 坐标系，直接铺在 WGS84 球上会有数十至数百米偏移）与坐标纠偏纯函数
 * （WGS84/GCJ02/BD09 互转）。
 */
import { TileKey } from './TileKey';
import { ImageryProvider, PLACEHOLDER_TILE } from './ImageryProvider';
import type { CanvasSurface } from './TopRowBlackFill';
import { XyzImageryProvider } from './XyzImageryProvider';
import { buildGetCapabilitiesUrl, parseWmtsCapabilities, resolveWmtsRequest } from './WmtsCapabilities';
import type { WmtsFromUrlOptions } from './WmtsCapabilities';

// ============================================================
// 坐标纠偏纯函数（WGS84/GCJ-02/BD-09）
// ============================================================

/** WGS84 长半轴（米），GCJ-02 偏移公式的输入。 */
const GCJ_SEMI_MAJOR = 6378245.0;
/** GCJ-02 偏移公式使用的第一偏心率平方。 */
const GCJ_EE = 0.006693421622965943;
/** GCJ-02/BD-09 扩展算法里经纬度乘 3000 转弧度的常数。 */
const X_PI = (Math.PI * 3000.0) / 180.0;
/** 弧度转度。 */
const RAD2DEG = 180.0 / Math.PI;

/** GCJ-02 偏移公式的纬度扰动项。 */
function transformLat(x: number, y: number): number {
  let ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * Math.sqrt(Math.abs(x));
  ret += (20.0 * Math.sin(6.0 * x * Math.PI) + 20.0 * Math.sin(2.0 * x * Math.PI)) * 2.0 / 3.0;
  ret += (20.0 * Math.sin(y * Math.PI) + 40.0 * Math.sin(y / 3.0 * Math.PI)) * 2.0 / 3.0;
  ret += (160.0 * Math.sin(y / 12.0 * Math.PI) + 320.0 * Math.sin(y * Math.PI / 30.0)) * 2.0 / 3.0;
  return ret;
}

/** GCJ-02 偏移公式的经度扰动项。 */
function transformLon(x: number, y: number): number {
  let ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.2 * Math.sqrt(Math.abs(x));
  ret += (20.0 * Math.sin(6.0 * x * Math.PI) + 20.0 * Math.sin(2.0 * x * Math.PI)) * 2.0 / 3.0;
  ret += (20.0 * Math.sin(x * Math.PI) + 40.0 * Math.sin(x / 3.0 * Math.PI)) * 2.0 / 3.0;
  ret += (150.0 * Math.sin(x / 12.0 * Math.PI) + 300.0 * Math.sin(x / 30.0 * Math.PI)) * 2.0 / 3.0;
  return ret;
}

/**
 * 粗判经纬度是否落在中国大陆范围矩形（含港澳台）内。
 * 粗矩形外必然无 GCJ-02 偏移；粗矩形内不必然在陆地上（海域边缘点会被多纠
 * 一次偏，误差可忽略），反向函数对粗矩形外的点原样返回。
 */
export function isInChinaBBox(lon: number, lat: number): boolean {
  return (
    lon >= 72.004 && lon <= 137.8347 &&
    lat >= 0.8293 && lat <= 55.8271
  );
}

/**
 * WGS84 -> GCJ-02（火星坐标，高德/腾讯底图使用的坐标系）。
 * 标准 eviltransform 算法：在 (lon-105, lat-35) 处求扰动，再用椭球子午线弧长
 * 因子把扰动换算成度。境外点（粗矩形外）原样返回。
 *
 * @returns `[lon, lat]`（度）
 */
export function wgs84ToGcj02(lon: number, lat: number): [number, number] {
  if (!isInChinaBBox(lon, lat)) return [lon, lat];
  const dLat = transformLat(lon - 105.0, lat - 35.0);
  const dLon = transformLon(lon - 105.0, lat - 35.0);
  const radLat = (lat / 180.0) * Math.PI;
  let magic = Math.sin(radLat);
  magic = 1 - GCJ_EE * magic * magic;
  const sqrtMagic = Math.sqrt(magic);
  const offsetLat = (dLat * 180.0) / ((GCJ_SEMI_MAJOR * (1 - GCJ_EE)) / (magic * sqrtMagic) * Math.PI);
  const offsetLon = (dLon * 180.0) / (GCJ_SEMI_MAJOR / sqrtMagic * Math.cos(radLat) * Math.PI);
  return [lon + offsetLon, lat + offsetLat];
}

/**
 * GCJ-02 -> WGS84 精确反算：不动点迭代 w_{k+1} = w_k - (gcj(w_k) - g)，
 * 收敛准则 |delta| < 1e-9 度，上限 30 次（偏移函数对坐标的导数远小于 1，
 * 实测北京点 5 次内收敛到 1e-10 度）。境外点原样返回。
 *
 * @returns `[lon, lat]`（度），往返误差 < 1e-6 度
 */
export function gcj02ToWgs84(lon: number, lat: number): [number, number] {
  if (!isInChinaBBox(lon, lat)) return [lon, lat];
  let wLon = lon;
  let wLat = lat;
  for (let i = 0; i < 30; i++) {
    const [gLon, gLat] = wgs84ToGcj02(wLon, wLat);
    const dLon = gLon - lon;
    const dLat = gLat - lat;
    if (Math.abs(dLon) < 1e-9 && Math.abs(dLat) < 1e-9) break;
    wLon -= dLon;
    wLat -= dLat;
  }
  return [wLon, wLat];
}

/** GCJ-02 -> BD-09（百度坐标系）：极坐标变换加平移。 */
export function gcj02ToBd09(lon: number, lat: number): [number, number] {
  const z = Math.sqrt(lon * lon + lat * lat) + 0.00002 * Math.sin(lat * X_PI);
  const theta = Math.atan2(lat, lon) + 0.000003 * Math.cos(lon * X_PI);
  return [z * Math.cos(theta) + 0.0065, z * Math.sin(theta) + 0.006];
}

/** BD-09 -> GCJ-02：gcj02ToBd09 的精确逆变换。 */
export function bd09ToGcj02(lon: number, lat: number): [number, number] {
  const x = lon - 0.0065;
  const y = lat - 0.006;
  const z = Math.sqrt(x * x + y * y) - 0.00002 * Math.sin(y * X_PI);
  const theta = Math.atan2(y, x) - 0.000003 * Math.cos(x * X_PI);
  return [z * Math.cos(theta), z * Math.sin(theta)];
}

/** WGS84 -> BD-09 = WGS84->GCJ-02->BD-09。 */
export function wgs84ToBd09(lon: number, lat: number): [number, number] {
  const [gLon, gLat] = wgs84ToGcj02(lon, lat);
  return gcj02ToBd09(gLon, gLat);
}

/** BD-09 -> WGS84 = BD-09->GCJ-02->（迭代反算）WGS84。 */
export function bd09ToWgs84(lon: number, lat: number): [number, number] {
  const [gLon, gLat] = bd09ToGcj02(lon, lat);
  return gcj02ToWgs84(gLon, gLat);
}

// ============================================================
// Web Mercator 米制投影（EPSG:3857 BBOX 用）
// ============================================================

/** EPSG:3857 半周长（米）：经度到米的线性因子。 */
const WEB_MERCATOR_HALF_CIRCUMFERENCE = 20037508.342789244;

/** 经度（度）-> EPSG:3857 X（米）。 */
export function lonToMercatorX(lon: number): number {
  return (lon / 180.0) * WEB_MERCATOR_HALF_CIRCUMFERENCE;
}

/** 纬度（度）-> EPSG:3857 Y（米）。 */
export function latToMercatorY(lat: number): number {
  return Math.log(Math.tan((90.0 + lat) * Math.PI / 360.0)) / Math.PI * WEB_MERCATOR_HALF_CIRCUMFERENCE;
}

// ============================================================
// WMS GetMap URL 构造器（纯函数）
// ============================================================

/** 追加 extraParams（容忍前导 &，按 URL 是否已有 `?` 选择分隔符）。 */
function appendExtraParams(url: string, extraParams: string | undefined): string {
  if (!extraParams) return url;
  const trimmed = extraParams.trim().replace(/^&+/, '');
  if (trimmed.length === 0) return url;
  const sep = !url.includes('?') ? '?' : url.endsWith('?') || url.endsWith('&') ? '' : '&';
  return url + sep + trimmed;
}

/** WMS GetMap URL 参数集。 */
export interface WmsTileUrlOptions {
  /** 服务端点（不含 query，如 https://host/geoserver/wms）。 */
  baseUrl: string;
  /** WMS 版本：'1.1.1' 或 '1.3.0'。 */
  version: '1.1.1' | '1.3.0';
  /** 图层名（逗号分隔多层）。 */
  layers: string;
  /** 坐标系：EPSG:3857（米制 Web Mercator）或 EPSG:4326（经纬度）。 */
  crs: 'EPSG:3857' | 'EPSG:4326';
  /** 样式（WMS 1.3.0 必填参数，可为空串）。 */
  styles?: string;
  /** 图像格式，如 image/png。 */
  format: string;
  /** 是否透明底。 */
  transparent?: boolean;
  /** 出图像素尺寸（宽=高）。 */
  width?: number;
  /** 已编码好的附加 query 串（如 'token=xx&exceptions=application/json'），原样追加。 */
  extraParams?: string;
}

/**
 * 纯 URL 构造器：Web Mercator 瓦片 -> WMS GetMap URL。
 *
 * 轴序规则（WMS 1.1.1 vs 1.3.0）：
 * - 1.1.1 参数名 `SRS`，BBOX 永远 `minx,miny,maxx,maxy`（x,y 序，不随轴序翻转）；
 *   EPSG:4326 下 minx=经度、miny=纬度。
 * - 1.3.0 参数名 `CRS`；EPSG:4326 的 BBOX 翻成 `lat,lon`；
 *   EPSG:3857 轴序本来就是 lon,lat，不翻。
 */
export function buildWmsTileUrl(tileKey: TileKey, options: WmsTileUrlOptions): string {
  const rect = tileKey.rectangle();
  const wms13 = options.version === '1.3.0';
  const crs = options.crs === 'EPSG:3857' ? 'EPSG:3857' : 'EPSG:4326';
  let bbox: string;
  if (crs === 'EPSG:4326') {
    const west = rect.west * RAD2DEG;
    const east = rect.east * RAD2DEG;
    const south = rect.south * RAD2DEG;
    const north = rect.north * RAD2DEG;
    bbox = wms13
      ? `${south},${west},${north},${east}`
      : `${west},${south},${east},${north}`;
  } else {
    const x0 = lonToMercatorX(rect.west * RAD2DEG);
    const x1 = lonToMercatorX(rect.east * RAD2DEG);
    const y0 = latToMercatorY(rect.south * RAD2DEG);
    const y1 = latToMercatorY(rect.north * RAD2DEG);
    bbox = `${x0},${y0},${x1},${y1}`;
  }
  const size = options.width ?? 256;
  const params: string[] = [
    'SERVICE=WMS',
    `VERSION=${options.version}`,
    'REQUEST=GetMap',
    `LAYERS=${options.layers}`,
    `STYLES=${options.styles ?? ''}`,
    `FORMAT=${options.format}`,
    `${wms13 ? 'CRS' : 'SRS'}=${crs}`,
    `BBOX=${bbox}`,
    `WIDTH=${size}&HEIGHT=${size}`,
    `TRANSPARENT=${options.transparent ? 'TRUE' : 'FALSE'}`,
  ];
  return appendExtraParams(`${options.baseUrl}?${params.join('&')}`, options.extraParams);
}

// ============================================================
// WMS 影像提供器
// ============================================================

/** WmsImageryProvider 构造参数。 */
export interface WmsImageryProviderOptions extends WmsTileUrlOptions {
  /** 最高层级。缺省 18。 */
  maximumLevel?: number;
  /** 瓦片像素尺寸。缺省 256。 */
  tileSize?: number;
  /** 每请求附带的 HTTP 头（如 Authorization）。 */
  headers?: Record<string, string>;
}

/**
 * WmsImageryProvider - OGC WMS GetMap 影像源（ImageryProvider 实现）。
 *
 * resolveUrl 走纯函数 buildWmsTileUrl；requestTile 复用 XyzImageryProvider
 * 同款管线：fetch -> blob -> createImageBitmap，任何失败 resolve null 永不
 * reject，错误只告警一次（含瓦片键与状态）。
 */
export class WmsImageryProvider implements ImageryProvider {
  readonly url: string;
  readonly maximumLevel: number;
  readonly tileSize: number;
  readonly subdomains: readonly string[] = [];
  readonly headers: Record<string, string> | undefined;
  private readonly options: WmsTileUrlOptions;

  constructor(options: WmsImageryProviderOptions) {
    this.url = options.baseUrl;
    this.maximumLevel = options.maximumLevel ?? 18;
    this.tileSize = options.tileSize ?? 256;
    this.headers = options.headers;
    this.options = { ...options };
    if (!this.options.width) this.options.width = this.tileSize;
  }

  /** 兼容 ImageryProvider 接口：WMS 无元数据协商，就绪即真。 */
  get ready(): boolean {
    return true;
  }

  /** 瓦片 -> GetMap URL（纯函数委托）。 */
  resolveUrl(key: TileKey): string {
    return buildWmsTileUrl(key, this.options);
  }

  /** 取一块瓦片：失败 resolve null（永不 reject），错误告警一次。 */
  async requestTile(key: TileKey): Promise<ImageBitmap | CanvasSurface | null | typeof PLACEHOLDER_TILE> {
    let bitmap: ImageBitmap | null = null;
    try {
      const response = await fetch(this.resolveUrl(key), {
        mode: 'cors',
        headers: this.headers,
      });
      if (!response.ok) {
        console.warn(`WmsImageryProvider: tile ${key.key} HTTP ${response.status}`);
        return null;
      }
      const blob = await response.blob();
      bitmap = await createImageBitmap(blob);
      return bitmap;
    } catch (error) {
      if (bitmap !== null) bitmap.close();
      console.warn(`WmsImageryProvider: tile ${key.key} failed`, error);
      return null;
    }
  }
}

// ============================================================
// WMTS GetTile URL 构造器（纯函数）与影像提供器
// ============================================================

/** WMTS GetTile URL 参数集。 */
export interface WmtsTileUrlOptions {
  /** 服务端点（KVP 不含 query；REST 模式 = 规范路径前缀）。 */
  baseUrl: string;
  /** 'kvp' = 标准 KVP（?SERVICE=WMTS&...）；'rest' = RESTful 路径段。 */
  mode: 'kvp' | 'rest';
  /** 图层名。 */
  layer: string;
  /** 样式名（WMTS 恒必填，缺省 'default'）。 */
  style?: string;
  /** 矩阵集 ID，如 'EPSG:3857' / 'w' / 'c'（天地图）。 */
  tileMatrixSetID: string;
  /** 每层级的 TileMatrix 标签（缺省 String(level)；星图地球用 n{z} 等）。 */
  tileMatrixLabels?: string[];
  /** 图像格式，如 image/png。 */
  format: string;
  /** 已编码好的附加 query 串，原样追加（KVP 拼进 query；REST 作 ?query）。 */
  extraParams?: string;
  /**
   * REST 模式 URL 模板覆写：支持 `{x}`/`{y}`/`{ext}` 与矩阵占位符——
   * `{z}` 替换为层级数字，`{TileMatrix}` 替换为 `tileMatrixLabels[level]`
   * （能力文档协商出的模板用后者，以支持非数字矩阵标识如 `EPSG:3857:0`）。
   * （注意 REST 规范路径序是 矩阵集/矩阵/行/列 = tileMatrixSetID/{TileMatrix}/{y}/{x}。）
   * 给定时直接按模板替换；不给定按 OGC WMTS REST 规范拼 canonical 路径。
   */
  urlTemplate?: string;
  /** 最高层级。缺省 18。 */
  maximumLevel?: number;
  /** 瓦片像素尺寸。缺省 256。 */
  tileSize?: number;
  /** 每请求附带的 HTTP 头。 */
  headers?: Record<string, string>;
}

/** 图像格式 -> REST 路径扩展名（未知格式回退 'png'）。 */
export function wmtsFormatExtension(format: string): string {
  const sub = format.toLowerCase().split(';')[0].trim();
  if (sub === 'image/jpeg' || sub === 'image/jpg') return 'jpg';
  if (sub === 'image/png') return 'png';
  if (sub === 'image/webp') return 'webp';
  if (sub === 'image/gif') return 'gif';
  return 'png';
}

/**
 * 纯 URL 构造器：Web Mercator 瓦片 -> WMTS GetTile URL。
 *
 * - KVP: `?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=..&STYLE=..&FORMAT=..&
 *   TileMatrixSet=..&TileMatrix=..&TileRow=y&TileCol=x`
 * - REST: `{base}/{layer}/{style}/{tms}/{z}/{y}/{x}.{ext}`（OGC 规范路径序），
 *   或 urlTemplate 覆写（{z}/{y}/{x}/{ext} 占位符）。
 */
export function buildWmtsTileUrl(tileKey: TileKey, options: WmtsTileUrlOptions): string {
  const style = options.style ?? 'default';
  const label = options.tileMatrixLabels
    ? options.tileMatrixLabels[tileKey.level] ?? String(tileKey.level)
    : String(tileKey.level);
  const ext = wmtsFormatExtension(options.format);
  if (options.mode === 'rest') {
    if (options.urlTemplate) {
      const path = options.urlTemplate.replace(/\{(z|y|x|ext|TileMatrix)\}/g, (match, name: string) => {
        switch (name) {
          case 'z': return String(tileKey.level);
          case 'TileMatrix': return label;
          case 'y': return String(tileKey.y);
          case 'x': return String(tileKey.x);
          case 'ext': return ext;
          default: return match;
        }
      });
      return appendExtraParams(path, options.extraParams);
    }
    const base = options.baseUrl.endsWith('/') ? options.baseUrl.slice(0, -1) : options.baseUrl;
    const path = `${base}/${encodeURIComponent(options.layer)}/${encodeURIComponent(style)}/` +
      `${encodeURIComponent(options.tileMatrixSetID)}/${label}/${tileKey.y}/${tileKey.x}.${ext}`;
    return appendExtraParams(path, options.extraParams);
  }
  const params: string[] = [
    'SERVICE=WMTS',
    'REQUEST=GetTile',
    'VERSION=1.0.0',
    `LAYER=${options.layer}`,
    `STYLE=${style}`,
    `FORMAT=${options.format}`,
    `TileMatrixSet=${options.tileMatrixSetID}`,
    `TileMatrix=${label}`,
    `TileRow=${tileKey.y}`,
    `TileCol=${tileKey.x}`,
  ];
  return appendExtraParams(`${options.baseUrl}?${params.join('&')}`, options.extraParams);
}

/** WmtsImageryProvider 构造参数 = WmtsTileUrlOptions 全集。 */
export type WmtsImageryProviderOptions = WmtsTileUrlOptions;

/** {@link WmtsImageryProvider.fromUrl} 的选项（来自 WmtsCapabilities）。 */
export type { WmtsFromUrlOptions } from './WmtsCapabilities';

/** 从服务 URL 里取 host 作服务名的兜底（能力文档缺标题时用于错误文案，不带 query）。 */
function serviceNameFromUrl(url: string): string {
  const match = /^[a-z][a-z0-9+.-]*:\/\/([^/?#]+)/i.exec(url.trim());
  return match !== null && match[1].length > 0 ? match[1] : 'WMTS service';
}

/**
 * WmtsImageryProvider - OGC WMTS GetTile 影像源（ImageryProvider 实现）。
 * KVP 与 RESTful 两种模式；取瓦片管线同 XyzImageryProvider（失败 resolve
 * null 永不 reject，错误告警一次）。
 *
 * 需要自动协商（读取 GetCapabilities 文档选层/样式/格式/矩阵集）时用
 * {@link WmtsImageryProvider.fromUrl}；构造函数保持同步、显式参数。
 */
export class WmtsImageryProvider implements ImageryProvider {
  readonly url: string;
  readonly maximumLevel: number;
  readonly tileSize: number;
  readonly subdomains: readonly string[] = [];
  readonly headers: Record<string, string> | undefined;
  private readonly options: WmtsTileUrlOptions;

  constructor(options: WmtsImageryProviderOptions) {
    this.url = options.baseUrl;
    this.maximumLevel = options.maximumLevel ?? 18;
    this.tileSize = options.tileSize ?? 256;
    this.headers = options.headers;
    this.options = { ...options };
  }

  /**
   * 自动协商工厂：fetch GetCapabilities → 解析 → 选层/样式/格式/矩阵集 →
   * 返回 `ready === true` 的 {@link WmtsImageryProvider}。
   *
   * 能力文档缺层（请求的层不存在）、缺有效矩阵集、或仅支持非 Web Mercator 矩阵集时
   * reject，错误文案带服务名与可选图层列表。协商期告警经 `console.warn` 输出。
   *
   * @param url WMTS 服务端点（如 `https://host/wmts`）
   * @param options 协商覆写（layer / style / format / tileMatrixSet / mode / headers 等）
   */
  static async fromUrl(url: string, options: WmtsFromUrlOptions = {}): Promise<WmtsImageryProvider> {
    const capabilitiesUrl = buildGetCapabilitiesUrl(url);
    const response = await fetch(capabilitiesUrl, { mode: 'cors', headers: options.headers });
    if (!response.ok) {
      throw new Error(`WmtsImageryProvider: GetCapabilities request failed (HTTP ${response.status})`);
    }
    const xml = await response.text();
    const caps = parseWmtsCapabilities(xml);
    if (caps.serviceTitle.length === 0) caps.serviceTitle = serviceNameFromUrl(url);
    const { headers, maximumLevel: maxOverride, tileSize, ...resolveOptions } = options;
    const resolved = resolveWmtsRequest(caps, { ...resolveOptions, baseUrl: url });
    for (const warning of resolved.warnings) {
      console.warn(`WmtsImageryProvider: ${warning}`);
    }
    return new WmtsImageryProvider({
      ...resolved.options,
      maximumLevel: maxOverride ?? resolved.maximumLevel,
      tileSize: tileSize ?? 256,
      headers,
    });
  }

  /** 兼容 ImageryProvider 接口：WMTS 无元数据协商，就绪即真。 */
  get ready(): boolean {
    return true;
  }

  /** 瓦片 -> GetTile URL（纯函数委托）。 */
  resolveUrl(key: TileKey): string {
    return buildWmtsTileUrl(key, this.options);
  }

  /** 取一块瓦片：失败 resolve null（永不 reject），错误告警一次。 */
  async requestTile(key: TileKey): Promise<ImageBitmap | CanvasSurface | null | typeof PLACEHOLDER_TILE> {
    let bitmap: null | ImageBitmap = null;
    try {
      const response = await fetch(this.resolveUrl(key), {
        mode: 'cors',
        headers: this.headers,
      });
      if (!response.ok) {
        console.warn(`WmtsImageryProvider: tile ${key.key} HTTP ${response.status}`);
        return null;
      }
      const blob = await response.blob();
      bitmap = await createImageBitmap(blob);
      return bitmap;
    } catch (error) {
      if (bitmap !== null) bitmap.close();
      console.warn(`WmtsImageryProvider: tile ${key.key} failed`, error);
      return null;
    }
  }
}

// ============================================================
// 国内主流底图 URL 模板预设
// ============================================================

/**
 * 国内主流底图 URL 模板预设工厂。
 *
 * 高德/腾讯底图是 GCJ-02 坐标系：直接铺在 WGS84 球上会有数十到数百米偏移，
 * 需要配合本文件的纠偏函数使用（天地图 CGCS2000 民用与 WGS84 差异厘米级，
 * 可当 WGS84 用）。腾讯模板是社区流传写法，星图地球需注册 token，均未实测
 * 可用性与合规性，生产使用请自行确认。
 */
export const ChinaBasemapPresets = {
  /** 高德卫星影像（GCJ-02，style=6）。subdomains 1-4。 */
  amapSatellite(): XyzImageryProvider {
    return new XyzImageryProvider({
      url: 'https://webst0{s}.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}',
      subdomains: ['1', '2', '3', '4'],
      maximumLevel: 18,
      tileSize: 256,
    });
  },
  /** 高德矢量图（GCJ-02，style=7）。subdomains 1-4。 */
  amapVector(): XyzImageryProvider {
    return new XyzImageryProvider({
      url: 'https://webst0{s}.is.autonavi.com/appmaptile?style=7&x={x}&y={y}&z={z}',
      subdomains: ['1', '2', '3', '4'],
      maximumLevel: 18,
      tileSize: 256,
    });
  },
  /** 腾讯地图（GCJ-02，社区模板）。subdomains 0-3。 */
  tencent(): XyzImageryProvider {
    return new XyzImageryProvider({
      url: 'https://rt{s}.map.gtimg.com/realtimenetworkmstyle=0&version=0&style=7&x={x}&y={y}&z={z}',
      subdomains: ['0', '1', '2', '3'],
      maximumLevel: 16,
      tileSize: 256,
    });
  },
  /** 星图地球影像（需 token，社区模板，RESTful WMTS）。 */
  geovisImage(token: string): WmtsImageryProvider {
    return new WmtsImageryProvider({
      mode: 'rest',
      baseUrl: 'https://tiles1.geovisearth.com/base/v1/img/rest',
      layer: 'img',
      style: 'default',
      tileMatrixSetID: 'w',
      tileMatrixLabels: ['n0','n1','n2','n3','n4','n5','n6','n7','n8','n9','n10','n11','n12','n13','n14','n15','n16','n17','n18'],
      format: 'image/webp',
      extraParams: `token=${token}`,
    });
  },
  /** 天地图（WGS84/CGCS2000，无纠偏需要）。 */
  tianditu(tk: string, layer: 'img' | 'vec' | 'cia' | 'cva' = 'img'): XyzImageryProvider {
    return XyzImageryProvider.tianditu(tk, layer);
  },
};
