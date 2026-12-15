import { TileKey } from './TileKey';
import { ImageryProvider, PLACEHOLDER_TILE, rotateSubdomain } from './ImageryProvider';
import type { CanvasSurface } from './TopRowBlackFill';
import { isUniformLightGreyTile as detectUniformLightGreyTile } from './UniformLightGreyTile';

export interface XyzImageryProviderOptions {
  /** URL template with `{z}/{x}/{y}` and optional `{s}` placeholders. */
  url: string;
  /** Subdomains for `{s}` rotation. Default: `[]` (no rotation). */
  subdomains?: string[];
  /** Highest available level. Default: 18 */
  maximumLevel?: number;
  /** Native tile size in pixels. Default: 256 */
  tileSize?: number;
  /** Auth headers sent with every tile request (P1-F，如 Authorization: Bearer）。 */
  headers?: Record<string, string>;
  /**
   * 占位图判定（同步）：每张瓦片解码后调用，返回 true 表示这张图是「此级别下
   * 无影像」一类的占位图——`requestTile` 不把它交出去，改返
   * `PLACEHOLDER_TILE`，影像层据此在该处停止细化。
   *
   * 不配 = 不判定（OSM 等通用源没有这种占位图）。现成的判定见
   * {@link XyzImageryProvider.isUniformLightGreyTile}（天地图浅灰占位图）。
   * 判定函数抛错按「取瓦片失败」处理（requestTile 仍然永不 reject）。
   */
  isPlaceholderTile?: (image: ImageBitmap | CanvasSurface) => boolean;
}

/**
 * XyzImageryProvider - Standard XYZ tile service (OSM-style).
 *
 * Fetches each tile with `fetch` → `blob` → `createImageBitmap`. Any failure
 * resolves to `null` (never rejects), so the caller can skip the tile and
 * keep rendering with a parent tile instead.
 */
export class XyzImageryProvider implements ImageryProvider {
  readonly url: string;
  readonly maximumLevel: number;
  readonly tileSize: number;
  readonly subdomains: readonly string[];
  readonly headers: Record<string, string> | undefined;
  readonly isPlaceholderTile: ((image: ImageBitmap | CanvasSurface) => boolean) | undefined;

  constructor(options: XyzImageryProviderOptions) {
    this.url               = options.url;
    this.subdomains        = options.subdomains ?? [];
    this.maximumLevel      = options.maximumLevel ?? 18;
    this.tileSize          = options.tileSize ?? 256;
    this.headers           = options.headers;
    this.isPlaceholderTile = options.isPlaceholderTile;
  }

  /**
   * 通用「浅灰占位图」判定（实现与数据依据见 UniformLightGreyTile.ts）。
   * 挂成静态属性是为了让示例页经 `engine.XyzImageryProvider.isUniformLightGreyTile`
   * 取用——页面只拿得到 `engine` 命名空间，不必新增 import 路径。
   */
  static readonly isUniformLightGreyTile = detectUniformLightGreyTile;

  /** Built-in Open Street Map raster tile preset. */
  static osm(): XyzImageryProvider {
    return new XyzImageryProvider({
      // {s} is a subdomain (DNS-level CNAME), NOT a path segment.
      url:          'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
      subdomains:   ['a', 'b', 'c'],
      maximumLevel: 19,
      tileSize:     256,
    });
  }

  /**
   * Built-in 天地图 (TianDiTu) raster tile preset.
   *
   * `layer` picks the map style: 'img' 卫星影像 | 'vec' 矢量底图 | 'cia' 影像注记
   * | 'cva' 矢量注记. Tiles use the Web-Mercator (w) tile matrix set via the
   * DataServer endpoint, which serves `image/*` payloads with CORS enabled.
   */
  static tianditu(tk: string, layer: 'img' | 'vec' | 'cia' | 'cva' = 'img'): XyzImageryProvider {
    return new XyzImageryProvider({
      // DataServer 形式：浏览器端 key（服务端 IP 校验会拒绝，必须浏览器 Referer/UA）
      // tk 转义与 demo-utils withTiandituToken 一致（十六进制 token 无行为变化）。
      url:          `https://t{s}.tianditu.gov.cn/DataServer?T=${layer}_w&x={x}&y={y}&l={z}&tk=${encodeURIComponent(tk)}`,
      subdomains:   ['0', '1', '2', '3', '4', '5', '6', '7'],
      maximumLevel: 18,
      tileSize:     256,
      // 天地图在没有高清影像覆盖的区域（渤海湾等海域实测）从 L15 起返回同一张
      // 浅灰「此级别下无影像」占位图。近景选层会一路细分到 L18，不识别的话
      // 这些区域的近景整片变成灰白块；识别后停在该级、保留上一层真实影像。
      isPlaceholderTile: detectUniformLightGreyTile,
    });
  }

  get ready(): boolean {
    // XYZ services need no metadata negotiation — ready immediately.
    return true;
  }

  /** Substitute `{z}/{x}/{y}/{s}` into the URL template. */
  resolveUrl(key: TileKey): string {
    let url = this.url
      .replace('{z}', String(key.level))
      .replace('{x}', String(key.x))
      .replace('{y}', String(key.y));
    if (this.subdomains.length > 0) {
      url = url.replace('{s}', rotateSubdomain(this.subdomains, key));
    }
    return url;
  }

  /**
   * Fetch one tile. Resolves `null` on network error, non-2xx status or
   * decode failure (errors are logged once per tile, never thrown).
   * 解码后的图被 {@link isPlaceholderTile} 判为占位图时改返
   * `PLACEHOLDER_TILE`（这张图随即释放，不外传）。
   */
  async requestTile(key: TileKey): Promise<ImageBitmap | typeof PLACEHOLDER_TILE | null> {
    // 位图引用放在 try 外：解码成功后若判定抛错，catch 里还能把它释放掉。
    let bitmap: ImageBitmap | null = null;
    try {
      const response = await fetch(this.resolveUrl(key), {
        mode: 'cors',
        headers: this.headers,
      });
      if (!response.ok) {
        console.warn(
          `XyzImageryProvider: tile ${key.key} HTTP ${response.status}`
        );
        return null;
      }
      const blob = await response.blob();
      bitmap = await createImageBitmap(blob);
      // 占位图判定（同步，解码之后、返回之前）：命中就不把这张图交出去——
      // 位图随即释放，改返哨兵让影像层把它和「取瓦片失败」区分开。
      if (this.isPlaceholderTile !== undefined && this.isPlaceholderTile(bitmap)) {
        bitmap.close();
        return PLACEHOLDER_TILE;
      }
      return bitmap;
    } catch (error) {
      if (bitmap !== null) bitmap.close();
      console.warn(`XyzImageryProvider: tile ${key.key} failed`, error);
      return null;
    }
  }
}

export default XyzImageryProvider;
