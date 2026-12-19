/**
 * BingMapsImageryProvider.ts - Microsoft Bing Maps 影像提供器（需 API key）。
 *
 * 大白话：Bing 先用你的 key 换一份「元数据」（瓦片 URL 模板、子域、最大层级），
 * 之后每块瓦片按「quadkey」编号去取。没有 key 直接报错、一个请求都不发。
 *
 * 专业术语：
 * - **Imagery Metadata**：`https://dev.virtualearth.net/REST/v1/Imagery/Metadata/{imagerySet}?...&key=...`
 *   返回 `resourceSets[0].resources[0]`，含 `imageUrl`（带 `{quadkey}` 占位）、
 *   `imageUrlSubdomains`、`imageWidth`、`zoomMax`。
 * - **quadkey**：Bing 把 z/x/y 编成一个字符串；每级两位二进制（y 位 ×2 + x 位）转成 0–3
 *   的数字，自高位到低位拼接（见 {@link quadkeyFromTile}）。
 * - **imagerySet**：影像集，如 `Aerial`、`AerialWithLabels`、`Road`。
 *
 * key 只用于元数据请求 URL，不进入 provider 字段、错误文案与日志。
 * 纯函数（{@link parseBingMetadata} / {@link quadkeyFromTile}）node 可测；
 * `fromApiKey` 走 fetch（可 mock）。
 */
import { TileKey } from './TileKey';
import { ImageryProvider, PLACEHOLDER_TILE, rotateSubdomain } from './ImageryProvider';
import type { CanvasSurface } from './TopRowBlackFill';
import { fetchTileBitmap } from './fetchTileBitmap';

// ============================================================
// 元数据解析与 quadkey（纯函数）
// ============================================================

/** 解析后的 Bing 影像元数据。 */
export interface BingMetadata {
  /** 瓦片 URL 模板，必含 `{quadkey}`；可含 `{s}` / `{subdomain}` / `{culture}`。 */
  imageUrl: string;
  /** 可轮换的子域列表（`imageUrlSubdomains`）。 */
  subdomains: string[];
  /** 瓦片像素宽（`imageWidth`）。 */
  tileSize: number;
  /** 瓦片像素高（`imageHeight`，缺省同宽）。 */
  imageHeight: number;
  /** 最大层级（`zoomMax`）。 */
  maximumLevel: number;
}

/** 非数组对象判定。 */
function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/** 读取正数数字字段（非法返回 undefined）。 */
function positiveNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined;
}

/**
 * 解析 Bing Imagery Metadata 响应（纯函数，接受对象或 JSON 文本）。
 * 缺 `resourceSets` / `resources` / `imageUrl` / `imageWidth` / `zoomMax`，或 `imageUrl`
 * 不含 `{quadkey}`，均抛错。
 *
 * @param json 元数据对象或 JSON 文本
 */
export function parseBingMetadata(json: unknown): BingMetadata {
  let data: unknown = json;
  if (typeof json === 'string') {
    try {
      data = JSON.parse(json);
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      throw new Error(`parseBingMetadata: invalid JSON (${reason})`);
    }
  }
  const root = asRecord(data);
  if (root === null) throw new Error('parseBingMetadata: expected a JSON object');
  const resourceSets = root.resourceSets;
  if (!Array.isArray(resourceSets) || resourceSets.length === 0) {
    throw new Error('parseBingMetadata: missing resourceSets');
  }
  const set = asRecord(resourceSets[0]);
  if (set === null) throw new Error('parseBingMetadata: resourceSets[0] is not an object');
  const resources = set.resources;
  if (!Array.isArray(resources) || resources.length === 0) {
    throw new Error('parseBingMetadata: missing resources');
  }
  const resource = asRecord(resources[0]);
  if (resource === null) throw new Error('parseBingMetadata: resources[0] is not an object');

  const imageUrl = typeof resource.imageUrl === 'string' ? resource.imageUrl.trim() : '';
  if (imageUrl.length === 0) throw new Error('parseBingMetadata: missing imageUrl');
  if (!imageUrl.includes('{quadkey}')) {
    throw new Error('parseBingMetadata: imageUrl must contain {quadkey}');
  }
  const imageWidth = positiveNumber(resource.imageWidth);
  if (imageWidth === undefined) throw new Error('parseBingMetadata: missing or invalid imageWidth');
  const imageHeight = positiveNumber(resource.imageHeight) ?? imageWidth;
  const zoomMax = positiveNumber(resource.zoomMax);
  if (zoomMax === undefined) throw new Error('parseBingMetadata: missing or invalid zoomMax');
  const subdomains = Array.isArray(resource.imageUrlSubdomains)
    ? resource.imageUrlSubdomains.filter(
        (s): s is string => typeof s === 'string' && s.length > 0
      )
    : [];

  return {
    imageUrl,
    subdomains,
    tileSize: imageWidth,
    imageHeight,
    maximumLevel: Math.floor(zoomMax),
  };
}

/**
 * Bing quadkey：自高位到低位，每级取 `(yBit << 1) | xBit` 的数字拼接。
 * 例：`(3, 3, 5)` → `213`，`(3, 0, 0)` → `000`，`(0, 0, 0)` → 空串。
 *
 * 红-proof：若把 y/x 位序写反（`(xBit << 1) | yBit`），`(3, 3, 5)` 会得到 `231` 而非 `213`。
 *
 * @param z 层级（非负整数）
 * @param x 列（`[0, 2^z - 1]` 内整数）
 * @param y 行（同上）
 * @throws RangeError 参数非法或越界
 */
export function quadkeyFromTile(z: number, x: number, y: number): string {
  if (!Number.isInteger(z) || z < 0) {
    throw new RangeError(`quadkeyFromTile: z must be a non-negative integer (got ${z})`);
  }
  const tiles = 2 ** z;
  if (!Number.isInteger(x) || x < 0 || x >= tiles) {
    throw new RangeError(`quadkeyFromTile: x=${x} out of range [0, ${tiles - 1}] at z=${z}`);
  }
  if (!Number.isInteger(y) || y < 0 || y >= tiles) {
    throw new RangeError(`quadkeyFromTile: y=${y} out of range [0, ${tiles - 1}] at z=${z}`);
  }
  let key = '';
  for (let i = z - 1; i >= 0; i -= 1) {
    const divisor = 2 ** i;
    const xBit = Math.floor(x / divisor) % 2;
    const yBit = Math.floor(y / divisor) % 2;
    key += String(yBit * 2 + xBit);
  }
  return key;
}

// ============================================================
// Provider
// ============================================================

/** Bing provider 构造参数（同步、显式参数；通常经 {@link BingMapsImageryProvider.fromApiKey} 得到）。 */
export interface BingMapsImageryProviderOptions {
  /** 瓦片 URL 模板，必含 `{quadkey}`；可含 `{s}` / `{subdomain}` / `{culture}`。 */
  url: string;
  /** `{s}` / `{subdomain}` 轮换子域。 */
  subdomains?: string[];
  /** 最高层级，缺省 18。 */
  maximumLevel?: number;
  /** 瓦片像素尺寸，缺省 256。 */
  tileSize?: number;
  /** 每请求附带的 HTTP 头。 */
  headers?: Record<string, string>;
  /** 替换模板里的 `{culture}`（空串则替换为空）。 */
  culture?: string;
}

/** {@link BingMapsImageryProvider.fromApiKey} 的选项。 */
export interface BingMapsFromApiKeyOptions {
  /** 影像集，缺省 `Aerial`。 */
  imagerySet?: string;
  /** 市场 / 语言（追加 `&mkt=`），缺省不追加。 */
  culture?: string;
  /** 元数据与瓦片请求共用的 HTTP 头。 */
  headers?: Record<string, string>;
}

/** Bing Imagery Metadata 端点（不含 query）。 */
const BING_METADATA_ENDPOINT = 'https://dev.virtualearth.net/REST/v1/Imagery/Metadata';

/**
 * BingMapsImageryProvider - Bing Maps 影像源（ImageryProvider 实现）。
 *
 * `resolveUrl` 把 `{quadkey}` 替换成 {@link quadkeyFromTile} 的结果，并按需轮换
 * `{s}` / `{subdomain}`、替换 `{culture}`；取瓦片走 {@link fetchTileBitmap}
 * （失败 resolve null 永不 reject）。
 */
export class BingMapsImageryProvider implements ImageryProvider {
  readonly url: string;
  readonly maximumLevel: number;
  readonly tileSize: number;
  readonly subdomains: readonly string[];
  readonly headers: Record<string, string> | undefined;
  readonly culture: string;

  constructor(options: BingMapsImageryProviderOptions) {
    const url = options.url.trim();
    if (url.length === 0) throw new Error('BingMapsImageryProvider: url template is required');
    if (!url.includes('{quadkey}')) {
      throw new Error('BingMapsImageryProvider: url template must contain {quadkey}');
    }
    this.url = url;
    this.subdomains = options.subdomains ?? [];
    this.maximumLevel = options.maximumLevel ?? 18;
    this.tileSize = options.tileSize ?? 256;
    this.headers = options.headers;
    this.culture = options.culture ?? '';
  }

  /** 兼容 ImageryProvider 接口：构造函数 / fromApiKey 返回前元数据已就绪。 */
  get ready(): boolean {
    return true;
  }

  /** 瓦片 -> Bing 瓦片 URL（quadkey 替换 + 子域轮换 + culture 替换）。 */
  resolveUrl(key: TileKey): string {
    const quadkey = quadkeyFromTile(key.level, key.x, key.y);
    let url = this.url.replace(/\{quadkey\}/g, quadkey);
    if (this.subdomains.length > 0) {
      const subdomain = rotateSubdomain(this.subdomains, key);
      url = url.replace(/\{s\}/g, subdomain).replace(/\{subdomain\}/g, subdomain);
    }
    const culture = this.culture.length > 0 ? encodeURIComponent(this.culture) : '';
    url = url.replace(/\{culture\}/g, culture);
    return url;
  }

  /** 取一块瓦片：失败 resolve null（永不 reject），错误告警一次。 */
  async requestTile(key: TileKey): Promise<ImageBitmap | CanvasSurface | null | typeof PLACEHOLDER_TILE> {
    return fetchTileBitmap(this.resolveUrl(key), this.headers, 'BingMapsImageryProvider', key.key);
  }

  /**
   * 用 API key 换元数据并构造 provider。
   *
   * 空 key **同步抛出** `BingMapsImageryProvider: api key is required`，且绝不发请求；
   * 元数据请求失败（网络 / 非 2xx / 非法 JSON）reject，错误文案只含状态、不含 URL 与 key。
   *
   * @param apiKey Bing Maps key
   * @param options imagerySet / culture / headers
   */
  static fromApiKey(
    apiKey: string,
    options: BingMapsFromApiKeyOptions = {}
  ): Promise<BingMapsImageryProvider> {
    const key = typeof apiKey === 'string' ? apiKey.trim() : '';
    if (key.length === 0) {
      throw new Error('BingMapsImageryProvider: api key is required');
    }
    const imagerySet = options.imagerySet ?? 'Aerial';
    const culture = options.culture;
    const headers = options.headers;
    const metadataUrl =
      `${BING_METADATA_ENDPOINT}/${encodeURIComponent(imagerySet)}?uriScheme=https` +
      `&include=ImageryProviders&key=${encodeURIComponent(key)}` +
      (culture !== undefined ? `&mkt=${encodeURIComponent(culture)}` : '');

    return (async (): Promise<BingMapsImageryProvider> => {
      let response: Response;
      try {
        response = await fetch(metadataUrl, { mode: 'cors', headers });
      } catch {
        throw new Error('BingMapsImageryProvider: metadata request failed (network error)');
      }
      if (!response.ok) {
        throw new Error(`BingMapsImageryProvider: metadata request failed (HTTP ${response.status})`);
      }
      let payload: unknown;
      try {
        payload = await response.json();
      } catch {
        throw new Error('BingMapsImageryProvider: metadata response is not valid JSON');
      }
      const metadata = parseBingMetadata(payload);
      return new BingMapsImageryProvider({
        url: metadata.imageUrl,
        subdomains: metadata.subdomains,
        maximumLevel: metadata.maximumLevel,
        tileSize: metadata.tileSize,
        headers,
        culture,
      });
    })();
  }
}

export default BingMapsImageryProvider;
