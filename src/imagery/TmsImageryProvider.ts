/**
 * TmsImageryProvider.ts - OSGeo Tile Map Service (TMS) 1.0.0 影像提供器。
 *
 * 大白话：TMS 是「瓦片地图服务」的老标准，瓦片编号从南极往上数（原点在南），
 * 与引擎的 XYZ 编号（原点在北）上下颠倒；本 provider 在拼 URL 时把行号翻转。
 *
 * 专业术语：
 * - **TileMapResource.xml**：TMS 服务的自述 XML（SRS、瓦片格式、每级 TileSet 的
 *   href / order / units-per-pixel、TileSets 的 profile）。
 * - **profile**：`mercator` / `global-mercator` = Web Mercator 金字塔（0 级 1 块），
 *   本 provider 支持；TileSets 省略 profile 时按 `<SRS>`（EPSG:3857 / 900913 / 102100）
 *   推断为 mercator 并告警；`global-geodetic` = 等经纬度金字塔（0 级 2 块），引擎的
 *   {@link TileKey} 从 1 块起，暂不支持（W4），`fromUrl` 会抛错说明。
 * - **y 翻转**：TMS 行号 `y_tms = 2^level - 1 - y_xyz`（见 {@link flipTmsY}）。
 *
 * 所有纯函数（{@link parseTileMapResource} / {@link flipTmsY}）node 可测；
 * `fromUrl` 走 fetch（可 mock），构造函数保持同步、显式参数。
 */
import { TileKey } from './TileKey';
import { ImageryProvider, PLACEHOLDER_TILE, rotateSubdomain } from './ImageryProvider';
import type { CanvasSurface } from './TopRowBlackFill';
import { parseXml } from '../xml/XmlDocument';
import { fetchTileBitmap } from './fetchTileBitmap';

// ============================================================
// TileMapResource 解析（纯函数）
// ============================================================

/** `<TileFormat>`。 */
export interface TmsTileFormat {
  /** 瓦片像素宽。 */
  width: number;
  /** 瓦片像素高。 */
  height: number;
  /** MIME 类型（可能为空串）。 */
  mimeType: string;
  /** 文件扩展名（如 `png` / `jpg`），用于拼瓦片 URL。 */
  extension: string;
}

/** 单级 `<TileSet>`。 */
export interface TmsTileSetLevel {
  /** 该级瓦片基址（通常以 `/{order}` 结尾）。 */
  href: string;
  /** 级号（TileKey level）。 */
  order: number;
  /** 该级每像素地面单位数（米），仅作元数据保留。 */
  unitsPerPixel: number;
}

/** 解析后的 TileMapResource。 */
export interface TmsMetadata {
  /** 服务标题（可能为空）。 */
  title: string;
  /** SRS 原文（如 `EPSG:3857`）。 */
  srs: string;
  /** TileSets 的 profile 原文（如 `mercator` / `global-geodetic`，可能为空）。 */
  profile: string;
  /** 瓦片格式。 */
  tileFormat: TmsTileFormat;
  /** 按 order 升序的各级 TileSet（文档乱序时排序）。 */
  tileSets: TmsTileSetLevel[];
}

/** 读取必填的正数属性（width / height / units-per-pixel）。 */
function requiredNumberAttr(attributes: Readonly<Record<string, string>>, name: string, context: string): number {
  const raw = attributes[name];
  if (raw === undefined || raw.trim().length === 0) {
    throw new Error(`parseTileMapResource: ${context} 缺少 ${name} 属性`);
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`parseTileMapResource: ${context} 的 ${name} 必须是正数（得到 "${raw}"）`);
  }
  return value;
}

/** 读取必填的非负整数属性（TileSet order，0 合法）。 */
function requiredOrderAttr(attributes: Readonly<Record<string, string>>, name: string, context: string): number {
  const raw = attributes[name];
  if (raw === undefined || raw.trim().length === 0) {
    throw new Error(`parseTileMapResource: ${context} 缺少 ${name} 属性`);
  }
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`parseTileMapResource: ${context} 的 ${name} 必须是非负整数（得到 "${raw}"）`);
  }
  return value;
}

/** 读取必填的非空属性。 */
function requiredStringAttr(attributes: Readonly<Record<string, string>>, name: string, context: string): string {
  const raw = attributes[name];
  if (raw === undefined || raw.trim().length === 0) {
    throw new Error(`parseTileMapResource: ${context} 缺少 ${name} 属性`);
  }
  return raw.trim();
}

/**
 * 解析 TileMapResource.xml（纯函数）。根元素不是 `<TileMap>`、缺 SRS / TileFormat /
 * TileSets、TileSet 缺 href / order / units-per-pixel 时抛错。
 *
 * @param xml TileMapResource 文档文本
 */
export function parseTileMapResource(xml: string): TmsMetadata {
  const root = parseXml(xml);
  if (root.name !== 'TileMap') {
    throw new Error(`parseTileMapResource: expected <TileMap> root, got <${root.name}>`);
  }
  const srsEl = root.child('SRS');
  const srs = srsEl === null ? '' : srsEl.textContent.trim();
  if (srs.length === 0) throw new Error('parseTileMapResource: missing <SRS>');

  const formatEl = root.child('TileFormat');
  if (formatEl === null) throw new Error('parseTileMapResource: missing <TileFormat>');
  const tileFormat: TmsTileFormat = {
    width: requiredNumberAttr(formatEl.attributes, 'width', '<TileFormat>'),
    height: requiredNumberAttr(formatEl.attributes, 'height', '<TileFormat>'),
    mimeType: (formatEl.attr('mime-type') ?? '').trim(),
    extension: requiredStringAttr(formatEl.attributes, 'extension', '<TileFormat>'),
  };

  const tileSetsEl = root.child('TileSets');
  if (tileSetsEl === null) throw new Error('parseTileMapResource: missing <TileSets>');
  const profile = (tileSetsEl.attr('profile') ?? '').trim();
  const tileSets: TmsTileSetLevel[] = tileSetsEl.childrenNamed('TileSet').map((setEl, index) => ({
    href: requiredStringAttr(setEl.attributes, 'href', `<TileSet>[${index}]`),
    order: requiredOrderAttr(setEl.attributes, 'order', `<TileSet>[${index}]`),
    unitsPerPixel: requiredNumberAttr(setEl.attributes, 'units-per-pixel', `<TileSet>[${index}]`),
  }));
  if (tileSets.length === 0) throw new Error('parseTileMapResource: <TileSets> 不含任何 <TileSet>');
  tileSets.sort((a, b) => a.order - b.order);

  const titleEl = root.child('Title');
  return {
    title: titleEl === null ? '' : titleEl.textContent.trim(),
    srs,
    profile,
    tileFormat,
    tileSets,
  };
}

// ============================================================
// y 翻转与 URL 模板
// ============================================================

/**
 * 把引擎的 XYZ 行号（原点在北，y 向南增）翻成 TMS 行号（原点在南，y 向北增）。
 * 公式：`2^level - 1 - y`。
 *
 * 红-proof：`flipTmsY(3, 0)` 必须等于 `7`（硬编码期望）；若把公式写成
 * `2^level - y` 或漏翻（回归成 XYZ），断言立刻变红。
 *
 * @param level 层级（非负整数）
 * @param y XYZ 行号（`[0, 2^level - 1]` 内整数）
 * @throws RangeError level / y 非法或越界
 */
export function flipTmsY(level: number, y: number): number {
  if (!Number.isInteger(level) || level < 0) {
    throw new RangeError(`flipTmsY: level must be a non-negative integer (got ${level})`);
  }
  const tiles = 2 ** level;
  if (!Number.isInteger(y) || y < 0 || y >= tiles) {
    throw new RangeError(`flipTmsY: y=${y} out of range [0, ${tiles - 1}] at level ${level}`);
  }
  return tiles - 1 - y;
}

/**
 * 用 TileFormat.extension 与首级（order 最小）TileSet 的 href 拼 URL 模板。
 * href 末尾的 `/{order}` 段替换成 `/{z}`，再追加 `/{x}/{y}.{ext}`。
 */
function buildTmsUrlTemplate(metadata: TmsMetadata): string {
  const first = metadata.tileSets[0];
  let base = first.href.replace(/\/+$/, '');
  const orderSuffix = `/${first.order}`;
  if (base.endsWith(orderSuffix)) base = base.slice(0, base.length - orderSuffix.length);
  return `${base}/{z}/{x}/{y}.${metadata.tileFormat.extension}`;
}

// ============================================================
// Provider
// ============================================================

/** TMS provider 构造参数（同步、显式参数）。 */
export interface TmsImageryProviderOptions {
  /** 瓦片 URL 模板，支持 `{z}/{x}/{y}` 与可选 `{s}`（`{y}` 会被翻转成 TMS 行号）。 */
  url: string;
  /** 最高层级，缺省 18。 */
  maximumLevel?: number;
  /** 瓦片像素尺寸，缺省 256。 */
  tileSize?: number;
  /** 每请求附带的 HTTP 头。 */
  headers?: Record<string, string>;
  /** `{s}` 轮换用的子域列表。 */
  subdomains?: string[];
}

/** {@link TmsImageryProvider.fromUrl} 的选项。 */
export interface TmsFromUrlOptions {
  /** 元数据与瓦片请求共用的 HTTP 头。 */
  headers?: Record<string, string>;
  /** 覆写由 TileSet order 推导出的最高层级。 */
  maximumLevel?: number;
  /** 覆写 TileFormat.width 推导出的瓦片尺寸。 */
  tileSize?: number;
}

/**
 * TmsImageryProvider - OSGeo TMS 1.0.0 影像源（ImageryProvider 实现）。
 *
 * `resolveUrl` 把 `{y}` 替换成 `2^level - 1 - y`（TMS 原点在南）；取瓦片走
 * {@link fetchTileBitmap}（失败 resolve null 永不 reject）。
 */
export class TmsImageryProvider implements ImageryProvider {
  readonly url: string;
  readonly maximumLevel: number;
  readonly tileSize: number;
  readonly subdomains: readonly string[];
  readonly headers: Record<string, string> | undefined;

  constructor(options: TmsImageryProviderOptions) {
    const url = options.url.trim();
    if (url.length === 0) throw new Error('TmsImageryProvider: url template is required');
    this.url = url;
    this.maximumLevel = options.maximumLevel ?? 18;
    this.tileSize = options.tileSize ?? 256;
    this.subdomains = options.subdomains ?? [];
    this.headers = options.headers;
  }

  /** 兼容 ImageryProvider 接口：TMS 构造函数就绪即真（fromUrl 返回前已完成解析）。 */
  get ready(): boolean {
    return true;
  }

  /** 瓦片 -> TMS URL（翻转 y 行号；`{s}` 按瓦片坐标确定性轮换）。 */
  resolveUrl(key: TileKey): string {
    const tmsY = flipTmsY(key.level, key.y);
    let url = this.url
      .replace(/\{z\}/g, String(key.level))
      .replace(/\{x\}/g, String(key.x))
      .replace(/\{y\}/g, String(tmsY));
    if (this.subdomains.length > 0) {
      url = url.replace(/\{s\}/g, rotateSubdomain(this.subdomains, key));
    }
    return url;
  }

  /** 取一块瓦片：失败 resolve null（永不 reject），错误告警一次。 */
  async requestTile(key: TileKey): Promise<ImageBitmap | CanvasSurface | null | typeof PLACEHOLDER_TILE> {
    return fetchTileBitmap(this.resolveUrl(key), this.headers, 'TmsImageryProvider', key.key);
  }

  /**
   * 从 TileMapResource.xml 构造：fetch → {@link parseTileMapResource} → 校验 profile
   * （只支持 `mercator` / `global-mercator`）与 order 连续 → 返回 `ready === true` 的
   * provider。`global-geodetic`（0 级 2 块）抛错说明 W4 才支持。
   *
   * @param url TileMapResource.xml 的地址（如 `https://host/tms/1.0.0/layer/tilemapresource.xml`）
   * @param options 覆写 headers / maximumLevel / tileSize
   */
  static async fromUrl(url: string, options: TmsFromUrlOptions = {}): Promise<TmsImageryProvider> {
    const response = await fetch(url, { mode: 'cors', headers: options.headers });
    if (!response.ok) {
      throw new Error(`TmsImageryProvider: TileMapResource request failed (HTTP ${response.status})`);
    }
    const metadata = parseTileMapResource(await response.text());
    const profile = metadata.profile.toLowerCase();
    if (profile === 'global-geodetic') {
      throw new Error(
        'TmsImageryProvider: TMS profile "global-geodetic"（0 级 2 块瓦片）暂不支持（引擎 TileKey 从 1 块起，计划 W4）；' +
          '请使用 mercator / global-mercator profile'
      );
    }
    if (profile.length === 0) {
      // TileSets 省略 profile 是 TMS 1.0.0 常见写法：按 SRS 推断 Web Mercator。
      if (/\b(3857|900913|102100)\b/.test(metadata.srs)) {
        console.warn(
          `TmsImageryProvider: TileSets 缺少 profile，按 SRS "${metadata.srs}" 推断为 mercator`
        );
      } else {
        throw new Error(
          `TmsImageryProvider: TileSets 缺少 profile 且 SRS "${metadata.srs}" 非 Web Mercator` +
            '（仅支持 mercator / global-mercator）'
        );
      }
    } else if (profile !== 'mercator' && profile !== 'global-mercator') {
      throw new Error(
        `TmsImageryProvider: unsupported TMS profile "${metadata.profile}"（仅支持 mercator / global-mercator）`
      );
    }
    for (let i = 0; i < metadata.tileSets.length; i += 1) {
      if (metadata.tileSets[i].order !== i) {
        throw new Error(
          `TmsImageryProvider: TileSet orders must be contiguous from 0 (got ${metadata.tileSets
            .map((t) => t.order)
            .join(', ')})`
        );
      }
    }
    const template = buildTmsUrlTemplate(metadata);
    const maximumLevel = options.maximumLevel ?? metadata.tileSets[metadata.tileSets.length - 1].order;
    return new TmsImageryProvider({
      url: template,
      maximumLevel,
      tileSize: options.tileSize ?? metadata.tileFormat.width,
      headers: options.headers,
    });
  }
}

export default TmsImageryProvider;

