import { TileKey } from './TileKey';
import type { CanvasSurface } from './TopRowBlackFill';

/**
 * 影像源用它代替位图返回 = 这块瓦片是一张「此级别下无影像」占位图：该层级
 * 在这块瓦片的位置上没有数据。与 `null`（取瓦片失败：调用方跳过、稍后重试）
 * 严格区分——影像层收到哨兵后不上传、不缓存、不重试，并把它的父瓦片记为
 * 「往下没有数据」，选层不再细分到这一级，画面保留最后一层真实影像
 * （见 ImageryLayer._recordPlaceholder）。
 *
 * 用全局注册表里的 Symbol：跨引擎副本身份一致；而且它不是对象——任何把它
 * 当位图用的代码（`'close' in bitmap`、drawImage）都会立刻抛 TypeError 落进
 * 调用方已有的 catch，而不是带着 `width === undefined` 静默走进上传管线。
 * 因此转发 requestTile 结果的代码必须先做 `=== PLACEHOLDER_TILE` 判断。
 */
export const PLACEHOLDER_TILE: unique symbol = Symbol.for('CesiumGPU.ImageryProvider.PLACEHOLDER_TILE');

/**
 * ImageryProvider - Source of imagery tiles.
 *
 * A provider knows how to turn a {@link TileKey} into an image. The default
 * XYZ scheme is expressed through a URL template with `{z}`, `{x}`, `{y}`
 * placeholders and an optional `{s}` subdomain placeholder that is rotated
 * per request (see {@link ImageryProvider.resolveUrl}).
 */
export interface ImageryProvider {
  /**
   * URL template. Supported placeholders:
   * - `{z}` tile level
   * - `{x}` tile column
   * - `{y}` tile row
   * - `{s}` subdomain, rotated from {@link ImageryProvider.subdomains}
   */
  readonly url: string;

  /** Highest level for which this provider can serve tiles. */
  readonly maximumLevel: number;

  /** Native tile image size in pixels (256 for standard XYZ services). */
  readonly tileSize: number;

  /** Subdomains available for `{s}` rotation (empty when the template has no `{s}`). */
  readonly subdomains: readonly string[];

  /** Whether the provider is ready to serve tiles (metadata loaded). */
  readonly ready: boolean;

  /**
   * Resolve the concrete request URL for a tile, substituting `{z}/{x}/{y}`
   * and rotating `{s}` deterministically over the tile coordinates.
   */
  resolveUrl(key: TileKey): string;

  /**
   * Fetch one tile. Resolves with the decoded bitmap or a 2D canvas surface
   * (both upload directly via copyExternalImageToTexture), or with `null` on
   * any failure (network error, non-2xx status, decode error). Never rejects —
   * callers treat `null` as "skip this tile and render the parent instead".
   *
   * 影像源也可能返回 {@link PLACEHOLDER_TILE}：这块瓦片是「此级别下无影像」
   * 占位图，调用方在该处停止细化（不细分到它这一级）。
   *
   * Canvas sources matter for composition paths: Chrome's
   * copyExternalImageToTexture silently produces an all-zero texture for
   * ImageBitmaps re-created from an OffscreenCanvas (verified on main:
   * composite tiles uploaded black while the same bitmap reads back healthy
   * through a 2D canvas) — handing the canvas itself up avoids that path.
   */
  requestTile(key: TileKey): Promise<ImageBitmap | CanvasSurface | null | typeof PLACEHOLDER_TILE>;
}

/**
 * Rotate the `{s}` placeholder deterministically over the tile coordinates
 * so that consecutive tiles spread across subdomains.
 */
export function rotateSubdomain(
  subdomains: readonly string[],
  key: TileKey
): string {
  if (subdomains.length === 0) return '';
  return subdomains[(key.x + key.y + key.level) % subdomains.length];
}
