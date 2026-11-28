/**
 * TerrariumProvider - terrain tiles from the Terrarium PNG elevation
 * service (Mapzen/Tilezen style), Web Mercator (slippy XYZ, north-up).
 *
 * Each PNG pixel encodes elevation meters as `(R * 256 + G + B / 256) -
 * 32768` (oceans are negative; there is no NoData value). The image is
 * decoded into a height grid on the CPU and triangulated into
 * {@link TerrainMeshData} (adjacent pixels form triangle pairs).
 *
 * Not usable in Node test environments (no createImageBitmap/OffscreenCanvas);
 * `requestTileGeometry` surfaces a diagnostic error there — tests should
 * exercise the pure decode helpers or mock the bitmap path.
 */

import {
  HttpTerrainProviderBase,
  TERRAIN_PUBLIC_REQUEST_LIMITS,
  TerrainMeshData,
  webmercatorTileBounds,
  ecefFromLonLatHeight,
  ecefMetersFromLonLat,
  type TerrainRequestLimits,
  type TerrainThroughputOptions,
} from './TerrainProvider';

/**
 * Decode one Terrarium pixel into elevation meters.
 * Exported as a pure function for direct unit testing.
 */
export function decodeTerrariumPixel(r: number, g: number, b: number): number {
  return r * 256 + g + b / 256 - 32768;
}

export interface TerrariumProviderOptions extends TerrainThroughputOptions {
  /** URL template. Default: AWS elevation-tiles-prod terrarium bucket.
   *  默认吞吐按公网源档（并发 12 / 突发 48 / 补充 12/秒）；显式选项永远优先。 */
  url?: string;
  /** Highest available level. Default: 15 */
  maximumLevel?: number;
  /** Auth headers for every tile request (P1-F，如 Authorization: Bearer）。 */
  headers?: Record<string, string>;
}

const DEFAULT_URL =
  'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png';

export class TerrariumProvider extends HttpTerrainProviderBase {
  constructor(options: TerrariumProviderOptions = {}) {
    super({
      url: options.url ?? DEFAULT_URL,
      tilingScheme: 'webmercator',
      maximumLevel: options.maximumLevel ?? 15,
      headers: options.headers,
      // 吞吐选项透传：公网源默认档由本类覆写 defaultRequestLimits 提供。
      maxConcurrentRequests: options.maxConcurrentRequests,
      requestBurstCapacity: options.requestBurstCapacity,
      requestRefillPerSec: options.requestRefillPerSec,
    });
  }

  /**
   * 公网源默认吞吐档：并发 12 / 突发 48 / 补充 12/秒（与 LercTerrainProvider
   * 同档；7777 镜像限流形状只保留给本地源）。
   */
  protected override defaultRequestLimits(): TerrainRequestLimits {
    return TERRAIN_PUBLIC_REQUEST_LIMITS;
  }

  /**
   * 每瓦 256×256 像素、每像素一采样（AWS Terrarium 标准瓦片尺寸）；解码
   * grid = bitmap.width，SSE 按 256 取 texel 尺寸（LERC 的 257 是含共享边
   * 的格网点数；Terrarium 256 独立像素、相邻瓦不共享格网点）。
   */
  readonly tileSampleCount = 256;

  protected override async decodeTile(
    response: Response,
    z: number,
    x: number,
    y: number
  ): Promise<TerrainMeshData | null> {
    if (
      typeof createImageBitmap !== 'function' ||
      typeof OffscreenCanvas === 'undefined'
    ) {
      throw new Error(
        'TerrariumProvider: createImageBitmap/OffscreenCanvas unavailable ' +
          'in this runtime (Node test environments cannot decode PNG tiles)'
      );
    }

    const blob = await response.blob();
    const bitmap = await createImageBitmap(blob);
    try {
      const size = bitmap.width;
      const canvas = new OffscreenCanvas(size, size);
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new Error('TerrariumProvider: 2d context unavailable');
      }
      ctx.drawImage(bitmap, 0, 0);
      const pixels = ctx.getImageData(0, 0, size, size).data;

      // Height grid sampled at every pixel (row 0 = north, image space).
      const grid = size;
      const heights = new Float32Array(grid * grid);
      for (let r = 0; r < grid; r++) {
        for (let c = 0; c < grid; c++) {
          const p = (r * grid + c) * 4;
          heights[r * grid + c] = decodeTerrariumPixel(
            pixels[p],
            pixels[p + 1],
            pixels[p + 2]
          );
        }
      }
      return triangulateHeightGrid(heights, grid, z, x, y);
    } finally {
      bitmap.close();
    }
  }
}

/**
 * CPU-triangulate a regular height grid into tile geometry. Adjacent grid
 * points form triangle pairs; heights fold into the normalised ECEF radius.
 * No NoData skipping: oceans carry negative heights and are kept.
 *
 * 顶点 / 三角形的排布（`TerrainLayer._sampleMeshHeight` 的格网直查按同一公式反算
 * 所在格，改这里必须同步改那里）：顶点 `index = r·grid + c`，r = 行（0 行 = 北边，
 * `lat = north + (south − north)·r/(grid−1)`），c = 列（`lon = west + (east − west)·c/(grid−1)`）；
 * 格 (r, c)（r, c ∈ [0, grid−2]）的两个三角形按 `(a, b, d)`、`(b, e, d)` 写入，a = r·grid + c、
 * b = a + grid、d = a + 1、e = b + 1；索引按 r、c 双循环顺序写入，格 (r, c) 从
 * `(r·(grid−1) + c)·6` 起。产出的网格带 `heightGrid`，高程采样据此直查。
 */
export function triangulateHeightGrid(
  heights: Float32Array,
  grid: number,
  z: number,
  x: number,
  y: number
): TerrainMeshData {
  const bounds = webmercatorTileBounds(z, x, y);

  const vertexCount = grid * grid;
  const positions = new Float32Array(vertexCount * 3);
  const xyz: [number, number, number] = [0, 0, 0];
  let minHeight = Number.POSITIVE_INFINITY;
  let maxHeight = Number.NEGATIVE_INFINITY;

  for (let r = 0; r < grid; r++) {
    // Row 0 is the image's top row = north edge.
    const lat = bounds.north + (bounds.south - bounds.north) * (r / (grid - 1));
    for (let c = 0; c < grid; c++) {
      const lon = bounds.west + (bounds.east - bounds.west) * (c / (grid - 1));
      const h = heights[r * grid + c];
      if (h < minHeight) minHeight = h;
      if (h > maxHeight) maxHeight = h;

      ecefFromLonLatHeight(lon, lat, h, xyz);
      const i = (r * grid + c) * 3;
      positions[i]     = xyz[0];
      positions[i + 1] = xyz[1];
      positions[i + 2] = xyz[2];
    }
  }

  const quadsPerRow = grid - 1;
  const indices = new Uint32Array(quadsPerRow * quadsPerRow * 6);
  let idx = 0;
  for (let r = 0; r < quadsPerRow; r++) {
    for (let c = 0; c < quadsPerRow; c++) {
      const a = r * grid + c;
      const b = a + grid;
      const d = a + 1;
      const e = b + 1;
      indices[idx++] = a;
      indices[idx++] = b;
      indices[idx++] = d;
      indices[idx++] = b;
      indices[idx++] = e;
      indices[idx++] = d;
    }
  }

  const centerLon = (bounds.west + bounds.east) / 2;
  const centerLat = (bounds.north + bounds.south) / 2;

  return {
    positions,
    indices,
    minHeight,
    maxHeight,
    center: ecefMetersFromLonLat(centerLon, centerLat),
    heightGrid: { rows: grid, cols: grid },
  };
}
