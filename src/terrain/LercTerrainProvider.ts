import {
  HttpTerrainProviderBase,
  TERRAIN_PUBLIC_REQUEST_LIMITS,
  webmercatorTileBounds,
  type TerrainMeshData,
  type TerrainRequestLimits,
  type TerrainThroughputOptions,
  type TerrainTilingScheme,
} from './TerrainProvider';
import { triangulateHeightGrid } from './TerrariumProvider';
import { decodeLerc1 } from './LercDecoder';

export interface LercTerrainProviderOptions extends TerrainThroughputOptions {
  /**
   * URL template of an ArcGIS ImageServer LERC tile endpoint. Default: the
   * ArcGIS World Elevation (Terrain3D) service
   * `…/tile/{z}/{y}/{x}`（注意 y/x 顺序与一般 XYZ 模板相反，对齐
   * mapController.js 的 ArcGISTiledElevationTerrainProvider 用法）。
   *
   * 默认请求吞吐按公网源档（并发 12 / 突发 48 / 补充 12/秒，见
   * {@link TERRAIN_PUBLIC_REQUEST_LIMITS}）；显式选项永远优先。
   */
  url?: string;
  /** Highest available level. Default: 15 */
  maximumLevel?: number;
  /** Auth headers for every tile request (P1-F 模式）。 */
  headers?: Record<string, string>;
}

const DEFAULT_URL =
  'https://elevation3d.arcgis.com/arcgis/rest/services/WorldElevation3D/Terrain3D/ImageServer/tile/{z}/{y}/{x}';


/**
 * LercTerrainProvider – ArcGIS Terrain3D（LERC1，WebMercator 金字塔）地形
 * provider（P2-8，对齐 mapController.js `ArcGISTiledElevationTerrainProvider`）。
 *
 * - 瓦片方案与 TerrariumProvider 同一适配模式：webmercatorTileBounds +
 *   `triangulateHeightGrid`（规则高程网格 → 三角化 → 归一化 ECEF）。
 * - 解码：`decodeLerc1`（"CntZImage"），无效像素（掩码洞）取 0（与海洋
 *   负高程保留策略一致——洞不参与 min/max 统计）。
 * - headers 透传（P1-F）；maximumLevel 默认 15（该服务层级）。
 */
export class LercTerrainProvider extends HttpTerrainProviderBase {
  constructor(options: LercTerrainProviderOptions = {}) {
    super({
      url: options.url ?? DEFAULT_URL,
      tilingScheme: 'webmercator' as TerrainTilingScheme,
      maximumLevel: options.maximumLevel ?? 15,
      headers: options.headers,
      maxConcurrentRequests: options.maxConcurrentRequests,
      requestBurstCapacity: options.requestBurstCapacity,
      requestRefillPerSec: options.requestRefillPerSec,
    });
  }

  /**
   * 公网源默认吞吐档：并发 12 / 突发 48 / 补充 12/秒（CesiumJS 公网地形服务
   * 默认 18 并发，公网档按此放宽；7777 镜像限流形状只保留给本地源）。
   */
  protected override defaultRequestLimits(): TerrainRequestLimits {
    return TERRAIN_PUBLIC_REQUEST_LIMITS;
  }

  /**
   * 每瓦 257×257 采样格网（含共享边）：ArcGIS Terrain3D LERC1 文件头 u32
   * width 实测 257（与 CesiumJS ArcGISTiledElevationTerrainProvider 的 257
   * 格网一致）；decodeTile 的 tile.width 即该值，SSE 按 257 取 texel 尺寸。
   */
  readonly tileSampleCount = 257;

  protected override async decodeTile(
    response: Response,
    z: number,
    x: number,
    y: number
  ): Promise<TerrainMeshData | null> {
    const buffer = await response.arrayBuffer();
    const tile = decodeLerc1(buffer);

    // 无效像素 → 0（解码器已置 0 且 mask=0；有效统计见 Lerc1Tile.min/max）。
    const heights = tile.pixels;
    return triangulateHeightGrid(heights, tile.width, z, x, y);
  }
}

/** 某经纬度（度）落在哪一层 webmercator 瓦片（测试 / 文档用）。 */
export function webmercatorTileOfLonLat(
  lonDeg: number,
  latDeg: number,
  level: number
): { z: number; x: number; y: number } {
  const n = 2 ** level;
  const clampedLat = Math.max(-85.05112878, Math.min(85.05112878, latDeg));
  const latRad = (clampedLat * Math.PI) / 180;
  const x = Math.max(0, Math.min(n - 1, Math.floor(((lonDeg + 180) / 360) * n)));
  const y = Math.max(
    0,
    Math.min(
      n - 1,
      Math.floor(((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n)
    )
  );
  return { z: level, x, y };
}

/** 供测试断言默认 URL 模板（含 y/x 顺序）。 */
export const DEFAULT_LERC_URL = DEFAULT_URL;

/** webmercator 瓦片边界透传（测试用）。 */
export function lercTileBounds(z: number, x: number, y: number) {
  return webmercatorTileBounds(z, x, y);
}
