/**
 * LocalQuantizedMeshProvider - terrain tiles from the local quantized-mesh
 * service (little-endian variant, see QuantizedMeshDecoder).
 *
 * Tiling scheme is geographic EPSG:4326 TMS-style (south-up, z0 = 2x1).
 *
 * 第十二案第四轮（2026-11-08）：数据覆盖过滤。SSE 选择不知道数据覆盖范围，
 * 省外瓦片被正常选出 → 每个 404 消耗客户端令牌（120 突发+3/s）→ 省内
 * z6-z8 瓦片饿死。构造时后台拉取 layer.json 的 available[]（按 z 索引；
 * 每层 [{startX,startY,endX,endY}] 数组，端点闭区间——实测 z0=[{0,0,1,0}]
 * 对应 2x1 网格、z8=[{409,169,420,176}] 对应湖北），覆写 getTileDataAvailable
 * 对范围外瓦片返回 false → TerrainLayer 发射门（_launchBatch）/ensureRegion
 * 门现成消费（标 60s 长退避，与 404 同语义：永久无数据没必要 5s 重查；
 * 仍是廉价内存检查无 HTTP）。
 *
 * 降级链：layer.json 拉取/解析失败 → coverageReady=false → _inCoverage 恒
 * true（=当前行为，零回归）；layer.json 未就绪的首帧竞态（~100ms 内发射的
 * 请求可能仍 404）由 404→60s 退避兜住，不做阻塞。
 */

import {
  HttpTerrainProviderBase,
  TerrainMeshData,
  type TerrainThroughputOptions,
} from './TerrainProvider';
import { decompressGzip, decodeQuantizedMesh, isGzipBytes } from './QuantizedMeshDecoder';

/** layer.json available[] 的单条范围（startX..endX / startY..endY 均为闭区间）。 */
interface CoverageRange {
  startX: number;
  startY: number;
  endX: number;
  endY: number;
}

export interface LocalQuantizedMeshProviderOptions extends TerrainThroughputOptions {
  /** URL template. Default: local terrain_hubei service. 7777 默认吞吐
   *  保持第十二案镜像档（并发 4 / 突发 120 / 补充 3/秒，基类默认）。 */
  url?: string;
  /** Highest available level. Default: 12 */
  maximumLevel?: number;
  /** Auth headers for every tile request（layer.json 与瓦片同权，JWT 场景）。 */
  headers?: Record<string, string>;
}

const DEFAULT_URL =
  'http://localhost:8888/api/v1/terrain-3d/serve/terrain_hubei/{z}/{x}/{y}.terrain';

export class LocalQuantizedMeshProvider extends HttpTerrainProviderBase {
  /**
   * 按 z 索引的覆盖范围表。元素为该层的范围数组，null = 该层形状异常
   * （解析防御：缺层/空层/字段缺失 → unknown → 放行 true）。
   * 顶层 null = 未就绪/降级（_loadCoverage 未完成或失败）。
   */
  private _coverage: (readonly CoverageRange[] | null)[] | null = null;
  private _coverageReady = false;

  constructor(options: LocalQuantizedMeshProviderOptions = {}) {
    super({
      url: options.url ?? DEFAULT_URL,
      tilingScheme: 'geographic',
      maximumLevel: options.maximumLevel ?? 12, // 7777 terrain_hubei 构建范围 max_zoom=12
      headers: options.headers,
      // 吞吐选项透传（默认值不覆写：7777 本地源继承基类镜像档 4/120/3）。
      maxConcurrentRequests: options.maxConcurrentRequests,
      requestBurstCapacity: options.requestBurstCapacity,
      requestRefillPerSec: options.requestRefillPerSec,
    });
    // 第十二案第四轮：后台拉取覆盖元数据（fire-and-forget，不阻塞构造；
    // 失败静默降级为「无覆盖信息 → 全部放行」，行为等同接入覆盖过滤前）。
    void this._loadCoverage();
  }

  /** 第十二案第四轮（只读探测口，测试用）：覆盖元数据是否就绪（降级后恒 false）。 */
  get coverageReady(): boolean {
    return this._coverageReady;
  }

  /** 第十二案第四轮（只读探测口，测试用）：解析成功的覆盖层数（available.length）。 */
  get coverageLevelCount(): number {
    return this._coverage?.length ?? 0;
  }

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    // super 查 maximumLevel + provider 失败退避；_inCoverage 查数据覆盖。
    return super.getTileDataAvailable(z, x, y) && this._inCoverage(z, x, y);
  }

  /**
   * 第十二案第五轮（选择级剪枝数据源）：纯覆盖判定，直接委托
   * `_inCoverage`（未就绪 → true 放行；z 超层 → false；null 层
   * 防御 → true；闭区间扫描）。**不参和** super 的 TTL/maxLevel 逻辑——
   * 瞬态失败窗不得影响选择（剪掉子树=地形塌了 5s 又弹回）。
   */
  isTileInCoverage(z: number, x: number, y: number): boolean {
    return this._inCoverage(z, x, y);
  }

  /**
   * 覆盖判定：未就绪/降级 → true（零回归）；z 超出 available 数组长度 →
   * false（服务端未声明该层）；点不在任一闭区间范围内 → false；null 层
   * （解析防御）→ true。
   */
  private _inCoverage(z: number, x: number, y: number): boolean {
    const coverage = this._coverage;
    if (!this._coverageReady || coverage === null) return true;
    if (z >= coverage.length) return false;
    const ranges = coverage[z];
    if (ranges === null) return true; // 解析防御：异常层 unknown → 放行
    for (const r of ranges) {
      // 闭区间判定（实测 z0=[{0,0,1,0}] 对应 2x1 网格全范围）
      if (x >= r.startX && x <= r.endX && y >= r.startY && y <= r.endY) {
        return true;
      }
    }
    return false;
  }

  /**
   * 后台拉取并解析 layer.json。失败（网络/非 2xx/JSON 解析/形状防御）一律
   * 静默降级：console.warn 上报但不抛出——覆盖过滤是优化而非正确性依赖，
   * 降级 = 接入前的行为（零回归）。
   */
  private async _loadCoverage(): Promise<void> {
    try {
      // URL 推导：把模板的 {z}/{x}/{y}.terrain（或无扩展名变体 {z}/{x}/{y}）
      // 段替换为 layer.json，如 .../tiles/{code}/{z}/{x}/{y}.terrain →
      // .../tiles/{code}/layer.json。带 headers（JWT 场景，与瓦片同权）。
      const coverageUrl = this.url
        .replace('{z}/{x}/{y}.terrain', 'layer.json')
        .replace('{z}/{x}/{y}', 'layer.json');
      const response = await fetch(coverageUrl, {
        mode: 'cors',
        headers: this.headers,
      });
      if (!response.ok) {
        throw new Error(`layer.json HTTP ${response.status}`);
      }
      const json = (await response.json()) as {
        available?: unknown;
      };
      const available = json.available;
      if (!Array.isArray(available)) {
        throw new Error('layer.json available 不是数组');
      }
      // 防御式解析：逐层归一化；形状异常的层存 null（unknown → 放行）。
      const parsed: (readonly CoverageRange[] | null)[] = [];
      for (const layer of available) {
        if (!Array.isArray(layer)) {
          parsed.push(null);
          continue;
        }
        const ranges: CoverageRange[] = [];
        for (const entry of layer) {
          const r = entry as Partial<CoverageRange> | null;
          if (
            typeof r?.startX === 'number' &&
            typeof r.startY === 'number' &&
            typeof r.endX === 'number' &&
            typeof r.endY === 'number'
          ) {
            ranges.push({ startX: r.startX, startY: r.startY, endX: r.endX, endY: r.endY });
          }
        }
        parsed.push(ranges.length > 0 ? ranges : null);
      }
      this._coverage = parsed;
      this._coverageReady = true;
    } catch (error) {
      console.warn(
        '[LocalQuantizedMeshProvider] layer.json 拉取/解析失败，覆盖过滤降级放行',
        error
      );
    }
  }

  /**
   * 解码响应体。7777 服务（nginx）带 `Content-Encoding: gzip` 时 fetch 已透明解压，
   * 直接解码；只有字节仍是 gzip（不带该头、直出 .terrain.gz 的旧形态）才再解压。
   * 2026-12-15 实测根因：无条件二次 gunzip → 每块瓦片都 `TypeError: Failed to fetch`
   * → 网格数恒 0 → `scene.whenReady({includeTerrain:true})` 判停滞（14_terrain 页）。
   */
  protected override async decodeTile(
    response: Response,
    z: number,
    x: number,
    y: number
  ): Promise<TerrainMeshData | null> {
    const body = new Uint8Array(await response.arrayBuffer());
    const raw = isGzipBytes(body) ? await decompressGzip(body) : body;
    return decodeQuantizedMesh(raw, z, x, y);
  }
}
