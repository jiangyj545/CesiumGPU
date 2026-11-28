import { describe, it, expect, vi, afterEach } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import { geographicTileBounds } from '../../src/terrain/TerrainProvider';
import { LocalQuantizedMeshProvider } from '../../src/terrain/LocalQuantizedMeshProvider';
import { LercTerrainProvider } from '../../src/terrain/LercTerrainProvider';
import { TerrariumProvider } from '../../src/terrain/TerrariumProvider';
import type {
  TerrainProvider,
  TerrainMeshData,
  TerrainTilingScheme,
} from '../../src/terrain/TerrainProvider';

/**
 * 方案 C（2026-11-28）闸门测试：选瓦按屏幕误差优先。
 *
 * _selectTiles 从「北东优先 LIFO 栈 DFS」改为「SSE 降序二叉最大堆优先队列」
 * + 每帧细分预算（maxSelectedTiles，缺省 512）：误差最大的块先出队、先细分、
 * 先占预算名额；视锥/地平线/覆盖剪枝是纯几何判定（入队时算，决策等价）；
 * 预算满后出队的 sse>1 块直选进选中集（keep-remaining：叶子与 z==maximumLevel
 * 强制选中不受预算影响，无空洞；选择集可超 maxSelectedTiles）。为什么名额
 * 必须计细分而不是计已选块数：PQ 下同位置祖先 SSE = 2× 子块 SSE（粗层先
 * 出队），选中事件全部发生在细分阶段之后，`selected.length` 门控会恒真
 * 失效——名额必须直接计细分操作。
 *
 * 场景：天底机位 h=0.002R（~12.7km）。z2–z8 每层视锥内仅 1 块（视锥半径
 * ~7.3km << 粗层瓦宽），SSE 降序 ⇒ 预算沿星下点链逐层消耗；断言用相对
 * 比较（不钉具体层号）：
 *   - cap=512（缺省）：细分 ~16 次 << 512 → 中心/边缘探针都到 maximumLevel
 *     （=12）——正常语义；
 *   - cap=4 vs cap=8：预算越大，星下点链走得越深（z8 > z4）——SSE 大的
 *     先占名额；
 *   - cap=4：星下点命中层级 < 12——预算外的链被截断。
 *   - d–f：SSE 分母按 provider.tileSampleCount 取值（LERC 257 / Terrarium 256 / quantized-mesh 缺省 65 不变）。
 */

const SEMI_MAJOR = 6378137.0;
const LON = 110.9;
const LAT = 32.0;
/** 边缘探针：星下点正北约 5.5km（天底视锥半径 ~7.3km 内，视锥/视足内）。 */
const EDGE_LAT = LAT + 5.5 / 111.32;

/** 占位最小网格（选择/请求链路只要非 null 即可）。 */
function stubMesh(): TerrainMeshData {
  return {
    positions: new Float32Array([1, 0, 0, 0, 0.6, 0, 0, 0, 0.6]),
    indices: new Uint16Array([0, 1, 2]),
    minHeight: 0,
    maxHeight: 0,
    center: [0, 0, 0],
  };
}

/** 地理切片桩 provider（全部有数据）。 */
class StubProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = 12;
  readonly tilingScheme: TerrainTilingScheme = 'geographic';
  readonly requests: string[] = [];
  allData = true;
  /** 桩的 SSE 分母参数（对照实验用；不声明 → 层侧按缺省 65）。 */
  tileSampleCount?: number;

  constructor(opts?: { tileSampleCount?: number }) {
    this.tileSampleCount = opts?.tileSampleCount;
  }

  getTileDataAvailable(): boolean {
    return this.allData;
  }

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    this.requests.push(`${z}/${x}/${y}`);
    return stubMesh();
  }
}

/** 天底机位（destination-only setView → _rebuildFrame → 朝向地心）。 */
function nadirCamera(heightFactor = 0.002): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: LON, lat: LAT, height: heightFactor * SEMI_MAJOR },
  });
  return camera;
}

/** 泵 update 若干轮（每轮一个宏任务，放行微任务链）。 */
async function pump(layer: TerrainLayer, camera: Camera, rounds: number): Promise<void> {
  for (let i = 0; i < rounds; i++) {
    layer.update(camera, 1080);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/** 泵到选择集稳定（mesh 全部落地后选择不再变化）。 */
async function pumpUntilStable(layer: TerrainLayer, camera: Camera): Promise<void> {
  for (let i = 0; i < 24; i++) {
    const before = layer.renderTiles.length;
    await pump(layer, camera, 2);
    if (layer.renderTiles.length === before && i > 2) return;
  }
}

/**
 * 选中集中覆盖探针的**最深**瓦片。细分预算语义下选集不再互不重叠
 * （预算满后 sse>1 的祖先直选，与深层块共存），所以取最深命中——
 * 它代表该位置的细分深度。探针未命中返回 undefined。
 */
function findTileAt(
  tiles: ReadonlyArray<{ z: number; x: number; y: number }>,
  lon: number,
  lat: number,
): { z: number; x: number; y: number } | undefined {
  let best: { z: number; x: number; y: number } | undefined;
  for (const t of tiles) {
    const b = geographicTileBounds(t.z, t.x, t.y);
    if (
      lon >= b.west && lon <= b.east &&
      lat >= b.south && lat <= b.north &&
      (best === undefined || t.z > best.z)
    ) {
      best = t;
    }
  }
  return best;
}

describe('TerrainLayer 选瓦按 SSE 优先（方案 C）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('a. cap=512：中心/边缘探针都细化到 maximumLevel（正常语义）', async () => {
    const provider = new StubProvider();
    const layer = new TerrainLayer({ provider, maximumLevel: 12 });
    const camera = nadirCamera();
    await pumpUntilStable(layer, camera);

    const a = findTileAt(layer.renderTiles, LON, LAT);
    const b = findTileAt(layer.renderTiles, LON, EDGE_LAT);
    expect(a).toBeDefined();
    expect(b).toBeDefined();
    expect(a!.z).toBe(12);
    expect(b!.z).toBe(12);
  });

  it('b. cap=4 vs cap=8：SSE 大的链先细分——预算越大星下点命中最深层越深', async () => {
    const provider = new StubProvider();
    const layer4 = new TerrainLayer({
      provider,
      maximumLevel: 12,
      maxSelectedTiles: 4,
    });
    const layer8 = new TerrainLayer({
      provider,
      maximumLevel: 12,
      maxSelectedTiles: 8,
    });
    const camera = nadirCamera();
    await pumpUntilStable(layer4, camera);
    await pumpUntilStable(layer8, camera);
    const z4 = findTileAt(layer4.renderTiles, LON, LAT)!.z;
    const z8 = findTileAt(layer8.renderTiles, LON, LAT)!.z;
    // 中心链（每层视锥内含星下点块距相机最近 → 同层 SSE 最大）每帧在预算
    // 耗尽前细分次数严格多于其它链：预算 4→8 倍增时命中层级严格加深。
    expect(z8).toBeGreaterThan(z4);
  });

  it('c. cap=4：预算外的链被截断——星下点命中层级 < maximumLevel', async () => {
    const provider = new StubProvider();
    const layer = new TerrainLayer({
      provider,
      maximumLevel: 12,
      maxSelectedTiles: 4,
    });
    const camera = nadirCamera();
    await pumpUntilStable(layer, camera);
    const z4 = findTileAt(layer.renderTiles, LON, LAT)!.z;
    // 预算 4 << 全细分所需 ~16 次：星下点链细分 4 次即预算耗尽，
    // 命中最深层远不及 maximumLevel。
    expect(z4).toBeLessThan(12);
  });

  it('d. tileSampleCount 钉值：Lerc=257 / Terrarium=256 / Local 不声明', () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(new ArrayBuffer(8), { status: 200 })));
    const lerc = new LercTerrainProvider();
    const terr = new TerrariumProvider();
    const local = new LocalQuantizedMeshProvider();
    expect(lerc.tileSampleCount).toBe(257);
    expect(terr.tileSampleCount).toBe(256);
    expect(local.tileSampleCount).toBeUndefined();
    expect(new StubProvider().tileSampleCount).toBeUndefined();
  });

  it('e. 257 采样同机位对照：星下点层级更低、总块数不增', async () => {
    const p65 = new StubProvider({ tileSampleCount: 65 });
    const p257 = new StubProvider({ tileSampleCount: 257 });
    const layer65 = new TerrainLayer({ provider: p65, maximumLevel: 12 });
    const layer257 = new TerrainLayer({ provider: p257, maximumLevel: 12 });
    const camera = nadirCamera(0.01);
    await pumpUntilStable(layer65, camera);
    await pumpUntilStable(layer257, camera);
    const z65 = findTileAt(layer65.renderTiles, LON, LAT)!.z;
    const z257 = findTileAt(layer257.renderTiles, LON, LAT)!.z;
    // SSE 缩为 65/257 ≈ 0.253 倍 ⇒ 同一块更早低于阈值：257 停在更浅层级。
    expect(z257).toBeLessThan(z65);
    // 层级更浅 ⇒ mesh 请求总量不增（生成树更小）。
    expect(layer257.renderTiles.length).toBeLessThanOrEqual(layer65.renderTiles.length);
  });

  it('f. 缺省(不声明 tileSampleCount)与显式 65 的选瓦结果逐位相同', async () => {
    const pDefault = new StubProvider();
    const p65 = new StubProvider({ tileSampleCount: 65 });
    const lDefault = new TerrainLayer({ provider: pDefault, maximumLevel: 12 });
    const l65 = new TerrainLayer({ provider: p65, maximumLevel: 12 });
    const camera = nadirCamera();
    await pumpUntilStable(lDefault, camera);
    await pumpUntilStable(l65, camera);
    // 缺省路径 tileSampleCount ?? 65 与显式 65 同一常量 ⇒ 选择集逐位相同。
    expect(lDefault.renderTiles.length).toBe(l65.renderTiles.length);
    for (let i = 0; i < lDefault.renderTiles.length; i++) {
      const a = lDefault.renderTiles[i];
      const b = l65.renderTiles[i];
      expect([a.z, a.x, a.y]).toEqual([b.z, b.x, b.y]);
    }
  });
});
