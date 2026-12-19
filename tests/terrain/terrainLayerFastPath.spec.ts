import { afterEach, describe, expect, it, vi } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer } from '../../src/terrain/TerrainLayer';
import { ecefFromLonLatHeight, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';

/**
 * TerrainLayer 稳态快路径（第三波 C · T1，2026-12-19）。
 *
 * 背景：terrain-imagery 基准 CPU 2.5 ms（GPU 仅 0.28 ms）——静止相机下 `update()` 每帧
 * 仍全量重算：`_selectTiles` 遍历数千节点（每节点对象 + 模板字符串键 + 新优先队列）、
 * `_launchRequests` 每帧重走选中瓦片祖先链、`_buildRenderSet` 每帧重建候选 / 绑定 /
 * 缝合。快路径：上一次全量 update 记下输入指纹（相机矩阵 / 位置 / 视场 / 视口 / SSE 系数 /
 * provider 配置）与缓存代际 / 失败表代际，并证明「重算结果必然不变」（滞回静默、无在途、
 * 无待发修改器通知、选中瓦片与粗层祖先全部已缓存或处于失败退避窗内）；守卫成立时整段
 * 跳过、渲染集与缝合缓存原样沿用（几何输入逐位不变 ⇒ 输出逐位不变）。
 *
 * 红-proof 思路：下面每条「状态变一项 → 必须走全量路径」用例都对应守卫里的一个具体
 * 字段 / 计数器 / 状态；把该字段从 `_canSkipUpdate` / `_recordSteady` 移除，对应用例必红
 * （例如去掉 `_meshGen` 比较，`_putMesh` 用例会观察到 `_selectTiles` 未被调用）。反过来，
 * 只断言「稳态帧跳过」无法证明守卫覆盖完整，所以两类断言成对出现。
 */

const CAM = { lon: 112, lat: 31, height: 300_000 };
const TERRAIN_Z = 7;

/** 脚本化 webmercator provider：每块 ≤ z7 的瓦片给一块 5×5 平面网格；请求立即落地。 */
class FlatWebMercatorProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = TERRAIN_Z;
  readonly tilingScheme = 'webmercator' as const;
  /** 请求次数（守卫生效时不应增长）。 */
  requests = 0;
  /** true：z0 不可用 → 祖先链里的 z0 落进失败退避窗（稳态带 `_steadyFailedExpiry`）。 */
  noZero = false;
  /** `isTileInCoverage` 的返回值（覆盖剪枝随 provider 元数据异步就绪而变）。 */
  coverageOn = true;

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    this.requests++;
    return flatMesh(z, x, y);
  }

  getTileDataAvailable(z: number): boolean {
    if (this.noZero && z === 0) return false;
    return z <= TERRAIN_Z;
  }

  isTileInCoverage(_z: number, _x: number, _y: number): boolean {
    return this.coverageOn;
  }

  destroy(): void { /* 桩：无在途资源 */ }
}

/** n×n 规则网格（无裙边），高度 0，位置按引擎约定（归一化 ECEF）。 */
function flatMesh(z: number, x: number, y: number, n = 5): TerrainMeshData {
  const b = webmercatorTileBounds(z, x, y);
  const positions = new Float32Array(n * n * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      const lon = b.west + (ix / (n - 1)) * (b.east - b.west);
      const lat = b.south + (iy / (n - 1)) * (b.north - b.south);
      ecefFromLonLatHeight(lon, lat, 0, tmp);
      const i = (iy * n + ix) * 3;
      positions[i] = tmp[0];
      positions[i + 1] = tmp[1];
      positions[i + 2] = tmp[2];
    }
  }
  const indices = new Uint32Array((n - 1) * (n - 1) * 6);
  let o = 0;
  for (let iy = 0; iy < n - 1; iy++) {
    for (let ix = 0; ix < n - 1; ix++) {
      const r0 = iy * n;
      const r1 = (iy + 1) * n;
      indices[o++] = r0 + ix;
      indices[o++] = r1 + ix;
      indices[o++] = r0 + ix + 1;
      indices[o++] = r0 + ix + 1;
      indices[o++] = r1 + ix;
      indices[o++] = r1 + ix + 1;
    }
  }
  return { positions, indices, minHeight: 0, maxHeight: 0, center: [0, 0, 0] };
}

/** 本 spec 触达的 TerrainLayer 私有面（仅测试用，仓库先例：tests/analysis/clampChain.spec.ts）。 */
interface TerrainInternals {
  _selectTiles(camera: Camera, viewportHeight: number): void;
  _launchRequests(): void;
  _buildRenderSet(): void;
  _putMesh(z: number, x: number, y: number, mesh: TerrainMeshData): void;
  _steadyReady: boolean;
  _failed: Map<string, number>;
}
const tinternals = (layer: TerrainLayer): TerrainInternals => layer as unknown as TerrainInternals;

function makeCamera(): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height } });
  return camera;
}

function makeLayer(provider = new FlatWebMercatorProvider()): TerrainLayer {
  return new TerrainLayer({ provider, maximumLevel: TERRAIN_Z, maximumScreenSpaceError: 1.0 });
}

const tick = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * 泵帧直到地形流送落定并进入可跳过快路径：在途为 0 且选层 / 渲染集 / 缓存计数 / 渲染集
 * 版本连续 5 轮不变，之后再跑一帧（让上一次慢路径末尾记录的 `_steadyReady` 生效）。
 */
async function settle(layer: TerrainLayer, camera: Camera, viewportHeight = 1080): Promise<void> {
  let stable = 0;
  let previous = '';
  for (let i = 0; i < 300 && stable < 5; i++) {
    layer.update(camera, viewportHeight);
    await tick();
    const s = layer.stats;
    const sig = `${s.selectedTiles}|${s.renderTiles}|${s.cachedMeshes}|${s.inFlightRequests}|${layer.renderSetVersion}`;
    if (s.inFlightRequests === 0 && sig === previous) stable++;
    else stable = 0;
    previous = sig;
  }
  expect(stable, `未能进入稳态：stats=${JSON.stringify(layer.stats)}`).toBeGreaterThanOrEqual(5);
  layer.update(camera, viewportHeight);
  await tick();
}

describe('TerrainLayer 稳态快路径（T1）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('稳态帧整段跳过：_selectTiles / _launchRequests / _buildRenderSet 均不调用，渲染集引用稳定', async () => {
    const layer = makeLayer();
    const camera = makeCamera();
    await settle(layer, camera);
    expect(layer.stats.renderTiles, '300 km 机位下应有渲染瓦片').toBeGreaterThan(0);
    expect(tinternals(layer)._steadyReady, '落定后应进入稳态').toBe(true);

    const internal = tinternals(layer);
    const select = vi.spyOn(internal, '_selectTiles');
    const launch = vi.spyOn(internal, '_launchRequests');
    const build = vi.spyOn(internal, '_buildRenderSet');
    const tilesRef = layer.renderTiles;
    const firstTile = tilesRef[0];
    const meshGen = layer.meshGeneration;

    for (let frame = 0; frame < 3; frame++) {
      layer.update(camera, 1080);
      expect(select, '稳态帧不应重选层').not.toHaveBeenCalled();
      expect(launch, '稳态帧不应重发射请求').not.toHaveBeenCalled();
      expect(build, '稳态帧不应重建渲染集').not.toHaveBeenCalled();
      expect(layer.renderTiles, '渲染集数组引用沿用').toBe(tilesRef);
      expect(layer.renderTiles[0], '成员瓦片对象沿用').toBe(firstTile);
      expect(layer.meshGeneration).toBe(meshGen);
    }
    layer.destroy();
  });

  it('相机位置 / 视口高 / SSE 系数 / fov / aspectRatio 任一变化都必须走全量路径', async () => {
    const layer = makeLayer();
    const camera = makeCamera();
    const internal = tinternals(layer);
    const select = vi.spyOn(internal, '_selectTiles');

    await settle(layer, camera);
    select.mockClear();
    layer.update(camera, 1080);
    expect(select, '基线稳态帧跳过').not.toHaveBeenCalled();

    // 相机位置（高度降 500 m：位置 / 矩阵指纹变化）
    select.mockClear();
    camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height - 500 } });
    layer.update(camera, 1080);
    expect(select, '相机位置变化').toHaveBeenCalledTimes(1);
    await settle(layer, camera);
    select.mockClear();
    layer.update(camera, 1080);
    expect(select, '新位置稳态后再次跳过').not.toHaveBeenCalled();

    // 视口高度
    select.mockClear();
    layer.update(camera, 720);
    expect(select, '视口高变化').toHaveBeenCalledTimes(1);
    await settle(layer, camera, 720);
    select.mockClear();
    layer.update(camera, 720);
    expect(select, '720 视口稳态后跳过').not.toHaveBeenCalled();

    // 全局 SSE 系数
    select.mockClear();
    layer.setSseScale(1.5);
    layer.update(camera, 720);
    expect(select, 'sseScale 变化').toHaveBeenCalledTimes(1);
    await settle(layer, camera, 720);
    select.mockClear();
    layer.update(camera, 720);
    expect(select, '新 sseScale 稳态后跳过').not.toHaveBeenCalled();

    // 视场角
    select.mockClear();
    camera.frustum.fov += 0.01;
    layer.update(camera, 720);
    expect(select, 'fov 变化').toHaveBeenCalledTimes(1);
    await settle(layer, camera, 720);
    select.mockClear();
    layer.update(camera, 720);
    expect(select, '新 fov 稳态后跳过').not.toHaveBeenCalled();

    // 宽高比
    select.mockClear();
    camera.frustum.aspectRatio = 1.5;
    layer.update(camera, 720);
    expect(select, 'aspectRatio 变化').toHaveBeenCalledTimes(1);
    layer.destroy();
  });

  it('网格代际变化必重建：_putMesh 与高度修改器几何变化都推 meshGeneration', async () => {
    const layer = makeLayer();
    const camera = makeCamera();
    const internal = tinternals(layer);
    await settle(layer, camera);
    const gen0 = layer.meshGeneration;
    const select = vi.spyOn(internal, '_selectTiles');
    select.mockClear();

    // 注入一块视锥外的新网格（不改变当前选择集 / 渲染集，只推缓存代际）
    internal._putMesh(7, 0, 0, flatMesh(7, 0, 0));
    expect(layer.meshGeneration, '_putMesh 必须推代际').toBe(gen0 + 1);
    layer.update(camera, 1080);
    expect(select, '代际变化必须走全量路径').toHaveBeenCalledTimes(1);
    select.mockClear();
    await settle(layer, camera);
    select.mockClear();
    layer.update(camera, 1080);
    expect(select, '代际稳定后回到快路径').not.toHaveBeenCalled();
    layer.destroy();

    // 高度修改器：缓存网格几何全部变化 → 代际再推，并同步通知 onTileReady
    const ready: string[] = [];
    const modified = new TerrainLayer({
      provider: new FlatWebMercatorProvider(),
      maximumLevel: TERRAIN_Z,
      maximumScreenSpaceError: 1.0,
      onTileReady: (z, x, y) => ready.push(`${z}/${x}/${y}`),
    });
    await settle(modified, camera);
    ready.length = 0;
    const genBefore = modified.meshGeneration;
    const sel2 = vi.spyOn(tinternals(modified), '_selectTiles');
    const changed = modified.setHeightModifier((_lon, _lat, base) => base + 100);
    expect(changed).toBeGreaterThan(0);
    expect(modified.meshGeneration, '高度修改器改变几何 → 推代际').toBeGreaterThan(genBefore);
    expect(ready.length, '几何变化的瓦片经 onTileReady 通知').toBeGreaterThan(0);
    sel2.mockClear();
    modified.update(camera, 1080);
    expect(sel2, '几何变化后必须走全量路径').toHaveBeenCalled();
    modified.destroy();
  });

  it('失败退避窗：稳态跳过期间不提前重试；TTL 到期帧当帧放行慢路径', async () => {
    let now = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    const provider = new FlatWebMercatorProvider();
    provider.noZero = true; // 祖先链 z0 不可用 → 落进 _failed 退避窗（不发起请求）
    const layer = makeLayer(provider);
    const camera = makeCamera();
    const internal = tinternals(layer);
    await settle(layer, camera);
    expect(internal._failed.has('0/0/0'), 'z0 应处于失败退避窗').toBe(true);

    const requestsBefore = provider.requests;
    const select = vi.spyOn(internal, '_selectTiles');
    const launch = vi.spyOn(internal, '_launchRequests');
    select.mockClear();
    launch.mockClear();

    layer.update(camera, 1080);
    expect(select, '退避窗内稳态跳过').not.toHaveBeenCalled();
    expect(launch).not.toHaveBeenCalled();

    now += 7_000; // > TTL 抖动上界 6.25 s
    layer.update(camera, 1080);
    expect(launch, '到期帧必须走慢路径做重试判定').toHaveBeenCalledTimes(1);
    expect(select).toHaveBeenCalledTimes(1);
    expect(provider.requests, 'z0 无数据 → 不发起请求').toBe(requestsBefore);
    expect(internal._failed.has('0/0/0'), '仍不可用 → 重新进入退避窗').toBe(true);

    launch.mockClear();
    select.mockClear();
    layer.update(camera, 1080);
    expect(launch, '新 TTL 内回到稳态跳过').not.toHaveBeenCalled();
    expect(select).not.toHaveBeenCalled();
    layer.destroy();
  });

  it('覆盖剪枝元数据变化（当前选中瓦片被剪掉）必须走全量路径重选', async () => {
    const provider = new FlatWebMercatorProvider();
    const layer = makeLayer(provider);
    const camera = makeCamera();
    const internal = tinternals(layer);
    await settle(layer, camera);
    expect(layer.stats.selectedTiles).toBeGreaterThan(0);
    expect(internal._steadyReady).toBe(true);

    const select = vi.spyOn(internal, '_selectTiles');
    select.mockClear();
    layer.update(camera, 1080);
    expect(select, '覆盖未变 → 跳过').not.toHaveBeenCalled();

    provider.coverageOn = false; // 等价于 provider 覆盖元数据异步就绪后判定翻转
    layer.update(camera, 1080);
    expect(select, '覆盖翻转必须走全量路径').toHaveBeenCalledTimes(1);
    expect(layer.stats.selectedTiles, '全部子树被剪 → 选择集为空').toBe(0);
    layer.destroy();
  });

  it('相机换区后：成员进入侧滞回逐帧推进（≥3 帧慢路径），落定后回到稳态跳过', async () => {
    const layer = makeLayer();
    const camera = makeCamera();
    await settle(layer, camera);
    const oldTiles = new Set(layer.renderTiles.map((t) => `${t.z}/${t.x}/${t.y}`));
    expect(oldTiles.size).toBeGreaterThan(0);

    // 搬到另一片区域：新瓦片需请求 + 成员进入侧滞回 3 帧
    camera.setView({ destination: { lon: -120, lat: -40, height: CAM.height } });
    const build = vi.spyOn(tinternals(layer), '_buildRenderSet');
    let slowFrames = 0;
    let observedFast = false;
    for (let frame = 0; frame < 120 && !observedFast; frame++) {
      build.mockClear();
      layer.update(camera, 1080);
      await tick();
      if (build.mock.calls.length > 0) slowFrames++;
      else observedFast = true;
    }
    expect(observedFast, '换区落定后应重新进入快路径').toBe(true);
    expect(slowFrames, '成员滞回至少 3 帧慢路径（不可被快路径冻结）').toBeGreaterThanOrEqual(3);
    const newTiles = new Set(layer.renderTiles.map((t) => `${t.z}/${t.x}/${t.y}`));
    expect(newTiles.size).toBeGreaterThan(0);
    expect([...newTiles].some((k) => !oldTiles.has(k)), '渲染集应换到新区域').toBe(true);
    layer.destroy();
  });
});
