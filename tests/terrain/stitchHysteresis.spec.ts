import { describe, it, expect, vi } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { TerrainLayer, stitchHysteresisStep } from '../../src/terrain/TerrainLayer';
import type { TerrainProvider, TerrainMeshData } from '../../src/terrain/TerrainProvider';
import { geographicTileBounds, ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';

/**
 * 缝合签名滞回专项（2026-11-04，stitch 签名振荡 → primitive 销毁重建循环）。
 *
 * 背景：LRU 容量恰等于 render-set 大小时零余量，每个新 mesh 到达都逐出一个
 * 渲染成员（最远优先 touch 使远端成员成为 LRU 最旧），该成员下一帧翻到祖先
 * 回退 → 邻居的 stitch 签名翻转 → Globe geometryKey 变化 → 毁+重建（实测
 * renderTiles 逐帧在 28..64 摆动，签名 10-18 ms 周期翻转）。
 *
 * 三层防御：
 * ① 断源：`_putMesh` 逐出跳过当前 render-set 成员 → 邻域判定只读稳定状态；
 * ② 滞回：新签名须连续 K=3 帧稳定才接受，期间沿用旧签名（旧几何不动）；
 * ③ 重建改「先建→换画→延迟拆」（见 Globe.terrainRebuildPlan，钉在
 *    tests/scene/terrainRebuildPlan.spec.ts）。
 *
 * 时序注意：
 * - ScriptedProvider 的 promise 立即 resolve，但 `_launchRequests` 同步发起
 *   请求、mesh 落入 LRU 在其后的 microtask ——「发起请求的 update」与「消化
 *   新 mesh 的 update」之间必须 flush microtask（await setTimeout 0）。
 * - selected 里 provider 无数据的瓦片会被记入 `_failed`（TTL
 *   TERRAIN_FAILED_RETRY_MS = 5 s，第十二案起写入含 ±25% 抖动 → 实际窗口
 *   3.75~6.25 s）。因此「后置注入」的新瓦片必须等 TTL 过期才会被重新
 *   请求——受控注入 WEST 的集成测试显式等待 6.5 s（抖动上界 + 余量）。
 * - 不经 selected 的瓦片（如 ensureRegion 灌入的 z8 视锥外块）从不进
 *   `_failed`，无需等待。
 */

/** WGS84 semi-major axis (metres)。 */
const SEMI_MAJOR = 6378137.0;

/**
 * 案十一失败重试 TTL 的抖动上界 + 余量（第十二案：TTL = 5s×0.75~1.25 =
 * 3.75~6.25s）——后置注入 WEST 前的真实时钟等待下界。
 */
const FAILED_RETRY_WAIT_MS = 6_500;

/** 按键返回预置合成网格的桩 provider。 */
class ScriptedProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = 14;
  readonly tilingScheme = 'geographic' as const;
  readonly meshes = new Map<string, TerrainMeshData>();

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    return this.meshes.get(`${z}/${x}/${y}`) ?? null;
  }

  getTileDataAvailable(z: number, x: number, y: number): boolean {
    return this.meshes.has(`${z}/${x}/${y}`);
  }

  destroy(): void { /* nothing */ }
}

/** n×n 规则网格 mesh（无裙边），高度由 heightFn 给出。 */
function gridMesh(
  z: number,
  x: number,
  y: number,
  heightFn: (lon: number, lat: number) => number,
  n: number
): TerrainMeshData {
  const b = geographicTileBounds(z, x, y);
  const positions = new Float32Array(n * n * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  let minH = Infinity;
  let maxH = -Infinity;
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      const lon = b.west + (ix / (n - 1)) * (b.east - b.west);
      const lat = b.south + (iy / (n - 1)) * (b.north - b.south);
      const h = heightFn(lon, lat);
      ecefFromLonLatHeight(lon, lat, h, tmp);
      const i = (iy * n + ix) * 3;
      positions[i] = tmp[0];
      positions[i + 1] = tmp[1];
      positions[i + 2] = tmp[2];
      minH = Math.min(minH, h);
      maxH = Math.max(maxH, h);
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
  return { positions, indices, minHeight: minH, maxHeight: maxH, center: [0, 0, 0] };
}

// ── 场景 ─────────────────────────────────────────────────────────────────────
// COARSE = (11,2600,1024)，其东邻 EAST_SIB = (11,2601,1024)；
// FINE = (12,5202,2048) 是 EAST_SIB 的西南子瓦片（西边与 COARSE 的东边
// 共享边界 → 西侧缝合到 COARSE；东/北边落在 EAST_SIB 粗网格内部）。
// WEST = (12,5201,2048) 是 COARSE 的西北子瓦片 = FINE 的西邻同层瓦片。
const COARSE   = { z: 11, x: 2600, y: 1024 };
const EAST_SIB = { z: 11, x: 2601, y: 1024 };
const FINE     = { z: 12, x: 5202, y: 2048 };
const WEST     = { z: 12, x: 5201, y: 2048 };

const hCoarse = (lon: number, lat: number): number =>
  1000 + 500 * Math.sin(3 * lon) * Math.cos(2 * lat);
const hFine = (lon: number, lat: number): number => hCoarse(lon, lat) + 400;

const COARSE_N = 17;
const FINE_N = 9;

function key(t: { z: number; x: number; y: number }): string {
  return `${t.z}/${t.x}/${t.y}`;
}

function findTile(layer: TerrainLayer, t: { z: number; x: number; y: number }) {
  return layer.renderTiles.find(r => r.z === t.z && r.x === t.x && r.y === t.y);
}

/**
 * 建层 + 相机俯视 COARSE/FINE 共享边界，泵到缝合场景就位。
 *
 * 出口状态（确定性）：FINE 已以「西侧缝合粗回退 COARSE」的签名 A 生效并
 * 建立 `_stitchCache` 条目；EAST_SIB 邻域稳定（签名不含任何粗邻居）。
 * `cacheCapacity` 透传（默认 64）。
 */
async function makeLayer(cacheCapacity?: number) {
  const provider = new ScriptedProvider();
  provider.meshes.set(key(COARSE), gridMesh(COARSE.z, COARSE.x, COARSE.y, hCoarse, COARSE_N));
  provider.meshes.set(key(EAST_SIB), gridMesh(EAST_SIB.z, EAST_SIB.x, EAST_SIB.y, hCoarse, COARSE_N));
  provider.meshes.set(key(FINE), gridMesh(FINE.z, FINE.x, FINE.y, hFine, FINE_N));

  const layer = new TerrainLayer({
    provider,
    maximumScreenSpaceError: 2.0,
    ...(cacheCapacity !== undefined ? { cacheCapacity } : {}),
  });

  const coarseBounds = geographicTileBounds(COARSE.z, COARSE.x, COARSE.y);
  const fineBounds = geographicTileBounds(FINE.z, FINE.x, FINE.y);
  const lon = (coarseBounds.east + fineBounds.west) / 2;
  const lat = (fineBounds.south + fineBounds.north) / 2;
  const camera = new Camera();
  const update = (): void => layer.update(camera, 1080);

  camera.setView({ destination: { lon, lat, height: 0.015 * SEMI_MAJOR } });
  await vi.waitFor(() => {
    update();
    expect(layer.getMesh(COARSE.z, COARSE.x, COARSE.y)).not.toBeNull();
    expect(layer.getMesh(EAST_SIB.z, EAST_SIB.x, EAST_SIB.y)).not.toBeNull();
  });

  camera.setView({ destination: { lon, lat, height: 0.008 * SEMI_MAJOR } });
  await vi.waitFor(() => {
    update();
    const fine = findTile(layer, FINE);
    expect(fine).toBeDefined();
    expect(fine!.stitchSignature).toContain(key(EAST_SIB));
    expect(fine!.stitchSignature).toContain(key(COARSE));
  });

  return { layer, provider, camera, update, lon, lat };
}

// ── ① 断源：LRU 逐出不再打 render-set 成员 ──────────────────────────────────

describe('第 1 层：render-set 成员豁免 LRU 逐出', () => {
  it('缓存满时新 mesh 到达不逐出渲染成员；非渲染成员照常被逐', { timeout: 20_000 }, async () => {
    // capacity=3：LRU 恰好装下 render set 的三个成员 → 零余量（生产配置
    // capacity=64 与 render-set=64 同量级，正是振荡的土壤）。
    const { layer, provider, update, lon, lat } = await makeLayer(3);

    const sigBefore = findTile(layer, FINE)!.stitchSignature;
    expect(sigBefore).toContain(key(COARSE));

    // WEST 在阶段扫描中被记入 _failed（当时 provider 无数据）——后置注入
    // 后等 TTL 过期再泵，WEST 才会被重新请求（见文件头时序说明）。
    provider.meshes.set(key(WEST), gridMesh(WEST.z, WEST.x, WEST.y, hFine, FINE_N));
    await new Promise(r => setTimeout(r, FAILED_RETRY_WAIT_MS));

    update(); // TTL 已过：重新发起 WEST 请求
    await new Promise(r => setTimeout(r, 0)); // flush microtask: put WEST
    update(); // WEST 进入缓存后的第一帧

    // ① 断源核心断言：put WEST 触发的逐出扫描没有驱逐任何渲染成员
    expect(layer.getMesh(COARSE.z, COARSE.x, COARSE.y)).not.toBeNull();
    expect(layer.getMesh(EAST_SIB.z, EAST_SIB.x, EAST_SIB.y)).not.toBeNull();
    expect(layer.getMesh(FINE.z, FINE.x, FINE.y)).not.toBeNull();
    expect(layer.getMesh(WEST.z, WEST.x, WEST.y)).not.toBeNull();
    expect(layer.stats.cachedMeshes).toBeGreaterThanOrEqual(4); // 临时超限容纳
    // 渲染成员资格稳定（没有逐出→祖先回退的翻转）
    expect(findTile(layer, COARSE)).toBeDefined();
    expect(findTile(layer, EAST_SIB)).toBeDefined();
    expect(findTile(layer, FINE)).toBeDefined();
    expect(findTile(layer, FINE)!.stitchSignature).toBe(sigBefore); // 变化被滞回门拦住

    // 对照组：非渲染成员照常被逐。z11 视锥外瓦片不经 selected（从不进
    // _failed），用 ensureRegion 灌入；z11 > PINNED_COARSE_LEVEL（2026-11-30 起 10）
    // 无粗层豁免（原 z8 自该日起被豁免，改用同一地理位置的 z11 子块）。
    // 注意 _tilesInBounds 对东/北边界取 floor 会把边界点归入下一行/列，
    // bounds 须内缩一个 epsilon 才恰好覆盖目标片（否则多灌无数据片被记
    // failed、有数据片互相逐出，终态只剩最后一片）。
    const EPS = 1e-9;
    const z8a = { z: 11, x: 1040, y: 408 };
    const z8b = { z: 11, x: 1041, y: 408 };
    const z8c = { z: 11, x: 1042, y: 408 };
    for (const t of [z8a, z8b, z8c]) {
      provider.meshes.set(key(t), gridMesh(t.z, t.x, t.y, hCoarse, 5));
    }
    const rectA = geographicTileBounds(z8a.z, z8a.x, z8a.y);
    const rectB = geographicTileBounds(z8b.z, z8b.x, z8b.y);
    const rectC = geographicTileBounds(z8c.z, z8c.x, z8c.y);
    await layer.ensureRegion(
      { west: rectA.west, south: rectA.south, east: rectB.east - EPS, north: rectB.north - EPS }, 11
    );
    // 灌 a、b 两片：a 是最旧的非成员 → 被 b 的 put 逐出（豁免不打它）
    expect(layer.getMesh(z8a.z, z8a.x, z8a.y)).toBeNull();
    expect(layer.getMesh(z8b.z, z8b.x, z8b.y)).not.toBeNull();
    await layer.ensureRegion(
      { west: rectC.west, south: rectC.south, east: rectC.east - EPS, north: rectC.north - EPS }, 11
    );
    expect(layer.getMesh(z8b.z, z8b.x, z8b.y)).toBeNull();
    expect(layer.getMesh(z8c.z, z8c.x, z8c.y)).not.toBeNull();
    // 渲染成员贯穿全程无一被逐
    expect(layer.getMesh(COARSE.z, COARSE.x, COARSE.y)).not.toBeNull();
    expect(layer.getMesh(EAST_SIB.z, EAST_SIB.x, EAST_SIB.y)).not.toBeNull();
    expect(layer.getMesh(FINE.z, FINE.x, FINE.y)).not.toBeNull();
    expect(layer.getMesh(WEST.z, WEST.x, WEST.y)).not.toBeNull();
    expect(lon).toBeDefined();
    expect(lat).toBeDefined();
  });
});

// ── ② 滞回：签名变化需连续 K 帧稳定 ─────────────────────────────────────────

describe('第 2 层：缝合签名滞回（K=3）', () => {
  it('纯策略：A→B→A→B 交替（周期 < K）→ 生效签名恒为 A，接受次数 0', () => {
    let state = { effective: 'A', pendingSignature: null, pendingFrames: 0 };
    let accepts = 0;
    for (const frameSig of ['B', 'A', 'B', 'A', 'B', 'A']) {
      const step = stitchHysteresisStep(state, frameSig);
      state = step.state;
      if (step.recompute) accepts++;
      // 生效签名恒为 A —— 交替候选永远攒不满 K 帧
      expect(step.signature).toBe('A');
    }
    expect(accepts).toBe(0);
    expect(state.effective).toBe('A');
  });

  it('纯策略：A→B 稳定 ≥ K 帧 → 第 K 帧接受 B，接受恰好 1 次', () => {
    let state = { effective: 'A', pendingSignature: null, pendingFrames: 0 };
    const accepts: string[] = [];
    for (const frameSig of ['B', 'B', 'B', 'B']) {
      const step = stitchHysteresisStep(state, frameSig);
      state = step.state;
      if (step.recompute) accepts.push(step.signature);
      if (accepts.length === 0) {
        // 前 K-1 帧：沿用旧签名，不重算
        expect(step.signature).toBe('A');
        expect(step.recompute).toBe(false);
      }
    }
    // 第 3 帧接受 B，且只接受一次
    expect(accepts).toEqual(['B']);
    expect(state.effective).toBe('B');
    expect(state.pendingSignature).toBeNull();
  });

  it('纯策略：首次出现（无生效签名）立即生效——正常加载路径不被滞回延迟', () => {
    const step = stitchHysteresisStep(
      { effective: null, pendingSignature: null, pendingFrames: 0 },
      'A'
    );
    expect(step.signature).toBe('A');
    expect(step.recompute).toBe(true);
  });

  it('纯策略：瓦片级独立——甲瓦片抖动不影响乙瓦片的门状态', () => {
    let jia = { effective: 'A', pendingSignature: null, pendingFrames: 0 };
    let yi  = { effective: 'X', pendingSignature: null, pendingFrames: 0 };

    // 甲的候选 B 反复出现又撤回（永远攒不满 K）；乙恒定 X。
    for (const jiaSig of ['B', 'A', 'B', 'A']) {
      const stepJia = stitchHysteresisStep(jia, jiaSig);
      jia = stepJia.state;
      const stepYi = stitchHysteresisStep(yi, 'X');
      yi = stepYi.state;
      // 乙的门不受甲影响：生效签名恒 X、从不重算、无候选计数
      expect(stepYi.signature).toBe('X');
      expect(stepYi.recompute).toBe(false);
      expect(yi.effective).toBe('X');
      expect(yi.pendingFrames).toBe(0);
    }
    // 甲的交替候选到不了接受帧 → 生效签名仍是 A
    expect(jia.effective).toBe('A');
  });

  it('集成：签名变化前 2 帧沿用旧签名与旧几何，第 3 帧才接受；乙瓦片全程不受牵连', { timeout: 20_000 }, async () => {
    const { layer, provider, camera, update, lon, lat } = await makeLayer();

    const fine0 = findTile(layer, FINE)!;
    const sigA = fine0.stitchSignature;
    const posA = fine0.stitchedPositions;
    const east0 = findTile(layer, EAST_SIB)!;
    const eastSig = east0.stitchSignature;
    const eastPos = east0.stitchedPositions;
    expect(sigA).toContain(key(COARSE)); // 西侧缝合到粗回退（生效签名 A）

    // 后置注入 WEST（见文件头时序说明：等 _failed TTL 过期后才会重新请求），
    // 它进入渲染集后 FINE 西侧解析为同层 → 候选签名 B 出现。
    provider.meshes.set(key(WEST), gridMesh(WEST.z, WEST.x, WEST.y, hFine, FINE_N));
    await new Promise(r => setTimeout(r, FAILED_RETRY_WAIT_MS));

    const seen: Array<{ sig: string; sameRef: boolean }> = [];
    const eastSeen: Array<{ sig: string; sameRef: boolean }> = [];
    for (let f = 0; f < 6; f++) {
      // flush microtask：上一帧 update 发起的 mesh 请求在本帧 update 前落地
      //（update#1 发起 WEST 请求 → flush put → update#2 WEST 进入候选集）
      await new Promise(r => setTimeout(r, 0));
      update();
      const fine = findTile(layer, FINE)!;
      const east = findTile(layer, EAST_SIB)!;
      seen.push({ sig: fine.stitchSignature, sameRef: fine.stitchedPositions === posA });
      eastSeen.push({ sig: east.stitchSignature, sameRef: east.stitchedPositions === eastPos });
    }
    // FINE（甲）：WEST 需先通过「成员资格进入侧」滞回（3 帧）才进入渲染
    // 集，其西侧才从「粗回退 COARSE」解析为「同层」；签名侧另有 3 帧滞回。
    // 合计 6 帧后接受新签名：seen[0..4] 仍为旧签名（几何引用不变 → Globe
    // geometryKey 稳定 → 不重建 primitive），seen[5] 接受并重算。
    expect(seen[0].sig).toBe(sigA);
    expect(seen[1].sig).toBe(sigA);
    expect(seen[2].sig).toBe(sigA);
    expect(seen[3].sig).toBe(sigA);
    expect(seen[4].sig).toBe(sigA);
    expect(seen[0].sameRef).toBe(true);
    expect(seen[1].sameRef).toBe(true);
    expect(seen[2].sameRef).toBe(true);
    expect(seen[3].sameRef).toBe(true);
    expect(seen[4].sameRef).toBe(true);
    expect(seen[5].sig).not.toBe(sigA);             // 接受新签名
    expect(seen[5].sig).not.toContain(key(COARSE)); // 西侧已同层化（候选 B）
    expect(seen[5].sig).toContain(key(EAST_SIB));   // 东/北粗回退仍在
    expect(seen[5].sameRef).toBe(false);            // 且重算了缝合几何
    // EAST_SIB（乙）：邻域没变 → 签名与几何引用全程不变（滞回按瓦片隔离）
    for (const e of eastSeen) {
      expect(e.sig).toBe(eastSig);
      expect(e.sameRef).toBe(true);
    }
    expect(camera).toBeDefined();
    expect(lon).toBeDefined();
    expect(lat).toBeDefined();
  });
});

// ── ③ 成员资格滞回：静止机位渲染集不换人 ────────────────────────────────────

describe('第 3 层：render-set 成员资格滞回（进出对称 K=3）', () => {
  /** 极小合成网格（大批量场景用 3×3 即可）。 */
  function tinyMesh(z: number, x: number, y: number): TerrainMeshData {
    const b = geographicTileBounds(z, x, y);
    const n = 3;
    const positions = new Float32Array(n * n * 3);
    const tmp: [number, number, number] = [0, 0, 0];
    for (let iy = 0; iy < n; iy++) {
      for (let ix = 0; ix < n; ix++) {
        const lon = b.west + (ix / (n - 1)) * (b.east - b.west);
        const lat = b.south + (iy / (n - 1)) * (b.north - b.south);
        ecefFromLonLatHeight(lon, lat, 100, tmp);
        const i = (iy * n + ix) * 3;
        positions[i] = tmp[0]; positions[i + 1] = tmp[1]; positions[i + 2] = tmp[2];
      }
    }
    const indices = new Uint32Array((n - 1) * (n - 1) * 6);
    let o = 0;
    for (let iy = 0; iy < n - 1; iy++) {
      for (let ix = 0; ix < n - 1; ix++) {
        const r0 = iy * n, r1 = (iy + 1) * n;
        indices[o++] = r0 + ix; indices[o++] = r1 + ix; indices[o++] = r0 + ix + 1;
        indices[o++] = r0 + ix + 1; indices[o++] = r1 + ix; indices[o++] = r1 + ix + 1;
      }
    }
    return { positions, indices, minHeight: 99, maxHeight: 101, center: [0, 0, 0] };
  }

  it('静止机位：渲染成员数远超缓存容量时渲染集签名逐帧恒定（逐出/回填不自持）', { timeout: 30_000 }, async () => {
    // 复现背景（2026-11-04 复测残留振荡）：14_terrain 页渲染集 192 ≫ 缓存
    // 容量 64。旧逻辑下渲染成员全豁免 → 帧间落地的 mesh 是缓存中唯一的
    // 非成员 → 下一个 put 把它当逐出候选 → 落地即被逐 → 重请求 → 再落地
    // → 自持循环（静止机位仍 90 次/s 换人）。
    const provider = new ScriptedProvider();
    const tiles: { z: number; x: number; y: number }[] = [];
    for (let x = 833; x <= 840; x++) {
      for (let y = 345; y <= 368; y++) tiles.push({ z: 9, x, y });
    }
    for (const t of tiles) provider.meshes.set(key(t), tinyMesh(t.z, t.x, t.y));

    // capacity=3 ≪ 渲染成员数 —— 与生产（64 ≪ 192）同类压力
    const layer = new TerrainLayer({ provider, maximumScreenSpaceError: 2.0, cacheCapacity: 3 });
    const b0 = geographicTileBounds(9, 836, 355);
    const camera = new Camera();
    camera.setView({
      destination: { lon: (b0.west + b0.east) / 2, lat: (b0.south + b0.north) / 2, height: 0.05 * SEMI_MAJOR },
    });
    const pump = async (): Promise<void> => {
      await new Promise(r => setTimeout(r, 0));
      layer.update(camera, 1080);
    };

    // 灌入期：全部成员 mesh 落地并进入渲染集
    for (let f = 0; f < 80; f++) await pump();
    expect(layer.stats.renderTiles).toBeGreaterThan(0);

    // 静止 40 帧：渲染集签名必须逐帧恒定（无逐出→回填→换人循环）
    let flips = 0;
    let prev = layer.renderTiles.map(t => key(t)).sort().join(',');
    const states = new Set<string>([prev]);
    for (let f = 0; f < 40; f++) {
      await pump();
      const s = layer.renderTiles.map(t => key(t)).sort().join(',');
      states.add(s);
      if (s !== prev) flips++;
      prev = s;
    }
    expect(flips).toBe(0);
    expect(states.size).toBe(1);
    // 缓存有界：豁免不是无界增长（渲染成员 + 少量滞留/非成员）
    expect(layer.stats.cachedMeshes).toBeLessThan(tiles.length + 32);
  });

  it('真变化不被卡死：新瓦片进入渲染集（成员进入侧）后签名在 K 帧内接受', { timeout: 20_000 }, async () => {
    const { layer, provider, update } = await makeLayer();

    const fine0 = findTile(layer, FINE)!;
    const sigA = fine0.stitchSignature;
    expect(sigA).toContain(key(COARSE));

    // 后置注入 WEST（等 _failed TTL 过期后才会被重新请求，见文件头说明）
    provider.meshes.set(key(WEST), gridMesh(WEST.z, WEST.x, WEST.y, hFine, FINE_N));
    await new Promise(r => setTimeout(r, FAILED_RETRY_WAIT_MS));

    // 泵足 10 帧：成员进入侧滞回 3 帧 + 签名滞回 3 帧 → 真变化必须被接受
    for (let f = 0; f < 10; f++) {
      await new Promise(r => setTimeout(r, 0));
      update();
    }
    const fineAfter = findTile(layer, FINE)!;
    expect(fineAfter.stitchSignature).not.toBe(sigA);          // 真变化已接受
    expect(fineAfter.stitchSignature).not.toContain(key(COARSE)); // 西侧已同层化
    expect(fineAfter.stitchSignature).toContain(key(EAST_SIB));   // 东/北粗回退仍在
    // WEST 本身进了渲染集（成员进入侧生效）
    expect(findTile(layer, WEST)).toBeDefined();
  });

  it('真变化不被卡死：瓦片离开视域后退出侧滞回保留 K 帧，之后才真正移除', { timeout: 20_000 }, async () => {
    const { layer, camera, update } = await makeLayer();
    const coarseKey = key(COARSE);
    expect(findTile(layer, COARSE)).toBeDefined();

    // 相机大幅平移 → COARSE 离开视锥 → 掉出候选集（但渲染集滞留 K 帧）
    const far = geographicTileBounds(11, 100, 100);
    camera.setView({
      destination: { lon: (far.west + far.east) / 2, lat: (far.south + far.north) / 2, height: 0.008 * SEMI_MAJOR },
    });
    const presence: boolean[] = [];
    for (let f = 0; f < 8; f++) {
      await new Promise(r => setTimeout(r, 0));
      update();
      presence.push(findTile(layer, COARSE) !== undefined);
    }
    // 退出侧：前几帧仍滞留（渲染集保持稳定，画面不闪），K 帧后真正移除
    expect(presence[0]).toBe(true);
    expect(presence[1]).toBe(true);
    expect(presence[presence.length - 1]).toBe(false);
  });
});
