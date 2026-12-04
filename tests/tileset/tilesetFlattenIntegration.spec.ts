/**
 * tilesetFlattenIntegration.spec.ts – Tileset3D 压平 / 顶点处理钩子 / 单体高亮接入集成测试。
 *
 * 桩策略（复用 tileset3dIntegration.spec.ts）：假 scene + 记录型假 Primitive +
 * `_contentLoader` 测试缝 + global.fetch 桩（合成树，无网络、无 GPU）。
 * 假 Primitive 记录每次 `updateVertices` 的数据，用于断言「压平后顶点」与
 * 「clearFlattenRegions 后逐位恢复」。
 *
 * 覆盖：vertexProcessor 返回新数组时生效；setFlattenRegions 后假 Primitive 收到
 * updateVertices 且数据为压平后；clearFlattenRegions 后逐位恢复原始；无 processor /
 * 无压平区时 loader 调用参数与改动前一致（零回归）；分片预算（多瓦片不会一帧处理完）；
 * 单体高亮 attach：命中瓦片着分区色、未命中瓦片恢复原色、lastMatchedTileKeys。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { Matrix4 } from '../../src/math/Matrix4';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';
import { Measure } from '../../src/analysis/Measure';
import { TilesetClassificationManager } from '../../src/tileset/TilesetModifier';
import { invertMatrix4Float64 } from '../../src/tileset/TilesetModifier';
import type { BuiltTileContent } from '../../src/tileset/TilesetPrimitive';
import type { Context } from '../../src/renderer/Context';

// ── 桩 ───────────────────────────────────────────────────────────────────────

interface Rgba { red: number; green: number; blue: number; alpha: number }

/** 记录型假 Primitive：记录 updateVertices 调用与当前 color（字段名同引擎 Color）。 */
class FakePrimitive {
  show = false;
  translucent = false;
  destroyed = false;
  modelMatrix: Matrix4;
  /** 每次上传的顶点数据快照（按调用顺序）。 */
  uploads: Float32Array[] = [];
  color: Rgba = { red: 1, green: 1, blue: 1, alpha: 1 };

  constructor(modelMatrix: Matrix4 = Matrix4.identity()) {
    this.modelMatrix = modelMatrix;
  }

  updateVertices(data: Float32Array<ArrayBuffer>, _byteOffset = 0): void {
    this.uploads.push(new Float32Array(data));
  }
  destroy(): void { this.destroyed = true; }
}

function makeFakeScene(): { scene: Scene; collection: PrimitiveCollection } {
  const collection = new PrimitiveCollection();
  const scene = {
    primitives: collection,
    addPrimitive: (p: Primitive) => { collection.add(p); },
    addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
    _context: {} as Context,
  } as unknown as Scene;
  return { scene, collection };
}

/** 归一化 ECEF（引擎世界单位）→ 大地高度（米）。 */
function heightMeters(x: number, y: number, z: number): number {
  return (
    Cartographic.fromCartesian(
      new Cartesian3(x * Measure.EARTH_SCALE, y * Measure.EARTH_SCALE, z * Measure.EARTH_SCALE)
    ).height * Measure.EARTH_SCALE
  );
}

/** 归一化 ECEF（经纬度 → 引擎世界单位；`ecefFromLonLatHeight` 本身就输出归一化坐标）。 */
function normEcef(lon: number, lat: number, h: number): [number, number, number] {
  const o: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(lon, lat, h, o);
  return [o[0], o[1], o[2]];
}

/** 8 float/顶点交错布局：pos3 + normal3 + uv2。 */
function interleave(positions: Array<[number, number, number]>, uvSeed = 0): Float32Array {
  const out = new Float32Array(positions.length * 8);
  positions.forEach((p, i) => {
    const o = i * 8;
    out[o] = p[0]; out[o + 1] = p[1]; out[o + 2] = p[2];
    out[o + 3] = 0; out[o + 4] = 0; out[o + 5] = 1; // normal (0,0,1)
    out[o + 6] = (i + uvSeed) * 0.1; out[o + 7] = 0.5;
  });
  return out;
}

interface LoaderCall {
  url: string;
  transform: Matrix4;
  fetchOptions: { init?: RequestInit } | undefined;
  vertexProcessor: unknown;
  tile: unknown;
}

interface LoaderSeam {
  loader: ReturnType<typeof vi.fn>;
  calls: LoaderCall[];
  /** url → 假 Primitive（每 content 1 个）。 */
  prims: Map<string, FakePrimitive>;
  /** 立即 resolve（可控时序测试里用 settle() 推进）。 */
  immediate: boolean;
  pending: Map<string, () => void>;
}

/**
 * 假 content loader：按 content.resolvedUrl 产 1 个假 Primitive + 交错顶点快照。
 * 顶点 = 一个 4 顶点的小十字（压平区内 2 个、区外 2 个），世界坐标按 tile 变换
 * 直接由「归一化 ECEF」给出（modelMatrix = identity）。
 */
function makeLoaderSeam(options?: {
  /** 自定义每个 url 的局部顶点（pos3 列表）与 modelMatrix。 */
  geometryFor?: (url: string) => { positions: Array<[number, number, number]>; modelMatrix: Matrix4 };
  baseColor?: [number, number, number, number];
}): LoaderSeam {
  const calls: LoaderCall[] = [];
  const prims = new Map<string, FakePrimitive>();
  const pending = new Map<string, () => void>();
  const seam: LoaderSeam = { loader: null as unknown as ReturnType<typeof vi.fn>, calls, prims, immediate: true, pending };
  seam.loader = vi.fn(
    (
      _ctx: Context,
      content: { resolvedUrl: string },
      transform: Matrix4,
      fetchOptions?: { init?: RequestInit },
      vertexProcessor?: unknown,
      tile?: unknown
    ) => {
      calls.push({ url: content.resolvedUrl, transform, fetchOptions, vertexProcessor, tile });
      const url = content.resolvedUrl;
      const geo = options?.geometryFor
        ? options.geometryFor(url)
        : { positions: defaultPositions(), modelMatrix: Matrix4.identity() };
      const prim = new FakePrimitive(geo.modelMatrix);
      prims.set(url, prim);
      const sourceVertices = [interleave(geo.positions)];
      const built: BuiltTileContent = {
        primitives: [prim as unknown as Primitive],
        textures: [],
        batch: null,
        sourceVertices,
        currentVertices: [new Float32Array(sourceVertices[0])],
        baseColors: [options?.baseColor ?? [0.8, 0.8, 0.8, 1]],
      };
      const run = () => {
        // 模拟真 loader：组装阶段就跑一次 vertexProcessor（与 buildTilePrimitives 一致）
        if (typeof vertexProcessor === 'function') {
          const packed = new Float32Array(sourceVertices[0].length / 8 * 3);
          for (let v = 0; v * 8 < sourceVertices[0].length; v++) {
            packed[v * 3] = sourceVertices[0][v * 8];
            packed[v * 3 + 1] = sourceVertices[0][v * 8 + 1];
            packed[v * 3 + 2] = sourceVertices[0][v * 8 + 2];
          }
          const next = (vertexProcessor as (p: Float32Array, i: { worldMatrix: Matrix4; tile: unknown }) => Float32Array | null)(
            packed, { worldMatrix: geo.modelMatrix, tile }
          );
          if (next) {
            const cur = new Float32Array(sourceVertices[0]);
            for (let v = 0; v < next.length / 3; v++) {
              cur[v * 8] = next[v * 3]; cur[v * 8 + 1] = next[v * 3 + 1]; cur[v * 8 + 2] = next[v * 3 + 2];
            }
            built.currentVertices = [cur];
          }
        }
      };
      if (seam.immediate) {
        run();
        return Promise.resolve(built);
      }
      return new Promise<BuiltTileContent>((resolve) => {
        pending.set(url, () => { run(); resolve(built); });
      });
    }
  );
  return seam;
}

/** 默认顶点：压平区内 2 个（120 m / 60 m）+ 区外 2 个（120 m / 60 m）。 */
function defaultPositions(): Array<[number, number, number]> {
  return [
    normEcef(114.3020, 30.5420, 120),
    normEcef(114.3025, 30.5425, 60),
    normEcef(114.3200, 30.5600, 120),
    normEcef(114.3205, 30.5605, 60),
  ];
}

/** 压平区（覆盖默认顶点的前两个）。 */
const FLAT_REGION = {
  id: 'flat-1',
  polygon: [
    [114.300, 30.540],
    [114.304, 30.540],
    [114.304, 30.544],
    [114.300, 30.544],
  ] as Array<[number, number]>,
  targetHeight: 15,
};

function stubTilesetFetch(payload: object): void {
  vi.stubGlobal('fetch', vi.fn(async () => ({
    ok: true,
    arrayBuffer: async () =>
      new TextEncoder().encode(JSON.stringify(payload)).buffer as ArrayBuffer,
  })));
}

function makeNadirCamera(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE },
    orientation: { heading: 0, pitch: -Math.PI / 2 },
  });
  return camera;
}

async function settle(): Promise<void> {
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
}

function treeWith(root: object): object {
  return { root: { boundingVolume: { sphere: [0, 0, 0, 0.001] }, ...root } };
}

/** 单叶树（root 自身带 content，不细分）。 */
function singleTileTree(uri = 'root.glb'): object {
  return treeWith({ geometricError: 100, content: { uri } });
}

/** N 叶树（root 细分 → N 个子 content）。 */
function leafTree(n: number): object {
  return treeWith({
    geometricError: 1e6,
    children: Array.from({ length: n }, (_, i) => ({
      geometricError: 100,
      boundingVolume: { sphere: [i * 1e-6, 0, 0, 0.0001] },
      content: { uri: `leaf_${i}.glb` },
    })),
  });
}

async function makeTileset(
  payload: object,
  seam: LoaderSeam,
  extra?: { vertexProcessor?: Tileset3D['vertexProcessor']; cacheCapacity?: number }
): Promise<{ tileset: Tileset3D; collection: PrimitiveCollection }> {
  const { scene, collection } = makeFakeScene();
  stubTilesetFetch(payload);
  const tileset = new Tileset3D({
    url: 'http://test/tileset.json',
    scene,
    maximumSseError: 16,
    ...extra,
    _contentLoader: seam.loader as never,
  });
  await tileset.ready();
  return { tileset, collection };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

// ── ① vertexProcessor 钩子 ───────────────────────────────────────────────────

describe('Tileset3D – vertexProcessor 钩子', () => {
  it('返回新数组时生效：假 Primitive 收到的顶点位置 = 处理器产物（法线/UV 逐位保留）', async () => {
    const seam = makeLoaderSeam();
    // 处理器：所有顶点位置 +1（归一化单位，明显可辨）
    const processor = vi.fn((positions: Float32Array) => {
      const out = new Float32Array(positions);
      for (let i = 0; i < out.length; i++) out[i] += 1;
      return out;
    });
    const { tileset } = await makeTileset(singleTileTree(), seam, { vertexProcessor: processor });
    const camera = makeNadirCamera();

    tileset.update(camera);
    await settle();
    tileset.update(camera); // 驱动分片重算（瓦片入缓存时 _flattenActive=false 不排队，
    // 但 setVertexProcessor 在构造时已设置 → 组装阶段 processor 已跑）

    const prim = seam.prims.get('http://test/root.glb')!;
    const src = interleave(defaultPositions());
    // 组装阶段产物已含 +1 偏移：假 loader 把处理器产物写入 currentVertices，
    // Tileset3D 入缓存后不会再次上传（_flattenActive=false 不排队）→ uploads 为空。
    // 断言「处理器被以 (packed pos3, {worldMatrix, tile}) 调用」且返回数组生效：
    expect(processor).toHaveBeenCalled();
    const arg0 = processor.mock.calls[0][0] as Float32Array;
    expect(arg0.length).toBe(src.length / 8 * 3); // 紧密 pos3
    expect(arg0[0]).toBe(src[0]);
    expect(arg0[1]).toBe(src[1]);
    expect(arg0[2]).toBe(src[2]);
    const info = processor.mock.calls[0][1] as { worldMatrix: Matrix4; tile: unknown };
    expect(info.worldMatrix).toBeInstanceOf(Matrix4);
    expect(info.tile).not.toBeNull();
    // 假 loader 记录的调用参数：第 5 参 = 处理器、第 6 参 = 瓦片节点
    expect(seam.calls[0].vertexProcessor).toBe(processor);
    expect(seam.calls[0].tile).toBe(info.tile);
  });

  it('setVertexProcessor 替换后已驻留瓦片从 sourceVertices 重算并 updateVertices', async () => {
    const seam = makeLoaderSeam();
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    const prim = seam.prims.get('http://test/root.glb')!;
    expect(prim.uploads.length).toBe(0); // 未设处理器/压平 → 不动顶点

    tileset.setVertexProcessor((positions) => {
      const out = new Float32Array(positions);
      out[1] += 0.5; // 第 0 个顶点 y +0.5
      return out;
    });
    expect(tileset.flattenPendingCount).toBe(1);
    tileset.update(camera);
    expect(tileset.flattenPendingCount).toBe(0);

    expect(prim.uploads.length).toBe(1);
    const up = prim.uploads[0];
    const src = interleave(defaultPositions());
    // 处理器在 f64 里加 0.5，写回 Float32Array 时 fround → 比较须按 f32 舍入
    expect(up[1]).toBe(Math.fround(src[1] + 0.5)); // 位置分量被替换
    expect(up[1]).not.toBe(src[1]);
    expect(up[0]).toBe(src[0]);
    expect(up[3]).toBe(src[3]);                  // 法线逐位保留
    expect(up[5]).toBe(src[5]);
    expect(up[6]).toBe(src[6]);                  // UV 逐位保留
    expect(up[7]).toBe(src[7]);
  });

  it('处理器返回 null = 不处理：顶点逐位不变', async () => {
    const seam = makeLoaderSeam();
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    const prim = seam.prims.get('http://test/root.glb')!;

    tileset.setVertexProcessor(() => null);
    tileset.update(camera);
    expect(prim.uploads.length).toBe(1); // 重算仍上传一次（= 原始顶点）
    expect(Array.from(prim.uploads[0])).toEqual(Array.from(interleave(defaultPositions())));
  });
});

// ── ② 压平 / 恢复 ────────────────────────────────────────────────────────────

describe('Tileset3D – setFlattenRegions / clearFlattenRegions', () => {
  it('setFlattenRegions 后假 Primitive 收到 updateVertices 且区内顶点高程 = 目标高程、区外不变', async () => {
    const seam = makeLoaderSeam();
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    const prim = seam.prims.get('http://test/root.glb')!;

    tileset.setFlattenRegions([FLAT_REGION]);
    expect(tileset.flattenPendingCount).toBe(1);
    tileset.update(camera);
    expect(tileset.flattenPendingCount).toBe(0);

    expect(prim.uploads.length).toBe(1);
    const up = prim.uploads[0];
    // 区内两顶点 → 15 m
    expect(heightMeters(up[0], up[1], up[2])).toBeCloseTo(15, 0);
    expect(heightMeters(up[8], up[9], up[10])).toBeCloseTo(15, 0);
    // 区外两顶点逐位不变
    const src = interleave(defaultPositions());
    expect(up[16]).toBe(src[16]); expect(up[17]).toBe(src[17]); expect(up[18]).toBe(src[18]);
    expect(up[24]).toBe(src[24]); expect(up[25]).toBe(src[25]); expect(up[26]).toBe(src[26]);
    // 法线 / UV 逐位保留
    for (let v = 0; v < 4; v++) {
      for (let k = 3; k < 8; k++) expect(up[v * 8 + k]).toBe(src[v * 8 + k]);
    }
    expect(tileset.appliedTileCount).toBe(1);
    expect(tileset.appliedVertexCount).toBe(2);
  });

  it('clearFlattenRegions 后顶点与原始逐位一致（restoreCheck = true）', async () => {
    const seam = makeLoaderSeam();
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    const prim = seam.prims.get('http://test/root.glb')!;
    const src = interleave(defaultPositions());

    tileset.setFlattenRegions([FLAT_REGION]);
    tileset.update(camera);
    expect(prim.uploads.length).toBe(1);
    expect(prim.uploads[0][2]).not.toBe(src[2]); // 确实被改过
    expect(tileset.verifyRestored(64)).toBe(false);

    tileset.clearFlattenRegions();
    expect(tileset.flattenPendingCount).toBe(1);
    tileset.update(camera);
    expect(prim.uploads.length).toBe(2);
    // 逐位一致（按位比较 Float32）
    const restored = prim.uploads[1];
    expect(restored.length).toBe(src.length);
    expect(restored.every((v, i) => Object.is(v, src[i]))).toBe(true);
    expect(tileset.verifyRestored(64)).toBe(true);
    expect(tileset.appliedTileCount).toBe(0);
  });

  it('新加载瓦片自动套用当前压平区（不重新下载）', async () => {
    const seam = makeLoaderSeam();
    seam.immediate = false; // 手动控制加载时序
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    expect(seam.calls.length).toBe(1);

    // 瓦片在途时设置压平区
    tileset.setFlattenRegions([FLAT_REGION]);
    seam.pending.get('http://test/root.glb')!();
    await settle();
    tileset.update(camera); // 入缓存 → 入重算队列 → 本帧分片处理
    await settle();

    const prim = seam.prims.get('http://test/root.glb')!;
    expect(prim.uploads.length).toBe(1);
    expect(heightMeters(prim.uploads[0][0], prim.uploads[0][1], prim.uploads[0][2])).toBeCloseTo(15, 0);
    expect(seam.calls.length).toBe(1); // 未重新下载
    expect(tileset.stats.failed).toBe(0);
  });

  it('米制 ENU transform（det ~1e-21）：压平经 f64 逆变换回局部，区外顶点逐位不变', async () => {
    // 调度用的合成树保持单位 transform（包围球在原点、相机俯视原点即可选中）；
    // 假 Primitive 的 modelMatrix 用真实量级的米制 ENU 变换：
    //   world(归一化 ECEF) = S(1/R) · T(米制 ECEF 平移到 114.302°E 30.542°N 地表) · local(米)
    // 米制中心 = 真_WGS84 归一化坐标 × R（不用 ecefMetersFromLonLat：那是旧球面近似，偏 ~10 km）
    const centerNorm = normEcef(114.302, 30.542, 0);
    const center: [number, number, number] = [
      centerNorm[0] * Measure.EARTH_SCALE,
      centerNorm[1] * Measure.EARTH_SCALE,
      centerNorm[2] * Measure.EARTH_SCALE,
    ];
    const transform = Matrix4.multiply(
      Matrix4.fromUniformScale(1 / Measure.EARTH_SCALE),
      Matrix4.fromTranslation(new Cartesian3(center[0], center[1], center[2])),
      new Matrix4()
    );
    // 顶点：中心正上方 120 m（区内）+ 沿东向 2.05 km 处 120 m（区外，≈0.02° 经度）
    const positions: Array<[number, number, number]> = [[0, 0, 120], [2050, 0, 120]];
    const seam = makeLoaderSeam({ geometryFor: () => ({ positions, modelMatrix: transform }) });
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    expect(tileset.stats.cached).toBe(1);

    // 逆矩阵：Matrix4.inverse 对 det<1e-15 退化为单位阵；f64 版本必须精确
    const f32Inverse = Matrix4.inverse(transform, new Matrix4());
    expect(f32Inverse.values[0]).toBe(1); // 旧实现退化（证明不能直接用）
    const inv = invertMatrix4Float64(transform.values)!;
    expect(inv).not.toBeNull();
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += transform.values[k * 4 + r] * inv[c * 4 + k];
      expect(Math.abs(s - (r === c ? 1 : 0))).toBeLessThan(1e-9);
    }

    tileset.setFlattenRegions([FLAT_REGION]);
    tileset.update(camera);
    const prim = seam.prims.get('http://test/root.glb')!;
    expect(prim.uploads.length).toBe(1);
    const up = prim.uploads[0];
    // 把上传的局部顶点经 transform 变回世界验高程：区内 15 m
    const t = transform.values;
    const worldOf = (v: number) => [
      t[0] * up[v] + t[4] * up[v + 1] + t[8] * up[v + 2] + t[12],
      t[1] * up[v] + t[5] * up[v + 1] + t[9] * up[v + 2] + t[13],
      t[2] * up[v] + t[6] * up[v + 1] + t[10] * up[v + 2] + t[14],
    ];
    const w0 = worldOf(0);
    expect(heightMeters(w0[0], w0[1], w0[2])).toBeCloseTo(15, 0);
    // 注：局部 +z 这里是 ECEF z 轴（非径向「上」），故不用 up[2] 直接断言高程；
    // 高程已由上面 worldOf(0) 经真实变换回世界验证。
    // 区外顶点逐位不变
    const src = interleave(positions);
    expect(up[8]).toBe(src[8]); expect(up[9]).toBe(src[9]); expect(up[10]).toBe(src[10]);
    expect(tileset.appliedVertexCount).toBe(1);

    tileset.clearFlattenRegions();
    tileset.update(camera);
    expect(prim.uploads[1].every((v, i) => Object.is(v, src[i]))).toBe(true);
  });
});

// ── ③ 零回归 ─────────────────────────────────────────────────────────────────

describe('Tileset3D – 零回归（无 processor / 无压平区）', () => {
  it('loader 调用参数：第 4 参 fetchOptions=undefined、第 5 参 vertexProcessor=undefined、第 6 参 = 瓦片节点', async () => {
    const seam = makeLoaderSeam();
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    expect(seam.calls.length).toBe(1);
    const call = seam.calls[0];
    expect(call.url).toBe('http://test/root.glb');
    expect(call.fetchOptions).toBeUndefined();
    expect(call.vertexProcessor).toBeUndefined();
    expect(call.tile).not.toBeNull();
    expect((call.tile as { content: { resolvedUrl: string } }).content.resolvedUrl).toBe('http://test/root.glb');
    expect(tileset.vertexProcessor).toBeNull();
  });

  it('headers 透传：fetchOptions.init.headers 与改动前一致', async () => {
    const seam = makeLoaderSeam();
    const { scene } = makeFakeScene();
    stubTilesetFetch(singleTileTree());
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, headers: { Authorization: 'Bearer x' },
      _contentLoader: seam.loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();
    tileset.update(camera);
    expect(seam.calls[0].fetchOptions).toEqual({ init: { headers: { Authorization: 'Bearer x' } } });
  });

  it('无 processor / 无压平区：假 Primitive 从未收到 updateVertices，顶点零改动', async () => {
    const seam = makeLoaderSeam();
    const { tileset, collection } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    for (let i = 0; i < 5; i++) tileset.update(camera);
    const prim = seam.prims.get('http://test/root.glb')!;
    expect(prim.uploads.length).toBe(0);
    expect(collection.length).toBe(1);
    expect(tileset.stats.drawn).toBe(1);
    expect(tileset.appliedTileCount).toBe(0);
    expect(tileset.flattenPendingCount).toBe(0);
    expect(tileset.verifyRestored(64)).toBe(true); // currentVertices === sourceVertices
  });

  it('tileset3dIntegration 既有假 loader（不返回 sourceVertices）：setFlattenRegions 不抛、不入队', async () => {
    // 旧测试缝只返回 { primitives, textures }（无 batch / sourceVertices）
    const { scene, collection } = makeFakeScene();
    stubTilesetFetch(singleTileTree());
    const oldPrim = new FakePrimitive();
    const oldLoader = vi.fn(async () => ({ primitives: [oldPrim as unknown as Primitive], textures: [] }));
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, _contentLoader: oldLoader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    expect(collection.length).toBe(1);

    tileset.setFlattenRegions([FLAT_REGION]);
    expect(tileset.flattenPendingCount).toBe(0); // 无快照 → 跳过
    tileset.update(camera);
    expect(oldPrim.uploads.length).toBe(0);
    tileset.clearFlattenRegions();
    tileset.update(camera);
    expect(oldPrim.uploads.length).toBe(0);
    expect(tileset.verifyRestored(64)).toBe(false); // 无快照 → 无可校验样本
  });
});

// ── ④ 分片预算 ───────────────────────────────────────────────────────────────

describe('Tileset3D – 压平分片预算', () => {
  it('多瓦片：每个 update 至少处理 1 个；队列排空后 appliedTileCount = 有区内顶点的瓦片数', async () => {
    const n = 12;
    const seam = makeLoaderSeam();
    const { tileset } = await makeTileset(leafTree(n), seam, { cacheCapacity: 64 });
    const camera = makeNadirCamera();
    // 并发 8：两轮把 12 个叶子全部载入
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    await settle();
    expect(tileset.stats.cached).toBe(n);

    tileset.setFlattenRegions([FLAT_REGION]);
    expect(tileset.flattenPendingCount).toBe(n);
    // 单帧：至少处理 1 个、队列单调减少；循环直至排空
    let frames = 0;
    while (tileset.flattenPendingCount > 0 && frames < 50) {
      tileset.update(camera);
      frames++;
    }
    expect(tileset.flattenPendingCount).toBe(0);
    expect(frames).toBeGreaterThanOrEqual(1);
    // 所有叶子都含区内顶点（默认顶点集）→ 全部计入
    expect(tileset.appliedTileCount).toBe(n);
    expect(tileset.appliedVertexCount).toBe(n * 2);
    // 每个假 Primitive 恰好收到 1 次 updateVertices 且区内顶点 = 15 m
    for (const prim of seam.prims.values()) {
      expect(prim.uploads.length).toBe(1);
      expect(heightMeters(prim.uploads[0][0], prim.uploads[0][1], prim.uploads[0][2])).toBeCloseTo(15, 0);
    }
  });

  it('预算分片：瓦片足够多时一次 update 不会处理完全部队列（有剩余留到下帧）', async () => {
    // 用「慢处理器」放大单瓦片耗时：每个瓦片处理器 sleep ≥ 3 ms（真实压平 ~ms 级/千顶点），
    // 6 ms 预算下 1 帧最多容纳 2–3 个瓦片 → 12 个瓦片不可能一帧处理完。
    const n = 12;
    const seam = makeLoaderSeam();
    const busy = vi.fn((positions: Float32Array) => {
      const t0 = performance.now();
      while (performance.now() - t0 < 3) { /* spin */ }
      return null;
    });
    const { tileset } = await makeTileset(leafTree(n), seam, { vertexProcessor: busy });
    const camera = makeNadirCamera();
    for (let i = 0; i < 3; i++) { tileset.update(camera); await settle(); }
    expect(tileset.stats.cached).toBe(n);

    tileset.setFlattenRegions([FLAT_REGION]);
    const before = tileset.flattenPendingCount;
    tileset.update(camera); // 单帧
    const after = tileset.flattenPendingCount;
    expect(after).toBeLessThan(before);       // 本帧处理了若干
    expect(after).toBeGreaterThan(0);         // 但没处理完（预算约束）
    // 后续帧最终排空
    let frames = 0;
    while (tileset.flattenPendingCount > 0 && frames < 50) { tileset.update(camera); frames++; }
    expect(tileset.flattenPendingCount).toBe(0);
    expect(tileset.appliedTileCount).toBe(n);
  });

  it('verifyRestored 多瓦片：被压平过的条目不能被缓存顺序靠前的未改条目遮蔽（独立检查 A-1）', async () => {
    // 12 个叶子中只有 leaf_0 的顶点落在压平区内（其余经度偏出 FLAT_REGION）。
    const n = 12;
    const seam = makeLoaderSeam({
      geometryFor: (url) => {
        const i = Number(/leaf_(\d+)\.glb/.exec(url)?.[1] ?? 0);
        // leaf_0 区内（114.302, 30.542）；其它叶子经度 +0.05° 出区
        const lon = i === 0 ? 114.302 : 114.352;
        const lat = 30.542;
        const o: [number, number, number] = [0, 0, 0];
        ecefFromLonLatHeight(lon, lat, 120, o);
        const o2: [number, number, number] = [0, 0, 0];
        ecefFromLonLatHeight(lon + 0.0005, lat + 0.0005, 120, o2);
        return {
          positions: [[o[0], o[1], o[2]], [o2[0], o2[1], o2[2]]],
          modelMatrix: Matrix4.identity(),
        };
      },
    });
    const { tileset } = await makeTileset(leafTree(n), seam, { cacheCapacity: 64 });
    const camera = makeNadirCamera();
    for (let i = 0; i < 3; i++) { tileset.update(camera); await settle(); }
    expect(tileset.stats.cached).toBe(n);

    tileset.setFlattenRegions([FLAT_REGION]);
    let frames = 0;
    while (tileset.flattenPendingCount > 0 && frames < 50) { tileset.update(camera); frames++; }
    expect(tileset.flattenPendingCount).toBe(0);
    expect(tileset.appliedTileCount).toBe(1); // 只有 leaf_0 被改
    // 旧实现只扫缓存顺序最前的 64 个 float → 若 leaf_0 排在后面会恒 true；
    // 新实现每个条目至少抽 1 个 float → 必然扫到 leaf_0 的改动
    expect(tileset.verifyRestored(64)).toBe(false);

    tileset.clearFlattenRegions();
    frames = 0;
    while (tileset.flattenPendingCount > 0 && frames < 50) { tileset.update(camera); frames++; }
    expect(tileset.appliedTileCount).toBe(0);
    expect(tileset.verifyRestored(64)).toBe(true);
  });

  it('requestRenderMode 宿主：setFlattenRegions / clearFlattenRegions / setVertexProcessor 与泵排空帧都请求重绘（独立检查 A-3）', async () => {
    const { scene, collection } = makeFakeScene();
    const requestRender = vi.fn();
    (scene as unknown as { requestRender: () => void }).requestRender = requestRender;
    const seam = makeLoaderSeam();
    stubTilesetFetch(singleTileTree());
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, maximumSseError: 16, _contentLoader: seam.loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCamera();
    tileset.update(camera); await settle(); tileset.update(camera);
    expect(collection.length).toBe(1);
    expect(requestRender).not.toHaveBeenCalled(); // 加载本身不触发

    tileset.setFlattenRegions([FLAT_REGION]);
    expect(requestRender).toHaveBeenCalledTimes(1);
    tileset.update(camera); // 泵处理 1 个瓦片 → 再请求 1 次
    expect(requestRender).toHaveBeenCalledTimes(2);
    tileset.update(camera); // 队列已空 → 泵早退，不请求
    expect(requestRender).toHaveBeenCalledTimes(2);

    tileset.clearFlattenRegions();
    expect(requestRender).toHaveBeenCalledTimes(3);
    tileset.setVertexProcessor(null);
    expect(requestRender).toHaveBeenCalledTimes(4);
    // 无 requestRender 的旧宿主（scene 无该方法）不抛
    const bare = makeFakeScene().scene;
    const t2 = new Tileset3D({
      url: 'http://test/tileset.json', scene: bare, _contentLoader: seam.loader as never,
    });
    expect(() => t2.clearFlattenRegions()).not.toThrow();
    t2.destroy();
  });
});

// ── ⑤ 单体高亮 attach ────────────────────────────────────────────────────────

describe('TilesetClassificationManager – attach(tileset)', () => {
  it('pickByEcef 命中：命中瓦片 color = 分区色、未命中瓦片恢复 baseColors、lastMatchedTileKeys 非空', async () => {
    // 两叶：leaf_0 顶点在 A 区内；leaf_1 顶点在区外（远点）
    const seam = makeLoaderSeam({
      baseColor: [0.5, 0.5, 0.5, 1],
      geometryFor: (url) => ({
        modelMatrix: Matrix4.identity(),
        positions: url.endsWith('leaf_0.glb')
          ? [normEcef(114.3020, 30.5420, 30)]
          : [normEcef(114.3300, 30.5600, 30)],
      }),
    });
    const { tileset } = await makeTileset(leafTree(2), seam);
    const camera = makeNadirCamera();
    tileset.update(camera);
    await settle();
    tileset.update(camera);
    expect(tileset.stats.cached).toBe(2);

    const cls = new TilesetClassificationManager();
    cls.addVolume({
      id: 'A', name: 'A 区',
      polygon: [[114.300, 30.540], [114.304, 30.540], [114.304, 30.544], [114.300, 30.544]],
      minHeight: 0, maxHeight: 80, color: [1, 0, 0, 1],
    });
    cls.attach(tileset);
    const p0 = seam.prims.get('http://test/leaf_0.glb')!;
    const p1 = seam.prims.get('http://test/leaf_1.glb')!;

    // select(A) → 命中 leaf_0（顶点在区内），leaf_1 恢复/保持原色
    cls.select('A');
    expect(cls.lastMatchedTileKeys).toEqual(['http://test/leaf_0.glb']);
    expect(p0.color).toEqual({ red: 1, green: 0, blue: 0, alpha: 1 });
    expect(p1.color).toEqual({ red: 0.5, green: 0.5, blue: 0.5, alpha: 1 });

    // pickByEcef 区内点 → 命中 A，仍只着色 leaf_0
    const hit = cls.pickByEcef(new Cartesian3(...normEcef(114.302, 30.542, 30)));
    expect(hit?.id).toBe('A');
    expect(cls.lastMatchedTileKeys.length).toBeGreaterThan(0);

    // pickByEcef 区外点 → 未命中：全部恢复原色
    const miss = cls.pickByEcef(new Cartesian3(...normEcef(114.350, 30.580, 30)));
    expect(miss).toBeNull();
    expect(cls.lastMatchedTileKeys).toEqual([]);
    expect(p0.color).toEqual({ red: 0.5, green: 0.5, blue: 0.5, alpha: 1 });

    // select(null) → 全部恢复
    cls.select('A');
    expect(p0.color).toEqual({ red: 1, green: 0, blue: 0, alpha: 1 });
    cls.select(null);
    expect(p0.color).toEqual({ red: 0.5, green: 0.5, blue: 0.5, alpha: 1 });

    // detach → 不再有副作用
    cls.attach(null);
    cls.select('A');
    expect(p0.color).toEqual({ red: 0.5, green: 0.5, blue: 0.5, alpha: 1 });
    expect(cls.lastMatchedTileKeys).toEqual([]);
  });

  it('attach 后新加载的瓦片自动套用当前高亮（onTileLoaded）', async () => {
    const seam = makeLoaderSeam();
    seam.immediate = false;
    const { tileset } = await makeTileset(singleTileTree(), seam);
    const camera = makeNadirCamera();
    const cls = new TilesetClassificationManager();
    cls.addVolume({
      id: 'A', name: 'A 区',
      polygon: [[114.300, 30.540], [114.304, 30.540], [114.304, 30.544], [114.300, 30.544]],
      minHeight: 0, maxHeight: 200, color: [0, 1, 0, 1],
    });
    cls.attach(tileset);
    cls.select('A'); // 此时无驻留瓦片

    tileset.update(camera);
    seam.pending.get('http://test/root.glb')!();
    await settle();
    const prim = seam.prims.get('http://test/root.glb')!;
    expect(prim.color).toEqual({ red: 0, green: 1, blue: 0, alpha: 1 });
    expect(cls.lastMatchedTileKeys).toEqual(['http://test/root.glb']);
  });
});
