/**
 * globeImageryLift.spec.ts – 影像壳下沉量运行时化（2026-11-26）。
 *
 * 背景：为压住「挂地形后地形网格与平面影像互相闪烁」，影像壳整体下沉 300 m，
 * 且下沉量曾烘死在每块瓦片的顶点里（`tileRadiusScale` 返回 `1 + IMAGERY_LIFT`）。
 * 副作用：没挂地形的页面上模型像悬空 300 m、拾取点落在地下 300 m。现改为运行
 * 时状态——瓦片几何恒为 h=0 基面，挂地形时把影像壳图元（影像瓦片 / 极地填充 /
 * 底座椭球）的 `modelMatrix` 写成「缩放量 × 单位阵」，卸载时写回单位阵。
 *
 * 覆盖：
 *  T1 不挂地形 → 缩放量 1.0；
 *  T2 挂地形 → 1 − 300 / 6378137（逐位）；
 *  T3 卸载 → 回 1.0，重复卸载幂等；
 *  T4 切换时已存在的影像瓦片 / 极地填充 / 底座椭球同缩放、地形瓦片不动、图元与
 *     矩阵对象身份都不变，重复挂 / 卸载不累积；
 *  T5 新建的瓦片 / 极地填充 / 底座椭球直接带上当前缩放量，几何基面恒为 h=0；
 *  T6 裙边下限 400 m 仍深于下沉量（noVoidWindow.spec ③ 同一常量来源）；
 *  T7 下沉量 ≥ 10 × 设计深度步长（步长取自真实 Camera 的 near 上限）。
 *
 * 无 GPU 配方沿用 globePickSet.spec.ts（`new Globe(stub)` + 往私有 Map 注入替身
 * 图元）。需要真 `Primitive` 的部分（T4 的底座、T5）用 Proxy 假设备构造，先例
 * entityPolygonShow.spec.ts。期望值均为手算，依据写在各用例注释里。
 */
import { describe, expect, it, vi } from 'vitest';
import { Globe, IMAGERY_SHELL_SCALE_WITH_TERRAIN } from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { Matrix4 } from '../../src/math/Matrix4';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { TileKey } from '../../src/imagery/TileKey';
import { MIN_SKIRT_DEPTH } from '../../src/terrain/TerrainProvider';
import type { Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import type { TerrainProvider } from '../../src/terrain/TerrainProvider';

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，补桩即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

const EARTH = 6378137.0;
const SINK_M = 300;
/**
 * 挂地形时的缩放量，独立于实现手算：1 − 300 m ÷ 赤道半径 = 0.9999529643217134。
 * 与实现侧 `1.0 + (−max(300, 10×Δz_design) / R)` 逐位相等（Δz_design ≈ 22.8 m，
 * 10×Δz = 228 m < 300 m，公式落在 300 m 地板上）。
 */
const SCALE_WITH_TERRAIN = 1 - SINK_M / EARTH;
/**
 * `Matrix4.values` 是 Float32Array：对角元存的是缩放量的 f32 舍入值，与 f64 值
 * 相差 0.049 m（手算）。断言矩阵内容必须对它比，不能对 f64 常量比。
 */
const SCALE_F32 = Math.fround(SCALE_WITH_TERRAIN);

/** 最小地形 provider：TerrainLayer 构造只读 `maximumLevel`。 */
const provider = { maximumLevel: 12 } as unknown as TerrainProvider;

/** Proxy device：任意方法返回空对象；纹理带 createView（buildOpaqueBindGroup 要用）。 */
function stubContext(): Context {
  const device = new Proxy(
    {},
    {
      get: (_target, prop) => {
        if (prop === 'queue') {
          return {
            writeBuffer: () => undefined,
            copyExternalImageToTexture: () => undefined,
            writeTexture: () => undefined,
          };
        }
        if (prop === 'createTexture') {
          return () => ({ label: 'stub-texture', createView: () => ({}), destroy: () => undefined });
        }
        return () => ({ label: String(prop), destroy: () => undefined });
      },
    }
  ) as unknown as GPUDevice;
  return {
    device,
    writeBuffer: () => undefined,
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

/**
 * 替身图元：只需 modelMatrix（被测对象）与可调用的 drawOpaque（本 spec 不绘制）。
 * `setTexture` 也要有：`setTerrainProvider` 清旧地形图元时会给图元换上 detach 纹理
 * （`Globe.ts` `_destroyTilePrimitive` 里的 `entry.primitive.setTexture(this._detachTexture)`），
 * 与本 spec 的被测对象（矩阵缩放）无关，给个空实现即可。
 */
function mockPrimitive(): Primitive {
  return {
    modelMatrix: Matrix4.identity(),
    drawOpaque() { /* 无 GPU：不绘制 */ },
    setTexture() { /* 无 GPU：不绑定纹理 */ },
  } as unknown as Primitive;
}

/** 一条瓦片图元条目的最小形状（注入私有 Map 用）。 */
interface Entry {
  primitive: Primitive;
  texture: unknown;
}

/** 本 spec 触达的 Globe 私有面（仅测试用，仓库先例：globePickSet.spec.ts）。 */
interface GlobeInternals {
  _tilePrimitives: Map<string, Entry>;
  _terrainPrimitives: Map<string, Entry>;
  _polarFills: { north: Entry[] | null; south: Entry[] | null };
  _opaquePipeline: GPURenderPipeline | null;
  _createTilePrimitive(tile: TileKey, texture: GPUTexture, ancestorLevels: number): Entry;
  _getTileGeometry(
    tile: TileKey,
    ancestorLevels: number,
    edgeLift?: unknown
  ): { vertices: Float32Array };
  _syncPolarFills(layer: unknown): void;
}

const internals = (globe: Globe): GlobeInternals => globe as unknown as GlobeInternals;

/** 往私有 Map 注入替身条目。 */
function inject(
  globe: Globe,
  parts: {
    imagery?: Array<[string, Primitive]>;
    terrain?: Array<[string, Primitive]>;
    fills?: { north?: Primitive[]; south?: Primitive[] };
  }
): void {
  const g = internals(globe);
  for (const [key, primitive] of parts.imagery ?? []) {
    g._tilePrimitives.set(key, { primitive, texture: {} });
  }
  for (const [key, primitive] of parts.terrain ?? []) {
    g._terrainPrimitives.set(key, { primitive, texture: {} });
  }
  if (parts.fills?.north) {
    g._polarFills.north = parts.fills.north.map((primitive) => ({ primitive, texture: {} }));
  }
  if (parts.fills?.south) {
    g._polarFills.south = parts.fills.south.map((primitive) => ({ primitive, texture: {} }));
  }
}

/** modelMatrix 的非对角下标（右下角 [15] 除外）。 */
const OFF_DIAGONAL = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14];

/**
 * 断言 m 是「s × 单位阵」：三个对角元 = f32(s)、[15] = 1、其余元素全 0。
 * `Matrix4.fromUniformScale` 正是这么写的（fill(0) → 对角 → [15] = 1）。
 */
function expectUniformScale(m: Matrix4, s: number, label: string): void {
  const v = m.values;
  const expected = Math.fround(s);
  expect(v[0], `${label} values[0]`).toBe(expected);
  expect(v[5], `${label} values[5]`).toBe(expected);
  expect(v[10], `${label} values[10]`).toBe(expected);
  expect(v[15], `${label} values[15]`).toBe(1);
  for (const i of OFF_DIAGONAL) {
    expect(v[i], `${label} values[${i}]（应为 0）`).toBe(0);
  }
}

describe('Globe 影像壳缩放量：运行时状态，仅挂地形时下沉', () => {
  it('T1 不挂地形 → imageryShellRadiusScale === 1.0，影像壳图元 modelMatrix 为单位阵', () => {
    const globe = new Globe(stubContext());
    const tile = mockPrimitive();
    inject(globe, { imagery: [['2/1/1', tile]] });
    const base = globe.initialize();

    expect(globe.imageryShellRadiusScale).toBe(1.0);
    expectUniformScale(tile.modelMatrix, 1.0, '影像瓦片');
    expectUniformScale(base.modelMatrix, 1.0, '底座椭球');
  });

  it('T2 挂地形 → === 1 − 300 / 6378137（逐位），等于导出常量', () => {
    const globe = new Globe(stubContext());
    globe.setTerrainProvider(provider);

    expect(globe.imageryShellRadiusScale).toBe(SCALE_WITH_TERRAIN);
    expect(globe.imageryShellRadiusScale).toBe(IMAGERY_SHELL_SCALE_WITH_TERRAIN);
    // 下沉深度手算 = 299.99999999964723 m（f64 下 1 − (1 − 300/R) 不必恰为 300）。
    expect((1 - globe.imageryShellRadiusScale) * EARTH).toBeCloseTo(SINK_M, 8);
  });

  it('T3 卸载 → 回到 1.0；连调两次 setTerrainProvider(null) 仍为 1.0（幂等）', () => {
    const globe = new Globe(stubContext());
    const tile = mockPrimitive();
    inject(globe, { imagery: [['2/1/1', tile]] });

    globe.setTerrainProvider(provider);
    expect(globe.imageryShellRadiusScale).toBe(SCALE_WITH_TERRAIN);

    globe.setTerrainProvider(null);
    expect(globe.imageryShellRadiusScale).toBe(1.0);
    expectUniformScale(tile.modelMatrix, 1.0, '卸载后的影像瓦片');
    expect(globe.terrainLayer).toBeNull();

    globe.setTerrainProvider(null);
    expect(globe.imageryShellRadiusScale).toBe(1.0);
    expectUniformScale(tile.modelMatrix, 1.0, '二次卸载后的影像瓦片');
  });

  it('T4 切换时已存在的影像瓦片 / 极地填充 / 底座椭球同缩放，地形瓦片不动，对象身份不变', () => {
    const globe = new Globe(stubContext());
    const imageryA = mockPrimitive();
    const imageryB = mockPrimitive();
    const fillNorth = mockPrimitive();
    const fillSouth = mockPrimitive();
    const terrain = mockPrimitive();
    const base = globe.initialize();
    inject(globe, {
      imagery: [['2/1/1', imageryA], ['2/2/1', imageryB]],
      terrain: [['3/4/2', terrain]],
      fills: { north: [fillNorth], south: [fillSouth] },
    });
    // 影像壳的全部成员（底座椭球在内）。切换前记下各自的矩阵对象，
    // 后面逐一验证「原地写、不换对象」。
    const members: Record<string, Primitive> = { imageryA, imageryB, fillNorth, fillSouth, base };
    const matricesBefore = new Map<Primitive, Matrix4>(
      Object.values(members).map((p) => [p, p.modelMatrix] as [Primitive, Matrix4])
    );

    globe.setTerrainProvider(provider);
    for (const [name, primitive] of Object.entries(members)) {
      expectUniformScale(primitive.modelMatrix, SCALE_WITH_TERRAIN, name);
      expect(primitive.modelMatrix, `${name} 的矩阵对象身份应不变`).toBe(matricesBefore.get(primitive));
    }
    // 地形瓦片不在影像壳内：恒单位阵（网格自带真实高程）。
    expectUniformScale(terrain.modelMatrix, 1.0, '地形瓦片');
    // 条目里的图元对象也没被换掉。
    const g = internals(globe);
    expect(g._tilePrimitives.get('2/1/1')?.primitive).toBe(imageryA);
    expect(g._tilePrimitives.get('2/2/1')?.primitive).toBe(imageryB);
    expect(g._polarFills.north?.[0].primitive).toBe(fillNorth);
    expect(g._polarFills.south?.[0].primitive).toBe(fillSouth);
    // 旧的地形图元本来就会被 setTerrainProvider 清掉（_clearTerrainPrimitives，
    // 既有行为）：它上面的矩阵在清掉之前仍是单位阵（上面已断言），这里只确认条目已移除。
    expect(g._terrainPrimitives.get('3/4/2')).toBeUndefined();
    expect(globe.primitive).toBe(base);

    // 卸载：同一批图元全部写回单位阵。
    globe.setTerrainProvider(null);
    for (const [name, primitive] of Object.entries(members)) {
      expectUniformScale(primitive.modelMatrix, 1.0, `卸载后 ${name}`);
      expect(primitive.modelMatrix).toBe(matricesBefore.get(primitive));
    }
    expectUniformScale(terrain.modelMatrix, 1.0, '卸载后地形瓦片');
  });

  it('T4b 重复挂 / 卸载不累积：缩放量是赋值而不是连乘', () => {
    const globe = new Globe(stubContext());
    const tile = mockPrimitive();
    inject(globe, { imagery: [['2/1/1', tile]] });

    globe.setTerrainProvider(provider);
    globe.setTerrainProvider(provider); // 已挂再挂：值不变
    globe.setTerrainProvider(null);
    globe.setTerrainProvider(provider); // 卸了再挂：必须回到同一个缩放量
    expect(globe.imageryShellRadiusScale).toBe(SCALE_WITH_TERRAIN);
    expect(tile.modelMatrix.values[0]).toBe(SCALE_F32);
    // 连乘两次会得到 ≈ 0.999906（下沉 600 m）——必须排除。
    expect(tile.modelMatrix.values[0]).not.toBe(Math.fround(SCALE_F32 * SCALE_F32));

    globe.setTerrainProvider(null);
    globe.setTerrainProvider(null);
    expect(tile.modelMatrix.values[0]).toBe(1);
  });
});

describe('Globe 影像壳缩放量：新建图元直接带当前缩放量，几何基面恒为 h=0', () => {
  /** 管线桩：_createTilePrimitive / _syncPolarFills 末尾要 buildOpaqueBindGroup。 */
  const pipeline = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;
  const texture = { createView: () => ({}) } as unknown as GPUTexture;
  const layer = { provider: { maximumLevel: 18 } };

  it('T5a 新建影像瓦片：未挂地形 = 单位阵，挂地形 = 当前缩放量', () => {
    const plainGlobe = new Globe(stubContext());
    internals(plainGlobe)._opaquePipeline = pipeline;
    const tile = new TileKey(6, 52, 26);
    const plain = internals(plainGlobe)._createTilePrimitive(tile, texture, 0);
    expectUniformScale(plain.primitive.modelMatrix, 1.0, '新建瓦片（未挂地形）');

    const sunkGlobe = new Globe(stubContext());
    internals(sunkGlobe)._opaquePipeline = pipeline;
    sunkGlobe.setTerrainProvider(provider);
    const sunk = internals(sunkGlobe)._createTilePrimitive(tile, texture, 0);
    expectUniformScale(sunk.primitive.modelMatrix, SCALE_WITH_TERRAIN, '新建瓦片（挂地形）');
  });

  it('T5b 极地填充：与影像瓦片同一缩放量；卸载后已存在的填充同步回单位阵', () => {
    const globe = new Globe(stubContext());
    const g = internals(globe);
    g._opaquePipeline = pipeline;

    globe.setTerrainProvider(provider);
    g._syncPolarFills(layer);
    const north = g._polarFills.north;
    const south = g._polarFills.south;
    expect(north).not.toBeNull();
    expect(south).not.toBeNull();
    expect(north!.length).toBeGreaterThan(0);
    expect(south!.length).toBe(north!.length);
    for (const entry of north!) {
      expectUniformScale(entry.primitive.modelMatrix, SCALE_WITH_TERRAIN, '北极填充（挂地形）');
    }
    for (const entry of south!) {
      expectUniformScale(entry.primitive.modelMatrix, SCALE_WITH_TERRAIN, '南极填充（挂地形）');
    }

    const firstNorth = north![0].primitive;
    const firstNorthMatrix = firstNorth.modelMatrix;
    globe.setTerrainProvider(null);
    // _syncPolarFills 只在列数变化时重建；缩放切换不重建，只改写既有条目的矩阵。
    for (const entry of g._polarFills.north!) {
      expectUniformScale(entry.primitive.modelMatrix, 1.0, '北极填充（卸载后）');
    }
    expect(g._polarFills.north![0].primitive).toBe(firstNorth);
    expect(firstNorth.modelMatrix).toBe(firstNorthMatrix);
  });

  it('T5c 未挂地形时新建的极地填充与底座椭球 = 单位阵', () => {
    const globe = new Globe(stubContext());
    const g = internals(globe);
    g._opaquePipeline = pipeline;
    g._syncPolarFills(layer);
    for (const which of ['north', 'south'] as const) {
      for (const entry of g._polarFills[which] ?? []) {
        expectUniformScale(entry.primitive.modelMatrix, 1.0, `${which} 极地填充（未挂地形新建）`);
      }
    }
    expectUniformScale(globe.initialize().modelMatrix, 1.0, '底座（未挂地形）');
  });

  it('T5d 先挂地形再 initialize()：新建的底座椭球直接带缩放量', () => {
    const globe = new Globe(stubContext());
    globe.setTerrainProvider(provider);
    const base = globe.initialize();
    expectUniformScale(base.modelMatrix, SCALE_WITH_TERRAIN, '底座（挂地形后 initialize）');

    globe.setTerrainProvider(null);
    expectUniformScale(base.modelMatrix, 1.0, '底座（卸载后）');
  });

  it('T5e 几何基面恒为 h=0：挂地形状态下瓦片西北角顶点仍在真椭球面（不再带 300 m 下沉）', () => {
    const globe = new Globe(stubContext());
    globe.setTerrainProvider(provider);
    const tile = new TileKey(6, 52, 26);

    // 顶点布局 [pos(3), normal(3), uv(2)]；第 0 个顶点 = 西北角（行 0 = 北缘、列 0 = 西缘）。
    const geometry = internals(globe)._getTileGeometry(tile, 0, undefined);
    const nw = new Cartesian3(geometry.vertices[0], geometry.vertices[1], geometry.vertices[2]);
    const rect = tile.rectangle();
    const metres = Cartesian3.fromRadians(rect.west, rect.north);
    const expected = new Cartesian3(metres.x / EARTH, metres.y / EARTH, metres.z / EARTH);

    // 顶点按 f32 存储：舍入误差 ≤ 1e-7（约 0.6 m）。旧实现把下沉烘进顶点，
    // 这里会偏 300 m ≈ 4.7e-5——比容差大 200 倍以上，回归即失败。
    expect(Cartesian3.distance(nw, expected)).toBeLessThan(2e-7);
  });
});

describe('下沉量的数值互锁：深度步长与裙边深度', () => {
  it('T6 地形裙边下限 400 m 仍深于影像壳下沉量（noVoidWindow.spec ③ 同一常量来源）', () => {
    const sinkM = (1 - IMAGERY_SHELL_SCALE_WITH_TERRAIN) * EARTH;
    expect(MIN_SKIRT_DEPTH).toBe(400.0);
    expect(MIN_SKIRT_DEPTH).toBeGreaterThan(sinkM);
    // Globe.ts 的约定「下沉量勿超 380」（给裙边留余量）。
    expect(sinkM).toBeLessThanOrEqual(380);
  });

  it('T7 下沉量 ≥ 10 × 设计深度步长：步长取自真实 Camera 的 near 上限（near 调小则要求下沉自动加深）', () => {
    // Camera 默认机位 (0,0,3)：|p| = 3、海拔 ≈ 2 → near = min(0.15, 0.2) = 0.15（上限分支）。
    const camera = new Camera();
    void camera.projectionMatrix; // 首次读取触发 _updateProjMatrix → frustum.near
    const nearCap = camera.frustum.near;
    expect(nearCap).toBeGreaterThan(0);
    expect(nearCap).toBeLessThanOrEqual(0.15);

    // 标准 Z（depthCompare:'less'）depth32float 24bit 定点窗的量化步长
    // Δz = z²·2⁻²⁴ / near，壳深取设计值 z = 3（全球机位两壳竞争的壳深中值）。
    const z = 3.0;
    const dzDesignM = (z * z * 2 ** -24) / nearCap * EARTH;
    const sinkM = (1 - IMAGERY_SHELL_SCALE_WITH_TERRAIN) * EARTH;
    // 手算：near = 0.15 → Δz_design = 22.81 m，10×Δz = 228.1 m ≤ 300 m。
    expect(dzDesignM).toBeCloseTo(22.81, 2);
    expect(sinkM).toBeGreaterThanOrEqual(10 * dzDesignM);
    // 公式当前落在 300 m 地板上（而非被 10×Δz 顶大）。
    expect(sinkM).toBeCloseTo(300, 6);
  });
});
